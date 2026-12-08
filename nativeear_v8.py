"""Train/evaluate/classify the v8 CPU neural recognizer, with a separate calibration fold."""
import argparse,json,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from scipy.special import softmax
from nativeear_v5 import decode_media
from recognition_v8 import frontend,ClipNet,fit_clips,logits,temperature,conformal_threshold,prediction_sets,summarize

def dataset(path):
    p=Path(path);rows=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError('1–1000 rows')
    X=[];y=[];groups=set();hashes=set()
    for r in rows:
        g=r['source_id'];label=r['label'];
        if not isinstance(g,str) or not g or not isinstance(label,str) or not label:raise ValueError('source_id and label required')
        x,sr=decode_media(p.parent/r['wav']);h=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.astype('<f4').tobytes()).hexdigest()
        if h in hashes:raise ValueError('duplicate waveform')
        f=frontend(x,sr)
        if f is None:raise ValueError('silent labeled audio')
        X.append(f);y.append(label);groups.add(g);hashes.add(h)
    return X,y,groups,hashes

def train(train_path,validation_path,calibration_path,output,epochs=25,alpha=.1,hard=False):
    splits=[dataset(p) for p in (train_path,validation_path,calibration_path)];groups=set();hashes=set()
    for _,_,g,h in splits:
        if groups&g or hashes&h:raise ValueError('source or waveform overlap between splits')
        groups|=g;hashes|=h
    (X,y,_,_),(V,vy,_,_),(C,cy,_,_)=splits
    if set(cy)-set(y):raise ValueError('unknown calibration label')
    out=Path(output)
    if out.suffix.lower()!='.npz' or out.exists():raise ValueError('choose a new .npz file')
    trainer=fit_clips
    if hard:
        from training_v9 import fit_clips_hard
        trainer=fit_clips_hard
    m,names,hist=trainer(X,y,V,vy,epochs);t=temperature(logits(m,V),[names.index(a) for a in vy]);cp=softmax(logits(m,C)/t,axis=1);q=conformal_threshold(cp,[names.index(a) for a in cy],alpha)
    meta={'trainer':'balanced-hard-negative' if hard else 'v8-original','labels':names,'temperature':t,'q':q,'alpha':alpha,'groups':sorted(groups),'hashes':sorted(hashes),'history':hist,'parameters':sum(p.numel() for p in m.parameters()),'calibration_count':len(C)}
    np.savez_compressed(out,metadata=np.array(json.dumps(meta)),**{k:v.numpy() for k,v in m.state_dict().items()});return meta

def load(path):
    with ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>32*1024*1024:raise ValueError('model exceeds size limit')
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(str(a['metadata']));names=meta['labels']
        if not 2<=len(names)<=200 or len(set(names))!=len(names) or any(not isinstance(s,str) or not s for s in names) or not 0<meta['temperature']<100 or not 0<=meta['q']<=1:raise ValueError('invalid metadata')
        m=ClipNet(len(names));state={}
        for k,v in m.state_dict().items():
            x=a[k];
            if x.shape!=tuple(v.shape) or not np.isfinite(x).all():raise ValueError('invalid tensor '+k)
            state[k]=torch.from_numpy(x).to(v.dtype)
        m.load_state_dict(state);m.eval()
    return m,meta

def evaluate(model_path,test_path):
    m,meta=load(model_path);X,y,g,h=dataset(test_path);names=meta['labels']
    if g&set(meta['groups']) or h&set(meta['hashes']):raise ValueError('test overlaps previous splits')
    if set(y)-set(names):raise ValueError('unknown test label')
    p=softmax(logits(m,X)/meta['temperature'],axis=1);r=summarize(p,[names.index(a) for a in y],meta['q']);r['warning']='Coverage assumptions require exchangeable in-domain calibration and test recordings; not an OOD guarantee.';return r

def classify_array(x,sr,model_path,*,_mono=None):
    """Use the original frontend and prediction path on already decoded PCM."""
    m,meta=load(model_path);f=frontend(x,sr,_mono=_mono)
    if f is None:return {'label':'unknown','reason':'silence'}
    p=softmax(logits(m,[f])[0]/meta['temperature']);names=meta['labels'];s=[n for n,include in zip(names,prediction_sets(p,meta['q'])) if include]
    return {'label':s[0] if len(s)==1 else 'unknown','top_prediction':names[int(p.argmax())],'prediction_set':s,'probabilities':dict(zip(names,p.astype(float).tolist())),'nominal_coverage':1-meta['alpha'],'warning':'Closed-set; coverage conditional on exchangeability, not a guarantee of correct individual predictions or unfamiliar-sound rejection.'}

def classify_file(media,model_path):
    x,sr=decode_media(media,max_seconds=20)
    return classify_array(x,sr,model_path)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--threads',type=int,default=2);sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('train');[a.add_argument(k) for k in ('train','validation','calibration','output')];a.add_argument('--epochs',type=int,default=25);a.add_argument('--alpha',type=float,default=.1);a.add_argument('--hard',action='store_true')
    a=sub.add_parser('evaluate');a.add_argument('model');a.add_argument('test');a=sub.add_parser('classify');a.add_argument('media');a.add_argument('model');a=p.parse_args();torch.set_num_threads(max(1,min(8,a.threads)))
    r=train(a.train,a.validation,a.calibration,a.output,a.epochs,a.alpha,a.hard) if a.cmd=='train' else evaluate(a.model,a.test) if a.cmd=='evaluate' else classify_file(a.media,a.model);print(json.dumps(r,allow_nan=False,indent=2))
if __name__=='__main__':main()
