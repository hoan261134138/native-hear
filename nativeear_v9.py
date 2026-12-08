"""Auditory multi-view model, training and calibrated inference, no pretrained weights."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from nativeear_v5 import decode_media
from acoustic_v7 import describe as spectral
from auditory_v9 import describe as auditory
from fusion_v9 import fit_models,predict_prob,conformal,distance

def data(path):
    p=Path(path);rows=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError('1–1000 manifest rows required')
    X=[];A=[];y=[];groups=set();hashes=set()
    for r in rows:
        g=r['source_id'];label=r['label']
        if not isinstance(g,str) or not g or not isinstance(label,str) or not label:raise ValueError('source_id and label required')
        x,sr=decode_media(p.parent/r['wav'],max_seconds=20);h=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.astype('<f4').tobytes()).hexdigest()
        if h in hashes:raise ValueError('duplicate waveform')
        a=auditory(x,sr);f=spectral(x,sr)
        if f is None or a is None:raise ValueError('silent labeled audio')
        X.append(f);A.append(a);y.append(label);groups.add(g);hashes.add(h)
    return np.stack(X),np.stack(A),np.asarray(y),groups,hashes

def train(train_path,validation_path,calibration_path,output,alpha=.1):
    if not 0<alpha<1:raise ValueError('invalid alpha')
    out=Path(output)
    if out.suffix.lower()!='.npz' or out.exists():raise ValueError('choose new .npz output')
    splits=[data(p) for p in (train_path,validation_path,calibration_path)];groups=set();hashes=set()
    for _,_,_,g,h in splits:
        if groups&g or hashes&h:raise ValueError('source or waveform overlap between splits')
        groups|=g;hashes|=h
    (X,A,y,_,_),(V,B,vy,_,_),(C,D,cy,_,_)=splits
    if not set(cy)<=set(y):raise ValueError('unseen calibration label')
    models,w,t,acc=fit_models(X,A,y,V,B,vy);labels=models[0]['labels'];p,_=predict_prob(models,w,t,C,D)
    q=conformal(p,np.searchsorted(labels,cy),alpha)
    # Heuristic distance alarm, calibrated from in-domain recordings only; no OOD guarantee.
    cutoff=float(np.quantile(distance(models[2],D),.95))*1.5+1e-8
    meta=dict(labels=labels.tolist(),weights=w.tolist(),temperature=t,q=q,alpha=alpha,distance_cutoff=cutoff,groups=sorted(groups),hashes=sorted(hashes),validation_accuracy=acc,counts=[len(X),len(V),len(C)],feature_sizes=[X.shape[1],A.shape[1]])
    arrays={f'm{i}_{k}':v for i,m in enumerate(models) for k,v in m.items() if k!='labels'}
    np.savez_compressed(out,metadata=np.array(json.dumps(meta)),**arrays)
    return meta

def load(path):
    with ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>128*1024*1024:raise ValueError('model exceeds size limit')
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(str(a['metadata']));labels=meta['labels'];w=np.asarray(meta['weights'],float)
        if not 2<=len(labels)<=200 or any(not isinstance(s,str) or not s for s in labels) or labels!=sorted(set(labels)) or w.shape!=(3,) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1) or not 0<meta['temperature']<100 or not 0<=meta['q']<=1 or not 0<meta['alpha']<1 or not 0<meta['distance_cutoff']<1e6:raise ValueError('invalid metadata')
        ms=[]
        for i in range(3):
            keys=('mean','sd','z','coef','gamma','alpha') if i<2 else ('mean','sd','z','ids')
            m={k:a[f'm{i}_{k}'] for k in keys};m['labels']=np.asarray(labels)
            if any(not np.isfinite(m[k]).all() for k in keys):raise ValueError('nonfinite model')
            n,d=m['z'].shape
            if not 1<=n<=1000 or not 1<=d<=4096 or m['mean'].shape!=(d,) or m['sd'].shape!=(d,) or np.any(m['sd']<=0):raise ValueError('invalid model shape')
            if i<2:
                if m['coef'].shape!=(n,len(labels)) or m['gamma'].shape!=() or m['gamma']<=0 or m['alpha'].shape!=() or m['alpha']<=0:raise ValueError('invalid kernel')
            elif m['ids'].shape!=(n,) or set(m['ids'])!=set(range(len(labels))):raise ValueError('invalid memory')
            ms.append(m)
        if ms[1]['z'].shape!=ms[2]['z'].shape:raise ValueError('incompatible auditory dimensions')
    return ms,meta

def evaluate(model_path,test_path):
    ms,m=load(model_path);X,A,y,g,h=data(test_path)
    if g&set(m['groups']) or h&set(m['hashes']):raise ValueError('evaluation overlaps training/validation/calibration')
    labels=np.array(m['labels']);ix=np.searchsorted(labels,y)
    if not set(y)<=set(labels):raise ValueError('unseen test label')
    p,parts=predict_prob(ms,m['weights'],m['temperature'],X,A);s=1-p<=m['q']+1e-12;ood=distance(ms[2],A)>m['distance_cutoff'];accept=(s.sum(1)==1)&~ood;correct=p.argmax(1)==ix
    return dict(count=len(y),top1_accuracy=float(correct.mean()),component_top1=[float((a.argmax(1)==ix).mean()) for a in parts],prediction_set_coverage=float(s[np.arange(len(y)),ix].mean()),accepted_fraction=float(accept.mean()),accepted_accuracy=float((s.argmax(1)[accept]==ix[accept]).mean()) if accept.any() else None,unknown_count=int((~accept).sum()),warning='Conformal coverage assumes exchangeable in-domain data; distance alarm is heuristic, not validated open-set detection.')

def classify_array(x,sr,model_path,*,_mono=None):
    """Use the original frontend and prediction path on already decoded PCM."""
    ms,m=load(model_path);a=auditory(x,sr,_mono=_mono);f=spectral(x,sr,_mono=_mono)
    if f is None or a is None:return {'label':'unknown','reason':'silence'}
    p,parts=predict_prob(ms,m['weights'],m['temperature'],f,a);p=p[0];labels=m['labels'];s=[n for n,v in zip(labels,p) if 1-v<=m['q']+1e-12];d=float(distance(ms[2],a)[0]);ood=d>m['distance_cutoff']
    return dict(label=s[0] if len(s)==1 and not ood else 'unknown',top_prediction=labels[int(p.argmax())],prediction_set=s,probabilities=dict(zip(labels,p.tolist())),components={k:labels[int(v[0].argmax())] for k,v in zip(('spectral_kernel','auditory_kernel','exemplar_memory'),parts)},fusion_weights=m['weights'],distance=d,distance_alarm=ood,nominal_coverage=1-m['alpha'],warning='Closed-set scores; coverage assumes exchangeable in-domain data. Distance alarm is heuristic.')

def classify_file(media,model_path):
    x,sr=decode_media(media,max_seconds=20)
    return classify_array(x,sr,model_path)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('train');[a.add_argument(k) for k in ('train','validation','calibration','output')];a.add_argument('--alpha',type=float,default=.1)
    a=sub.add_parser('evaluate');a.add_argument('model');a.add_argument('test');a=sub.add_parser('classify');a.add_argument('media');a.add_argument('model');a=p.parse_args()
    r=train(a.train,a.validation,a.calibration,a.output,a.alpha) if a.cmd=='train' else evaluate(a.model,a.test) if a.cmd=='evaluate' else classify_file(a.media,a.model);print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
