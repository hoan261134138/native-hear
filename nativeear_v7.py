"""Local clip-category classification using the v7 acoustic front end (no pretrained weights)."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from nativeear_v5 import decode_media
from acoustic_v7 import describe,fit,scores,save,load,predict

def data(path):
    p=Path(path); rows=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError('1–1000 clip rows required')
    X=[]; y=[]; groups=set(); hashes=set()
    for r in rows:
        source=r['source_id'];label=r['label']
        if not isinstance(source,str) or not source or not isinstance(label,str) or not label:raise ValueError('source_id and label required')
        x,sr=decode_media(p.parent/r['wav'],max_seconds=20);h=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.astype('<f4').tobytes()).hexdigest()
        if h in hashes:raise ValueError('duplicate waveform')
        f=describe(x,sr)
        if f is None:raise ValueError('silent training/evaluation clip')
        X.append(f);y.append(label);groups.add(source);hashes.add(h)
    return np.stack(X),np.asarray(y),groups,hashes

def train(train_path,validation_path,output):
    X,y,g,h=data(train_path);V,vy,vg,vh=data(validation_path)
    if g&vg or h&vh:raise ValueError('train/validation source overlap')
    if set(vy)-set(y):raise ValueError('unseen validation labels')
    candidates=[]
    for alpha in (.1,.3,1.):
        for gamma in (.3,1.,3.):
            m=fit(X,y,alpha,gamma);a=float(np.mean(m['labels'][scores(m,V).argmax(1)]==vy));candidates.append((a,alpha,gamma,m))
    a,alpha,gamma,m=max(candidates,key=lambda x:x[0]);out=Path(output)
    if out.suffix.lower()!='.npz' or out.exists():raise ValueError('use a new .npz output path')
    # Persist split identifiers for later leakage checks, not training audio.
    m['seen_groups']=np.array(sorted(g|vg));m['seen_hashes']=np.array(sorted(h|vh))
    save(m,out);return {'training_clips':len(X),'validation_clips':len(V),'validation_accuracy':a,'alpha':alpha,'gamma':gamma,'features':X.shape[1],'labels':m['labels'].tolist()}

def evaluate(model_path,test_path):
    m=load(model_path);X,y,g,h=data(test_path)
    if 'seen_groups' not in m or 'seen_hashes' not in m:raise ValueError('model missing split provenance')
    if g&set(m['seen_groups']) or h&set(m['seen_hashes']):raise ValueError('evaluation overlaps training/validation')
    pred=m['labels'][scores(m,X).argmax(1)];return {'count':len(y),'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),'rows':[{'label':str(a),'prediction':str(b)} for a,b in zip(y,pred)],'warning':'Closed-set top prediction, not calibrated; source identities are caller-declared.'}

def classify_file(media,model_path):
    x,sr=decode_media(media,max_seconds=20);return predict(load(model_path),x,sr)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('train');q.add_argument('train');q.add_argument('validation');q.add_argument('output')
    q=s.add_parser('evaluate');q.add_argument('model');q.add_argument('test')
    q=s.add_parser('classify');q.add_argument('media');q.add_argument('model');a=p.parse_args()
    r=train(a.train,a.validation,a.output) if a.cmd=='train' else evaluate(a.model,a.test) if a.cmd=='evaluate' else classify_file(a.media,a.model)
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
