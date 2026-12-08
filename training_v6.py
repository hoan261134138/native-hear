"""Local real-data training with explicit source-family and decoded-audio split checks."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.io import wavfile
from nativeear_v5 import decode_media
from blind_eval import events, _read, _write, prepare, predict, score

def inspect_manifest(path):
    p=Path(path);rows=_read(p)
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError('1–1000 annotated clips required')
    families=set();hashes=set();labels=set();result=[]
    for r in rows:
        sid=r.get('source_id');
        if not isinstance(sid,str) or not sid:raise ValueError('source_id required for each recording')
        x,sr=decode_media(p.parent/r['wav']);h=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.astype('<f4').tobytes()).hexdigest()
        if h in hashes:raise ValueError('duplicate decoded audio within split')
        truth=events(r['events'],len(x)/sr);families.add(sid);hashes.add(h);labels.update(e['label'] for e in truth);result.append({'wav':str((p.parent/r['wav']).resolve()),'source_id':sid,'events':truth})
    return result,families,hashes,labels

def check_splits(train,test):
    a,af,ah,al=inspect_manifest(train);b,bf,bh,bl=inspect_manifest(test)
    if af&bf:raise ValueError('source families shared across train and test')
    if ah&bh:raise ValueError('exact decoded audio shared across train and test')
    if not al:raise ValueError('training labels required')
    return {'train_clips':len(a),'test_clips':len(b),'train_families':len(af),'test_families':len(bf),'train_labels':sorted(al),'unseen_test_labels':sorted(bl-al),'warning':'Declared families and exact PCM only; altered or mislabeled near-duplicates can still leak.'}

def run(train,test,output,epochs=20,pretrain_epochs=10):
    if not 1<=epochs<=200 or not 0<=pretrain_epochs<=200:raise ValueError('epoch limit')
    import torch
    from nativeear_v4 import train_events,pretrain
    torch.set_num_threads(2);validation=check_splits(train,test);a,*_=inspect_manifest(train);out=Path(output);out.mkdir(parents=True,exist_ok=False);td=out/'train';td.mkdir();rows=[]
    for i,r in enumerate(a):
        x,sr=decode_media(r['wav']);name=f'{i:05d}.wav';wavfile.write(td/name,sr,x.astype('float32'));rows.append({'wav':name,'events':r['events']})
    manifest=td/'manifest.json';_write(manifest,rows);encoder=out/'encoder.npz' if pretrain_epochs else None
    if encoder:pretrain(manifest,encoder,pretrain_epochs)
    model=out/'events.npz';meta=train_events(manifest,model,epochs,encoder);pack=out/'blind';prepare(test,pack);pred=out/'predictions.json';predict(pack/'public'/'manifest.json',model,pred);key=_read(pack/'private'/'answer_key.json');p=_read(pred);report={'validation':validation,'model_parameters':meta['parameters'],'results':{str(t):score(key,p,t) for t in (1/60,.05,.1)},'warning':'Do not tune on this test set; a new holdout is needed after tuning.'};_write(out/'evaluation.json',report);return report

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('check');q.add_argument('train');q.add_argument('test');q=s.add_parser('run');q.add_argument('train');q.add_argument('test');q.add_argument('output');q.add_argument('--epochs',type=int,default=20);q.add_argument('--pretrain-epochs',type=int,default=10);a=p.parse_args();print(json.dumps(check_splits(a.train,a.test) if a.cmd=='check' else run(a.train,a.test,a.output,a.epochs,a.pretrain_epochs),indent=2,allow_nan=False))
if __name__=='__main__':main()
