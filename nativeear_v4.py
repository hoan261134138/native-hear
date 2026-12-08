"""Local-only training and inference. Model data uses non-pickled NPZ arrays."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from scipy.io import wavfile
from nativeear import read_wav,analyze
from nativeear_v3 import load_json,load_at_rate
import ear_v4 as e

def save_model(path,model,meta,kind):
    path=Path(path)
    if path.suffix!='.npz':raise ValueError('use .npz model path')
    payload={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()};payload['_metadata']=np.array(json.dumps({'kind':kind,'format':1,**meta},allow_nan=False))
    with path.open('wb') as f:np.savez_compressed(f,**payload)

def load_model(path):
    with np.load(path,allow_pickle=False) as p:
        meta=json.loads(str(p['_metadata'].item()));kind=meta['kind']
        if meta['format']!=1:raise ValueError('unknown model format')
        if kind=='events':m=e.AcousticNet(len(meta['labels']))
        elif kind=='encoder':m=e.AcousticNet()
        elif kind=='separator':m=e.Separator(len(meta['labels']))
        else:raise ValueError('unknown model kind')
        m.load_state_dict({k:torch.tensor(p[k]) for k in p.files if k!='_metadata'},strict=True)
    m.eval();return m,meta

def _clips(manifest,annotated=False):
    p=Path(manifest);out=[]
    for r in load_json(p):
        x,sr=read_wav(p.parent/r['wav']);
        if len(x)/sr>60:raise ValueError('split training audio to <=60s')
        out.append((x,sr,r['events']) if annotated else (x,sr))
    return out

def pretrain(manifest,output,epochs=10):
    m,log=e.pretrain(_clips(manifest),epochs);meta={'loss_history':log,'parameters':sum(p.numel() for p in m.parameters())};save_model(output,m,meta,'encoder');return meta

def train_events(manifest,output,epochs=20,encoder=None):
    initial=None
    if encoder:
        initial,md=load_model(encoder)
        if md['kind']!='encoder':raise ValueError('encoder checkpoint expected')
    m,meta=e.fit(_clips(manifest,True),epochs,pretrained=initial);save_model(output,m,meta,'events');return meta

def review_local(wav,model=None):
    x,sr=read_wav(wav)
    if len(x)/sr>60:raise ValueError('review limit 60s; split longer clips')
    m,meta=load_model(model) if model else (None,None)
    if meta and meta['kind']!='events':raise ValueError('event model required')
    learned=e.infer(x,sr,m,meta);learned.pop('scores',None)
    return {'measurements':analyze(x,sr),'learned':learned,'warning':'Audio only, not visual synchronization verification. No open-ended semantic knowledge.'}

def evaluate(manifest,model,tolerance=.05):
    m,meta=load_model(model)
    if meta['kind']!='events':raise ValueError('event model required')
    reports=[]
    for x,sr,events in _clips(manifest,True):reports.append(e.event_metrics(events,e.infer(x,sr,m,meta)['events'],tolerance))
    tp,fp,fn=[sum(r[k] for r in reports) for k in ('tp','fp','fn')];return {'clips':len(reports),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'onset_mae_ms':sum(r['tp']*(r['onset_mae_ms'] or 0) for r in reports)/tp if tp else None,'tolerance_s':tolerance,'warning':'Caller must ensure source-family-disjoint evaluation; no calibration or human listening implied.'}

def train_stems(manifest,output,epochs=10):
    p=Path(manifest);rows=load_json(p)
    if not rows:raise ValueError('stem manifest empty')
    labels=sorted(rows[0]);data=[]
    if not 2<=len(labels)<=8 or any(not l or not l.replace('_','').replace('-','').isalnum() for l in labels):raise ValueError('2–8 alphanumeric labels')
    for row in rows:
        if sorted(row)!=labels:raise ValueError('stem label mismatch')
        a=[load_at_rate(p.parent/row[l],16000).mean(1) for l in labels]
        if len({len(x) for x in a})!=1 or len(a[0])>16000*60:raise ValueError('stems must be aligned, same length, <=60s')
        data.append(np.stack(a))
    m,log=e.train_separator(data,epochs);meta={'labels':labels,'loss_history':log,'sample_rate':16000,'parameters':sum(p.numel() for p in m.parameters())};save_model(output,m,meta,'separator');return meta

def separate_file(wav,model,output):
    m,meta=load_model(model)
    if meta['kind']!='separator':raise ValueError('separator model required')
    x=load_at_rate(wav,16000)
    if len(x)>16000*60:raise ValueError('separation limit 60s')
    # Model trained on mono stems, use on each channel separately, not joint spatial separation.
    stems=np.stack([e.separate(x[:,i],m) for i in range(x.shape[1])],axis=-1);out=Path(output);out.mkdir(parents=True,exist_ok=False);files={}
    for label,a in zip(meta['labels'],stems):
        if not label or not label.replace('_','').replace('-','').isalnum():raise ValueError('unsafe stem label')
        p=out/(label+'.wav');wavfile.write(p,16000,a.astype(np.float32));files[label]=str(p)
    return {'files':files,'sample_rate':16000,'reconstruction_max_error':float(np.max(np.abs(stems.sum(0)-x))),'warning':'Additive consistency does not prove source separation accuracy.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=2);s=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('pretrain','train','train-stems'):
        q=s.add_parser(cmd);q.add_argument('manifest');q.add_argument('output');q.add_argument('--epochs',type=int,default=20)
        if cmd=='train':q.add_argument('--encoder')
    q=s.add_parser('review');q.add_argument('wav');q.add_argument('--model');q=s.add_parser('evaluate');q.add_argument('manifest');q.add_argument('model');q.add_argument('--tolerance',type=float,default=.05);q=s.add_parser('separate');q.add_argument('wav');q.add_argument('model');q.add_argument('output');a=p.parse_args();torch.set_num_threads(max(1,min(a.threads,12)))
    if a.cmd=='pretrain':r=pretrain(a.manifest,a.output,a.epochs)
    elif a.cmd=='train':r=train_events(a.manifest,a.output,a.epochs,a.encoder)
    elif a.cmd=='train-stems':r=train_stems(a.manifest,a.output,a.epochs)
    elif a.cmd=='evaluate':r=evaluate(a.manifest,a.model,a.tolerance)
    elif a.cmd=='separate':r=separate_file(a.wav,a.model,a.output)
    else:r=review_local(a.wav,a.model)
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=='__main__':main()
