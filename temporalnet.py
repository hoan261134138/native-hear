"""Compact locally-trained temporal multi-label neural classifier. NumPy only ML."""
import numpy as np
from scipy import signal
from nativeear import audio


def frame_features(x,sr):
    x=audio(x,sr)
    if sr!=16000:
        from math import gcd
        g=gcd(sr,16000);x=signal.resample_poly(x,16000//g,sr//g,axis=0);sr=16000
    n=max(16,round(.04*sr));hop=max(1,round(.01*sr)); padded=np.pad(x,((n//2,n//2),(0,0)));frames=np.lib.stride_tricks.sliding_window_view(padded,n,axis=0)[::hop];spec=np.mean(abs(np.fft.rfft(frames*np.hanning(n),axis=-1))**2,axis=1)/(n*n);freq=np.fft.rfftfreq(n,1/sr);edges=np.geomspace(40,min(7600,sr/2),33); cols=[]
    for lo,hi in zip(edges[:-1],edges[1:]):cols.append(np.log10(np.maximum(spec[:,(freq>=lo)&(freq<hi)].sum(1),1e-10)))
    f=np.column_stack(cols); q=np.pad(f,((2,2),(0,0)),mode='edge');ctx=np.concatenate([q[i:i+len(f)] for i in (0,2,4)],axis=1);times=np.arange(len(f))*hop/sr;return times,ctx,np.sqrt(np.mean(frames**2,axis=(1,2)))


def train(clips,epochs=100,seed=42):
    xs=[]; targets=[]; labels=set()
    for x,sr,events in clips:
        times,f,rms=frame_features(x,sr);ev=[]
        for e in events:
            st,en=float(e['start_s']),float(e['end_s']);lab=e['label']
            if not isinstance(lab,str) or not lab or not 0<=st<en<=len(x)/sr+1e-8:raise ValueError('invalid annotation')
            labels.add(lab);ev.append((lab,st,en))
        xs.append(f);targets.append((times,ev))
    if not xs or not labels:raise ValueError('labeled clips required')
    labels=sorted(labels);x=np.vstack(xs);y=np.vstack([np.column_stack([np.logical_or.reduce([(t>=s)&(t<e) for l,s,e in ev if l==lab],axis=0) if any(l==lab for l,s,e in ev) else np.zeros(len(t),bool) for lab in labels]) for t,ev in targets]).astype(float)
    mu=x.mean(0);sd=np.maximum(x.std(0),.1);x=np.clip((x-mu)/sd,-8,8);rng=np.random.default_rng(seed);w=[rng.normal(0,.08,(x.shape[1],32)),np.zeros(32),rng.normal(0,.1,(32,len(labels))),np.zeros(len(labels))];m=[np.zeros_like(a) for a in w];v=[np.zeros_like(a) for a in w]
    for k in range(1,epochs+1):
        h=np.tanh(x@w[0]+w[1]);p=1/(1+np.exp(-np.clip(h@w[2]+w[3],-40,40)));d=(p-y)/len(x);dh=(d@w[2].T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@d,d.sum(0)]
        for i,g in enumerate(gs):m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;w[i]-=.01*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
    return {'version':1,'labels':labels,'mean':mu.tolist(),'scale':sd.tolist(),'weights':[a.tolist() for a in w],'training_frames':len(x),'training_clips':len(xs),'parameters':sum(a.size for a in w),'ood_radius':float(np.quantile(np.sqrt(np.mean(x*x,axis=1)),.99)*1.7)}


def predict(x,sr,model,threshold=.8):
    if model is None:return {'status':'untrained','frames':[],'events':[]}
    t,f,rms=frame_features(x,sr);z=(f-model['mean'])/model['scale'];w=[np.array(a) for a in model['weights']];p=1/(1+np.exp(-np.clip(np.tanh(np.clip(z,-8,8)@w[0]+w[1])@w[2]+w[3],-40,40))); valid=(rms>1e-5)&(np.sqrt(np.mean(z*z,axis=1))<=model['ood_radius']); active=(p>=threshold)&valid[:,None];frames=[{'time_s':float(t[i]),'labels':[l for j,l in enumerate(model['labels']) if active[i,j]],'scores':dict(zip(model['labels'],p[i].tolist())),'abstain':not bool(valid[i])} for i in range(len(t))];events=[]
    for j,l in enumerate(model['labels']):
        changes=np.diff(np.r_[False,active[:,j],False].astype(int));starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
        for a,b in zip(starts,ends):
            if b-a>=3:events.append({'label':l,'start_s':float(t[a]),'end_s':min(len(x)/sr,float(t[b-1]+.01)),'score':float(p[a:b,j].mean())})
    return {'status':'local_model','frames':frames,'events':sorted(events,key=lambda v:v['start_s']),'scores_calibrated':False,'warning':'Only locally trained labels; overlapping outputs are independent estimates, not proof of source separation.'}


def train_manifest(manifest,output,epochs=100):
    import json
    from pathlib import Path
    from nativeear import read_wav
    p=Path(manifest);clips=[]
    for item in json.loads(p.read_text(encoding='utf-8-sig')):
        x,sr=read_wav(p.parent/item['wav']);clips.append((x,sr,item['events']))
    model=train(clips,epochs=epochs);Path(output).write_text(json.dumps(model,allow_nan=False),encoding='utf-8');return {k:model[k] for k in ('labels','training_frames','training_clips','parameters')}
