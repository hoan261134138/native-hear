"""Independent source-only acoustic descriptors and regularized multi-resolution classifier."""
import numpy as np
from scipy import signal, fft, ndimage, linalg, spatial
from functools import lru_cache
from math import gcd
from pathlib import Path
from zipfile import ZipFile

@lru_cache(maxsize=16)
def melbank(sr,nfft,bands=40):
    hz=lambda m:700*np.expm1(m/1127)
    mel=lambda h:1127*np.log1p(h/700)
    edges=hz(np.linspace(mel(40),mel(sr*.48),bands+2))
    f=np.fft.rfftfreq(nfft,1/sr)
    a=np.maximum(0,np.minimum((f[None,:]-edges[:-2,None])/(edges[1:-1,None]-edges[:-2,None]),(edges[2:,None]-f[None,:])/(edges[2:,None]-edges[1:-1,None])))
    return a/np.maximum(a.sum(1,keepdims=True),1e-12)

def pool(a):
    return np.concatenate([a.mean(0),a.std(0),np.quantile(a,.1,axis=0),np.quantile(a,.9,axis=0)])
def describe(x,sr,*,_mono=None):
    x=np.asarray(x,float)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or not len(x) or x.shape[1] not in (1,2) or not np.isfinite(x).all() or not 8000<=sr<=192000:raise ValueError('invalid audio')
    if _mono is None:
        y=x.mean(1); rms=np.sqrt(np.mean(x*x,axis=0))
        if np.sqrt(np.mean(y*y))<.25*max(rms):y=x[:,int(rms.argmax())]
        if np.max(abs(y))<1e-8:return None
        y=signal.resample_poly(y,16000//gcd(sr,16000),sr//gcd(sr,16000))
    else:
        if _mono.input_peak<1e-8:return None
        y=_mono.samples
    y=y/max(np.sqrt(np.mean(y*y)),1e-8)
    result=[]
    for n,hop in [(400,160),(1024,320)]:
        nfft=2**int(np.ceil(np.log2(n))); ypad=np.pad(y,(0,max(0,n-len(y))))
        frames=np.lib.stride_tricks.sliding_window_view(ypad,n)[::hop]
        p=abs(fft.rfft(frames*signal.windows.hann(n,sym=False),n=nfft,axis=1))**2/n
        m=p@melbank(16000,nfft).T
        log=np.log(np.maximum(m,1e-8)); cep=fft.dct(log,type=2,axis=1,norm='ortho')[:,1:21]
        # PCEN-inspired local energy normalization; not a standard PCEN implementation.
        smooth=ndimage.uniform_filter1d(m,size=max(1,int(.4*16000/hop)),axis=0,mode='nearest')
        pcen=(m/(1e-6+smooth)**.8+2)**.5-2**.5
        d=np.diff(cep,axis=0,prepend=cep[:1]); flux=np.maximum(np.diff(log,axis=0,prepend=log[:1]),0)
        env=np.log(np.maximum(p.sum(1),1e-10)); f=np.fft.rfftfreq(nfft,1/16000)/8000
        norm=p/np.maximum(p.sum(1,keepdims=True),1e-12)
        cent=norm@f;spread=np.sqrt(np.sum(norm*(f[None,:]-cent[:,None])**2,axis=1))
        flat=np.exp(np.log(np.maximum(p,1e-12)).mean(1))/np.maximum(p.mean(1),1e-12)
        zcr=(np.signbit(frames[:,1:])!=np.signbit(frames[:,:-1])).mean(1)
        result.append(np.concatenate([pool(log),pool(cep),pool(d),pool(pcen),pool(flux),pool(np.stack([env,cent,spread,flat,zcr],1))]))
        v=np.column_stack([env,flux.mean(1),*[a.mean(1) for a in np.array_split(log,4,axis=1)]])
        mod=abs(fft.rfft(v-v.mean(0),axis=0))**2; mf=fft.rfftfreq(len(v),hop/16000)
        total=np.maximum(mod.sum(0),1e-12)
        result.append(np.concatenate([np.log1p(100*mod[(mf>=lo)&(mf<hi)].sum(0)/total) for lo,hi in [(0.25,1),(1,2),(2,4),(4,8),(8,16),(16,30)]]))
    return np.concatenate(result)
def fit(X,y,alpha=.3,gamma=1.0):
    X=np.asarray(X,float);y=np.asarray(y,str);labels=np.unique(y)
    if X.ndim!=2 or len(X)!=len(y) or len(labels)<2 or not np.isfinite(X).all():raise ValueError('invalid training')
    if not np.isfinite([alpha,gamma]).all() or alpha<=0 or gamma<=0:raise ValueError('invalid kernel parameters')
    mean=X.mean(0);sd=np.maximum(X.std(0),.05); z=np.clip((X-mean)/sd,-6,6)
    target=(y[:,None]==labels[None,:]).astype(float); target/=np.sqrt(target.sum(0))
    dist=spatial.distance.cdist(z,z,'sqeuclidean')/z.shape[1]
    K=np.exp(-gamma*dist); K+=alpha*np.eye(len(z))
    coef=linalg.solve(K,target,assume_a='pos')
    return {'mean':mean,'sd':sd,'z':z,'coef':coef,'labels':labels,'gamma':gamma,'alpha':alpha}
def scores(model,X):
    X=np.atleast_2d(X);z=np.clip((X-model['mean'])/model['sd'],-6,6)
    d=spatial.distance.cdist(z,model['z'],'sqeuclidean')/z.shape[1]
    return np.exp(-model['gamma']*d)@model['coef']
def predict(model,x,sr):
    f=describe(x,sr)
    if f is None:return {'label':'unknown','reason':'silence'}
    s=scores(model,f)[0]; i=int(s.argmax());rank=np.argsort(s)[::-1]
    return {'label':str(model['labels'][i]),'margin':float(s[rank[0]]-s[rank[1]]),'score':float(s[i]),'calibrated':False,'evidence':'locally trained acoustic kernel classifier'}
def save(model,path):
    np.savez_compressed(path,**model)
def load(path):
    with ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>64*1024*1024:raise ValueError('model too large')
    with np.load(path,allow_pickle=False) as a:m={k:a[k] for k in a.files}
    for k in ('mean','sd','z','coef','gamma','alpha'):
        if not np.isfinite(m[k]).all():raise ValueError('invalid model values')
    n,d=m['z'].shape
    if not 1<=n<=1000 or not 1<=d<=4096 or m['mean'].shape!=(d,) or m['sd'].shape!=(d,) or np.any(m['sd']<=0) or m['coef'].shape!=(n,len(m['labels'])) or len(m['labels'])<2 or m['gamma'].shape!=() or m['gamma']<=0:raise ValueError('invalid model shape')
    return m
