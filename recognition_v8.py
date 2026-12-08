"""CPU-sized clip classifier: log-mel + PCEN, separable 2D CNN, attentive pooling.
Original implementation; all parameters initialized locally. No model downloads.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import signal, fft, optimize, special
from acoustic_v7 import melbank
from nativeear import audio

SR=16000; BANDS=48; HOP=320; NFFT=1024

def frontend(x,sr,*,_mono=None):
    a=audio(x,sr)
    if _mono is None:
        y=a.mean(1); rms=np.sqrt(np.mean(a*a,axis=0))
        if np.sqrt(np.mean(y*y)) < .25*max(rms):y=a[:,int(rms.argmax())]
        if np.max(abs(y))<1e-8:return None
        if len(y)>sr*20:raise ValueError('clip exceeds 20 seconds')
        g=math.gcd(sr,SR);y=signal.resample_poly(y,SR//g,sr//g)
    else:
        if _mono.input_peak<1e-8:return None
        if len(a)>sr*20:raise ValueError('clip exceeds 20 seconds')
        y=_mono.samples
    y=y/max(np.sqrt(np.mean(y*y)),1e-8)
    y=np.pad(y,(0,max(0,640-len(y))))
    frames=np.lib.stride_tricks.sliding_window_view(y,640)[::HOP]
    power=np.abs(fft.rfft(frames*signal.windows.hann(640,sym=False),n=NFFT,axis=1))**2/640
    m=np.maximum(power@melbank(SR,NFFT,BANDS).T,1e-8)
    # Causal one-pole smoother; initialize with first frame, avoiding startup impulse.
    b=1-math.exp(-HOP/(SR*.4));smooth,_=signal.lfilter([b],[1,-(1-b)],m,axis=0,zi=((1-b)*m[0])[None,:])
    pcen=np.sqrt(m/(1e-6+smooth)**.8+2)-math.sqrt(2)
    log=np.clip((np.log(m)+5)/5,-4,4)
    return torch.tensor(np.stack([log,np.clip(pcen,0,8)],axis=0).transpose(0,2,1),dtype=torch.float32)

class Separable(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(a,a,3,padding=1,groups=a,bias=False),nn.Conv2d(a,b,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
    def forward(self,x):return self.net(x)

class ClipNet(nn.Module):
    def __init__(self,classes):
        super().__init__();self.stem=nn.Sequential(nn.Conv2d(2,24,3,padding=1,bias=False),nn.GroupNorm(4,24),nn.SiLU());self.blocks=nn.Sequential(Separable(24,32),nn.MaxPool2d((2,1)),Separable(32,48),nn.MaxPool2d((2,1)),Separable(48,64),nn.MaxPool2d((2,1)),Separable(64,64));self.proj=nn.Conv1d(64*6,96,1);self.att=nn.Conv1d(96,1,1);self.embed=nn.Sequential(nn.Linear(192,96),nn.LayerNorm(96),nn.SiLU());self.head=nn.Linear(96,classes)
    def forward(self,x,lengths):
        # Batch by equal frame count during training/inference to avoid padding effects.
        z=self.blocks(self.stem(x));z=F.silu(self.proj(z.flatten(1,2)));mask=torch.arange(z.shape[-1],device=z.device)[None,:]<lengths[:,None]
        w=self.att(z).squeeze(1).masked_fill(~mask,-1e9).softmax(-1)
        avg=(z*w[:,None,:]).sum(-1); mx=z.masked_fill(~mask[:,None,:],-1e9).amax(-1)
        e=self.embed(torch.cat([avg,mx],1));return self.head(e),F.normalize(e,dim=-1),w

def supervised_contrast(z,y):
    # Exclude self comparisons; anchors without same-class peers contribute nothing.
    sim=z@z.T/.15;eye=torch.eye(len(z),dtype=torch.bool,device=z.device);pos=(y[:,None]==y[None,:])&~eye; valid=pos.any(1)
    if not valid.any():return z.sum()*0
    den=torch.logsumexp(sim.masked_fill(eye,-1e9),dim=1);logp=sim-den[:,None];return -(logp.masked_fill(~pos,0).sum(1)/pos.sum(1).clamp_min(1))[valid].mean()

def augment(x,g):
    x=x.clone();f=int(torch.randint(0,7,(1,),generator=g));t=int(torch.randint(0,min(16,x.shape[-1])+1,(1,),generator=g))
    if f:
        start=int(torch.randint(0,x.shape[-2]-f+1,(1,),generator=g));x[:,:,start:start+f,:]=0
    if t:
        start=int(torch.randint(0,x.shape[-1]-t+1,(1,),generator=g));x[:,:,:,start:start+t]=0
    return x+torch.randn(x.shape,generator=g)*.015

def logits(model,features):
    model.eval();out=[]
    with torch.inference_mode():
        for a in features:
            if a is None:raise ValueError('silent data')
            p,_,_=model(a[None],torch.tensor([a.shape[-1]]));out.append(p[0].numpy())
    return np.stack(out)

def fit_clips(train,labels,validation,val_labels,epochs=25,seed=12):
    if not 1<=epochs<=200 or len(train)<4 or len(validation)<2:raise ValueError('insufficient data or epochs')
    names=sorted(set(labels));index={s:i for i,s in enumerate(names)}
    if len(names)<2 or set(val_labels)-set(names) or any(x is None for x in train+validation):raise ValueError('invalid classes or silent audio')
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);m=ClipNet(len(names));opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    y=torch.tensor([index[s] for s in labels]);vy=np.array([index[s] for s in val_labels]);counts=torch.bincount(y,minlength=len(names)).float();weights=(counts.mean()/counts).sqrt();hist=[];best=-1;state=None
    # Group equal durations, avoiding padding and preserving physical time scale.
    groups={}
    for i,x in enumerate(train):groups.setdefault(x.shape[-1],[]).append(i)
    for ep in range(epochs):
        m.train();losses=[]
        for group in groups.values():
            for ids in torch.tensor(group)[torch.randperm(len(group),generator=g)].split(8):
                batch=torch.stack([train[int(i)] for i in ids]);target=y[ids];a=augment(batch,g);l=torch.full((len(batch),),batch.shape[-1]);p,z,_=m(a,l);loss=F.cross_entropy(p,target,weight=weights,label_smoothing=.05)+.12*supervised_contrast(z,target);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
        vp=logits(m,validation);acc=float((vp.argmax(1)==vy).mean());nll=float(np.mean(special.logsumexp(vp,axis=1)-vp[np.arange(len(vy)),vy]));key=(acc,-nll)
        hist.append({'epoch':ep+1,'loss':float(np.mean(losses)),'validation_accuracy':acc,'validation_nll':nll})
        if state is None or key>best:best=key;state={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(state);m.eval();return m,names,hist

def temperature(logit,y):
    l=np.asarray(logit,float);y=np.asarray(y,int)
    if l.ndim!=2 or len(l)!=len(y) or len(y)<2 or not np.isfinite(l).all() or np.any((y<0)|(y>=l.shape[1])):raise ValueError('invalid validation logits')
    def loss(t):
        z=l/np.exp(t);return float(np.mean(special.logsumexp(z,axis=1)-z[np.arange(len(y)),y]))
    return float(np.exp(optimize.minimize_scalar(loss,bounds=(-3,3),method='bounded').x))

def conformal_threshold(prob,y,alpha=.1):
    p=np.asarray(prob,float);y=np.asarray(y,int)
    if not 0<alpha<1 or p.ndim!=2 or len(p)!=len(y) or not len(y) or np.any((y<0)|(y>=p.shape[1])) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(1),1):raise ValueError('invalid calibration data')
    a=1-p[np.arange(len(y)),y];k=math.ceil((len(a)+1)*(1-alpha))
    return float(np.sort(a)[k-1]) if k<=len(a) else 1.

def prediction_sets(prob,q):
    return np.asarray(1-np.asarray(prob)<=q+1e-12,bool)

def summarize(prob,y,q):
    p=np.asarray(prob);y=np.asarray(y);sets=prediction_sets(p,q);one=sets.sum(1)==1;chosen=sets.argmax(1)
    return {'count':len(y),'top1_accuracy':float((p.argmax(1)==y).mean()),'set_coverage':float(sets[np.arange(len(y)),y].mean()),'average_set_size':float(sets.sum(1).mean()),'singleton_fraction':float(one.mean()),'singleton_accuracy':float((chosen[one]==y[one]).mean()) if one.any() else None}
