"""Original, locally initialized acoustic models. No model hubs or downloads."""
from __future__ import annotations
import math,itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import signal,optimize
from nativeear import audio
from temporalnet import frame_features

SR=16000

def features(x,sr):
    a=audio(x,sr); out=[]
    for ch in range(2):
        _,f,_=frame_features(a[:,min(ch,a.shape[1]-1)],sr)
        out.append(np.clip((f[:,32:64]+10)/8,0,2))
    return torch.tensor(np.concatenate(out,axis=1).T,dtype=torch.float32)

class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(64,64,5,padding=2*d,dilation=d,groups=64),nn.Conv1d(64,64,1),nn.GroupNorm(8,64),nn.GELU())
    def forward(self,x):return x+self.net(x)

class AcousticNet(nn.Module):
    def __init__(self,classes=1):
        super().__init__();self.stem=nn.Conv1d(64,64,1);self.blocks=nn.Sequential(*[Block(d) for d in (1,2,4,8)]);self.head=nn.Conv1d(64,classes,1);self.reconstruct=nn.Conv1d(64,64,1)
    def forward(self,x):
        z=self.blocks(self.stem(x));return z,self.head(z)

def _views(a,g):
    mask=torch.rand(a.shape,generator=g)<.25
    return (a.masked_fill(mask,0)+torch.randn(a.shape,generator=g)*.025),mask

def pretrain(clips,epochs=10,seed=0):
    if len(clips)<2 or not 1<=epochs<=500:raise ValueError('at least 2 local clips; epochs 1–500')
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);m=AcousticNet();opt=torch.optim.AdamW(m.parameters(),lr=.002);xs=[features(x,sr) for x,sr in clips];log=[]
    # Crop equal-length windows, within each batch; positives are two corruptions of the same window.
    n=min(200,min(x.shape[1] for x in xs))
    for ep in range(epochs):
        sums=[]
        for idx in torch.randperm(len(xs),generator=g).split(16):
            if len(idx)<2:continue
            a=torch.stack([xs[int(i)][:,int((s:=torch.randint(0,xs[int(i)].shape[1]-n+1,(1,),generator=g)).item()):int(s.item())+n] for i in idx]);v1,mask=_views(a,g);v2,_=_views(a,g);z1,_=m(v1);z2,_=m(v2)
            rec=((m.reconstruct(z1)-a).square()*mask).sum()/mask.sum().clamp_min(1)
            u=F.normalize(z1.mean(-1),dim=1);v=F.normalize(z2.mean(-1),dim=1);sim=u@v.T/.15;target=torch.arange(len(a));con=(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))/2;loss=rec+.1*con;opt.zero_grad();loss.backward();opt.step();sums.append([loss.item(),rec.item(),con.item()])
        if not sums:raise ValueError('no valid batches')
        log.append(dict(zip(('loss','masked_loss','contrastive_loss'),np.mean(sums,axis=0).tolist())))
    return m,log

def fit(clips,epochs=20,seed=0,pretrained=None):
    if not clips or not 1<=epochs<=500:raise ValueError('local annotated audio required; epochs 1–500')
    labels=sorted({e['label'] for _,_,ev in clips for e in ev});
    if not labels:raise ValueError('no annotated labels')
    torch.manual_seed(seed);m=AcousticNet(len(labels));
    if pretrained is not None:
        m.stem.load_state_dict(pretrained.stem.state_dict());m.blocks.load_state_dict(pretrained.blocks.state_dict())
    data=[]
    for x,sr,ev in clips:
        a=features(x,sr);y=torch.zeros(len(labels),a.shape[-1]);t=np.arange(a.shape[-1])*.01
        for e in ev:
            st,en=float(e['start_s']),float(e['end_s']);
            if not 0<=st<en<=len(x)/sr+1e-8:raise ValueError('invalid annotation')
            y[labels.index(e['label']),torch.from_numpy((t>=st)&(t<en))]=1
        data.append((a,y))
    opt=torch.optim.AdamW(m.parameters(),lr=.003);hist=[];g=torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        losses=[]
        for i in torch.randperm(len(data),generator=g):
            a,y=data[int(i)];_,p=m(a[None]);loss=F.binary_cross_entropy_with_logits(p[0],y);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        hist.append(float(np.mean(losses)))
    bank=torch.cat([a.T for a,_ in data],0); bank=bank[torch.linspace(0,len(bank)-1,min(len(bank),1024)).long()];all_frames=torch.cat([a.T for a,_ in data],0);dist=torch.cat([torch.cdist(chunk,bank).min(1).values for chunk in all_frames.split(512)]);radius=max(.65,float(torch.quantile(dist,.995))*1.8)
    return m,{'ood_bank':bank.tolist(),'ood_radius':radius,'labels':labels,'loss_history':hist,'training_clips':len(clips),'parameters':sum(p.numel() for p in m.parameters()),'scores_calibrated':False}

def infer(x,sr,model,meta,threshold=.6):
    if model is None:return {'status':'untrained','events':[]}
    a=audio(x,sr);model.eval()
    f=features(a,sr)
    with torch.no_grad():
        _,p=model(f[None]);p=p[0].sigmoid().numpy();bank=torch.tensor(meta['ood_bank'],dtype=f.dtype);dist=torch.cat([torch.cdist(chunk,bank).min(1).values for chunk in f.T.split(512)]).numpy()
    _,_,rms=frame_features(a,sr);rejected=(rms<1e-5)|(dist>meta['ood_radius']);p[:,rms<1e-5]=0;events=[]
    if rejected.mean()>.90:p[:]=0
    for j,lab in enumerate(meta['labels']):
        edges=np.diff(np.r_[False,p[j]>=threshold,False].astype(int))
        for s,e in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if e-s>=3 and s*.01<len(a)/sr and rejected[s:e].mean()<=.35:events.append({'label':lab,'start_s':s*.01,'end_s':min(e*.01,len(a)/sr),'score':float(p[j,s:e].mean())})
    return {'status':'local_model','events':sorted(events,key=lambda e:e['start_s']),'scores':p.tolist(),'rejected_frame_fraction':float(rejected.mean()),'scores_calibrated':False,'warning':'Closed local vocabulary; unknown audio may be misclassified; absence of event is not proof of absence.'}

class Separator(nn.Module):
    def __init__(self,sources=2):
        super().__init__();self.sources=sources;self.net=nn.Sequential(nn.Conv1d(257,64,1),nn.GELU(),nn.Conv1d(64,64,5,padding=2,groups=64),nn.Conv1d(64,64,1),nn.GELU(),nn.Conv1d(64,257*sources,1))
    def forward(self,x):return self.net(torch.log1p(x)).reshape(x.shape[0],self.sources,257,x.shape[-1]).softmax(1)

def _stft(x):return torch.stft(x,512,hop_length=128,window=torch.hann_window(512),return_complex=True,pad_mode='constant')
def _istft(x,n):return torch.istft(x,512,hop_length=128,window=torch.hann_window(512),length=n)

def train_separator(stems,epochs=10,seed=0):
    if not stems or not 1<=epochs<=500:raise ValueError('local aligned stems required')
    torch.manual_seed(seed);m=Separator(len(stems[0]));opt=torch.optim.AdamW(m.parameters(),lr=.004);data=[]
    for a in stems:
        a=torch.tensor(np.asarray(a),dtype=torch.float32)
        if a.ndim!=2 or a.shape[0]!=m.sources or not torch.isfinite(a).all() or a.shape[1]<512:raise ValueError('aligned finite mono stems [sources,samples]')
        st=_stft(a);mix=st.sum(0);data.append((mix,st))
    hist=[]
    for _ in range(epochs):
        ls=[]
        for mix,st in data:
            pred=m(mix.abs()[None])[0]*mix;loss=(pred-st).abs().mean();opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
        hist.append(float(np.mean(ls)))
    return m,hist

def separate(x,model):
    if model is None:raise ValueError('trained local separator required')
    a=np.asarray(x,dtype=np.float32)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError('mono finite waveform required')
    with torch.no_grad():st=_stft(torch.tensor(a));mask=model(st.abs()[None])[0];return _istft(mask*st,len(a)).numpy()

def mixit_loss(est,refs):
    # Exact two-mixture assignment for small output counts, differentiable through chosen minimum.
    if est.ndim!=2 or refs.shape!=(2,est.shape[1]) or not 2<=len(est)<=8:raise ValueError('2 references, 2–8 candidate sources')
    costs=[]
    for bits in itertools.product((0,1),repeat=len(est)):
        if not any(bits) or all(bits):continue
        mask=torch.tensor(bits,dtype=torch.bool,device=est.device);costs.append((torch.stack([est[~mask].sum(0),est[mask].sum(0)])-refs).square().mean())
    return torch.stack(costs).min()

def windows(x,sr,seconds=5,overlap=.5):
    a=audio(x,sr);n=round(seconds*sr);step=n-round(overlap*sr)
    if not 0<step<=n:raise ValueError('invalid window/overlap')
    for start in range(0,len(a),step):
        end=min(len(a),start+n);yield start/sr,a[start:end]
        if end==len(a):break

def event_metrics(expected,observed,tolerance=.05):
    if tolerance<=0:raise ValueError('positive tolerance required')
    n,m=len(expected),len(observed);cost=np.full((n+m,n+m),1e6);errors={}
    for i,a in enumerate(expected):
        for j,b in enumerate(observed):
            d=abs(a['start_s']-b['start_s']);end=abs(a['end_s']-b['end_s'])
            if a['label']==b['label'] and max(d,end)<=tolerance:cost[i,j]=d+end;errors[i,j]=d*1000
    for i in range(n):cost[i,m+i]=1
    for j in range(m):cost[n+j,j]=1
    cost[n:,m:]=0;ii,jj=optimize.linear_sum_assignment(cost);matched=[errors[i,j] for i,j in zip(ii,jj) if (i,j) in errors];tp=len(matched);fp=m-tp;fn=n-tp
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/m if m else None,'recall':tp/n if n else None,'f1':2*tp/(n+m) if n+m else None,'onset_mae_ms':float(np.mean(matched)) if matched else None}

def fit_preferences(pairs,epochs=100):
    if not pairs:raise ValueError('human-labeled pairs required')
    d=np.stack([np.asarray(a,float)-np.asarray(b,float) for a,b in pairs]);w=np.zeros(d.shape[1]);
    for _ in range(epochs):w+=.1*((1/(1+np.exp(np.clip(d@w,-40,40))))@d/len(d)-.01*w)
    return w

def preference_score(features,w):return float(np.asarray(features)@w)
