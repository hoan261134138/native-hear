"""Batch D: bounded learnable spectral filterbank, acoustic codebook and masked token objective.
No automatic fitting or downloads. Token IDs are acoustic clusters, not words or sound labels.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import signal
from nativeear import audio
SR=16000; WIN=400; HOP=160; NFFT=512

def waveform(x,sr,*,_mono=None):
    a=audio(x,sr)
    if len(a)>20*sr:raise ValueError('maximum 20 seconds')
    if _mono is not None:return torch.from_numpy(_mono.samples.astype(np.float32))
    y=a.mean(1);r=np.sqrt(np.mean(a*a,axis=0))
    if np.sqrt(np.mean(y*y))<.25*max(r):y=a[:,int(r.argmax())]
    g=math.gcd(sr,SR);y=signal.resample_poly(y,SR//g,sr//g)
    return torch.as_tensor(np.asarray(y,dtype=np.float32))

class AuditoryFrontend(nn.Module):
    """Frequency-domain Gaussian energy filters; centers and widths are learnable.
    Inspired by LEAF/SincNet constraints, not their time-domain implementations.
    """
    def __init__(self,bands=32):
        super().__init__()
        if not 8<=bands<=96:raise ValueError('8–96 bands required')
        self.bands=bands
        centers=700*torch.expm1(torch.linspace(math.log1p(80/700),math.log1p(7300/700),bands))
        self.center_raw=nn.Parameter(torch.logit((centers-40)/7520))
        width=(centers*.14+55).clamp(35,1200)
        self.width_raw=nn.Parameter(torch.logit(((width-30)/1470).clamp(.001,.999)))
        self.register_buffer('freq',torch.fft.rfftfreq(NFFT,1/SR));self.register_buffer('window',torch.hann_window(WIN))
    def parameters_hz(self):
        return 40+7520*self.center_raw.sigmoid(),30+1470*self.width_raw.sigmoid()
    def bank(self):
        c,w=self.parameters_hz();a=torch.exp(-.5*((self.freq[None,:]-c[:,None])/w[:,None])**2)
        return a/a.sum(1,keepdim=True).clamp_min(1e-12)
    def forward(self,y):
        if y.ndim!=2 or not 1<=y.shape[1]<=20*SR or not torch.is_floating_point(y) or not torch.isfinite(y).all():raise ValueError('finite B x samples waveform required')
        y=F.pad(y,(0,max(0,WIN-y.shape[1])))
        frames=y.unfold(1,WIN,HOP);p=torch.fft.rfft(frames*self.window,n=NFFT).abs().square()/WIN
        energy=p@self.bank().T
        return torch.log1p(100*energy)

class AcousticTokenizer(nn.Module):
    def __init__(self,bands=32,dim=48):
        super().__init__()
        if not 8<=dim<=128:raise ValueError('8–128 embedding dimensions required')
        self.front=AuditoryFrontend(bands);self.dim=dim
        # Local 5-frame context; no cross-clip state.
        self.encoder=nn.Sequential(nn.Conv1d(bands,dim,5,padding=2),nn.GELU(),nn.Conv1d(dim,dim,1),nn.GroupNorm(1,dim))
    def forward(self,y):
        x=self.front(y);return F.normalize(self.encoder(x.transpose(1,2)).transpose(1,2),dim=-1,eps=1e-8)

def validate_codebook(c,dim):
    if c.ndim!=2 or not 2<=len(c)<=1024 or c.shape[1]!=dim or not torch.isfinite(c).all():raise ValueError('invalid acoustic codebook')
    if (c.norm(dim=1)<1e-8).any():raise ValueError('zero codebook center')
    return F.normalize(c,dim=-1)

def quantize(z,centers):
    if z.ndim!=3 or not torch.isfinite(z).all():raise ValueError('invalid frame embeddings')
    c=validate_codebook(centers,z.shape[-1]);s=F.normalize(z,dim=-1)@c.T
    best,ids=s.max(-1);return ids,1-best.clamp(-1,1)

def codebook_fit(embeddings,k=64,iterations=25,seed=0):
    """Explicit optional future fitting operation; not called by inference or tests."""
    x=np.asarray(embeddings,dtype=np.float64)
    if x.ndim!=2 or not 2<=k<=min(1024,len(x)) or len(x)>200000 or not 1<=iterations<=100 or not np.isfinite(x).all():raise ValueError('invalid fitting data')
    n=np.linalg.norm(x,axis=1)
    if np.any(n<1e-8):raise ValueError('zero embeddings')
    x=x/n[:,None];rng=np.random.default_rng(seed);c=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(iterations):
        idx=np.concatenate([(a@c.T).argmax(1) for a in np.array_split(x,max(1,math.ceil(len(x)/2048)))])
        sums=np.zeros_like(c);np.add.at(sums,idx,x);norm=np.linalg.norm(sums,axis=1);empty=norm<1e-8;sums[empty]=x[rng.choice(len(x),empty.sum(),replace=False)];c=sums/np.linalg.norm(sums,axis=1)[:,None]
    return c.astype(np.float32)

class MaskedTokenPredictor(nn.Module):
    def __init__(self,dim=48,tokens=64):
        super().__init__();self.mask=nn.Parameter(torch.zeros(dim));self.context=nn.Sequential(nn.Conv1d(dim,dim,5,padding=2),nn.GELU(),nn.Conv1d(dim,dim,5,padding=4,dilation=2),nn.GELU(),nn.Conv1d(dim,tokens,1))
    def forward(self,z,mask):
        if z.ndim!=3 or mask.shape!=z.shape[:2] or mask.dtype!=torch.bool:raise ValueError('invalid token mask')
        a=torch.where(mask[...,None],self.mask,z);return self.context(a.transpose(1,2)).transpose(1,2)

def masked_objective(predictor,z,centers,mask):
    if not mask.any():raise ValueError('at least one masked frame required')
    ids,_=quantize(z.detach(),centers.detach());p=predictor(z,mask)
    return F.cross_entropy(p[mask],ids[mask])

def token_report(model,x,sr,centers,*,_mono=None):
    y=waveform(x,sr,_mono=_mono)
    if float(y.abs().max())<1e-8:return {'status':'silence','tokens':[]}
    model.eval()
    with torch.inference_mode():
        z=model(y[None]);ids,d=quantize(z,centers);ids=ids[0].tolist();d=d[0].tolist()
    counts=np.bincount(ids,minlength=len(centers));p=counts[counts>0]/len(ids)
    return {'status':'acoustic_tokens','frame_hop_s':HOP/SR,'window_s':WIN/SR,'tokens':[{'frame':i,'center_s':(i*HOP+WIN/2)/SR,'token':k,'cosine_distance':float(v)} for i,(k,v) in enumerate(zip(ids,d))],'used_codes':int((counts>0).sum()),'perplexity':float(np.exp(-np.sum(p*np.log(p)))),'warning':'Token IDs are codebook-relative acoustic clusters, not semantic labels. Short clips may be zero-padded.'}
