"""Batch F primitives: stereo-consistent source masks and permutation-invariant loss.
No training or model loading is triggered by import. Consistency does not prove separation.
"""
import itertools
import numpy as np
import torch
from torch.nn import functional as F

def shared_masks(wave,model):
    """wave is float32 [channels,samples] at 16 kHz; model is caller supplied.
    One mask per source is applied to both channels, preserving complex phase.
    """
    if wave.ndim!=2 or wave.shape[0] not in (1,2) or not 1<=wave.shape[1]<=320000 or not torch.is_floating_point(wave) or not torch.isfinite(wave).all():raise ValueError('finite mono/stereo waveform <=20 seconds required')
    win=torch.hann_window(512,device=wave.device,dtype=wave.dtype);n=wave.shape[-1]
    st=torch.stft(wave,512,hop_length=128,window=win,return_complex=True,pad_mode='constant')
    energy=st.abs().square().mean(0).sqrt();m=model(energy[None])[0]
    if m.ndim!=3 or not 2<=m.shape[0]<=8 or m.shape[1:]!=st.shape[1:] or not torch.isfinite(m).all() or (m<0).any():raise ValueError('invalid separation masks')
    total=m.sum(0,keepdim=True);m=torch.where(total>1e-10,m/total.clamp_min(1e-10),torch.full_like(m,1/m.shape[0]))
    estimates=m[:,None]*st[None];s,c,f,t=estimates.shape
    stems=torch.istft(estimates.reshape(s*c,f,t),512,hop_length=128,window=win,length=n).reshape(s,c,n)
    # Numerical consistency projection, equally shared across sources.
    return stems+(wave-stems.sum(0))[None]/s

def si_sdr(estimate,target,eps=1e-8):
    if estimate.shape!=target.shape or estimate.shape[-1]<2:raise ValueError('aligned waveforms required')
    a=estimate-estimate.mean(-1,keepdim=True);b=target-target.mean(-1,keepdim=True)
    power=b.square().sum(-1,keepdim=True)
    if (power<eps).any():raise ValueError('SI-SDR undefined for silent or constant targets')
    projection=(a*b).sum(-1,keepdim=True)*b/power.clamp_min(eps);error=a-projection
    return 10*torch.log10((projection.square().sum(-1)+eps)/(error.square().sum(-1)+eps))

def pit_loss(est,target):
    """Permutation-invariant negative SI-SDR, 2–5 sources. Objective only."""
    if est.ndim!=2 or target.shape!=est.shape or not 2<=len(est)<=5 or not torch.isfinite(est).all() or not torch.isfinite(target).all():raise ValueError('2–5 aligned finite mono stems required')
    n=len(est);cost=-si_sdr(est[:,None,:].expand(n,n,-1),target[None,:,:].expand(n,n,-1));perm=torch.tensor(list(itertools.permutations(range(n))),device=est.device);row=torch.arange(n,device=est.device);return cost[row,perm].mean(1).min()

def mixture_pair_objective(model,first,second):
    """MixIT-style two-reference objective for two independent aligned mixtures.
    No optimizer, no parameter updates; caller controls future training.
    """
    from ear_v4 import mixit_loss
    if first.ndim!=1 or first.shape!=second.shape or not torch.isfinite(first).all() or not torch.isfinite(second).all():raise ValueError('two equal length finite mono mixtures required')
    estimates=shared_masks((first+second)[None],model)[:,0]
    return mixit_loss(estimates,torch.stack([first,second]))

def stem_report(wave,stems):
    """Read-only measurements; no semantic source or quality claims."""
    a=np.asarray(wave,float);s=np.asarray(stems,float)
    if s.ndim!=3 or a.ndim!=2 or s.shape[1:]!=a.shape or not np.isfinite(a).all() or not np.isfinite(s).all():raise ValueError('invalid stems')
    return {'sources':len(s),'channels':a.shape[0],'reconstruction_max_error':float(np.max(np.abs(s.sum(0)-a))),'source_rms':[float(np.sqrt(np.mean(v*v))) for v in s],'warning':'Additive reconstruction is not evidence that sources are correctly separated.'}
