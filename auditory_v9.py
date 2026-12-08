"""Independent cochlear-inspired ERB filterbank and envelope modulation descriptors.
Not a physiological hearing simulation or exact wavelet scattering implementation.
"""
from functools import lru_cache
from math import gcd
import numpy as np
from scipy import signal, fft, ndimage
from nativeear import audio
SR=16000
BANDS=32
HOP=160

@lru_cache(maxsize=8)
def erb_bank(sr=SR,nfft=2048,bands=BANDS):
    if not 4<=bands<=96 or not 8000<=sr<=192000 or nfft<256:raise ValueError('invalid filterbank')
    erb=lambda f:21.4*np.log10(1+.00437*f)
    hz=lambda e:(10**(e/21.4)-1)/.00437
    center=hz(np.linspace(erb(60),erb(.45*sr),bands));bw=1.019*24.7*(1+.00437*center)
    f=np.fft.rfftfreq(nfft,1/sr)
    # Magnitude-squared response of a fourth-order complex gammatone idealization.
    w=(1+((f[None,:]-center[:,None])/bw[:,None])**2)**-4
    w/=np.maximum(w.sum(1,keepdims=True),1e-20)
    w.setflags(write=False);center.setflags(write=False)
    return center,w

def canonical(x,sr,*,_mono=None):
    x=audio(x,sr)
    if len(x)>20*sr:raise ValueError('clip exceeds 20 seconds')
    if _mono is not None:
        if _mono.input_peak<1e-8:return None
        y=_mono.samples;return y/max(np.sqrt(np.mean(y*y)),1e-10)
    y=x.mean(1); rms=np.sqrt(np.mean(x*x,axis=0))
    if np.sqrt(np.mean(y*y))<.25*max(rms):y=x[:,int(rms.argmax())]
    if np.max(abs(y))<1e-8:return None
    g=gcd(sr,SR);y=signal.resample_poly(y,SR//g,sr//g);return y/max(np.sqrt(np.mean(y*y)),1e-10)

def cochleagram(x,sr,*,_mono=None):
    y=canonical(x,sr,_mono=_mono)
    if y is None:return None
    n=1024; y=np.pad(y,(0,max(0,n-len(y))))
    frames=np.lib.stride_tricks.sliding_window_view(y,n)[::HOP]
    p=abs(fft.rfft(frames*signal.windows.hann(n,sym=False),n=2048,axis=1))**2/n
    return np.sqrt(np.maximum(p@erb_bank()[1].T,1e-12))

def describe(x,sr,*,_mono=None):
    a=cochleagram(x,sr,_mono=_mono)
    if a is None:return None
    log=np.log(a); sm=ndimage.uniform_filter1d(a,size=41,axis=0,mode='nearest')
    pc=np.sqrt(a/(1e-6+sm)**.8+2)-np.sqrt(2)
    def pool(v):return np.concatenate([v.mean(0),v.std(0),np.quantile(v,.1,axis=0),np.quantile(v,.9,axis=0)])
    d=np.diff(log,axis=0,prepend=log[:1]); out=[pool(log),pool(pc),pool(d)]
    # Band-specific modulation spectrum, plus second-order envelope variation.
    for hz in (1,2,4,8,16,32):
        # Complex Gaussian-windowed sinusoidal envelope filters; no exact scattering claim.
        t=np.arange(-int(300/hz),int(300/hz)+1)/100
        k=np.exp(-.5*(t*hz/0.8)**2)*np.exp(2j*np.pi*hz*t);k-=k.mean();k/=max(np.sum(abs(k)),1e-12)
        z=abs(signal.fftconvolve(log-log.mean(0),k[:,None],mode='same',axes=0))
        out.extend([z.mean(0),z.std(0),np.abs(np.diff(z,axis=0,prepend=z[:1])).mean(0)])
    # Adjacent auditory-channel correlations and broad dynamic contrast.
    c=log-log.mean(0);sd=np.sqrt(np.sum(c*c,axis=0));out.append(np.sum(c[:,:-1]*c[:,1:],axis=0)/np.maximum(sd[:-1]*sd[1:],1e-12))
    return np.concatenate(out)
