"""Identical shared downmix/resampling primitive used by the four existing frontends.
Normalization is deliberately left to each consumer, including its original floor.
"""
from dataclasses import dataclass
from math import gcd
import numpy as np
from scipy import signal
from nativeear import audio

@dataclass(frozen=True)
class MonoBase:
    samples: np.ndarray
    input_peak: float

def mono_base(x,sr):
    a=audio(x,sr)
    if a.shape[1]==1:
        y=a[:,0]
    else:
        y=a.mean(1);r=np.sqrt(np.mean(a*a,axis=0))
        if np.sqrt(np.mean(y*y))<.25*max(r):y=a[:,int(r.argmax())]
    peak=float(np.max(abs(y)))
    if sr==16000:
        z=y
    else:
        g=gcd(sr,16000);z=signal.resample_poly(y,16000//g,sr//g)
    # Private immutable output; consumers must not change shared samples.
    return MonoBase(np.frombuffer(z.tobytes(),dtype=z.dtype),peak)
