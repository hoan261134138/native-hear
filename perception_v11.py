"""Bounded acoustic measurements. Psychoacoustic proxies, not listener judgments."""
from math import gcd
import numpy as np
from scipy import signal,ndimage
from nativeear import audio


def _db(x,power=False):return float((10 if power else 20)*np.log10(max(float(x),1e-20)))
def _input(x,sr):
    a=audio(x,sr)
    if len(a)>20*sr:raise ValueError('maximum 20 seconds')
    return a

def _resample(a,sr,target):
    g=gcd(int(sr),target);return signal.resample_poly(a,target//g,int(sr)//g,axis=0) if sr!=target else a

def loudness(x,sr):
    a=_input(x,sr);y=_resample(a,sr,48000)
    # BS.1770 K-weighting reference coefficients at 48 kHz, stereo/mono only.
    y=signal.lfilter([1.53512485958697,-2.69169618940638,1.19839281085285],[1,-1.69065929318241,.73248077421585],y,axis=0)
    y=signal.lfilter([1,-2,1],[1,-1.99004745483398,.99007225036621],y,axis=0)
    power=np.sum(y*y,axis=1);cs=np.r_[0.,np.cumsum(power)];n=19200;step=4800;starts=np.arange(0,max(0,len(y)-n+1),step);block=np.maximum(0,(cs[starts+n]-cs[starts])/n)
    absolute=block[block>10**((-70+.691)/10)];gated=absolute[absolute>absolute.mean()*.1] if len(absolute) else absolute
    integ=-.691+_db(gated.mean(),True) if len(gated) else None
    # 4x polyphase interpolation with overlap margins, not certified true-peak meter.
    peak=float(np.max(abs(a)));over=peak
    for i in range(0,len(a),65536):
        start=max(0,i-64);end=min(len(a),i+65536+64);u=signal.resample_poly(a[start:end],4,1,axis=0,window=('kaiser',8.6));part=u[4*(i-start):4*(min(len(a),i+65536)-start)];over=max(over,float(np.max(abs(part))))
    return {'integrated_lufs_estimate':integ,'complete_400ms_blocks':len(block),'gated_blocks':len(gated),'sample_peak_dbfs':_db(peak),'oversampled_peak_dbtp_estimate':_db(over),'full_scale_sample_fraction':float(np.mean(abs(a)>=1.0)),'warning':'K-weighted gated mono/stereo estimate, not compliance-certified; oversampled peak is an estimate. Silence/short clips may have no integrated loudness.'}

def spatial(x,sr,max_delay_ms=20):
    a=_input(x,sr)
    if not 0<max_delay_ms<=50:raise ValueError('delay range must be in (0,50] ms')
    if a.shape[1]!=2:return {'status':'mono','interchannel_delay_ms':None,'warning':'No stereo directional evidence.'}
    l,r=a.T;lc=l-l.mean();rc=r-r.mean();lp=float(np.mean(l*l));rp=float(np.mean(r*r));den=np.linalg.norm(lc)*np.linalg.norm(rc)
    corr=float(np.dot(lc,rc)/den) if den>1e-12 else None
    mid=(l+r)/2;side=(l-r)/2
    result={'status':'stereo','left_minus_right_db':_db(lp/max(rp,1e-20),True),'zero_lag_correlation':corr,'side_energy_fraction':float(np.mean(side*side)/max(np.mean(mid*mid)+np.mean(side*side),1e-20)),'mono_energy_ratio':float(np.mean(mid*mid)/max((lp+rp)/2,1e-20)),'interchannel_delay_ms':None,'delay_peak_ratio':None,'warning':'Electrical stereo cues only; delay does not establish physical source direction or distance.'}
    if den<=1e-12 or min(lp,rp)<1e-12 or len(a)<32:return result
    # Positive lag: right channel arrives later. GCC-PHAT suppresses spectral coloration.
    if sr>48000:
        lr=_resample(np.stack([lc,rc],axis=1),sr,48000);lc,rc=lr.T;sr=48000
    n=2**int(np.ceil(np.log2(2*len(lc)-1)));cross=np.fft.rfft(rc,n)*np.conj(np.fft.rfft(lc,n));w=abs(cross);c=np.fft.irfft(np.divide(cross,w,out=np.zeros_like(cross),where=w>max(w.max()*1e-7,1e-20)),n)
    lim=min(len(lc)-1,round(sr*max_delay_ms/1000));v=np.r_[c[-lim:],c[:lim+1]] if lim else c[:1];mag=abs(v);i=int(mag.argmax());lag=i-lim;other=mag.copy();radius=max(1,round(sr*.00015));other[max(0,i-radius):i+radius+1]=0;ratio=float(mag[i]/max(other.max(),1e-12));result['delay_peak_ratio']=ratio
    if ratio>=1.5 and mag[i]>.08:result['interchannel_delay_ms']=1000*lag/sr
    return result

def impact_profile(x,sr,*,_resampled=None):
    a=_input(x,sr);y=_resample(a,sr,16000) if _resampled is None else _resampled;p=np.mean(y*y,axis=1);width=80;env=ndimage.uniform_filter1d(p,size=width,mode='constant');peak=int(env.argmax());peakp=float(env[peak]);n=len(y)
    if peakp<1e-14:return {'status':'silence'}
    start=peak
    while start>0 and env[start]>.1*peakp:start-=1
    end=peak
    while end+1<n and env[end]>.1*peakp:end+=1
    seg=y[max(0,peak-320):min(n,peak+1280)];f=np.fft.rfftfreq(len(seg),1/16000);spec=np.mean(abs(np.fft.rfft(seg*signal.windows.hann(len(seg))[:,None],axis=0))**2,axis=1);total=max(spec.sum(),1e-20)
    return {'status':'strongest_envelope_peak','peak_time_s':peak/16000,'rise_10_to_peak_ms':(peak-start)/16,'decay_to_10_percent_ms':(end-peak)/16,'rise_boundary_censored':start==0,'decay_boundary_censored':end==n-1,'peak_rms_dbfs':_db(np.sqrt(peakp)),'crest_db':_db(np.max(abs(y))/max(np.sqrt(np.mean(p)),1e-20)),'bass_energy_fraction':float(spec[(f>=20)&(f<180)].sum()/total),'upper_band_fraction':float(spec[f>=3000].sum()/total),'warning':'Strongest envelope feature, not confirmed impact or subjective punchiness.'}

def masking_estimate(target,background,sr,*,_target_resampled=None):
    a=_input(target,sr);b=_input(background,sr)
    if a.shape!=b.shape:raise ValueError('aligned stems with identical channels and duration required')
    a=_resample(a,sr,16000) if _target_resampled is None else _target_resampled;b=_resample(b,sr,16000);n=min(len(a),512);hop=max(1,n//4)
    def band(x):
        f,t,z=signal.stft(x.T,fs=16000,nperseg=n,noverlap=n-hop,axis=-1);p=np.mean(abs(z)**2,axis=0);erb=21.4*np.log10(1+.00437*f);edges=np.linspace(0,erb[-1]+1e-6,33);return np.stack([p[(erb>=lo)&(erb<hi)].sum(0) for lo,hi in zip(edges[:-1],edges[1:])])
    ta,ba=band(a),band(b);total=ta.sum()
    if total<1e-20:return {'status':'silent_target','overlap_proxy':None}
    # One-band spreading on either side, plus a short decaying forward masker.
    spread=ba.copy();spread[1:]+=.3*ba[:-1];spread[:-1]+=.15*ba[1:];decay=np.exp(-(hop/16000)/.035)
    for i in range(1,spread.shape[1]):spread[:,i]=np.maximum(spread[:,i],spread[:,i-1]*decay)
    risk=spread/(ta+spread+1e-20)
    return {'status':'aligned_stem_proxy','overlap_proxy':float((ta*risk).sum()/total),'target_to_background_db':_db(np.mean(a*a)/max(np.mean(b*b),1e-20),True),'high_overlap_target_energy_fraction':float(ta[risk>.75].sum()/total),'warning':'Heuristic ERB-band overlap and forward decay, not a validated auditory masking or audibility model.'}
