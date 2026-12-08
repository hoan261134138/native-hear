"""Original, weight-free multichannel pursuit and time-frequency analysis."""
import numpy as np
from scipy import signal, ndimage, fft
from nativeear import audio


def pursue(x,sr,references,rates=(.85,.9,1.,1.05,1.1,1.15),threshold=.55,max_hits=40,cache_bytes=128*1024*1024):
    """Greedy residual matching. Rate variants use resampling (pitch changes too).
    Gains are fit independently per channel, retaining phase/pan information.
    A score is similarity, not a calibrated probability or semantic identity.
    """
    x=audio(x,sr); residual=x.copy(); total=float(np.sum(x*x)); bank=[]; hits=[]
    if not 0<threshold<=1 or not 1<=max_hits<=200: raise ValueError('invalid search limits')
    for label, raw in references.items():
        r=audio(raw,sr)
        if r.shape[1]==1:r=np.repeat(r,x.shape[1],axis=1)
        elif x.shape[1]==1:r=r.mean(1,keepdims=True)
        for rate in rates:
            if not .5<=rate<=2:raise ValueError('rate outside supported range')
            n=round(len(r)/rate)
            if not 8<=n<=len(x):continue
            b=r if rate==1 else signal.resample(r,n,axis=0)
            energy=np.sum(b*b,axis=0)
            if energy.sum()>1e-12:bank.append((label,float(rate),b,energy))
    fft_n=fft.next_fast_len(len(x)+max((len(b) for _,_,b,_ in bank),default=1)-1)
    estimated=len(bank)*(fft_n//2+1)*x.shape[1]*16
    cached=[fft.rfft(b[::-1],n=fft_n,axis=0) for _,_,b,_ in bank] if bank and estimated<=cache_bytes else None
    for _ in range(max_hits):
        if np.sum(residual**2)<max(total*1e-9,1e-12):break
        best=None
        ss=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(residual**2,axis=0)])
        spectrum=fft.rfft(residual,n=fft_n,axis=0) if cached is not None else None
        for index,(label,rate,b,e) in enumerate(bank):
            n=len(b); dots=fft.irfft(spectrum*cached[index],n=fft_n,axis=0)[n-1:len(x)] if cached is not None else np.column_stack([signal.correlate(residual[:,j],b[:,j],mode='valid',method='fft') for j in range(x.shape[1])]);
            explained=np.sum(dots**2/np.maximum(e,1e-15),axis=1); local=np.sum(ss[n:]-ss[:-n],axis=1)
            score=np.sqrt(np.clip(explained/np.maximum(local,1e-15),0,1)); score[local<max(total*1e-8,1e-12)]=0
            # Suppress repeated detections of the same asset at effectively identical starts.
            for hit in hits:
                if hit['asset']==label:
                    p=round(hit['start_s']*sr); d=round(.015*sr);score[max(0,p-d):min(len(score),p+d+1)]=0
            # Prioritize actual explained energy, not tiny high-correlation windows.
            quality=np.where(score>=threshold,explained,0); k=int(np.argmax(quality))
            if quality[k]>0 and (best is None or quality[k]>best[0]):best=(quality[k],label,rate,b,e,k,float(score[k]),dots[k])
        if best is None:break
        _,label,rate,b,e,k,score,dots=best; gains=dots/np.maximum(e,1e-15); contribution=b*gains; residual[k:k+len(b)]-=contribution
        hits.append({'asset':label,'start_s':k/sr,'end_s':(k+len(b))/sr,'rate':rate,'similarity':score,'channel_gains':gains.tolist(),'explained_energy':float(np.sum(contribution**2)),'evidence':'signed_multichannel_reference_pursuit'})
    return {'hits':sorted(hits,key=lambda h:h['start_s']),'residual_energy_ratio':float(np.sum(residual**2)/total) if total else 0.,'residual':residual,'search_limit_reached':len(hits)==max_hits,'warning':'Known-asset matches only; rate variants are resampled, not pitch-preserving; residual is not an isolated unknown sound stem.'}


def harmonic_percussive(x,sr):
    x=audio(x,sr); n=min(len(x),max(32,round(sr*.04))); hop=max(1,n//4); h=[];p=[]
    for ch in x.T:
        _,_,z=signal.stft(ch,fs=sr,nperseg=n,noverlap=n-hop,boundary='zeros',padded=True)
        mag=np.abs(z); ht=ndimage.median_filter(mag,size=(1,17)); pf=ndimage.median_filter(mag,size=(17,1)); den=ht**2+pf**2; mask=np.divide(ht**2,den,out=np.full_like(den,.5),where=den>1e-20)
        for dest,w in ((h,mask),(p,1-mask)):
            _,y=signal.istft(z*w,fs=sr,nperseg=n,noverlap=n-hop,boundary=True);dest.append(y[:len(x)])
    return np.column_stack(h),np.column_stack(p)


def spectral_attacks(x,sr):
    return spectral_attacks_v21(x,sr)

def spectral_attacks_v20(x,sr):
    """Legacy v0.20 detector retained for exact regression comparison."""
    x=audio(x,sr); hop=max(1,round(sr*.005)); tracks=[]
    for seconds in (.012,.032,.08):
        n=min(len(x),max(16,round(sr*seconds))); step=min(n,hop)
        _,t,z=signal.stft(x.T,fs=sr,nperseg=n,noverlap=n-step,boundary='zeros',padded=True,axis=-1)
        m=np.sqrt(np.mean(np.abs(z)**2,axis=0)); log=np.log1p(m*1000); d=np.maximum(0,np.diff(log,axis=1,prepend=0)).mean(0); d=d/max(d.max(),1e-12); tracks.append((t,d))
    grid=tracks[0][0]; novelty=np.mean([np.interp(grid,t,d) for t,d in tracks],axis=0)
    med=np.median(novelty); threshold=max(.13,med+4*np.median(abs(novelty-med)))
    peaks,_=signal.find_peaks(np.r_[0,novelty,0],height=threshold,distance=max(1,round(.045*sr/hop)))
    candidates=[float(grid[i]) for i in peaks-1 if 0<=i<len(grid) and grid[i]<len(x)/sr]
    return {'detector_version':'v0.20','candidates_s':candidates,'times_s':grid,'novelty':novelty,'resolution_s':hop/sr,'warning':'Legacy centered-window candidates; boundary and physical-contact uncertainty remain unclassified.'}

def spectral_attacks_v21(x,sr,pre_roll_s=0.0,boundary='unknown'):
    """Boundary-aware v0.21 attack detector.

    A signal beginning at sample zero has no observed pre-roll, so it cannot
    confirm a physical onset at the first sample.  Explicitly supplied pre-roll
    may establish that boundary as observed context.
    """
    x=audio(x,sr)
    if type(pre_roll_s) not in (int,float) or not np.isfinite(pre_roll_s) or pre_roll_s<0:
        raise ValueError('pre_roll_s must be finite and nonnegative')
    if boundary not in ('unknown','pre_roll','padded','trimmed'):
        raise ValueError('invalid boundary status')
    x=audio(x,sr); hop=max(1,round(sr*.005)); tracks=[]
    for seconds in (.012,.032,.08):
        n=min(len(x),max(16,round(sr*seconds))); step=min(n,hop)
        _,t,z=signal.stft(x.T,fs=sr,nperseg=n,noverlap=n-step,boundary='zeros',padded=True,axis=-1)
        m=np.sqrt(np.mean(np.abs(z)**2,axis=0)); log=np.log1p(m*1000); d=np.maximum(0,np.diff(log,axis=1,prepend=0)).mean(0); d=d/max(d.max(),1e-12); tracks.append((t,d))
    grid=tracks[0][0]; novelty=np.mean([np.interp(grid,t,d) for t,d in tracks],axis=0)
    med=np.median(novelty); threshold=max(.13,med+4*np.median(abs(novelty-med)))
    peaks,_=signal.find_peaks(np.r_[0,novelty,0],height=threshold,distance=max(1,round(.045*sr/hop)))
    candidates=[]
    for i in peaks-1:
        if 0<=i<len(grid) and grid[i]<len(x)/sr:
            time_s=float(grid[i])
            if time_s<=hop/sr and boundary=='unknown' and pre_roll_s<=0:
                continue
            candidates.append(time_s)
    boundary_uncertain=boundary=='unknown' and pre_roll_s<=0
    return {'detector_version':'v0.21','candidates_s':candidates,'times_s':grid,'novelty':novelty,'resolution_s':hop/sr,'boundary_status':boundary,'boundary_uncertain':boundary_uncertain,'warning':'Spectral attack candidates; centered windows can precede physical contact. At sample zero an onset is unknown without pre-roll.'}


def rhythm_grid(x,sr):
    return _rhythm_grid_from_attacks(spectral_attacks(x,sr))

def _rhythm_grid_from_attacks(d):
    t=d['times_s']; y=d['novelty']; hop=d['resolution_s']; result={'bpm_candidate':None,'grid_candidates_s':[],'periodicity':0.,'warning':'Periodic pulse hypothesis, not musical downbeat or verified beat grid.'}
    if len(y)<round(2/hop) or y.max()<.01:return result
    y=y-y.mean(); c=signal.correlate(y,y,method='fft')[len(y)-1:];lo=round(60/210/hop);hi=min(len(c)-1,round(60/55/hop));peaks,_=signal.find_peaks(c[lo:hi+1]);peaks+=lo
    if not len(peaks) or c[0]<1e-12:return result
    lag=int(peaks[np.argmax(c[peaks])]); strength=float(c[lag]/c[0]);
    if strength<.18:return result
    period=lag*hop; phases=np.arange(lag)*hop; phase=float(phases[np.argmax([np.sum(np.interp(np.arange(p,t[-1]+hop,period),t,d['novelty'])) for p in phases])]);grid=np.arange(phase,t[-1]+hop,period)
    return {**result,'bpm_candidate':60/period,'grid_candidates_s':grid.tolist(),'periodicity':strength}


def masking_proxy(target,background,sr):
    """Energy overlap proxy, NOT a psychoacoustic audibility model. Aligned stems required."""
    a=audio(target,sr);b=audio(background,sr)
    if len(a)!=len(b):raise ValueError('stems must share length and timebase')
    n=min(len(a),max(16,round(sr*.046)));hop=max(1,n//4)
    def bands(x):
        f,_,z=signal.stft(x.T,fs=sr,nperseg=n,noverlap=n-hop,axis=-1)
        power=np.mean(abs(z)**2,axis=0); edges=np.geomspace(20,sr/2,25)
        return np.array([power[(f>=lo)&(f<hi)].sum(0) for lo,hi in zip(edges[:-1],edges[1:])])
    t,m=bands(a),bands(b);total=t.sum();ratio=np.divide(m,t+m+1e-20)
    return {'overlap_proxy':float((t*ratio).sum()/max(total,1e-20)),'target_to_background_db':float(10*np.log10(max(np.mean(a*a),1e-20)/max(np.mean(b*b),1e-20))),'warning':'Aligned stems only; energy overlap does not establish perceptual masking.'}
