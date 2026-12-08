"""Original, weight-free multichannel pursuit and time-frequency analysis."""
import numpy as np
from scipy import signal, ndimage, fft
from nativeear import audio
from pcm_v21 import PCMChunk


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

def spectral_attacks_v21(x,sr=None,pre_roll=None,post_roll=None):
    """Boundary-aware v0.21 attack detector.

    A signal beginning at sample zero has no observed pre-roll, so it cannot
    confirm a physical onset at the first sample. Pre-roll requires actual
    decoded chunks with matching stream identity and contiguous sample indexes.
    Post-roll similarly supplies observed support for candidates near a chunk end.
    """
    target_chunk=x if isinstance(x,PCMChunk) else None
    if target_chunk is not None:
        if sr is not None and sr!=target_chunk.sample_rate:
            raise ValueError('sample rate conflicts with PCM chunk')
        sr=target_chunk.sample_rate
        x=target_chunk.samples
    if sr is None:raise ValueError('sample rate is required for raw waveform input')
    x=audio(x,sr)
    context=np.empty((0,x.shape[1]))
    if pre_roll is not None:
        if not isinstance(pre_roll,PCMChunk) or target_chunk is None:
            raise ValueError('pre-roll requires adjacent PCMChunk records from one decoded stream')
        if pre_roll.stream_id is None or pre_roll.stream_id!=target_chunk.stream_id:
            raise ValueError('pre-roll and analyzed PCM must share a known decoded stream identity')
        if pre_roll.sample_rate!=sr or pre_roll.samples.shape[1]!=x.shape[1]:
            raise ValueError('pre-roll sample rate and channels must match analyzed PCM')
        if pre_roll.end_sample!=target_chunk.start_sample:
            raise ValueError('pre-roll must end exactly at the analyzed chunk sample')
        context=audio(pre_roll.samples,sr)
        if context.shape[1]!=x.shape[1]:
            raise ValueError('pre-roll channel count must match analyzed audio')
        if len(context)>5*sr:
            raise ValueError('pre-roll is limited to five seconds')
    post_context=np.empty((0,x.shape[1]))
    if post_roll is not None:
        if not isinstance(post_roll,PCMChunk) or target_chunk is None:
            raise ValueError('post-roll requires adjacent PCMChunk records from one decoded stream')
        if post_roll.stream_id is None or post_roll.stream_id!=target_chunk.stream_id:
            raise ValueError('post-roll and analyzed PCM must share a known decoded stream identity')
        if post_roll.sample_rate!=sr or post_roll.samples.shape[1]!=x.shape[1]:
            raise ValueError('post-roll sample rate and channels must match analyzed PCM')
        if target_chunk.end_sample!=post_roll.start_sample:
            raise ValueError('post-roll must begin exactly at the analyzed chunk end')
        post_context=audio(post_roll.samples,sr)
        if len(post_context)>5*sr:
            raise ValueError('post-roll is limited to five seconds')
    offset=len(context);hop=max(1,round(sr*.005))
    combined=np.concatenate((context,x,post_context),axis=0) if offset or len(post_context) else x
    grid_origin_sample=(pre_roll.start_sample if pre_roll is not None else target_chunk.start_sample) if target_chunk is not None else 0
    grid_padding=grid_origin_sample%hop if target_chunk is not None else 0
    if grid_padding:
        combined=np.concatenate((np.zeros((grid_padding,x.shape[1])),combined),axis=0)
    analysis_offset=offset+grid_padding
    tracks=[]
    for seconds in (.012,.032,.08):
        n=min(len(combined),max(16,round(sr*seconds))); step=min(n,hop)
        _,t,z=signal.stft(combined.T,fs=sr,nperseg=n,noverlap=n-step,boundary='zeros',padded=True,axis=-1)
        m=np.sqrt(np.mean(np.abs(z)**2,axis=0)); log=np.log1p(m*1000)
        d=np.maximum(0,np.diff(log,axis=1,prepend=log[:,:1])).mean(0)
        edge_frames=max(1,(n+2*step-1)//(2*step))
        if len(d)>2*edge_frames:
            scale=d[edge_frames:-edge_frames].max()
            d[:edge_frames]=0;d[-edge_frames:]=0
        else:
            scale=d.max()
        d=d/max(scale,1e-12);tracks.append((t,d))
    grid=tracks[0][0]; novelty=np.mean([np.interp(grid,t,d) for t,d in tracks],axis=0)
    med=np.median(novelty); threshold=max(.13,med+4*np.median(abs(novelty-med)))
    peaks,_=signal.find_peaks(np.r_[0,novelty,0],height=threshold,distance=max(1,round(.045*sr/hop)))
    candidates=[];boundary_candidates=[]
    support_s=.04
    longest_window=min(len(combined)-grid_padding,max(16,round(sr*.08)))
    required_pre_roll=max(8,longest_window//2)
    left_unobserved_samples=max(0,required_pre_roll-offset)
    for i in peaks-1:
        if 0<=i<len(grid):
            time_s=float(grid[i]-analysis_offset/sr)
            if time_s<0:
                if offset and time_s>=-support_s:
                    boundary_candidates.append({'side':'left','status':'boundary_censored_candidate','time_s':0.0,'timing_interval_s':[max(-support_s,time_s-support_s),min(0.0,time_s+support_s)]})
                continue
            if time_s>=len(x)/sr:continue
            if time_s<left_unobserved_samples/sr:
                boundary_candidates.append({'side':'left','status':'boundary_censored_candidate','time_s':time_s,'timing_interval_s':[0.,min(len(x)/sr,max(support_s,time_s+support_s))]})
                continue
            if len(x)/sr-time_s+len(post_context)/sr<=support_s:
                boundary_candidates.append({'side':'right','status':'boundary_censored_candidate','time_s':time_s,'timing_interval_s':[max(0.0,time_s-support_s),min(len(x)/sr,time_s+support_s)]})
                continue
            candidates.append(time_s)
    sufficient_context=offset>=required_pre_roll
    boundary_status=('contiguous_pre_roll' if sufficient_context else
                     'insufficient_pre_roll' if offset else 'left_context_unobserved')
    right_support_samples=round(support_s*sr)
    right_boundary_status=('contiguous_post_roll' if len(post_context)>=right_support_samples else
                           'insufficient_post_roll' if len(post_context) else 'right_context_unobserved')
    return {'detector_version':'v0.21','candidates_s':candidates,'boundary_candidates':boundary_candidates,'times_s':grid-analysis_offset/sr,'novelty':novelty,'resolution_s':hop/sr,'boundary_status':boundary_status,'left_boundary_uncertain':not sufficient_context,'pre_roll_samples':offset,'required_pre_roll_samples':required_pre_roll,'left_unobserved_support_s':left_unobserved_samples/sr,'frame_grid_origin_sample':grid_origin_sample-grid_padding,'frame_grid_hop_samples':hop,'post_roll_samples':len(post_context),'right_boundary_status':right_boundary_status,'analysis_padding':'zero_extension_for_centered_windows','warning':'Spectral attack candidates; centered windows can precede physical contact. Pre/post-roll continuity is based on decoder stream identity and sample indexes; edge candidates remain censored, not confirmed physical onsets.'}


class ChunkedSpectralAttackAnalyzer:
    """Analyze fixed sample-anchored blocks independent of decoder chunk splits."""
    def __init__(self,sample_rate,stream_id,*,block_samples=None,context_samples=None):
        if type(sample_rate) is not int or not 1<=sample_rate<=768000:
            raise ValueError('sample rate must be a positive integer')
        if not isinstance(stream_id,str) or not stream_id:
            raise ValueError('known stream identity is required')
        minimum_context=max(1,round(sample_rate*.04))
        if block_samples is None:block_samples=sample_rate
        if context_samples is None:context_samples=round(sample_rate*.1)
        if type(block_samples) is not int or block_samples<1:
            raise ValueError('block_samples must be a positive integer')
        if type(context_samples) is not int or not minimum_context<=context_samples<=5*sample_rate:
            raise ValueError('context_samples must cover detector support and be at most five seconds')
        self.sample_rate=sample_rate;self.stream_id=stream_id
        self.block_samples=block_samples;self.context_samples=context_samples
        self._chunks=[];self._origin=None;self._next_sample=None;self._end_sample=None
        self._channels=None;self._dtype=None;self._finished=False;self._peak_buffered_bytes=0

    def resource_report(self):
        buffered_bytes=sum(chunk.samples.nbytes for chunk in self._chunks)
        buffered_samples=sum(len(chunk.samples) for chunk in self._chunks)
        return {'buffered_pcm_bytes':buffered_bytes,'buffered_pcm_samples':buffered_samples,'peak_buffered_pcm_bytes':self._peak_buffered_bytes,'block_samples':self.block_samples,'context_samples':self.context_samples,'note':'Counts internal PCM chunks only; excludes caller-owned input and temporary detector working memory.'}

    def _extract(self,start,end):
        if start<self._origin or end>self._end_sample or end<=start:
            raise ValueError('requested context is outside buffered PCM coverage')
        parts=[];cursor=start
        for chunk in self._chunks:
            left=max(start,chunk.start_sample);right=min(end,chunk.end_sample)
            if right<=left:continue
            if left!=cursor:raise ValueError('buffered PCM coverage is discontinuous')
            parts.append(chunk.samples[left-chunk.start_sample:right-chunk.start_sample])
            cursor=right
            if cursor==end:break
        if cursor!=end:raise ValueError('requested context is not fully buffered')
        return parts[0] if len(parts)==1 else np.concatenate(parts,axis=0)

    def _prune(self):
        keep_from=max(self._origin,self._next_sample-self.context_samples)
        kept=[]
        for chunk in self._chunks:
            if chunk.end_sample<=keep_from:continue
            if chunk.start_sample<keep_from:
                kept.append(PCMChunk(chunk.samples[keep_from-chunk.start_sample:],self.sample_rate,keep_from,stream_id=self.stream_id))
            else:
                kept.append(chunk)
        self._chunks=kept

    def _analyze(self,end_sample,with_post_roll):
        start=self._next_sample
        target=PCMChunk(self._extract(start,end_sample),self.sample_rate,start,stream_id=self.stream_id)
        pre_start=max(self._origin,start-self.context_samples)
        pre=PCMChunk(self._extract(pre_start,start),self.sample_rate,pre_start,stream_id=self.stream_id) if pre_start<start else None
        post_end=end_sample+self.context_samples if with_post_roll else end_sample
        post=PCMChunk(self._extract(end_sample,post_end),self.sample_rate,end_sample,stream_id=self.stream_id) if with_post_roll else None
        report=spectral_attacks_v21(target,pre_roll=pre,post_roll=post)
        report['stream_block_start_sample']=start
        report['stream_block_end_sample']=end_sample
        report['stream_blocks_partition_independent']=True
        report['stream_analysis_mode']='fixed_block_partition_invariant'
        report['whole_record_parity_verified']=False
        report['warning']+=' Fixed-block results are invariant to decoder chunk splits only; whole-record parity is not verified.'
        self._next_sample=end_sample
        self._prune()
        return report

    def feed(self,chunk):
        if self._finished:raise ValueError('analyzer is already finished')
        if not isinstance(chunk,PCMChunk):raise ValueError('feed requires a PCMChunk')
        if chunk.stream_id!=self.stream_id or chunk.sample_rate!=self.sample_rate:
            raise ValueError('PCM stream identity and sample rate must remain constant')
        if self._origin is None:
            self._origin=chunk.start_sample;self._next_sample=chunk.start_sample;self._end_sample=chunk.start_sample
            self._channels=chunk.samples.shape[1];self._dtype=chunk.samples.dtype
        if chunk.start_sample!=self._end_sample:
            raise ValueError('PCM chunks must be contiguous and ordered')
        if chunk.samples.shape[1]!=self._channels or chunk.samples.dtype!=self._dtype:
            raise ValueError('PCM channel count and dtype must remain constant')
        self._chunks.append(chunk);self._end_sample=chunk.end_sample
        self._peak_buffered_bytes=max(self._peak_buffered_bytes,sum(c.samples.nbytes for c in self._chunks))
        reports=[]
        while self._end_sample>=self._next_sample+self.block_samples+self.context_samples:
            reports.append(self._analyze(self._next_sample+self.block_samples,True))
        return reports

    def finish(self):
        if self._finished:raise ValueError('analyzer is already finished')
        self._finished=True
        if self._origin is None or self._next_sample==self._end_sample:return []
        return [self._analyze(self._end_sample,False)]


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
