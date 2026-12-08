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


def spectral_attacks(x,sr,*,include_complex_evidence=False):
    return spectral_attacks_v21(
        x,sr,include_complex_evidence=include_complex_evidence
    )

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

def _complex_evidence_from_stft(frequencies,times,spectrum,sr,sample_count,nperseg,step):
    onset=np.zeros((spectrum.shape[0],spectrum.shape[-1]),dtype=np.float64)
    nyquist=sr/2
    low_edge=min(20.,nyquist)
    low_mid=min(250.,nyquist)
    mid_high=min(2000.,nyquist)
    band_ranges=((low_edge,low_mid),(low_mid,mid_high),(mid_high,nyquist))
    band_values=np.zeros((spectrum.shape[0],spectrum.shape[-1],3),dtype=np.float64)
    band_masks=[
        (frequencies>=low)&(
            (frequencies<high) if band_index<2 else (frequencies<=high)
        )
        for band_index,(low,high) in enumerate(band_ranges)
    ]
    if spectrum.shape[-1]>2:
        magnitude=np.abs(spectrum)
        phase=np.angle(spectrum)
        phase_advance=np.angle(spectrum[...,1:]*np.conj(spectrum[...,:-1]))
        reference_magnitude=magnitude[...,1:-1]
        predicted_phase=phase[...,1:-1]+phase_advance[...,:-1]
        predicted=reference_magnitude*np.exp(1j*predicted_phase)
        observed=spectrum[...,2:]
        residual=np.abs(observed-predicted)
        residual=np.where(magnitude[...,2:]>=reference_magnitude,residual,0.)
        onset[:,2:]=residual.mean(axis=1)
        for band_index,mask in enumerate(band_masks):
            if mask.any():
                band_values[:,2:,band_index]=residual[:,mask,:].mean(axis=1)
    centers=np.rint(times*sr).astype(np.int64)
    left_support=nperseg//2
    right_support=nperseg-left_support
    valid=(centers-2*step-left_support>=0)&(centers+right_support<=sample_count)
    return {
        'frame_times_s':times,
        'frame_sample_indices':centers,
        'onset_strength':onset.T,
        'band_onset_strength':band_values.transpose(1,0,2),
        'frequency_bands_hz':band_ranges,
        'frequency_band_labels':['low','mid','high'],
        'valid_frame':valid,
        'sample_rate':sr,
        'channels':spectrum.shape[0],
        'window_samples':nperseg,
        'hop_samples':step,
        'representation':'complex_stft_phase_predicted_magnitude_residual',
        'warning':'Per-channel acoustic onset evidence only; not a calibrated detector, physical-contact verification, or semantic label.',
    }

def _spectral_raw_tracks(combined,sr,*,include_complex_evidence=False):
    hop=max(1,round(sr*.005));tracks=[None]*3;phase_evidence=None
    windows=((.012,.08,.032) if include_complex_evidence else (.012,.032,.08))
    for seconds in windows:
        n=min(len(combined),max(16,round(sr*seconds)));step=min(n,hop)
        frequencies,times,z=signal.stft(combined.T,fs=sr,nperseg=n,noverlap=n-step,boundary='zeros',padded=True,axis=-1)
        if include_complex_evidence and seconds==.032:
            phase_evidence=_complex_evidence_from_stft(
                frequencies,times,z,sr,len(combined),n,step
            )
        magnitude=np.sqrt(np.mean(np.abs(z)**2,axis=0));log_magnitude=np.log1p(magnitude*1000)
        novelty=np.maximum(0,np.diff(log_magnitude,axis=1,prepend=log_magnitude[:,:1])).mean(0)
        edge_frames=max(1,(n+2*step-1)//(2*step))
        if len(novelty)>2*edge_frames:
            novelty[:edge_frames]=0;novelty[-edge_frames:]=0
        track_index={.012:0,.032:1,.08:2}[seconds]
        tracks[track_index]=(times,novelty)
    return (tracks,phase_evidence) if include_complex_evidence else tracks

def complex_onset_evidence(x,sr,*,window_s=.032,hop_s=.005):
    """Return per-channel complex-STFT onset evidence without making event claims."""
    x=audio(x,sr)
    if not len(x):
        raise ValueError('complex onset evidence requires at least one audio sample')
    if (
        isinstance(window_s,(bool,np.bool_))
        or not isinstance(window_s,(int,float,np.number))
        or isinstance(hop_s,(bool,np.bool_))
        or not isinstance(hop_s,(int,float,np.number))
        or not np.isfinite(window_s)
        or window_s<=0
        or not np.isfinite(hop_s)
        or hop_s<=0
    ):
        raise ValueError('window_s and hop_s must be finite and positive')
    nperseg=min(len(x),max(1,round(sr*window_s)))
    step=min(nperseg,max(1,round(sr*hop_s)))
    frequencies,times,spectrum=signal.stft(
        x.T,fs=sr,nperseg=nperseg,noverlap=nperseg-step,
        boundary='zeros',padded=True,axis=-1,
    )
    return _complex_evidence_from_stft(
        frequencies,times,spectrum,sr,len(x),nperseg,step
    )

def _normalize_spectral_tracks(tracks):
    grid=tracks[0][0]
    normalized=[]
    for times,values in tracks:
        scaled=values/max(values.max(),1e-12)
        if times.shape==grid.shape and np.array_equal(times,grid):
            normalized.append(scaled)
        else:
            normalized.append(np.interp(grid,times,scaled))
    return grid,np.mean(normalized,axis=0)

def _classify_spectral_candidates(grid,novelty,sr,duration_s,pre_roll_samples,left_unobserved_samples,post_roll_samples):
    hop=max(1,round(sr*.005));med=np.median(novelty);threshold=max(.13,med+4*np.median(abs(novelty-med)))
    peaks,_=signal.find_peaks(np.r_[0,novelty,0],height=threshold,distance=max(1,round(.045*sr/hop)))
    candidates=[];boundary_candidates=[];support_s=.04
    for index in peaks-1:
        if not 0<=index<len(grid):continue
        time_s=float(grid[index])
        if time_s<0:
            if pre_roll_samples and time_s>=-support_s:
                boundary_candidates.append({'side':'left','status':'boundary_censored_candidate','time_s':0.0,'timing_interval_s':[max(-support_s,time_s-support_s),min(0.0,time_s+support_s)]})
            continue
        if time_s>=duration_s:continue
        if time_s<left_unobserved_samples/sr:
            boundary_candidates.append({'side':'left','status':'boundary_censored_candidate','time_s':time_s,'timing_interval_s':[0.,min(duration_s,max(support_s,time_s+support_s))]})
            continue
        if duration_s-time_s+post_roll_samples/sr<=support_s:
            boundary_candidates.append({'side':'right','status':'boundary_censored_candidate','time_s':time_s,'timing_interval_s':[max(0.0,time_s-support_s),min(duration_s,time_s+support_s)]})
            continue
        candidates.append(time_s)
    return candidates,boundary_candidates

def _spectral_attack_report(grid,novelty,sr,duration_samples,pre_roll_samples,required_pre_roll_samples,left_unobserved_samples,frame_grid_origin_sample,post_roll_samples):
    duration_s=duration_samples/sr;hop=max(1,round(sr*.005))
    candidates,boundary_candidates=_classify_spectral_candidates(
        grid,novelty,sr,duration_s,pre_roll_samples,left_unobserved_samples,post_roll_samples
    )
    sufficient_context=pre_roll_samples>=required_pre_roll_samples
    boundary_status=('contiguous_pre_roll' if sufficient_context else
                     'insufficient_pre_roll' if pre_roll_samples else 'left_context_unobserved')
    support_samples=round(.04*sr)
    right_boundary_status=('contiguous_post_roll' if post_roll_samples>=support_samples else
                           'insufficient_post_roll' if post_roll_samples else 'right_context_unobserved')
    return {'detector_version':'v0.21','candidates_s':candidates,'boundary_candidates':boundary_candidates,'times_s':grid,'novelty':novelty,'resolution_s':hop/sr,'boundary_status':boundary_status,'left_boundary_uncertain':not sufficient_context,'pre_roll_samples':pre_roll_samples,'required_pre_roll_samples':required_pre_roll_samples,'left_unobserved_support_s':left_unobserved_samples/sr,'frame_grid_origin_sample':frame_grid_origin_sample,'frame_grid_hop_samples':hop,'post_roll_samples':post_roll_samples,'right_boundary_status':right_boundary_status,'analysis_padding':'zero_extension_for_centered_windows','warning':'Spectral attack candidates; centered windows can precede physical contact. Pre/post-roll continuity is based on decoder stream identity and sample indexes; edge candidates remain censored, not confirmed physical onsets.'}

def spectral_attacks_v21(
    x,sr=None,pre_roll=None,post_roll=None,*,include_complex_evidence=False,
    _include_raw_tracks=False,
):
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
    if type(include_complex_evidence) is not bool:
        raise ValueError('include_complex_evidence must be bool')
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
    if include_complex_evidence:
        raw_tracks,phase_evidence=_spectral_raw_tracks(
            combined,sr,include_complex_evidence=True
        )
    else:
        raw_tracks=_spectral_raw_tracks(combined,sr)
    grid,novelty=_normalize_spectral_tracks(raw_tracks)
    relative_grid=grid-analysis_offset/sr
    longest_window=min(len(combined)-grid_padding,max(16,round(sr*.08)))
    required_pre_roll=max(8,longest_window//2)
    left_unobserved_samples=max(0,required_pre_roll-offset)
    report=_spectral_attack_report(relative_grid,novelty,sr,len(x),offset,required_pre_roll,left_unobserved_samples,grid_origin_sample-grid_padding,len(post_context))
    if include_complex_evidence:
        phase_evidence['frame_times_s']=phase_evidence['frame_times_s']-analysis_offset/sr
        phase_evidence['frame_sample_indices']=(
            phase_evidence['frame_sample_indices']
            +grid_origin_sample-grid_padding
        )
        report['complex_onset_evidence']=phase_evidence
    if _include_raw_tracks:
        report['_raw_track_times_s']=[times-analysis_offset/sr for times,_ in raw_tracks]
        report['_raw_novelty_tracks']=[values for _,values in raw_tracks]
    return report


class ChunkedSpectralAttackAnalyzer:
    """Analyze fixed blocks; optional global statistics retain low-rate features until EOF."""
    def __init__(self,sample_rate,stream_id,*,block_samples=None,context_samples=None,whole_record_statistics=False):
        if type(sample_rate) is not int or not 1<=sample_rate<=768000:
            raise ValueError('sample rate must be a positive integer')
        if not isinstance(stream_id,str) or not stream_id:
            raise ValueError('known stream identity is required')
        minimum_context=max(1,(max(16,round(sample_rate*.08))+1)//2+max(1,round(sample_rate*.005)))
        if block_samples is None:block_samples=sample_rate
        if context_samples is None:context_samples=minimum_context
        if type(block_samples) is not int or block_samples<round(sample_rate*.08):
            raise ValueError('block_samples must cover the longest spectral window')
        if type(context_samples) is not int or not minimum_context<=context_samples<=5*sample_rate:
            raise ValueError('context_samples must cover detector support plus one novelty hop and be at most five seconds')
        if type(whole_record_statistics) is not bool:
            raise ValueError('whole_record_statistics must be bool')
        self.sample_rate=sample_rate;self.stream_id=stream_id
        self.block_samples=block_samples;self.context_samples=context_samples
        self._chunks=[];self._origin=None;self._next_sample=None;self._end_sample=None
        self._channels=None;self._dtype=None;self._finished=False;self._peak_buffered_bytes=0
        self.whole_record_statistics=whole_record_statistics
        self._feature_tracks=[];self._feature_frame_count=0;self._feature_next_sample=None

    def resource_report(self):
        buffered_bytes=sum(chunk.samples.nbytes for chunk in self._chunks)
        buffered_samples=sum(len(chunk.samples) for chunk in self._chunks)
        feature_bytes=sum(tracks.nbytes for tracks in self._feature_tracks)
        return {'buffered_pcm_bytes':buffered_bytes,'buffered_pcm_samples':buffered_samples,'peak_buffered_pcm_bytes':self._peak_buffered_bytes,'global_feature_state_bytes':feature_bytes,'global_feature_frames':self._feature_frame_count,'block_samples':self.block_samples,'context_samples':self.context_samples,'whole_record_statistics':self.whole_record_statistics,'note':'Counts retained internal PCM and feature-array payloads; excludes Python object overhead, caller-owned input and temporary detector working memory.'}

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
        local_start=start-self._origin
        target=PCMChunk(self._extract(start,end_sample),self.sample_rate,local_start,stream_id=self.stream_id)
        pre_start=max(self._origin,start-self.context_samples)
        pre=PCMChunk(self._extract(pre_start,start),self.sample_rate,pre_start-self._origin,stream_id=self.stream_id) if pre_start<start else None
        post_end=end_sample+self.context_samples if with_post_roll else end_sample
        post=PCMChunk(self._extract(end_sample,post_end),self.sample_rate,end_sample-self._origin,stream_id=self.stream_id) if with_post_roll else None
        report=spectral_attacks_v21(target,pre_roll=pre,post_roll=post,_include_raw_tracks=self.whole_record_statistics)
        if self.whole_record_statistics:
            track_times=report.pop('_raw_track_times_s')
            raw_tracks=report.pop('_raw_novelty_tracks')
            base_times=track_times[0]
            base_grid=np.rint(base_times*self.sample_rate).astype(np.int64)
            if any(
                len(times)!=len(base_grid)
                or not np.array_equal(np.rint(times*self.sample_rate).astype(np.int64),base_grid)
                for times in track_times[1:]
            ):
                raise ValueError('stream feature windows do not share a sample grid')
            relative_start=start-self._origin
            frame_samples=base_grid+relative_start
            if start==self._origin:
                mask=frame_samples<end_sample-self._origin if with_post_roll else np.ones(len(frame_samples),dtype=bool)
            elif with_post_roll:
                mask=(frame_samples>=relative_start)&(frame_samples<end_sample-self._origin)
            else:
                mask=frame_samples>=relative_start
            if np.any(mask):
                owned_samples=frame_samples[mask]
                hop=max(1,round(self.sample_rate*.005))
                expected_sample=0 if self._feature_next_sample is None else self._feature_next_sample
                if owned_samples[0]!=expected_sample or np.any(np.diff(owned_samples)!=hop):
                    raise ValueError('stream feature ownership has missing, duplicated or out-of-order frames')
                self._feature_tracks.append(np.stack([values[mask] for values in raw_tracks]))
                self._feature_frame_count+=len(owned_samples)
                self._feature_next_sample=int(owned_samples[-1]+hop)
            self._next_sample=end_sample
            self._prune()
            return None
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
            report=self._analyze(self._next_sample+self.block_samples,True)
            if report is not None:reports.append(report)
        return reports

    def _whole_record_report(self):
        if not self._feature_tracks:
            whole=PCMChunk(self._extract(self._origin,self._end_sample),self.sample_rate,self._origin,stream_id=self.stream_id)
            report=spectral_attacks_v21(whole)
        else:
            raw_tracks=np.concatenate(self._feature_tracks,axis=1)
            hop=max(1,round(self.sample_rate*.005))
            frame_samples=np.arange(self._feature_frame_count,dtype=np.int64)*hop
            times=frame_samples/self.sample_rate
            tracks=[(times,values) for values in raw_tracks]
            grid,novelty=_normalize_spectral_tracks(tracks)
            longest_window=min(self._end_sample-self._origin,max(16,round(self.sample_rate*.08)))
            required_pre_roll=max(8,longest_window//2)
            report=_spectral_attack_report(
                grid,novelty,self.sample_rate,self._end_sample-self._origin,0,
                required_pre_roll,required_pre_roll,
                0,0,
            )
        report.update({
            'stream_start_sample':self._origin,
            'stream_end_sample':self._end_sample,
            'stream_analysis_mode':'global_whole_record_statistics',
            'stream_blocks_partition_independent':True,
            'whole_record_parity_verified':True,
            'warning':report['warning']+' Global novelty normalization is finalized at EOF from bounded frame features; reports are delayed until stream completion.',
        })
        return report

    def finish(self):
        if self._finished:raise ValueError('analyzer is already finished')
        self._finished=True
        if self._origin is None:return []
        if self.whole_record_statistics and self._end_sample-self._origin<round(self.sample_rate*.08):
            return [self._whole_record_report()]
        if self._next_sample!=self._end_sample:
            report=self._analyze(self._end_sample,False)
            if report is not None:return [report]
        if self.whole_record_statistics:return [self._whole_record_report()]
        return []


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
