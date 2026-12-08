"""Observation-constrained beat hypotheses. No pretrained beat/downbeat network."""
import numpy as np
from scipy import signal
from nativeear import audio
from advanced import spectral_attacks


def track_rhythm(x,sr,min_bpm=55,max_bpm=210):
    a=audio(x,sr)
    if len(a)>60*sr or not 30<=min_bpm<max_bpm<=300:raise ValueError('bounded recording and valid tempo range required')
    return _track_rhythm_from_attacks(a,sr,spectral_attacks(a,sr),min_bpm,max_bpm)

def _track_rhythm_from_attacks(a,sr,d,min_bpm=55,max_bpm=210):
    t=d['times_s'];y=d['novelty'];hop=d['resolution_s']
    empty={'status':'insufficient_periodic_evidence','beat_candidates_s':[],'local_bpm':[],'median_bpm':None,'periodicity':0.,'meter_hypotheses':[],'downbeats_verified':False,'warning':'Acoustic pulses are not verified musical beats; octave and meter ambiguity remain.'}
    if len(a)/sr<2 or np.max(np.abs(a))<1e-7:return empty
    p,_=signal.find_peaks(np.r_[0,y,0],height=max(.10,np.median(y)+2*np.median(abs(y-np.median(y)))),distance=max(1,round(.075/hop)))
    p=p-1;p=p[(p>=0)&(p<len(t))];p=p[t[p]<len(a)/sr]
    if len(p)<4:return empty
    # Local autocorrelation, biased toward observations with repeated acoustic energy.
    lo=max(1,int(np.ceil(60/max_bpm/hop)));hi=int(np.floor(60/min_bpm/hop))
    periods=[];strength=[]
    for i in p:
        h=int(round(3/hop));v=y[max(0,i-h):min(len(y),i+h+1)];v=v-v.mean()
        c=signal.correlate(v,v,method='fft')[len(v)-1:]
        if len(c)<=hi or c[0]<1e-10:periods.append((lo+hi)/2);strength.append(0.);continue
        q=c[lo:hi+1]/c[0];peaks,_=signal.find_peaks(np.r_[0,q,0]);peaks=peaks-1;peaks=peaks[(peaks>=0)&(peaks<len(q))]
        k=int(peaks[np.argmax(q[peaks])]) if len(peaks) else int(q.argmax());periods.append(k+lo);strength.append(max(0.,float(q[k])))
    periods=np.asarray(periods);strength=np.asarray(strength);periodicity=float(np.median(strength))
    if periodicity<.13:return {**empty,'periodicity':periodicity}
    # DP selects an observed pulse path; allows one missed pulse but never fabricates its timestamp.
    score=y[p].copy();prev=np.full(len(p),-1,int);count=np.ones(len(p),int)
    for i in range(len(p)):
        for j in range(i-1,-1,-1):
            gap=p[i]-p[j]
            if gap>2.25*hi:break
            if gap<.75*lo:continue
            expected=(periods[i]+periods[j])/2
            steps=int(np.clip(round(gap/expected),1,2));ratio=gap/(expected*steps)
            if not .65<=ratio<=1.5:continue
            reward=score[j]+y[p[i]]+.45-5*np.log(ratio)**2-.55*(steps-1)
            if reward>score[i]:score[i]=reward;prev[i]=j;count[i]=count[j]+1
    i=int(score.argmax());path=[]
    while i>=0:path.append(i);i=prev[i]
    path=np.array(path[::-1]);beats=t[p[path]]
    if len(beats)<4:return {**empty,'periodicity':periodicity}
    gaps=np.diff(beats);local=[]
    for k,g in enumerate(gaps):
        expected=(periods[path[k]]+periods[path[k+1]])*.5*hop
        # Distinguish an interval measurement from a proposed missing pulse.
        ratio=g/expected;agree=abs(periods[path[k]]-periods[path[k+1]])<=.15*max(periods[path[k]],periods[path[k+1]])
        steps=2 if agree and 1.75<=ratio<=2.25 else 1;bpm=60*steps/g
        local.append({'start_s':float(beats[k]),'end_s':float(beats[k+1]),'bpm':float(bpm),'observed_interval_bpm':float(60/g),'possible_skipped_pulse':steps>1,'local_period_agreement':bool(agree)})
    # Accent repetition is evidence for a meter hypothesis, not a downbeat label.
    meter=[];acc=y[p[path]]
    for m in (3,4):
        if len(acc)<3*m:continue
        n=len(acc)//m*m;v=acc[:n].reshape(-1,m);means=v.mean(0);phase=int(means.argmax());contrast=float((means[phase]-np.median(means))/max(means[phase],1e-12))
        consistency=float(np.mean(v.argmax(1)==phase))
        if contrast>.15 and consistency>=.67:meter.append({'beats_per_cycle_candidate':m,'accent_phase_index':phase,'accent_consistency':consistency,'accent_times_s':beats[phase::m].tolist()})
    return {**empty,'status':'observed_pulse_hypothesis','beat_candidates_s':beats.tolist(),'local_bpm':local,'median_bpm':float(np.median([r['bpm'] for r in local])),'periodicity':periodicity,'meter_hypotheses':meter,'time_resolution_s':hop}
