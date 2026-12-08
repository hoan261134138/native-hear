"""Independent procedural stress fixtures; fingerprint candidate ranking, not audio semantics."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import signal
from ear_v3 import fingerprint_search, stretch, pitch_shift
sr=16000;rng=np.random.default_rng(73);t=np.arange(7200)/sr
refs={}
for k in range(3):
    x=np.zeros(len(t))
    for i in range(6):
        a=i*1000; q=np.arange(1200)/sr;f=rng.uniform(240,2400);x[a:a+1200]+=np.sin(2*np.pi*f*q)*np.hanning(1200)*.18
    refs['tonal_'+str(k)]=x
for k in range(3):refs['noise_'+str(k)]=rng.normal(0,.15,len(t))*np.exp(-t*(10+k*3))
results=[];start=time.perf_counter()
for label,ref in refs.items():
    for mode,rate,pitch in [('eq',1,0),('stretch',1.15,0),('pitch',1,2)]:
        x=stretch(ref,sr,rate);x=pitch_shift(x,sr,pitch) if pitch else x;x=signal.sosfilt(signal.butter(2,500,'highpass',fs=sr,output='sos'),x,axis=0)[:,0]; mix=rng.normal(0,.008,sr*2)+.015*np.sin(2*np.pi*180*np.arange(sr*2)/sr);p=9600;mix[p:p+len(x)]+=.8*x
        hits=fingerprint_search(mix,sr,refs,rates=(1,1.15),pitch_steps=(0,2));h=hits[0] if hits else None;ok=bool(h and h['asset']==label and abs(h['start_s']-.6)<=.05)
        results.append({'label':label,'mode':mode,'top1_correct_within_50ms':ok,'top1':h})
print(json.dumps({'cases':len(results),'top1_correct':sum(r['top1_correct_within_50ms'] for r in results),'tonal_correct':sum(r['top1_correct_within_50ms'] for r in results if r['label'].startswith('tonal')),'noise_correct':sum(r['top1_correct_within_50ms'] for r in results if r['label'].startswith('noise')),'wall_s':time.perf_counter()-start,'cases_detail':results,'note':'Generated reference fixtures, known transformation hypotheses. Not real sound effects or CapCut; top1 only, no precision estimate.'},indent=2))
