"""Synthetic forward-only comparison of four original vs shared mono frontends."""
import json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from acoustic_v7 import describe as spectral
from auditory_v9 import describe as auditory
from recognition_v8 import frontend
from token_v10 import waveform
from mono_v19 import mono_base

def main():
    torch.set_num_threads(2);rng=np.random.default_rng(42);out={}
    for seconds in (2,8):
        sr=48000;x=rng.normal(0,.1,(sr*seconds,2));x.setflags(write=False);times=[[],[]];equal=True
        for i in range(6):
            results={}
            for k in (0,1) if i%2==0 else (1,0):
                t=time.perf_counter();b=mono_base(x,sr) if k else None;results[k]=[f(x,sr,_mono=b) for f in (spectral,auditory,frontend,waveform)];dt=time.perf_counter()-t
                if i:times[k].append(dt)
            equal &= all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(results[0],results[1]))
        old,new=map(statistics.median,times);out[str(seconds)+'s']={'original_seconds':times[0],'shared_seconds':times[1],'original_median_s':old,'shared_median_s':new,'speedup':old/new,'exact_output_match':bool(equal)}
    result={'scope':'synthetic stereo 48 kHz, four frontend computations only, not full review or actual Windows hardware, alternating order, 1 warmup + 5 measured repetitions, no training','results':out};print(json.dumps(result,indent=2));Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2));return 0 if all(v['exact_output_match'] for v in out.values()) else 1
if __name__=='__main__':raise SystemExit(main())
