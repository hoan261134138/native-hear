"""Controlled synthetic parity/timing check; no training or real audio. Supply v0.16 source path."""
import argparse, json, os, pathlib, statistics, subprocess, sys, tempfile
import numpy as np
from scipy.io import wavfile

CHILD='''import json,sys,time,hashlib
from pathlib import Path
from deployment import Scope
from integrated_v14 import review
root=Path(sys.argv[1]);cases=json.loads(sys.argv[2]);result={}
for name,opts in cases.items():
    times=[];digests=[]
    for i in range(4):
        start=time.perf_counter();r=review(Scope([root]),**opts);dt=time.perf_counter()-start
        # All baseline semantic/acoustic results and provenance, not runtime metadata or new extension fields.
        for k in ('elapsed_s','runtime_profile','acoustic_scene','legacy_acoustic_evidence','capability_profile'):r.pop(k,None)
        h=hashlib.sha256(json.dumps(r,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if i:times.append(dt);digests.append(h)
    result[name]={'seconds':times,'digests':digests}
print(json.dumps(result,allow_nan=False))'''

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);a=p.parse_args();current=pathlib.Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td);rng=np.random.default_rng(832)
        t=np.arange(5*16000)/16000;v=.15*np.sin(2*np.pi*440*t)*(.5+.5*np.cos(2*np.pi*2*t));ref=rng.normal(0,.15,1600).astype(np.float32);v[8000:9600]+=ref;v[24000:25600]+=ref
        wavfile.write(root/'mix.wav',16000,np.column_stack([v,np.roll(v,16)]).astype(np.float32));wavfile.write(root/'ref.wav',16000,ref);(root/'assets.json').write_text(json.dumps({'pulse':'ref.wav'}))
        t=np.arange(8*48000)/48000;v=.1*np.sin(2*np.pi*250*t)*(1+np.cos(2*np.pi*2*t));wavfile.write(root/'wide.wav',48000,np.column_stack([v,-v]).astype(np.float32))
        cases={'five_sec_stereo_with_reference':{'media':'mix.wav','assets':'assets.json','include_stems':True},'eight_sec_48khz_stereo':{'media':'wide.wav'}}
        env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');env.pop('PYTHONPATH',None)
        r=[]
        for path in (pathlib.Path(a.baseline).resolve(),current):
            q=subprocess.run([sys.executable,'-c',CHILD,td,json.dumps(cases)],cwd=path,env=env,text=True,capture_output=True,check=True,timeout=120);r.append(json.loads(q.stdout))
        out={'scope':'synthetic CPU wall-time check on development container only; 1 warmup + 3 measured repetitions per case/version; no model training or real audio benchmark','threads':2,'results':{}}
        for k in cases:
            x,y=r[0][k],r[1][k];old,new=statistics.median(x['seconds']),statistics.median(y['seconds']);out['results'][k]={'baseline_seconds':x['seconds'],'new_seconds':y['seconds'],'baseline_median_s':old,'new_median_s':new,'speedup':old/new,'baseline_fields_exact_digest_match':len(set(x['digests']+y['digests']))==1}
        pathlib.Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));return 0 if all(x['baseline_fields_exact_digest_match'] for x in out['results'].values()) else 1
if __name__=='__main__':raise SystemExit(main())
