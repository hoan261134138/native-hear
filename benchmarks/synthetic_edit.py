"""Synthetic 13.5s edit benchmark, not real-world perceptual accuracy."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import signal
from advanced import pursue
from nativeear import align
sr=16000;rng=np.random.default_rng(712);n=int(13.5333*sr);t=np.arange(n)/sr
refs={}
for i,k in enumerate(('punch','ring','slam','whoosh')):
    q=np.arange(round(sr*(.09+i*.025)))/sr
    refs[k]=rng.normal(size=len(q))*np.exp(-q*(22-i*3))*.13
mix=.045*np.sin(2*np.pi*130*t)+.035*np.sin(2*np.pi*250*t)+rng.normal(0,.009,n)
truth={k:[] for k in refs}
for i in range(22):
    k=list(refs)[i%4];rate=(1.,.9,1.1)[i%3];st=round((.2+i*.57)*sr)
    r=signal.resample(refs[k],round(len(refs[k])/rate));mix[st:st+len(r)]+=r*(.7+.2*(i%3));truth[k].append(st/sr)
start=time.perf_counter();d=pursue(mix,sr,refs,rates=(.9,1.,1.1),threshold=.48);elapsed=time.perf_counter()-start;out={}
for k,e in truth.items():out[k]=align(e,[h['start_s'] for h in d['hits'] if h['asset']==k],.03)
matched=sum(len(v['matched']) for v in out.values());extra=sum(len(v['extra']) for v in out.values());missing=sum(len(v['missing']) for v in out.values());errors=[abs(m['error_ms']) for v in out.values() for m in v['matched']]
print(json.dumps({'fixture':'procedural noise bursts plus tonal background, 16 kHz mono, 22 insertions, exact supplied reference variants','wall_seconds':elapsed,'matched':matched,'missing':missing,'extra':extra,'mean_abs_error_ms':float(np.mean(errors)) if errors else None,'residual_energy_ratio':d['residual_energy_ratio'],'note':'measured in development container; not laptop, real CapCut, or Qwen comparison'},indent=2))
