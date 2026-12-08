"""Deterministic procedural test: unseen generator seeds, not real-world audio."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from scipy import signal
import ear_v4 as e
SR=16000

def generate(seed):
    rng=np.random.default_rng(seed);n=SR*2;t=np.arange(n)/SR
    bg=.02*np.sin(2*np.pi*rng.uniform(70,140)*t)+rng.normal(0,.006,n);x=bg.copy();ev=[]
    for label,band in [('low',(140,320)),('high',(1100,2100))]:
        if rng.random()<.25:continue
        dur=rng.uniform(.22,.5);ns=int(dur*SR);s=int(rng.uniform(.08,1.4)*SR);tt=np.arange(ns)/SR
        # Different frequencies, starts, durations, levels and phase; smooth 10 ms fades.
        a=rng.uniform(.06,.18)*np.sin(2*np.pi*rng.uniform(*band)*tt+rng.uniform(0,6.28));fade=np.minimum(1,np.minimum(np.arange(ns),np.arange(ns)[::-1])/160);x[s:s+ns]+=a*fade;ev.append({'label':label,'start_s':s/SR,'end_s':(s+ns)/SR})
    return x,SR,ev

def main():
    torch.set_num_threads(2);train=[generate(i) for i in range(32)];test=[generate(1000+i) for i in range(20)];start=time.perf_counter();p,ssl=e.pretrain([(x,sr) for x,sr,_ in train],epochs=8,seed=6);m,meta=e.fit(train,epochs=20,seed=7,pretrained=p);training=time.perf_counter()-start
    start=time.perf_counter();pred=[e.infer(x,sr,m,meta)['events'] for x,sr,_ in test];infer=time.perf_counter()-start
    results={}
    for tol in [.016667,.05,.10]:
        r=[e.event_metrics(a,b,tol) for (_,_,a),b in zip(test,pred)];tp,fp,fn=[sum(v[k] for v in r) for k in ('tp','fp','fn')];results[str(tol)]={'tp':tp,'fp':fp,'fn':fn,'f1':2*tp/(2*tp+fp+fn),'onset_mae_ms':sum(v['tp']*(v['onset_mae_ms'] or 0) for v in r)/tp if tp else None}
    neg=[]
    for i in range(8):
        rng=np.random.default_rng(9000+i);x=rng.normal(0,.03,SR*2);neg.append(len(e.infer(x,SR,m,meta)['events']))
    def stems(seed):
        rng=np.random.default_rng(seed);t=np.arange(SR)/SR;return np.stack([.2*np.sin(2*np.pi*rng.uniform(140,320)*t),.2*np.sin(2*np.pi*rng.uniform(1100,2100)*t)])
    sep,loss=e.train_separator([stems(i) for i in range(12)],epochs=12,seed=3);sdri=[];consistency=[]
    for i in range(10):
        a=stems(800+i);mix=a.sum(0);out=e.separate(mix,sep);sdr=lambda s,p:10*np.log10(np.sum(s*s)/max(np.sum((s-p)**2),1e-12));sdri.extend([sdr(s,p)-sdr(s,mix) for s,p in zip(a,out)]);consistency.append(float(np.max(abs(out.sum(0)-mix))))
    r={'warning':'Procedural tonal tasks only. No real CapCut, novel sound semantics or Qwen comparison. Training/test generator seeds differ but share synthesis rules.','train_clips':len(train),'test_clips':len(test),'parameters':meta['parameters'],'training_seconds':training,'inference_seconds_for_40s':infer,'event_metrics':results,'noise_negative_clips':len(neg),'noise_negative_false_events':sum(neg),'masked_loss_first_last':[ssl[0]['masked_loss'],ssl[-1]['masked_loss']],'separator_loss_first_last':[loss[0],loss[-1]],'separator_mean_sdr_improvement_db':float(np.mean(sdri)),'separator_max_reconstruction_error':max(consistency)};print(json.dumps(r,indent=2));Path(__file__).with_name('learned_v4.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
