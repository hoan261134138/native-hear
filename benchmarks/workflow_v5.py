"""Controlled blind edit audit and streaming benchmark. No real SFX, no model training."""
import sys,time,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from nativeear_v5 import review_array,StreamReview,compare_reports
from nativeear import align

def main():
    sr=16000;rng=np.random.default_rng(2026);duration=13.5333;n=round(sr*duration);t=np.arange(n)/sr
    refs={}
    for k,d in [('punch',.09),('slam',.14),('ring',.11),('whoosh',.12)]:
        q=np.arange(round(sr*d))/sr;refs[k]=(rng.normal(0,.19,len(q))*np.exp(-q*14))[:,None]
    events=[{'id':f'E{i:02}','sfx_asset_key':list(refs)[i%4],'target_contact_time_sec':round(.40+i*.55,6)} for i in range(22)]
    # Expected contacts, waveform starts are 10 ms earlier. E08 omitted; E12 late 80ms; add unplanned punch.
    h={'project_metadata':{'video_parameters':{'frame_rate_fps':60,'total_frames':812}},'events_timeline':events,'asset_manifest':{k:{'peak_transient_offset_sec':.01} for k in refs}}
    background=np.column_stack((.015*np.sin(2*np.pi*130*t),.017*np.sin(2*np.pi*250*t)))+rng.normal(0,.003,(n,2))
    def render(defects):
        x=background.copy();truth={k:[] for k in refs}
        for i,e in enumerate(events):
            if defects and i==8:continue
            k=e['sfx_asset_key'];start=e['target_contact_time_sec']-.01+(.08 if defects and i==12 else 0);p=round(start*sr);x[p:p+len(refs[k])]+=refs[k]*np.array([[.8,1.1]]);truth[k].append(p/sr)
        if defects:
            p=round(12.82*sr);x[p:p+len(refs['punch'])]+=refs['punch']*np.array([[.8,1.1]]);truth['punch'].append(p/sr)
        return x,truth
    before,truth=render(True);after,_=render(False);st=time.perf_counter();r0=review_array(before,sr,refs,h);r1=review_array(after,sr,refs,h);elapsed=time.perf_counter()-st;comp=compare_reports(r0,r1)
    def score(hits):
        result={k:align(v,[hit['start_s'] for hit in hits if hit['asset']==k],.016667) for k,v in truth.items()};matches=[z for v in result.values() for z in v['matched']];return {'true_positives':len(matches),'missed':sum(len(v['missing']) for v in result.values()),'extra':sum(len(v['extra']) for v in result.values()),'max_abs_start_error_ms':max((abs(z['error_ms']) for z in matches),default=None)}
    # Stream at 48 kHz, exact resampled source/mix. Stream time is relative to PCM start.
    from scipy.signal import resample_poly
    stream_sr=48000;xx=resample_poly(before,3,1,axis=0);rr={k:resample_poly(v,3,1,axis=0) for k,v in refs.items()};stream=StreamReview(stream_sr,2,rr,block_s=.75);hits=[];peak_buffer=0;st=time.perf_counter()
    for p in range(0,len(xx),2048):
        for out in stream.feed(xx[p:p+2048]):hits+=out['reference_hits']
        peak_buffer=max(peak_buffer,stream.buffered_samples)
    for out in stream.finish():hits+=out['reference_hits']
    streaming=time.perf_counter()-st
    print(json.dumps({'fixture':'procedural 13.53s stereo with known noise-burst references, 22 expected events, one omitted, one shifted +80ms, one extra; corrected version uses exact intended events','offline_two_reviews_seconds':elapsed,'offline_detection':score(r0['observations']['reference_hits']),'before_status_counts':{s:sum(e['status']==s for e in r0['audit']['events']) for s in sorted({e['status'] for e in r0['audit']['events']})},'after_status_counts':{s:sum(e['status']==s for e in r1['audit']['events']) for s in sorted({e['status'] for e in r1['audit']['events']})},'omission_status':r0['audit']['events'][8]['status'],'late_event_error_ms':r0['audit']['events'][12].get('error_ms'),'unassigned_before':comp['unassigned_hits_before'],'unassigned_after':comp['unassigned_hits_after'],'stream_48k':{**score(hits),'processing_seconds':streaming,'audio_seconds':len(xx)/stream_sr,'peak_retained_samples_after_feed':peak_buffer,'lookahead_s':stream.context/stream_sr},'warning':'Synthetic references with simple backgrounds. Development container, not hardware capture, perceptual hearing, or Qwen benchmark.'},indent=2,allow_nan=False))
if __name__=='__main__':main()
