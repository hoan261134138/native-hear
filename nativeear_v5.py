"""NativeEar integrated review: local media, blind observations, timing audit, PCM stream.
No downloaded weights, no automatic recording or editing, no network inference.
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
from scipy import signal, optimize
from nativeear import audio, read_wav, analyze, db, pitch_direction
from advanced import pursue, spectral_attacks, rhythm_grid, masking_proxy
from ear_v3 import fingerprint_search, quality

MAX_SECONDS=20
MAX_ASSETS=20

def _local(path):
    p=Path(path).expanduser().resolve(strict=True)
    if not p.is_file():raise ValueError('a local regular file is required')
    return p

def _run(cmd,timeout=60):
    try:return subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=timeout).stdout
    except subprocess.CalledProcessError as exc:raise ValueError('media decode failed: '+exc.stderr.decode(errors='replace')[-1000:]) from exc

def decode_media(path,max_seconds=MAX_SECONDS):
    """Read local WAV or decode first local audio stream with installed FFmpeg. Keep native rate/channels."""
    if not 0<max_seconds<=60:raise ValueError('max_seconds must be in (0,60]')
    p=_local(path)
    if p.suffix.lower()=='.wav':
        if p.stat().st_size>max_seconds*192000*2*8+1048576:raise ValueError('WAV exceeds bounded input size')
        x,sr=read_wav(p)
    else:
        if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):raise ValueError('FFmpeg and ffprobe must already be installed for non-WAV files')
        info=json.loads(_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_entries','stream=sample_rate,channels','-of','json',str(p)]))
        streams=info.get('streams',[])
        if not streams:raise ValueError('no audio stream')
        sr=int(streams[0]['sample_rate']);ch=int(streams[0]['channels'])
        if not 8000<=sr<=192000 or ch not in (1,2):raise ValueError('only native mono/stereo audio at 8–192 kHz supported')
        raw=_run(['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe','-i',str(p),'-map','0:a:0','-vn','-sn','-dn','-t',str(max_seconds+.1),'-c:a','pcm_f32le','-f','f32le','pipe:1'])
        if len(raw)%(4*ch):raise ValueError('incomplete decoded audio frame')
        x=audio(np.frombuffer(raw,dtype='<f4').reshape(-1,ch),sr)
    if len(x)>round(max_seconds*sr):raise ValueError('audio exceeds duration limit; supply a shorter segment')
    return x,sr

def _assets(path,sr):
    if path is None:return {}
    p=_local(path);mapping=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(mapping,dict) or len(mapping)>MAX_ASSETS:raise ValueError('assets must be a mapping of at most 20 keys to local files')
    refs={}
    for label,name in mapping.items():
        if not isinstance(label,str) or not label or not isinstance(name,str):raise ValueError('invalid asset mapping')
        a,rate=decode_media(p.parent/name,max_seconds=10)
        if rate!=sr:
            g=math.gcd(rate,sr);a=signal.resample_poly(a,sr//g,rate//g,axis=0)
        refs[label]=a
    return refs

def _match(x,sr,refs,rates=(.85,.9,1.,1.05,1.1,1.15),threshold=.65):
    if len(refs)>MAX_ASSETS:raise ValueError('at most 20 references')
    if refs:
        result=pursue(x,sr,refs,rates=rates,threshold=threshold,max_hits=100)
        residual=result.pop('residual');return result,residual
    return {'hits':[],'residual_energy_ratio':1. if np.any(x) else 0.,'search_limit_reached':False},x

def _audit(handoff,observations,refs,duration):
    """Assignment occurs only after blind detection; preserve event IDs and boundary uncertainty."""
    vp=handoff.get('project_metadata',{}).get('video_parameters',{});fps=float(vp.get('frame_rate_fps',60));total_frames=vp.get('total_frames')
    if not math.isfinite(fps) or not 1<=fps<=240:raise ValueError('invalid frame rate')
    events=handoff.get('events_timeline',[])
    if not isinstance(events,list) or len(events)>2000:raise ValueError('invalid timeline or too many events')
    rows=[];groups={};manifest=handoff.get('asset_manifest',{});hits=observations['reference_hits'];used=set();ids=set()
    for i,e in enumerate(events):
        key=e['sfx_asset_key'];t=float(e['target_contact_time_sec']);eid=str(e.get('id',i))
        if eid in ids or not math.isfinite(t):raise ValueError('duplicate event id or non-finite time')
        ids.add(eid);offset=float(manifest.get(key,{}).get('peak_transient_offset_sec',0))
        if not math.isfinite(offset) or offset<0:raise ValueError('invalid transient offset')
        row={'id':eid,'asset':key,'expected_s':t,'offset_s':offset,'status':'unmatched_expected','action':'review_manually'};rows.append(row)
        frame=e.get('target_contact_frame');outside_video=frame is not None and total_frames is not None and not 0<=float(frame)<float(total_frames)
        if not 0<=t<duration or outside_video:row['status']='outside_recording';row['reason']='declared video frame outside valid range' if outside_video else 'audio time outside valid range'
        elif key not in refs:row['status']='reference_unavailable'
        elif t-offset<0:row['status']='boundary_truncated_reference'
        else:groups.setdefault(key,[]).append(i)
    for key,indexes in groups.items():
        candidates=[j for j,h in enumerate(hits) if h['asset']==key]
        if not candidates:continue
        expected=np.array([rows[i]['expected_s'] for i in indexes]);offset=rows[indexes[0]]['offset_s'];observed=np.array([hits[j]['start_s']+offset/hits[j]['rate'] for j in candidates]);m,n=len(expected),len(observed);limit=.25
        d=np.abs(expected[:,None]-observed);cost=np.full((m+n,m+n),1e6);cost[:m,:n]=np.where(d<=limit,d,1e6)
        for a in range(m):cost[a,n+a]=limit
        for b in range(n):cost[m+b,b]=limit
        cost[m:,n:]=0
        aa,bb=optimize.linear_sum_assignment(cost)
        for a,b in zip(aa,bb):
            if a>=m or b>=n or d[a,b]>limit:continue
            i,j=indexes[a],candidates[b];used.add(j);err=float(observed[b]-expected[a]);h=hits[j];status='within_frame' if abs(err)<=1/fps+1e-10 else 'timing_discrepancy'
            rows[i].update(status=status,observed_s=float(observed[b]),error_ms=err*1000,similarity=h['similarity'],reference_rate=h['rate'],suggested_shift_ms=-err*1000 if status=='timing_discrepancy' else 0.,action='inspect_before_shift' if status=='timing_discrepancy' else 'no_timing_change_indicated')
    return {'fps':fps,'one_frame_ms':1000/fps,'events':rows,'unassigned_hits':[h for j,h in enumerate(hits) if j not in used],'warning':'Expected timeline is not visual evidence. Unmatched is not proof of missing sound; extra matches are review candidates. Offsets must be independently validated. Do not auto-edit.'}

def stem_evidence(mix,music,sr):
    a=audio(mix,sr);b=audio(music,sr)
    if a.shape!=b.shape:raise ValueError('aligned music stem must have identical length and channel count')
    # Only use a caller-provided, aligned stem. No claim that subtraction is actual source isolation.
    den=np.sum(b*b,axis=0);g=np.divide(np.sum(a*b,axis=0),den,out=np.zeros_like(den),where=den>1e-12);g=np.clip(g,0,4);estimated=b*g;res=a-estimated
    return {'estimated_music_gains':g.tolist(),'remaining_rms_dbfs':db(np.sqrt(np.mean(res*res))),'music_rms_dbfs':db(np.sqrt(np.mean(estimated*estimated))),'overlap':masking_proxy(res,estimated,sr),'subtraction_is_hypothesis':True,'warning':'Aligned known music only. Gain fit may absorb correlated effects. Residual is not a verified clean SFX stem.'}

def review_array(x,sr,refs=None,handoff=None,*,fingerprints=False,model=None,music=None):
    return _review_array(x,sr,refs,handoff,fingerprints=fingerprints,model=model,music=music)

def _review_array(x,sr,refs=None,handoff=None,*,fingerprints=False,model=None,music=None,_full_attacks=None):
    from advanced import _rhythm_grid_from_attacks
    start=time.perf_counter();x=audio(x,sr);refs=refs or {}
    if len(x)>MAX_SECONDS*sr:raise ValueError('review limit 20s')
    match,residual=_match(x,sr,refs);measurements=analyze(x,sr)
    full_attacks=spectral_attacks(x,sr) if _full_attacks is None else _full_attacks
    residual_attacks=full_attacks if residual is x else spectral_attacks(residual,sr)
    obs={'reference_hits':match['hits'],'unclassified_attacks_s':residual_attacks['candidates_s'],'reference_search_truncated':match['search_limit_reached'],'residual_energy_ratio':match['residual_energy_ratio'],'fingerprint_candidates':[],'learned':{'status':'untrained','events':[]}}
    if fingerprints and refs:obs['fingerprint_candidates']=fingerprint_search(x,sr,refs,rates=(.85,1.,1.15),pitch_steps=(-2,0,2))
    if model is not None:
        import ear_v4
        m,meta=model
        if meta['kind']!='events':raise ValueError('event model required')
        learned=ear_v4.infer(x,sr,m,meta);learned.pop('scores',None);obs['learned']=learned
    result={'schema_version':'0.5','measurements':measurements,'quality_proxies':quality(x,sr),'pitch':pitch_direction(x,sr),'rhythm':_rhythm_grid_from_attacks(full_attacks),'observations':obs,'audit':None,'warning':'Observations derive from actual samples; references and local neural labels are fallible. No open-ended semantic hearing or visual confirmation.'}
    if music is not None:result['aligned_music']=stem_evidence(x,music,sr)
    if handoff is not None:result['audit']=_audit(handoff,obs,refs,len(x)/sr)
    result['elapsed_s']=time.perf_counter()-start
    return result

def review_file(path,assets=None,handoff=None,model=None,music=None,fingerprints=False):
    x,sr=decode_media(path);refs=_assets(assets,sr);h=json.loads(_local(handoff).read_text(encoding='utf-8-sig')) if handoff else None
    m=None
    if model:
        from nativeear_v4 import load_model
        m=load_model(_local(model))
    b=None
    if music:
        b,rate=decode_media(music)
        if rate!=sr:raise ValueError('music stem sample rate differs; align externally')
    return review_array(x,sr,refs,h,fingerprints=fingerprints,model=m,music=b)

def compare_reports(before,after):
    if before.get('audit') is None or after.get('audit') is None:raise ValueError('both reports require same handoff')
    a={e['id']:e for e in before['audit']['events']};b={e['id']:e for e in after['audit']['events']}
    if a.keys()!=b.keys() or before['audit']['fps']!=after['audit']['fps'] or any((a[k]['asset'],a[k]['expected_s'],a[k]['offset_s'])!=(b[k]['asset'],b[k]['expected_s'],b[k]['offset_s']) for k in a):raise ValueError('reports must share expected event IDs, assets, contact times, offsets and fps')
    rows=[]
    for k,v in a.items():
        w=b[k];e0=v.get('error_ms');e1=w.get('error_ms');change='not_comparable'
        if e0 is not None and e1 is not None:
            d=abs(e1)-abs(e0);change='improved_timing' if d<-.1 else 'worsened_timing' if d>.1 else 'unchanged_timing'
        elif e0 is None and e1 is not None:change='new_reference_match'
        elif e0 is not None and e1 is None:change='reference_match_lost'
        rows.append({'id':k,'before_status':v['status'],'after_status':w['status'],'before_error_ms':e0,'after_error_ms':e1,'change':change})
    return {'events':rows,'unassigned_hits_before':len(before['audit']['unassigned_hits']),'unassigned_hits_after':len(after['audit']['unassigned_hits']),'warning':'Timing comparison only; not a subjective quality verdict. Validate actual visual contact and listen to ambiguous cases.'}

class StreamReview:
    """Bounded overlap stream; absolute sample clock, half-open ownership, no timeline hints."""
    def __init__(self,sr,channels,refs=None,block_s=1.,rates=(1.,),threshold=.65):
        if not 8000<=sr<=192000 or channels not in (1,2) or not .1<=block_s<=5:raise ValueError('invalid stream format or block size')
        self.sr=int(sr);self.channels=channels;self.refs=refs or {};self.rates=tuple(rates);self.threshold=threshold
        if not self.rates or not all(.5<=r<=2 for r in self.rates) or len(self.refs)>MAX_ASSETS:raise ValueError('invalid reference or rate limits')
        for ref in self.refs.values():
            if len(audio(ref,sr))>sr*5:raise ValueError('stream references limited to 5s; trim longer references explicitly')
        self.block=max(1,round(block_s*sr));self.context=max(round(.15*sr),math.ceil(max((len(r) for r in self.refs.values()),default=0)/min(self.rates))+round(.06*sr));self._buf=np.empty((0,channels));self._base=0;self._next=0;self._received=0;self._closed=False
    @property
    def buffered_samples(self):return len(self._buf)
    def _drain(self,final=False):
        reports=[]
        while self._next<self._received:
            end=min(self._next+self.block,self._received)
            if not final and (end-self._next<self.block or self._received<end+self.context):break
            lo=max(self._base,self._next-self.context);hi=min(self._received,end+self.context);x=self._buf[lo-self._base:hi-self._base];match,residual=_match(x,self.sr,self.refs,self.rates,self.threshold);hits=[]
            for h in match['hits']:
                p=lo+round(h['start_s']*self.sr)
                if self._next<=p<end:
                    hits.append({**h,'start_s':p/self.sr,'end_s':(lo+round(h['end_s']*self.sr))/self.sr,'start_sample':p})
            attacks=[]
            for t in spectral_attacks(residual,self.sr)['candidates_s']:
                p=lo+round(t*self.sr)
                if self._next<=p<end:attacks.append(p/self.sr)
            reports.append({'start_sample':self._next,'finalized_through_sample':end,'reference_hits':hits,'unclassified_attacks_s':attacks,'search_truncated':match['search_limit_reached'],'sample_rate':self.sr,'lookahead_s':self.context/self.sr,'warning':'Window-local reference evidence, not continuous semantic recognition; boundary/overlap errors possible.'});self._next=end;drop=max(0,self._next-self.context-self._base);self._buf=self._buf[drop:].copy();self._base+=drop
        return reports
    def feed(self,x):
        if self._closed:raise ValueError('stream already closed')
        a=audio(x,self.sr)
        if a.shape[1]!=self.channels:raise ValueError('channel format changed')
        reports=[]
        for i in range(0,len(a),self.block):
            q=a[i:i+self.block];self._buf=np.concatenate((self._buf,q));self._received+=len(q);reports.extend(self._drain())
        return reports
    def finish(self):
        if self._closed:return []
        r=self._drain(final=True);self._closed=True;self._buf=np.empty((0,self.channels));return r

def read_pcm(stream,channels,frames=4096):
    if channels not in (1,2) or not 1<=frames<=192000:raise ValueError('invalid PCM format')
    size=2*channels;pending=b''
    while True:
        chunk=stream.read(frames*size)
        if not chunk:break
        pending+=chunk;n=len(pending)//size*size
        if n:yield np.frombuffer(pending[:n],dtype='<i2').reshape(-1,channels).astype(float)/32768.;pending=pending[n:]
    if pending:raise ValueError('incomplete PCM sample frame at EOF')

def _json(path):return json.loads(_local(path).read_text(encoding='utf-8-sig'))
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    r=s.add_parser('review');r.add_argument('media');r.add_argument('--assets');r.add_argument('--handoff');r.add_argument('--model');r.add_argument('--music');r.add_argument('--fingerprints',action='store_true');r.add_argument('--out')
    c=s.add_parser('compare');c.add_argument('before');c.add_argument('after');c.add_argument('--out')
    t=s.add_parser('stream');t.add_argument('--sample-rate',type=int,default=48000);t.add_argument('--channels',type=int,choices=(1,2),default=2);t.add_argument('--assets');t.add_argument('--block',type=float,default=1.);t.add_argument('--rate-variants',action='store_true')
    a=p.parse_args()
    if a.cmd=='stream':
        stream=StreamReview(a.sample_rate,a.channels,_assets(a.assets,a.sample_rate),a.block,rates=(.85,1.,1.15) if a.rate_variants else (1.,))
        for block in read_pcm(sys.stdin.buffer,a.channels):
            for result in stream.feed(block):print(json.dumps(result,allow_nan=False),flush=True)
        for result in stream.finish():print(json.dumps(result,allow_nan=False),flush=True)
        return
    result=review_file(a.media,a.assets,a.handoff,a.model,a.music,a.fingerprints) if a.cmd=='review' else compare_reports(_json(a.before),_json(a.after))
    data=json.dumps(result,indent=2,allow_nan=False)
    if a.out:
        # Never overwrite existing files (including the media or handoff).
        with Path(a.out).open('x',encoding='utf-8') as f:f.write(data+'\n')
    print(data)
if __name__=='__main__':main()
