"""NativeEar integrated review: local media, blind observations, timing audit, PCM stream.
No downloaded weights, no automatic recording or editing, no network inference.
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys, time, shutil, wave
from pathlib import Path
from threading import Event, Thread, Timer
from uuid import uuid4
import numpy as np
from scipy import signal, optimize
from scipy.io import wavfile
from nativeear import audio, read_wav, analyze, db, pitch_direction
from advanced import ChunkedSpectralAttackAnalyzer, pursue, spectral_attacks, rhythm_grid, masking_proxy
from ear_v3 import fingerprint_search, quality
from pcm_v21 import PCMChunk, iter_float32_pcm

MAX_SECONDS=20
MAX_ASSETS=20
DECODE_CHUNK_FRAMES=8192
FFPROBE_OUTPUT_LIMIT=1024*1024

def _local(path):
    p=Path(path).expanduser().resolve(strict=True)
    if not p.is_file():raise ValueError('a local regular file is required')
    return p

def _run(cmd,timeout=60):
    process=None
    reader=None
    output=bytearray()
    overflow=Event()
    read_errors=[]
    try:
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        if process.stdout is None:raise ValueError('media probe stdout pipe unavailable')
        def drain():
            try:
                while len(output)<=FFPROBE_OUTPUT_LIMIT:
                    part=process.stdout.read(min(65536,FFPROBE_OUTPUT_LIMIT+1-len(output)))
                    if not part:break
                    output.extend(part)
                if len(output)>FFPROBE_OUTPUT_LIMIT:overflow.set()
            except OSError as exc:
                read_errors.append(exc)
        reader=Thread(target=drain,daemon=True)
        reader.start()
        deadline=time.monotonic()+timeout
        while process.poll() is None:
            if overflow.is_set():
                process.terminate()
                process.wait(timeout=2)
                raise ValueError('media probe output exceeds 1 MiB')
            if time.monotonic()>=deadline:
                process.kill();process.wait()
                raise ValueError('media probe timed out')
            time.sleep(.01)
        reader.join(timeout=2)
        if reader.is_alive():
            process.kill()
            raise ValueError('media probe reader did not terminate')
        if overflow.is_set():raise ValueError('media probe output exceeds 1 MiB')
        if read_errors:raise ValueError(f'media probe output read failed: {read_errors[0]}')
        if process.returncode:raise ValueError(f'media probe failed with exit code {process.returncode}')
        return bytes(output)
    except OSError as exc:
        raise ValueError(f'media probe could not start: {exc}') from exc
    finally:
        if process is not None and process.poll() is None:
            process.kill();process.wait()
        if reader is not None and reader.is_alive():reader.join(timeout=2)
        if process is not None and process.stdout is not None:
            process.stdout.close()

def _validate_decode_limits(max_seconds,chunk_frames):
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0<max_seconds<=60:
        raise ValueError('max_seconds must be finite and in (0,60]')
    if type(chunk_frames) is not int or not 1<=chunk_frames<=192000:
        raise ValueError('chunk_frames must be an integer in [1,192000]')

def _normalize_wav_chunk(values):
    if values.dtype.kind=='u':
        return (values.astype(np.float64)-128)/128
    if values.dtype.kind=='i':
        return values.astype(np.float64)/(-np.iinfo(values.dtype).min)
    if values.dtype.kind=='f':
        return values.astype(np.float64,copy=False)
    raise ValueError('unsupported WAV PCM sample format')

def _iter_pcm_wav_chunks(wav,sample_rate,channels,width,frame_count,max_seconds,chunk_frames,stream_id):
    if not 8000<=sample_rate<=192000 or not 1<=channels<=2:
        raise ValueError('only native mono/stereo WAV at integer rates 8–192 kHz is supported')
    if width not in (1,2,3,4):
        raise ValueError('bounded WAV fallback supports integer PCM widths from 8 to 32 bits')
    if frame_count>math.floor(max_seconds*sample_rate):
        raise ValueError('audio exceeds duration limit; supply a shorter segment')
    frame_bytes=channels*width
    start=0
    while start<frame_count:
        count=min(chunk_frames,frame_count-start)
        raw=wav.readframes(count)
        if len(raw)!=count*frame_bytes:
            raise ValueError('WAV data ended before its declared frame count')
        if width==1:
            values=(np.frombuffer(raw,dtype=np.uint8).astype(np.float64)-128)/128
        elif width==2:
            values=np.frombuffer(raw,dtype='<i2').astype(np.float64)/32768
        elif width==3:
            packed=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.int32)
            integers=packed[:,0]|(packed[:,1]<<8)|(packed[:,2]<<16)
            integers=(integers^0x800000)-0x800000
            values=integers.astype(np.float64)/8388608
        else:
            values=np.frombuffer(raw,dtype='<i4').astype(np.float64)/2147483648
        samples=audio(values.reshape(count,channels),sample_rate)
        yield PCMChunk(samples,sample_rate,start,stream_id=stream_id)
        start+=count
    if wav.readframes(1):
        raise ValueError('WAV contains more frames than declared')

def iter_decode_media(path,max_seconds=MAX_SECONDS,*,chunk_frames=DECODE_CHUNK_FRAMES):
    """Yield bounded decoded PCM chunks with sample coordinates and explicit coverage.

    Coverage is only decoded-sample coverage. Container PTS continuity, codec
    priming and presentation-time alignment remain unknown in this adapter.
    """
    _validate_decode_limits(max_seconds,chunk_frames)
    p=_local(path)
    stream_id=uuid4().hex
    if p.suffix.lower()=='.wav':
        if p.stat().st_size>max_seconds*192000*2*8+1048576:raise ValueError('WAV exceeds bounded input size')
        try:
            sr,raw=wavfile.read(p,mmap=True)
        except (ValueError,TypeError,NotImplementedError):
            try:
                with wave.open(str(p),'rb') as wav:
                    params=wav.getparams()
                    if params.comptype!='NONE':
                        raise ValueError('compressed WAV is unsupported by the bounded WAV fallback')
                    yield from _iter_pcm_wav_chunks(wav,params.framerate,params.nchannels,
                                                    params.sampwidth,params.nframes,max_seconds,
                                                    chunk_frames,stream_id)
                    return
            except (wave.Error,EOFError) as exc:
                raise ValueError(f'WAV cannot be decoded by the bounded PCM fallback: {exc}') from exc
        if type(sr) is not int or not 8000<=sr<=192000:
            raise ValueError('only native audio at integer rates 8–192 kHz is supported')
        if raw.ndim==1:raw=raw[:,None]
        if raw.ndim!=2 or not 1<=raw.shape[1]<=2:
            raise ValueError('only mono/stereo WAV is supported')
        max_frames=math.floor(max_seconds*sr)
        if len(raw)>max_frames:
            raise ValueError('audio exceeds duration limit; supply a shorter segment')
        for start in range(0,len(raw),chunk_frames):
            end=min(start+chunk_frames,len(raw))
            samples=audio(_normalize_wav_chunk(raw[start:end]),sr)
            yield PCMChunk(samples,sr,start,stream_id=stream_id)
        return
    else:
        if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):raise ValueError('FFmpeg and ffprobe must already be installed for non-WAV files')
        info=json.loads(_run(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','a:0','-show_entries','stream=sample_rate,channels','-of','json',str(p)]))
        streams=info.get('streams',[])
        if not streams:raise ValueError('no audio stream')
        sr=int(streams[0]['sample_rate']);ch=int(streams[0]['channels'])
        if not 8000<=sr<=192000 or ch not in (1,2):raise ValueError('only native mono/stereo audio at 8–192 kHz supported')
        max_frames=math.floor(max_seconds*sr)
        command=['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe','-i',str(p),'-map','0:a:0','-vn','-sn','-dn','-t',str(max_seconds+chunk_frames/sr),'-c:a','pcm_f32le','-f','f32le','pipe:1']
        process=None;timed_out=Event();watchdog=None
        try:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
            if process.stdout is None:raise ValueError('media decoder stdout pipe unavailable')
            def terminate_on_timeout():
                timed_out.set()
                if process.poll() is None:process.kill()
            watchdog=Timer(60,terminate_on_timeout);watchdog.daemon=True;watchdog.start()
            yield from iter_float32_pcm(process.stdout,sr,ch,chunk_frames=chunk_frames,max_frames=max_frames,stream_id=stream_id)
            try:code=process.wait(timeout=60)
            except subprocess.TimeoutExpired as exc:
                process.kill();process.wait()
                raise ValueError('media decoder timed out') from exc
            if timed_out.is_set():raise ValueError('media decoder timed out')
            if code:raise ValueError(f'media decoder failed with exit code {code}')
        except OSError as exc:
            raise ValueError(f'media decoder could not start: {exc}') from exc
        finally:
            if watchdog is not None:watchdog.cancel()
            if process is not None and process.stdout is not None:
                process.stdout.close()
            if process is not None and process.poll() is None:
                process.kill();process.wait()

def iter_spectral_attack_reports(path,max_seconds=MAX_SECONDS,*,chunk_frames=DECODE_CHUNK_FRAMES,block_samples=None,context_samples=None,whole_record_statistics=False):
    """Decode bounded PCM; opt into one globally normalized report delayed until EOF."""
    analyzer=None
    for chunk in iter_decode_media(path,max_seconds,chunk_frames=chunk_frames):
        if analyzer is None:
            analyzer=ChunkedSpectralAttackAnalyzer(
                chunk.sample_rate,chunk.stream_id,
                block_samples=block_samples,context_samples=context_samples,
                whole_record_statistics=whole_record_statistics,
            )
        yield from analyzer.feed(chunk)
    if analyzer is None:
        raise ValueError('media contains no decoded audio samples')
    yield from analyzer.finish()

def decode_media(path,max_seconds=MAX_SECONDS):
    """Compatibility adapter returning one native-rate stereo/mono array."""
    pieces=[];sr=None;expected_start=0;channels=None
    for chunk in iter_decode_media(path,max_seconds):
        if chunk.start_sample!=expected_start:
            raise ValueError('decoded PCM chunks are not contiguous')
        if sr is None:sr=chunk.sample_rate;channels=chunk.samples.shape[1]
        if chunk.sample_rate!=sr or chunk.samples.shape[1]!=channels:
            raise ValueError('decoder changed sample rate or channel count mid-stream')
        pieces.append(chunk.samples);expected_start=chunk.end_sample
    if not pieces or sr is None:
        raise ValueError('media contains no decoded audio samples')
    return np.concatenate(pieces,axis=0),sr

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
