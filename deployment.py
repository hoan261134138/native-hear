"""Read-only project preflight and explicitly authorized audio excerpts."""
from pathlib import Path
import base64, io, json, math, wave
import numpy as np
from nativeear_v5 import decode_media, review_file

MEDIA={'.wav','.mp3','.mp4','.m4a','.flac','.ogg','.opus','.mov','.mkv','.aac','.webm'}
class Scope:
    def __init__(self,roots):
        self.roots=tuple(Path(r).expanduser().resolve(strict=True) for r in roots)
        if not self.roots or not all(p.is_dir() for p in self.roots):raise ValueError('explicit existing project directories required')
    def path(self,name,extensions=None,base=None):
        if not isinstance(name,(str,Path)):raise ValueError('path must be a string')
        p=Path(name).expanduser();p=(p if p.is_absolute() else (base or self.roots[0])/p).resolve()
        if not any(p.is_relative_to(r) for r in self.roots):raise ValueError('path outside authorized project roots')
        if not p.is_file():raise ValueError('local file not found')
        if extensions is not None and p.suffix.lower() not in extensions:raise ValueError('unsupported file extension')
        if p.suffix.lower()=='.npz':
            from production_v13 import check_model
            check_model(p)
        return p
    def json(self,name):
        p=self.path(name,{'.json'});
        if p.stat().st_size>4*1024*1024:raise ValueError('JSON input exceeds 4 MiB')
        return json.loads(p.read_text(encoding='utf-8-sig'))
    def assets(self,name):
        p=self.path(name,{'.json'});v=self.json(p)
        if not isinstance(v,dict) or len(v)>20:raise ValueError('at most 20 assets required')
        for k,f in v.items():
            if not isinstance(k,str) or not k or not isinstance(f,str):raise ValueError('invalid asset manifest')
            self.path(f,MEDIA,p.parent)
        return p

def preflight(scope,media,assets,handoff):
    x,sr=decode_media(scope.path(media,MEDIA));duration=len(x)/sr;p=scope.assets(assets);refs=scope.json(p);h=scope.json(handoff);vp=h.get('project_metadata',{}).get('video_parameters',{});fps=float(vp.get('frame_rate_fps',60));n=vp.get('total_frames');flags=[]
    if not math.isfinite(fps) or not 1<=fps<=240:raise ValueError('invalid fps')
    meta=h.get('asset_manifest',{});missing=set();actual={}
    for key,name in refs.items():
        a,rate=decode_media(scope.path(name,MEDIA,p.parent),max_seconds=10);actual[key]={'duration_s':len(a)/rate,'sample_rate':rate,'channels':a.shape[1]}
    for e in h.get('events_timeline',[]):
        key=e['sfx_asset_key'];t=float(e['target_contact_time_sec']);offset=float(meta.get(key,{}).get('peak_transient_offset_sec',0));frame=e.get('target_contact_frame');reasons=[]
        if not math.isfinite(t) or not math.isfinite(offset) or offset<0:raise ValueError('invalid event time or offset')
        if key not in actual:missing.add(key);reasons.append('asset_unavailable')
        elif offset>=actual[key]['duration_s']:reasons.append('offset_outside_asset')
        if not 0<=t<duration or (frame is not None and n is not None and not 0<=float(frame)<float(n)):reasons.append('outside_recording_or_video')
        if t-offset<0:reasons.append('negative_reference_start')
        if reasons:flags.append({'id':str(e['id']),'reasons':reasons})
    return {'duration_s':duration,'sample_rate':sr,'channels':x.shape[1],'fps':fps,'assets':actual,'missing_asset_keys':sorted(missing),'flags':flags,'warning':'Preflight only. Audio and video timeline origins must be independently aligned; source offsets not verified.'}

def scoped_review(scope,media,assets=None,handoff=None,model=None,music=None,fingerprints=False):
    return review_file(scope.path(media,MEDIA),scope.assets(assets) if assets else None,scope.path(handoff,{'.json'}) if handoff else None,scope.path(model,{'.npz'}) if model else None,scope.path(music,MEDIA) if music else None,fingerprints)

def audio_excerpt(scope,media,start_s,duration_s,allow=False):
    if not allow:raise PermissionError('audio content export disabled; restart server with explicit --allow-audio-content consent')
    if not math.isfinite(start_s) or not math.isfinite(duration_s) or start_s<0 or not 0<duration_s<=5:raise ValueError('excerpt must be within 0–5 seconds in duration')
    x,sr=decode_media(scope.path(media,MEDIA));a=round(start_s*sr);b=a+round(duration_s*sr)
    if not a<b<=len(x):raise ValueError('excerpt outside recording')
    # Keep channels and sample rate. PCM16 export clips out-of-range values; raw file stays untouched.
    raw=np.rint(np.clip(x[a:b],-1,32767/32768)*32768).astype('<i2').tobytes();buf=io.BytesIO()
    with wave.open(buf,'wb') as f:f.setnchannels(x.shape[1]);f.setsampwidth(2);f.setframerate(sr);f.writeframes(raw)
    return {'type':'audio','mimeType':'audio/wav','data':base64.b64encode(buf.getvalue()).decode('ascii')}

def map_clock(sample,sample_rate,anchor_sample,anchor_timeline_s):
    if not all(math.isfinite(v) for v in (sample,sample_rate,anchor_sample,anchor_timeline_s)) or not 8000<=sample_rate<=192000 or min(sample,anchor_sample)<0:raise ValueError('valid sample clock and independent anchor required')
    return float(anchor_timeline_s+(sample-anchor_sample)/sample_rate)
