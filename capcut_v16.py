"""Read-only CapCut JSON adapter. No editor writes. Exact microsecond timebase.
Only explicit, independently confirmed simple audio clips are eligible.
The external executor must use a closed disposable copy; no atomic CAS exists.
"""
import hashlib,json,re,math
from copy import deepcopy
from pathlib import Path
from fractions import Fraction
from transaction_v14 import validate,propose,simulate_rollback
from decision_v13 import digest

MAX_BYTES=4*1024*1024
TICKS=1000000

def unique_object(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate JSON key')
        out[k]=v
    return out

def read_draft(path):
    with open(path,'rb') as f:raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:raise ValueError('draft exceeds 4 MiB')
    d=json.loads(raw.decode('utf-8-sig'),object_pairs_hook=unique_object,parse_constant=lambda v:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    if not isinstance(d,dict):raise ValueError('invalid draft')
    return d,hashlib.sha256(raw).hexdigest()

def ident(v):
    if not isinstance(v,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',v):raise ValueError('invalid editor identity')
    return v

def plain_audio(t,s):
    # Unknown track flags/lock semantics are NOT inferred as unlocked. A separate
    # explicit user/host confirmation is required even if all these fields are zero.
    return (t.get('attribute')==0 and t.get('flag')==0 and s.get('track_attribute')==0
        and s.get('visible') is True and s.get('speed')==1 and s.get('state')==0
        and not any(s.get(k) for k in ('group_id','raw_segment_id','common_keyframes','keyframe_refs','lyric_keyframes','reverse','is_loop','is_placeholder','template_id'))
        and not (s.get('responsive_layout') or {}).get('enable')
        and s.get('render_timerange')=={'start':0,'duration':0}
        and isinstance(s.get('source_timerange'),dict)
        and s['source_timerange'].get('duration')==s['target_timerange']['duration'])

def snapshot(d,revision,config):
    if not re.fullmatch(r'[a-f0-9]{64}',revision):raise ValueError('raw SHA256 required')
    if d.get('version')!=360000:raise ValueError('unverified draft schema version')
    project=ident(d['id']); duration=d['duration']; fps=d['fps']
    if type(fps) not in (int,float) or not math.isfinite(fps) or not 1<=fps<=240:raise ValueError('invalid fps')
    if config.get('project_id')!=project or config.get('revision')!=revision:raise ValueError('confirmation is stale or for another project')
    allowed=config['confirmed_unlocked'];bindings=config['materials']
    if not isinstance(allowed,list) or len(allowed)>200 or len(set(allowed))!=len(allowed) or not isinstance(bindings,dict) or len(bindings)>200:raise ValueError('invalid explicit confirmations')
    if not isinstance(config.get('source'),str) or not config['source'].strip():raise ValueError('explicit confirmation provenance required')
    allowed=set(map(ident,allowed));mats={}
    for m in d['materials']['audios']:
        mid=ident(m['id'])
        if mid in mats:raise ValueError('duplicate audio material')
        mats[mid]=m
    for mid,b in bindings.items():
        if mid not in mats or not isinstance(b,dict) or b.get('path')!=mats[mid].get('path') or not isinstance(b.get('asset'),str) or not b['asset']:raise ValueError('invalid explicit material binding')
    clips=[];track_ids=set();segment_ids=set();eligible=set();types={}
    for t in d['tracks']:
        tid=ident(t['id'])
        if tid in track_ids:raise ValueError('duplicate track id')
        track_ids.add(tid)
        for s in t['segments']:
            sid=ident(s['id'])
            if sid in segment_ids:raise ValueError('duplicate segment id')
            segment_ids.add(sid);types[sid]=t['type']
            if t['type']!='audio':continue
            mid=ident(s['material_id']);tr=s['target_timerange']
            if mid not in mats:raise ValueError('unresolved audio material')
            b=bindings.get(mid);ok=sid in allowed and b is not None and plain_audio(t,s)
            if ok:
                src=s['source_timerange'];start=src.get('start');length=mats[mid].get('duration')
                ok=(type(start) is int and start>=0 and type(length) is int and type(src['duration']) is int and start+src['duration']<=length)
            if ok:eligible.add(sid)
            clips.append(dict(clip_id=sid,track_id=tid,asset=b['asset'] if b else 'unbound:'+mid,start_tick=tr['start'],duration_ticks=tr['duration'],locked=not ok))
    if not allowed<=eligible:raise ValueError('requested clip is absent or not a confirmed simple audio clip')
    out=dict(project_id=project,revision=revision,ticks_per_second=TICKS,duration_ticks=duration,clips=clips)
    validate(out)
    return out

def inspect_file(scope,draft,confirmation):
    d,r=read_draft(scope.path(draft,{'.json'}));s=snapshot(d,r,scope.json(confirmation))
    return {'snapshot':s,'snapshot_sha256':digest(s),'fps':d['fps'],'draft_schema':d['version'],'warning':'Read-only snapshot. Explicit unlocked confirmation is not proof of actual editor lock state. No live mutation.'}

def snap_frame(tick,fps):
    rate=Fraction(str(fps));n=round(Fraction(tick)*rate/TICKS)
    return int(Fraction(n*TICKS)/rate)

def build_request(d,r,config,plan,bindings,project_name):
    if not isinstance(project_name,str) or not project_name.startswith('NativeEar N3 ') or len(project_name)>128:raise ValueError('only explicitly named disposable NativeEar N3 project supported')
    s=snapshot(d,r,config);requested=propose(s,plan,bindings)
    fps=d['fps'];frame_ms=1000/fps
    if not math.isclose(plan.get('frame_ms',-1),frame_ms,rel_tol=1e-5):raise ValueError('visual plan and editor frame rate disagree')
    adjusted=deepcopy(plan);events={e['id']:e for e in adjusted['events']};byclip={v:k for k,v in bindings['clips'].items()};quant=[]
    for op in requested['operations']:
        event=events[byclip[op['clip_id']]];old=op['from_tick'];target=op['to_tick'];new=snap_frame(target,fps)
        if snap_frame(old,fps)!=old:raise ValueError('original position cannot be safely restored on editor frame grid')
        unc=event.get('declared_uncertainty_ms')
        if type(unc) not in (int,float) or not math.isfinite(unc) or unc<0 or abs(new-target)/1000+unc>frame_ms:raise ValueError('frame quantization exceeds declared timing tolerance')
        if new==old:raise ValueError('correction disappears on editor frame grid')
        event['suggested_shift_ms']=(new-old)/1000
        quant.append(dict(clip_id=op['clip_id'],requested_tick=target,editor_tick=new,requested_shift_ms=(target-old)/1000,editor_shift_ms=(new-old)/1000,residual_ms=(new-target)/1000))
    t=propose(s,adjusted,bindings);simulate_rollback(t)
    edits=[{'tool':'move_segment','args':{'segment':op['clip_id'],'start':op['to_tick']/TICKS}} for op in t['operations']]
    # An editor may reject simultaneous swaps even when the final state is valid.
    # Check each operation in sequential execution order as well.
    seq=deepcopy(s);byid={c['clip_id']:c for c in seq['clips']}
    for op in t['operations']:
        byid[op['clip_id']]['start_tick']=op['to_tick'];validate(seq)
    return {'status':'external_disposable_only','expected_revision':r,'project_id':s['project_id'],'transaction':t,'frame_quantization':quant,'frame_profile':'nearest frame then truncate microseconds; observed on CapCut MCP 0.2.0 at 30 FPS only','request':{'tool':'batch','arguments':{'project':project_name,'edits':edits}},'warning':'Not executed. Re-read raw draft immediately before request; confirm closed disposable copy and exclusive access. MCP batch has no revision CAS; never auto-apply to live projects.'}

def prepare_file(scope,draft,confirmation,plan,bindings,project_name):
    d,r=read_draft(scope.path(draft,{'.json'}))
    return build_request(d,r,scope.json(confirmation),scope.json(plan),scope.json(bindings),project_name)

def verify_documents(before,after,operations):
    """Strict check all fields except explicitly requested target starts. No ignored metadata."""
    expected=deepcopy(before);byid={s['id']:(t,s) for t in expected['tracks'] for s in t['segments']};seen=set()
    for o in operations:
        sid=o['clip_id']
        if sid in seen:raise ValueError('duplicate operation')
        seen.add(sid);t,s=byid[sid];tr=s['target_timerange']
        if t['type']!='audio' or t['id']!=o['track_id'] or tr['start']!=o['from_tick'] or tr['duration']!=o['duration_ticks']:raise ValueError('operation identity mismatch')
        tr['start']=o['to_tick']
    if expected!=after:return {'status':'unexpected_draft_change','timing_only':False,'warning':'Do not approve; inspect differences on disposable copy.'}
    return {'status':'draft_change_matches','timing_only':True,'warning':'Draft structure only, not rendered audio verification or CapCut playback assurance.'}

def verify_file(scope,before,after,prepared):
    b,br=read_draft(scope.path(before,{'.json'}));a,ar=read_draft(scope.path(after,{'.json'}));p=scope.json(prepared)
    if p.get('expected_revision')!=br or p.get('project_id')!=b['id']:raise ValueError('prepared request not bound to before draft')
    if br==ar:raise ValueError('draft bytes unchanged')
    return verify_documents(b,a,p['transaction']['operations'])
