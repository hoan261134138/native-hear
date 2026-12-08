"""Read-only edit decisions from actual reference matches and separately supplied visual evidence.
No external API, no editor writes, no model fitting. Caller must independently verify anchors,
contact annotations and asset transient offsets. No claim that these annotations are authentic.
"""
from __future__ import annotations
import hashlib,json,math
import numpy as np
from pathlib import Path
from deployment import Scope,MEDIA
from nativeear_v5 import decode_media,_assets,review_array
from clock_v12 import map_anchors
from perception_v11 import loudness


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def file_hash(path):
    if Path(path).stat().st_size>1024*1024*1024:raise ValueError('input exceeds 1 GiB hashing limit')
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def num(v,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('invalid numeric evidence')
    return float(v)
def source(v):
    if not isinstance(v,str) or not v.strip() or len(v)>300:raise ValueError('explicit independent evidence provenance required')
    return v

def intent(visual,offsets):
    if not isinstance(visual,dict) or not isinstance(offsets,dict):raise ValueError('invalid intent records')
    fps=num(visual['fps'],1,240);duration=num(visual['duration_s'],1/fps,60)
    source(visual['source']);rows=visual['contacts']
    if not isinstance(rows,list) or not 1<=len(rows)<=200:raise ValueError('1–200 visual contacts required')
    ids=set();events=[]
    for r in rows:
        eid=source(r['id']);key=source(r['asset']);t=num(r['time_s'],0,duration);u=num(r['uncertainty_ms'],0,500)
        if eid in ids or t>=duration:raise ValueError('duplicate or outside-video contact')
        ids.add(eid);events.append(dict(id=eid,asset=key,time_s=t,uncertainty_ms=u))
    if len(offsets)>20:raise ValueError('too many offsets')
    for k,v in offsets.items():
        source(k);source(v['source']);num(v['offset_s'],0,10);num(v['uncertainty_ms'],0,500)
    return fps,duration,events

def plan_from_observations(observations,visual,offsets,anchors,sr,samples,asset_durations,anchor_uncertainty_ms):
    fps,duration,events=intent(visual,offsets);frame=1000/fps; au=num(anchor_uncertainty_ms,0,500)
    # Mapping is only valid across measured uninterrupted anchors, not extrapolated.
    clock=map_anchors(0,sr,anchors)
    coverage=map_anchors(samples-1,sr,anchors)
    if clock['status']!='interpolated' or coverage['status']!='interpolated':
        return {'decision':'reanalyze','reason':'capture not bracketed by valid measured anchors','events':[],'unassigned_hits':[]}
    if abs(clock['timeline_s'])*1000+au>frame or abs(coverage['timeline_s']-duration)*1000+au>frame:
        return {'decision':'reanalyze','reason':'capture does not cover intended video timeline','events':[],'unassigned_hits':[]}
    hits=[]
    for h in observations['reference_hits']:
        k=h['asset'];o=offsets.get(k)
        if o is None or k not in asset_durations or o['offset_s']>=asset_durations[k]:
            hits.append(dict(asset=k,unmapped=True,start_s=h['start_s']));continue
        rate=num(h['rate'],.5,2);sample=(num(h['start_s'],0,samples/sr)+o['offset_s']/rate)*sr
        c=map_anchors(sample,sr,anchors)
        if c['status']!='interpolated':hits.append(dict(asset=k,unmapped=True,start_s=h['start_s']));continue
        hits.append(dict(asset=k,time_s=c['timeline_s'],start_s=h['start_s'],similarity=num(h['similarity'],0,1.000001),rate=rate))
    # Conservative unique matching: no proposed edits when any two candidate assignments compete.
    options=[[j for j,h in enumerate(hits) if h['asset']==e['asset'] and 'time_s' in h and abs(h['time_s']-e['time_s'])<=.25] for e in events]
    use={j:sum(j in row for row in options) for j in range(len(hits))};assigned=set();out=[]
    for e,opts in zip(events,options):
        k=e['asset'];r=dict(e,status='manual_review',suggested_shift_ms=None);out.append(r)
        if k not in asset_durations or k not in offsets or offsets[k]['offset_s']>=asset_durations[k]:r['reason']='reference or validated transient offset unavailable';continue
        if observations.get('reference_search_truncated',True):r['reason']='reference search incomplete';continue
        if len(opts)!=1 or use[opts[0]]!=1:r['reason']='ambiguous match' if opts else 'no unique nearby reference match; absence not established';continue
        j=opts[0];h=hits[j];assigned.add(j);err=1000*(h['time_s']-e['time_s']);unc=e['uncertainty_ms']+offsets[k]['uncertainty_ms']/h['rate']+au+clock['max_residual_ms']+1000/sr
        r.update(observed_s=h['time_s'],error_ms=err,declared_uncertainty_ms=unc,similarity=h['similarity'],reference_rate=h['rate'])
        if h['similarity']<.90 or unc>frame/2:r['reason']='weak reference evidence or large declared timing uncertainty';continue
        if abs(err)+unc<=frame:r.update(status='within_frame',reason='within tolerance including declared uncertainty');continue
        if abs(err)-unc<=frame:r['reason']='timing uncertainty overlaps tolerance boundary';continue
        # No shift that could move the reference start outside the clip.
        start=e['time_s']-offsets[k]['offset_s']/h['rate']
        if start<0 or start+asset_durations[k]/h['rate']>duration:r['reason']='proposed reference placement crosses video boundary';continue
        r.update(status='shift_candidate',suggested_shift_ms=-err,reason='unique high-similarity reference; independently inspect track identity before applying')
    extras=[h for j,h in enumerate(hits) if j not in assigned]
    decision='manual_review' if extras or any(r['status']=='manual_review' for r in out) else 'propose_shifts' if any(r['status']=='shift_candidate' for r in out) else 'timing_pass_candidate'
    return {'decision':decision,'events':out,'unassigned_hits':extras,'frame_ms':frame,'clock':clock,'warning':'Read-only recommendation. Similarity and declared uncertainty are not calibrated accuracy. No insert/delete/automatic approval; verify actual visual evidence, track identity, audio quality and user intent.'}

def plan(scope,media,assets,visual,offsets,clock):
    mp=scope.path(media,MEDIA);ap=scope.assets(assets);v=scope.json(visual);o=scope.json(offsets);c=scope.json(clock);source(c['source']);intent(v,o)
    # A video container's duration is not a verified audio timeline.
    from render_coverage_v20 import render_edit_gate
    coverage=render_edit_gate(scope,media)
    if coverage['status']=='reanalyze':
        return {'decision':'reanalyze','reason':coverage.get('reason','render coverage is missing or inconsistent'),
                'events':[],'unassigned_hits':[],'render_coverage':coverage}
    # Bound this expensive review more tightly than legacy analysis.
    x,sr=decode_media(mp,max_seconds=20)
    if sr>48000:raise ValueError('planning requires a separately prepared <=48 kHz capture')
    mapping=scope.json(ap)
    if len(mapping)>12:raise ValueError('planning supports at most 12 references per segment')
    refs=_assets(ap,sr);dur={k:len(a)/sr for k,a in refs.items()}
    if sum(dur.values())>30:raise ValueError('combined reference duration exceeds 30 seconds')
    report=review_array(x,sr,refs);result=plan_from_observations(report['observations'],v,o,c['anchors'],sr,len(x),dur,c['uncertainty_ms'])
    result.update(media_sha256=file_hash(mp),pcm_sha256=hashlib.sha256(f'{sr}:{x.shape}'.encode()+np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest(),intent_sha256=digest({'visual':v,'offsets':o,'assets':{k:file_hash(scope.path(f,MEDIA,ap.parent)) for k,f in mapping.items()}}),audio_duration_s=len(x)/sr,loudness=loudness(x,sr),unclassified_attacks_s=report['observations']['unclassified_attacks_s'],render_coverage=coverage)
    return result

def verify_plans(before,after):
    if before['intent_sha256']!=after['intent_sha256']:raise ValueError('visual intent and reference assets must remain fixed')
    if before['media_sha256']==after['media_sha256'] or before['pcm_sha256']==after['pcm_sha256']:return {'decision':'reanalyze','reason':'same file bytes or decoded waveform; no independent changed audio'}
    if before['decision']=='reanalyze' or after['decision']=='reanalyze':return {'decision':'reanalyze','reason':'invalid or incomplete clock coverage'}
    b={r['id']:r for r in before['events']};a={r['id']:r for r in after['events']}
    if set(b)!=set(a):raise ValueError('event sets differ')
    changes=[]
    for k,r in b.items():
        s=a[k];e0=r.get('error_ms');e1=s.get('error_ms')
        changes.append(dict(id=k,before=r['status'],after=s['status'],before_error_ms=e0,after_error_ms=e1,worsened=e0 is not None and e1 is not None and abs(e1)>abs(e0)+.1))
    issues=[]
    if after['decision']!='timing_pass_candidate':issues.append('unresolved timing or extra reference matches')
    if before['decision'] not in ('propose_shifts','timing_pass_candidate'):issues.append('baseline ambiguous')
    if any(r['worsened'] and r['after']!='within_frame' for r in changes):issues.append('timing regression')
    if abs(after['audio_duration_s']-before['audio_duration_s'])*1000>after['frame_ms']:issues.append('capture duration changed')
    if after['loudness']['full_scale_sample_fraction']>before['loudness']['full_scale_sample_fraction']+1e-6 or after['loudness']['oversampled_peak_dbtp_estimate']>max(0.,before['loudness']['oversampled_peak_dbtp_estimate']+.1):issues.append('new clipping/peak risk')
    return {'decision':'manual_review' if issues else 'timing_pass_candidate','issues':issues,'events':changes,'warning':'Timing only. Distinct file hashes do not prove independent capture. Not permission to commit edits; subjective quality, unknown events and actual visual contact require separate review.'}
def verify(scope,before,after,assets,visual,offsets,before_clock,after_clock):
    return verify_plans(plan(scope,before,assets,visual,offsets,before_clock),plan(scope,after,assets,visual,offsets,after_clock))
