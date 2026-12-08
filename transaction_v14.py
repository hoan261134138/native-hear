"""Pure planning contract for an externally exported timeline snapshot; no editor writes."""
from copy import deepcopy
import math
from decision_v13 import digest


def _int(v,lo,hi):
    if type(v) is not int or not lo<=v<=hi:raise ValueError('integer timeline tick out of range')
    return v

def validate(snapshot):
    if not isinstance(snapshot,dict):raise ValueError('invalid snapshot')
    for k in ('project_id','revision'):
        if not isinstance(snapshot.get(k),str) or not snapshot[k]:raise ValueError('project and revision identity required')
    hz=_int(snapshot['ticks_per_second'],1,1000000000);end=_int(snapshot['duration_ticks'],1,hz*3600)
    clips=snapshot['clips'];tracks={};ids=set()
    if not isinstance(clips,list) or len(clips)>2000:raise ValueError('invalid clip list')
    for c in clips:
        for k in ('clip_id','track_id','asset'):
            if not isinstance(c.get(k),str) or not c[k]:raise ValueError('clip identity required')
        if c['clip_id'] in ids:raise ValueError('duplicate clip id')
        ids.add(c['clip_id']);s=_int(c['start_tick'],0,end-1);d=_int(c['duration_ticks'],1,end)
        if s+d>end or type(c.get('locked')) is not bool:raise ValueError('invalid clip bounds or lock state')
        tracks.setdefault(c['track_id'],[]).append((s,s+d,c['clip_id']))
    for rows in tracks.values():
        rows.sort()
        if any(a[1]>b[0] for a,b in zip(rows,rows[1:])):raise ValueError('same-track overlap; manual inspection required')
    return hz,end

def propose(snapshot,plan,bindings):
    """Bindings are externally confirmed IDs; never infer track identity from audio alone."""
    hz,end=validate(snapshot)
    if plan.get('decision')!='propose_shifts' or plan.get('unassigned_hits'):raise ValueError('only unambiguous shift plans accepted')
    if not isinstance(bindings,dict) or bindings.get('snapshot_sha256')!=digest(snapshot) or bindings.get('intent_sha256')!=plan.get('intent_sha256') or bindings.get('media_sha256')!=plan.get('media_sha256'):raise ValueError('bindings not tied to snapshot and measured plan')
    if not isinstance(bindings.get('source'),str) or not bindings['source'].strip():raise ValueError('independent binding provenance required')
    events=plan['events'];ids={r['id'] for r in events if r['status']=='shift_candidate'};mapping=bindings['clips']
    if not ids or set(mapping)!=ids or len(set(mapping.values()))!=len(mapping):raise ValueError('one explicit unique clip binding per shift required')
    if any(r['status'] not in ('within_frame','shift_candidate') for r in events):raise ValueError('unresolved event')
    updated=deepcopy(snapshot);byid={c['clip_id']:c for c in updated['clips']};ops=[]
    for e in events:
        if e['id'] not in ids:continue
        c=byid.get(mapping[e['id']]);shift=e['suggested_shift_ms']
        if c is None or c['locked'] or c['asset']!=e['asset']:raise ValueError('missing, locked or wrong asset clip')
        if type(shift) not in (int,float) or not math.isfinite(shift) or abs(shift)>250:raise ValueError('shift exceeds safe bound')
        delta=round(shift*hz/1000);old=c['start_tick'];new=old+delta
        if not delta:raise ValueError('shift below timeline precision')
        c['start_tick']=new;ops.append({'clip_id':c['clip_id'],'track_id':c['track_id'],'asset':c['asset'],'from_tick':old,'to_tick':new,'duration_ticks':c['duration_ticks']})
    validate(updated)
    return {'status':'dry_run_only','project_id':snapshot['project_id'],'base_revision':snapshot['revision'],'base_sha256':digest(snapshot),'simulated_sha256':digest(updated),'intent_sha256':plan['intent_sha256'],'operations':ops,'rollback_operations':[dict(r,from_tick=r['to_tick'],to_tick=r['from_tick']) for r in reversed(ops)],'simulated_snapshot':updated,'warning':'Abstract snapshot simulation only. External editor must re-read revision, verify identity, create disposable copy and independently render. No CapCut mutation or approval.'}

def simulate_rollback(transaction):
    s=deepcopy(transaction['simulated_snapshot']);validate(s)
    if digest(s)!=transaction['simulated_sha256']:raise ValueError('simulation changed')
    byid={c['clip_id']:c for c in s['clips']}
    for r in transaction['rollback_operations']:
        c=byid[r['clip_id']]
        if c['start_tick']!=r['from_tick'] or c['track_id']!=r['track_id'] or c['asset']!=r['asset'] or c['duration_ticks']!=r['duration_ticks']:raise ValueError('rollback identity mismatch')
        c['start_tick']=r['to_tick']
    validate(s)
    if digest(s)!=transaction['base_sha256']:raise ValueError('rollback did not restore base')
    return s

def transaction_file(scope,media,assets,visual,offsets,clock,snapshot,bindings):
    from decision_v13 import plan
    return propose(scope.json(snapshot),plan(scope,media,assets,visual,offsets,clock),scope.json(bindings))
