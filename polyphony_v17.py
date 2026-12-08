"""Conservative time-aligned acoustic evidence graph. Never asserts physical source count.
No training, model loading, or external services in this module.
"""
import math
from collections import Counter, defaultdict
from decision_v13 import digest

MAX_EVENTS=512
MAX_RELATIONS=4096

def _number(v,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('invalid acoustic interval or score')
    return float(v)

def _name(v):
    if not isinstance(v,str) or not v.strip() or len(v)>300:raise ValueError('invalid evidence identity')
    return v

def evidence_graph(observations,duration_s,stem_attacks=None,onset_tolerance_s=.04):
    """Keep every candidate separate; link only plausible associations, not identities.
    Reference/fingerprint labels are asset IDs; learned labels are semantic vocabulary.
    Stem indexes are local to a single separation pass. Point observations lack offsets.
    """
    dur=_number(duration_s,1e-9,20.000001);tol=_number(onset_tolerance_s,0,.1)
    if not isinstance(observations,dict):raise ValueError('invalid observations')
    rows=[];skipped=Counter();seen=Counter()
    def add(detector,namespace,label,start,end,metric=None,value=None,stem=None):
        start=_number(start,0,dur);end=None if end is None else _number(end,start,dur)
        if end is not None and end<=start:raise ValueError('nonpositive interval')
        if start>=dur:raise ValueError('event starts outside captured waveform')
        label=None if label is None else _name(label)
        if len(rows)>=MAX_EVENTS:skipped[detector]+=1;return
        r={'detector':detector,'namespace':namespace,'label':label,'start_s':start,'end_s':end,'stem_id':stem,'score_kind':metric,'score':None if metric is None else _number(value,0,1.000001),'calibrated':False}
        key=digest(r);seen[key]+=1;r['id']=key[:24]+':'+str(seen[key]);r['exact_duplicate_candidate']=seen[key]>1;rows.append(r)
    for h in observations.get('reference_hits',[]):add('waveform_reference','asset',h['asset'],h['start_s'],h['end_s'],'similarity',h['similarity'])
    for h in observations.get('fingerprint_candidates',[]):add('landmark_fingerprint','asset',h['asset'],h['start_s'],None,'coverage',h['coverage'])
    learned=observations.get('learned',{})
    for h in learned.get('events',[]):add('temporal_model','local_semantic',h['label'],h['start_s'],h['end_s'],'model_score',h['score'])
    for t in observations.get('unclassified_attacks_s',[]):add('residual_attack','unclassified',None,t,None)
    for stem,attacks in (stem_attacks or {}).items():
        stem=_name(stem)
        for t in attacks:add('stem_attack','unclassified',None,t,None,stem=stem)
    rows.sort(key=lambda r:(r['start_s'],r['id']))
    edges=[];total=0;association_candidates=[];assoc_counts=Counter()
    # Bounded by MAX_EVENTS; no transitive merge or forced one-to-one assignment.
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            end=a['end_s'] if a['end_s'] is not None else a['start_s']
            if b['start_s']>max(end,a['start_s']+tol):break
            near=abs(a['start_s']-b['start_s'])<=tol
            overlap=a['end_s'] is not None and b['end_s'] is not None and min(a['end_s'],b['end_s'])>b['start_s']
            point_inside=(a['end_s'] is not None and b['end_s'] is None and b['start_s']<a['end_s'])
            if not (near or overlap or point_inside):continue
            total+=1
            if len(edges)>=MAX_RELATIONS:continue
            e={'a':a['id'],'b':b['id'],'onset_delta_s':b['start_s']-a['start_s'],'relation':'interval_overlap' if overlap else 'point_inside_interval' if point_inside else 'near_onset','same_physical_event_verified':False}
            if near and a['namespace']==b['namespace']=='asset' and a['label']==b['label'] and a['detector']!=b['detector']:
                e['relation']='same_asset_onset_candidate';association_candidates.append(e);assoc_counts[a['id']]+=1;assoc_counts[b['id']]+=1
            elif near and a['namespace']==b['namespace'] and a['label'] is not None and b['label'] is not None and a['label']!=b['label']:
                e['relation']='different_label_cooccurrence';e['warning']='Could be overlapping sources, ambiguity, or detector error; not necessarily a conflict.'
            edges.append(e)
    truncated=bool(skipped) or total>len(edges) or observations.get('reference_search_truncated',True)
    for e in association_candidates:e['association_status']='unique_candidate' if not truncated and assoc_counts[e['a']]==assoc_counts[e['b']]==1 else 'ambiguous_or_incomplete'
    # Sweep interval endpoints; half-open intervals avoid counting adjacent events as overlapping.
    endpoints=sorted((t,d) for r in rows if r['end_s'] is not None for t,d in [(r['start_s'],1),(r['end_s'],-1)])
    active=peak=0
    for _,d in endpoints:active+=d;peak=max(peak,active)
    return {'schema_version':'0.17','duration_s':dur,'onset_tolerance_s':tol,'events':rows,'relations':edges,'candidate_counts':dict(Counter(r['detector'] for r in rows)),'peak_overlapping_interval_candidates':peak,'physical_source_count':None,'semantic_scene_verified':False,'incomplete':bool(truncated),'truncation':{'skipped_events':dict(skipped),'omitted_relations':total-len(edges),'reference_search_truncated':bool(observations.get('reference_search_truncated',True))},'limitations':['Observations are not deduplicated physical events. Same asset and close onset is only an association candidate.','Point observations have unknown duration. Stem IDs are local to this analysis, not persistent source identities.','Model scores, reference similarity and fingerprint coverage are not comparable probabilities.','No absence, semantic separation or edit approval is established by this graph.']}
