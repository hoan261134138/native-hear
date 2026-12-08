"""Evidence-grounded audio descriptions and bounded questions, no language model.
No external labels, timeline expectations or guesses are used as observations.
"""
import re,math
from nativeear_v5 import decode_media,review_array,_assets
from perception_v11 import loudness,spatial,impact_profile
from music_v11 import track_rhythm
from nativeear import analyze

ALIASES={'dog':('dog','dog barking','bark'),'rain':('rain','rainfall'),'clapping':('clapping','applause','clap'),'footsteps':('footsteps','footstep','walking'),'door_wood_knock':('door knock','knocking','door wood knock'),'clock_tick':('clock ticking','clock tick'),'glass_breaking':('glass breaking','breaking glass'),'thunderstorm':('thunder','thunderstorm'),'church_bells':('church bells','bell ringing'),'siren':('siren','alarm siren'),'punch':('punch','body punch'),'slam':('slam','heavy impact'),'whoosh':('whoosh','swoosh'),'blade':('blade','sword strike'),'gunshot':('gunshot','gunfire')}
def norm(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))
def canonical(s):
    n=norm(s)
    for key,vals in ALIASES.items():
        if n==norm(key) or n in vals:return key
    return n.replace(' ','_')

def evidence_file(media,assets=None,fusion_model=None):
    x,sr=decode_media(media);refs=_assets(assets,sr);r=review_array(x,sr,refs)
    p={"loudness":loudness(x,sr),"spatial":spatial(x,sr),"impact":impact_profile(x,sr)};rh=track_rhythm(x,sr);m=r['measurements'];obs=r['observations']
    events=[]
    for h in obs['reference_hits']:
        events.append({'kind':'reference_match','label':h['asset'],'start_s':h['start_s'],'end_s':h['end_s'],'similarity':h['similarity'],'provenance':'waveform_reference_matching'})
    for t in obs['unclassified_attacks_s']:
        events.append({'kind':'attack_candidate','label':None,'start_s':t,'end_s':None,'provenance':'spectral_novelty'})
    prediction=None
    if fusion_model:
        from nativeear_v9 import classify_file
        prediction=classify_file(media,fusion_model)
    return {'duration_s':m['duration_s'],'status':m['status'],'measurements':m,'perception':p,'rhythm':rh,'events':sorted(events,key=lambda e:e['start_s']),'reference_labels':list(refs),'reference_search_truncated':obs['reference_search_truncated'],'clip_prediction':prediction,'limitations':['Reference matching identifies a supplied asset, not the physical cause of the sound.','Attack and pulse candidates are not confirmed semantic events.','A clip-level prediction does not establish a timestamp or number of occurrences.','No visual evidence or expected timeline used.']}

def answer(e,question='describe',label=None,start_s=None,end_s=None):
    """Explicit supported query types, with unknown for unsupported semantics."""
    if not isinstance(question,str) or len(question)>256:raise ValueError('bounded question required')
    q=norm(question)
    if label is None:
        for pattern,intent in [(r'how many (.+?)(?: are there| do you hear| occur)?','count'),(r'when (?:does|did) (.+?) (?:occur|happen|start)','when'),(r'is there (?:a |an )?(.+)','presence'),(r'(?:do|can) you hear (?:a |an )?(.+)','presence')]:
            match=re.fullmatch(pattern,q)
            if match and q!='how many attacks':
                candidate=match.group(1)
                # Restrict natural language to known aliases or provided asset names.
                known={canonical(k) for k in e['reference_labels']}|set(ALIASES)
                if canonical(candidate) not in known:
                    for suffix in ('es','s'):
                        if candidate.endswith(suffix) and canonical(candidate[:-len(suffix)]) in known:candidate=candidate[:-len(suffix)];break
                if canonical(candidate) in known:q=intent;label=candidate
                break
    dur=e['duration_s'];lo=0 if start_s is None else float(start_s);hi=dur if end_s is None else float(end_s)
    if not all(map(math.isfinite,(lo,hi))) or not 0<=lo<hi<=dur+1e-9:raise ValueError('invalid time range')
    # Global DSP cannot answer windowed questions; only event queries use subranges.
    partial=lo!=0 or abs(hi-dur)>1e-9
    ev=[v for v in e['events'] if lo<=v['start_s']<hi];matches=[v for v in ev if v['kind']=='reference_match'];att=[v for v in ev if v['kind']=='attack_candidate']
    def out(status,text,values=None):return {'status':status,'answer':text,'evidence':values or {},'range_s':[lo,hi],'limitations':e['limitations']}
    if q in ('events','what happened','timeline','attacks','how many attacks'):
        return out('candidates',f'{len(matches)} reference matches and {len(att)} unclassified attack candidates start in this interval.',{'events':ev,'reference_search_truncated':e['reference_search_truncated']})
    if q in ('count','when','presence','is sound present'):
        if not isinstance(label,str) or not norm(label) or len(label)>128:raise ValueError('explicit sound label required')
        selected=[v for v in matches if canonical(v['label'])==canonical(label)];known=any(canonical(k)==canonical(label) for k in e['reference_labels'])
        if selected:return out('candidates',f'{len(selected)} matching reference occurrences; not a verified semantic count.',{'matches':selected,'reference_search_truncated':e['reference_search_truncated']})
        if known:return out('unknown','No matching reference detected in this interval; absence is not established.',{'matches':[],'reference_search_truncated':e['reference_search_truncated']})
        return out('unknown','No reference evidence for this label. Semantic presence, timing and count cannot be established.')
    if partial:return out('unknown','This question requires whole-clip measurements. Analyze the desired excerpt separately.')
    m=e['measurements'];p=e['perception'];r=e['rhythm']
    if q in ('describe','what do you hear','describe audio','what is this sound'):
        pred=e['clip_prediction'];text=f"{dur:.2f} seconds of {m['channels']}-channel audio. "
        if e['status']=='silence':text+='Near-silence by amplitude threshold. '
        else:text+=f"RMS {m['rms_dbfs']:.1f} dBFS; bass energy fraction {m['bass_fraction']:.1%}. "
        text+=f'{len(matches)} reference matches; {len(att)} unclassified attack candidates. '
        if pred and pred.get('label','unknown')!='unknown':text+=f"Local clip classifier proposes {pred['label']}; not verified."
        else:text+='Semantic identity is not established.'
        return out('measured_with_candidates',text,{'measurements':m,'reference_matches':matches,'attack_candidates':att,'clip_prediction':pred})
    if q in ('bass','how much bass','loudness','how loud','peak','clipping','is it clipping'):
        return out('measured','Amplitude and frequency measurements; clipping samples do not establish audible distortion.',{'bass_fraction':m['bass_fraction'],'rms_dbfs':m['rms_dbfs'],'loudness':p['loudness']})
    if q in ('tempo','bpm','rhythm','what is the tempo'):
        bpm=r.get('median_bpm');return out('candidates' if bpm is not None else 'unknown',f'Pulse hypothesis: {bpm:.1f} BPM; not verified musical tempo.' if bpm is not None else 'No reliable periodic pulse candidate.',r)
    if q in ('stereo','spatial','direction','where is the sound'):
        return out('measured','Electrical channel measurements only; physical location cannot be inferred.',p['spatial'])
    if q in ('impact','punchiness','how hard is the impact'):
        return out('candidates','Envelope and spectrum measurements, not subjective impact strength.',p['impact'])
    return out('unknown','Unsupported question. No open-ended acoustic-language model is available. Supported: describe, events, count, when, presence, bass, loudness, peak, clipping, tempo, stereo, impact.')
