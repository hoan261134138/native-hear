"""One read-only, scoped report with separated evidence channels; no implicit training."""
import time
from decision_v13 import file_hash
import numpy as np
from deployment import MEDIA
from nativeear_v5 import decode_media, _assets, _review_array
from nativeear_v11 import separate_array, load_separator, partition_source_candidates
from perception_v11 import loudness, spatial, impact_profile, masking_estimate
from music_v11 import _track_rhythm_from_attacks
from advanced import spectral_attacks
from reasoning_v12 import answer
from graph_v19 import Graph, TransformCache
from perception_v11 import _resample
from mono_v19 import mono_base


def consensus(predictions):
    """Agreement only, not a probability fusion or independent confirmation."""
    if not predictions:return {'status':'untrained','label':'unknown','components':{}}
    proposed={k:v.get('label','unknown') for k,v in predictions.items()}
    accepted=set(proposed.values())
    return {'status':'agreement_candidate' if len(accepted)==1 and 'unknown' not in accepted and len(proposed)>1 else 'single_model_candidate' if len(proposed)==1 and 'unknown' not in accepted else 'abstain', 'label':next(iter(accepted)) if len(accepted)==1 and 'unknown' not in accepted else 'unknown','components':proposed,'warning':'Models may share training data and errors. Agreement is not calibrated confidence.'}


def review(scope,media,assets=None,event_model=None,fusion_model=None,neural_model=None,token_model=None,separator_model=None,background=None,include_stems=False,fingerprints=False,question='describe',profile='standard',include_complex_evidence=False,include_prcs_evidence=False):
    if profile not in ('standard','full'):raise ValueError('profile must be standard or full')
    if type(include_complex_evidence) is not bool:raise ValueError('include_complex_evidence must be bool')
    if type(include_prcs_evidence) is not bool:raise ValueError('include_prcs_evidence must be bool')
    if profile=='full':include_stems=True;fingerprints=True
    start=time.perf_counter();cpu_start=time.process_time();p=scope.path(media,MEDIA)
    models={k:scope.path(v,{'.npz'}) for k,v in [('events',event_model),('fusion',fusion_model),('neural',neural_model),('tokens',token_model),('separator',separator_model)] if v is not None}
    from model_catalog_v15 import inspect_model
    families={'events':'events-v4','fusion':'fusion-v9','neural':'neural-v8','tokens':'token-v10','separator':'separator-v11'}
    catalog={k:inspect_model(v,families[k]) for k,v in models.items()}
    ap=scope.assets(assets) if assets else None; bp=scope.path(background,MEDIA) if background else None
    inputs={'media':p}
    if ap:
        inputs['asset_manifest']=ap
        for k,v in scope.json(ap).items():inputs['asset:'+k]=scope.path(v,MEDIA,ap.parent)
    if bp:inputs['background']=bp
    hashes={k:file_hash(v) for k,v in inputs.items()};rawhash=hashes['media'];model_hashes={k:file_hash(v) for k,v in models.items()}
    timings={};t=time.perf_counter()
    x,sr=decode_media(p,max_seconds=20)
    x=np.frombuffer(x.tobytes(order="C"),dtype=x.dtype).reshape(x.shape)
    if include_prcs_evidence and len(x)>sr*8:
        raise ValueError('opt-in PRCS evidence is limited to 8 seconds')
    graph=Graph();cache=TransformCache()
    graph.add("pcm",(),lambda:x)
    graph.add("mono_16k",("pcm",),lambda a:mono_base(a,sr))
    graph.add("attacks",("pcm",),lambda a:spectral_attacks(a,sr,include_complex_evidence=include_complex_evidence))
    graph.add("resample_16k",("pcm",),lambda a:cache.get(a,int(sr),("polyphase_default_axis0",16000),lambda v,r:_resample(v,r,16000)))
    graph.add("loudness",("pcm",),lambda a:loudness(a,sr))
    graph.add("spatial",("pcm",),lambda a:spatial(a,sr))
    if include_prcs_evidence:
        from prcs_v11 import analyze_prcs, summarize_prcs
        graph.add("prcs",("pcm",),lambda a:summarize_prcs(analyze_prcs(a,sr)))
    graph.add("impact",("pcm","resample_16k"),lambda a,y:impact_profile(a,sr,_resampled=y))
    graph.add("rhythm",("pcm","attacks"),lambda a,d:_track_rhythm_from_attacks(a,sr,d))
    timings["media_decode_s"]=time.perf_counter()-t
    if sr>48000:raise ValueError('integrated review requires <=48 kHz media')
    if ap and len(inputs)-2-int(bp is not None)>12:raise ValueError('integrated review supports at most 12 references')
    refs=_assets(ap,sr)
    if sum(len(r)/sr for r in refs.values())>30:raise ValueError('combined reference duration exceeds 30 seconds')
    model=None
    if 'events' in models:
        from nativeear_v4 import load_model
        model=load_model(models['events'])
    t=time.perf_counter();full_attacks=graph.get("attacks");timings["shared_attack_features_s"]=time.perf_counter()-t
    t=time.perf_counter();graph.add("waveform_review",("pcm","attacks"),lambda a,d:_review_array(a,sr,refs,fingerprints=fingerprints,model=model,_full_attacks=d));r=graph.get("waveform_review");timings["waveform_review_s"]=time.perf_counter()-t
    t=time.perf_counter();percept={k:graph.get(k) for k in ('loudness','spatial','impact')}
    if bp:
        b,br=decode_media(bp,max_seconds=20)
        if sr!=br:raise ValueError('aligned stems must have identical sample rates')
        graph.add('masking',('pcm','resample_16k'),lambda a,y:masking_estimate(a,b,sr,_target_resampled=y));percept['masking']=graph.get('masking')
    rh=graph.get("rhythm"); timings["perception_rhythm_s"]=time.perf_counter()-t;predictions={}
    # Share immutable native PCM; preserve model-specific frontend and prediction paths.
    if 'fusion' in models:
        from nativeear_v9 import classify_array
        t=time.perf_counter();graph.add('fusion',('pcm','mono_16k'),lambda a,y:classify_array(a,sr,models['fusion'],_mono=y));predictions['fusion']=graph.get('fusion');timings["fusion_s"]=time.perf_counter()-t
    if 'neural' in models:
        from nativeear_v8 import classify_array
        t=time.perf_counter();graph.add('neural',('pcm','mono_16k'),lambda a,y:classify_array(a,sr,models['neural'],_mono=y));predictions['neural']=graph.get('neural');timings["neural_s"]=time.perf_counter()-t
    agreement=consensus(predictions);obs=r['observations'];ev=[]
    for h in obs['reference_hits']:ev.append({'kind':'reference_match','label':h['asset'],'start_s':h['start_s'],'end_s':h['end_s'],'similarity':h['similarity'],'provenance':'waveform_reference_matching'})
    for t in obs['unclassified_attacks_s']:ev.append({'kind':'attack_candidate','label':None,'start_s':t,'end_s':None,'provenance':'spectral_novelty'})
    evidence=dict(duration_s=len(x)/sr,status=r['measurements']['status'],measurements=r['measurements'],perception=percept,rhythm=rh,events=sorted(ev,key=lambda e:e['start_s']),reference_labels=list(refs),reference_search_truncated=obs['reference_search_truncated'],clip_prediction=agreement,limitations=['Reference matches are asset identities, not physical causes.','Clip classification is not event counting or timing.','Unclassified attacks, tokens and stems are not semantic labels.','No visual evidence or intended timeline used.'])
    out=dict(schema_version='0.14',media_sha256=rawhash,input_provenance=hashes,measurements=r['measurements'],perception=percept,rhythm=rh,observations=obs,clip_predictions=predictions,agreement=agreement,question=answer(evidence,question),model_provenance=model_hashes,model_catalog=catalog,limitations=evidence['limitations'])
    if include_complex_evidence:
        phase=full_attacks['complex_onset_evidence']
        out['complex_onset_evidence']={
            **{
                key:value
                for key,value in phase.items()
                if key not in ('frame_times_s','frame_sample_indices','onset_strength','band_onset_strength','valid_frame')
            },
            'frame_times_s':phase['frame_times_s'].tolist(),
            'frame_sample_indices':phase['frame_sample_indices'].tolist(),
            'onset_strength':phase['onset_strength'].tolist(),
            'band_onset_strength':phase['band_onset_strength'].tolist(),
            'valid_frame':phase['valid_frame'].tolist(),
        }
    if include_prcs_evidence:
        t=time.perf_counter();out['prcs_evidence']=graph.get('prcs');timings['prcs_frontend_s']=time.perf_counter()-t
    if 'tokens' in models:
        from nativeear_v10 import load_token_model
        from token_v10 import token_report
        t=time.perf_counter();m,c,_=load_token_model(models['tokens']);graph.add('tokens',('pcm','mono_16k'),lambda a,y:token_report(m,a,sr,c,_mono=y));out['tokens']=graph.get('tokens');out['tokens']['semantic_training_verified']=False;timings['token_analysis_s']=time.perf_counter()-t
    stem_attacks={}
    if include_stems or 'separator' in models:
        t=time.perf_counter();graph.add('separation',('pcm',),lambda a:separate_array(a,sr,load_separator(models['separator']) if 'separator' in models else None));stems,labels,method=graph.get('separation')
        from nativeear_v11 import partition_source_candidates
        candidates,residual=partition_source_candidates(stems,labels)
        out['source_candidates']=dict(method=method,reconstruction_max_error=float(np.max(abs(stems.sum(0)-x))),sources=[{'label':k,'rms':float(np.sqrt(np.mean(s*s)))} for k,s in candidates],unassigned_residual=None if residual is None else {'label':'unassigned_native_residual','rms':float(np.sqrt(np.mean(residual*residual))),'source_evidence':False},semantic_verified=False)
        stem_attacks={k:spectral_attacks(s,sr)['candidates_s'] if len(s)>=16 and np.max(abs(s))>1e-7 else [] for k,s in candidates}
        timings['source_candidates_s']=time.perf_counter()-t
    from polyphony_v17 import evidence_graph
    t=time.perf_counter();graph.add('scene',('waveform_review',)+(('separation',) if 'source_candidates' in out else ()),lambda *unused:evidence_graph(obs,len(x)/sr,stem_attacks));out['acoustic_scene']=graph.get('scene');timings['scene_s']=time.perf_counter()-t
    out['legacy_acoustic_evidence']={k:r[k] for k in ('pitch','quality_proxies','rhythm')}
    out['capability_profile']={'name':profile,'complex_onset_evidence':'executed' if include_complex_evidence else 'not_requested','reference_matching':'executed' if refs else 'reference_assets_required','fingerprints':'executed' if fingerprints and refs else 'reference_assets_required' if fingerprints else 'not_requested','stem_analysis':'executed' if 'source_candidates' in out else 'not_requested','masking':'executed' if bp else 'aligned_background_required','local_models':{k:'supplied_checkpoint_used_training_unverified' if k in models else 'checkpoint_required' for k in families},'semantic_scene_verified':False,'automatic_quality_reduction':False,'note':'Full mode runs available analysis stages; missing prerequisites are explicit, not silently replaced or downloaded.'}
    if include_prcs_evidence:out['capability_profile']['prcs_evidence']='executed'
    out['runtime_profile']={'media_decode_count':1,'native_sample_rate':sr,'sample_count':len(x),'channels':x.shape[1],'sample_dtype':str(x.dtype),'stage_wall_seconds':timings,'full_mix_attack_feature_passes':1,'precision_changed':False,'quality_policy':'no_intentional_precision_or_stage_reduction','note':'Partial stage timings; total includes loading, hashing, references and optional engines. No cross-request caching.'}
    if any(file_hash(v)!=hashes[k] for k,v in inputs.items()) or any(file_hash(v)!=model_hashes[k] for k,v in models.items()):raise ValueError('input or model changed during review')
    out['acoustic_language']={'status':'architecture_only','semantic_recognition_available':False,'reason':'No independently verified trained audio-text alignment artifact.'};out['dependency_graph']=graph.report();out['transform_cache']=cache.report();out['elapsed_s']=time.perf_counter()-start;out['runtime_profile']['process_cpu_seconds']=time.process_time()-cpu_start;return out
