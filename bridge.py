"""File-based MCP bridge. No recording, desktop control or network calls."""
from pathlib import Path
import json, math
from scipy import signal
from nativeear import inspect_file, read_wav, audit_timeline


def timeline_review(wav: str, handoff: str, assets: dict[str,str]):
    x,sr=read_wav(wav); refs={}
    for key,path in assets.items():
        a,rate=read_wav(path)
        if rate!=sr:
            g=math.gcd(rate,sr);a=signal.resample_poly(a,sr//g,rate//g,axis=0)
        refs[key]=a
    return audit_timeline(x,sr,json.loads(Path(handoff).read_text(encoding='utf-8-sig')),refs)


def advanced_review(wav: str, assets: dict[str,str], handoff: str | None=None, temporal_model: str | None=None):
    from advanced import pursue, spectral_attacks, rhythm_grid
    from nativeear import analyze, align
    from temporalnet import predict
    x,sr=read_wav(wav);refs={}
    for key,path in assets.items():
        r,rs=read_wav(path)
        if rs!=sr:
            g=math.gcd(rs,sr);r=signal.resample_poly(r,sr//g,rs//g,axis=0)
        refs[key]=r
    if len(x)/sr>60 or len(refs)>20:raise ValueError('review limit: 60 seconds and 20 reference assets; use shorter segments')
    match=pursue(x,sr,refs);residual=match.pop('residual');report={'measurements':analyze(x,sr),'matching':match,'residual_attacks_s':spectral_attacks(residual,sr)['candidates_s'],'rhythm':rhythm_grid(x,sr),'alignment':{}}
    if handoff:
        data=json.loads(Path(handoff).read_text(encoding='utf-8-sig'));groups={}
        for e in data.get('events_timeline',[]):groups.setdefault(e['sfx_asset_key'],[]).append(float(e['target_contact_time_sec']))
        for key,expected in groups.items():
            if key not in refs:report['alignment'][key]={'status':'reference_unavailable','expected':expected};continue
            offset=float(data.get('asset_manifest',{}).get(key,{}).get('peak_transient_offset_sec',0));obs=[h['start_s']+offset/h['rate'] for h in match['hits'] if h['asset']==key];report['alignment'][key]={'status':'candidate_only',**align(expected,obs)}
    if temporal_model:
        model=json.loads(Path(temporal_model).read_text());p=predict(x,sr,model);p.pop('frames');report['temporal_model']=p
    report['warning']='Audio estimates only. Expected contact times are not independently verified visual events. Missing matches are not proof of missing audio.'
    return report


def fingerprint_audio_review(wav: str, assets: dict[str,str], handoff: str | None=None, temporal_model: str | None=None, encoder: str | None=None):
    from nativeear_v3 import review
    return review(wav,assets,handoff,temporal_model,encoder)

def neural_audio_review(wav: str, model: str | None=None):
    from nativeear_v4 import review_local
    return review_local(wav,model)

def integrated_audio_review(media: str, assets_manifest: str | None=None, handoff: str | None=None, model: str | None=None, aligned_music: str | None=None, fingerprints: bool=False):
    from nativeear_v5 import review_file
    return review_file(media,assets_manifest,handoff,model,aligned_music,fingerprints)

def compare_audio_reviews(before: str, after: str):
    from nativeear_v5 import compare_reports, _json
    return compare_reports(_json(before),_json(after))

def run_mcp():
    import argparse,sys
    p=argparse.ArgumentParser(description='Scoped NativeEar legacy MCP bridge')
    p.add_argument('--root',action='append',default=[],help='authorized existing project directory')
    a=p.parse_args()
    if not a.root:
        raise SystemExit('bridge MCP requires --root for an existing authorized project directory')
    from deployment import Scope
    scope=Scope(a.root)
    from mcp.server.fastmcp import FastMCP
    server=FastMCP('NativeEar')
    if scope is None:
        server.tool(name='inspect_audio')(inspect_file)
        server.tool(name='review_expected_timeline')(timeline_review)
        server.tool(name='advanced_audio_review')(advanced_review)
        server.tool(name='fingerprint_audio_review')(fingerprint_audio_review)
        server.tool(name='neural_audio_review')(neural_audio_review)
        server.tool(name='integrated_audio_review')(integrated_audio_review)
        server.tool(name='compare_audio_reviews')(compare_audio_reviews)
    else:
        from deployment import MEDIA
        def scoped_inspect(media):
            return inspect_file(str(scope.path(media,MEDIA)))
        def scoped_timeline(wav,handoff,assets):
            wav=str(scope.path(wav,MEDIA));handoff=str(scope.path(handoff,{'.json'}))
            assets={k:str(scope.path(v,MEDIA)) for k,v in assets.items()}
            return timeline_review(wav,handoff,assets)
        def scoped_advanced(wav,assets,handoff=None,temporal_model=None):
            wav=str(scope.path(wav,MEDIA));assets={k:str(scope.path(v,MEDIA)) for k,v in assets.items()}
            handoff=str(scope.path(handoff,{'.json'})) if handoff else None
            temporal_model=str(scope.path(temporal_model,{'.json'})) if temporal_model else None
            return advanced_review(wav,assets,handoff,temporal_model)
        def scoped_fingerprint(wav,assets,handoff=None,temporal_model=None,encoder=None):
            wav=str(scope.path(wav,MEDIA));assets={k:str(scope.path(v,MEDIA)) for k,v in assets.items()}
            handoff=str(scope.path(handoff,{'.json'})) if handoff else None
            temporal_model=str(scope.path(temporal_model,{'.json'})) if temporal_model else None
            encoder=str(scope.path(encoder,{'.npz'})) if encoder else None
            return fingerprint_audio_review(wav,assets,handoff,temporal_model,encoder)
        def scoped_neural(wav,model=None):
            wav=str(scope.path(wav,MEDIA));model=str(scope.path(model,{'.npz'})) if model else None
            return neural_audio_review(wav,model)
        def scoped_integrated(media,assets_manifest=None,handoff=None,model=None,aligned_music=None,fingerprints=False):
            media=str(scope.path(media,MEDIA));assets_manifest=str(scope.path(assets_manifest,{'.json'})) if assets_manifest else None
            handoff=str(scope.path(handoff,{'.json'})) if handoff else None
            model=str(scope.path(model,{'.npz'})) if model else None
            aligned_music=str(scope.path(aligned_music,MEDIA)) if aligned_music else None
            return integrated_audio_review(media,assets_manifest,handoff,model,aligned_music,fingerprints)
        def scoped_compare(before,after):
            before=str(scope.path(before,MEDIA));after=str(scope.path(after,MEDIA))
            return compare_audio_reviews(before,after)
        server.tool(name='inspect_audio')(scoped_inspect)
        server.tool(name='review_expected_timeline')(scoped_timeline)
        server.tool(name='advanced_audio_review')(scoped_advanced)
        server.tool(name='fingerprint_audio_review')(scoped_fingerprint)
        server.tool(name='neural_audio_review')(scoped_neural)
        server.tool(name='integrated_audio_review')(scoped_integrated)
        server.tool(name='compare_audio_reviews')(scoped_compare)
    server.run(transport='stdio')

if __name__=='__main__':run_mcp()
