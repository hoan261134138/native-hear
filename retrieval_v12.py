"""Training-free, bounded reference retrieval; ranks acoustic descriptor proximity only."""
from pathlib import Path
import numpy as np
from math import gcd
from scipy import signal
from acoustic_v7 import describe as spectral
from auditory_v9 import describe as auditory
from nativeear_v5 import decode_media
from deployment import Scope,MEDIA
from acoustic_similarity_v40 import compare_acoustic_events

def _views(path):
    x,sr=decode_media(path,max_seconds=5);a=spectral(x,sr);b=auditory(x,sr)
    if a is None or b is None:return None
    # Bounded transformed descriptors; no fit or learned scaling on the query set.
    return x,sr,[np.arcsinh(v) for v in (a,b)]

def retrieve(scope,media,manifest,limit=5):
    if type(limit) is not int or not 1<=limit<=20:raise ValueError('limit 1–20 required')
    p=scope.assets(manifest);refs=scope.json(p);q=_views(scope.path(media,MEDIA));rows=[];skipped=[]
    if q is None:return {'status':'unknown','reason':'silent query','candidates':[]}
    for label,name in refs.items():
        if len(label)>128:raise ValueError('reference name too long')
        reference=_views(scope.path(name,MEDIA,p.parent))
        if reference is None:skipped.append(label);continue
        query_x,query_sr,query_views=q
        y,reference_sr,reference_views=reference
        ds=[float(np.sqrt(np.mean((left-right)**2))) for left,right in zip(query_views,reference_views)]
        common_sr=min(query_sr,reference_sr)
        x=query_x
        if query_sr!=common_sr:
            divisor=gcd(query_sr,common_sr)
            x=signal.resample_poly(query_x,common_sr//divisor,query_sr//divisor,axis=0)
        if reference_sr!=common_sr:
            divisor=gcd(reference_sr,common_sr)
            y=signal.resample_poly(y,common_sr//divisor,reference_sr//divisor,axis=0)
        comparison=compare_acoustic_events(x,y,common_sr)
        legacy_distance=float(np.mean(ds))
        legacy_unit_distance=1-float(np.exp(-legacy_distance))
        temporal_similarity=comparison['similarity']
        combined_distance=.5*legacy_unit_distance+.5*(1-temporal_similarity)
        rows.append({
            'reference':label,
            'distance':legacy_distance,
            'combined_distance':combined_distance,
            'legacy_descriptor_distance':legacy_distance,
            'spectral_distance':ds[0],
            'auditory_distance':ds[1],
            'temporal_similarity':temporal_similarity,
            'temporal_components':comparison['components'],
            'temporal_comparison_sample_rate':common_sr,
            'native_sample_rates':[query_sr,reference_sr],
        })
    return {'status':'candidate_ranking' if rows else 'unknown','candidates':sorted(rows,key=lambda r:(r['combined_distance'],r['reference']))[:limit],'silent_references':skipped,'warning':'Relative acoustic descriptor resemblance only. Candidate ordering uses a new combined distance; the legacy distance field is preserved. Scores are not semantic matches, probabilities, or absolute recognition thresholds.'}
