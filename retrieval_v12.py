"""Training-free, bounded reference retrieval; ranks acoustic descriptor proximity only."""
from pathlib import Path
import numpy as np
from acoustic_v7 import describe as spectral
from auditory_v9 import describe as auditory
from nativeear_v5 import decode_media
from deployment import Scope,MEDIA

def _views(path):
    x,sr=decode_media(path,max_seconds=5);a=spectral(x,sr);b=auditory(x,sr)
    if a is None or b is None:return None
    # Bounded transformed descriptors; no fit or learned scaling on the query set.
    return [np.arcsinh(v) for v in (a,b)]

def retrieve(scope,media,manifest,limit=5):
    if type(limit) is not int or not 1<=limit<=20:raise ValueError('limit 1–20 required')
    p=scope.assets(manifest);refs=scope.json(p);q=_views(scope.path(media,MEDIA));rows=[];skipped=[]
    if q is None:return {'status':'unknown','reason':'silent query','candidates':[]}
    for label,name in refs.items():
        if len(label)>128:raise ValueError('reference name too long')
        views=_views(scope.path(name,MEDIA,p.parent))
        if views is None:skipped.append(label);continue
        ds=[float(np.sqrt(np.mean((x-y)**2))) for x,y in zip(q,views)]
        rows.append({'reference':label,'distance':float(np.mean(ds)),'spectral_distance':ds[0],'auditory_distance':ds[1]})
    return {'status':'candidate_ranking' if rows else 'unknown','candidates':sorted(rows,key=lambda r:(r['distance'],r['reference']))[:limit],'silent_references':skipped,'warning':'Relative acoustic descriptor distance only. No semantic match, probability, or absolute recognition threshold established. Equal ranking weights are an engineering default.'}
