"""Inspect trusted NPZ formats without constructing neural models or loading tensors.
Structural identification is not proof of training, correctness, or provenance.
"""
import json, zipfile
import numpy as np
from production_v13 import check_model

FAMILIES={'events-v4','encoder-v4','separator-v4','kernel-v7','neural-v8','fusion-v9','token-v10','separator-v11','audio-text-v19'}

def inspect_model(path,expected=None):
    p=check_model(path)
    with zipfile.ZipFile(p) as z:
        names={e.filename[:-4] for e in z.infolist()};size=sum(e.file_size for e in z.infolist())
        keys=names&{'metadata','_metadata'}
        if len(keys)>1:raise ValueError('ambiguous model metadata')
        meta={}
        if keys:
            key=next(iter(keys));entry=z.getinfo(key+'.npy')
            if entry.file_size>2*1024*1024:raise ValueError('model metadata exceeds 2 MiB')
            with np.load(p,allow_pickle=False) as a:
                x=a[key]
                if x.shape!=() or x.dtype.kind!='U':raise ValueError('expected scalar JSON metadata')
                meta=json.loads(str(x.item()))
            if not isinstance(meta,dict):raise ValueError('invalid model metadata')
        family=None
        if keys=={'_metadata'} and meta.get('format')==1 and meta.get('kind') in ('events','encoder','separator'):
            family=meta['kind']+'-v4'
        elif keys=={'metadata'}:
            if meta.get('format')=='nativeear-token-v10' and 'codebook' in names and any(n.startswith('state_') for n in names):family='token-v10'
            elif meta.get('format')=='nativeear-audio-text-v19' and any(n.startswith('state_') for n in names):family='audio-text-v19'
            elif meta.get('format')=='nativeear-separator-v11' and any(n.startswith('state_') for n in names):family='separator-v11'
            elif {'m0_z','m1_z','m2_z','m2_ids'}<=names and {'weights','labels','distance_cutoff'}<=meta.keys():family='fusion-v9'
            elif {'trainer','labels','temperature','q'}<=meta.keys() and any(n.endswith('.weight') for n in names):family='neural-v8'
        elif not keys and {'mean','sd','z','coef','labels','gamma','alpha'}<=names:family='kernel-v7'
        if family not in FAMILIES:raise ValueError('unrecognized checkpoint family')
        if expected is not None and family!=expected:raise ValueError(f'checkpoint family mismatch: expected {expected}, found {family}')
        # Only expose bounded metadata, never training data or internal paths.
        labels=meta.get('labels');label_count=len(labels) if isinstance(labels,list) else None
        return {'family':family,'entries':len(names),'archive_bytes':p.stat().st_size,'expanded_bytes':size,'label_count':label_count,'structural_only':True,'training_verified':False,'warning':'Family identification is preliminary; the specific model loader must validate tensor shapes and values.'}
