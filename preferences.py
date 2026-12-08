"""Local pairwise preference model; heuristic acoustic features, no downloaded weights.
Scores are rankings learned from human choices, not hearing or calibrated probabilities.
"""
import argparse, json
from pathlib import Path
import numpy as np
from nativeear_v5 import decode_media
from nativeear import analyze
from ear_v3 import quality

NAMES=['rms_dbfs','peak_dbfs','bass_fraction','crest_db','weighted_rms_db','near_clip_fraction','absolute_stereo_imbalance_db','stereo_correlation']
def vector(path):
    x,sr=decode_media(path);a=analyze(x,sr);q=quality(x,sr)
    return np.array([max(-100,a['rms_dbfs']),max(-100,a['peak_dbfs']),a['bass_fraction'],q['crest_db'] or 0.,max(-100,q['weighted_rms_db'] if q['weighted_rms_db'] is not None else -100),a['near_full_scale_fraction'],abs(a['left_minus_right_db'] or 0),a['stereo_correlation'] or 0.],dtype=float)

def train_preferences(manifest,output,epochs=300):
    p=Path(manifest);pairs=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(pairs,list) or not 3<=len(pairs)<=10000 or not 1<=epochs<=2000:raise ValueError('at least 3 labeled A/B pairs, epochs 1–2000')
    raw=[];cache={}
    def get(v):
        key=(p.parent/v).resolve()
        if key not in cache:cache[key]=vector(key)
        return cache[key]
    for e in pairs:
        a,b=get(e['preferred']),get(e['other'])
        if np.allclose(a,b):raise ValueError('indistinguishable acoustic feature pair; these features cannot learn its preference')
        raw.append((a,b))
    allv=np.concatenate([np.stack(v) for v in raw]);mu=allv.mean(0);sd=np.maximum(allv.std(0),.001);d=np.stack([np.clip((a-mu)/sd,-6,6)-np.clip((b-mu)/sd,-6,6) for a,b in raw]);w=np.zeros(len(NAMES))
    for _ in range(epochs):w+=.05*((1/(1+np.exp(np.clip(d@w,-40,40))))@d/len(d)-.02*w)
    result={'format':1,'feature_names':NAMES,'mean':mu.tolist(),'scale':sd.tolist(),'weights':w.tolist(),'training_pairs':len(raw),'training_pair_accuracy':float(np.mean(d@w>0)),'warning':'In-sample training accuracy only. Preference model uses coarse acoustic features, not human perceptual judgment.'}
    with Path(output).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    return result

def compare_preferences(a,b,model):
    m=json.loads(Path(model).read_text(encoding='utf-8-sig'))
    if m.get('format')!=1 or m.get('feature_names')!=NAMES:raise ValueError('unsupported preference model')
    mu,sd,w=[np.asarray(m[k],float) for k in ('mean','scale','weights')]
    if any(v.shape!=(len(NAMES),) or not np.isfinite(v).all() for v in (mu,sd,w)) or np.any(sd<=0):raise ValueError('invalid model arrays')
    va,vb=(vector(p) for p in (a,b));za=(va-mu)/sd;zb=(vb-mu)/sd;outside=bool(np.max(np.abs(np.stack((za,zb))))>6);delta=float((np.clip(za,-6,6)-np.clip(zb,-6,6))@w);choice='abstain' if outside or abs(delta)<.05 else 'a' if delta>0 else 'b'
    return {'choice':choice,'relative_score_a_minus_b':delta,'outside_training_feature_range_heuristic':outside,'scores_calibrated':False,'warning':'Learned coarse-feature preference only; requires independent real human labels and test pairs. Do not use as automatic edit approval.'}

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);t=s.add_parser('train');t.add_argument('manifest');t.add_argument('output');t.add_argument('--epochs',type=int,default=300);c=s.add_parser('compare');c.add_argument('a');c.add_argument('b');c.add_argument('model');a=p.parse_args();r=train_preferences(a.manifest,a.output,a.epochs) if a.cmd=='train' else compare_preferences(a.a,a.b,a.model);print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
