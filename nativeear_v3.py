"""NativeEar v0.3 entry points. All audio and models are local files."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
from nativeear import read_wav
from bridge import advanced_review
from ear_v3 import fingerprint_search, synthesize, check_disjoint, train_encoder, embed, quality


def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def load_at_rate(path,sr):
    x,r=read_wav(path)
    if r!=sr:
        g=math.gcd(r,sr);x=signal.resample_poly(x,sr//g,r//g,axis=0)
    return x


def make_dataset(manifest,output,count=20,duration=4,seed=0,sr=16000):
    """Explicit source-disjoint train/test banks. Output directory must be new."""
    p=Path(manifest);spec=load_json(p);root=Path(output)
    if not 1<=count<=10000 or not 8000<=sr<=48000:raise ValueError('invalid dataset limits')
    banks={};ids={};hashes={}
    for split in ('train','test'):
        banks[split]={};ids[split]=[];hashes[split]=[]
        for label,entries in spec[split].items():
            items=[]
            for entry in entries:
                sid=str(entry['id']);source=(p.parent/entry['wav']).resolve();x=load_at_rate(source,sr)
                if not sid or len(x)/sr>30:raise ValueError('nonempty ID and <=30s reference required')
                items.append((sid,x));ids[split].append(sid);hashes[split].append(hashlib.sha256(np.round(x,6).tobytes()).hexdigest())
            banks[split][label]=items
    check_disjoint(ids['train'],ids['test']);check_disjoint(hashes['train'],hashes['test'])
    if set(banks['train'])!=set(banks['test']):raise ValueError('train and test label sets must agree')
    root.mkdir(parents=True,exist_ok=False)
    for split in ('train','test'):
        records=[]
        for i in range(count):
            x,events=synthesize(banks[split],sr,duration,seed=seed+i+(1000000 if split=='test' else 0));name=f'{split}_{i:04d}.wav';wavfile.write(root/name,sr,x.astype(np.float32));records.append({'wav':name,'events':events})
        save_json(root/f'{split}.json',records)
    meta={'train':count,'test':count,'sample_rate':sr,'duration_s':duration,'seed':seed,'source_family_ids':ids,'warning':'Synthetic mixtures only; declared source-family IDs and decoded PCM duplicate checks do not detect all near-duplicate or related recordings.'};save_json(root/'dataset_info.json',meta);return meta


def fit_encoder(manifest,output,epochs=40):
    p=Path(manifest);clips=[read_wav(p.parent/r['wav']) for r in load_json(p)];model=train_encoder(clips,epochs=epochs);save_json(output,model)
    return {k:model[k] for k in ('status','training_frames','hidden','loss_history')}


def review(wav,assets,handoff=None,temporal_model=None,encoder=None,rates=(.85,1.,1.15),pitch_steps=(-2,0,2)):
    x,sr=read_wav(wav)
    if len(x)/sr>20 or len(assets)>20:raise ValueError('v0.3 review limit: 20 seconds, 20 reference assets')
    refs={k:load_at_rate(v,sr) for k,v in assets.items()}
    result=advanced_review(str(wav),assets,handoff,temporal_model)
    result['fingerprint_candidates']=fingerprint_search(x,sr,refs,rates=rates,pitch_steps=pitch_steps)
    result['quality_proxies']=quality(x,sr)
    if encoder:
        m=load_json(encoder);z=embed(x,sr,m);result['encoder']={'status':'local_embeddings','frames':len(z),'dimensions':z.shape[1],'mean_embedding':z.mean(0).tolist(),'semantic_labels_supported':False}
    else:result['encoder']={'status':'untrained','semantic_labels_supported':False}
    result['v3_warning']='Fingerprint hypotheses are not verified waveform hits, are not fused into the v2 alignment, and may be ambiguous. Embeddings and weighted energy do not establish subjective perception.'
    return result


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    d=s.add_parser('dataset');d.add_argument('manifest');d.add_argument('output');d.add_argument('--count',type=int,default=20);d.add_argument('--duration',type=float,default=4);d.add_argument('--seed',type=int,default=0)
    t=s.add_parser('pretrain');t.add_argument('manifest');t.add_argument('output');t.add_argument('--epochs',type=int,default=40)
    r=s.add_parser('review');r.add_argument('wav');r.add_argument('--assets',required=True);r.add_argument('--handoff');r.add_argument('--temporal-model');r.add_argument('--encoder');r.add_argument('--out')
    a=p.parse_args()
    if a.cmd=='dataset':result=make_dataset(a.manifest,a.output,a.count,a.duration,a.seed)
    elif a.cmd=='pretrain':result=fit_encoder(a.manifest,a.output,a.epochs)
    else:
        assets=load_json(a.assets);base=Path(a.assets).resolve().parent;assets={k:str(base/v) for k,v in assets.items()};result=review(a.wav,assets,a.handoff,a.temporal_model,a.encoder)
        if a.out:save_json(a.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
