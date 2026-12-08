"""Local, bounded audio-text candidate scoring. Caller-supplied NPZ only; no fitting or downloads."""
import argparse,json,re
from zipfile import ZipFile
import numpy as np
from deployment import Scope,MEDIA
from decision_v13 import file_hash
from nativeear_v5 import decode_media
from model_catalog_v15 import inspect_model


def load_alignment(path):
    import torch
    from alignment_v19 import AudioTextEncoder
    inspect_model(path,'audio-text-v19')
    with ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>32*1024*1024:raise ValueError('alignment artifact exceeds 32 MiB expanded')
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(str(a['metadata']));vocab=meta.get('vocabulary');dim=meta.get('dim');bands=meta.get('bands')
        if meta.get('origin')!='local' or type(dim)is not int or type(bands)is not int or not isinstance(vocab,list) or not 2<=len(vocab)<=32768 or vocab[:2]!=['<pad>','<unk>'] or any(not isinstance(w,str) or not 1<=len(w)<=128 for w in vocab) or len(set(vocab))!=len(vocab):raise ValueError('invalid explicit local alignment metadata')
        m=AudioTextEncoder(len(vocab),dim,bands);state={}
        expected={'metadata'}|{'state_'+k for k in m.state_dict()}
        if set(a.files)!=expected:raise ValueError('unexpected or missing alignment tensors')
        for k,v in m.state_dict().items():
            q=a['state_'+k]
            if q.shape!=tuple(v.shape) or q.dtype.kind!='f' or not np.isfinite(q).all():raise ValueError('invalid alignment tensor '+k)
            state[k]=torch.from_numpy(q).to(v.dtype)
        m.load_state_dict(state);m.eval()
    return m,{w:i for i,w in enumerate(vocab)}


def candidate_rank(scope,media,candidates,model=None):
    p=scope.path(media,MEDIA);c=scope.path(candidates,{'.json'});values=scope.json(c)
    if not isinstance(values,list) or not 1<=len(values)<=32 or any(not isinstance(v,str) or not 1<=len(v)<=512 for v in values) or len(set(values))!=len(values):raise ValueError('1–32 unique text candidates required')
    if model is None:return {'status':'checkpoint_required','label':'unknown','scores':[],'semantic_training_verified':False}
    import torch
    from token_v10 import waveform
    mpath=scope.path(model,{'.npz'});paths=(p,c,mpath);hashes=[file_hash(q) for q in paths];m,vocab=load_alignment(mpath);x,sr=decode_media(p,max_seconds=20);y=waveform(x,sr)
    if float(y.abs().max())<1e-8:return {'status':'silence','label':'unknown','scores':[],'semantic_training_verified':False}
    rows=[];encoded=[]
    for i,desc in enumerate(values):
        words=re.findall(r'\w+',desc.casefold(),flags=re.UNICODE)
        if not words or len(words)>128:raise ValueError('candidate must have 1–128 text tokens')
        ids=[vocab.get(w,1) for w in words];known=sum(k>1 for k in ids)
        rows.append({'candidate':desc,'known_token_fraction':known/len(ids),'cosine_similarity':None})
        if known:encoded.append((i,ids))
    if encoded:
        width=max(len(ids) for _,ids in encoded);ids=torch.tensor([v+[0]*(width-len(v)) for _,v in encoded],dtype=torch.long)
        with torch.inference_mode():scores=(m.encode_audio(y[None])@m.encode_text(ids).T)[0].clamp(-1,1).tolist()
        for (i,_),score in zip(encoded,scores):rows[i]['cosine_similarity']=float(score)
    if any(file_hash(q)!=h for q,h in zip(paths,hashes)):raise ValueError('input or model changed during candidate scoring')
    rows.sort(key=lambda r:r['cosine_similarity'] if r['cosine_similarity'] is not None else -2,reverse=True)
    return {'status':'unverified_candidate_scores','label':'unknown','scores':rows,'semantic_training_verified':False,'input_sha256':dict(zip(('media','candidates','model'),hashes)),'warning':'Similarity is not semantic confirmation or calibrated probability. Unknown tokens and unvalidated model weights may invalidate all rankings.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,action='append');p.add_argument('media');p.add_argument('candidates');p.add_argument('--model');a=p.parse_args();print(json.dumps(candidate_rank(Scope(a.root),a.media,a.candidates,a.model),allow_nan=False,indent=2))
if __name__=='__main__':main()
