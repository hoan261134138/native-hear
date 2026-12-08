"""Read-only token inspection and open-set fusion; no training on invocation."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from nativeear_v5 import decode_media
from openset_v10 import apply_gate

def load_token_model(path):
    import torch
    from token_v10 import AcousticTokenizer,validate_codebook
    with ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist())>16*1024*1024:raise ValueError('token model exceeds size limit')
    with np.load(path,allow_pickle=False) as a:
        meta=json.loads(str(a['metadata']))
        if meta.get('format')!='nativeear-token-v10' or meta.get('origin')!='local':raise ValueError('expected explicitly supplied local token model')
        bands=meta['bands'];dim=meta['dim']
        if type(bands) is not int or type(dim) is not int:raise ValueError('invalid dimensions')
        m=AcousticTokenizer(bands,dim);state={}
        for k,v in m.state_dict().items():
            x=a['state_'+k]
            if x.shape!=tuple(v.shape) or not np.isfinite(x).all():raise ValueError('invalid tensor '+k)
            state[k]=torch.from_numpy(x).to(v.dtype)
        m.load_state_dict(state);m.eval()
        c=validate_codebook(torch.as_tensor(a['codebook'],dtype=torch.float32),dim)
    return m,c,meta

def inspect_tokens(media,model):
    from token_v10 import token_report
    m,c,meta=load_token_model(model);x,sr=decode_media(media,max_seconds=20);r=token_report(m,x,sr,c)
    r['model_origin']='caller_supplied_local_checkpoint';r['semantic_training_verified']=False;return r

def classify_open(media,model,gate_path):
    from nativeear_v9 import classify_file
    p=Path(gate_path)
    if p.stat().st_size>64*1024:raise ValueError('gate exceeds size limit')
    g=json.loads(p.read_text(encoding='utf-8-sig'))
    model=Path(model)
    if model.stat().st_size>128*1024*1024:raise ValueError('model exceeds size limit')
    if g.get('format')!='nativeear-open-gate-v10' or g.get('model_sha256')!=hashlib.sha256(model.read_bytes()).hexdigest():raise ValueError('gate does not match model')
    r=classify_file(media,model)
    if 'probabilities' not in r:return r
    accepted=bool(apply_gate([list(r['probabilities'].values())],[r['distance']],g['gate'])[0]);r['open_gate_passed']=accepted
    if not accepted:r['label']='unknown'
    r['open_gate_warning']='Frozen caller-supplied gate; open-set accuracy and statistical assumptions must be independently validated.'
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('tokens');a.add_argument('media');a.add_argument('model')
    a=s.add_parser('open');a.add_argument('media');a.add_argument('model');a.add_argument('gate')
    a=p.parse_args();r=inspect_tokens(a.media,a.model) if a.cmd=='tokens' else classify_open(a.media,a.model,a.gate);print(json.dumps(r,allow_nan=False,indent=2))
if __name__=='__main__':main()
