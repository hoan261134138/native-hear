"""Create blind evaluation packs and score independent submissions. Local media only."""
from pathlib import Path
import argparse, hashlib, json, math, random, secrets
import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from nativeear_v5 import decode_media

def _read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def _write(p,obj):
    with Path(p).open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def events(items,duration=None):
    if not isinstance(items,list) or len(items)>2000:raise ValueError('invalid event list')
    result=[]
    for item in items:
        l=item['label'];a=float(item['start_s']);b=float(item['end_s'])
        if not isinstance(l,str) or not l or not math.isfinite(a) or not math.isfinite(b) or not 0<=a<b or (duration is not None and b>duration+1e-8):raise ValueError('invalid event label or interval')
        result.append({'label':l,'start_s':a,'end_s':b})
    return result

def prepare(manifest,output,seed=0):
    p=Path(manifest);rows=_read(p)
    if not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError('1–1000 annotated clips required')
    # Validate all rows before creating outputs; hashes identify exact decoded duplicates only.
    checked=[];hashes=set()
    for row in rows:
        if not isinstance(row.get('source_id'),str) or not row['source_id']:raise ValueError('independent source family ID required')
        x,sr=decode_media(p.parent/row['wav']);digest=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.astype('<f4').tobytes()).hexdigest()
        if digest in hashes:raise ValueError('duplicate decoded audio in evaluation set')
        hashes.add(digest);checked.append((row,events(row['events'],len(x)/sr),digest))
    random.Random(seed).shuffle(checked);out=Path(output);out.mkdir(parents=True,exist_ok=False);pub=out/'public';priv=out/'private';pub.mkdir();priv.mkdir();public=[];key=[]
    for row,truth,digest in checked:
        x,sr=decode_media(p.parent/row['wav']);i=secrets.token_hex(8);name=i+'.wav';wavfile.write(pub/name,sr,x.astype('float32'));public.append({'id':i,'wav':name,'duration_s':len(x)/sr});key.append({'id':i,'events':truth,'duration_s':len(x)/sr,'source_id':row['source_id'],'decoded_sha256':digest})
    _write(pub/'manifest.json',public);_write(priv/'answer_key.json',key);return {'clips':len(public),'public':str(pub),'private':str(priv),'warning':'Share public folder only. Source-family independence from training is caller responsibility.'}

def score(key,predictions,tolerance=.05):
    if not math.isfinite(tolerance) or not 0<tolerance<=1:raise ValueError('tolerance must be in (0,1]')
    def index(rows):
        result={}
        for row in rows:
            i=row['id']
            if not isinstance(i,str) or not i or i in result:raise ValueError('invalid or duplicate clip ID')
            result[i]=row
        return result
    k=index(key);p=index(predictions)
    if not k or p.keys()-k.keys():raise ValueError('empty key or unknown prediction ID')
    tp=fp=fn=0;errors=[];details=[]
    for i,r in k.items():
        t=events(r['events'],r.get('duration_s'));o=events(p.get(i,{'events':[]})['events'],r.get('duration_s'));m,n=len(t),len(o);count=0
        if m and n:
            cost=np.full((m+n,m+n),1e6);cost[m:,n:]=0
            # Large unmatched penalty prioritizes valid match count before small timing differences.
            for a,x in enumerate(t):
                cost[a,n+a]=10000
                for c,y in enumerate(o):
                    ds=abs(x['start_s']-y['start_s']);de=abs(x['end_s']-y['end_s'])
                    if x['label']==y['label'] and max(ds,de)<=tolerance+1e-12:cost[a,c]=ds+de
            for c in range(n):cost[m+c,c]=10000
            aa,bb=linear_sum_assignment(cost)
            for a,c in zip(aa,bb):
                if a<m and c<n and cost[a,c]<1e5:count+=1;errors.append(abs(t[a]['start_s']-o[c]['start_s'])*1000)
        tp+=count;fp+=n-count;fn+=m-count;details.append({'id':i,'submitted':i in p,'tp':count,'fp':n-count,'fn':m-count})
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'coverage':len(p)/len(k),'onset_mae_ms':float(np.mean(errors)) if errors else None,'tolerance_s':tolerance,'clips':details}

def predict(public,model,output):
    from nativeear_v4 import load_model
    from ear_v4 import infer
    import torch
    torch.set_num_threads(2);m,meta=load_model(model)
    if meta['kind']!='events':raise ValueError('event model required')
    p=Path(public);rows=[]
    for r in _read(p):
        x,sr=decode_media(p.parent/r['wav']);rows.append({'id':r['id'],'events':infer(x,sr,m,meta)['events']})
    _write(output,rows);return {'clips':len(rows),'predictions':str(output)}

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('prepare');q.add_argument('manifest');q.add_argument('output');q.add_argument('--seed',type=int,default=0)
    q=s.add_parser('predict');q.add_argument('public');q.add_argument('model');q.add_argument('output')
    q=s.add_parser('score');q.add_argument('key');q.add_argument('predictions');q.add_argument('--tolerance',type=float,default=.05);q.add_argument('--out')
    a=p.parse_args()
    if a.cmd=='prepare':r=prepare(a.manifest,a.output,a.seed)
    elif a.cmd=='predict':r=predict(a.public,a.model,a.output)
    else:
        r=score(_read(a.key),_read(a.predictions),a.tolerance)
        if a.out:_write(a.out,r)
    print(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main()
