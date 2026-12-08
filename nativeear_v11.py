"""Read-only music/perception/separation analysis; explicit local CLI stem export only."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from math import gcd
import numpy as np
from scipy import signal,ndimage
from scipy.io import wavfile
from nativeear import audio
from nativeear_v5 import decode_media
from advanced import spectral_attacks
from music_v11 import track_rhythm
from perception_v11 import loudness,spatial,impact_profile,masking_estimate


def load_separator(path):
    import torch
    from ear_v4 import Separator
    p=Path(path)
    if p.stat().st_size>16*1024*1024:raise ValueError('separator archive exceeds 16 MiB')
    with ZipFile(p) as z:
        if sum(i.file_size for i in z.infolist())>16*1024*1024:raise ValueError('expanded separator exceeds 16 MiB')
    with np.load(p,allow_pickle=False) as a:
        meta=json.loads(str(a['metadata']));n=meta.get('sources')
        if meta.get('format')!='nativeear-separator-v11' or meta.get('origin')!='local' or type(n)is not int or not 2<=n<=8:raise ValueError('explicit local separator artifact required')
        m=Separator(n);state={}
        for k,v in m.state_dict().items():
            q=a['state_'+k]
            if q.shape!=tuple(v.shape) or q.dtype.kind!='f' or not np.isfinite(q).all():raise ValueError('invalid separator tensor '+k)
            state[k]=torch.from_numpy(q).to(v.dtype)
        m.load_state_dict(state);m.eval()
    return m

def shared_hpss(x,sr):
    a=audio(x,sr)
    if len(a)<4:return np.stack([a*.5,a*.5])
    n=min(len(a),max(16,round(sr*.04)));hop=max(1,n//4)
    _,_,z=signal.stft(a.T,fs=sr,nperseg=n,noverlap=n-hop,axis=-1)
    mag=np.sqrt(np.mean(abs(z)**2,axis=0));h=ndimage.median_filter(mag,size=(1,17));p=ndimage.median_filter(mag,size=(17,1));den=h*h+p*p;mask=np.divide(h*h,den,out=np.full_like(den,.5),where=den>1e-20)
    _,v=signal.istft(z*mask[None],fs=sr,nperseg=n,noverlap=n-hop,time_axis=-1,freq_axis=-2)
    harmonic=v[:,:len(a)].T;return np.stack([harmonic,a-harmonic])

def preserve_unassigned_residual(source_stems,mixture,tolerance=1e-12):
    """Keep model/reconstruction remainder separate from source hypotheses."""
    stems=np.asarray(source_stems,dtype=np.float64)
    original=np.asarray(mixture,dtype=np.float64)
    if stems.ndim!=3 or not len(stems) or original.ndim!=2 or stems.shape[1:]!=original.shape:
        raise ValueError('source stems and mixture must share samples and channels')
    if not np.isfinite(stems).all() or not np.isfinite(original).all():
        raise ValueError('separation samples must be finite')
    if type(tolerance) not in (int,float) or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('residual tolerance must be finite and nonnegative')
    residual=original-stems.sum(0)
    labels=[f'unlabeled_source_{i+1}' for i in range(len(stems))]
    if np.max(np.abs(residual))>tolerance:
        stems=np.concatenate((stems,residual[None,...]),axis=0)
        labels.append('unassigned_native_residual')
        method='caller_supplied_local_neural_masks_with_unassigned_native_residual'
    else:
        method='caller_supplied_local_neural_masks'
    return stems,labels,method

def separate_array(x,sr,model=None):
    a=audio(x,sr)
    if len(a)>20*sr:raise ValueError('maximum separation duration 20 seconds')
    if model is None:return shared_hpss(a,sr),['harmonic_candidate','percussive_candidate'],'shared_harmonic_percussive_masks'
    import torch
    from scene_v10 import shared_masks
    g=gcd(int(sr),16000);y=signal.resample_poly(a,16000//g,sr//g,axis=0) if sr!=16000 else a
    with torch.inference_mode():s=shared_masks(torch.tensor(y.T,dtype=torch.float32),model).numpy().transpose(0,2,1)
    if sr!=16000:s=signal.resample_poly(s,sr//g,16000//g,axis=1)
    if s.shape[1]<len(a):s=np.pad(s,((0,0),(0,len(a)-s.shape[1]),(0,0)))
    # Keep out-of-model-band content and resampling error unassigned rather
    # than copying it into every semantic source candidate.
    s,labels,method=preserve_unassigned_residual(s[:,:len(a)],a)
    if not np.isfinite(s).all():raise ValueError('separation produced nonfinite samples')
    return s,labels,method

def partition_source_candidates(stems,labels):
    """Keep the additive residual measurable but outside source-candidate lists."""
    values=np.asarray(stems)
    if values.ndim!=3 or len(values)!=len(labels) or not np.isfinite(values).all():
        raise ValueError('stems and labels must describe finite source-first audio')
    if len(set(labels))!=len(labels):
        raise ValueError('stem labels must be unique')
    residuals=[i for i,label in enumerate(labels) if label=='unassigned_native_residual']
    if len(residuals)>1:raise ValueError('at most one unassigned residual is supported')
    residual=values[residuals[0]] if residuals else None
    sources=[(label,values[i]) for i,label in enumerate(labels) if i not in residuals]
    return sources,residual

def separation_file(media,model_path=None,output_dir=None):
    x,sr=decode_media(media,max_seconds=20);m=load_separator(model_path) if model_path else None;s,labels,method=separate_array(x,sr,m)
    candidates,residual=partition_source_candidates(s,labels)
    report={'method':method,'duration_s':len(x)/sr,'sample_rate':sr,'channels':x.shape[1],'reconstruction_max_error':float(np.max(abs(s.sum(0)-x))),'sources':[],'unassigned_residual':None,'semantic_training_verified':False,'warning':'Source candidates only. Reconstruction does not establish correct separation; no semantic source labels inferred.'}
    for i,(label,v) in enumerate(candidates):
        peaks=spectral_attacks(v,sr)['candidates_s'] if len(v)>=16 and np.max(abs(v))>1e-7 else []
        report['sources'].append({'index':i+1,'label':label,'rms':float(np.sqrt(np.mean(v*v))),'attack_candidates_s':peaks})
    if residual is not None:
        report['unassigned_residual']={'label':'unassigned_native_residual','rms':float(np.sqrt(np.mean(residual*residual))),'source_evidence':False}
    if output_dir is not None:
        # Never overwrite existing output directory or original media. Float WAV avoids silent clipping.
        dest=Path(output_dir);dest.mkdir(parents=False,exist_ok=False)
        for row,(_,v) in zip(report['sources'],candidates):
            path=dest/f"source_{row['index']:02}.wav";wavfile.write(path,sr,v.astype(np.float32));row['output_file']=str(path)
        if residual is not None:
            path=dest/'unassigned_residual.wav'
            wavfile.write(path,sr,residual.astype(np.float32))
            report['unassigned_residual']['output_file']=str(path)
        (dest/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report

def music_file(media):
    x,sr=decode_media(media,max_seconds=20);return track_rhythm(x,sr)
def perception_file(media,background=None):
    x,sr=decode_media(media,max_seconds=20);r={'duration_s':len(x)/sr,'loudness':loudness(x,sr),'spatial':spatial(x,sr),'impact':impact_profile(x,sr)}
    if background is not None:
        b,br=decode_media(background,max_seconds=20)
        if sr!=br:raise ValueError('stems must have identical sample rates and independently aligned origins')
        r['masking']=masking_estimate(x,b,sr)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('music','perception','separate'):
        a=sub.add_parser(name);a.add_argument('media')
        if name=='perception':a.add_argument('--background')
        if name=='separate':a.add_argument('--model');a.add_argument('--output-dir')
    a=p.parse_args();r=music_file(a.media) if a.cmd=='music' else perception_file(a.media,a.background) if a.cmd=='perception' else separation_file(a.media,a.model,a.output_dir);print(json.dumps(r,allow_nan=False,indent=2))
if __name__=='__main__':main()
