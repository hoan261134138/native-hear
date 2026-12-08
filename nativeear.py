"""Offline, source-only acoustic analysis. No network or pretrained weights."""
from __future__ import annotations
import argparse, json, math, pathlib, time
import numpy as np
from scipy import signal, optimize
from scipy.io import wavfile


def audio(x, sr):
    if isinstance(sr,(bool,np.bool_)):
        raise ValueError('Sample rate must be a finite positive integer, not bool')
    if isinstance(sr,(int,np.integer)):
        sri=int(sr)
    elif isinstance(sr,(float,np.floating)):
        if not np.isfinite(sr) or not float(sr).is_integer():
            raise ValueError('Sample rate must be a finite positive integer')
        sri=int(sr)
    else:
        raise ValueError('Sample rate must be a finite positive integer')
    if not 8000<=sri<=192000:
        raise ValueError('Expected nonempty finite mono/stereo audio, sample rate 8–192 kHz')
    x=np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError('Complex PCM is unsupported; pass real mono/stereo samples')
    x=np.asarray(x,dtype=np.float64)
    if x.ndim==1: x=x[:,None]
    if x.ndim!=2 or not 1<=x.shape[1]<=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite mono/stereo audio, sample rate 8–192 kHz')
    return x


def db(x): return float(20*np.log10(max(float(x),1e-12)))

def read_wav(path):
    sr,x=wavfile.read(path)
    if x.dtype.kind=='u': x=(x.astype(float)-128)/128
    elif x.dtype.kind=='i': x=x.astype(float)/(-np.iinfo(x.dtype).min)
    return audio(x,sr),sr


def spectrum(x,sr):
    n=min(len(x),max(256,int(sr*.08)))
    f,p=signal.welch(x,fs=sr,nperseg=n,axis=0)
    return f,np.mean(p,axis=1) if p.ndim==2 else p


def analyze(x,sr):
    x=audio(x,sr); rms=np.sqrt(np.mean(x*x,axis=0)); peak=float(np.max(np.abs(x)))
    f,p=spectrum(x,sr); total=float(p.sum()); bass=float(p[(f>=20)&(f<=180)].sum()/max(total,1e-30))
    # 5 ms RMS envelopes for temporal precision; candidates are not semantic labels.
    hop=max(1,int(sr*.005)); n=len(x)//hop
    env=np.sqrt(np.mean(x[:n*hop].reshape(n,hop,-1)**2,axis=(1,2))) if n else np.array([])
    novelty=np.maximum(0,np.diff(env)); events=[]
    if peak>1e-5 and len(novelty):
        median=float(np.median(novelty))
        floor=max(.002,median+5*np.median(np.abs(novelty-median)))
        peaks,_=signal.find_peaks(novelty,prominence=floor,distance=max(1,int(.035*sr/hop)))
        window=max(1,round(.1*sr/hop))
        cumulative=np.r_[0,np.cumsum(env)]
        ends=np.arange(len(novelty))+1
        starts=np.maximum(0,ends-window)
        local_level=(cumulative[ends]-cumulative[starts])/(ends-starts)
        for i in peaks[novelty[peaks]>=np.maximum(floor,.1*local_level[peaks])]:
            events.append({'time_s':round(float((i+1)*hop/sr),6),'attack_strength':float(novelty[i]),'label':'unknown','evidence':'rms_attack'})
    return {'status':'silence' if peak<1e-5 else 'measured','duration_s':len(x)/sr,'sample_rate':sr,'channels':x.shape[1],'peak_dbfs':db(peak),'rms_dbfs':db(np.sqrt(np.mean(x*x))),'bass_fraction':bass,'left_minus_right_db':db(rms[0])-db(rms[1]) if len(rms)==2 else None,'stereo_correlation':float(np.corrcoef(x.T)[0,1]) if len(rms)==2 and np.all(np.std(x,axis=0)>1e-9) else None,'near_full_scale_fraction':float(np.mean(np.abs(x)>=.999)),'events':events,'event_boundary_status':'left_context_unobserved','event_boundary_uncertain':True,'semantic_status':'unknown_without_reference_or_trained_model'}


def locate(mix,ref,sr,threshold=.55):
    """Normalized cross-correlation, multiple known-asset occurrences. No semantic inference."""
    a=audio(mix,sr); b=audio(ref,sr); a=a.mean(1); b=b.mean(1)
    if len(b)>len(a) or len(b)<8:return []
    b=b-b.mean(); bn=np.linalg.norm(b)
    if bn<1e-10:return []
    c=signal.correlate(a,b,mode='valid',method='fft')
    v=np.r_[0,np.cumsum(a*a)]; s=np.r_[0,np.cumsum(a)]; n=len(b)
    norm=np.sqrt(np.maximum(0,v[n:]-v[:-n]-(s[n:]-s[:-n])**2/n))*bn
    score=np.clip(np.divide(c,norm,out=np.zeros_like(c),where=norm>1e-10),-1,1)
    peaks,_=signal.find_peaks(np.r_[-1,score,-1],height=threshold,distance=max(1,int(sr*.045)))
    return [{'start_s':float(i/sr),'similarity':float(score[i]),'evidence':'known_waveform_match'} for i in peaks-1 if 0<=i<len(score)]


def align(expected,observed,tolerance=.08):
    """Global one-to-one assignment; unmatched detections remain explicit."""
    e=np.asarray(expected,float); o=np.asarray(observed,float)
    if tolerance<=0 or not np.isfinite(e).all() or not np.isfinite(o).all():raise ValueError('invalid alignment inputs')
    m,n=len(e),len(o); cost=np.full((m+n,m+n),tolerance*1000+1)
    if m and n: cost[:m,:n]=np.where(abs(e[:,None]-o)<=tolerance,abs(e[:,None]-o),tolerance*1000+1)
    for i in range(m): cost[i,n+i]=tolerance
    for j in range(n): cost[m+j,j]=tolerance
    cost[m:,n:]=0
    ii,jj=optimize.linear_sum_assignment(cost); matches=[]; used_e=set(); used_o=set()
    for i,j in zip(ii,jj):
        if i<m and j<n and abs(e[i]-o[j])<=tolerance:
            matches.append({'expected_s':float(e[i]),'observed_s':float(o[j]),'error_ms':float((o[j]-e[i])*1000)});used_e.add(i);used_o.add(j)
    return {'matched':matches,'missing':[float(v) for i,v in enumerate(e) if i not in used_e],'extra':[float(v) for i,v in enumerate(o) if i not in used_o]}


def features(x,sr):
    """40 features directly derived from acoustic samples; no filenames or prompts."""
    x=audio(x,sr).mean(1)
    if len(x)<16:
        nfft=max(2,2**int(np.ceil(np.log2(max(len(x),2)))))
        f=np.fft.rfftfreq(nfft,d=1.0/sr)
        p=np.abs(np.fft.rfft(x,n=nfft))**2
    else:
        f,p=spectrum(x,sr)
    p=np.maximum(p,0); total=max(p.sum(),1e-30)
    edges=np.geomspace(25,min(sr/2,16000),17)
    bands=[np.log10(max(p[(f>=lo)&(f<hi)].sum()/total,1e-9)) for lo,hi in zip(edges[:-1],edges[1:])]
    env=np.array([np.sqrt(np.mean(v*v)) if len(v) else 0 for v in np.array_split(x,16)])
    env=env/max(env.max(),1e-12); centroid=float((f*p).sum()/total)/(sr/2)
    spread=float(np.sqrt((((f/(sr/2))-centroid)**2*p).sum()/total))
    if len(x)<2:
        zero_crossing=0.0
        rms=max(float(np.sqrt(np.mean(x*x))),1e-12)
    else:
        zero_crossing=float(np.mean(np.abs(np.diff(np.sign(x))))/2)
        rms=max(float(np.sqrt(np.mean(x*x))),1e-12)
    stats=[centroid,spread,float(np.max(p)/total),zero_crossing,float(np.max(np.abs(x))/rms),float(np.mean(env)),float(np.argmax(env)/15),float(np.sum(env[:4])/max(env.sum(),1e-12))]
    out=np.array(bands+env.tolist()+stats,dtype=float)
    if not np.isfinite(out).all():raise ValueError('feature extraction produced nonfinite values')
    return out


def make_example(label,seed,sr=16000):
    """Procedural training fixtures; deliberately NOT real-world sound labels."""
    rng=np.random.default_rng(seed); t=np.arange(int(.5*sr))/sr; onset=rng.uniform(.015,.075); q=np.maximum(t-onset,0); mask=t>=onset
    if label=='thud':x=np.sin(2*np.pi*rng.uniform(45,120)*q)*np.exp(-q*rng.uniform(14,28))*mask
    elif label=='ring':x=(np.sin(2*np.pi*rng.uniform(650,1700)*q)+.35*np.sin(2*np.pi*rng.uniform(1900,3500)*q))*np.exp(-q*rng.uniform(3,9))*mask
    elif label=='whoosh':x=signal.sosfilt(signal.butter(2,[250,3500],btype='bandpass',fs=sr,output='sos'),rng.normal(size=len(t)))*np.exp(-.5*((t-rng.uniform(.22,.30))/.085)**2)
    else:raise ValueError(label)
    return x*rng.uniform(.2,.7)+rng.normal(0,.005,len(x))


def train_local(examples,epochs=250,seed=42):
    """Train a small two-layer neural network from scratch (NumPy, full-batch Adam)."""
    xs,ys=zip(*examples); x=np.asarray(xs,float); labels=sorted(set(ys)); y=np.array([labels.index(v) for v in ys]);
    if len(labels)<2 or x.ndim!=2 or not np.isfinite(x).all():raise ValueError('need finite examples from at least two classes')
    mu=x.mean(0); sd=np.maximum(x.std(0),.05); x=np.clip((x-mu)/sd,-8,8); rng=np.random.default_rng(seed)
    w=[rng.normal(0,.2,(x.shape[1],32)),np.zeros(32),rng.normal(0,.2,(32,len(labels))),np.zeros(len(labels))]; m=[np.zeros_like(v) for v in w];v=[np.zeros_like(a) for a in w]
    target=np.eye(len(labels))[y]
    for k in range(1,epochs+1):
        h=np.tanh(x@w[0]+w[1]); z=h@w[2]+w[3]; p=np.exp(z-z.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); d=(p-target)/len(x); dh=(d@w[2].T)*(1-h*h)
        grads=[x.T@dh,dh.sum(0),h.T@d,d.sum(0)]
        for i,g in enumerate(grads):
            m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;w[i]-=.012*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
    return {'labels':labels,'mean':mu.tolist(),'scale':sd.tolist(),'weights':[a.tolist() for a in w],'training_examples':len(x),'domain':'caller_supplied_training_examples','ood_radius':float(np.quantile(np.sqrt(np.mean(x*x,axis=1)),.99)*1.6)}


def classify(f,model):
    if model is None:return {'label':'unknown','reason':'untrained'}
    x=(np.asarray(f)-model['mean'])/model['scale']; w=[np.array(v) for v in model['weights']]; z=np.tanh(np.clip(x,-8,8)@w[0]+w[1])@w[2]+w[3]; p=np.exp(z-z.max());p/=p.sum();i=int(p.argmax()); score=float(p[i]);ood=float(np.sqrt(np.mean(x*x)))>model['ood_radius']
    return {'label':model['labels'][i] if score>=.8 and not ood else 'unknown','model_score':score,'calibrated':False,'ood_heuristic':ood,'domain':model['domain']}


def pitch_direction(x,sr):
    # Autocorrelation on voiced/tonal windows; abstain for broadband/ambiguous audio.
    y=audio(x,sr).mean(1); n=int(.08*sr); hop=int(.04*sr); values=[]
    for i in range(0,len(y)-n+1,hop):
        a=y[i:i+n]; a=a-a.mean()
        if np.sqrt(np.mean(a*a))<.005:continue
        c=signal.correlate(a,a,method='fft')[n-1:]; lo=max(1,int(sr/1200)); hi=min(len(c)-1,int(sr/55))
        peaks,_=signal.find_peaks(c[lo:hi]); peaks=peaks+lo
        if not len(peaks):continue
        best=peaks[np.argmax(c[peaks])]; valid=peaks[c[peaks]>.88*c[best]]; k=int(valid[0])
        if c[k]/max(c[0],1e-12)>.55:values.append((i/sr,sr/k))
    if len(values)<4:return {'direction':'unknown','reason':'insufficient tonal evidence'}
    a=np.asarray(values); slope=float(np.polyfit(a[:,0],np.log2(a[:,1]),1)[0]); change=slope*(a[-1,0]-a[0,0]);
    return {'direction':'rising' if change>.12 else 'falling' if change<-.12 else 'approximately_stable','estimated_octave_change':change,'tonal_windows':len(values)}


def beat_candidates(x,sr):
    y=audio(x,sr); hop=int(.01*sr); n=len(y)//hop
    if n<200:return {'bpm_candidate':None,'reason':'too short'}
    env=np.sqrt(np.mean(y[:n*hop].reshape(n,hop,-1)**2,axis=(1,2))); d=np.maximum(0,np.diff(np.r_[0,env])); d-=d.mean()
    c=signal.correlate(d,d,method='fft')[n-1:]; lo=int(60/210*sr/hop);hi=min(n-1,int(60/55*sr/hop)); peaks,_=signal.find_peaks(c[lo:hi+1]); peaks+=lo
    if not len(peaks) or c[0]<1e-12:return {'bpm_candidate':None,'reason':'no periodic evidence'}
    best=peaks[np.argmax(c[peaks])]; strength=float(c[best]/c[0]);
    return {'bpm_candidate':float(60*sr/(best*hop)) if strength>.12 else None,'periodicity':strength,'warning':'periodic attack candidate, not verified musical beat grid'}


def audit_timeline(x,sr,handoff,references,tolerance=.08):
    # Compare only events with an actual reference; missing files are not missing audio.
    groups={}
    for e in handoff.get('events_timeline',[]):groups.setdefault(e['sfx_asset_key'],[]).append(float(e['target_contact_time_sec']))
    results={}
    for key,expected in groups.items():
        if key not in references:results[key]={'status':'reference_unavailable','expected':expected};continue
        offset=float(handoff.get('asset_manifest',{}).get(key,{}).get('peak_transient_offset_sec',0)); hits=locate(x,references[key],sr)
        observed=[h['start_s']+offset for h in hits]; results[key]={'status':'reference_match_candidates','detections':hits,**align(expected,observed,tolerance)}
    return {'assets':results,'warning':'Expected times are not visual evidence; transformed or masked references can be missed.'}


def inspect_file(path,reference_dir=None,model_path=None):
    x,sr=read_wav(path); report=analyze(x,sr); report['pitch']=pitch_direction(x,sr); report['beat']=beat_candidates(x,sr); report['references']={}
    if reference_dir:
        for p in sorted(pathlib.Path(reference_dir).glob('*.wav')):
            r,rs=read_wav(p)
            if rs!=sr:
                g=math.gcd(rs,sr);r=signal.resample_poly(r,sr//g,rs//g,axis=0)
            report['references'][p.stem]=locate(x,r,sr)
    if model_path:
        model=json.loads(pathlib.Path(model_path).read_text()); report['clip_classification']=classify(features(x,sr),model)
    return report


def train_folder(folder,out):
    examples=[]
    for p in sorted(pathlib.Path(folder).glob('*/*.wav')):
        x,sr=read_wav(p);examples.append((features(x,sr),p.parent.name))
    if len(examples)<6:raise ValueError('provide at least six labeled WAVs in class subdirectories')
    model=train_local(examples);pathlib.Path(out).write_text(json.dumps(model));return {'examples':len(examples),'labels':model['labels'],'output':str(out)}


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('analyze');a.add_argument('wav');a.add_argument('--refs');a.add_argument('--model');a.add_argument('--out')
    t=sub.add_parser('train');t.add_argument('folder');t.add_argument('out')
    args=p.parse_args();r=inspect_file(args.wav,args.refs,args.model) if args.command=='analyze' else train_folder(args.folder,args.out)
    s=json.dumps(r,indent=2,allow_nan=False)
    if args.command=='analyze' and args.out:pathlib.Path(args.out).write_text(s)
    print(s)

if __name__=='__main__':main()
