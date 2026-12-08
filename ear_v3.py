"""Source-only acoustic retrieval, dataset synthesis and masked local representation learning.
No pretrained weights, network access or general semantic claims.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import signal, ndimage
from nativeear import audio
from temporalnet import frame_features


def stretch(x,sr,rate):
    """Independent duration transform via phase vocoder. Not a CapCut emulator."""
    x=audio(x,sr)
    if not .5<=rate<=2:raise ValueError('rate must be in [0.5, 2]')
    if rate==1:return x.copy()
    if len(x)<32: return signal.resample(x,max(1,round(len(x)/rate)),axis=0) # too short for meaningful phase tracking
    n=min(1024,max(32,2**int(np.floor(np.log2(len(x))))));hop=n//4;length=max(1,round(len(x)/rate));out=[]
    for ch in x.T:
        _,_,z=signal.stft(ch,nperseg=n,noverlap=n-hop,boundary='zeros',padded=True)
        steps=np.arange(0,z.shape[1]-1,rate);delta=2*np.pi*hop*np.arange(z.shape[0])/n;phase=np.angle(z[:,0]);y=np.empty((z.shape[0],len(steps)),complex)
        for j,s in enumerate(steps):
            i=int(s);a=s-i;mag=(1-a)*abs(z[:,i])+a*abs(z[:,i+1]);y[:,j]=mag*np.exp(1j*phase)
            d=np.angle(z[:,i+1])-np.angle(z[:,i])-delta;phase+=delta+(d+np.pi)%(2*np.pi)-np.pi
        _,v=signal.istft(y,nperseg=n,noverlap=n-hop,boundary=True);out.append(np.pad(v[:length],(0,max(0,length-len(v)))))
    return np.column_stack(out)


def pitch_shift(x,sr,semitones):
    factor=2**(semitones/12)
    if not .5<=factor<=2:raise ValueError('pitch shift exceeds one octave')
    a=audio(x,sr);return signal.resample(stretch(a,sr,1/factor),len(a),axis=0)


def _peaks(x,sr):
    a=audio(x,sr)
    if sr!=16000:
        g=math.gcd(sr,16000);a=signal.resample_poly(a,16000//g,sr//g,axis=0)
    if len(a)<512:a=np.pad(a,((0,512-len(a)),(0,0)))
    f,t,z=signal.stft(a.T,fs=16000,nperseg=512,noverlap=352,axis=-1,boundary='zeros',padded=True)
    mag=np.sqrt(np.mean(abs(z)**2,axis=0)); local=mag==ndimage.maximum_filter(mag,size=(5,3)); local&=(f[:,None]>=120)&(f[:,None]<=7600)&(mag>=np.max(mag,axis=0,keepdims=True)*.16)&(mag>max(mag.max()*.012,1e-7))
    # Keep at most 6 prominent independent peaks in each 10ms frame.
    result=[]
    for j in range(len(t)):
        idx=np.flatnonzero(local[:,j]);idx=idx[np.argsort(mag[idx,j])[-6:]]
        result.extend((j,int(i)) for i in idx)
    return result,len(t)


def _landmarks(peaks):
    # Relative frequency bins and time separation; quantization accommodates moderate EQ/noise.
    out={}; p=sorted(peaks)
    for k,(t,f) in enumerate(p):
        for u,g in p[k+1:]:
            d=u-t
            if d>30:break
            if d<3:continue
            key=(round(f/2),round(g/2),round(d/2));out.setdefault(key,set()).add(t)
    return out


def fingerprint_search(x,sr,references,rates=(.85,1.,1.15),pitch_steps=(0,),max_results=30):
    """Landmark hash voting: candidate retrieval, not semantic certainty or sample-accurate proof."""
    a=audio(x,sr)
    if len(a)/sr>20 or len(references)>20 or len(rates)*len(pitch_steps)>25 or not 1<=max_results<=100:raise ValueError('fingerprint search bounds exceeded')
    if np.max(abs(a))<1e-6:return []
    qp,_=_peaks(a,sr);q=_landmarks(qp);hits=[]
    for label,ref in references.items():
        r=audio(ref,sr)
        if len(r)/sr>10:raise ValueError('fingerprint references must be <=10s')
        for rate in rates:
            for pitch in pitch_steps:
                b=stretch(r,sr,rate);b=pitch_shift(b,sr,pitch) if pitch else b
                if len(b)>len(a):continue
                rp,frames=_peaks(b,sr);h=_landmarks(rp); votes={}
                for key,ts in h.items():
                    # Same landmark hash; tolerate a quantized time bin neighbor.
                    f,g,d=key
                    qs=set().union(*(q.get((f,g,d+k),set()) for k in (-1,0,1)))
                    if len(qs)>100 or len(ts)>100:continue # repeated, non-discriminating landmarks
                    for t in ts:
                        for u in qs:
                            offset=u-t
                            if offset>=-2 and offset*.01+len(b)/sr<=len(a)/sr+.03:votes.setdefault(offset,set()).add((key,t))
                if not votes:continue
                counts={k:len(set().union(*(votes.get(k+i,set()) for i in (-1,0,1)))) for k in votes};den=sum(len(v) for v in h.values())
                for k in sorted(counts,key=counts.get,reverse=True)[:8]:
                    c=counts[k];coverage=c/max(1,den)
                    if c<5 or coverage<.09:continue
                    if any(v['asset']==label and v['rate']==rate and v['pitch_semitones']==pitch and abs(v['start_s']-max(0,k*.01))<.06 for v in hits):continue
                    hits.append({'asset':label,'start_s':max(0,k*.01),'rate':float(rate),'pitch_semitones':float(pitch),'votes':c,'coverage':min(1.,coverage),'evidence':'spectral_landmark_candidate','resolution_s':.01})
    hits.sort(key=lambda h:(h['coverage'],h['votes']),reverse=True); unique=[]
    for h in hits:
        if not any(v['asset']==h['asset'] and abs(v['start_s']-h['start_s'])<.06 for v in unique):unique.append(h)
        if len(unique)>=max_results:break
    return unique


def check_disjoint(train_ids,test_ids):
    shared=set(train_ids)&set(test_ids)
    if shared:raise ValueError('source family leakage: '+','.join(sorted(shared)))


def synthesize(sources,sr,duration_s=4,seed=0,background=None):
    """One event per label, randomized transforms and stereo pan; precise insertion labels.
    Sources map class -> list of (source_family_id, waveform). Caller owns split policy.
    """
    if not 0<duration_s<=30 or not sources or len(sources)>24:raise ValueError('invalid dataset configuration')
    rng=np.random.default_rng(seed);n=round(sr*duration_s);mix=rng.normal(0,.001,(n,2));events=[]
    if background is not None:
        b=audio(background,sr);b=np.tile(b,(math.ceil(n/len(b)),1))[:n];mix+=b*(.03/max(np.sqrt(np.mean(b*b)),1e-7))
    for lab,items in sorted(sources.items()):
        if not items:raise ValueError('empty source class')
        sid,x=items[rng.integers(len(items))];r=float(rng.choice([.85,1.,1.15]));pitch=float(rng.choice([-2,0,2]));b=pitch_shift(stretch(x,sr,r),sr,pitch);b=b[:n]
        b=signal.sosfilt(signal.butter(2,rng.uniform(100,500),'highpass',fs=sr,output='sos'),b,axis=0);b=b.mean(1);b*=float(rng.uniform(.025,.12))/max(np.sqrt(np.mean(b*b)),1e-7)
        pan=rng.uniform(0,np.pi/2);s=int(rng.integers(0,n-len(b)+1));mix[s:s+len(b)]+=b[:,None]*np.array([np.cos(pan),np.sin(pan)]);events.append({'label':lab,'source_id':str(sid),'start_s':s/sr,'end_s':(s+len(b))/sr,'rate':r,'pitch_semitones':pitch})
    mix*=min(1.,.98/max(np.max(abs(mix)),1e-10));return mix,sorted(events,key=lambda v:v['start_s'])


def _features(x,sr):
    return frame_features(x,sr)[1]


def train_encoder(clips,epochs=40,seed=0,hidden=32):
    """Small denoising encoder trained on local audio features with masked reconstruction.
    Not a foundation model. Training loss is not evidence of semantic generalization.
    """
    if not clips or not 1<=epochs<=500 or not 4<=hidden<=128:raise ValueError('invalid training options')
    x=np.vstack([_features(a,sr) for a,sr in clips]);rng=np.random.default_rng(seed)
    if len(x)>50000:x=x[rng.choice(len(x),50000,replace=False)]
    mu=x.mean(0);sd=np.maximum(x.std(0),.2);z=np.clip((x-mu)/sd,-5,5);d=z.shape[1];w=rng.normal(0,.08,(d,hidden));v=rng.normal(0,.08,(hidden,d));b=np.zeros(hidden);c=np.zeros(d);history=[]
    # Fixed evaluation mask for comparable training reconstruction curve.
    mask=rng.random(z.shape)<.3;fixed=z.copy();fixed[mask]=0
    for ep in range(epochs):
        for ix in np.array_split(rng.permutation(len(z)),max(1,math.ceil(len(z)/256))):
            a=z[ix];m=rng.random(a.shape)<.3;corrupt=a.copy();corrupt[m]=0;h=np.tanh(corrupt@w+b);pred=h@v+c;error=(pred-a)*(m+.1);g=2*error/error.size;dh=(g@v.T)*(1-h*h);dv=h.T@g;dc=g.sum(0);dw=corrupt.T@dh;db=dh.sum(0);v-=.08*dv;c-=.08*dc;w-=.08*dw;b-=.08*db
        history.append(float(np.mean(((np.tanh(fixed@w+b)@v+c-z)[mask])**2)))
    return {'version':1,'hidden':hidden,'mean':mu.tolist(),'scale':sd.tolist(),'encoder':w.tolist(),'bias':b.tolist(),'decoder':v.tolist(),'decoder_bias':c.tolist(),'loss_history':history,'training_frames':len(x),'status':'locally_trained_masked_reconstruction'}


def embed(x,sr,model):
    if model is None:raise ValueError('encoder has not been trained')
    z=np.clip((_features(x,sr)-model['mean'])/model['scale'],-5,5);return np.tanh(z@np.asarray(model['encoder'])+model['bias'])


def quality(x,sr):
    """Approximate perceptual proxies; not BS.1770 certified, not subjective judgment."""
    a=audio(x,sr);peak=float(np.max(abs(a)));rms=float(np.sqrt(np.mean(a*a)))
    # Broad mid/high emphasis and low cutoff; explicitly not standardized K weighting.
    y=signal.sosfilt(signal.butter(2,60,'highpass',fs=sr,output='sos'),a,axis=0); high=signal.sosfilt(signal.butter(1,1500,'highpass',fs=sr,output='sos'),y,axis=0);y=y+.5*high;wr=float(np.sqrt(np.mean(y*y)))
    return {'weighted_rms_db':20*math.log10(wr) if wr>1e-12 else None,'crest_db':20*math.log10(peak/rms) if rms>1e-12 else None,'near_clip_fraction':float(np.mean(abs(a)>=.999)),'warning':'Approximate weighted energy and crest proxies, not validated loudness or subjective quality.'}
