"""Batch E: explicit known/unknown evidence gate; no automatic fitting."""
import math
import numpy as np
from scipy.stats import beta

def evidence(prob,distance):
    p=np.asarray(prob,float);d=np.asarray(distance,float)
    if p.ndim!=2 or p.shape[1]<2 or d.shape!=(len(p),) or not np.isfinite(p).all() or not np.isfinite(d).all() or np.any(p<0) or not np.allclose(p.sum(1),1) or np.any(d<0):raise ValueError('invalid probabilities or distances')
    s=np.sort(p,axis=1);return np.column_stack([s[:,-1],s[:,-1]-s[:,-2],d])

def apply_gate(p,d,gate):
    e=evidence(p,d);v=np.asarray([gate['min_probability'],gate['min_margin'],gate['max_distance']],float)
    if not np.isfinite(v).all() or not 0<=v[0]<=1 or not 0<=v[1]<=1 or v[2]<0:raise ValueError('invalid gate')
    return (e[:,0]>=v[0])&(e[:,1]>=v[1])&(e[:,2]<=v[2])

def upper_rate(k,n,confidence=.95):
    if not 0<=k<=n or n<1 or not 0<confidence<1:raise ValueError('invalid count')
    return 1. if k==n else float(beta.ppf(confidence,k+1,n-k))

def select_gate(known_p,known_d,known_y,unknown_p,unknown_d,target=.05):
    """Select on development only. Evaluate on separate known and unseen-category test data.
    Empirical target is not a statistical guarantee; selection itself uses these samples.
    """
    k=evidence(known_p,known_d);u=evidence(unknown_p,unknown_d);y=np.asarray(known_y,int)
    if not len(k) or not len(u) or k.shape[0]!=len(y) or np.any((y<0)|(y>=np.asarray(known_p).shape[1])) or not 0<=target<1:raise ValueError('invalid development split')
    if np.asarray(known_p).shape[1]!=np.asarray(unknown_p).shape[1]:raise ValueError('different classifier dimensions')
    right=np.asarray(known_p).argmax(1)==y;best=None
    for p in (0.,.3,.5,.7,.85,.95,1.):
        for m in (0.,.05,.15,.3,.5,1.):
            for d in np.unique(np.r_[0,np.quantile(k[:,2],[.25,.5,.75,.9,1])]):
                g={'min_probability':p,'min_margin':m,'max_distance':float(d)};a=apply_gate(known_p,known_d,g);b=apply_gate(unknown_p,unknown_d,g)
                if b.mean()>target:continue
                key=(int((a&right).sum()),-int((a&~right).sum()),-int(b.sum()))
                if best is None or key>best[0]:best=(key,g)
    if best is None:return {'status':'no_feasible_gate','gate':None,'warning':'Abstain until independent development data support a gate.'}
    return {'status':'development_selected','gate':best[1],'development':evaluate_gate(known_p,known_d,y,unknown_p,unknown_d,best[1]),'warning':'Development result is optimistically selected; independent validation required.'}

def evaluate_gate(known_p,known_d,known_y,unknown_p,unknown_d,gate):
    a=apply_gate(known_p,known_d,gate);b=apply_gate(unknown_p,unknown_d,gate);y=np.asarray(known_y,int)
    if not len(a) or not len(b) or y.shape!=a.shape or np.any((y<0)|(y>=np.asarray(known_p).shape[1])):raise ValueError('known and unknown evaluation data required')
    correct=np.asarray(known_p).argmax(1)==y
    return {'known_count':len(a),'unknown_count':len(b),'known_coverage':float(a.mean()),'accepted_known_accuracy':float(correct[a].mean()) if a.any() else None,'unknown_false_accepts':int(b.sum()),'unknown_false_accept_rate':float(b.mean()),'unknown_false_accept_upper_95':upper_rate(int(b.sum()),len(b)),'warning':'Upper bound assumes independent held-out unknown samples and a frozen gate.'}
