"""Source-only multi-view recognition: kernels, exemplar memory, calibrated fusion.
Training, selection, calibration and evaluation are separate stages.
"""
import math
import numpy as np
from scipy import spatial,special,optimize
from acoustic_v7 import fit as kernel_fit,scores as kernel_scores

def memory_fit(X,y):
    X=np.asarray(X,float);y=np.asarray(y,str)
    if X.ndim!=2 or len(X)!=len(y) or len(X)<2 or not np.isfinite(X).all():raise ValueError('invalid exemplars')
    labels=np.unique(y);mu=X.mean(0);sd=np.maximum(X.std(0),.05);z=np.clip((X-mu)/sd,-6,6)
    return dict(mean=mu,sd=sd,z=z,labels=labels,ids=np.searchsorted(labels,y))

def memory_scores(m,X):
    z=np.clip((np.atleast_2d(X)-m['mean'])/m['sd'],-6,6)
    d=spatial.distance.cdist(z,m['z'],'sqeuclidean')/z.shape[1]
    # Class-balanced top-three exemplars; multiple modes per class retained.
    return np.column_stack([-np.sort(d[:,m['ids']==i],axis=1)[:,:3].mean(1) for i in range(len(m['labels']))])

def normalized(s):
    s=np.asarray(s,float);c=s-s.mean(1,keepdims=True)
    return c/np.maximum(np.sqrt(np.mean(c*c,axis=1,keepdims=True)),1e-8)

def fuse(parts,weights):
    if len(parts)!=len(weights) or not np.isclose(sum(weights),1) or min(weights)<0:raise ValueError('invalid fusion weights')
    return sum(w*normalized(s) for w,s in zip(weights,parts))

def fit_models(X,A,y,V,B,vy):
    labels=np.unique(y);ix=np.searchsorted(labels,vy)
    if not set(vy)<=set(labels):raise ValueError('unseen validation label')
    models=[kernel_fit(X,y,.1,.3),kernel_fit(A,y,.1,.3),memory_fit(A,y)]
    parts=[kernel_scores(models[0],V),kernel_scores(models[1],B),memory_scores(models[2],B)]
    # Predefined finite grid, including each single-model baseline. No test access.
    grid=[(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)]
    def quality(w):
        l=fuse(parts,w);return (float((l.argmax(1)==ix).mean()),-float(np.mean(special.logsumexp(l,axis=1)-l[np.arange(len(ix)),ix])))
    weights=max(grid,key=quality);l=fuse(parts,weights)
    def loss(t):
        a=l/np.exp(t);return float(np.mean(special.logsumexp(a,axis=1)-a[np.arange(len(ix)),ix]))
    temp=float(np.exp(optimize.minimize_scalar(loss,bounds=(-3,3),method='bounded').x))
    return models,np.asarray(weights),temp,quality(weights)[0]

def predict_prob(models,weights,temp,X,A):
    parts=[kernel_scores(models[0],X),kernel_scores(models[1],A),memory_scores(models[2],A)]
    return special.softmax(fuse(parts,weights)/temp,axis=1),parts

def conformal(p,y,alpha=.1):
    p=np.asarray(p,float);y=np.asarray(y,int)
    if p.ndim!=2 or not len(y) or len(p)!=len(y) or not 0<alpha<1 or np.any((y<0)|(y>=p.shape[1])) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.allclose(p.sum(1),1):raise ValueError('invalid calibration data')
    k=math.ceil((len(y)+1)*(1-alpha));s=1-p[np.arange(len(y)),y]
    return float(np.sort(s)[k-1]) if k<=len(y) else 1.

def distance(m,A):
    z=np.clip((np.atleast_2d(A)-m['mean'])/m['sd'],-6,6)
    return spatial.distance.cdist(z,m['z'],'sqeuclidean').min(1)/z.shape[1]
