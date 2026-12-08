"""CPU training utilities: balanced batches, hard acoustic negatives, independent augmentation.
Uses the v8 architecture unchanged, so resulting models retain the v8 NPZ format.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy import special
from recognition_v8 import ClipNet,logits,supervised_contrast

def balanced_batches(labels,seed=0,classes_per_batch=4):
    """Two examples per class; all inputs covered, minority classes oversampled.
    Singleton classes contribute two independent augmented views of one recording.
    """
    if not 1<=classes_per_batch<=16 or not len(labels):raise ValueError('invalid batch configuration')
    r=np.random.default_rng(seed);labels=np.asarray(labels);groups=[np.flatnonzero(labels==k) for k in np.unique(labels)];rounds=max(math.ceil(len(g)/2) for g in groups)
    queues=[]
    for g in groups:
        q=r.permutation(g).tolist()
        while len(q)<2*rounds:q.extend(r.permutation(g).tolist())
        queues.append(q[:2*rounds])
    for k in range(rounds):
        order=r.permutation(len(groups))
        for start in range(0,len(order),classes_per_batch):
            yield [i for c in order[start:start+classes_per_batch] for i in queues[c][2*k:2*k+2]]

def hard_triplet(z,y,margin=.2):
    if z.ndim!=2 or len(z)!=len(y) or margin<=0:raise ValueError('invalid embeddings')
    # Use normalized cosine distance; finite masked extrema even for one-class batches.
    z=F.normalize(z,dim=-1);d=1-z@z.T;eye=torch.eye(len(z),dtype=torch.bool,device=z.device)
    pos=(y[:,None]==y[None,:])&~eye;neg=y[:,None]!=y[None,:];valid=pos.any(1)&neg.any(1)
    if not valid.any():return z.sum()*0
    far=d.masked_fill(~pos,-1e3).amax(1);near=d.masked_fill(~neg,1e3).amin(1)
    return F.relu(far[valid]-near[valid]+margin).mean()

def augment_independent(x,g):
    a=x.clone()
    for v in a:
        f=int(torch.randint(0,min(7,v.shape[-2])+1,(1,),generator=g));t=int(torch.randint(0,min(12,max(0,v.shape[-1]//4))+1,(1,),generator=g))
        if f:
            j=int(torch.randint(0,v.shape[-2]-f+1,(1,),generator=g));v[:,j:j+f,:]=0
        if t:
            j=int(torch.randint(0,v.shape[-1]-t+1,(1,),generator=g));v[:,:,j:j+t]=0
    return a+torch.randn(a.shape,generator=g)*.015

def fit_clips_hard(train,labels,validation,val_labels,epochs=25,seed=12):
    if len(train)!=len(labels) or len(validation)!=len(val_labels) or not 1<=epochs<=200 or len(train)<4 or len(validation)<2 or any(x is None for x in train+validation):raise ValueError('invalid training data')
    names=sorted(set(labels));index={s:i for i,s in enumerate(names)}
    if len(names)<2 or not set(val_labels)<=set(names):raise ValueError('invalid classes')
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);m=ClipNet(len(names));opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    y=torch.tensor([index[s] for s in labels]);vy=np.array([index[s] for s in val_labels]);groups={}
    for i,x in enumerate(train):groups.setdefault(x.shape[-1],[]).append(i)
    hist=[];state=None;best=None
    for ep in range(epochs):
        m.train();losses=[];hard=[]
        for gi,group in enumerate(groups.values()):
            for batch_ids in balanced_batches(y[group].numpy(),seed+ep*1009+gi):
                ids=[group[i] for i in batch_ids];batch=torch.stack([train[i] for i in ids]);target=y[ids];a=augment_independent(batch,g);l=torch.full((len(batch),),batch.shape[-1]);p,z,_=m(a,l)
                trip=hard_triplet(z,target);loss=F.cross_entropy(p,target,label_smoothing=.05)+.12*supervised_contrast(z,target)+.15*trip;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()));hard.append(float(trip.detach()))
        vp=logits(m,validation);acc=float((vp.argmax(1)==vy).mean());nll=float(np.mean(special.logsumexp(vp,axis=1)-vp[np.arange(len(vy)),vy]));key=(acc,-nll)
        hist.append(dict(epoch=ep+1,loss=float(np.mean(losses)),hard_negative_loss=float(np.mean(hard)),validation_accuracy=acc,validation_nll=nll))
        if best is None or key>best:best=key;state={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(state);m.eval();return m,names,hist
