"""Optional audio/text alignment architecture, source only.
No semantic claims without independently verified fitted artifacts. No downloads.
"""
import torch
from torch import nn
from torch.nn import functional as F
from token_v10 import AcousticTokenizer

class AudioTextEncoder(nn.Module):
    def __init__(self,vocab_size,dim=48,bands=32):
        super().__init__()
        if type(vocab_size)is not int or not 2<=vocab_size<=32768:raise ValueError('invalid vocabulary size')
        self.audio=AcousticTokenizer(bands,dim);self.text=nn.Embedding(vocab_size,dim,padding_idx=0)
        self.text_context=nn.Conv1d(dim,dim,3,padding=1)
        self.audio_projection=nn.Linear(2*dim,dim);self.text_projection=nn.Linear(2*dim,dim)
    @staticmethod
    def pool(x,mask):
        if not mask.any(1).all():raise ValueError('empty sequence')
        m=mask[...,None];mean=(x*m).sum(1)/m.sum(1);peak=x.masked_fill(~m,-torch.inf).amax(1)
        return torch.cat([mean,peak],1)
    def encode_audio(self,wave):
        z=self.audio(wave);mask=torch.ones(z.shape[:2],dtype=torch.bool,device=z.device)
        return F.normalize(self.audio_projection(self.pool(z,mask)),dim=-1)
    def encode_text(self,ids):
        if ids.ndim!=2 or ids.dtype!=torch.long or not 1<=ids.shape[1]<=128 or ids.min()<0 or ids.max()>=self.text.num_embeddings:raise ValueError('invalid text token IDs')
        mask=ids!=0;z=self.text(ids);z=F.gelu(self.text_context(z.transpose(1,2))).transpose(1,2)
        return F.normalize(self.text_projection(self.pool(z,mask)),dim=-1)
    def forward(self,wave,ids):return self.encode_audio(wave),self.encode_text(ids)

def paired_objective(audio,text,positive,temperature=.1):
    """Explicit multi-positive symmetric contrastive objective, never invoked by inference."""
    if audio.ndim!=2 or text.ndim!=2 or audio.shape[1]!=text.shape[1] or positive.shape!=(len(audio),len(text)) or positive.dtype!=torch.bool or not positive.any(0).all() or not positive.any(1).all() or not 0<temperature<=1:raise ValueError('invalid paired objective inputs')
    s=F.normalize(audio,dim=-1)@F.normalize(text,dim=-1).T/temperature
    def loss(a,m):return (torch.logsumexp(a,dim=1)-torch.logsumexp(a.masked_fill(~m,-torch.inf),dim=1)).mean()
    return .5*(loss(s,positive)+loss(s.T,positive.T))

def describe_availability():
    return {'status':'architecture_only','semantic_recognition_available':False,'reason':'No independently verified trained audio-text alignment artifact. Use measured acoustic evidence or explicit reference retrieval instead.'}
