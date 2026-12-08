"""Explicit masked prediction interface for a fixed teacher and codebook.
Only computes the objective when called; no fitting, dataset policy or optimizer.
"""
import torch
from torch.nn import functional as F
from token_v10 import quantize

def masked_teacher_objective(student,predictor,teacher,wave,centers,mask):
    if teacher is student:raise ValueError('teacher must be independent of student')
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):raise ValueError('teacher must be frozen and in eval mode')
    if wave.ndim!=2 or mask.dtype!=torch.bool:raise ValueError('invalid waveform or mask')
    with torch.no_grad():target,_=quantize(teacher(wave),centers)
    if mask.shape!=target.shape or not mask.any() or mask.all():raise ValueError('require both masked and visible frames')
    # Mask native samples covering each target analysis window before encoding.
    # This avoids leaking the masked frame through the student's convolutional context.
    from token_v10 import WIN,HOP
    keep=torch.ones_like(wave,dtype=torch.bool)
    for batch,frame in mask.nonzero().tolist():
        start=frame*HOP;keep[batch,start:min(start+WIN,wave.shape[1])]=False
    z=student(wave.masked_fill(~keep,0));logits=predictor(z,mask)
    if logits.shape[:2]!=target.shape or logits.shape[2]!=len(centers):raise ValueError('predictor dimensions do not match codebook')
    return F.cross_entropy(logits[mask],target[mask])
