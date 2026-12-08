import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from training_v9 import balanced_batches,hard_triplet,augment_independent,fit_clips_hard
from recognition_v8 import frontend,logits
from prepare_esc50_v9 import prepare

torch.set_num_threads(2)
class TrainingV9Tests(unittest.TestCase):
    def test_batch_coverage(self):
        labels=[0,0,0,0,0,1,1,2];b=list(balanced_batches(labels,42));self.assertEqual(set(i for v in b for i in v),set(range(len(labels))));self.assertEqual(b,list(balanced_batches(labels,42)));self.assertTrue(all(len(v)%2==0 for v in b))
    def test_hard_triplet(self):
        z=torch.tensor([[1.,0.],[0.,1.],[.9,.1],[.1,.9]],requires_grad=True);l=hard_triplet(z,torch.tensor([0,0,1,1]));self.assertGreater(float(l.detach()),0);l.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertEqual(float(hard_triplet(z,torch.zeros(4,dtype=torch.long)).detach()),0)
    def test_augment(self):
        x=torch.ones(3,2,48,20);a=augment_independent(x,torch.Generator().manual_seed(7));self.assertTrue(torch.equal(x,torch.ones_like(x)));self.assertFalse(torch.equal(a[0],a[1]));self.assertEqual(a.shape,x.shape)
    def test_train(self):
        def make(i,k):
            t=np.arange(4800)/16000;r=np.random.default_rng(i);return frontend(np.sin(2*np.pi*(350 if k==0 else 2100)*t+r.uniform(0,6))+.01*r.normal(size=len(t)),16000)
        y=['a','b']*4;vy=['a','b']*2;m,n,h=fit_clips_hard([make(i,i%2) for i in range(8)],y,[make(100+i,i%2) for i in range(4)],vy,epochs=5);self.assertEqual(len(h),5);self.assertIn('hard_negative_loss',h[0]);self.assertGreaterEqual((logits(m,[make(200+i,i%2) for i in range(4)]).argmax(1)==np.arange(4)%2).mean(),.75)
    def test_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);audio=p/'audio';audio.mkdir();rows=[]
            for label in ('dog','rain'):
                for fold in (1,2,3,4,4,5):
                    src=str(len(rows));name=f'{src}.wav';(audio/name).touch();rows.append(dict(category=label,src_file=src,fold=fold,filename=name))
            meta=p/'meta.json';meta.write_text(json.dumps(rows));report=prepare(meta,audio,p/'splits');self.assertEqual(report['counts'],dict(train=6,validation=2,calibration=2,test=2))
            seen=set()
            for k in report['counts']:
                g={r['source_id'] for r in json.loads((p/'splits'/f'{k}.json').read_text())};self.assertFalse(seen&g);seen|=g
            with self.assertRaises(ValueError):prepare(meta,audio,p/'bad',excluded_sources=['3'])
if __name__=='__main__':unittest.main()
