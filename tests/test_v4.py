import unittest
import numpy as np
import torch
from nativeear import audio
import ear_v4 as e
SR=16000

def tone(f, dur=.5, phase=0):
    t=np.arange(int(SR*dur))/SR
    return (.2*np.sin(2*np.pi*f*t+phase)).astype('float32')

def clips(n=6):
    out=[]
    for i in range(n):
        x=np.zeros(SR,dtype=np.float32); x[1600:9600]+=tone(220+i*8,phase=i);x[6400:14400]+=tone(1700+i*20,phase=i)
        out.append((x,SR,[{'label':'low','start_s':.1,'end_s':.6},{'label':'high','start_s':.4,'end_s':.9}]))
    return out

class V4(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_feature_stereo_antiphase(self):
        a=tone(600); f=e.features(np.stack([a,-a],1),SR);self.assertGreater(float(f.abs().max()),0);self.assertEqual(f.shape[0],64)
    def test_encoder_shape(self):
        m=e.AcousticNet(2);z,p=m(torch.randn(2,64,80));self.assertEqual(z.shape,(2,64,80));self.assertEqual(p.shape,(2,2,80));self.assertLess(sum(p.numel() for p in m.parameters()),150000)
    def test_mask_contrast_training(self):
        m,log=e.pretrain([(x,sr) for x,sr,_ in clips()],epochs=4,seed=1);self.assertEqual(len(log),4);self.assertTrue(np.isfinite([v['loss'] for v in log]).all());self.assertNotEqual(log[0]['loss'],log[-1]['loss'])
    def test_temporal_learning(self):
        m,meta=e.fit(clips(),epochs=18,seed=4);x,sr,_=clips(7)[-1];r=e.infer(x,sr,m,meta);self.assertEqual(r['status'],'local_model');self.assertGreater(r['scores'][0][49],.5);self.assertGreater(r['scores'][1][49],.5);self.assertEqual(e.infer(np.zeros(SR),SR,m,meta)['events'],[])
    def test_novel_noise_abstention(self):
        m,meta=e.fit(clips(),epochs=8,seed=4);x=np.random.default_rng(44).normal(0,.08,SR);r=e.infer(x,SR,m,meta);self.assertEqual(r['events'],[]);self.assertGreater(r['rejected_frame_fraction'],.9)
    def test_untrained(self):self.assertEqual(e.infer(tone(500),SR,None,None)['status'],'untrained')
    def test_separator_consistency(self):
        m=e.Separator(2);x=torch.rand(1,257,50);masks=m(x);self.assertEqual(masks.shape,(1,2,257,50));torch.testing.assert_close(masks.sum(1),torch.ones_like(x))
    def test_separation_training(self):
        samples=[np.stack([tone(250+i*10),tone(1800+i*30)]) for i in range(5)];m,log=e.train_separator(samples,epochs=8,seed=2);self.assertLess(log[-1],log[0]);a=samples[-1].sum(0);s=e.separate(a,m);self.assertEqual(s.shape,(2,len(a)));np.testing.assert_allclose(s.sum(0),a,atol=1e-5)
    def test_mixit(self):
        a=torch.tensor([1.,0.,1.]);b=torch.tensor([0.,2.,0.]);est=torch.stack([a*.4,b,a*.6]);loss=e.mixit_loss(est,torch.stack([a,b]));self.assertAlmostEqual(float(loss),0.,places=6)
    def test_stream_windows(self):
        x=np.zeros(SR*3);seen=list(e.windows(x,SR,1,.25));self.assertEqual(seen[0][0],0);self.assertEqual(seen[-1][0]+len(seen[-1][1])/SR,3);self.assertTrue(all(len(a)<=SR for _,a in seen))
    def test_event_metrics(self):
        expected=[{'label':'x','start_s':.1,'end_s':.3},{'label':'y','start_s':.4,'end_s':.6}];observed=[{'label':'x','start_s':.11,'end_s':.31},{'label':'z','start_s':.4,'end_s':.6}];r=e.event_metrics(expected,observed);self.assertEqual((r['tp'],r['fp'],r['fn']),(1,1,1));self.assertAlmostEqual(r['f1'],.5)
    def test_preference(self):
        pairs=[(np.array([i,1.]),np.array([-i,1.])) for i in range(1,5)];w=e.fit_preferences(pairs);self.assertGreater(e.preference_score(np.array([2,1]),w),e.preference_score(np.array([-2,1]),w))
