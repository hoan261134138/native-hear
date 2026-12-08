import unittest
import numpy as np
from nativeear import analyze, locate, align, make_example, features, train_local, classify

class EngineTests(unittest.TestCase):
    def test_silence_abstains(self):
        r=analyze(np.zeros((48000,2)),48000)
        self.assertEqual(r['events'],[])
        self.assertEqual(r['status'],'silence')
    def test_stereo_bass(self):
        t=np.arange(48000)/48000
        x=np.column_stack([.3*np.sin(2*np.pi*60*t),.03*np.sin(2*np.pi*60*t)])
        r=analyze(x,48000)
        self.assertGreater(r['bass_fraction'],.95)
        self.assertGreater(r['left_minus_right_db'],19)
    def test_reference_under_music(self):
        sr=24000; rng=np.random.default_rng(100)
        ref=rng.normal(size=2400)*np.exp(-np.arange(2400)/500)
        t=np.arange(sr*2)/sr; mix=.08*np.sin(2*np.pi*180*t)
        mix[12000:14400]+=.3*ref; mix[30000:32400]+=.5*ref
        hits=locate(mix,ref,sr,threshold=.4)
        self.assertEqual(len(hits),2)
        self.assertAlmostEqual(hits[0]['start_s'],.5,places=3)
        self.assertAlmostEqual(hits[1]['start_s'],1.25,places=3)
    def test_alignment_one_to_one(self):
        r=align([.5,1.0,1.5],[.51,1.51,1.8],.08)
        self.assertEqual(len(r['matched']),2);self.assertEqual(r['missing'],[1.0]);self.assertEqual(r['extra'],[1.8])
    def test_invalid(self):
        with self.assertRaises(ValueError): analyze(np.array([np.nan]),48000)
    def test_train_own_model(self):
        train=[]
        for k in ['thud','whoosh','ring']:
            for i in range(12): train.append((features(make_example(k,i,16000),16000),k))
        model=train_local(train)
        hits=sum(classify(features(make_example(k,i,16000),16000),model)['label']==k for k in ['thud','whoosh','ring'] for i in range(100,105))
        self.assertGreaterEqual(hits,12)
    def test_untrained_abstains(self):
        self.assertEqual(classify(np.zeros(40),None)['label'],'unknown')
    def test_clipping(self):
        x=np.zeros(48000); x[1000:2000]=1
        self.assertGreater(analyze(x,48000)['near_full_scale_fraction'],.02)

if __name__=='__main__':unittest.main()
