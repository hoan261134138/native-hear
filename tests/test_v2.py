import unittest
import numpy as np
from scipy import signal
import advanced as a
import temporalnet as tn
SR=16000

def ref(seed):
    rng=np.random.default_rng(seed);t=np.arange(1600)/SR
    return rng.normal(size=len(t))*np.exp(-t*30)*.15

class Advanced(unittest.TestCase):
    def test_antiphase(self):
        r=ref(1); x=np.zeros((SR,2)); x[3200:4800,0]=r; x[3200:4800,1]=-r
        d=a.pursue(x,SR,{'punch':r},rates=(1.,))
        self.assertEqual(len(d['hits']),1); self.assertAlmostEqual(d['hits'][0]['start_s'],.2,places=3)
        self.assertLess(d['residual_energy_ratio'],.00001)
    def test_overlap_and_rate(self):
        r=ref(2); s=ref(3); fast=signal.resample(r,round(len(r)/1.1));x=np.zeros(SR);x[3000:3000+len(fast)]+=fast;x[3300:4900]+=s*.6
        d=a.pursue(x,SR,{'punch':r,'ring':s},rates=(1.,1.1),threshold=.45)
        hits={v['asset']:v for v in d['hits']};self.assertEqual(set(hits),{'punch','ring'});self.assertAlmostEqual(hits['punch']['rate'],1.1);self.assertAlmostEqual(hits['ring']['start_s'],3300/SR,places=3);self.assertLess(d['residual_energy_ratio'],.005)
    def test_silence(self):
        self.assertEqual(a.pursue(np.zeros(SR),SR,{'punch':ref(1)})['hits'],[])
    def test_hpss_reconstruction(self):
        t=np.arange(SR)/SR;x=.2*np.sin(2*np.pi*440*t);x[8000:9600]+=ref(4)
        h,p=a.harmonic_percussive(x,SR);self.assertEqual(h.shape,(SR,1));np.testing.assert_allclose((h+p)[:,0],x,atol=1e-8)
        self.assertGreater(np.mean(h[:,0]**2),np.mean(p[:,0]**2))
    def test_novelty(self):
        x=np.zeros(SR);x[8000:9600]=ref(4)
        times=a.spectral_attacks(x,SR)['candidates_s'];self.assertTrue(any(abs(t-.5)<.025 for t in times))
    def test_beat_grid(self):
        x=np.zeros(SR*4)
        for i in range(8): x[i*8000:i*8000+160]=ref(5)[:160]
        d=a.rhythm_grid(x,SR);self.assertAlmostEqual(d['bpm_candidate'],120,delta=3);self.assertGreaterEqual(len(d['grid_candidates_s']),7)

class Temporal(unittest.TestCase):
    def test_untrained(self):
        self.assertEqual(tn.predict(np.zeros(SR),SR,None)['status'],'untrained')
    def test_multilabel(self):
        def clip(seed):
            rng=np.random.default_rng(seed);t=np.arange(SR)/SR;x=rng.normal(0,.002,SR);events=[]
            for label,f,st,en in [('low',160,.12,.62),('high',2200,.38,.88)]:
                f*=rng.uniform(.94,1.06);st+=rng.uniform(-.03,.03);en+=rng.uniform(-.03,.03);m=(t>=st)&(t<en);x+=m*.12*np.sin(2*np.pi*f*t+rng.uniform(0,6));events.append({'label':label,'start_s':st,'end_s':en})
            return x,SR,events
        model=tn.train([clip(i) for i in range(10)],epochs=90)
        x,sr,_=clip(100);d=tn.predict(x,sr,model);overlap=[v for v in d['frames'] if .43<v['time_s']<.57];self.assertTrue(overlap);self.assertGreater(sum(set(v['labels'])=={'low','high'} for v in overlap)/len(overlap),.8)
        self.assertTrue(all(not f['labels'] for f in tn.predict(np.zeros(SR),SR,model)['frames']))
    def test_bad_annotations(self):
        with self.assertRaises(ValueError):tn.train([(np.zeros(SR),SR,[{'label':'a','start_s':.9,'end_s':.1}])])

class Optimization(unittest.TestCase):
    def test_cached_and_uncached_equivalence(self):
        r=ref(24);x=np.zeros((SR,2));x[2800:4400,0]=r;x[2800:4400,1]=-.7*r
        one=a.pursue(x,SR,{'fx':r},rates=(1.,),cache_bytes=0);two=a.pursue(x,SR,{'fx':r},rates=(1.,),cache_bytes=1024*1024*64)
        self.assertEqual(len(one['hits']),len(two['hits']));self.assertEqual(one['hits'][0]['start_s'],two['hits'][0]['start_s']);np.testing.assert_allclose(one['residual'],two['residual'],atol=1e-10)
    def test_temporal_sample_rate_consistency(self):
        t=np.arange(SR)/SR;x=.1*np.sin(2*np.pi*800*t);y=signal.resample_poly(x,3,1)
        _,a1,_=tn.frame_features(x,SR);_,a2,_=tn.frame_features(y,SR*3)
        self.assertEqual(a1.shape,a2.shape);self.assertLess(np.mean(abs(a1-a2)),.12)
