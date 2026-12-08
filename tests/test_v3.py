import unittest
import numpy as np
from scipy import signal
import ear_v3 as e
SR=16000

def motif(seed=1):
    rng=np.random.default_rng(seed); x=np.zeros(8000)
    for i in range(5):
        t=np.arange(1400)/SR; f=rng.uniform(300,1600); x[i*1300:i*1300+1400]+=np.sin(2*np.pi*f*t)*np.hanning(len(t))*.3
    return x

class V3(unittest.TestCase):
    def test_stretch_preserves_pitch(self):
        t=np.arange(SR)/SR;x=.3*np.sin(2*np.pi*440*t)
        y=e.stretch(x,SR,1.25);self.assertEqual(len(y),12800)
        f,p=signal.periodogram(y[:,0],SR);self.assertAlmostEqual(f[np.argmax(p)],440,delta=4)
    def test_fingerprint_eq(self):
        r=motif();x=np.random.default_rng(8).normal(0,.008,SR*2);x[6400:14400]+=signal.sosfilt(signal.butter(2,500,'highpass',fs=SR,output='sos'),r)*.7
        hits=e.fingerprint_search(x,SR,{'fx':r,'other':motif(9)},rates=(1.,));self.assertTrue(hits);self.assertEqual(hits[0]['asset'],'fx');self.assertAlmostEqual(hits[0]['start_s'],.4,delta=.035)
    def test_fingerprint_stretch(self):
        r=motif(); y=e.stretch(r,SR,1.25)[:,0];x=np.zeros(SR*2);x[8000:8000+len(y)]=y
        hits=e.fingerprint_search(x,SR,{'fx':r},rates=(1.,1.25));self.assertTrue(hits);self.assertAlmostEqual(hits[0]['start_s'],.5,delta=.04);self.assertEqual(hits[0]['rate'],1.25)
    def test_silent_abstention(self):
        self.assertEqual(e.fingerprint_search(np.zeros(SR),SR,{'fx':motif()}),[])
    def test_mix_reproducible_and_labeled(self):
        sources={'punch':[('a',motif())],'ring':[('b',motif(2))]}; a=e.synthesize(sources,SR,2,seed=4);b=e.synthesize(sources,SR,2,seed=4)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1],b[1]);self.assertEqual({v['label'] for v in a[1]},{'punch','ring'});self.assertTrue(all(0<=v['start_s']<v['end_s']<=2 for v in a[1]));self.assertLessEqual(abs(a[0]).max(),.981)
    def test_split_guard(self):
        with self.assertRaises(ValueError):e.check_disjoint(['a','b'],['b','c'])
    def test_masked_training(self):
        clips=[(motif(i),SR) for i in range(1,8)]; m=e.train_encoder(clips,epochs=30,seed=10);self.assertLess(m['loss_history'][-1],m['loss_history'][0]); z=e.embed(motif(),SR,m);self.assertEqual(z.shape[1],m['hidden']);self.assertTrue(np.isfinite(z).all())
    def test_untrained_encoder(self):
        with self.assertRaises(ValueError):e.embed(motif(),SR,None)
    def test_quality(self):
        t=np.arange(SR)/SR; x=.1*np.sin(2*np.pi*440*t);a=e.quality(x,SR);b=e.quality(x*2,SR);self.assertAlmostEqual(b['weighted_rms_db']-a['weighted_rms_db'],6.0206,places=3);self.assertIsNone(e.quality(np.zeros(SR),SR)['weighted_rms_db'])
    def test_pitch_modified_retrieval(self):
        r=motif();y=e.pitch_shift(r,SR,2)[:,0];x=np.zeros(SR*2);x[8000:8000+len(y)]=y
        h=e.fingerprint_search(x,SR,{'fx':r,'other':motif(9)},rates=(1,),pitch_steps=(0,2));self.assertEqual(h[0]['asset'],'fx');self.assertEqual(h[0]['pitch_semitones'],2);self.assertAlmostEqual(h[0]['start_s'],.5,delta=.035)
    def test_unrelated_noise(self):
        x=np.random.default_rng(8).normal(0,.02,SR*2);self.assertEqual(e.fingerprint_search(x,SR,{'fx':motif()},rates=(1,)),[])
    def test_cli_pipeline(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from scipy.io import wavfile
        import nativeear_v3 as cli
        with TemporaryDirectory() as tmp:
            p=Path(tmp);r=motif();wavfile.write(p/'a.wav',SR,r.astype('float32'));wavfile.write(p/'b.wav',SR,motif(2).astype('float32'));(p/'sources.json').write_text(json.dumps({'train':{'punch':[{'id':'a','wav':'a.wav'}]},'test':{'punch':[{'id':'b','wav':'b.wav'}]}}));d=cli.make_dataset(p/'sources.json',p/'dataset',count=2,duration=1,seed=8)
            self.assertEqual(d['train'],2);self.assertEqual(d['test'],2);m=cli.fit_encoder(p/'dataset'/'train.json',p/'encoder.json',epochs=3);self.assertEqual(m['status'],'locally_trained_masked_reconstruction');report=cli.review(p/'dataset'/'train_0000.wav',{'punch':str(p/'a.wav')},encoder=p/'encoder.json');self.assertIn('fingerprint_candidates',report);self.assertIn('encoder',report);self.assertFalse(report['encoder']['semantic_labels_supported'])
    def test_short_transform(self):
        self.assertEqual(e.stretch(np.ones(12),SR,1.2).shape,(10,1))
    def test_split_duplicate_guard(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from scipy.io import wavfile
        import nativeear_v3 as cli
        with TemporaryDirectory() as tmp:
            p=Path(tmp);wavfile.write(p/'a.wav',SR,motif().astype('float32'));(p/'sources.json').write_text(json.dumps({'train':{'fx':[{'id':'a','wav':'a.wav'}]},'test':{'fx':[{'id':'different','wav':'a.wav'}]}}))
            with self.assertRaises(ValueError):cli.make_dataset(p/'sources.json',p/'out',count=1)
            self.assertFalse((p/'out').exists())
