import unittest,tempfile
from pathlib import Path
import numpy as np
from acoustic_v7 import describe,fit,predict,save,load,melbank,scores
class AcousticV7Tests(unittest.TestCase):
    def test_silence(self):self.assertIsNone(describe(np.zeros(800),16000))
    def test_short(self):self.assertTrue(np.isfinite(describe(np.ones(9),16000)).all())
    def test_antiphase(self):
        a=np.sin(np.arange(1600)*.1);np.testing.assert_allclose(describe(a,16000),describe(np.column_stack([a,-a]),16000))
    def test_gain(self):
        a=np.sin(np.arange(1600)*.1);np.testing.assert_allclose(describe(a,16000),describe(a*.25,16000),atol=1e-8)
    def test_melbank(self):
        a=melbank(16000,512);self.assertEqual(a.shape,(40,257));np.testing.assert_allclose(a.sum(1),1)
    def test_fit_and_roundtrip(self):
        t=np.arange(3200)/16000
        xs=[np.sin(2*np.pi*f*t) for f in (190,210,1200,1400)]
        m=fit([describe(x,16000) for x in xs],['low','low','high','high'])
        self.assertEqual(predict(m,xs[0],16000)['label'],'low')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';save(m,p);np.testing.assert_allclose(scores(m,describe(xs[2],16000)),scores(load(p),describe(xs[2],16000)))
    def test_bad_input(self):
        with self.assertRaises(ValueError):describe([np.nan],16000)
    def test_bad_regularization(self):
        with self.assertRaises(ValueError):fit([[0],[1]],['a','b'],alpha=0)
