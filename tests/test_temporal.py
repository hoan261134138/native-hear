import unittest
import numpy as np
from nativeear import pitch_direction, beat_candidates, audit_timeline
class TemporalTests(unittest.TestCase):
    def test_pitch_rising(self):
        sr=16000;t=np.arange(sr)/sr;x=np.sin(2*np.pi*(200*t+150*t*t))*.3
        self.assertEqual(pitch_direction(x,sr)['direction'],'rising')
    def test_pitch_falling(self):
        sr=16000;t=np.arange(sr)/sr;x=np.sin(2*np.pi*(500*t-150*t*t))*.3
        self.assertEqual(pitch_direction(x,sr)['direction'],'falling')
    def test_beat(self):
        sr=16000;x=np.zeros(sr*5)
        for p in np.arange(.2,5,.5):
            i=int(p*sr);x[i:i+160]=np.hanning(160)
        r=beat_candidates(x,sr)
        self.assertAlmostEqual(r['bpm_candidate'],120,delta=2)
    def test_asset_timing(self):
        sr=16000;r=np.random.default_rng(23).normal(size=800)*.2;x=np.zeros(sr*2);x[8000:8800]=r
        h={'asset_manifest':{'hit':{'peak_transient_offset_sec':.01}},'events_timeline':[{'id':'a','sfx_asset_key':'hit','target_contact_time_sec':.51},{'id':'b','sfx_asset_key':'hit','target_contact_time_sec':1.1}]}
        out=audit_timeline(x,sr,h,{'hit':r})
        self.assertEqual(out['assets']['hit']['missing'],[1.1]);self.assertAlmostEqual(out['assets']['hit']['matched'][0]['error_ms'],0,places=3)
    def test_missing_asset_not_silence(self):
        h={'events_timeline':[{'sfx_asset_key':'hit','target_contact_time_sec':.5}]}
        self.assertEqual(audit_timeline(np.zeros(16000),16000,h,{})['assets']['hit']['status'],'reference_unavailable')
