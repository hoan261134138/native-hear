import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import advanced as a
import bridge
import temporalnet as tn
from test_v2 import ref, SR

class Integration(unittest.TestCase):
    def test_full_review(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r=ref(1);x=np.zeros(SR);x[3200:4800]=r
            wavfile.write(p/'ref.wav',SR,r.astype('float32'));wavfile.write(p/'mix.wav',SR,x.astype('float32'))
            (p/'handoff.json').write_text(json.dumps({'asset_manifest':{'punch':{'peak_transient_offset_sec':.01}},'events_timeline':[{'sfx_asset_key':'punch','target_contact_time_sec':.21}]}))
            report=bridge.advanced_review(str(p/'mix.wav'),{'punch':str(p/'ref.wav')},str(p/'handoff.json'));self.assertEqual(len(report['alignment']['punch']['matched']),1);json.dumps(report,allow_nan=False)
    def test_masking_proxy(self):
        t=np.arange(SR)/SR;r=.1*np.sin(2*np.pi*200*t); louder=.4*np.sin(2*np.pi*200*t);other=.4*np.sin(2*np.pi*4000*t)
        same=a.masking_proxy(r,louder,SR);different=a.masking_proxy(r,other,SR);self.assertGreater(same['overlap_proxy'],different['overlap_proxy']+.5)
    def test_file_training(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);t=np.arange(SR)/SR;x=.1*np.sin(2*np.pi*200*t);wavfile.write(p/'a.wav',SR,x.astype('float32'));(p/'train.json').write_text(json.dumps([{'wav':'a.wav','events':[{'label':'tone','start_s':0,'end_s':1}]}]));result=tn.train_manifest(p/'train.json',p/'model.json',epochs=2);self.assertEqual(result['training_clips'],1);self.assertTrue((p/'model.json').exists())
