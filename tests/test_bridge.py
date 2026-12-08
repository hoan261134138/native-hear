import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from bridge import timeline_review
class BridgeTests(unittest.TestCase):
    def test_wav_timeline_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=16000; ref=np.random.default_rng(77).normal(0,.1,800).astype('float32'); mix=np.zeros(sr,dtype='float32');mix[8000:8800]=ref
            wavfile.write(p/'r.wav',sr,ref);wavfile.write(p/'m.wav',sr,mix)
            (p/'h.json').write_text(json.dumps({'events_timeline':[{'sfx_asset_key':'x','target_contact_time_sec':.5}]}))
            r=timeline_review(str(p/'m.wav'),str(p/'h.json'),{'x':str(p/'r.wav')})
            self.assertEqual(len(r['assets']['x']['matched']),1)
