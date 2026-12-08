import tempfile,json,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from preferences import train_preferences,compare_preferences
class PreferenceTests(unittest.TestCase):
    def test_local_pairs_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=16000;t=np.arange(sr)/sr
            for i,amp in enumerate((.04,.07,.10,.25,.30,.35)):
                wavfile.write(p/f'{i}.wav',sr,(amp*np.sin(2*np.pi*(220+i*5)*t)).astype('float32'))
            (p/'pairs.json').write_text(json.dumps([{'preferred':f'{i+3}.wav','other':f'{i}.wav'} for i in range(3)]))
            r=train_preferences(p/'pairs.json',p/'pref.json');self.assertEqual(r['training_pairs'],3);self.assertEqual(compare_preferences(p/'3.wav',p/'0.wav',p/'pref.json')['choice'],'a');self.assertEqual(compare_preferences(p/'0.wav',p/'3.wav',p/'pref.json')['choice'],'b');self.assertEqual(compare_preferences(p/'0.wav',p/'0.wav',p/'pref.json')['choice'],'abstain')
            self.assertRaises(FileExistsError,train_preferences,p/'pairs.json',p/'pref.json')
    def test_invalid_pair(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'x.wav',16000,np.zeros(16000,dtype='float32'));(p/'pairs.json').write_text(json.dumps([{'preferred':'x.wav','other':'x.wav'}]*3));self.assertRaises(ValueError,train_preferences,p/'pairs.json',p/'pref.json')
