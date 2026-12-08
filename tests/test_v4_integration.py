import unittest,tempfile,json
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
import ear_v4 as e
import nativeear_v4 as cli
from test_v4 import clips, tone, SR

class Integration(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_train_save_reload_review(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);manifest=[]
            for i,(x,sr,ev) in enumerate(clips(4)):
                name=f'{i}.wav';wavfile.write(p/name,sr,x);manifest.append({'wav':name,'events':ev})
            (p/'train.json').write_text(json.dumps(manifest));meta=cli.train_events(p/'train.json',p/'local.npz',epochs=5)
            r=cli.review_local(p/'0.wav',p/'local.npz');self.assertEqual(r['learned']['status'],'local_model');self.assertEqual(meta['labels'],['high','low']);self.assertIn('measurements',r)
            m,mdata=cli.load_model(p/'local.npz');self.assertEqual(meta['labels'],mdata['labels'])
    def test_separation_io(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=tone(200);b=tone(1800);wavfile.write(p/'a.wav',SR,a);wavfile.write(p/'b.wav',SR,b);wavfile.write(p/'mix.wav',SR,a+b)
            (p/'stems.json').write_text(json.dumps([{'music':'a.wav','sfx':'b.wav'}]));cli.train_stems(p/'stems.json',p/'sep.npz',epochs=2)
            r=cli.separate_file(p/'mix.wav',p/'sep.npz',p/'out');self.assertEqual(set(r['files']),{'music','sfx'});self.assertLess(r['reconstruction_max_error'],1e-5)
    def test_untrained_review(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.wav';wavfile.write(p,SR,tone(300));self.assertEqual(cli.review_local(p)['learned']['status'],'untrained')
