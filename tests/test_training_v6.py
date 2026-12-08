import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from training_v6 import check_splits
class TrainingChecks(unittest.TestCase):
    def test_source_disjoint_and_duplicate_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);x=np.random.default_rng(42).normal(0,.1,16000).astype('float32');wavfile.write(p/'a.wav',16000,x);wavfile.write(p/'b.wav',16000,x*.5);wavfile.write(p/'c.wav',16000,x)
            def write(name,file,family):
                f=p/name;f.write_text(json.dumps([{'wav':file,'source_id':family,'events':[{'label':'impact','start_s':.1,'end_s':.2}]}]));return f
            a=write('train.json','a.wav','one');b=write('test.json','b.wav','two');self.assertEqual(check_splits(a,b)['test_clips'],1)
            self.assertRaises(ValueError,check_splits,a,write('test.json','b.wav','one'))
            self.assertRaises(ValueError,check_splits,a,write('test.json','c.wav','other'))
    def test_unseen_label_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'a.wav',16000,np.zeros(16000,dtype='float32'));wavfile.write(p/'b.wav',16000,np.ones(16000,dtype='float32')*.1)
            for k,label in [('a','punch'),('b','sword')]: (p/(k+'.json')).write_text(json.dumps([{'wav':k+'.wav','source_id':k,'events':[{'label':label,'start_s':.1,'end_s':.2}]}]))
            self.assertEqual(check_splits(p/'a.json',p/'b.json')['unseen_test_labels'],['sword'])
if __name__=='__main__':unittest.main()
