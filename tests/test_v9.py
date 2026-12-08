import json,tempfile,unittest,sys,subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from auditory_v9 import erb_bank,cochleagram,describe
from fusion_v9 import memory_fit,memory_scores,fuse,conformal
from nativeear_v9 import train,evaluate,classify_file,load

def tone(freq,seed,n=8000):
    r=np.random.default_rng(seed);t=np.arange(n)/16000;return .55*np.sin(2*np.pi*freq*t+r.uniform(0,6))*(.8+.2*np.sin(2*np.pi*3*t))+.012*r.normal(size=n)
class TestV9(unittest.TestCase):
    def test_filterbank(self):
        c,w=erb_bank();self.assertEqual(w.shape,(32,1025));self.assertTrue(np.allclose(w.sum(1),1));self.assertTrue(np.all(np.diff(c)>0));self.assertFalse(w.flags.writeable)
    def test_frequency(self):
        c,_=erb_bank();a=cochleagram(tone(400,0),16000);self.assertLess(abs(c[a.mean(0).argmax()]-400),100)
    def test_gain_antiphase(self):
        x=tone(440,1);a=describe(x,16000);self.assertTrue(np.allclose(a,describe(.3*x,16000),atol=1e-7));self.assertTrue(np.allclose(a,describe(np.column_stack([x,-x]),16000)));self.assertEqual(len(a),991)
    def test_short_silence(self):
        self.assertIsNone(describe(np.zeros(50),16000));self.assertTrue(np.isfinite(describe(np.ones(40),16000)).all())
    def test_modulation(self):
        t=np.arange(32000)/16000;a=np.sin(2*np.pi*700*t);b=a*(.6+.4*np.sin(2*np.pi*8*t));self.assertGreater(np.linalg.norm(describe(a,16000)-describe(b,16000)),.1)
    def test_memory(self):
        m=memory_fit([[0,0],[.1,0],[9,9]],['a','a','b']);p=memory_scores(m,[[9,8],[.01,0]]);self.assertEqual(p.argmax(1).tolist(),[1,0])
    def test_fusion_calibration(self):
        a=np.array([[3.,0.],[0,2.]]);self.assertEqual(fuse([a,a],[.5,.5]).argmax(1).tolist(),[0,1]);self.assertEqual(conformal(np.array([[.9,.1],[.2,.8]]),[0,1],.1),1)
        with self.assertRaises(ValueError):fuse([a,a],[.8,.8])
    def test_end_to_end_and_mcp(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);paths=[]
            for i,(name,count) in enumerate([('train',8),('validation',4),('calibration',4),('test',4)]):
                rows=[]
                for j in range(count):
                    label=str(j%2);p=root/f'{name}-{j}.wav';wavfile.write(p,16000,tone(350 if label=='0' else 2200,i*100+j).astype('float32'));rows.append(dict(wav=p.name,source_id=p.stem,label=label))
                p=root/(name+'.json');p.write_text(json.dumps(rows));paths.append(p)
            model=root/'model.npz';meta=train(*paths[:3],model,alpha=.25);self.assertEqual(meta['counts'],[8,4,4]);r=evaluate(model,paths[3]);self.assertGreaterEqual(r['top1_accuracy'],.75);self.assertEqual(len(r['component_top1']),3)
            r=classify_file(root/'test-0.wav',model);self.assertIn('distance_alarm',r);self.assertEqual(len(r['components']),3)
            with self.assertRaisesRegex(ValueError,'overlaps'):evaluate(model,paths[0])
            with self.assertRaisesRegex(ValueError,'overlap'):train(paths[0],paths[1],paths[1],root/'bad.npz')
            messages=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25'}},{'jsonrpc':'2.0','method':'notifications/initialized'},{'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'classify_sound_fusion','arguments':{'media':'test-0.wav','model':'model.npz'}}}]
            proc=subprocess.run([sys.executable,'mcp_local.py','--root',td],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30);result=json.loads(proc.stdout.splitlines()[-1])['result'];self.assertFalse(result['isError']);self.assertIn('components',json.loads(result['content'][0]['text']))
if __name__=='__main__':unittest.main()
