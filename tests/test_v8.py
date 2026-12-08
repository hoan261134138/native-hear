import unittest,tempfile,json,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from recognition_v8 import frontend,ClipNet,fit_clips,logits,temperature,conformal_threshold,prediction_sets,supervised_contrast,summarize
from nativeear_v8 import train,evaluate,classify_file,load

torch.set_num_threads(2)

def tone(freq,seed,n=6400):
    g=np.random.default_rng(seed);t=np.arange(n)/16000;return .6*np.sin(2*np.pi*freq*t+g.uniform(0,6))+.015*g.normal(size=n)

class TestV8(unittest.TestCase):
    def test_frontend(self):
        x=tone(440,1);a=frontend(x,16000);b=frontend(x*.25,16000);self.assertEqual(a.shape[:2],(2,48));self.assertTrue(torch.allclose(a,b,atol=1e-5));self.assertTrue(torch.isfinite(a).all())
    def test_antiphase(self):
        x=tone(200,2);self.assertTrue(torch.allclose(frontend(x,16000),frontend(np.stack([x,-x],1),16000)))
    def test_short_and_silent(self):
        self.assertIsNone(frontend(np.zeros(200),16000));self.assertEqual(frontend(np.ones(40),16000).shape[-1],1)
    def test_attention(self):
        m=ClipNet(3).eval();x=torch.rand(2,2,48,20);p,z,w=m(x,torch.tensor([20,13]));self.assertEqual(tuple(p.shape),(2,3));self.assertTrue(torch.allclose(w.sum(1),torch.ones(2)));self.assertTrue((w[1,13:]==0).all());self.assertLess(sum(p.numel() for p in m.parameters()),100000)
    def test_contrastive_gradient(self):
        z=torch.randn(4,8,requires_grad=True);loss=supervised_contrast(torch.nn.functional.normalize(z),torch.tensor([0,0,1,1]));loss.backward();self.assertTrue(torch.isfinite(z.grad).all())
    def test_calibration(self):
        p=np.array([[.9,.1],[.8,.2],[.4,.6],[.6,.4]]);y=[0,0,1,1];self.assertAlmostEqual(conformal_threshold(p,y,.25),.6);self.assertEqual(conformal_threshold(p,y,.1),1);s=prediction_sets(p,.6);self.assertTrue(s[3,1]);self.assertEqual(summarize(p,y,1)['average_set_size'],2)
    def test_temperature(self):
        t=temperature(np.array([[6,0],[0,6],[4,0],[0,4]]),[0,1,1,0]);self.assertGreater(t,1)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            paths=[]
            for i,(name,count) in enumerate([('train',8),('validation',4),('calibration',4),('test',4)]):
                rows=[]
                for j in range(count):
                    label=str(j%2);p=root/f'{name}-{j}.wav';wavfile.write(p,16000,tone(300 if label=='0' else 2400,i*100+j).astype('float32'));rows.append(dict(wav=p.name,source_id=p.stem,label=label))
                p=root/(name+'.json');p.write_text(json.dumps(rows));paths.append(p)
            model=root/'model.npz';meta=train(*paths[:3],model,epochs=8,alpha=.25);self.assertEqual(meta['calibration_count'],4);r=evaluate(model,paths[3]);self.assertGreaterEqual(r['top1_accuracy'],.75);self.assertEqual(r['count'],4);out=classify_file(root/'test-0.wav',model);self.assertIn('prediction_set',out)
            msg=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25'}},{'jsonrpc':'2.0','method':'notifications/initialized'},{'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'classify_sound_neural','arguments':{'media':'test-0.wav','model':'model.npz'}}}]
            response=subprocess.run([sys.executable,'mcp_local.py','--root',td],input='\n'.join(map(json.dumps,msg))+'\n',text=True,capture_output=True,check=True,timeout=30)
            result=json.loads(response.stdout.splitlines()[-1])['result'];self.assertFalse(result['isError']);self.assertIn('prediction_set',json.loads(result['content'][0]['text']))
            with self.assertRaisesRegex(ValueError,'overlaps'):evaluate(model,paths[0])
            with self.assertRaisesRegex(ValueError,'overlap'):train(paths[0],paths[1],paths[1],root/'bad.npz',epochs=1)
if __name__=='__main__':unittest.main()
