import unittest,tempfile,json,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from nativeear_v7 import train,evaluate
class TestV7Workflow(unittest.TestCase):
    def test_train_evaluate_and_mcp(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);t=np.arange(3200)/16000
            for split,fs in [('train',(200,1200)),('validation',(210,1220)),('test',(190,1180))]:
                rows=[]
                for i,f in enumerate(fs):
                    name=f'{split}{i}.wav';wavfile.write(p/name,16000,(.4*np.sin(2*np.pi*f*t)).astype('float32'));rows.append({'wav':name,'label':['low','high'][i],'source_id':name})
                (p/(split+'.json')).write_text(json.dumps(rows))
            model=p/'model.npz';train(p/'train.json',p/'validation.json',model);self.assertEqual(evaluate(model,p/'test.json')['correct'],2)
            with self.assertRaises(ValueError):evaluate(model,p/'validation.json')
            msg=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25'}},{'jsonrpc':'2.0','method':'notifications/initialized'},{'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'classify_sound','arguments':{'media':'test0.wav','model':'model.npz'}}}]
            r=subprocess.run([sys.executable,'mcp_local.py','--root',d],input='\n'.join(map(json.dumps,msg))+'\n',text=True,capture_output=True,check=True,timeout=30);last=json.loads(r.stdout.splitlines()[-1]);self.assertFalse(last['result']['isError']);self.assertEqual(json.loads(last['result']['content'][0]['text'])['label'],'low')
if __name__=='__main__':unittest.main()
