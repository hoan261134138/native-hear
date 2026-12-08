import json,tempfile,unittest,subprocess,sys,io,base64,wave
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from training_v6 import run
class Workflow(unittest.TestCase):
    def test_training_pipeline_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=16000;t=np.arange(sr)/sr
            for split,seed in [('train',1),('test',10)]:
                rows=[]
                for i in range(3):
                    rng=np.random.default_rng(seed+i);x=rng.normal(0,.001,sr);start=3200;end=8000
                    label='low' if i%2==0 else 'high';x[start:end]+=.2*np.sin(2*np.pi*(170 if label=='low' else 1200)*t[start:end]);name=f'{split}{i}.wav';wavfile.write(p/name,sr,x.astype('float32'));rows.append({'wav':name,'source_id':f'{split}{i}','events':[{'label':label,'start_s':start/sr,'end_s':end/sr}]})
                (p/f'{split}.json').write_text(json.dumps(rows))
            out=p/'run';r=run(p/'train.json',p/'test.json',out,epochs=1,pretrain_epochs=1);self.assertEqual(r['validation']['test_clips'],3);self.assertTrue((out/'events.npz').exists());self.assertTrue((out/'evaluation.json').exists());self.assertEqual(r['results']['0.05']['coverage'],1.)
    def test_opt_in_audio_through_stdio(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'tone.wav',16000,np.zeros(16000,dtype='float32'))
            msgs=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25','capabilities':{},'clientInfo':{'name':'test','version':'1'}}},{'jsonrpc':'2.0','method':'notifications/initialized'},{'jsonrpc':'2.0','id':2,'method':'tools/list'},{'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'get_audio_excerpt','arguments':{'media':'tone.wav','start_s':0,'duration_s':.1}}}]
            for opt in ([],['--allow-audio-content']):
                q=subprocess.run([sys.executable,'mcp_local.py','--root',d,*opt],input='\n'.join(map(json.dumps,msgs))+'\n',text=True,capture_output=True,timeout=60,check=True);r=[json.loads(line)['result'] for line in q.stdout.splitlines()];self.assertEqual('get_audio_excerpt' in [t['name'] for t in r[1]['tools']],bool(opt))
                if opt:
                    with wave.open(io.BytesIO(base64.b64decode(r[2]['content'][0]['data'])),'rb') as f:self.assertEqual(f.getnframes(),1600)
                else:self.assertTrue(r[2]['isError'])
if __name__=='__main__':unittest.main()
