import json, tempfile, subprocess, sys, unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from deployment import Scope
from integrated_v14 import review,consensus
from transaction_v14 import propose,simulate_rollback
from decision_v13 import digest
from copy import deepcopy

class Integrated(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.scope=Scope([self.p]);ref=np.random.default_rng(42).normal(0,.1,1600).astype('float32');x=np.zeros(16000,dtype='float32');x[3200:4800]=ref;wavfile.write(self.p/'mix.wav',16000,x);wavfile.write(self.p/'ref.wav',16000,ref);(self.p/'assets.json').write_text(json.dumps({'punch':'ref.wav'}))
    def tearDown(self):self.tmp.cleanup()
    def test_integrated(self):
        r=review(self.scope,'mix.wav','assets.json',include_stems=True,question='when does punch occur');self.assertEqual(r['agreement']['status'],'untrained');self.assertEqual(r['question']['status'],'candidates');self.assertAlmostEqual(r['question']['evidence']['matches'][0]['start_s'],.2,delta=.005);self.assertLess(r['source_candidates']['reconstruction_max_error'],1e-8);self.assertIn('asset:punch',r['input_provenance']);json.dumps(r,allow_nan=False)
    def test_consensus(self):
        self.assertEqual(consensus({'x':{'label':'dog'},'y':{'label':'cat'}})['label'],'unknown');self.assertEqual(consensus({'x':{'label':'dog'},'y':{'label':'dog'}})['status'],'agreement_candidate');self.assertEqual(consensus({'x':{'label':'dog'},'y':{'label':'unknown'}})['label'],'unknown');self.assertEqual(consensus({'x':{'label':'dog'}})['status'],'single_model_candidate')
    def test_scoped(self):
        with self.assertRaises(ValueError):review(self.scope,'../unavailable.wav')
        (self.p/'bad.json').write_text(json.dumps({'x':'../unavailable.wav'}))
        with self.assertRaises(ValueError):review(self.scope,'mix.wav','bad.json')
    def test_no_semantic_label(self):
        r=review(self.scope,'mix.wav',question='what animal is making this sound');self.assertEqual(r['question']['status'],'unknown')
    def test_mcp(self):
        messages=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='review_integrated',arguments=dict(media='mix.wav',assets='assets.json')))]
        p=subprocess.run([sys.executable,'mcp_local.py','--root',str(self.p),'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30);r=json.loads(p.stdout.splitlines()[-1])['result'];self.assertFalse(r['isError'],r);self.assertEqual(json.loads(r['content'][0]['text'])['schema_version'],'0.14')

class Transaction(unittest.TestCase):
    def setUp(self):
        self.s={'project_id':'fixture','revision':'r1','ticks_per_second':1000,'duration_ticks':2000,'clips':[{'clip_id':'c','track_id':'a','asset':'hit','start_tick':560,'duration_ticks':100,'locked':False},{'clip_id':'other','track_id':'a','asset':'other','start_tick':800,'duration_ticks':100,'locked':False}]};self.p={'decision':'propose_shifts','unassigned_hits':[],'intent_sha256':'i','media_sha256':'m','events':[{'id':'one','status':'shift_candidate','asset':'hit','suggested_shift_ms':-80}]};self.b={'snapshot_sha256':digest(self.s),'intent_sha256':'i','media_sha256':'m','clips':{'one':'c'},'source':'fixture explicit binding'}
    def test_dry_run_rollback(self):
        t=propose(self.s,self.p,self.b);self.assertEqual(t['operations'][0]['to_tick'],480);self.assertEqual(self.s['clips'][0]['start_tick'],560);self.assertEqual(simulate_rollback(t),self.s)
    def test_stale_snapshot(self):
        s=deepcopy(self.s);s['revision']='r2';self.assertRaises(ValueError,propose,s,self.p,self.b)
    def test_collision(self):
        self.s['clips'][1]['start_tick']=400;self.b['snapshot_sha256']=digest(self.s);self.assertRaises(ValueError,propose,self.s,self.p,self.b)
    def test_locked(self):
        self.s['clips'][0]['locked']=True;self.b['snapshot_sha256']=digest(self.s);self.assertRaises(ValueError,propose,self.s,self.p,self.b)
    def test_unresolved(self):
        self.p['unassigned_hits']=[{'asset':'other'}];self.assertRaises(ValueError,propose,self.s,self.p,self.b)
    def test_rollback_tamper(self):
        t=propose(self.s,self.p,self.b);t['simulated_snapshot']['clips'][0]['start_tick']=481;self.assertRaises(ValueError,simulate_rollback,t)
if __name__=='__main__':unittest.main()
