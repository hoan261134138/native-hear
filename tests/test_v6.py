import json, tempfile, subprocess, sys, unittest, base64, io, wave
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import deployment as d
import blind_eval as b

class V6(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.scope=d.Scope([self.root]);self.sr=16000
        t=np.arange(self.sr)/self.sr; self.x=(.1*np.sin(2*np.pi*440*t)).astype('float32');wavfile.write(self.root/'mix.wav',self.sr,self.x)
    def tearDown(self): self.tmp.cleanup()
    def write(self,name,data):
        p=self.root/name;p.write_text(json.dumps(data));return p
    def test_scope_and_manifest(self):
        self.assertEqual(self.scope.path('mix.wav'),self.root/'mix.wav')
        with self.assertRaises(ValueError): self.scope.path('../outside.wav')
        self.write('assets.json',{'bad':'../outside.wav'})
        with self.assertRaises(ValueError):self.scope.assets('assets.json')
    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as external:
            p=Path(external)/'outside.wav';wavfile.write(p,self.sr,self.x)
            try:(self.root/'linked.wav').symlink_to(p)
            except OSError:self.skipTest('symlink not available')
            with self.assertRaises(ValueError):self.scope.path('linked.wav')
    def test_preflight_actual_assets_and_boundaries(self):
        self.write('assets.json',{'hit':'mix.wav'});self.write('handoff.json',{'project_metadata':{'video_parameters':{'frame_rate_fps':60,'total_frames':60}},'asset_manifest':{'hit':{'peak_transient_offset_sec':.02}},'events_timeline':[{'id':'a','sfx_asset_key':'hit','target_contact_time_sec':0.,'target_contact_frame':0},{'id':'b','sfx_asset_key':'hit','target_contact_time_sec':1.,'target_contact_frame':60},{'id':'c','sfx_asset_key':'missing','target_contact_time_sec':.4,'target_contact_frame':24}]})
        report=d.preflight(self.scope,'mix.wav','assets.json','handoff.json');self.assertEqual(report['duration_s'],1);self.assertEqual(report['missing_asset_keys'],['missing']);self.assertEqual({x['id'] for x in report['flags']},{'a','b','c'})
    def test_audio_evidence_opt_in_and_pcm(self):
        with self.assertRaises(PermissionError):d.audio_excerpt(self.scope,'mix.wav',.1,.2)
        content=d.audio_excerpt(self.scope,'mix.wav',.1,.2,allow=True); self.assertEqual(content['type'],'audio')
        with wave.open(io.BytesIO(base64.b64decode(content['data'])),'rb') as f:self.assertEqual(f.getnframes(),3200);self.assertEqual(f.getframerate(),16000)
    def test_clock_mapping_requires_valid_anchor(self):
        self.assertAlmostEqual(d.map_clock(48000,48000,24000,3.0),3.5)
        with self.assertRaises(ValueError):d.map_clock(0,0,0,0)
    def test_blind_pack_and_score(self):
        m=self.write('eval.json',[{'wav':'mix.wav','source_id':'family-a','events':[{'label':'tone','start_s':.2,'end_s':.4}]}]);out=self.root/'pack';b.prepare(m,out,seed=5);public=json.loads((out/'public'/'manifest.json').read_text());self.assertNotIn('events',public[0]);self.assertNotIn('source_id',public[0]);self.assertNotIn('mix',public[0]['wav']);key=json.loads((out/'private'/'answer_key.json').read_text());i=public[0]['id'];p=[{'id':i,'events':[{'label':'tone','start_s':.21,'end_s':.41}]}];score=b.score(key,p,.05);self.assertEqual(score['f1'],1.0);self.assertEqual(score['coverage'],1.0);self.assertAlmostEqual(score['onset_mae_ms'],10.)
    def test_missing_submission_is_not_perfect(self):
        key=[{'id':'x','events':[{'label':'punch','start_s':.2,'end_s':.3}]}];r=b.score(key,[],.05);self.assertEqual(r['fn'],1);self.assertEqual(r['coverage'],0);self.assertEqual(r['f1'],0)
    def test_duplicate_and_unknown_predictions_rejected(self):
        key=[{'id':'x','events':[]}];p={'id':'x','events':[]};self.assertRaises(ValueError,b.score,key,[p,p]);self.assertRaises(ValueError,b.score,key,[{'id':'y','events':[]}]);self.assertRaises(ValueError,b.score,key,[{'id':'x','events':[{'label':'a','start_s':.9,'end_s':.2}]}])
    def test_real_stdio_roundtrip(self):
        messages=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2025-11-25','capabilities':{},'clientInfo':{'name':'test','version':'1'}}},{'jsonrpc':'2.0','method':'notifications/initialized'},{'jsonrpc':'2.0','id':2,'method':'tools/list'},{'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'review_audio','arguments':{'media':'mix.wav'}}},{'jsonrpc':'2.0','id':4,'method':'tools/call','params':{'name':'review_audio','arguments':{'media':'../outside.wav'}}}]
        q=subprocess.run([sys.executable,'mcp_local.py','--root',str(self.root)],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,timeout=60,check=True);rows=[json.loads(line) for line in q.stdout.splitlines()];self.assertEqual([x['id'] for x in rows],[1,2,3,4]);self.assertEqual(rows[0]['result']['protocolVersion'],'2025-11-25');self.assertIn('review_audio',[x['name'] for x in rows[1]['result']['tools']]);self.assertFalse(rows[2]['result'].get('isError',False));self.assertEqual(json.loads(rows[2]['result']['content'][0]['text'])['measurements']['duration_s'],1.0);self.assertTrue(rows[3]['result']['isError'])
if __name__=='__main__':unittest.main()
