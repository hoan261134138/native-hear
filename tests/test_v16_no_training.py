import json, tempfile, subprocess, sys, unittest, hashlib
from pathlib import Path
from copy import deepcopy
from capcut_v16 import snapshot,build_request,verify_documents,read_draft,snap_frame
from decision_v13 import digest

class CapCut(unittest.TestCase):
    def setUp(self):
        self.d={'id':'project-fixture','version':360000,'duration':2000000,'fps':30.,'materials':{'audios':[{'id':'material','path':'D:/fixture/pulse.wav','duration':1000000}]},'tracks':[{'id':'video','type':'video','segments':[{'id':'v','target_timerange':{'start':0,'duration':2000000}}]},{'id':'audio','type':'audio','attribute':0,'flag':0,'segments':[{'id':'full-audio-id','material_id':'material','target_timerange':{'start':833333,'duration':600000},'source_timerange':{'start':0,'duration':600000},'speed':1.,'visible':True,'state':0,'track_attribute':0,'render_timerange':{'start':0,'duration':0},'group_id':'','common_keyframes':[],'keyframe_refs':[],'volume':.8}]}]}
        self.r='a'*64;self.c={'project_id':'project-fixture','revision':self.r,'source':'fixture explicit unlock and asset confirmation','confirmed_unlocked':['full-audio-id'],'materials':{'material':{'path':'D:/fixture/pulse.wav','asset':'pulse'}}};self.p={'decision':'propose_shifts','unassigned_hits':[],'intent_sha256':'i','media_sha256':'m','frame_ms':1000/30,'events':[{'id':'e','asset':'pulse','status':'shift_candidate','suggested_shift_ms':-80,'declared_uncertainty_ms':1}]};self.b={'source':'fixture binding','snapshot_sha256':digest(snapshot(self.d,self.r,self.c)),'intent_sha256':'i','media_sha256':'m','clips':{'e':'full-audio-id'}}
    def prepare(self):return build_request(self.d,self.r,self.c,self.p,self.b,'NativeEar N3 fixture')
    def test_exact_snapshot(self):
        s=snapshot(self.d,self.r,self.c);self.assertEqual(s['clips'][0]['start_tick'],833333);self.assertEqual(s['ticks_per_second'],1000000)
    def test_explicit_lock(self):
        self.c['confirmed_unlocked']=[];self.assertTrue(snapshot(self.d,self.r,self.c)['clips'][0]['locked'])
    def test_stale(self):self.assertRaises(ValueError,snapshot,self.d,'b'*64,self.c)
    def test_material_identity(self):
        self.c['materials']['material']['path']='D:/wrong.wav';self.assertRaises(ValueError,snapshot,self.d,self.r,self.c)
    def test_duplicate_identity(self):
        self.d['tracks'][0]['segments'][0]['id']='full-audio-id';self.assertRaises(ValueError,snapshot,self.d,self.r,self.c)
    def test_complex_clip(self):
        self.d['tracks'][1]['segments'][0]['group_id']='group';self.assertRaises(ValueError,snapshot,self.d,self.r,self.c)
    def test_quantization(self):
        t=self.prepare();q=t['frame_quantization'][0];self.assertEqual(q['requested_tick'],753333);self.assertEqual(q['editor_tick'],766666);self.assertEqual(t['request']['arguments']['edits'][0]['args']['start'],.766666);self.assertEqual(t['transaction']['rollback_operations'][0]['to_tick'],833333)
    def test_fps(self):
        self.p['frame_ms']=1000/60;self.assertRaises(ValueError,self.prepare)
    def test_quantization_uncertainty(self):
        self.p['events'][0]['declared_uncertainty_ms']=30;self.assertRaises(ValueError,self.prepare)
    def test_disposable_name(self):self.assertRaises(ValueError,build_request,self.d,self.r,self.c,self.p,self.b,'active project')
    def test_exact_after_and_unexpected(self):
        p=self.prepare();a=deepcopy(self.d);a['tracks'][1]['segments'][0]['target_timerange']['start']=766666
        self.assertTrue(verify_documents(self.d,a,p['transaction']['operations'])['timing_only']);a['tracks'][1]['segments'][0]['volume']=.9;self.assertFalse(verify_documents(self.d,a,p['transaction']['operations'])['timing_only'])
    def test_duplicate_json(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'d.json';p.write_text('{"id":"a","id":"b"}');self.assertRaises(ValueError,read_draft,p)
    def test_mcp(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);raw=json.dumps(self.d).encode();(p/'draft.json').write_bytes(raw);self.c['revision']=hashlib.sha256(raw).hexdigest();(p/'confirm.json').write_text(json.dumps(self.c))
            msgs=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='inspect_capcut_draft',arguments=dict(draft='draft.json',confirmation='confirm.json')))]
            proc=subprocess.run([sys.executable,'mcp_local.py','--root',td,'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,msgs))+'\n',text=True,capture_output=True,check=True,timeout=30);r=json.loads(proc.stdout.splitlines()[-1])['result'];self.assertFalse(r['isError'],r);self.assertEqual(json.loads(r['content'][0]['text'])['snapshot']['clips'][0]['start_tick'],833333)
if __name__=='__main__':unittest.main()
