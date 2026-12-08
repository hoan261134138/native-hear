import json, tempfile, subprocess, sys, unittest, zipfile, io
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from decision_v13 import plan,verify,plan_from_observations
from deployment import Scope
from production_v13 import check_model,worker_env,isolated_call
SR=16000
class Edit(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.scope=Scope([self.p]);self.ref=np.random.default_rng(42).normal(0,.1,1600).astype('float32');wavfile.write(self.p/'ref.wav',SR,self.ref)
        self.v={'source':'fixture visual contacts independently specified','fps':60,'duration_s':2,'contacts':[{'id':'one','asset':'hit','time_s':.5,'uncertainty_ms':1}]};self.o={'hit':{'source':'fixture source transient','offset_s':.02,'uncertainty_ms':1}};self.c={'source':'fixture known sample clock','uncertainty_ms':1,'anchors':[{'sample':0,'timeline_s':0},{'sample':2*SR,'timeline_s':2}]};
        for name,value in [('assets',{'hit':'ref.wav'}),('visual',self.v),('offsets',self.o),('clock',self.c)]:self.write(name,value)
        self.render('before',.56);self.render('after',.48)
    def tearDown(self):self.tmp.cleanup()
    def write(self,name,value):(self.p/(name+'.json')).write_text(json.dumps(value))
    def render(self,name,start,extra=None,gain=1):
        x=np.zeros(2*SR,dtype='float32');k=round(start*SR);x[k:k+len(self.ref)]=gain*self.ref
        if extra is not None:k=round(extra*SR);x[k:k+len(self.ref)]=self.ref
        wavfile.write(self.p/(name+'.wav'),SR,x)
    def get(self,name):return plan(self.scope,name+'.wav','assets.json','visual.json','offsets.json','clock.json')
    def ver(self,b='before',a='after'):return verify(self.scope,b+'.wav',a+'.wav','assets.json','visual.json','offsets.json','clock.json','clock.json')
    def test_signed_correction(self):
        r=self.get('before');self.assertEqual(r['decision'],'propose_shifts');self.assertAlmostEqual(r['events'][0]['suggested_shift_ms'],-80,delta=.1)
    def test_independent_after(self):
        r=self.ver();self.assertEqual(r['decision'],'timing_pass_candidate');self.assertAlmostEqual(r['events'][0]['after_error_ms'],0,delta=.1)
    def test_same_file(self):self.assertEqual(self.ver('before','before')['decision'],'reanalyze')
    def test_same_pcm_different_container(self):
        from scipy.io import wavfile
        sr,x=wavfile.read(self.p/'before.wav');wavfile.write(self.p/'copy.wav',sr,x.astype('float64'))
        self.assertNotEqual((self.p/'before.wav').read_bytes(),(self.p/'copy.wav').read_bytes());self.assertEqual(self.ver('before','copy')['decision'],'reanalyze')
    def test_cli(self):
        q=subprocess.run([sys.executable,'nativeear_v13.py','--root',str(self.p),'plan','before.wav','--clock','clock.json','--assets','assets.json','--visual','visual.json','--offsets','offsets.json'],capture_output=True,text=True,check=True,timeout=30);self.assertEqual(json.loads(q.stdout)['decision'],'propose_shifts')
    def test_extra_and_ambiguous(self):
        self.render('extra',.48,1.3);self.assertEqual(self.get('extra')['decision'],'manual_review');self.assertEqual(self.ver(a='extra')['decision'],'manual_review')
        self.render('ambig',.48,.65);self.assertEqual(self.get('ambig')['events'][0]['reason'],'ambiguous match')
    def test_clock_gap(self):
        self.c['anchors'][0]['sample']=100;self.c['anchors'][0]['timeline_s']=100/SR;self.write('clock',self.c);self.assertEqual(self.get('before')['decision'],'reanalyze')
    def test_uncertainty(self):
        self.v['contacts'][0]['uncertainty_ms']=20;self.write('visual',self.v);self.assertEqual(self.get('before')['decision'],'manual_review')
    def test_missing_reference_is_not_absence(self):
        self.write('assets',{});r=self.get('before');self.assertEqual(r['decision'],'manual_review');self.assertIn('unavailable',r['events'][0]['reason'])
    def test_clipping(self):
        self.render('loud',.48,gain=10);self.assertIn('new clipping/peak risk',self.ver(a='loud')['issues'])
    def test_scope_and_invalid_intent(self):
        with self.assertRaises(ValueError):plan(self.scope,'../outside.wav','assets.json','visual.json','offsets.json','clock.json')
        self.v['contacts'][0]['time_s']=2;self.write('visual',self.v);self.assertRaises(ValueError,self.get,'before')
    def test_truncated_search(self):
        ob={'reference_hits':[{'asset':'hit','start_s':.56,'similarity':.99,'rate':1}],'reference_search_truncated':True};r=plan_from_observations(ob,self.v,self.o,self.c['anchors'],SR,2*SR,{'hit':.1},1);self.assertEqual(r['decision'],'manual_review')
    def test_mcp_isolated_roundtrip(self):
        messages=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='plan_edit_timing',arguments=dict(media='before.wav',assets='assets.json',visual='visual.json',offsets='offsets.json',clock='clock.json')))]
        p=subprocess.run([sys.executable,'mcp_local.py','--root',str(self.p),'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30);r=json.loads(p.stdout.splitlines()[1])['result'];self.assertFalse(r['isError']);self.assertEqual(json.loads(r['content'][0]['text'])['decision'],'propose_shifts')
class Production(unittest.TestCase):
    def test_model_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';np.savez(p,x=np.ones(10),labels=np.array(['a','b']));self.assertEqual(check_model(p),p)
            np.savez(p,x=np.array([{}],dtype=object));self.assertRaises(ValueError,check_model,p)
            with zipfile.ZipFile(p,'w') as z:z.writestr('../bad.npy','oops')
            self.assertRaises(ValueError,check_model,p)
    def test_bad_header(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';b=io.BytesIO();np.lib.format.write_array_header_1_0(b,{'descr':'<f8','fortran_order':False,'shape':(1000000000,)})
            with zipfile.ZipFile(p,'w') as z:z.writestr('x.npy',b.getvalue())
            self.assertRaises(ValueError,check_model,p)
    def test_worker_timeout(self):
        from unittest.mock import patch
        with patch('production_v13.subprocess.run',side_effect=subprocess.TimeoutExpired('worker',1)):
            with self.assertRaisesRegex(ValueError,'timed out'):isolated_call([Path('.')],'review_audio',{},'2025-11-25',False,timeout=1)
    def test_threads_and_isolated_error(self):
        self.assertEqual(worker_env(2)['OPENBLAS_NUM_THREADS'],'2');self.assertRaises(ValueError,worker_env,0)
        with tempfile.TemporaryDirectory() as d:
            r=isolated_call([Path(d)],'review_audio',{'media':'../missing.wav'},'2025-11-25',False,timeout=20);self.assertTrue(r['isError'])
if __name__=='__main__':unittest.main()
