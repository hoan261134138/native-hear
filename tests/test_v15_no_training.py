import json, os, sys, tempfile, time, threading, unittest, subprocess
from pathlib import Path
import numpy as np
from runtime_v15 import Limits,run_bounded,bounded_call,memory_backend
from model_catalog_v15 import inspect_model
from runtime_doctor_v15 import diagnostics

class Runtime(unittest.TestCase):
    def run_code(self,code,limits=Limits(),cancel=None,payload=b''):
        return run_bounded([sys.executable,'-c',code],payload,limits,cancel)
    def test_limit_validation(self):
        for kw in ({'timeout':0},{'threads':0},{'memory_mib':1},{'output_bytes':0},{'input_bytes':2**21}):
            with self.assertRaises(ValueError):Limits(**kw)
    def test_bounded_roundtrip(self):
        self.assertEqual(self.run_code('import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())',payload=b'hello'),b'hello')
    def test_input_limit(self):
        with self.assertRaisesRegex(ValueError,'input'):self.run_code('raise SystemExit(99)',Limits(input_bytes=4),payload=b'12345')
    def test_output_limit(self):
        with self.assertRaisesRegex(ValueError,'output'):self.run_code('import sys;sys.stdout.buffer.write(b"a"*1000000);sys.stdout.flush()',Limits(output_bytes=1000))
    def test_timeout(self):
        with self.assertRaisesRegex(ValueError,'timed out'):self.run_code('import time;time.sleep(10)',Limits(timeout=.2))
    def test_cancellation(self):
        e=threading.Event();timer=threading.Timer(.2,e.set);timer.start()
        try:
            with self.assertRaisesRegex(ValueError,'cancelled'):self.run_code('import time;time.sleep(10)',Limits(timeout=10),e)
        finally:timer.cancel();timer.join()
    def test_process_failure(self):
        with self.assertRaisesRegex(ValueError,'failed'):self.run_code('raise SystemExit(5)')
    @unittest.skipUnless(os.name=='posix','POSIX process group fixture')
    def test_child_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            flag=Path(d)/'child_completed'
            child=f'import time;from pathlib import Path;time.sleep(1.0);Path({str(flag)!r}).touch()'
            parent=f'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",{child!r}]);time.sleep(10)'
            with self.assertRaisesRegex(ValueError,'timed out'):self.run_code(parent,Limits(timeout=.25))
            time.sleep(1.1);self.assertFalse(flag.exists())
    def test_mcp_cancellation(self):
        with tempfile.TemporaryDirectory() as d:
            messages=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='map_capture_clock',arguments=dict(sample=16000,sample_rate=16000,anchor_sample=0,anchor_timeline_s=2))),dict(jsonrpc='2.0',method='notifications/cancelled',params={'requestId':2}),dict(jsonrpc='2.0',id=3,method='ping')]
            proc=subprocess.run([sys.executable,'mcp_local.py','--root',d,'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30)
            replies={q['id']:q for q in map(json.loads,proc.stdout.splitlines())};self.assertEqual(replies[3]['result'],{});self.assertTrue(replies[2]['result']['isError']);self.assertIn('cancelled',replies[2]['result']['content'][0]['text'])
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            r=diagnostics([d],Limits(timeout=20),True);self.assertTrue(r['smoke']['passed'],r['smoke']);self.assertFalse(r['runtime']['training_performed'])
    @unittest.skipUnless(os.name=='posix' and memory_backend()!='unsupported','POSIX virtual-address cap')
    def test_memory_limit_blocks_oversized_allocation(self):
        code="from runtime_v15 import apply_worker_memory_limit; apply_worker_memory_limit(256)\ntry: b=bytearray(512*1024*1024)\nexcept MemoryError: print('blocked')\nelse: print('allowed')"
        self.assertEqual(self.run_code(code,Limits(timeout=10)).strip(),b'blocked')
    @unittest.skipUnless(os.name=='posix' and memory_backend()!='unsupported','POSIX virtual-address cap')
    def test_worker_memory_cap(self):
        with tempfile.TemporaryDirectory() as d:
            r=bounded_call([d],'map_capture_clock',{'sample':16000,'sample_rate':16000,'anchor_sample':0,'anchor_timeline_s':2},'2025-11-25',False,Limits(timeout=20,memory_mib=2048));self.assertFalse(r.get('isError'),r)

class Catalog(unittest.TestCase):
    def test_legacy_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';np.savez(p,**{'_metadata':np.array(json.dumps({'format':1,'kind':'events','labels':['dog']})),'weight':np.zeros(1)})
            r=inspect_model(p,'events-v4');self.assertEqual(r['label_count'],1);self.assertFalse(r['training_verified']);self.assertRaises(ValueError,inspect_model,p,'token-v10')
    def test_token_family(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';np.savez(p,metadata=np.array(json.dumps({'format':'nativeear-token-v10','origin':'local'})),codebook=np.zeros((4,2)),state_test=np.ones(1));self.assertEqual(inspect_model(p)['family'],'token-v10')
    def test_unknown_family(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';np.savez(p,x=np.ones(1));self.assertRaises(ValueError,inspect_model,p)
    def test_mcp_catalog(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';np.savez(p,metadata=np.array(json.dumps({'format':'nativeear-separator-v11'})),state_test=np.ones(1));r=bounded_call([d],'inspect_model_compatibility',{'model':'m.npz'},'2025-11-25',False,Limits(timeout=20));self.assertFalse(r['isError']);self.assertEqual(json.loads(r['content'][0]['text'])['family'],'separator-v11')
if __name__=='__main__':unittest.main()
