import json,tempfile,unittest,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile
from token_v10 import AuditoryFrontend,AcousticTokenizer,MaskedTokenPredictor,quantize,masked_objective,waveform,token_report
from openset_v10 import apply_gate,evaluate_gate,upper_rate
from nativeear_v10 import inspect_tokens,classify_open

class TestV10(unittest.TestCase):
    def test_bank(self):
        m=AuditoryFrontend();b=m.bank();c,w=m.parameters_hz();self.assertEqual(tuple(b.shape),(32,257));self.assertTrue(torch.allclose(b.sum(1),torch.ones(32)));self.assertTrue(torch.all((c>40)&(c<7560)));self.assertTrue(torch.all(w>30))
    def test_tone(self):
        m=AuditoryFrontend();y=torch.sin(2*torch.pi*800*torch.arange(16000)/16000);a=m(y[None]);c,_=m.parameters_hz();self.assertLess(abs(float(c[a.mean((0,1)).argmax()].detach())-800),200)
    def test_short_and_stereo(self):
        y=np.sin(2*np.pi*440*np.arange(20)/16000);self.assertTrue(torch.equal(waveform(y,16000),waveform(np.column_stack([y,-y]),16000)));m=AcousticTokenizer();self.assertEqual(m(waveform(y,16000)[None]).shape,(1,1,48));self.assertTrue(torch.isfinite(m(torch.zeros(1,1))).all())
    def test_gradients_without_update(self):
        m=AcousticTokenizer();z=m(torch.sin(torch.arange(3200)[None]*.1));c=torch.eye(48)[:4];p=MaskedTokenPredictor(48,4);mask=torch.zeros(z.shape[:2],dtype=torch.bool);mask[:,4:8]=True
        # Differentiate once for numerical verification, no optimizer, no parameter updates.
        loss=masked_objective(p,z,c,mask);g=torch.autograd.grad(loss,m.front.center_raw)[0];self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.abs().sum()),0)
    def test_quantization(self):
        c=torch.eye(3);ids,d=quantize(c[None],c);self.assertEqual(ids.tolist(),[[0,1,2]]);self.assertTrue(torch.allclose(d,torch.zeros_like(d)))
        with self.assertRaises(ValueError):quantize(c[None],torch.zeros(3,3))
    def test_report_silence(self):
        m=AcousticTokenizer();self.assertEqual(token_report(m,np.zeros(50),16000,torch.eye(48)[:3])['status'],'silence')
    def test_gate(self):
        g=dict(min_probability=.8,min_margin=.5,max_distance=.4);p=[[.9,.1],[.6,.4],[.95,.05]];self.assertEqual(apply_gate(p,[.1,.1,.8],g).tolist(),[True,False,False]);r=evaluate_gate(p,[.1,.1,.8],[0,0,1],[[.9,.1],[.6,.4]],[.8,.1],g);self.assertEqual(r['unknown_false_accepts'],0);self.assertAlmostEqual(r['known_coverage'],1/3);self.assertGreater(r['unknown_false_accept_upper_95'],.5)
    def test_statistics(self):
        self.assertAlmostEqual(upper_rate(0,59),1-.05**(1/59));self.assertEqual(upper_rate(4,4),1)
    def test_validation(self):
        with self.assertRaises(ValueError):apply_gate([[.9,.9]],[0],dict(min_probability=.8,min_margin=.5,max_distance=.4))
        with self.assertRaises(ValueError):AuditoryFrontend()(torch.tensor([[float('nan')]]))
    def test_token_mcp_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);m=AcousticTokenizer();c=torch.eye(48)[:4];np.savez(p/'fixture.npz',metadata=np.array(json.dumps(dict(format='nativeear-token-v10',origin='local',bands=32,dim=48))),codebook=c.numpy(),**{'state_'+k:v.numpy() for k,v in m.state_dict().items()});wavfile.write(p/'tone.wav',16000,(.2*np.sin(np.arange(1600)*.2)).astype('float32'))
            r=inspect_tokens(p/'tone.wav',p/'fixture.npz');self.assertEqual(len(r['tokens']),8);self.assertFalse(r['semantic_training_verified']);self.assertAlmostEqual(r['tokens'][0]['center_s'],.0125)
            msgs=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='inspect_acoustic_tokens',arguments=dict(media='tone.wav',model='fixture.npz')))]
            r=subprocess.run([sys.executable,'mcp_local.py','--root',td],input='\n'.join(map(json.dumps,msgs))+'\n',text=True,capture_output=True,check=True,timeout=30);self.assertFalse(json.loads(r.stdout.splitlines()[-1])['result']['isError'])
    def test_gate_model_binding(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'m.npz').write_bytes(b'fixture');(p/'g.json').write_text(json.dumps(dict(format='nativeear-open-gate-v10',model_sha256='wrong')))
            with self.assertRaisesRegex(ValueError,'does not match'):classify_open('unused',p/'m.npz',p/'g.json')

class TestScene(unittest.TestCase):
    def test_shared_masks_stereo(self):
        from scene_v10 import shared_masks,stem_report
        class Fixed(torch.nn.Module):
            def forward(self,x):return torch.stack([x*0+.25,x*0+.75],dim=1)
        t=torch.arange(1600)*.1;x=torch.stack([t.sin(),-t.sin()]);s=shared_masks(x,Fixed());self.assertEqual(tuple(s.shape),(2,2,1600));self.assertTrue(torch.allclose(s[0],x*.25,atol=2e-6));self.assertTrue(torch.allclose(s[:,0],-s[:,1],atol=1e-6));self.assertLess(stem_report(x.numpy(),s.numpy())['reconstruction_max_error'],1e-6)
    def test_pit_invariant(self):
        from scene_v10 import pit_loss
        t=torch.arange(1600)*.1;s=torch.stack([t.sin(),(t*2).cos()]);a=pit_loss(s,s);b=pit_loss(s.flip(0),s);self.assertAlmostEqual(float(a),float(b),places=4)
    def test_mixit_objective_forward(self):
        from scene_v10 import mixture_pair_objective
        class Fixed(torch.nn.Module):
            def forward(self,x):return torch.stack([x*0+.5,x*0+.5],dim=1)
        t=torch.arange(1600)*.1;s=t.sin();v=mixture_pair_objective(Fixed(),s,s);self.assertLess(float(v),1e-10)
if __name__=='__main__':unittest.main()
