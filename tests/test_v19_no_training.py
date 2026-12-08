import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
from graph_v19 import Graph,TransformCache
from deployment import Scope
from integrated_v14 import review
from perception_v11 import impact_profile,masking_estimate,_resample
from nativeear_v5 import decode_media

class GraphChecks(unittest.TestCase):
    def test_dependency_reuse_and_lazy(self):
        g=Graph().add('a',(),lambda:2).add('b',('a',),lambda x:x+1).add('c',('a','b'),lambda x,y:x+y).add('unused',(),lambda:1/0)
        self.assertEqual(g.get('c'),5);self.assertEqual(g.report()['not_requested'],['unused']);self.assertEqual(g.hits,1)
        self.assertNotIn('released_stages',g.report())
    def test_missing_and_cycle(self):
        g=Graph().add('a',('b',),lambda x:x);self.assertRaises(ValueError,g.get,'a');g.add('b',('a',),lambda x:x);self.assertRaises(ValueError,g.get,'a')
    def test_failure_not_cached(self):
        g=Graph().add('bad',(),lambda:1/0);self.assertRaises(ZeroDivisionError,g.get,'bad');self.assertEqual(g.report()['executed'],[])
    def test_explicit_run_releases_after_last_consumer(self):
        source=np.arange(128,dtype=np.float32)
        g=(Graph().add('pcm',(),lambda:source)
           .add('left',('pcm',),lambda x:x+1)
           .add('right',('pcm',),lambda x:x+2)
           .add('mix',('left','right'),lambda a,b:a+b))
        np.testing.assert_array_equal(g.run('mix')['mix'],source*2+3)
        self.assertEqual(set(g._values),{'mix'})
        self.assertEqual(set(g.report()['released_stages']),{'pcm','left','right'})
        self.assertEqual(g.report()['currently_retained_stages'],['mix'])
    def test_explicit_run_retains_requested_shared_output(self):
        source=np.arange(8,dtype=np.float32)
        g=Graph().add('pcm',(),lambda:source).add('view',('pcm',),lambda x:x[::2])
        result=g.run('view',retain=('pcm',))
        np.testing.assert_array_equal(result['view'],source[::2])
        self.assertEqual(set(g._values),{'pcm','view'})
    def test_explicit_run_handles_previously_cached_stages(self):
        source=np.arange(8,dtype=np.float32)
        g=(Graph().add('pcm',(),lambda:source)
           .add('left',('pcm',),lambda x:x+1)
           .add('right',('pcm',),lambda x:x+2))
        previous=g.get('left')
        np.testing.assert_array_equal(g.run('right')['right'],source+2)
        np.testing.assert_array_equal(g.get('left'),previous)
    def test_graph_report_deduplicates_nested_numpy_views(self):
        payload=np.arange(100,dtype=np.float32).tobytes()
        g=Graph().add('pcm',(),lambda:np.frombuffer(payload,dtype=np.float32))
        g.add('summary',('pcm',),lambda a:{'samples':a[::2].view()})
        g.get('summary');report=g.report()
        self.assertEqual(report['retained_numpy_bytes'],len(payload))
        self.assertEqual(report['retained_numpy_allocations'],1)
        self.assertEqual(report['numpy_bytes_by_stage'],{'pcm':len(payload),'summary':len(payload)})
    def test_exact_cache(self):
        a=np.frombuffer(np.arange(20,dtype=float).tobytes(),dtype=float);c=TransformCache(1024);f=lambda x,s:x*2
        r=c.get(a,16000,('f',),f);self.assertIs(r,c.get(a,16000,('f',),f));self.assertEqual(c.hits,1);self.assertRaises(ValueError,r.setflags,write=True)
        b=np.frombuffer(a.tobytes(),dtype=float);c.get(b,16000,('f',),f);self.assertEqual(c.misses,2);c.get(a,48000,('f',),f);self.assertEqual(c.misses,3)
    def test_budget_and_mutable(self):
        a=np.arange(20,dtype=float);c=TransformCache(1);self.assertRaises(ValueError,c.get,a,16000,('x',),lambda x,s:x)
        b=a.view();b.setflags(write=False);self.assertRaises(ValueError,c.get,b,16000,('x',),lambda x,s:x)
        a=np.frombuffer(np.arange(20,dtype=float).tobytes(),dtype=float);c.get(a,16000,('x',),lambda x,s:x);self.assertEqual(c.report()['retained_bytes'],0)
    def test_budget_includes_source_and_transform_buffers(self):
        a=np.frombuffer(np.arange(20,dtype=float).tobytes(),dtype=float)
        c=TransformCache(a.nbytes+1)
        result=c.get(a,16000,('half',),lambda x,s:x[::2])
        self.assertEqual(result.size,10)
        self.assertEqual(c.report()['entries'],0)
        self.assertEqual(c.report()['retained_bytes'],0)
        c=TransformCache(a.nbytes*2)
        c.get(a,16000,('half',),lambda x,s:x[::2])
        self.assertEqual(c.report()['retained_input_bytes'],a.nbytes)
        self.assertEqual(c.report()['retained_transform_bytes'],a.nbytes//2)
        self.assertLessEqual(c.report()['retained_bytes'],c.report()['budget_bytes'])
    def test_rejects_reversible_readonly_input(self):
        a=np.arange(20,dtype=float);a.setflags(write=False)
        c=TransformCache(1024)
        self.assertRaisesRegex(ValueError,'immutable bytes',c.get,a,16000,('x',),lambda x,s:x)
    def test_review_parity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=48000;t=np.arange(sr)/sr;x=np.column_stack([.2*np.sin(t*440*2*np.pi),.1*np.cos(t*330*2*np.pi)]).astype('float32');wavfile.write(p/'a.wav',sr,x);wavfile.write(p/'b.wav',sr,x*.2)
            with patch('integrated_v14._resample',wraps=_resample) as call:r=review(Scope([p]),'a.wav',background='b.wav')
            a,sr=decode_media(p/'a.wav');b,_=decode_media(p/'b.wav');self.assertEqual(r['perception']['impact'],impact_profile(a,sr));self.assertEqual(r['perception']['masking'],masking_estimate(a,b,sr));self.assertEqual(call.call_count,1);self.assertIn('resample_16k',r['dependency_graph']['executed']);self.assertFalse(r['acoustic_language']['semantic_recognition_available']);json.dumps(r,allow_nan=False)

    def test_integrated_complex_onset_evidence_is_opt_in_and_json_safe(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=16000;t=np.arange(sr)/sr
            x=(.2*np.sin(2*np.pi*330*t)).astype(np.float32)
            x[sr//2:sr//2+sr//200]+=.03
            wavfile.write(p/'tone.wav',sr,x)
            scope=Scope([p])
            baseline=review(scope,'tone.wav')
            with_phase=review(scope,'tone.wav',include_complex_evidence=True)
            with_prcs=review(scope,'tone.wav',include_prcs_evidence=True)
            self.assertNotIn('complex_onset_evidence',baseline)
            self.assertNotIn('prcs_evidence',baseline)
            self.assertNotIn('prcs_evidence',baseline['capability_profile'])
            self.assertEqual(
                with_phase['capability_profile']['complex_onset_evidence'],
                'executed',
            )
            phase=with_phase['complex_onset_evidence']
            self.assertEqual(phase['sample_rate'],sr)
            self.assertEqual(phase['channels'],1)
            self.assertEqual(len(phase['frame_times_s']),len(phase['onset_strength']))
            self.assertEqual(len(phase['frame_times_s']),len(phase['valid_frame']))
            self.assertEqual(
                baseline['observations']['unclassified_attacks_s'],
                with_phase['observations']['unclassified_attacks_s'],
            )
            json.dumps(with_phase,allow_nan=False)
            self.assertEqual(
                with_prcs['capability_profile']['prcs_evidence'],
                'executed',
            )
            self.assertTrue(with_prcs['prcs_evidence']['summary_only'])
            self.assertEqual(
                with_prcs['prcs_evidence']['sample_rate'],
                sr,
            )
            json.dumps(with_prcs,allow_nan=False)

class SharedMono(unittest.TestCase):
    def test_exact_frontends(self):
        import torch
        from acoustic_v7 import describe as spectral
        from auditory_v9 import describe as auditory
        from recognition_v8 import frontend
        from token_v10 import waveform
        from mono_v19 import mono_base
        rng=np.random.default_rng(42)
        for sr in (16000,44100,48000):
            x=rng.normal(0,.1,(sr//5,2));x[:,1]=-x[:,0]
            for a in (x,x[:,0],x*1e-10):
                b=mono_base(a,sr)
                for f in (spectral,auditory):
                    old,new=f(a,sr),f(a,sr,_mono=b)
                    if old is None:self.assertIsNone(new)
                    else:np.testing.assert_array_equal(old,new)
                old,new=frontend(a,sr),frontend(a,sr,_mono=b)
                if old is None:self.assertIsNone(new)
                else:self.assertTrue(torch.equal(old,new))
                self.assertTrue(torch.equal(waveform(a,sr),waveform(a,sr,_mono=b)))
                self.assertRaises(ValueError,b.samples.setflags,write=True)

    def test_integrated_shared_mono_with_all_checkpoints(self):
        import torch
        from recognition_v8 import ClipNet
        from token_v10 import AcousticTokenizer
        from acoustic_v7 import describe as spectral
        from auditory_v9 import describe as auditory
        from nativeear_v8 import classify_array as neural_predict
        from nativeear_v9 import classify_array as fusion_predict
        from nativeear_v10 import load_token_model
        from token_v10 import token_report
        from mono_v19 import mono_base
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);sr=16000;x=(.2*np.sin(np.arange(sr//2)*2*np.pi*440/sr)).astype('float32');wavfile.write(p/'a.wav',sr,x)
            a,sr=decode_media(p/'a.wav');m=ClipNet(2).eval();meta=dict(labels=['a','b'],temperature=1.,q=.8,alpha=.1,trainer='untrained fixture');np.savez(p/'n.npz',metadata=np.array(json.dumps(meta)),**{k:v.numpy() for k,v in m.state_dict().items()})
            dims=[len(spectral(a,sr)),len(auditory(a,sr))];meta=dict(labels=['a','b'],weights=[.4,.4,.2],temperature=1.,q=.8,alpha=.1,distance_cutoff=5.);arrays={}
            for i,dim in enumerate([dims[0],dims[1],dims[1]]):
                v=dict(mean=np.zeros(dim),sd=np.ones(dim),z=np.stack([np.zeros(dim),np.ones(dim)]));v.update(dict(coef=np.eye(2),gamma=np.array(1.),alpha=np.array(.3)) if i<2 else dict(ids=np.arange(2)));arrays.update({f'm{i}_{k}':v for k,v in v.items()})
            np.savez(p/'f.npz',metadata=np.array(json.dumps(meta)),**arrays)
            m=AcousticTokenizer(8,8).eval();meta=dict(format='nativeear-token-v10',origin='local',bands=8,dim=8);np.savez(p/'t.npz',metadata=np.array(json.dumps(meta)),codebook=np.eye(8)[:4].astype('float32'),**{'state_'+k:v.numpy() for k,v in m.state_dict().items()})
            with patch('integrated_v14.mono_base',wraps=mono_base) as f:r=review(Scope([p]),'a.wav',fusion_model='f.npz',neural_model='n.npz',token_model='t.npz');self.assertEqual(f.call_count,1)
            self.assertEqual(r['clip_predictions']['neural'],neural_predict(a,sr,p/'n.npz'));self.assertEqual(r['clip_predictions']['fusion'],fusion_predict(a,sr,p/'f.npz'));m,c,_=load_token_model(p/'t.npz');expected=token_report(m,a,sr,c);self.assertEqual({k:r['tokens'][k] for k in expected},expected);self.assertFalse(r['tokens']['semantic_training_verified'])

class NeuralInterfaces(unittest.TestCase):
    def test_dual_encoder_forward_only(self):
        import torch
        from alignment_v19 import AudioTextEncoder,describe_availability
        torch.set_num_threads(2);m=AudioTextEncoder(16,16,8).eval()
        with torch.inference_mode():a,b=m(torch.zeros(2,1600),torch.tensor([[1,2,0],[3,4,5]]))
        self.assertEqual(a.shape,(2,16));self.assertEqual(b.shape,(2,16));self.assertTrue(torch.isfinite(a).all());self.assertFalse(describe_availability()['semantic_recognition_available'])
    def test_fixed_pair_objective(self):
        import torch
        from alignment_v19 import paired_objective
        with torch.inference_mode():self.assertLess(float(paired_objective(torch.eye(3),torch.eye(3),torch.eye(3,dtype=torch.bool))),.001)
    def test_teacher_contract_no_fit(self):
        import torch
        from token_v10 import AcousticTokenizer,MaskedTokenPredictor
        from token_objective_v19 import masked_teacher_objective
        student=AcousticTokenizer(8,8).eval();teacher=AcousticTokenizer(8,8).eval().requires_grad_(False);predictor=MaskedTokenPredictor(8,4).eval();wave=torch.zeros(1,1600);centers=torch.eye(8)[:4];mask=torch.tensor([[False,True,False,False,False,False,False,False]])
        with torch.inference_mode():self.assertTrue(torch.isfinite(masked_teacher_objective(student,predictor,teacher,wave,centers,mask)));self.assertRaises(ValueError,masked_teacher_objective,student,predictor,student,wave,centers,mask)
if __name__=='__main__':unittest.main()
