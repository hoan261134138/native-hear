import json,tempfile,subprocess,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
from polyphony_v17 import evidence_graph, MAX_EVENTS
from deployment import Scope
from integrated_v14 import review
from nativeear_v5 import decode_media,review_array
from advanced import spectral_attacks,rhythm_grid,_rhythm_grid_from_attacks
from music_v11 import track_rhythm,_track_rhythm_from_attacks


def obs(hits=(),fps=(),learned=(),attacks=(),truncated=False):
    return dict(reference_hits=list(hits),fingerprint_candidates=list(fps),learned={'events':list(learned)},unclassified_attacks_s=list(attacks),reference_search_truncated=truncated)
def hit(label,t,e):return dict(asset=label,start_s=t,end_s=e,similarity=.9)
def fp(label,t):return dict(asset=label,start_s=t,coverage=.8)

class Graph(unittest.TestCase):
    def test_overlap_distinct(self):
        g=evidence_graph(obs([hit('a',.1,.5),hit('b',.12,.6)]),1);self.assertEqual(len(g['events']),2);self.assertEqual(g['peak_overlapping_interval_candidates'],2);self.assertIsNone(g['physical_source_count']);self.assertEqual(g['relations'][0]['relation'],'different_label_cooccurrence')
    def test_same_asset_unique_not_verified(self):
        g=evidence_graph(obs([hit('a',.2,.3)],[fp('a',.21)]),1);e=g['relations'][0];self.assertEqual(e['association_status'],'unique_candidate');self.assertFalse(e['same_physical_event_verified']);self.assertEqual(len(g['events']),2)
    def test_same_asset_ambiguous(self):
        g=evidence_graph(obs([hit('a',.2,.25),hit('a',.23,.29)],[fp('a',.22)]),1);e=[r for r in g['relations'] if 'association_status'in r];self.assertEqual(len(e),2);self.assertTrue(all(r['association_status']=='ambiguous_or_incomplete' for r in e))
    def test_no_namespace_collision(self):
        g=evidence_graph(obs([hit('dog',.2,.3)],learned=[dict(label='dog',start_s=.2,end_s=.3,score=.9)]),1);self.assertEqual(g['relations'][0]['relation'],'interval_overlap');self.assertNotEqual(g['events'][0]['namespace'],g['events'][1]['namespace'])
    def test_stems_and_unknown_duration(self):
        g=evidence_graph(obs(attacks=[.2]),1,{'s0':[.2],'s1':[.2]});self.assertEqual(len(g['events']),3);self.assertTrue(all(e['end_s'] is None for e in g['events']));self.assertIsNone(g['physical_source_count']);self.assertEqual(g['peak_overlapping_interval_candidates'],0)
    def test_duplicates_preserved(self):
        g=evidence_graph(obs(attacks=[.2,.2]),1);self.assertEqual(len(set(e['id'] for e in g['events'])),2);self.assertEqual(sum(e['exact_duplicate_candidate'] for e in g['events']),1)
    def test_truncation(self):
        g=evidence_graph(obs(attacks=[.2]*(MAX_EVENTS+1)),1);self.assertTrue(g['incomplete']);self.assertEqual(len(g['events']),MAX_EVENTS);self.assertGreater(g['truncation']['omitted_relations'],0)
    def test_halfopen_and_invalid(self):
        g=evidence_graph(obs([hit('a',.1,.3),hit('b',.3,.5)]),1);self.assertEqual(g['peak_overlapping_interval_candidates'],1);self.assertRaises(ValueError,evidence_graph,obs(attacks=[float('nan')]),1);self.assertRaises(ValueError,evidence_graph,obs([hit('a',.2,.1)]),1)

class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.scope=Scope([self.p]);self.sr=16000
        t=np.arange(self.sr*3)/self.sr; self.x=(.2*np.sin(2*np.pi*440*t)*(1+np.sin(2*np.pi*2*t))).astype('float32');wavfile.write(self.p/'mix.wav',self.sr,self.x)
    def tearDown(self):self.tmp.cleanup()
    def test_exact_transform_reuse(self):
        x,sr=decode_media(self.p/'mix.wav');d=spectral_attacks(x,sr);self.assertEqual(rhythm_grid(x,sr),_rhythm_grid_from_attacks(d));self.assertEqual(track_rhythm(x,sr),_track_rhythm_from_attacks(x,sr,d))
    def test_scene_integration_no_extra_mix_transform(self):
        with patch('integrated_v14.spectral_attacks',wraps=spectral_attacks) as integ,patch('nativeear_v5.spectral_attacks',wraps=spectral_attacks) as legacy:
            r=review(self.scope,'mix.wav');self.assertEqual(integ.call_count,1);self.assertEqual(legacy.call_count,0)
        x,sr=decode_media(self.p/'mix.wav');old=review_array(x,sr);self.assertEqual(r['legacy_acoustic_evidence']['rhythm'],old['rhythm']);self.assertEqual(r['observations'],old['observations']);self.assertEqual(r['rhythm'],track_rhythm(x,sr));self.assertEqual(r['runtime_profile']['media_decode_count'],1);json.dumps(r,allow_nan=False)
    def test_neural_array_file_parity(self):
        import torch
        from recognition_v8 import ClipNet
        from nativeear_v8 import classify_array,classify_file
        torch.set_num_threads(2);torch.manual_seed(4);m=ClipNet(2).eval();meta=dict(labels=['a','b'],temperature=1.,q=.8,alpha=.1,trainer='untrained fixture');p=self.p/'fixture.npz';np.savez(p,metadata=np.array(json.dumps(meta)),**{k:v.numpy() for k,v in m.state_dict().items()});x,sr=decode_media(self.p/'mix.wav');x.setflags(write=False);self.assertEqual(classify_file(self.p/'mix.wav',p),classify_array(x,sr,p))
    def test_fusion_array_file_parity(self):
        from nativeear_v9 import classify_array,classify_file
        from acoustic_v7 import describe as spectral
        from auditory_v9 import describe as auditory
        x,sr=decode_media(self.p/'mix.wav');dims=[len(spectral(x,sr)),len(auditory(x,sr))];meta=dict(labels=['a','b'],weights=[.4,.4,.2],temperature=1.,q=.8,alpha=.1,distance_cutoff=5.);a={}
        for i,d in enumerate([dims[0],dims[1],dims[1]]):
            v=dict(mean=np.zeros(d),sd=np.ones(d),z=np.stack([np.zeros(d),np.ones(d)]));v.update(dict(coef=np.eye(2),gamma=np.array(1.),alpha=np.array(.3)) if i<2 else dict(ids=np.arange(2)));a.update({f'm{i}_{k}':v for k,v in v.items()})
        p=self.p/'fusion.npz';np.savez(p,metadata=np.array(json.dumps(meta)),**a);x.setflags(write=False);self.assertEqual(classify_file(self.p/'mix.wav',p),classify_array(x,sr,p))
    def test_full_profile(self):
        r=review(self.scope,'mix.wav',profile='full');self.assertIn('source_candidates',r);c=r['capability_profile'];self.assertEqual(c['name'],'full');self.assertEqual(c['stem_analysis'],'executed');self.assertEqual(c['fingerprints'],'reference_assets_required');self.assertEqual(c['local_models']['neural'],'checkpoint_required');self.assertFalse(c['semantic_scene_verified']);self.assertRaises(ValueError,review,self.scope,'mix.wav',profile='bad')
    def test_actual_mcp_scene(self):
        msgs=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized'),dict(jsonrpc='2.0',id=2,method='tools/call',params=dict(name='inspect_acoustic_scene',arguments=dict(media='mix.wav',include_stems=False)))]
        p=subprocess.run([sys.executable,'mcp_local.py','--root',str(self.p),'--isolated','--timeout','20'],input='\n'.join(map(json.dumps,msgs))+'\n',text=True,capture_output=True,check=True,timeout=30);r=json.loads(p.stdout.splitlines()[-1])['result'];self.assertFalse(r['isError'],r);self.assertIsNone(json.loads(r['content'][0]['text'])['scene']['physical_source_count'])
if __name__=='__main__':unittest.main()
