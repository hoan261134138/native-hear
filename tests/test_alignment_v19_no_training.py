import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from deployment import Scope
from nativeear_v19 import candidate_rank,load_alignment
from mcp_local import Server

class AlignmentArtifact(unittest.TestCase):
    def test_explicit_artifact(self):
        import torch
        from alignment_v19 import AudioTextEncoder
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);scope=Scope([p]);wavfile.write(p/'a.wav',16000,np.sin(np.arange(1600)*.1).astype('float32'));(p/'c.json').write_text(json.dumps(['dog bark','unseen words','rain']));m=AudioTextEncoder(5,8,8).eval();meta=dict(format='nativeear-audio-text-v19',origin='local',dim=8,bands=8,vocabulary=['<pad>','<unk>','dog','bark','rain']);arrays={'state_'+k:v.numpy() for k,v in m.state_dict().items()};np.savez(p/'m.npz',metadata=np.array(json.dumps(meta)),**arrays)
            r=candidate_rank(scope,'a.wav','c.json');self.assertEqual(r['status'],'checkpoint_required');r=candidate_rank(scope,'a.wav','c.json','m.npz');self.assertEqual(r['label'],'unknown');self.assertEqual(r['status'],'unverified_candidate_scores');self.assertIsNone(r['scores'][-1]['cosine_similarity']);self.assertFalse(r['semantic_training_verified']);self.assertEqual(len(r['scores']),3)
            s=Server(scope);s.version='2025-11-25';out=s.call('rank_audio_text_candidates',{'media':'a.wav','candidates':'c.json','model':'m.npz'});self.assertEqual(json.loads(out['content'][0]['text']),r)
            arrays.pop(next(iter(arrays)));np.savez(p/'bad.npz',metadata=np.array(json.dumps(meta)),**arrays);self.assertRaises(ValueError,load_alignment,p/'bad.npz')
if __name__=='__main__':unittest.main()
