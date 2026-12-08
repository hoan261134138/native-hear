import json,tempfile,unittest,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from music_v11 import track_rhythm
from perception_v11 import loudness,spatial,impact_profile,masking_estimate
from nativeear_v11 import separate_array,separation_file,load_separator,perception_file

SR=16000

def tone(f=1000,amp=.1,seconds=1):return amp*np.sin(2*np.pi*f*np.arange(round(SR*seconds))/SR)
def clicks(times,seconds):
    x=np.zeros(round(SR*seconds));rng=np.random.default_rng(42)
    for t in times:
        i=round(t*SR);x[i:i+120]=rng.normal(0,.3,120)*np.hanning(120)
    return x

class Music(unittest.TestCase):
    def test_constant_pulse(self):
        times=np.arange(.3,9.9,.5);r=track_rhythm(clicks(times,10),SR);self.assertEqual(len(r['beat_candidates_s']),len(times));self.assertLess(max(abs(np.array(r['beat_candidates_s'])-times)),.015);self.assertAlmostEqual(r['median_bpm'],120,places=1);self.assertFalse(r['downbeats_verified'])
    def test_variable_pulse(self):
        times=np.r_[np.arange(.3,7,.6),np.arange(7.5,14.8,.4)];r=track_rhythm(clicks(times,15),SR);self.assertGreaterEqual(len(r['beat_candidates_s']),len(times)-3);early=[p['bpm'] for p in r['local_bpm'] if p['end_s']<6];late=[p['bpm'] for p in r['local_bpm'] if p['start_s']>9];self.assertAlmostEqual(np.median(early),100,delta=4);self.assertAlmostEqual(np.median(late),150,delta=4)
    def test_silence_and_short(self):
        for x in [np.zeros(SR*3),tone(seconds=.5)]:self.assertIsNone(track_rhythm(x,SR)['median_bpm'])
    def test_pure_tone_abstains(self):self.assertIsNone(track_rhythm(tone(seconds=4),SR)['median_bpm'])
class Perception(unittest.TestCase):
    def test_loudness_gain(self):
        a=loudness(tone(),SR);b=loudness(tone(amp=.2),SR);self.assertAlmostEqual(b['integrated_lufs_estimate']-a['integrated_lufs_estimate'],20*np.log10(2),places=6);self.assertAlmostEqual(a['integrated_lufs_estimate'],-23,delta=.1);self.assertGreaterEqual(a['oversampled_peak_dbtp_estimate'],a['sample_peak_dbfs'])
    def test_loudness_stereo_and_silence(self):
        a=tone();mono=loudness(a,SR);st=loudness(np.column_stack([a,a]),SR);self.assertAlmostEqual(st['integrated_lufs_estimate']-mono['integrated_lufs_estimate'],10*np.log10(2),places=6);self.assertIsNone(loudness(np.zeros(SR),SR)['integrated_lufs_estimate']);self.assertIsNone(loudness(a[:100],SR)['integrated_lufs_estimate'])
    def test_interchannel_delay(self):
        a=np.random.default_rng(7).normal(0,.1,SR);b=np.r_[np.zeros(48),a[:-48]];self.assertAlmostEqual(spatial(np.column_stack([a,b]),SR)['interchannel_delay_ms'],3,places=3);self.assertAlmostEqual(spatial(np.column_stack([b,a]),SR)['interchannel_delay_ms'],-3,places=3)
    def test_phase_and_mono(self):
        a=tone();r=spatial(np.column_stack([a,-a]),SR);self.assertAlmostEqual(r['zero_lag_correlation'],-1);self.assertAlmostEqual(r['mono_energy_ratio'],0);self.assertIsNone(spatial(a,SR)['interchannel_delay_ms']);self.assertIsNone(spatial(np.column_stack([a,np.zeros_like(a)]),SR)['interchannel_delay_ms'])
    def test_masking_proxy(self):
        a=tone();same=masking_estimate(a,a,SR);other=masking_estimate(a,tone(4000),SR);self.assertGreater(same['overlap_proxy'],other['overlap_proxy']+.3);self.assertIsNone(masking_estimate(a*0,a,SR)['overlap_proxy']);self.assertRaises(ValueError,masking_estimate,a,a[:-1],SR)
    def test_impact_bounds(self):
        x=clicks([.5],1);r=impact_profile(x,SR);self.assertAlmostEqual(r['peak_time_s'],.5,delta=.015);self.assertGreater(r['crest_db'],10);self.assertEqual(impact_profile(x*0,SR)['status'],'silence')
class Separation(unittest.TestCase):
    def test_hpss_phase_and_sum(self):
        x=tone()+clicks([.3,.7],1);a=np.column_stack([x,-x]);s,l,m=separate_array(a,SR);np.testing.assert_allclose(s.sum(0),a,atol=1e-10);np.testing.assert_allclose(s[:,:,0],-s[:,:,1],atol=1e-10);self.assertEqual(l,['harmonic_candidate','percussive_candidate'])
    def test_model_fixture_and_export(self):
        import torch
        from ear_v4 import Separator
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);m=Separator(2)
            with torch.no_grad():
                for v in m.parameters():v.zero_()
            np.savez(p/'model.npz',metadata=np.array(json.dumps(dict(format='nativeear-separator-v11',origin='local',sources=2))),**{'state_'+k:v.numpy() for k,v in m.state_dict().items()});a=tone(seconds=.2);wavfile.write(p/'in.wav',SR,np.column_stack([a,-a]).astype('float32'));r=separation_file(p/'in.wav',p/'model.npz',p/'out');self.assertLess(r['reconstruction_max_error'],1e-6);self.assertFalse(r['semantic_training_verified']);_,s1=wavfile.read(p/'out/source_01.wav');np.testing.assert_allclose(s1[:,0],a/2,atol=1e-6);self.assertRaises(FileExistsError,separation_file,p/'in.wav',None,p/'out')
    def test_bad_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bad.npz';np.savez(p,metadata=np.array('{}'));self.assertRaises(ValueError,load_separator,p)
    def test_short_hpss(self):
        a=np.array([.2]);s,_,_=separate_array(a,SR);np.testing.assert_allclose(s.sum(0).ravel(),a)
    def test_mcp_scope_and_calls(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);wavfile.write(p/'a.wav',SR,clicks(np.arange(.3,3.8,.5),4).astype('float32'));messages=[dict(jsonrpc='2.0',id=1,method='initialize',params={'protocolVersion':'2025-11-25'}),dict(jsonrpc='2.0',method='notifications/initialized')]
            for i,(name,args) in enumerate([('analyze_music_rhythm',{'media':'a.wav'}),('measure_perception',{'media':'a.wav'}),('inspect_source_candidates',{'media':'a.wav'}),('measure_perception',{'media':'../outside.wav'})],2):messages.append(dict(jsonrpc='2.0',id=i,method='tools/call',params=dict(name=name,arguments=args)))
            q=subprocess.run([sys.executable,'mcp_local.py','--root',td],input='\n'.join(map(json.dumps,messages))+'\n',text=True,capture_output=True,check=True,timeout=30);r=[json.loads(i) for i in q.stdout.splitlines()];self.assertEqual([v['result']['isError'] for v in r[1:]],[False,False,False,True])
if __name__=='__main__':unittest.main()
