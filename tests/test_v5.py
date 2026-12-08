import io,json,tempfile,unittest,subprocess,sys,shutil
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from nativeear_v5 import review_array,StreamReview,decode_media,compare_reports,read_pcm,review_file,stem_evidence
SR=16000

def fixture():
    ref=np.random.default_rng(17).normal(0,.12,(1600,1));mix=np.zeros((SR*3,1));mix[SR//2:SR//2+len(ref)]=ref;mix[SR*2:SR*2+len(ref)]=ref
    return mix,ref

def handoff(times):
    return {'project_metadata':{'video_parameters':{'frame_rate_fps':60}},'asset_manifest':{'hit':{'peak_transient_offset_sec':.01}},'events_timeline':[{'id':str(i),'sfx_asset_key':'hit','target_contact_time_sec':t} for i,t in enumerate(times)]}

class V5(unittest.TestCase):
    def test_blind_review_does_not_depend_on_timeline(self):
        x,r=fixture();a=review_array(x,SR,{'hit':r});b=review_array(x,SR,{'hit':r},handoff([.51,1.5,3.0]));self.assertEqual(a['observations'],b['observations']);self.assertEqual(len(b['observations']['reference_hits']),2)
        events=b['audit']['events'];self.assertEqual([e['status'] for e in events],['within_frame','unmatched_expected','outside_recording']);self.assertEqual(len(b['audit']['unassigned_hits']),1)
    def test_declared_exclusive_video_frame(self):
        x,r=fixture();h=handoff([.51,2.9999]);h['project_metadata']['video_parameters']['total_frames']=180;h['events_timeline'][1]['target_contact_frame']=180
        a=review_array(x,SR,{'hit':r},h);self.assertEqual(a['audit']['events'][1]['status'],'outside_recording')
    def test_initial_truncated_reference(self):
        x,r=fixture();a=review_array(x,SR,{'hit':r},handoff([0.]));self.assertEqual(a['audit']['events'][0]['status'],'boundary_truncated_reference')
    def test_pcm_stream_cli(self):
        x,r=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'ref.wav',SR,r.astype('float32'));(p/'assets.json').write_text(json.dumps({'hit':'ref.wav'}));pcm=np.round(x*32768).astype('<i2').tobytes()
            q=subprocess.run([sys.executable,'nativeear_v5.py','stream','--sample-rate',str(SR),'--channels','1','--assets',str(p/'assets.json'),'--block','.5'],input=pcm,capture_output=True,check=True);rows=[json.loads(line) for line in q.stdout.splitlines()];self.assertEqual(sum(len(v['reference_hits']) for v in rows),2);self.assertEqual(rows[-1]['finalized_through_sample'],len(x))
    def test_late_contact_reports_signed_change(self):
        x,r=fixture();a=review_array(x,SR,{'hit':r},handoff([.45,2.01]));v=a['audit']['events'][0];self.assertEqual(v['status'],'timing_discrepancy');self.assertAlmostEqual(v['error_ms'],60,places=4);self.assertAlmostEqual(v['suggested_shift_ms'],-60,places=4)
    def test_missing_ref_not_missing_sound(self):
        x,r=fixture();a=review_array(x,SR,{},handoff([.51]));self.assertEqual(a['audit']['events'][0]['status'],'reference_unavailable')
    def test_stream_boundary_and_dedup(self):
        x,r=fixture();s=StreamReview(SR,1,{'hit':r},block_s=.5);reports=[]
        for i in range(0,len(x),1733):reports.extend(s.feed(x[i:i+1733]))
        reports.extend(s.finish());hits=[h for a in reports for h in a['reference_hits']];self.assertEqual(len(hits),2);self.assertAlmostEqual(hits[0]['start_s'],.5,places=4);self.assertAlmostEqual(hits[1]['start_s'],2.,places=4);self.assertEqual(reports[-1]['finalized_through_sample'],len(x));self.assertLessEqual(s.buffered_samples,SR)
    def test_stream_accepts_longer_gunshot_asset(self):
        s=StreamReview(SR,1,{'long':np.ones((round(3.5062*SR),1))});self.assertGreater(s.context/SR,3.5)
    def test_bridge_callable(self):
        from bridge import integrated_audio_review
        x,r=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'mix.wav',SR,x.astype('float32'));wavfile.write(p/'ref.wav',SR,r.astype('float32'));(p/'assets.json').write_text(json.dumps({'hit':'ref.wav'}));a=integrated_audio_review(str(p/'mix.wav'),str(p/'assets.json'));self.assertEqual(len(a['observations']['reference_hits']),2)
    def test_stream_reject_after_finish(self):
        s=StreamReview(SR,1,{});s.finish();self.assertRaises(ValueError,s.feed,np.zeros((10,1)))
    def test_pcm_partial_reads(self):
        x=np.arange(20,dtype='<i2').reshape(10,2);parts=list(read_pcm(io.BytesIO(x.tobytes()),2,3));np.testing.assert_allclose(np.vstack(parts),x/32768)
        with self.assertRaises(ValueError):list(read_pcm(io.BytesIO(b'123'),2,3))
    def test_compare_independent_reports(self):
        x,r=fixture();h=handoff([.45,2.01]);a=review_array(x,SR,{'hit':r},h);y=np.roll(x,-960,axis=0);b=review_array(y,SR,{'hit':r},h);c=compare_reports(a,b);self.assertEqual(c['events'][0]['change'],'improved_timing');self.assertEqual(c['events'][1]['change'],'worsened_timing')
    def test_stem_evidence(self):
        x,r=fixture();t=np.arange(len(x))/SR;music=(.025*np.sin(2*np.pi*220*t))[:,None];a=stem_evidence(x+music,music,SR);self.assertGreater(a['remaining_rms_dbfs'],-40);self.assertTrue(a['subtraction_is_hypothesis']);self.assertRaises(ValueError,stem_evidence,x,music[:-1],SR)
    def test_wav_and_cli(self):
        x,r=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'mix.wav',SR,x.astype('float32'));wavfile.write(p/'ref.wav',SR,r.astype('float32'));(p/'assets.json').write_text(json.dumps({'hit':'ref.wav'}));a=review_file(p/'mix.wav',p/'assets.json');self.assertEqual(len(a['observations']['reference_hits']),2)
            q=subprocess.run([sys.executable,'nativeear_v5.py','review',str(p/'mix.wav'),'--assets',str(p/'assets.json')],capture_output=True,text=True,check=True);self.assertEqual(len(json.loads(q.stdout)['observations']['reference_hits']),2)
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg unavailable')
    def test_media_decode_and_limit(self):
        x,r=fixture()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);wavfile.write(p/'x.wav',SR,x.astype('float32'));subprocess.run(['ffmpeg','-v','error','-i',str(p/'x.wav'),'-c:a','flac',str(p/'x.flac')],check=True);y,sr=decode_media(p/'x.flac');self.assertEqual(sr,SR);self.assertEqual(len(y),len(x));self.assertRaises(ValueError,decode_media,p/'x.flac',1.)
if __name__=='__main__':unittest.main()
