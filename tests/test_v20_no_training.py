import json,shutil,subprocess,tempfile,unittest
from pathlib import Path
from deployment import Scope
from render_coverage_v20 import assess_extent,assess_packet_pts,inspect_render
from mcp_local import Server

class RenderCoverage(unittest.TestCase):
    def test_actual_windows_extent(self):
        r=assess_extent(0,2,0,1.432993,63488/44100)
        self.assertEqual(r['status'],'reanalyze');self.assertAlmostEqual(r['missing_tail_s'],.567007)
        self.assertFalse(r['gap_free_verified'])
    def test_consistent_not_verified(self):
        r=assess_extent(0,2,0,2,2)
        self.assertEqual(r['status'],'extent_consistent');self.assertFalse(r['timeline_alignment_verified'])
    def test_head(self):
        self.assertEqual(assess_extent(0,2,.2,1.8,1.8)['status'],'reanalyze')
    def test_decode_mismatch(self):
        self.assertEqual(assess_extent(0,2,0,2,1.6)['status'],'reanalyze')
    def test_invalid(self):
        for vals in [(0,2,0,float('nan'),2),(0,0,0,2,2),(0,2,0,2,2,.2)]:
            with self.assertRaises(ValueError):assess_extent(*vals)
    def test_packet_timestamp_continuity(self):
        good=assess_packet_pts([(0,.5),(.5,.5),(1.,.5),(1.5,.5)],0,2)
        self.assertEqual(good['status'],'continuous_packet_timestamps')
        self.assertFalse(good['gap_free_verified'])
        gap=assess_packet_pts([(0,.5),(.55,.5),(1.05,.5),(1.55,.45)],0,2)
        self.assertEqual(gap['status'],'discontinuous_packet_timestamps')
        self.assertGreater(gap['gaps'][0]['duration_s'],0)
        overlap=assess_packet_pts([(0,.6),(.5,.5),(1.,.5),(1.5,.5)],0,2)
        self.assertEqual(overlap['status'],'discontinuous_packet_timestamps')
        self.assertTrue(overlap['overlaps'])
        self.assertEqual(assess_packet_pts([],0,2)['status'],'unknown')
        self.assertEqual(assess_packet_pts([('N/A',.5)],0,2)['status'],'unknown')
    def test_packet_cumulative_subtolerance_drift(self):
        packets=[(i*1.015,1.) for i in range(5)]
        result=assess_packet_pts(packets,0,5.06,tolerance_s=.02)
        self.assertEqual(result['status'],'discontinuous_packet_timestamps')
        self.assertEqual(result['cumulative_deviation']['reason'],'accumulated_subtolerance_packet_offsets')
        self.assertGreater(result['max_cumulative_offset_s'],.02)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'ffmpeg required')
    def test_real_render_and_mcp(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.mp4'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=black:s=64x64:r=30:d=2','-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=1.4','-c:v','mpeg4','-c:a','aac',str(p)],check=True,timeout=20)
            s=Scope([d]);r=inspect_render(s,p);self.assertEqual(r['status'],'reanalyze');self.assertGreater(r['missing_tail_s'],.5)
            q=Server(s).call('inspect_render_coverage',{'media':p.name});self.assertEqual(json.loads(q['content'][0]['text']),r)
if __name__=='__main__':unittest.main()
