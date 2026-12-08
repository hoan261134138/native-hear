import json
import io
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from advanced import ChunkedSpectralAttackAnalyzer, spectral_attacks, spectral_attacks_v20, spectral_attacks_v21
from nativeear import analyze, audio, features, read_wav
from nativeear_v11 import partition_source_candidates, preserve_unassigned_residual
from nativeear_v5 import _run, decode_media, iter_decode_media, iter_spectral_attack_reports
from pcm_v21 import CoverageSpan, PCMChunk, iter_float32_pcm
from render_coverage_v20 import assess_extent


class R0Safety(unittest.TestCase):
    def assert_detector_matches_whole_record(self, actual, expected):
        np.testing.assert_allclose(actual["candidates_s"],expected["candidates_s"],rtol=0,atol=1e-12)
        self.assertEqual(len(actual["boundary_candidates"]),len(expected["boundary_candidates"]))
        for actual_row,expected_row in zip(actual["boundary_candidates"],expected["boundary_candidates"]):
            self.assertEqual(actual_row["side"],expected_row["side"])
            self.assertEqual(actual_row["status"],expected_row["status"])
            self.assertAlmostEqual(actual_row["time_s"],expected_row["time_s"],places=12)
            np.testing.assert_allclose(actual_row["timing_interval_s"],expected_row["timing_interval_s"],rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual["times_s"],expected["times_s"],rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual["novelty"],expected["novelty"],rtol=0,atol=1e-12)

    def test_short_features_and_invalid_pcm_contracts(self):
        f = features([0.3], 48000)
        self.assertEqual(f.shape, (40,))
        self.assertTrue(np.isfinite(f).all())
        with self.assertRaises(ValueError):
            audio([1.0], True)
        with self.assertRaises(ValueError):
            audio([1.0], 48000.5)
        with self.assertRaises(ValueError):
            audio([1.0], float("inf"))
        with self.assertRaises(ValueError):
            audio(np.array([1j]), 48000)

    def test_integral_float_rate_is_accepted(self):
        a = audio([0.25, -0.25], 48000.0)
        self.assertEqual(a.shape, (2, 1))

    def test_boundary_onset_is_unknown_without_pre_roll(self):
        sr = 48000
        t = np.arange(sr) / sr
        steady = 0.3 * np.sin(2 * np.pi * 440 * t)
        modern = spectral_attacks_v21(steady, sr)
        legacy = spectral_attacks_v20(steady, sr)
        self.assertTrue(modern["left_boundary_uncertain"])
        self.assertNotIn(0.0, modern["candidates_s"])
        self.assertIn(0.0, legacy["candidates_s"])
        self.assertEqual(modern["detector_version"], "v0.21")
        self.assertEqual(spectral_attacks(steady, sr)["detector_version"], "v0.21")
        with self.assertRaises(TypeError):
            spectral_attacks_v21(steady, sr, pre_roll_s=.1)

    def test_pre_roll_must_be_real_matching_waveform(self):
        sr = 48000
        t = np.arange(sr) / sr
        steady = .3 * np.sin(2 * np.pi * 440 * t)
        context_t = (np.arange(sr // 10) - sr // 10) / sr
        stream_id = "fixture-stream"
        context = PCMChunk(
            (.3 * np.sin(2 * np.pi * 440 * context_t))[:, None], sr, 0,
            stream_id=stream_id,
        )
        current = PCMChunk(steady[:, None], sr, len(context.samples), stream_id=stream_id)
        r = spectral_attacks_v21(current, pre_roll=context)
        self.assertEqual(r["boundary_status"], "contiguous_pre_roll")
        self.assertFalse(any(abs(t) < .04 for t in r["candidates_s"]))
        self.assertEqual(r["pre_roll_samples"], len(context.samples))
        with self.assertRaises(ValueError):
            spectral_attacks_v21(
                current,
                pre_roll=PCMChunk(np.zeros((100, 2)), sr, len(current.samples)-100, stream_id=stream_id),
            )
        with self.assertRaises(ValueError):
            spectral_attacks_v21(
                PCMChunk(steady[:, None], sr, 6*sr, stream_id=stream_id),
                pre_roll=PCMChunk(np.zeros((6*sr, 1)), sr, 0, stream_id=stream_id),
            )
        with self.assertRaises(ValueError):
            spectral_attacks_v21(
                current,
                pre_roll=PCMChunk(context.samples, sr, 0, stream_id="different-stream"),
            )

    def test_onset_near_clip_edge_is_censored_not_confirmed(self):
        sr = 48000
        context = PCMChunk(np.zeros((sr//10, 1)), sr, 0, stream_id="same-source")
        tone = .3*np.sin(2*np.pi*440*np.arange(sr)/sr)
        current = PCMChunk(tone[:, None], sr, context.end_sample, stream_id="same-source")
        report = spectral_attacks_v21(current, pre_roll=context)
        self.assertTrue(any(row["side"] == "left" and row["status"] == "boundary_censored_candidate"
                            for row in report["boundary_candidates"]))

    def test_post_roll_supplies_observed_right_boundary_support(self):
        sr=48000;split=round(.257*sr);onset=round(.24*sr);stream_id="post-roll-support"
        t=np.arange(split+sr//10)/sr
        x=np.zeros(len(t));x[onset:]=.25*np.sin(2*np.pi*440*t[onset:])
        current=PCMChunk(x[:split,None],sr,0,stream_id=stream_id)
        following=PCMChunk(x[split:,None],sr,split,stream_id=stream_id)
        without=spectral_attacks_v21(current)
        with_context=spectral_attacks_v21(current,post_roll=following)
        self.assertTrue(any(row["side"]=="right" for row in without["boundary_candidates"]))
        self.assertTrue(any(abs(candidate-.23)<.02 for candidate in with_context["candidates_s"]))
        self.assertFalse(any(row["side"]=="right" for row in with_context["boundary_candidates"]))
        self.assertEqual(with_context["right_boundary_status"],"contiguous_post_roll")
        self.assertEqual(with_context["post_roll_samples"],sr//10)

    def test_post_roll_requires_matching_adjacent_pcm(self):
        sr=48000;stream_id="post-roll-contract"
        current=PCMChunk(np.zeros((sr//10,1)),sr,0,stream_id=stream_id)
        wrong=PCMChunk(np.zeros((sr//10,1)),sr,current.end_sample+1,stream_id=stream_id)
        with self.assertRaises(ValueError):
            spectral_attacks_v21(current,post_roll=wrong)

    def test_chunked_attack_results_ignore_decoder_split_points(self):
        sr=16000;stream_id="split-independent";block=sr//2;context=sr//10
        t=np.arange(sr*1.35)/sr
        x=np.zeros(len(t),dtype=np.float32)
        for onset,amplitude,frequency in ((.37,.3,440),(.92,.12,880)):
            active=t>=onset
            x[active]+=amplitude*np.sin(2*np.pi*frequency*(t[active]-onset))

        def analyze(split_points):
            detector=ChunkedSpectralAttackAnalyzer(sr,stream_id,block_samples=block,context_samples=context)
            bounds=[0,*split_points,len(x)];reports=[]
            for start,end in zip(bounds,bounds[1:]):
                chunk=PCMChunk(x[start:end,None],sr,start,stream_id=stream_id)
                reports.extend(detector.feed(chunk))
            reports.extend(detector.finish())
            return reports

        left=analyze([sr//7,sr*3//5])
        right=analyze([sr//3,sr*4//5])
        fine=analyze(list(range(257,len(x),257)))
        for variant in (right,fine):
            self.assertEqual(len(left),len(variant))
            for a,b in zip(left,variant):
                self.assertEqual((a["stream_block_start_sample"],a["stream_block_end_sample"]),
                                 (b["stream_block_start_sample"],b["stream_block_end_sample"]))
                self.assertEqual(a["stream_analysis_mode"],"fixed_block_partition_invariant")
                self.assertFalse(a["whole_record_parity_verified"])
                self.assertEqual(a["candidates_s"],b["candidates_s"])
                self.assertEqual(a["boundary_candidates"],b["boundary_candidates"])
                np.testing.assert_array_equal(a["times_s"],b["times_s"])
                np.testing.assert_array_equal(a["novelty"],b["novelty"])
        self.assertTrue(any(abs(candidate-.37)<.02 for report in left for candidate in report["candidates_s"]))

    def test_chunked_analyzer_rejects_gaps_and_reuse_after_finish(self):
        sr=16000;analyzer=ChunkedSpectralAttackAnalyzer(sr,"strict-stream",block_samples=sr//2,context_samples=sr//10)
        first=PCMChunk(np.zeros((100,1)),sr,0,stream_id="strict-stream")
        analyzer.feed(first)
        with self.assertRaisesRegex(ValueError,"contiguous"):
            analyzer.feed(PCMChunk(np.zeros((100,1)),sr,101,stream_id="strict-stream"))
        analyzer.finish()
        with self.assertRaisesRegex(ValueError,"finished"):
            analyzer.feed(PCMChunk(np.zeros((100,1)),sr,100,stream_id="strict-stream"))

    def test_chunked_context_includes_previous_novelty_frame_support(self):
        sr=16000
        with self.assertRaisesRegex(ValueError,"one novelty hop"):
            ChunkedSpectralAttackAnalyzer(
                sr,"short-novelty-context",block_samples=sr//2,context_samples=round(sr*.04)
            )

    def test_chunked_analyzer_reports_bounded_internal_pcm(self):
        sr=16000;block=sr//2;context=sr//10;size=257
        analyzer=ChunkedSpectralAttackAnalyzer(sr,"bounded-stream",block_samples=block,context_samples=context)
        total=sr*2;position=0
        while position<total:
            end=min(total,position+size)
            analyzer.feed(PCMChunk(np.zeros((end-position,1),dtype=np.float32),sr,position,stream_id="bounded-stream"))
            position=end
        analyzer.finish();resources=analyzer.resource_report()
        self.assertLessEqual(resources["buffered_pcm_samples"],context)
        self.assertLessEqual(resources["peak_buffered_pcm_bytes"],(block+2*context+size)*4)
        self.assertEqual(resources["buffered_pcm_bytes"],context*4)

    def test_chunked_attack_keeps_quiet_event_after_loud_event(self):
        sr=16000;n=sr*2;t=np.arange(n)/sr;x=np.zeros(n,dtype=np.float32)
        for onset,amplitude,frequency in ((.37,.8,220),(.92,.08,880),(1.45,.2,440)):
            index=round(onset*sr)
            x[index:]+=amplitude*np.sin(2*np.pi*frequency*t[:n-index])
        analyzer=ChunkedSpectralAttackAnalyzer(sr,"quiet-after-loud",block_samples=sr//2,context_samples=sr//10)
        reports=[]
        for start in range(0,n,777):
            reports.extend(analyzer.feed(PCMChunk(x[start:start+777,None],sr,start,stream_id="quiet-after-loud")))
        reports.extend(analyzer.finish())
        candidates=sorted(r["stream_block_start_sample"]/sr+time for r in reports for time in r["candidates_s"])
        self.assertTrue(any(abs(candidate-.92)<.02 for candidate in candidates))

    def test_decoded_attack_reports_ignore_decoder_read_size(self):
        sr=16000;t=np.arange(sr*1.35)/sr;x=np.zeros(len(t),dtype=np.float32)
        active=t>=.37;x[active]=.3*np.sin(2*np.pi*440*(t[active]-.37))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"chunked.wav"
            wavfile.write(path,sr,x)
            settings=dict(max_seconds=2,block_samples=sr//2,context_samples=sr//10)
            fixed=list(iter_spectral_attack_reports(path,chunk_frames=257,**settings))
            global_settings={**settings,"whole_record_statistics":True}
            small=list(iter_spectral_attack_reports(path,chunk_frames=257,**global_settings))
            large=list(iter_spectral_attack_reports(path,chunk_frames=4096,**global_settings))
            decoded,decoded_sr=decode_media(path,max_seconds=2)
        expected=spectral_attacks_v21(decoded,decoded_sr)
        self.assertGreater(len(fixed),1)
        self.assertTrue(all(not report["whole_record_parity_verified"] for report in fixed))
        self.assertEqual(len(small),1)
        self.assertEqual(len(large),1)
        self.assertEqual(len(small),len(large))
        for a,b in zip(small,large):
            self.assertEqual(a["candidates_s"],b["candidates_s"])
            self.assertEqual(a["boundary_candidates"],b["boundary_candidates"])
            np.testing.assert_array_equal(a["times_s"],b["times_s"])
            np.testing.assert_array_equal(a["novelty"],b["novelty"])
            self.assertTrue(a["whole_record_parity_verified"])
            self.assert_detector_matches_whole_record(a,expected)

    def test_global_stream_statistics_match_whole_detector_at_native_rates(self):
        for sr in (8000,44100,48000):
            count=round(sr*1.27);t=np.arange(count)/sr;x=np.zeros(count,dtype=np.float32)
            for onset,amplitude,frequency in ((.23,.4,330),(.71,.07,990)):
                index=round(onset*sr);x[index:]+=amplitude*np.sin(2*np.pi*frequency*t[:count-index])
            expected=spectral_attacks_v21(x,sr)
            analyzer=ChunkedSpectralAttackAnalyzer(
                sr,"global-grid",block_samples=round(sr*.4),
                whole_record_statistics=True,
            )
            origin=round(sr*.013)
            reports=[]
            for start in range(0,count,round(sr*.019)):
                end=min(count,start+round(sr*.019))
                reports.extend(analyzer.feed(PCMChunk(x[start:end,None],sr,origin+start,stream_id="global-grid")))
            reports.extend(analyzer.finish())
            self.assertEqual(len(reports),1)
            actual=reports[0]
            self.assertTrue(actual["whole_record_parity_verified"])
            self.assert_detector_matches_whole_record(actual,expected)
            resources=analyzer.resource_report()
            self.assertLessEqual(resources["buffered_pcm_samples"],analyzer.context_samples)
            self.assertGreater(resources["global_feature_frames"],0)
            self.assertGreater(resources["global_feature_state_bytes"],0)

    def test_global_stream_statistics_cover_short_and_partial_blocks(self):
        for sr in (8000,44100):
            for duration in (.08,.399,.4,.401,.801):
                count=round(sr*duration);x=np.zeros(count,dtype=np.float32)
                for onset in (.02,min(.39,duration-.03)):
                    index=round(sr*onset);x[index:]+=.2*np.sin(
                        2*np.pi*440*np.arange(count-index,dtype=np.float64)/sr
                    ).astype(np.float32)
                expected=spectral_attacks_v21(x,sr)
                analyzer=ChunkedSpectralAttackAnalyzer(
                    sr,"edge-grid",block_samples=round(sr*.4),context_samples=round(sr*.1),
                    whole_record_statistics=True,
                )
                origin=round(sr*.013);reports=[]
                for start in range(0,count,round(sr*.037)):
                    end=min(count,start+round(sr*.037))
                    reports.extend(analyzer.feed(PCMChunk(
                        x[start:end,None],sr,origin+start,stream_id="edge-grid"
                    )))
                reports.extend(analyzer.finish())
                self.assertEqual(len(reports),1)
                self.assert_detector_matches_whole_record(reports[0],expected)

    def test_short_pre_roll_does_not_confirm_events_inside_missing_window(self):
        sr=48000;stream_id='short-pre-roll'
        context=PCMChunk(np.zeros((sr//100,1)),sr,0,stream_id=stream_id)
        t=np.arange(sr)/sr
        x=np.zeros(sr);active=(t>=.01)&(t<.08)
        x[active]=.5*np.sin(2*np.pi*440*(t[active]-.01))
        current=PCMChunk(x[:,None],sr,context.end_sample,stream_id=stream_id)
        report=spectral_attacks_v21(current,pre_roll=context)
        self.assertEqual(report['boundary_status'],'insufficient_pre_roll')
        self.assertEqual(report['left_unobserved_support_s'],.03)
        self.assertTrue(report['left_boundary_uncertain'])
        self.assertFalse(any(t<.03 for t in report['candidates_s']))
        self.assertTrue(any(row['side']=='left' for row in report['boundary_candidates']))

    def test_chunk_spectral_frame_grid_uses_global_sample_origin(self):
        sr=48000;stream_id='global-frame-grid';hop=round(sr*.005)
        context_start=2001;context=PCMChunk(np.zeros((sr//10,1)),sr,context_start,stream_id=stream_id)
        current=PCMChunk(np.zeros((sr,1)),sr,context.end_sample,stream_id=stream_id)
        report=spectral_attacks_v21(current,pre_roll=context)
        absolute_samples=(report['times_s']+current.start_sample/sr)*sr
        np.testing.assert_allclose(absolute_samples/hop,np.round(absolute_samples/hop),rtol=0,atol=1e-10)
        self.assertEqual(report['frame_grid_origin_sample'],context_start-context_start%hop)
        self.assertEqual(report['frame_grid_hop_samples'],hop)

    def test_unassigned_residual_is_not_a_source_candidate(self):
        stems = np.stack((np.full((8, 1), .4), np.full((8, 1), .1)))
        sources, residual = partition_source_candidates(
            stems, ["unlabeled_source_1", "unassigned_native_residual"]
        )
        self.assertEqual([label for label, _ in sources], ["unlabeled_source_1"])
        np.testing.assert_array_equal(residual, stems[1])
        with self.assertRaises(ValueError):
            partition_source_candidates(stems, ["duplicate", "duplicate"])

    def test_native_high_band_remains_unassigned_and_reconstructs(self):
        sr = 48000
        t = np.arange(sr // 10) / sr
        high_band = (.2 * np.sin(2 * np.pi * 12000 * t))[:, None]
        low_band_source = (.1 * np.sin(2 * np.pi * 440 * t))[:, None]
        mixture = high_band + low_band_source
        model_band_output = low_band_source[None, ...]
        stems, labels, _ = preserve_unassigned_residual(model_band_output, mixture)
        self.assertEqual(labels, ["unlabeled_source_1", "unassigned_native_residual"])
        np.testing.assert_allclose(stems.sum(0), mixture, rtol=0, atol=1e-14)
        np.testing.assert_allclose(stems[-1], high_band, rtol=0, atol=1e-14)
        candidates, residual = partition_source_candidates(stems, labels)
        self.assertEqual(len(candidates), 1)
        self.assertIsNotNone(residual)

    def test_rms_attack_detector_does_not_invent_zero_onset(self):
        sr = 16000
        x = .3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
        result = analyze(x, sr)
        self.assertEqual(result["events"], [])
        self.assertEqual(result["event_boundary_status"], "left_context_unobserved")
        self.assertTrue(result["event_boundary_uncertain"])

    def test_rms_detector_retains_quiet_event_after_loud_event(self):
        sr = 16000
        x = np.zeros(2 * sr)
        x[int(.2 * sr):int(.3 * sr)] = .9
        x[int(.8 * sr):int(.9 * sr)] = .025
        result = analyze(x, sr)
        times = [event["time_s"] for event in result["events"]]
        self.assertTrue(any(abs(t - .2) <= .005 for t in times), times)
        self.assertTrue(any(abs(t - .8) <= .005 for t in times), times)

    def test_true_interior_onset_is_retained(self):
        sr = 16000
        x = np.zeros(sr)
        x[int(.5 * sr):] = .5
        r = spectral_attacks_v21(x, sr)
        self.assertTrue(any(abs(t - .5) <= .03 for t in r["candidates_s"]))

    def test_missing_render_tail_blocks_render_gate(self):
        r = assess_extent(0.0, 2.0, 0.0, 1.432993, 1.439637)
        self.assertEqual(r["status"], "reanalyze")
        self.assertGreater(r["missing_tail_s"], .5)

    def test_bridge_mcp_requires_explicit_root(self):
        p = subprocess.run(
            [sys.executable, "bridge.py"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--root", p.stderr)

    def test_bounded_pcm_reader_handles_short_reads_and_exact_rational_time(self):
        class ShortReader(io.BytesIO):
            def read(self, size=-1):
                return super().read(min(size, 3))

        payload = np.arange(30, dtype="<f4").reshape(15, 2).tobytes()
        chunks = list(iter_float32_pcm(ShortReader(payload), 48000, 2, chunk_frames=4, max_frames=15))
        self.assertEqual([c.start_sample for c in chunks], [0, 4, 8, 12])
        self.assertEqual(chunks[-1].relative_time(15).numerator, 1)
        self.assertEqual(chunks[-1].relative_time(15).denominator, 3200)
        self.assertFalse(chunks[0].samples.flags.writeable)
        with self.assertRaises(ValueError):
            chunks[0].samples.setflags(write=True)
        original = np.ones((4, 1), dtype=np.float64)
        immutable = PCMChunk(original, 48000, 0)
        original[:] = 2
        np.testing.assert_array_equal(immutable.samples, np.ones((4, 1)))
        np.testing.assert_array_equal(np.concatenate([c.samples for c in chunks]), np.arange(30).reshape(15, 2))
        with self.assertRaises(ValueError):
            list(iter_float32_pcm(io.BytesIO(payload + np.zeros(8, dtype=np.uint8).tobytes()), 48000, 2, chunk_frames=4, max_frames=15))
        with self.assertRaises(ValueError):
            list(iter_float32_pcm(io.BytesIO(b"\x00"), 48000, 2, max_frames=5))

    def test_pcm_coverage_is_half_open_and_matches_chunk(self):
        span = CoverageSpan(8, 12, status="observed")
        chunk = PCMChunk(np.zeros((4, 1)), 48000, 8, span)
        self.assertEqual((chunk.start_sample, chunk.end_sample), (8, 12))
        with self.assertRaises(ValueError):
            CoverageSpan(8, 8)
        with self.assertRaises(ValueError):
            PCMChunk(np.zeros((4, 1)), 48000, 8, CoverageSpan(7, 11))
        with self.assertRaises(ValueError):
            PCMChunk(np.zeros((4, 1)), 48000, 8, CoverageSpan(8, 12, status="gap"))

    def test_wav_chunk_iterator_preserves_legacy_samples_and_refuses_over_limit(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.wav"
            source = np.linspace(-.9, .9, 20003, dtype=np.float32)
            wavfile.write(path, 48000, source)
            legacy, sr = read_wav(path)
            decoded, decoded_sr = decode_media(path)
            chunks = list(iter_decode_media(path, chunk_frames=997))
            self.assertEqual((sr, decoded_sr), (48000, 48000))
            np.testing.assert_array_equal(decoded, legacy)
            np.testing.assert_array_equal(decoded, np.concatenate([c.samples for c in chunks]))
            self.assertTrue(all(not c.samples.flags.writeable for c in chunks))
            self.assertEqual(chunks[-1].end_sample, len(source))
            with self.assertRaises(ValueError):
                decode_media(path, max_seconds=.4)

    def test_packed_24bit_wav_fallback_is_chunked_and_normalized(self):
        values=np.array([[-8388608,-1],[0,1],[8388607,-12345],[123456,-654321]],dtype=np.int64)
        unsigned=values&0xffffff
        raw=np.stack((unsigned&255,(unsigned>>8)&255,(unsigned>>16)&255),axis=-1).astype(np.uint8).tobytes()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'pcm24.wav'
            with wave.open(str(path),'wb') as writer:
                writer.setparams((2,3,48000,len(values),'NONE','not compressed'))
                writer.writeframes(raw)
            with patch('nativeear_v5.wavfile.read',wraps=wavfile.read) as read:
                chunks=list(iter_decode_media(path,chunk_frames=2))
            self.assertEqual(read.call_count,1)
            self.assertTrue(read.call_args.kwargs['mmap'])
            self.assertEqual([len(c.samples) for c in chunks],[2,2])
            expected=values.astype(np.float64)/8388608
            np.testing.assert_array_equal(np.concatenate([c.samples for c in chunks]),expected)
            with self.assertRaisesRegex(ValueError,'duration limit'):
                list(iter_decode_media(path,max_seconds=.00001,chunk_frames=2))

    def test_ffmpeg_decode_reads_bounded_chunks_and_cleans_up_on_limit(self):
        class FakeProcess:
            def __init__(self, payload):
                self.stdout = io.BytesIO(payload)
                self.returncode = None
                self.killed = False

            def wait(self, timeout=None):
                self.returncode = 0 if not self.killed else -9
                return self.returncode

            def poll(self):
                return self.returncode

            def kill(self):
                self.killed = True
                self.returncode = -9

            def terminate(self):
                self.kill()

        payload = np.arange(8, dtype="<f4").tobytes()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.flac"
            path.write_bytes(b"fixture")
            process = FakeProcess(payload)
            with patch("nativeear_v5.shutil.which", return_value="/fake/ffmpeg"), \
                 patch("nativeear_v5._run", return_value=b'{"streams":[{"sample_rate":"8000","channels":1}]}'), \
                 patch("nativeear_v5.subprocess.Popen", return_value=process):
                chunks = list(iter_decode_media(path, max_seconds=.001, chunk_frames=3))
            self.assertEqual([len(c.samples) for c in chunks], [3, 3, 2])
            self.assertEqual(np.concatenate([c.samples for c in chunks]).ravel().tolist(), list(map(float, range(8))))
            self.assertFalse(process.killed)

            process = FakeProcess(np.arange(9, dtype="<f4").tobytes())
            with patch("nativeear_v5.shutil.which", return_value="/fake/ffmpeg"), \
                 patch("nativeear_v5._run", return_value=b'{"streams":[{"sample_rate":"8000","channels":1}]}'), \
                 patch("nativeear_v5.subprocess.Popen", return_value=process):
                with self.assertRaisesRegex(ValueError, "exceeds configured frame limit"):
                    list(iter_decode_media(path, max_seconds=.001, chunk_frames=3))
            self.assertTrue(process.killed)

    def test_subprocess_capture_has_timeout_and_output_bound(self):
        self.assertEqual(_run([sys.executable, "-c", "print('ok')"]).strip(), b"ok")
        with self.assertRaisesRegex(ValueError, "timed out"):
            _run([sys.executable, "-c", "import time; time.sleep(2)"], timeout=.05)
        with self.assertRaisesRegex(ValueError, "exceeds 1 MiB"):
            _run([sys.executable, "-c", "import sys; sys.stdout.write('x' * 1100000)"])


if __name__ == "__main__":
    unittest.main()
