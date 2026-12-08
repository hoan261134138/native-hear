import math
import tempfile
import unittest

import numpy as np

from cpules_v11 import (
    Candidate,
    Constraints,
    UtilityWeights,
    frame_to_sample,
    sample_to_frame,
    solve_timeline,
)
from experience_memory_v11 import (
    ExperienceMemory,
    PrototypeRecord,
    decode_vector,
    encode_vector,
    orthogonal_hadamard_sign_sketch,
)
from learning_contracts_v11 import (
    DataRightsManifest,
    LearningAuthorization,
    TeacherContract,
    continual_learning_firewall,
    learning_entrypoint,
    validate_temporal_alignment,
)
from ne_brain_v11 import (
    BrainConfig,
    build_model,
    learning_status,
    objective_functions,
    parameter_budget,
    routing_depth,
    torch_available,
)
from prcs_v11 import analyze_prcs, pack_model_features
from rhythm_v12 import (
    fuse_von_mises,
    hypothesis_from_observations,
    phase_snap_candidate,
    predict_von_mises,
)


_WEIGHTS = UtilityWeights({
    "visual_sync": 3.0,
    "music_sync": 1.0,
    "source_match": 2.0,
    "style_fit": 1.0,
    "restraint": 1.0,
    "masking_cost": 2.0,
    "dialogue_cost": 4.0,
    "peak_cost": 2.0,
    "fatigue_cost": 1.0,
})


class PRCSFrontend(unittest.TestCase):
    def test_silence_tone_and_multiscale_shapes_are_finite(self):
        sample_rate = 16000
        silence = analyze_prcs(np.zeros(sample_rate), sample_rate, bands=16)
        tone = .1 * np.sin(2 * np.pi * 1000 * np.arange(sample_rate) / sample_rate)
        measured = analyze_prcs(tone, sample_rate, bands=16)
        self.assertEqual(len(measured["scales"]), 3)
        for scale in measured["scales"]:
            self.assertEqual(scale["erb_power"].shape[1:], (1, 16))
            self.assertTrue(np.isfinite(scale["reassigned_erb_power"]).all())
            self.assertFalse(scale["valid_frame"][0])
        packed, times = pack_model_features(analyze_prcs(
            np.column_stack((tone, -tone)), sample_rate, bands=32,
        ))
        self.assertEqual(packed.shape[0], 705)
        self.assertEqual(packed.shape[1], len(times))
        self.assertEqual(packed[-1].min(), 1)
        self.assertEqual(silence["scales"][1]["reassigned_erb_power"].max(), 0)
        off_bin = .1 * np.sin(
            2 * np.pi * 1013.3 * np.arange(sample_rate) / sample_rate
        )
        off_bin_scale = analyze_prcs(off_bin, sample_rate, bands=16)["scales"][1]
        scale = off_bin_scale
        energy = scale["reassigned_erb_power"].sum(axis=1).mean(axis=0)
        band = int(energy.argmax())
        self.assertAlmostEqual(
            float(np.nanmedian(scale["reassigned_frequency_hz_by_band"][:, band])),
            1013.3,
            delta=.1,
        )

    def test_impulse_time_and_antiphase_stereo_electrical_evidence(self):
        sample_rate = 16000
        impulse = np.zeros(sample_rate)
        impulse[8000] = 1
        result = analyze_prcs(np.column_stack((impulse, -impulse)), sample_rate)
        scale = result["scales"][1]
        energy = scale["reassigned_erb_power"].sum(axis=(1, 2))
        self.assertLess(abs(float(scale["time_s"][energy.argmax()]) - .5), .006)
        self.assertGreater(float(scale["complex_phase_residual"].sum()), 0)
        valid = scale["valid_frame"] & np.isfinite(scale["interchannel_coherence"]).all(axis=1)
        self.assertTrue(np.all(scale["interchannel_coherence"][valid] > .99))
        self.assertTrue(np.allclose(
            np.abs(scale["interchannel_phase_rad"][valid]), math.pi, atol=1e-6
        ))
        self.assertIn("not_physical_localization", result["stereo_measurement_domain"])

    def test_rejects_bad_sample_grid_and_unbounded_input(self):
        with self.assertRaises(ValueError):
            analyze_prcs(np.zeros(100), 16000.5)
        with self.assertRaises(ValueError):
            analyze_prcs(np.zeros((100, 3)), 16000)
        with self.assertRaisesRegex(ValueError, "at most 8 seconds"):
            analyze_prcs(np.zeros(16000 * 8 + 1), 16000)


class AcousticBrainContracts(unittest.TestCase):
    def test_router_only_returns_supported_depths_and_uses_all_evidence(self):
        observed = {
            routing_depth(*values)
            for values in (
                (0, 0, 0, 0),
                (1, 0, .1, 0),
                (1, 1, .5, 0),
                (1, 1, 1, 1),
            )
        }
        self.assertEqual(observed, {1, 2, 4, 6})
        with self.assertRaises(ValueError):
            routing_depth(0, 0, 0, 0, (0.8, 0.4, 0.9))

    def test_untrained_status_and_symbolic_budget(self):
        config = BrainConfig(input_channels=32, dimension=48, slots=3)
        estimate = parameter_budget(config)
        self.assertGreater(estimate["estimated_fp32_weight_bytes"], 0)
        self.assertEqual(estimate["includes_optimizer_or_activation_memory"], False)
        self.assertFalse(learning_status()["checkpoint_loaded"])
        self.assertFalse(learning_status()["semantic_recognition_available"])

    def test_model_forward_when_optional_torch_is_available(self):
        if not torch_available():
            with self.assertRaisesRegex(RuntimeError, "optional PyTorch"):
                build_model(BrainConfig(input_channels=8, dimension=16, slots=2))
            return
        import torch

        model = build_model(BrainConfig(input_channels=8, dimension=16, slots=2)).eval()
        features = torch.randn(2, 8, 41)
        waveform = torch.randn(2, 3280)
        times = torch.arange(41, dtype=torch.float32).repeat(2, 1) / 200
        with torch.inference_mode():
            output = model(features, waveform=waveform, frame_times_s=times)
        self.assertEqual(output["dorsal"].shape, (2, 16, 41))
        self.assertEqual(output["ventral_50hz_times_s"].shape, (2, 11))
        self.assertEqual(output["ventral_10hz_times_s"].shape, (2, 3))
        torch.testing.assert_close(
            output["unassigned_latent_residual"]
            + torch.einsum("btk,bkd->btd", output["slot_assignments"], output["slots"]),
            output["dorsal"].transpose(1, 2),
        )
        self.assertFalse(output["semantic_recognition_available"])

    def test_causal_stream_has_no_future_frame_leakage_and_objectives_validate(self):
        if not torch_available():
            self.skipTest("optional PyTorch is not installed")
        import torch

        model = build_model(
            BrainConfig(input_channels=8, dimension=16, slots=2, causal=True)
        ).eval()
        features = torch.randn(1, 8, 41)
        changed = features.clone()
        changed[:, :, 25:] += 10
        wave = torch.randn(1, 3280)
        changed_wave = wave.clone()
        changed_wave[:, 2000:] += 10
        with torch.inference_mode():
            left = model(features, waveform=wave)["dorsal"]
            right = model(changed, waveform=changed_wave)["dorsal"]
        torch.testing.assert_close(left[:, :, :20], right[:, :, :20])

        losses = objective_functions()
        with torch.inference_mode():
            embedding = torch.randn(4, 8)
            self.assertTrue(torch.isfinite(losses["variance_covariance"](embedding)))
            prediction = torch.zeros(1, 5, 2)
            target = torch.ones_like(prediction)
            mask = torch.tensor([[True, True, False, False, False]])
            self.assertTrue(torch.isfinite(losses["masked_acoustic"](prediction, target, mask)))
            valid = torch.tensor([[True, True, False, False, False]])
            source = torch.tensor([[0, 1, 2, 3, 4]])
            future = torch.tensor([[2, 3, 4, 5, 6]])
            loss = losses["predictive_residual"](
                prediction, target, valid, source, future, horizon_frames=2,
            )
            self.assertTrue(torch.isfinite(loss))
            with self.assertRaises(ValueError):
                losses["predictive_residual"](
                    prediction, target, valid, source, source, horizon_frames=2,
                )


class AcousticMemory(unittest.TestCase):
    def test_exact_fp16_int8_roundtrip_and_true_byte_accounting(self):
        vector = np.array([-.75, -.25, .1, .9], dtype=np.float32)
        for encoding, limit in (("fp32", 0), ("fp16", .001), ("int8", .01)):
            payload, scale = encode_vector(vector, encoding)
            decoded = decode_vector(payload, len(vector), encoding, scale)
            self.assertLessEqual(float(np.max(np.abs(decoded - vector))), limit + 1e-7)
        trajectory = np.tile(np.array([1, 2, 3, 4], dtype=np.uint8), 192)
        record = PrototypeRecord(
            "prototype-1", "verified tap", "user supplied recording",
            vector, trajectory, "fp16",
        )
        raw = record.serialize()
        restored = PrototypeRecord.deserialize(raw)
        self.assertEqual(restored.serialized_bytes, len(raw))
        self.assertEqual(len(raw) - len(record.vector) * 2 - len(trajectory) // 2, 20 + len("prototype-1") + len("verified tap") + len("user supplied recording"))
        np.testing.assert_array_equal(restored.trajectory4, trajectory)

    def test_hadamard_sign_transform_preserves_norm(self):
        vector = np.arange(1, 9, dtype=np.float64)
        a = np.array([1, -1, 1, 1, -1, 1, -1, -1])
        b = np.array([-1, 1, 1, -1, 1, -1, 1, -1])
        transformed = orthogonal_hadamard_sign_sketch(vector, a, b)
        self.assertAlmostEqual(np.linalg.norm(transformed), np.linalg.norm(vector), places=12)

    def test_scoped_verified_storage_reversible_deactivation(self):
        record = PrototypeRecord(
            "tap-1", "tap", "user-confirmed reference",
            np.array([1., 0.], dtype=np.float32),
            np.array([], dtype=np.uint8),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/memory.sqlite"
            with ExperienceMemory(path, "profile-a") as memory:
                with self.assertRaises(ValueError):
                    memory.put_verified(record, verified_by_user=False, action_id="a1")
                memory.put_verified(record, verified_by_user=True, action_id="a1")
                self.assertEqual(memory.search([1, 0])[0]["label"], "tap")
                self.assertEqual(memory.search([0, 1])[0]["similarity"], 0)
                with self.assertRaises(ValueError):
                    memory.deactivate("tap-1", action_id="a1")
                memory.deactivate("tap-1", action_id="a2")
                self.assertEqual(memory.search([1, 0]), [])
                memory.undo("a2")
                with self.assertRaisesRegex(ValueError, "already been undone"):
                    memory.undo("a2")
                self.assertEqual(len(memory.search([1, 0])), 1)
                self.assertGreater(memory.report()["database_page_bytes_including_indexes"], 0)
            with ExperienceMemory(path, "profile-b") as other_scope:
                self.assertEqual(other_scope.search([1, 0]), [])

    def test_memory_undo_requires_reverse_order_for_same_prototype(self):
        first = PrototypeRecord(
            "tap", "tap-v1", "verified-v1",
            np.array([1., 0.], dtype=np.float32), np.array([], dtype=np.uint8),
        )
        second = PrototypeRecord(
            "tap", "tap-v2", "verified-v2",
            np.array([0., 1.], dtype=np.float32), np.array([], dtype=np.uint8),
        )
        with tempfile.TemporaryDirectory() as directory:
            with ExperienceMemory(f"{directory}/memory.sqlite", "profile") as memory:
                memory.put_verified(first, verified_by_user=True, action_id="v1")
                memory.put_verified(second, verified_by_user=True, action_id="v2")
                with self.assertRaisesRegex(ValueError, "reverse order"):
                    memory.undo("v1")
                memory.undo("v2")
                self.assertEqual(memory.search([1, 0])[0]["label"], "tap-v1")
                memory.undo("v1")
                self.assertEqual(memory.search([1, 0]), [])


class CircularRhythm(unittest.TestCase):
    def test_exact_fusion_and_moment_matched_process_uncertainty(self):
        fused = fuse_von_mises(0, 5, math.pi / 2, 5)
        self.assertAlmostEqual(fused["phase_rad"], math.pi / 4, places=10)
        self.assertAlmostEqual(fused["concentration"], 5 * math.sqrt(2), places=10)
        cancelled = fuse_von_mises(0, 5, math.pi, 5)
        self.assertIsNone(cancelled["phase_rad"])
        before = predict_von_mises(0.5, 8, 0)
        after = predict_von_mises(0.5, 8, 1)
        self.assertLess(after["concentration"], before["concentration"])
        self.assertEqual(after["method"], "moment_matched_gaussian_circular_convolution")

    def test_abstains_when_uncertain_and_never_verifies_downbeat(self):
        self.assertEqual(phase_snap_candidate(.4, 0, .5, .2)["status"], "abstain")
        result = hypothesis_from_observations([0, .5, 1], period_s=.5)
        self.assertFalse(result["downbeat_verified"])
        self.assertEqual(result["status"], "observed_circular_hypothesis")


class CPULESSolver(unittest.TestCase):
    def test_exact_timebase_restrained_choice_and_constraint_failure(self):
        self.assertEqual(sample_to_frame(800, 16000, 30), 2)
        self.assertEqual(frame_to_sample(30, 16000, 30), 16000)
        hit = Candidate(
            "asset-a", "hit.wav", 900, 1000, "place_sfx",
            acoustic_similarity=.95, style_fit=.8, visual_contact_sample=1000,
            visual_utility_scale_samples=1600, pretransient_offset_samples=100,
        )
        restraint = Candidate("null", None, None, 1, "restrain")
        plan = solve_timeline(
            {"impact-1": [hit, restraint]},
            sample_rate=16000, weights=_WEIGHTS,
            constraints=Constraints(4000, required_events=("impact-1",)),
            visual_evidence_provenance="independently reviewed contact",
        )
        self.assertEqual(plan["status"], "dry_run_plan")
        self.assertEqual(plan["decisions"][0]["asset_id"], "hit.wav")
        self.assertFalse(plan["project_mutated"])
        impossible = solve_timeline(
            {"impact-1": [hit]},
            sample_rate=16000, weights=_WEIGHTS,
            constraints=Constraints(500, required_events=("impact-1",)),
        )
        self.assertEqual(impossible["status"], "infeasible")

    def test_infeasible_dialogue_and_masking_constraints_are_not_ignored(self):
        candidate = Candidate(
            "blocked", "impact.wav", 10, 100, "place_sfx",
            dialogue_cost=1, masking_cost=1,
        )
        result = solve_timeline(
            {"impact": [candidate]},
            sample_rate=16000,
            weights=_WEIGHTS,
            constraints=Constraints(
                1000, max_dialogue_cost=.1, max_masking_cost=.1,
                required_events=("impact",),
            ),
        )
        self.assertEqual(result["status"], "infeasible")


class LearningFirewall(unittest.TestCase):
    def test_rights_and_teacher_contract_require_provenance(self):
        manifest = DataRightsManifest(
            "fixture", "local://fixture", "CC0-1.0", "https://example.invalid/license",
            True, False, True, False, True, False, "local synthetic fixture",
        )
        manifest.validate()
        teacher = TeacherContract(
            "CED", "license pending review", "https://example.invalid",
            "not downloaded", 50.0, 16000, ("acoustic embeddings",),
        )
        teacher.validate()
        with self.assertRaises(ValueError):
            TeacherContract("CED", "", "", "", 0, 16000, ()).validate()

    def test_learning_requires_current_scoped_authorization_and_is_disabled(self):
        with self.assertRaises(PermissionError):
            learning_entrypoint(authorization=None, operation="foundation_pretraining")
        expired = LearningAuthorization("operator", ("foundation_pretraining",), 5, True)
        with self.assertRaises(PermissionError):
            learning_entrypoint(
                authorization=expired, operation="foundation_pretraining",
            )

    def test_teacher_timestamp_alignment_detects_out_of_coverage(self):
        result = validate_temporal_alignment(
            [0, .01, .02], [0, .02], tolerance_s=.006
        )
        self.assertFalse(result["within_tolerance"])
        self.assertEqual(result["covered_student_frames"], 3)
        firewall = continual_learning_firewall("external_memory_update")
        self.assertFalse(firewall["model_weights_changed"])


if __name__ == "__main__":
    unittest.main()
