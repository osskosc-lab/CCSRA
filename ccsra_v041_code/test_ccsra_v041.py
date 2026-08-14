from __future__ import annotations

import dataclasses
import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from ccsra_v041_code import ccsra_v041 as ccsra


def test_config() -> ccsra.ExperimentConfig:
    base = ccsra.make_config("quick")
    return replace(
        base,
        environment=replace(
            base.environment,
            size=14,
            density=0.35,
            icq_components=4,
            icq_delays=(1, 2, 4, 8),
        ),
        substrate_b=replace(
            base.substrate_b,
            size=14,
            density=0.35,
            response_sketch_dim=4,
            projection_interval=5,
        ),
        protocol=replace(
            base.protocol,
            source_warmup=140,
            development_steps=180,
            sever_washout=30,
            probe_trials=12,
            probe_steps=40,
            bootstrap_samples=100,
        ),
        replications=2,
    )


class GeometryTests(unittest.TestCase):
    def test_linear_cka_identity_and_dimension_independence(self) -> None:
        rng = np.random.default_rng(11)
        first = rng.normal(size=(24, 5))
        orthogonal, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        second = np.column_stack((first @ orthogonal, np.zeros((24, 3))))
        self.assertAlmostEqual(ccsra.linear_cka(first, first), 1.0, places=12)
        self.assertAlmostEqual(ccsra.linear_cka(first, second), 1.0, places=12)

    def test_degenerate_geometry_is_maximal_error(self) -> None:
        constant = np.ones((10, 3))
        varying = np.arange(20, dtype=float).reshape(10, 2)
        self.assertEqual(ccsra.linear_cka(constant, varying), 0.0)
        self.assertEqual(ccsra.functional_reconstruction_error(constant, varying), 1.0)

    def test_gain_definitions(self) -> None:
        self.assertAlmostEqual(ccsra.causal_reconstruction_gain(0.5, 0.4), 0.2)
        self.assertAlmostEqual(ccsra.history_specificity_gain(0.5, 0.4), 0.2)
        self.assertAlmostEqual(ccsra.source_specificity_gain(0.5, 0.4), 0.2)

    def test_time_major_channel_layout_round_trip_and_windows(self) -> None:
        trajectory = np.array([
            [10.0, 100.0],
            [11.0, 101.0],
            [12.0, 102.0],
            [13.0, 103.0],
        ])
        flattened = ccsra._flatten_time_channels(trajectory)
        np.testing.assert_array_equal(
            flattened,
            np.array([10.0, 100.0, 11.0, 101.0, 12.0, 102.0, 13.0, 103.0]),
        )
        batch = np.vstack((flattened, flattened + 1.0))
        restored = ccsra._reshape_time_channels(batch, steps=4, channels=2)
        np.testing.assert_array_equal(restored[0], trajectory)
        first_window = ccsra._window_features(batch, 4, 2, window=0, windows=2)
        np.testing.assert_array_equal(first_window[0], flattened[:4])
        summary = ccsra._trajectory_summary(batch, steps=4)
        np.testing.assert_allclose(summary[0, 8:10], [11.5, 101.5])

    def test_old_block_concatenation_is_rejected_by_layout_sentinel(self) -> None:
        normalized = np.array([1.0, 2.0, 4.0, 7.0])
        derivative = np.diff(normalized, prepend=normalized[0])
        old_layout = np.concatenate((normalized, derivative)).reshape(1, -1)
        self.assertFalse(ccsra._source_response_layout_is_valid(old_layout, steps=4))
        corrected = np.column_stack((normalized, derivative)).reshape(1, -1)
        self.assertTrue(ccsra._source_response_layout_is_valid(corrected, steps=4))


class CausalPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = test_config()
        cls.seed = cls.config.seed_start

    def test_shuffle_preserves_marginal_values_only(self) -> None:
        values = np.arange(50, dtype=float)
        shuffled = ccsra.time_shuffle(values, np.random.default_rng(4))
        np.testing.assert_array_equal(np.sort(values), np.sort(shuffled))
        self.assertFalse(np.array_equal(values, shuffled))

    def test_probe_bank_is_disjoint_by_rng_and_hash(self) -> None:
        bundle = ccsra.prepare_development_bundle(self.config, self.seed)
        self.assertNotEqual(bundle.hashes["probes"], bundle.hashes["development_input"])
        self.assertEqual(bundle.probes.shape, (
            self.config.protocol.probe_trials, self.config.protocol.probe_steps
        ))

    def test_source_probe_features_are_time_major_not_block_concatenated(self) -> None:
        bundle = ccsra.prepare_development_bundle(self.config, self.seed)
        actual = ccsra.source_probe_features(self.config, bundle)
        source = ccsra.ControlledMackeyGlass(
            self.config.source, bundle.source_probe_history
        )
        trajectory = source.run(bundle.probes[0], bundle.source_probe_noise[0])
        normalized = source.observable(trajectory)
        derivative = np.diff(normalized, prepend=normalized[0])
        expected = np.column_stack((normalized, derivative))
        np.testing.assert_allclose(
            ccsra._reshape_time_channels(actual, self.config.protocol.probe_steps, 2)[0],
            expected,
        )

    def test_direct_raw_source_and_wrong_environment_are_rejected(self) -> None:
        first_environment = ccsra.FadingEnvironment.from_seed(self.config.environment, 100)
        second_environment = ccsra.FadingEnvironment.from_seed(self.config.environment, 101)
        model = ccsra.AdaptiveESN.from_seed(
            self.config.substrate_b,
            self.config.environment.size,
            102,
            first_environment.provenance_token,
        )
        with self.assertRaises(ccsra.DirectLeakError):
            model.development_step(0.0, np.zeros(self.config.environment.size))
        with self.assertRaises(ccsra.DirectLeakError):
            model.development_step(0.0, second_environment.packet())
        model.development_step(0.0, first_environment.packet())

    def test_sever_disables_development_and_environment_probe_input(self) -> None:
        environment = ccsra.FadingEnvironment.from_seed(self.config.environment, 200)
        model = ccsra.AdaptiveESN.from_seed(
            self.config.substrate_b,
            self.config.environment.size,
            201,
            environment.provenance_token,
        )
        model.development_step(0.0, environment.packet())
        model.sever()
        with self.assertRaises(ccsra.FreezeViolation):
            model.development_step(0.0, environment.packet())
        parameters = tuple(inspect.signature(model.probe_step).parameters)
        self.assertEqual(parameters, ("intervention", "noise"))
        model.probe_step(0.1)

    def test_direct_leak_placebo_is_detected(self) -> None:
        self.assertTrue(ccsra.direct_leak_placebo(self.config, self.seed))

    def test_all_control_groups_execute_with_matched_trace_shapes(self) -> None:
        bundle = ccsra.prepare_development_bundle(self.config, self.seed)
        shapes = set()
        for condition in ccsra.CONDITIONS:
            developed = ccsra.develop_b_condition(self.config, self.seed, condition, bundle)
            self.assertTrue(developed.model.severed)
            self.assertFalse(developed.audit["raw_source_state_exposed"])
            shapes.add(tuple(developed.audit["environment_state_shape"]))
            if condition == "COMMON_DRIVER":
                self.assertEqual(
                    developed.audit["pathway"],
                    "COMMON_DRIVER_TO_A_AND_B__A_TO_E_TO_B_OFF",
                )
                self.assertFalse(developed.audit["environment_trace_used_by_B"])
                self.assertTrue(developed.audit["common_driver_direct_to_B"])
        self.assertEqual(len(shapes), 1)

    def test_rng_namespaces_separate_phase1c_cell_and_delta(self) -> None:
        cell = ccsra._stream(0, 900, 151, 1, 1).integers(0, 2**31, size=32)
        delta = ccsra._stream(0, 900, 152, 0).integers(0, 2**31, size=32)
        self.assertFalse(np.array_equal(cell, delta))
        self.assertNotEqual(
            ccsra._derived_seed(self.seed, 401),
            self.seed + 10000,
        )

    def test_phase1b_primary_does_not_call_target_ridge(self) -> None:
        with mock.patch.object(ccsra, "_ridge_fit", side_effect=AssertionError("target fitting")):
            result = ccsra.run_phase1b_seed(self.config, self.seed)
        self.assertFalse(result["integrity"]["primary_a_specific_training"])
        self.assertTrue(np.isfinite(result["crg"]))

    def test_seed_reproducibility(self) -> None:
        first = ccsra.run_phase1b_seed(self.config, self.seed)
        second = ccsra.run_phase1b_seed(self.config, self.seed)
        self.assertEqual(first["data_hashes"], second["data_hashes"])
        self.assertEqual(first["errors"], second["errors"])
        self.assertEqual(first["window_crg"], second["window_crg"])


class QualificationAndFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = test_config()

    def test_environment_has_finite_washout_and_retention_measure(self) -> None:
        result = ccsra.qualify_environment_seed(self.config, self.config.seed_start)
        self.assertTrue(np.isfinite(result["max_icq"]))
        self.assertTrue(np.isfinite(result["washout_ratio"]))
        self.assertLessEqual(result["retention_lifetime"], result["fading_observation_length"])

    def test_G1_uses_familywise_multiplicity_control(self) -> None:
        result = ccsra.run_phase1a(self.config)
        control = result["summary"]["G1_multiplicity_control"]
        self.assertIn("Bonferroni", control["method"])
        self.assertEqual(control["tests"], len(self.config.environment.icq_delays))
        self.assertGreater(control["per_delay_confidence"], self.config.protocol.confidence)

    def test_frozen_dataclasses_reject_mutation(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.config.replications = 99  # type: ignore[misc]

    def test_preregistration_hash_and_tamper_detection(self) -> None:
        payload = ccsra.build_preregistration(self.config)
        self.assertTrue(ccsra.verify_preregistration(self.config, payload)["all_pass"])
        self.assertEqual(
            payload["primary_endpoint"]["response_feature_layout"],
            ccsra.RESPONSE_FEATURE_LAYOUT,
        )
        self.assertEqual(payload["implementation_revision"], ccsra.IMPLEMENTATION_REVISION)
        changed = replace(self.config, seed_start=self.config.seed_start + 1)
        self.assertFalse(ccsra.verify_preregistration(changed, payload)["all_pass"])

    def test_freeze_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preregistration.json"
            written = ccsra.write_preregistration(self.config, path)
            loaded, checks = ccsra.load_and_verify_preregistration(self.config, path)
            self.assertEqual(written, loaded)
            self.assertTrue(checks["all_pass"])


class ClaimFirewallTests(unittest.TestCase):
    def test_banned_claim_detector(self) -> None:
        self.assertEqual(ccsra.scan_claim(ccsra.MAXIMUM_CLAIM), ())
        self.assertIn("soul transfer", ccsra.scan_claim("This asserts soul transfer."))

    def test_identity_and_qualia_are_never_inferred(self) -> None:
        audit = {"status": "PASS"}
        decision = ccsra.automatic_decision(None, None, None, audit)
        self.assertEqual(decision["identity_claim"], "NOT_IDENTIFIABLE")
        self.assertEqual(decision["qualia_continuity"], "NOT_ASSUMED")
        self.assertEqual(decision["biological_viability"], "NOT_TESTED")
        self.assertFalse(decision["transmission_is_reconstruction"])


if __name__ == "__main__":
    unittest.main()
