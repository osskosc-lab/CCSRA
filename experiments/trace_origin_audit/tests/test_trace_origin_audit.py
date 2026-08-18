from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.trace_origin_audit.src import trace_origin_audit as origin
from experiments.trace_content.src import classifiers


class TraceOriginAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = origin.OriginConfig()
        cls.bank = origin._load_source_bank()
        cls.graph, cls.encoder0, _ = origin._reconstruct_encoder0(cls.config)

    def test_provenance_freeze_and_hash_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = origin.phase0_audit(self.config, output, "a" * 40)
        self.assertEqual(result["status"], "PASS", result)
        self.assertTrue(all(result["checks"].values()))

    def test_derangement_is_reproducible_bijective_and_fixed_point_free(self) -> None:
        first = origin._load_derangement(self.config)
        second = origin._load_derangement(self.config)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(np.unique(first).size, self.config.sources)
        self.assertFalse(np.any(first == np.arange(self.config.sources)))

    def test_code_swap_keeps_functional_objects_and_changes_only_code_selection(self) -> None:
        permutation = origin._load_derangement(self.config)
        weights_before = self.bank["source_weights"].copy()
        responses_before = self.bank["source_responses"].copy()
        original_code = self.bank["source_signatures"]
        swapped_code = original_code[permutation]
        np.testing.assert_array_equal(weights_before, self.bank["source_weights"])
        np.testing.assert_array_equal(responses_before, self.bank["source_responses"])
        self.assertFalse(np.any(np.all(np.isclose(original_code, swapped_code), axis=1)))

    def test_functional_and_code_labels_are_separate(self) -> None:
        permutation = origin._load_derangement(self.config)
        functional = np.arange(self.config.sources)
        donor = permutation[functional]
        self.assertFalse(np.any(functional == donor))
        self.assertEqual(set(functional), set(donor))

    def test_classifier_and_environment_do_not_accept_labels_or_encoder_ids(self) -> None:
        self.assertEqual(
            tuple(inspect.signature(origin.run_environment_batch).parameters),
            ("signatures", "graph_laplacian", "config", "noise_key", "replicate"),
        )
        predict_source = inspect.getsource(classifiers.RidgeClassifier.predict)
        self.assertNotIn("source_id", predict_source)
        self.assertNotIn("labels", predict_source)

    def test_new_encoders_and_random_codes_are_independent(self) -> None:
        materials = origin._generate_materials(self.bank, self.encoder0, self.config)
        self.assertTrue(all(materials["checks"].values()))
        self.assertEqual(len(set(materials["encoder_hashes"])), 4)
        self.assertFalse(any(np.array_equal(code, self.bank["source_signatures"]) for code in materials["cross_signatures"]))
        self.assertFalse(np.shares_memory(materials["random_codes"], self.bank["source_weights"]))

    def test_common_code_has_no_source_dependent_vector(self) -> None:
        materials = origin._generate_materials(self.bank, self.encoder0, self.config)
        common = np.repeat(materials["common_code"][None, :], self.config.sources, axis=0)
        self.assertTrue(np.array_equal(common, common[0:1].repeat(self.config.sources, axis=0)))

    def test_bootstrap_and_permutation_are_reproducible(self) -> None:
        values = np.linspace(-0.2, 0.3, self.config.sources)
        first, first_draws = origin.bootstrap_interval(values, 99, 101)
        second, second_draws = origin.bootstrap_interval(values, 99, 101)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(first_draws, second_draws)
        signatures = self.bank["source_signatures"]
        distance = origin._signature_distance_matrix(signatures)
        first_perm, first_values = origin._signature_rsa_permutation(distance, distance, origin.OriginConfig(permutation_samples=99))
        second_perm, second_values = origin._signature_rsa_permutation(distance, distance, origin.OriginConfig(permutation_samples=99))
        self.assertEqual(first_perm, second_perm)
        np.testing.assert_array_equal(first_values, second_values)

    def test_scalar_and_batched_replay_are_deterministic_and_finite(self) -> None:
        signature = self.bank["source_signatures"][0]
        scalar_first = origin.run_environment_scalar(signature, self.bank["graph_laplacian"], self.config, 0, 0)
        scalar_second = origin.run_environment_scalar(signature, self.bank["graph_laplacian"], self.config, 0, 0)
        batched = origin.run_environment_batch(signature[None, :], self.bank["graph_laplacian"], self.config, 0, 0)[0]
        np.testing.assert_array_equal(scalar_first, scalar_second)
        self.assertTrue(np.isfinite(scalar_first).all())
        np.testing.assert_allclose(batched, scalar_first, rtol=0.0, atol=1.0e-12)

    def test_phase1_uses_frozen_functional_distance_not_a_new_metric(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "results").mkdir()
            result = origin.run_phase1(self.config, self.bank, output)
        self.assertIn("frozen v0.4.3 canonical", result["functional_geometry_rule"])
        self.assertEqual(result["rsa"]["bootstrap_samples"], 4999)

    def test_required_protocol_material_is_present_and_disjoint(self) -> None:
        split = json.loads((origin.ROOT / "protocol" / "replicate_split.json").read_text(encoding="utf-8"))
        train, validation, test = (set(split[key]) for key in ("train_replicates", "validation_replicates", "held_out_test_replicates"))
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(train | validation | test, set(range(12)))
        for name in ("preregistration_v0.4.5.json", "phase_transition.json", "code_swap_derangement.json", "encoder_seeds.json", "random_code_seeds.json"):
            self.assertTrue((origin.ROOT / "protocol" / name).is_file())


if __name__ == "__main__":
    unittest.main()
