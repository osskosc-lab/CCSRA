from __future__ import annotations

import dataclasses
import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from ccsra import experiment as ccsra


class ProvenanceTests(unittest.TestCase):
    def test_source_hash_works_without_dunder_file_when_explicit(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"frozen source\n")
            path = Path(handle.name)
        try:
            module = types.ModuleType("interactive_session")
            self.assertEqual(
                ccsra.source_code_sha256(path, module),
                ccsra._sha256_bytes(b"frozen source\n"),
            )
        finally:
            path.unlink(missing_ok=True)

    def test_source_provenance_ambiguity_fails_safely(self) -> None:
        module = types.ModuleType("interactive_session")
        with self.assertRaisesRegex(
            ccsra.SourceProvenanceError, "STOP_SOURCE_PROVENANCE_UNRESOLVED"
        ):
            ccsra.source_code_sha256(module=module)


class StatisticsAndConfigurationTests(unittest.TestCase):
    def test_bootstrap_95_percent_interval_uses_025_975(self) -> None:
        result = ccsra.bootstrap_mean_interval([1.0, 2.0, 3.0], 100, 0.95, 1)
        self.assertAlmostEqual(result["lower_quantile"], 0.025)
        self.assertAlmostEqual(result["upper_quantile"], 0.975)

    def test_phase1c_grid_without_interior_is_configuration_error(self) -> None:
        config = ccsra.make_config("quick")
        config = dataclasses.replace(
            config,
            protocol=dataclasses.replace(config.protocol, alpha_grid=(0.1, 0.2)),
        )
        with self.assertRaisesRegex(
            ccsra.ConfigurationError, "STOP_PHASE1C_GRID_UNDEFINED"
        ):
            ccsra.run_phase1c(config)

    def test_g2_has_independent_separability_threshold(self) -> None:
        gates = ccsra.GateConfig()
        self.assertTrue(hasattr(gates, "minimum_environment_separability_fraction"))
        self.assertEqual(
            gates.minimum_environment_separability_fraction,
            gates.minimum_finite_fading_fraction,
        )


class CausalAndNumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = ccsra.make_config("quick")
        cls.seed = cls.config.seeds[0]
        cls.bundle = ccsra.prepare_development_bundle(cls.config, cls.seed)

    def test_condition_labels_are_unique(self) -> None:
        self.assertEqual(len(ccsra.CONDITIONS), len(set(ccsra.CONDITIONS)))
        developed = {
            name: ccsra.develop_b_condition(self.config, self.seed, name, self.bundle)
            for name in ccsra.CONDITIONS
        }
        pathways = [item.audit["pathway"] for item in developed.values()]
        self.assertEqual(len(pathways), len(set(pathways)))
        for name, item in developed.items():
            self.assertEqual(item.audit["condition"], name)
            self.assertEqual(item.audit["provenance_token_semantics"], "E_INSTANCE_ID")

    def test_paired_crn_policy_is_reproducible(self) -> None:
        first = ccsra.develop_b_condition(
            self.config, self.seed, "INTACT", self.bundle
        )
        second = ccsra.develop_b_condition(
            self.config, self.seed, "INTACT", self.bundle
        )
        np.testing.assert_array_equal(first.model.recurrent, second.model.recurrent)
        self.assertEqual(first.audit["noise_policy"], ccsra.NOISE_POLICY)

    def test_formal_ablations_have_exact_semantics(self) -> None:
        plastic = ccsra.develop_b_condition(
            self.config, self.seed, "PLASTICITY_ABLATION", self.bundle
        )
        severed = ccsra.develop_b_condition(
            self.config, self.seed, "ENVIRONMENT_PATHWAY_SEVERED", self.bundle
        )
        self.assertEqual(plastic.audit["plastic_rate"], 0.0)
        self.assertFalse(severed.audit["environment_transmission"])
        self.assertEqual(severed.audit["environment_state_shape"][0], self.config.protocol.development_steps)

    def test_spectral_radius_matches_exact_validation_bank(self) -> None:
        result = ccsra.validate_spectral_radius_parity()
        self.assertTrue(result["all_pass"], result)

    def test_quick_preset_completes_with_finite_values(self) -> None:
        record = ccsra.run_phase1b_seed(self.config, self.seed)
        values = list(record["errors"].values()) + [
            record["crg"],
            record["delta_crg_plastic"],
            record["delta_crg_pathway"],
        ]
        self.assertTrue(all(math.isfinite(value) for value in values))


class ClaimFirewallTests(unittest.TestCase):
    def test_claim_firewall_remains_active(self) -> None:
        self.assertEqual(ccsra.scan_claim("same consciousness"), ("same consciousness",))
        self.assertFalse(ccsra.scan_claim(ccsra.MAXIMUM_CLAIM))

    def test_banned_claims_remain_rejected(self) -> None:
        for claim in ccsra.BANNED_CLAIMS:
            self.assertIn(claim, ccsra.scan_claim(claim))


if __name__ == "__main__":
    unittest.main()
