import dataclasses
import hashlib
from pathlib import Path
import unittest

import numpy as np

from experiments.porous_reset import porous_reset as pr
from ccsra.experiment import causal_reconstruction_gain, functional_reconstruction_error


class PorousResetAuditTests(unittest.TestCase):
    def test_original_inputs_match_received_hashes(self) -> None:
        root = Path(__file__).parents[1] / "experiments" / "porous_reset" / "inputs"
        expected = {
            "CCSRA_v0.4.2_POROUS_RESET.original.py": "28ca089c089c938ecb73c741f06423360ddb842b0abe3b7682bb4dd9ddab8fde",
            "CCSRA_v0.4.2_POROUS_RESET_prereg.original.json": "4cdf5c7ca4d3eb486c912dfafb36f446ec909e2c32e259a22e0fdca53f0f1e82",
        }
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)

    def test_reset_invariants(self) -> None:
        cfg = pr.EnvConfig(n_nodes=8)
        original = pr.EnvState(np.arange(8.0), np.linspace(-2, 3, 8))

        erased = original.copy()
        pr.apply_reset("erase", erased, cfg, np.random.default_rng(1))
        np.testing.assert_array_equal(erased.q, original.q)
        np.testing.assert_allclose(erased.m, original.m * 0.1)

        scrambled = original.copy()
        pr.apply_reset("scramble", scrambled, cfg, np.random.default_rng(2))
        np.testing.assert_array_equal(np.sort(scrambled.m), np.sort(original.m))
        self.assertAlmostEqual(np.linalg.norm(scrambled.m), np.linalg.norm(original.m))

        pulsed = original.copy()
        pr.apply_reset("pulse_control", pulsed, cfg, np.random.default_rng(3))
        np.testing.assert_array_equal(pulsed.m, original.m)
        self.assertFalse(np.array_equal(pulsed.q, original.q))

        for arm in ("retain", "sham", "null", "direct_leak"):
            state = original.copy()
            pr.apply_reset(arm, state, cfg, np.random.default_rng(4))
            np.testing.assert_array_equal(state.q, original.q)
            np.testing.assert_array_equal(state.m, original.m)

    def test_run_seed_uses_canonical_null_referenced_crg(self) -> None:
        ecfg = pr.EnvConfig(n_nodes=16, exposure_steps=8, washout_steps=5)
        xcfg = pr.ExperimentConfig(n_probes=10, window_delays=(2, 4, 6, 8), bootstrap_B=50)
        records = pr.run_seed(7, ecfg, xcfg)
        self.assertEqual(len(records), len(pr.ARMS) * 4)
        for window in ("W1", "W2", "W3", "W4"):
            rows = {r["arm"]: r for r in records if r["window"] == window}
            self.assertEqual(rows["null"]["crg"], 0.0)
            null_error = rows["null"]["reconstruction_error"]
            for row in rows.values():
                self.assertAlmostEqual(
                    row["crg"],
                    causal_reconstruction_gain(null_error, row["reconstruction_error"]),
                )
                self.assertTrue(np.isfinite(row["crg"]))

    def test_canonical_error_identity(self) -> None:
        rng = np.random.default_rng(19)
        first = rng.normal(size=(12, 5))
        second = rng.normal(size=(12, 5))
        self.assertGreaterEqual(functional_reconstruction_error(first, second), 0.0)
        self.assertAlmostEqual(functional_reconstruction_error(first, first), 0.0)


if __name__ == "__main__":
    unittest.main()
