import unittest

import numpy as np

from experiments.porous_bridge.src import diagnostics


class StatisticsTests(unittest.TestCase):
    def test_source_rsa_bootstrap_and_permutation_use_source_matrices(self) -> None:
        source = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
        environmental = source.copy()
        scrambled = np.array([[0.0, 3.0, 1.0], [3.0, 0.0, 2.0], [1.0, 2.0, 0.0]])
        result = diagnostics.source_rsa_bootstrap(source, environmental, scrambled, 100, 7)
        permutation = diagnostics.rsa_permutation_test(source, environmental, 99, 8)
        self.assertGreater(result["rsa_intact"]["estimate"], 0.99)
        self.assertEqual(permutation["permutations"], 99)

    def test_ranked_spearman_and_bootstrap_are_finite(self) -> None:
        self.assertAlmostEqual(diagnostics.spearman(np.array([1, 2, 3]), np.array([3, 2, 1])), -1.0)
        interval = diagnostics.percentile_interval([1.0, 2.0, 3.0], 100, 9)
        self.assertTrue(np.isfinite(interval["lcb95"]))
