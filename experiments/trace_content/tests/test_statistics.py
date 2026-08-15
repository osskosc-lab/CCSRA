import unittest

import numpy as np

from experiments.trace_content.src import trace_content as trace


class TraceStatisticsTests(unittest.TestCase):
    def test_permutation_identity_test_is_reproducible(self) -> None:
        labels = np.repeat(np.arange(48), 4)
        result = trace._permutation_identity_test(labels.copy(), labels, trace.TraceConfig(permutation_samples=99))
        self.assertEqual(result["permutations"], 99)
        self.assertGreater(result["observed_accuracy"], result["null_mean"])

    def test_source_accuracy_has_one_value_per_source(self) -> None:
        labels = np.repeat(np.arange(48), 4)
        values = trace._source_accuracy(labels.copy(), labels, 48)
        self.assertEqual(values.shape, (48,))
        self.assertTrue(np.all(values == 1.0))
