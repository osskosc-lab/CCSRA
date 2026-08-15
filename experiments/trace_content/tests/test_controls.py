import unittest

import numpy as np

from experiments.trace_content.src import trace_content as trace


class TraceControlTests(unittest.TestCase):
    def test_scramble_preserves_exact_values_and_norm(self) -> None:
        with np.load(trace.V043 / "results" / "phase1_source_states.npz") as source:
            signature, graph = source["source_signatures"][0], source["graph_laplacian"]
        state, _ = trace._run_environment_replicate(signature, 0, 1, graph, trace.TraceConfig())
        rng = np.random.default_rng(np.random.SeedSequence([44001, 0, 1]))
        scrambled = state[rng.permutation(state.size)]
        self.assertTrue(np.array_equal(np.sort(state), np.sort(scrambled)))
        self.assertAlmostEqual(np.linalg.norm(state), np.linalg.norm(scrambled), places=12)

    def test_chance_is_exact_48_way_value(self) -> None:
        self.assertEqual(trace.TraceConfig().chance, 1.0 / 48.0)
