import unittest

from experiments.trace_content.src import trace_content as trace


class ReplicateSplitTests(unittest.TestCase):
    def test_replicate_splits_are_disjoint_and_cover_all_replicates(self) -> None:
        config = trace.TraceConfig()
        train, validation, test = map(set, (config.train_replicates, config.validation_replicates, config.test_replicates))
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(train | validation | test, set(range(12)))

    def test_replicate_dynamics_replay_without_source_metadata_input(self) -> None:
        with __import__("numpy").load(trace.V043 / "results" / "phase1_source_states.npz") as data:
            signature, graph = data["source_signatures"][0], data["graph_laplacian"]
        first = trace._run_environment_replicate(signature, 0, 0, graph, trace.TraceConfig())
        second = trace._run_environment_replicate(signature, 0, 0, graph, trace.TraceConfig())
        self.assertTrue((first[0] == second[0]).all())
