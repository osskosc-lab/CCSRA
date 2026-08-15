import unittest

import numpy as np

from experiments.porous_bridge.src import porous_bridge as bridge


class ControlTests(unittest.TestCase):
    def test_scramble_and_orthogonal_control_invariants(self) -> None:
        bank, _, _, _ = bridge.build_source_bank(bridge.BridgeConfig(source_count=1))
        entry = bank[0]
        self.assertAlmostEqual(np.linalg.norm(entry["m_intact"]), np.linalg.norm(entry["m_scrambled"]), places=12)
        _, dot = bridge._orthogonal_state(entry, bridge.BridgeConfig(source_count=1))
        self.assertLessEqual(abs(dot), bridge.BridgeConfig().orthogonal_tolerance)

    def test_phase6_hierarchy_never_evaluates_child_after_parent_failure(self) -> None:
        result = bridge.evaluate_phase6_hierarchical([-0.1, -0.2], [0.5, 0.5], [0.5, 0.5], bridge.BridgeConfig(bootstrap_samples=100))
        self.assertEqual(result["G_R"]["status"], "FAIL")
        self.assertEqual(result["G_E"], "NOT_ELIGIBLE_PARENT_GATE_FAILED")
        self.assertEqual(result["G_S"], "NOT_ELIGIBLE_PARENT_GATE_FAILED")
