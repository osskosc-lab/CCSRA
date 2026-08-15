import tempfile
import unittest
from pathlib import Path

from experiments.porous_bridge.src import porous_bridge as bridge


class ProvenanceAuditTests(unittest.TestCase):
    def test_frozen_v042_artifacts_and_spec_pass_phase_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = bridge.phase0_audit(bridge.BridgeConfig(), Path(directory))
        self.assertEqual(result["status"], "PASS", result)
        self.assertTrue(all(result["checks"].values()))
