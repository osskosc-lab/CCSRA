import tempfile
import unittest
from pathlib import Path

from experiments.trace_content.src import trace_content as trace


class TraceProvenanceTests(unittest.TestCase):
    def test_v043_frozen_input_audit_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = trace.phase0_audit(trace.TraceConfig(), Path(directory))
        self.assertEqual(result["status"], "PASS", result)
