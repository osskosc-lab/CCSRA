import unittest

import numpy as np

from experiments.porous_bridge.src import diagnostics, porous_bridge as bridge


class OracleTests(unittest.TestCase):
    def test_endpoint_oracle_has_positive_known_direction(self) -> None:
        rows, rho, delta = bridge._oracle_rows(51000, "endpoint")
        self.assertGreater(rho, 0.0)
        self.assertGreater(delta, 0.0)
        for row in rows:
            independent = diagnostics.canonical_crg(row["error_null"], row["reconstruction_error"])
            self.assertAlmostEqual(row["crg"], independent)

    def test_receiver_oracle_has_positive_known_direction(self) -> None:
        _, rho, delta = bridge._oracle_rows(52000, "receiver")
        self.assertGreater(rho, 0.0)
        self.assertGreater(delta, 0.0)
