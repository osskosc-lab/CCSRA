import unittest

import numpy as np

from experiments.porous_bridge.src import decoders


class DecoderLeakageTests(unittest.TestCase):
    def test_training_identity_duplicate_is_rejected(self) -> None:
        states = np.eye(3)
        targets = np.ones((3, 4))
        with self.assertRaises(ValueError):
            decoders.fit_ridge_gram_decoder(states, targets, 1.0, (1, 1, 2))

    def test_prediction_uses_only_environmental_state_shape(self) -> None:
        states = np.eye(3)
        targets = np.arange(12.0).reshape(3, 4)
        model = decoders.fit_ridge_gram_decoder(states, targets, 0.1, (0, 1, 2))
        self.assertEqual(model.predict(np.zeros(3)).shape, (1, 4))
        self.assertEqual(model.train_source_ids, (0, 1, 2))
