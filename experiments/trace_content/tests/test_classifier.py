import unittest

import numpy as np

from experiments.trace_content.src import classifiers


class LinearProbeTests(unittest.TestCase):
    def test_pca_and_classifier_predict_without_label_input(self) -> None:
        rng = np.random.default_rng(5)
        values = rng.normal(size=(18, 6))
        labels = np.repeat(np.arange(3), 6)
        pca = classifiers.fit_pca(values, max_dimensions=4)
        model = classifiers.fit_ridge_classifier(pca.project(values, 4), labels, 0.1, np.arange(3))
        self.assertEqual(model.predict(pca.project(values[:2], 4)).shape, (2,))

    def test_classifier_rejects_labels_outside_frozen_class_set(self) -> None:
        with self.assertRaises(ValueError):
            classifiers.fit_ridge_classifier(np.eye(3), np.array([0, 1, 9]), 1.0, np.arange(3))
