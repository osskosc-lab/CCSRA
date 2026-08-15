"""Fixed PCA and linear ridge probes for source-identity trace measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCAProjector:
    mean: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray

    def project(self, values: np.ndarray, dimensions: int) -> np.ndarray:
        if dimensions < 1 or dimensions > self.components.shape[0]:
            raise ValueError("requested PCA dimension is outside the frozen training rank")
        return (np.asarray(values, dtype=float) - self.mean) @ self.components[:dimensions].T


def fit_pca(train_states: np.ndarray, max_dimensions: int = 64) -> PCAProjector:
    values = np.asarray(train_states, dtype=float)
    mean = values.mean(axis=0, keepdims=True)
    _, singular_values, right = np.linalg.svd(values - mean, full_matrices=False)
    return PCAProjector(mean=mean, components=right[:max_dimensions], singular_values=singular_values[:max_dimensions])


@dataclass(frozen=True)
class RidgeClassifier:
    alpha: float
    x_mean: np.ndarray
    y_mean: np.ndarray
    coefficients: np.ndarray
    class_ids: np.ndarray
    train_shape: tuple[int, int]

    def predict(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        scores = (x - self.x_mean) @ self.coefficients + self.y_mean
        return self.class_ids[np.argmax(scores, axis=1)]


def fit_ridge_classifier(train_values: np.ndarray, train_labels: np.ndarray, alpha: float, class_ids: np.ndarray) -> RidgeClassifier:
    x = np.asarray(train_values, dtype=float)
    labels = np.asarray(train_labels, dtype=int)
    classes = np.asarray(class_ids, dtype=int)
    if x.ndim != 2 or labels.shape != (x.shape[0],):
        raise ValueError("classifier requires one label per row")
    if not np.array_equal(classes, np.unique(classes)) or not np.isin(labels, classes).all():
        raise ValueError("classifier class identities are invalid")
    y = (labels[:, None] == classes[None, :]).astype(float)
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    centered = x - x_mean
    coefficients = np.linalg.solve(centered.T @ centered + alpha * np.eye(x.shape[1]), centered.T @ (y - y_mean))
    return RidgeClassifier(float(alpha), x_mean, y_mean, coefficients, classes, x.shape)


def select_alpha(
    train_values: np.ndarray,
    train_labels: np.ndarray,
    validation_values: np.ndarray,
    validation_labels: np.ndarray,
    candidates: tuple[float, ...],
    class_ids: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    rows = []
    for alpha in candidates:
        model = fit_ridge_classifier(train_values, train_labels, alpha, class_ids)
        accuracy = float(np.mean(model.predict(validation_values) == validation_labels))
        rows.append({"alpha": float(alpha), "validation_accuracy": accuracy})
    best = max(rows, key=lambda item: item["validation_accuracy"])
    return float(best["alpha"]), rows
