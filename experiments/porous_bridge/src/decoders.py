"""Frozen, source-level ridge decoder used only after the D1 geometry gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def normalized_frobenius_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Fixed primary geometry score; values are cosine similarities of Gram matrices."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-15:
        return 0.0
    return float(np.sum(first * second) / denominator)


@dataclass(frozen=True)
class RidgeGramDecoder:
    """Multi-output ridge model; its inputs are environmental states only."""

    alpha: float
    x_mean: np.ndarray
    y_mean: np.ndarray
    coefficients: np.ndarray
    train_source_ids: tuple[int, ...]
    rank: int
    singular_values: np.ndarray
    condition_number: float

    def predict(self, environmental_state: np.ndarray) -> np.ndarray:
        x = np.asarray(environmental_state, dtype=float).reshape(1, -1)
        return (x - self.x_mean) @ self.coefficients + self.y_mean


def fit_ridge_gram_decoder(
    environmental_states: np.ndarray,
    gram_targets: np.ndarray,
    alpha: float,
    train_source_ids: tuple[int, ...],
) -> RidgeGramDecoder:
    """Fit from M_E to flattened source-response Gram matrices, never W_A/Y_A at prediction."""
    x = np.asarray(environmental_states, dtype=float)
    y = np.asarray(gram_targets, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("decoder inputs and targets must be matched two-dimensional source rows")
    if x.shape[0] != len(train_source_ids):
        raise ValueError("one training environmental state is required per declared source identity")
    if len(set(train_source_ids)) != len(train_source_ids):
        raise ValueError("duplicate source identity in decoder training split")
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = y.mean(axis=0, keepdims=True)
    centered_x = x - x_mean
    centered_y = y - y_mean
    system = centered_x.T @ centered_x + alpha * np.eye(centered_x.shape[1])
    coefficients = np.linalg.solve(system, centered_x.T @ centered_y)
    singular_values = np.linalg.svd(centered_x, compute_uv=False)
    nonzero = singular_values[singular_values > 1.0e-12]
    condition_number = float(nonzero.max() / nonzero.min()) if nonzero.size else float("inf")
    return RidgeGramDecoder(
        alpha=float(alpha),
        x_mean=x_mean,
        y_mean=y_mean,
        coefficients=coefficients,
        train_source_ids=tuple(int(i) for i in train_source_ids),
        rank=int(np.linalg.matrix_rank(centered_x)),
        singular_values=singular_values,
        condition_number=condition_number,
    )


def choose_ridge_decoder(
    train_states: np.ndarray,
    train_targets: np.ndarray,
    validation_states: np.ndarray,
    validation_targets: np.ndarray,
    train_source_ids: tuple[int, ...],
    alpha_candidates: tuple[float, ...],
) -> tuple[RidgeGramDecoder, list[dict[str, float]]]:
    """Choose a frozen decoder from validation only; test identities are not accepted here."""
    rows: list[dict[str, float]] = []
    models: list[RidgeGramDecoder] = []
    for alpha in alpha_candidates:
        model = fit_ridge_gram_decoder(train_states, train_targets, alpha, train_source_ids)
        predictions = model.predict(validation_states)
        scores = [
            normalized_frobenius_similarity(prediction.reshape(target.shape), target)
            for prediction, target in zip(predictions, validation_targets, strict=True)
        ]
        rows.append({"alpha": float(alpha), "validation_mean_similarity": float(np.mean(scores))})
        models.append(model)
    best = max(range(len(models)), key=lambda index: rows[index]["validation_mean_similarity"])
    return models[best], rows
