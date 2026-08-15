"""Statistics, immutable serialization, and audit helpers for v0.4.3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


def sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_hash(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks, implemented locally so RSA is reproducible without scipy."""
    values = np.asarray(values, dtype=float).ravel()
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    cursor = 0
    while cursor < values.size:
        end = cursor + 1
        while end < values.size and sorted_values[end] == sorted_values[cursor]:
            end += 1
        ranks[order[cursor:end]] = (cursor + 1 + end) / 2.0
        cursor = end
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    first_rank = rankdata(first)
    second_rank = rankdata(second)
    first_centered = first_rank - first_rank.mean()
    second_centered = second_rank - second_rank.mean()
    denominator = float(np.linalg.norm(first_centered) * np.linalg.norm(second_centered))
    if denominator <= 1.0e-15:
        return 0.0
    return float(np.dot(first_centered, second_centered) / denominator)


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-15:
        return 1.0
    return float(1.0 - np.dot(first, second) / denominator)


def upper_values(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float)[np.triu_indices(matrix.shape[0], k=1)]


def percentile_interval(values: Iterable[float], bootstrap_samples: int, seed: int) -> dict:
    values = np.asarray(list(values), dtype=float)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
        raise ValueError("bootstrap values must be one-dimensional, non-empty, and finite")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(bootstrap_samples, values.size))
    means = values[indices].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "lcb95": float(np.quantile(means, 0.025)),
        "ucb95": float(np.quantile(means, 0.975)),
        "bootstrap_samples": int(bootstrap_samples),
    }


def source_rsa_bootstrap(
    source_distances: np.ndarray,
    environmental_distances: np.ndarray,
    scrambled_distances: np.ndarray,
    bootstrap_samples: int,
    seed: int,
) -> dict:
    """Source-identity bootstrap; resamples sources, never pair cells as observations."""
    source_distances = np.asarray(source_distances, dtype=float)
    environmental_distances = np.asarray(environmental_distances, dtype=float)
    scrambled_distances = np.asarray(scrambled_distances, dtype=float)
    n = source_distances.shape[0]
    if source_distances.shape != (n, n) or environmental_distances.shape != (n, n) or scrambled_distances.shape != (n, n):
        raise ValueError("RSA distance matrices must be equal square matrices")
    observed = spearman(upper_values(source_distances), upper_values(environmental_distances))
    observed_scrambled = spearman(upper_values(source_distances), upper_values(scrambled_distances))
    rng = np.random.default_rng(seed)
    rsa_values = np.empty(bootstrap_samples)
    delta_values = np.empty(bootstrap_samples)
    for index in range(bootstrap_samples):
        selected = rng.integers(0, n, size=n)
        source_selected = source_distances[np.ix_(selected, selected)]
        environmental_selected = environmental_distances[np.ix_(selected, selected)]
        scrambled_selected = scrambled_distances[np.ix_(selected, selected)]
        rsa = spearman(upper_values(source_selected), upper_values(environmental_selected))
        rsa_scrambled = spearman(upper_values(source_selected), upper_values(scrambled_selected))
        rsa_values[index] = rsa
        delta_values[index] = rsa - rsa_scrambled
    return {
        "rsa_intact": {
            "estimate": float(observed),
            "lcb95": float(np.quantile(rsa_values, 0.025)),
            "ucb95": float(np.quantile(rsa_values, 0.975)),
        },
        "rsa_scrambled": {"estimate": float(observed_scrambled)},
        "delta_intact_minus_scrambled": {
            "estimate": float(observed - observed_scrambled),
            "lcb95": float(np.quantile(delta_values, 0.025)),
            "ucb95": float(np.quantile(delta_values, 0.975)),
        },
        "bootstrap_samples": int(bootstrap_samples),
    }


def rsa_permutation_test(source_distances: np.ndarray, environmental_distances: np.ndarray, permutations: int, seed: int) -> dict:
    source_distances = np.asarray(source_distances, dtype=float)
    environmental_distances = np.asarray(environmental_distances, dtype=float)
    observed = spearman(upper_values(source_distances), upper_values(environmental_distances))
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for index in range(permutations):
        labels = rng.permutation(source_distances.shape[0])
        null[index] = spearman(upper_values(source_distances), upper_values(environmental_distances[np.ix_(labels, labels)]))
    return {
        "observed_rsa": float(observed),
        "permutations": int(permutations),
        "null_mean": float(null.mean()),
        "null_ucb95": float(np.quantile(null, 0.95)),
        "p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (permutations + 1)),
        "null_sha256": hashlib.sha256(null.tobytes()).hexdigest(),
    }


def canonical_crg(error_null: float, error_arm: float, epsilon: float = 1.0e-12) -> float:
    return float((error_null - error_arm) / (error_null + epsilon))


def all_finite(rows: list[dict], numeric_fields: tuple[str, ...]) -> bool:
    return all(math.isfinite(float(row[field])) for row in rows for field in numeric_fields)
