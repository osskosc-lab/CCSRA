#!/usr/bin/env python3
"""Independent numerical validation for CCSRA v0.4.5 output artifacts.

The statistics below intentionally do not import the primary v0.4.5 module.
They re-aggregate raw rows and rerun all preregistered bootstrap/permutation
draws using a separate local implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCES = 48
TEST_REPLICATES = {8, 9, 10, 11}
CHANCE = 1.0 / SOURCES
BOOTSTRAPS = 4999


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and ordered[end] == ordered[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    left = rankdata(first)
    right = rankdata(second)
    left -= left.mean()
    right -= right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denominator <= 1.0e-15 else float(np.dot(left, right) / denominator)


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def source_interval(values: np.ndarray, seed: int, confidence: float = 0.95) -> tuple[dict[str, float], np.ndarray]:
    values = np.asarray(values, dtype=float)
    if values.shape != (SOURCES,) or not np.isfinite(values).all():
        raise ValueError("validator requires one finite value per source")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    indices = rng.integers(0, SOURCES, size=(BOOTSTRAPS, SOURCES))
    draws = values[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return ({
        "estimate": float(values.mean()),
        "lcb": float(np.quantile(draws, alpha)),
        "ucb": float(np.quantile(draws, 1.0 - alpha)),
    }, draws)


def close_interval(expected: dict[str, Any], actual: dict[str, float], lower: str = "lcb95", upper: str = "ucb95") -> bool:
    return all(abs(float(expected[key]) - actual[source]) <= 1.0e-12 for key, source in (("estimate", "estimate"), (lower, "lcb"), (upper, "ucb")))


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def correctness_by_source(data: list[dict[str, str]], condition: str | None = None, correct_column: str = "correct") -> np.ndarray:
    output = np.empty(SOURCES, dtype=float)
    for source_id in range(SOURCES):
        selected = [
            int(row[correct_column])
            for row in data
            if int(row["source_id"]) == source_id and (condition is None or row["condition"] == condition)
        ]
        if len(selected) != 4:
            raise ValueError(f"source {source_id}: expected exactly four held-out rows")
        output[source_id] = float(np.mean(selected))
    return output


def validate_phase1(root: Path, decision: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    data = rows(root / "results" / "phase1_signature_rsa.csv")
    sig = np.zeros((SOURCES, SOURCES), dtype=float)
    env = np.zeros_like(sig)
    func = np.zeros_like(sig)
    for row in data:
        first, second = int(row["source_id_first"]), int(row["source_id_second"])
        for matrix, column in ((sig, "D_sig"), (env, "D_E_frozen"), (func, "D_func_frozen")):
            matrix[first, second] = matrix[second, first] = float(row[column])
    rng = np.random.default_rng(np.random.SeedSequence(45301))
    sig_draws = np.empty(BOOTSTRAPS)
    func_draws = np.empty(BOOTSTRAPS)
    for index in range(BOOTSTRAPS):
        sampled = rng.integers(0, SOURCES, size=SOURCES)
        e = env[np.ix_(sampled, sampled)]
        sig_draws[index] = spearman(upper(sig[np.ix_(sampled, sampled)]), upper(e))
        func_draws[index] = spearman(upper(func[np.ix_(sampled, sampled)]), upper(e))
    delta_draws = sig_draws - func_draws
    observed_sig = spearman(upper(sig), upper(env))
    observed_func = spearman(upper(func), upper(env))
    recomputed = {
        "rsa_signature": {"estimate": observed_sig, "lcb95": float(np.quantile(sig_draws, .025)), "ucb95": float(np.quantile(sig_draws, .975))},
        "rsa_functional_frozen": {"estimate": observed_func},
        "delta_rsa_signature_minus_functional": {"estimate": observed_sig - observed_func, "lcb95": float(np.quantile(delta_draws, .025)), "ucb95": float(np.quantile(delta_draws, .975))},
    }
    rng = np.random.default_rng(np.random.SeedSequence(45302))
    permutation = np.empty(4999)
    for index in range(permutation.size):
        labels = rng.permutation(SOURCES)
        permutation[index] = spearman(upper(sig), upper(env[np.ix_(labels, labels)]))
    stored_bootstrap = np.load(root / "results" / "phase1_signature_rsa_bootstrap.npz")
    stored_permutation = np.load(root / "results" / "phase1_signature_rsa_permutation.npy")
    reported = decision["phase_summaries"]["phase1"]
    checks = {
        "phase1_pair_count": len(data) == SOURCES * (SOURCES - 1) // 2,
        "phase1_bootstrap_values_recomputed": bool(np.array_equal(sig_draws, stored_bootstrap["rsa_signature_draws"]) and np.array_equal(func_draws, stored_bootstrap["rsa_functional_draws"]) and np.array_equal(delta_draws, stored_bootstrap["delta_rsa_draws"])),
        "phase1_permutation_values_recomputed": bool(np.array_equal(permutation, stored_permutation)),
        "phase1_summary_recomputed": all(
            abs(recomputed[key][field] - reported["rsa"][key][field]) <= 1.0e-12
            for key in ("rsa_signature", "delta_rsa_signature_minus_functional")
            for field in ("estimate", "lcb95", "ucb95")
        ) and abs(recomputed["rsa_functional_frozen"]["estimate"] - reported["rsa"]["rsa_functional_frozen"]["estimate"]) <= 1.0e-12,
        "phase1_permutation_summary_recomputed": abs(float(permutation.mean()) - reported["permutation"]["null_mean"]) <= 1.0e-12 and _p(permutation, observed_sig) == reported["permutation"]["p_one_sided"] and hashlib.sha256(permutation.tobytes()).hexdigest() == reported["permutation"]["values_sha256"],
    }
    return checks, {"phase1": recomputed, "phase1_permutation_p": _p(permutation, observed_sig)}


def _p(values: np.ndarray, observed: float) -> float:
    return float((1 + np.count_nonzero(values >= observed)) / (values.size + 1))


def validate_phase2(root: Path, decision: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    data = rows(root / "results" / "phase2_code_swap_predictions.csv")
    acc_function = correctness_by_source(data, correct_column="correct_functional_source")
    acc_code = correctness_by_source(data, correct_column="correct_code_donor")
    delta, draws_delta = source_interval(acc_code - acc_function, 45311)
    code_chance, draws_code = source_interval(acc_code - CHANCE, 45312)
    function_chance, draws_function = source_interval(acc_function - CHANCE, 45313)
    stored = np.load(root / "results" / "phase2_code_swap_bootstrap.npz")
    reported = decision["phase_summaries"]["phase2"]
    checks = {
        "phase2_heldout_rows_only": {int(row["replicate"]) for row in data} == TEST_REPLICATES,
        "phase2_function_and_code_labels_distinct": all(row["functional_source_id"] != row["code_donor_id"] for row in data),
        "phase2_bootstrap_values_recomputed": bool(np.array_equal(draws_delta, stored["delta_code_draws"]) and np.array_equal(draws_code, stored["code_minus_chance_draws"]) and np.array_equal(draws_function, stored["functional_minus_chance_draws"])),
        "phase2_summary_recomputed": close_interval(reported["delta_code"], delta) and close_interval(reported["acc_code_donor_minus_chance"], code_chance) and close_interval(reported["acc_functional_source_minus_chance"], function_chance),
    }
    return checks, {"phase2": {"delta_code": delta, "code_minus_chance": code_chance, "functional_minus_chance": function_chance}}


def validate_phase3(root: Path, decision: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    data = rows(root / "results" / "phase3_cross_encoder_predictions.csv")
    per_encoder = []
    for encoder in ("Enc_1", "Enc_2", "Enc_3", "Enc_4"):
        per_encoder.append(correctness_by_source([row for row in data if row["encoder_id"] == encoder]))
    aggregate = np.mean(np.stack(per_encoder), axis=0)
    interval, draws = source_interval(aggregate, 45329)
    chance, chance_draws = source_interval(aggregate - CHANCE, 45330)
    stored = np.load(root / "results" / "phase3_cross_encoder_bootstrap.npz")
    reported = decision["phase_summaries"]["phase3"]
    checks = {
        "phase3_expected_encoder_set": {row["encoder_id"] for row in data} == {"Enc_1", "Enc_2", "Enc_3", "Enc_4"},
        "phase3_bootstrap_values_recomputed": bool(np.array_equal(draws, stored["aggregate_draws"]) and np.array_equal(chance_draws, stored["aggregate_minus_chance_draws"])),
        "phase3_summary_recomputed": close_interval(reported["acc_cross_encoder"], interval) and close_interval(reported["acc_cross_encoder_minus_chance"], chance),
    }
    return checks, {"phase3": {"acc_cross": interval, "acc_cross_minus_chance": chance}}


def validate_phase4(root: Path, decision: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    data = rows(root / "results" / "phase4_random_code_predictions.csv")
    random_accuracy = correctness_by_source(data)
    with np.load(root / "artifacts" / "frozen_original_classifier.npz", allow_pickle=False) as original:
        source_accuracy = np.empty(SOURCES, dtype=float)
        for source_id in range(SOURCES):
            selected = original["original_test_labels"] == source_id
            source_accuracy[source_id] = np.mean(original["original_test_predictions"][selected] == source_id)
    random_interval, random_draws = source_interval(random_accuracy, 45341)
    random_chance, chance_draws = source_interval(random_accuracy - CHANCE, 45342)
    diff95, diff95_draws = source_interval(source_accuracy - random_accuracy, 45343)
    diff90, diff90_draws = source_interval(source_accuracy - random_accuracy, 45344, confidence=.90)
    stored = np.load(root / "results" / "phase4_random_code_bootstrap.npz")
    reported = decision["phase_summaries"]["phase4"]
    checks = {
        "phase4_bootstrap_values_recomputed": bool(np.array_equal(random_draws, stored["random_draws"]) and np.array_equal(chance_draws, stored["random_minus_chance_draws"]) and np.array_equal(diff95_draws, stored["source_minus_random_draws_95"]) and np.array_equal(diff90_draws, stored["source_minus_random_draws_90"])),
        "phase4_summary_recomputed": close_interval(reported["acc_random_code"], random_interval) and close_interval(reported["acc_random_code_minus_chance"], random_chance) and close_interval(reported["source_minus_random_ci95"], diff95) and all(abs(float(reported["equivalence"][key]) - float(value)) <= 1.0e-12 for key, value in (("estimate", diff90["estimate"]), ("lcb90", diff90["lcb"]), ("ucb90", diff90["ucb"]))),
    }
    return checks, {"phase4": {"random": random_interval, "random_minus_chance": random_chance, "source_minus_random_90": diff90}}


def validate_phase5(root: Path, decision: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    data = rows(root / "results" / "phase5_common_code_predictions.csv")
    common = correctness_by_source(data, condition="common_code")
    null = correctness_by_source(data, condition="null")
    common_interval, common_draws = source_interval(common, 45351)
    chance, chance_draws = source_interval(common - CHANCE, 45352)
    null_interval, null_draws = source_interval(null, 45353)
    stored = np.load(root / "results" / "phase5_common_code_bootstrap.npz")
    reported = decision["phase_summaries"]["phase5"]
    checks = {
        "phase5_expected_conditions": {row["condition"] for row in data} == {"common_code", "null"},
        "phase5_bootstrap_values_recomputed": bool(np.array_equal(common_draws, stored["common_draws"]) and np.array_equal(chance_draws, stored["common_minus_chance_draws"]) and np.array_equal(null_draws, stored["null_draws"])),
        "phase5_summary_recomputed": close_interval(reported["acc_common_code"], common_interval) and close_interval(reported["acc_common_code_minus_chance"], chance) and close_interval(reported["acc_null"], null_interval),
    }
    return checks, {"phase5": {"common": common_interval, "common_minus_chance": chance, "null": null_interval}}


def validate_states(root: Path) -> dict[str, bool]:
    with np.load(root / "results" / "environment_states.npz", allow_pickle=False) as states:
        expected = {
            "code_swap": (48, 12, 128),
            "cross_encoder": (4, 48, 12, 128),
            "random_code": (48, 12, 128),
            "common_code": (48, 12, 128),
            "null": (48, 12, 128),
        }
        return {
            "expected_environment_state_cells": all(states[key].shape == shape for key, shape in expected.items()),
            "all_environment_state_values_finite": all(np.isfinite(states[key]).all() for key in expected),
            "common_state_identical_across_sources": bool(np.array_equal(states["common_code"], states["common_code"][0:1].repeat(48, axis=0))),
            "null_state_identical_across_sources": bool(np.array_equal(states["null"], states["null"][0:1].repeat(48, axis=0))),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output
    decision = load_json(root / "artifacts" / "decision.json")
    if decision.get("final_decision") == "STOP_PROVENANCE_OR_SPEC_MISMATCH":
        result = {"validator": "independent source-level recomputation", "status": "NOT_RUN", "reason": "Phase 0 hard stop"}
        dump_json(root / "artifacts" / "independent_validation.json", result)
        return 0
    checks: dict[str, bool] = {}
    recomputed: dict[str, Any] = {}
    for function in (validate_phase1, validate_phase2, validate_phase3, validate_phase4, validate_phase5):
        phase_checks, phase_values = function(root, decision)
        checks.update(phase_checks)
        recomputed.update(phase_values)
    checks.update(validate_states(root))
    status = "PASS" if all(checks.values()) else "FAIL"
    result = {
        "validator": "independent source-level bootstrap and permutation replay",
        "status": status,
        "checks": checks,
        "recomputed": recomputed,
        "decision": decision["final_decision"],
    }
    dump_json(root / "artifacts" / "independent_validation.json", result)
    audit_path = root / "artifacts" / "audit.json"
    audit = load_json(audit_path)
    audit["independent_validation"] = status
    audit["status"] = "PASS" if audit.get("status") == "PASS" and status == "PASS" else "FAIL"
    dump_json(audit_path, audit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
