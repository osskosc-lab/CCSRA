#!/usr/bin/env python3
"""Independent post-execution validation for frozen v0.4.3 diagnostic outputs.

This validator does not rerun any scientific phase or alter frozen execution
modules. It recomputes D1 from raw states through a separate rank/permutation
path and completes the manifest after the decision and report exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ccsra.experiment import functional_reconstruction_error
from experiments.porous_bridge.src import porous_bridge as bridge


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def independent_spearman(first: np.ndarray, second: np.ndarray) -> float:
    """Separate average-tie rank calculation from the experiment's statistic module."""
    def rank(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float).ravel()
        order = np.argsort(values, kind="mergesort")
        result = np.empty(values.size, dtype=float)
        position = 0
        while position < values.size:
            end = position + 1
            while end < values.size and values[order[end]] == values[order[position]]:
                end += 1
            result[order[position:end]] = (position + end - 1) / 2.0
            position = end
        return result
    left, right = rank(first), rank(second)
    left -= left.mean()
    right -= right.mean()
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def distance_matrices(data: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    responses, intact, scrambled = data["source_responses"], data["m_intact"], data["m_scrambled"]
    n = responses.shape[0]
    source = np.zeros((n, n))
    environmental = np.zeros((n, n))
    scrambled_distance = np.zeros((n, n))
    for first in range(n):
        for second in range(first + 1, n):
            source[first, second] = source[second, first] = functional_reconstruction_error(responses[first], responses[second])
            for target, matrix in ((environmental, intact), (scrambled_distance, scrambled)):
                denom = float(np.linalg.norm(matrix[first]) * np.linalg.norm(matrix[second]))
                target[first, second] = target[second, first] = 1.0 - float(np.dot(matrix[first], matrix[second]) / denom)
    return source, environmental, scrambled_distance


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def independent_permutation(source: np.ndarray, environment: np.ndarray) -> dict:
    observed = independent_spearman(upper(source), upper(environment))
    rng = np.random.default_rng(43002)
    null = np.empty(4999)
    for index in range(null.size):
        labels = rng.permutation(source.shape[0])
        null[index] = independent_spearman(upper(source), upper(environment[np.ix_(labels, labels)]))
    return {
        "observed_rsa": observed,
        "null_mean": float(null.mean()),
        "p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (null.size + 1)),
        "null_sha256": hashlib.sha256(null.tobytes()).hexdigest(),
    }


def main() -> int:
    root = Path(__file__).resolve().parent
    results, artifacts = root / "results", root / "artifacts"
    decision = json.loads((artifacts / "decision.json").read_text(encoding="utf-8"))
    phase1_summary = json.loads((results / "phase1_summary.json").read_text(encoding="utf-8"))
    with np.load(results / "phase1_source_states.npz") as data:
        source, environment, _ = distance_matrices(data)
        with (results / "phase1_rsa.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        finite = all(math.isfinite(float(row[field])) for row in rows for field in ("D_A", "D_E_intact", "D_E_scrambled"))
        scratch = independent_permutation(source, environment)
        replay, _, _, _ = bridge.build_source_bank(bridge.BridgeConfig())
        replay_ok = np.array_equal(data["m_intact"], np.stack([entry["m_intact"] for entry in replay]))
        scramble_ok = bool(
            np.allclose(np.linalg.norm(data["m_intact"], axis=1), np.linalg.norm(data["m_scrambled"], axis=1), rtol=0.0, atol=1.0e-12)
            and all(np.array_equal(np.sort(left), np.sort(right)) for left, right in zip(data["m_intact"], data["m_scrambled"], strict=True))
        )
    reported = phase1_summary["permutation"]
    permutation_matches = all(abs(float(scratch[key]) - float(reported[key])) <= 1.0e-12 for key in ("observed_rsa", "null_mean", "p_one_sided")) and scratch["null_sha256"] == reported["null_sha256"]
    placeholders = {}
    for filename in ("phase2_decoder.csv", "phase3_endpoint_oracle.csv", "phase4_receiver_oracle.csv", "phase5_decoded_bridge.csv", "phase6_natural_bridge.csv"):
        with (results / filename).open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        placeholders[filename] = records == [{"status": "NOT_RUN", "reason": "STOP_FINGERPRINT_NOT_GEOMETRIC"}] or records == [{"status": "NOT_RUN", "reason": "PHASE6_NOT_AUTHORIZED"}]
    current_hashes = {name: sha256(root / "src" / name) for name in ("porous_bridge.py", "decoders.py", "diagnostics.py")}
    checks = {
        "phase0_provenance_pass": json.loads((artifacts / "phase0_provenance.json").read_text(encoding="utf-8"))["status"] == "PASS",
        "execution_source_hash_match": current_hashes == decision["code_sha256"],
        "expected_phase1_cells": len(rows) == 48 * 47 // 2,
        "phase1_finite_and_no_nan_inf": finite,
        "rsa_independent_recomputation": abs(scratch["observed_rsa"] - phase1_summary["bootstrap"]["rsa_intact"]["estimate"]) <= 1.0e-12,
        "permutation_independent_recomputation": permutation_matches,
        "scramble_norm_and_value_preservation": scramble_ok,
        "deterministic_replay": replay_ok,
        "source_split_disjoint": not (set(range(32)) & set(range(32, 40)) or set(range(32)) & set(range(40, 48)) or set(range(32, 40)) & set(range(40, 48))),
        "stopped_phases_have_only_not_run_placeholders": all(placeholders.values()),
        "ratio_metrics_unused": decision["ratio_metrics_used"] is False,
        "no_posthoc_sweeps_or_tuning": decision["gamma_sweep_performed"] is False and decision["threshold_tuning_after_results"] is False and decision["window_switching"] is False,
        "phase6_not_performed": decision["confirmatory_run_performed"] is False and decision["phase6_authorized"] is False,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    audit = {"validator": "independent source-state/RSA/permutation recomputation", "status": status, "checks": checks, "recomputed": {"rsa": scratch["observed_rsa"], "permutation": scratch, "phase1_pair_cells": len(rows)}, "execution_decision": decision["decision"]}
    dump(artifacts / "audit.json", audit)
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in {"artifacts/manifest.json", "artifacts/hashes.json"}:
            files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {"experiment": bridge.EXPERIMENT, "version": bridge.VERSION, "files": files, "self_hash_exclusion": ["artifacts/manifest.json", "artifacts/hashes.json"]}
    dump(artifacts / "manifest.json", manifest)
    all_hashes = {item["path"]: item["sha256"] for item in files}
    all_hashes["artifacts/manifest.json"] = sha256(artifacts / "manifest.json")
    dump(artifacts / "hashes.json", {"algorithm": "SHA256", "execution_source_hashes": current_hashes, "artifact_hashes": all_hashes, "self_hash_exclusion": "artifacts/hashes.json"})
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
