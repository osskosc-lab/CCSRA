#!/usr/bin/env python3
"""Independent aggregation and provenance validation for v0.4.4 outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.trace_content.src import trace_content as trace


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def independent_interval(values: np.ndarray, samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(samples, values.size))].mean(axis=1)
    return {"estimate": float(values.mean()), "lcb95": float(np.quantile(means, 0.025)), "ucb95": float(np.quantile(means, 0.975))}


def source_accuracy(rows: list[dict[str, str]], condition: str, dimensions: int) -> np.ndarray:
    output = []
    for source_id in range(48):
        selected = [int(row["correct"]) for row in rows if row["condition"] == condition and int(row["pca_dimensions"]) == dimensions and int(row["source_id"]) == source_id]
        if len(selected) != 4:
            raise ValueError("unexpected held-out replicate count")
        output.append(float(np.mean(selected)))
    return np.asarray(output)


def independent_permutation(rows: list[dict[str, str]]) -> dict:
    selected = [row for row in rows if row["condition"] == "intact" and int(row["pca_dimensions"]) == 64]
    predicted = np.asarray([int(row["predicted_source_id"]) for row in selected])
    labels = np.asarray([int(row["source_id"]) for row in selected])
    rng = np.random.default_rng(44003)
    null = np.empty(4999)
    for index in range(null.size):
        permutation = rng.permutation(48)
        null[index] = np.mean(predicted == permutation[labels])
    observed = float(np.mean(predicted == labels))
    return {"observed_accuracy": observed, "null_mean": float(null.mean()), "p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (null.size + 1)), "null_sha256": hashlib.sha256(null.tobytes()).hexdigest()}


def main() -> int:
    root = Path(__file__).resolve().parent
    results, artifacts = root / "results", root / "artifacts"
    decision = json.loads((artifacts / "decision.json").read_text(encoding="utf-8"))
    phase1 = json.loads((results / "phase1_summary.json").read_text(encoding="utf-8"))
    with (results / "phase1_source_identification.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    intact = source_accuracy(rows, "intact", 64)
    scrambled = source_accuracy(rows, "scrambled", 64)
    null = source_accuracy(rows, "null", 64)
    chance = 1.0 / 48.0
    recomputed = {
        "intact": independent_interval(intact, 2000, 44011),
        "intact_minus_chance": independent_interval(intact - chance, 2000, 44012),
        "intact_minus_scrambled": independent_interval(intact - scrambled, 2000, 44013),
        "null_minus_chance": independent_interval(null - chance, 2000, 44014),
        "permutation": independent_permutation(rows),
    }
    stats = phase1["statistics"]
    check_bootstrap = all(abs(recomputed[name][field] - stats[target][field]) <= 1.0e-12 for name, target in (("intact", "accuracy_intact"), ("intact_minus_chance", "accuracy_intact_minus_chance"), ("intact_minus_scrambled", "accuracy_intact_minus_scrambled"), ("null_minus_chance", "accuracy_null_minus_chance")) for field in ("estimate", "lcb95", "ucb95"))
    reported_perm = phase1["permutation"]
    check_perm = all(abs(recomputed["permutation"][key] - reported_perm[key]) <= 1.0e-12 for key in ("observed_accuracy", "null_mean", "p_one_sided")) and recomputed["permutation"]["null_sha256"] == reported_perm["null_sha256"]
    with np.load(results / "replicate_states.npz") as data:
        replay = trace.generate_replicates(trace.TraceConfig())
        scramble_ok = bool(np.allclose(np.linalg.norm(data["intact"], axis=2), np.linalg.norm(data["scrambled"], axis=2), rtol=0.0, atol=1.0e-12) and all(np.array_equal(np.sort(left), np.sort(right)) for left, right in zip(data["intact"].reshape(-1, 128), data["scrambled"].reshape(-1, 128), strict=True)))
        replay_ok = bool(np.array_equal(data["intact"], replay["intact"]) and np.array_equal(data["null"], replay["null"]))
        finite = bool(all(np.isfinite(data[key]).all() for key in ("intact", "scrambled", "null")))
    code_hashes = {name: sha256(root / "src" / name) for name in ("trace_content.py", "classifiers.py")}
    checks = {
        "execution_code_hash_match": code_hashes == decision["code_sha256"],
        "phase1_expected_cells": len(rows) == 48 * 4 * 3 * 7,
        "heldout_replicate_ids_only": {int(row["replicate"]) for row in rows} == {8, 9, 10, 11},
        "source_label_not_prediction_input": "source_id" not in __import__("inspect").getsource(trace.classifiers.RidgeClassifier.predict),
        "bootstrap_independent_recomputation": check_bootstrap,
        "permutation_independent_recomputation": check_perm,
        "replicate_states_finite": finite,
        "scramble_norm_and_value_preservation": scramble_ok,
        "deterministic_replay": replay_ok,
        "v043_d1_failure_preserved": decision["v043_geometry_conclusion_preserved"] == "STOP_FINGERPRINT_NOT_GEOMETRIC",
        "no_sweeps_tuning_or_window_switch": decision["gamma_sweep_performed"] is False and decision["threshold_tuning_after_results"] is False and decision["window_switching"] is False,
    }
    audit = {"validator": "independent source-level aggregation/bootstrap/permutation replay", "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "recomputed": recomputed, "decision": decision["decision"]}
    dump(artifacts / "audit.json", audit)
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and rel not in {"artifacts/manifest.json", "artifacts/hashes.json"}:
            files.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)})
    dump(artifacts / "manifest.json", {"experiment": trace.EXPERIMENT, "version": trace.VERSION, "files": files, "self_hash_exclusion": ["artifacts/manifest.json", "artifacts/hashes.json"]})
    hashes = {item["path"]: item["sha256"] for item in files}
    hashes["artifacts/manifest.json"] = sha256(artifacts / "manifest.json")
    dump(artifacts / "hashes.json", {"algorithm": "SHA256", "execution_code_hashes": code_hashes, "artifact_hashes": hashes, "self_hash_exclusion": "artifacts/hashes.json"})
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
