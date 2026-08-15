#!/usr/bin/env python3
"""CCSRA v0.4.4 TRACE-CONTENT-AUDIT.

Separates source-identity traces from source functional geometry. The frozen
v0.4.3 CKA-geometry failure is an input fact and is never re-tested with a
substitute metric.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.porous_bridge.src import diagnostics
from experiments.porous_reset import porous_reset as v042
from experiments.trace_content.src import classifiers


EXPERIMENT = "CCSRA v0.4.4-TRACE-CONTENT-AUDIT"
VERSION = "0.4.4"
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
V043 = REPO_ROOT / "experiments" / "porous_bridge"
CONDITIONS = ("intact", "scrambled", "null")
DIMENSIONS = (1, 2, 4, 8, 16, 32, 64)


@dataclass(frozen=True)
class TraceConfig:
    sources: int = 48
    replicates: int = 12
    train_replicates: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    validation_replicates: tuple[int, ...] = (6, 7)
    test_replicates: tuple[int, ...] = (8, 9, 10, 11)
    replicate_seed_namespace: int = 44000
    bootstrap_samples: int = 2000
    permutation_samples: int = 4999
    alpha_candidates: tuple[float, ...] = (0.001, 0.1, 10.0)
    dimensions: tuple[int, ...] = DIMENSIONS

    @property
    def chance(self) -> float:
        return 1.0 / self.sources


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_environment_replicate(signature: np.ndarray, source_id: int, replicate: int, graph: np.ndarray, config: TraceConfig) -> tuple[np.ndarray, np.ndarray]:
    """v0.4.2 exposure -> washout -> W4, with a new reproducible noise stream."""
    env = v042.EnvConfig()
    rng = np.random.default_rng(np.random.SeedSequence([config.replicate_seed_namespace, source_id, replicate]))
    steps = env.exposure_steps + env.washout_steps + 240
    noise_q = rng.normal(size=(steps, env.n_nodes))
    noise_m = rng.normal(size=(steps, env.n_nodes))
    intact = v042.EnvState(np.zeros(env.n_nodes), np.zeros(env.n_nodes))
    null = v042.EnvState(np.zeros(env.n_nodes), np.zeros(env.n_nodes))
    zero = np.zeros(env.n_nodes)
    index = 0
    for step in range(env.exposure_steps):
        amplitude = 0.75 * math.sin(2 * math.pi * step / 37.0) + 0.35 * math.sin(2 * math.pi * step / 83.0 + 0.4)
        v042.env_step(intact, amplitude * signature, graph, env, noise_q[index], noise_m[index])
        v042.env_step(null, zero, graph, env, noise_q[index], noise_m[index])
        index += 1
    for _ in range(env.washout_steps + 240):
        v042.env_step(intact, zero, graph, env, noise_q[index], noise_m[index])
        v042.env_step(null, zero, graph, env, noise_q[index], noise_m[index])
        index += 1
    return intact.m.copy(), null.m.copy()


def generate_replicates(config: TraceConfig = TraceConfig()) -> dict[str, np.ndarray]:
    """Reuse frozen v0.4.3 source identities/topology/probes; regenerate noise only."""
    source_path = V043 / "results" / "phase1_source_states.npz"
    with np.load(source_path) as source:
        source_ids = source["source_ids"]
        weights = source["source_weights"]
        responses = source["source_responses"]
        signatures = source["source_signatures"]
        graph = source["graph_laplacian"]
        probes = source["probes"]
    if not np.array_equal(source_ids, np.arange(config.sources)):
        raise RuntimeError("frozen v0.4.3 source identity bank mismatch")
    intact = np.empty((config.sources, config.replicates, graph.shape[0]))
    scrambled = np.empty_like(intact)
    null = np.empty_like(intact)
    for source_id in range(config.sources):
        for replicate in range(config.replicates):
            m_intact, m_null = _run_environment_replicate(signatures[source_id], source_id, replicate, graph, config)
            scramble_rng = np.random.default_rng(np.random.SeedSequence([config.replicate_seed_namespace + 1, source_id, replicate]))
            intact[source_id, replicate] = m_intact
            scrambled[source_id, replicate] = m_intact[scramble_rng.permutation(m_intact.size)]
            null[source_id, replicate] = m_null
    return {
        "source_ids": source_ids, "source_weights": weights, "source_responses": responses,
        "source_signatures": signatures, "graph_laplacian": graph, "probes": probes,
        "intact": intact, "scrambled": scrambled, "null": null,
    }


def _rows_for_replicates(states: np.ndarray, replicate_ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sources = states.shape[0]
    values = states[:, replicate_ids, :].reshape(sources * len(replicate_ids), states.shape[-1])
    labels = np.repeat(np.arange(sources), len(replicate_ids))
    replicate_index = np.tile(np.asarray(replicate_ids), sources)
    return values, labels, replicate_index


def _source_accuracy(predictions: np.ndarray, labels: np.ndarray, sources: int) -> np.ndarray:
    values = np.empty(sources)
    for source_id in range(sources):
        selected = labels == source_id
        values[source_id] = float(np.mean(predictions[selected] == labels[selected]))
    return values


def _permutation_identity_test(predictions: np.ndarray, labels: np.ndarray, config: TraceConfig) -> dict[str, Any]:
    observed = float(np.mean(predictions == labels))
    rng = np.random.default_rng(44003)
    null = np.empty(config.permutation_samples)
    for index in range(config.permutation_samples):
        shuffled = rng.permutation(config.sources)
        null[index] = float(np.mean(predictions == shuffled[labels]))
    return {
        "observed_accuracy": observed,
        "permutations": config.permutation_samples,
        "null_mean": float(null.mean()),
        "p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (config.permutation_samples + 1)),
        "null_sha256": hashlib.sha256(null.tobytes()).hexdigest(),
    }


def phase0_audit(config: TraceConfig, output: Path) -> dict[str, Any]:
    prereg = json.loads((ROOT / "protocol" / "preregistration_v0.4.4.json").read_text(encoding="utf-8"))
    expected = prereg["v043_input_freeze"]
    paths = {
        "source_states_sha256": V043 / "results" / "phase1_source_states.npz",
        "decision_sha256": V043 / "artifacts" / "decision.json",
        "audit_sha256": V043 / "artifacts" / "audit.json",
        "prereg_sha256": V043 / "protocol" / "preregistration_v0.4.3.json",
    }
    observed = {name: sha256(path) for name, path in paths.items()}
    decision = json.loads((V043 / "artifacts" / "decision.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "protocol" / "replicate_split.json").read_text(encoding="utf-8"))
    subsets = [set(split[name]) for name in ("train_replicates", "validation_replicates", "held_out_test_replicates")]
    code = inspect.getsource(classifiers.RidgeClassifier.predict)
    checks = {
        "v043_hashes_match": observed == {key: value for key, value in expected.items() if key != "frozen_conclusion"},
        "v043_stop_preserved": decision["decision"] == expected["frozen_conclusion"],
        "gamma_tau_window_frozen": v042.EnvConfig().gamma == 0.42 and v042.EnvConfig().tau_m == 35.0,
        "replicate_split_disjoint": not (subsets[0] & subsets[1] or subsets[0] & subsets[2] or subsets[1] & subsets[2]),
        "classifier_prediction_has_no_source_label_input": "source_id" not in code and "labels" not in code,
        "source_bank_schema": np.load(paths["source_states_sha256"]).get("source_weights") is not None,
    }
    result = {"phase": "Phase 0", "checks": checks, "observed_hashes": observed, "status": "PASS" if all(checks.values()) else "STOP_PROVENANCE_OR_SPEC_MISMATCH"}
    diagnostics.dump_json(output / "artifacts" / "phase0_provenance.json", result)
    return result


def run_identity_phase(config: TraceConfig, output: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], classifiers.PCAProjector, float]:
    data = generate_replicates(config)
    np.savez_compressed(output / "results" / "replicate_states.npz", **data)
    train, train_labels, _ = _rows_for_replicates(data["intact"], config.train_replicates)
    validation, validation_labels, _ = _rows_for_replicates(data["intact"], config.validation_replicates)
    test_by_condition = {condition: _rows_for_replicates(data[condition], config.test_replicates) for condition in CONDITIONS}
    pca = classifiers.fit_pca(train, max(DIMENSIONS))
    alpha, selection = classifiers.select_alpha(
        pca.project(train, 64), train_labels, pca.project(validation, 64), validation_labels,
        config.alpha_candidates, np.arange(config.sources),
    )
    diagnostics.write_csv(output / "results" / "phase1_validation_selection.csv", selection)
    raw_rows: list[dict[str, Any]] = []
    condition_accuracy: dict[str, dict[int, np.ndarray]] = {condition: {} for condition in CONDITIONS}
    predictions_at_64: tuple[np.ndarray, np.ndarray] | None = None
    for dimensions in config.dimensions:
        model = classifiers.fit_ridge_classifier(pca.project(train, dimensions), train_labels, alpha, np.arange(config.sources))
        for condition, (states, labels, replicate_ids) in test_by_condition.items():
            predictions = model.predict(pca.project(states, dimensions))
            condition_accuracy[condition][dimensions] = _source_accuracy(predictions, labels, config.sources)
            for source_id, replicate, predicted in zip(labels, replicate_ids, predictions, strict=True):
                raw_rows.append({"source_id": int(source_id), "replicate": int(replicate), "condition": condition, "pca_dimensions": dimensions, "predicted_source_id": int(predicted), "correct": int(predicted == source_id)})
            if condition == "intact" and dimensions == 64:
                predictions_at_64 = predictions, labels
    diagnostics.write_csv(output / "results" / "phase1_source_identification.csv", raw_rows)
    if predictions_at_64 is None:
        raise RuntimeError("primary identity predictions absent")
    primary_intact = condition_accuracy["intact"][64]
    primary_scrambled = condition_accuracy["scrambled"][64]
    primary_null = condition_accuracy["null"][64]
    stats = {
        "accuracy_intact": diagnostics.percentile_interval(primary_intact, config.bootstrap_samples, 44011),
        "accuracy_intact_minus_chance": diagnostics.percentile_interval(primary_intact - config.chance, config.bootstrap_samples, 44012),
        "accuracy_intact_minus_scrambled": diagnostics.percentile_interval(primary_intact - primary_scrambled, config.bootstrap_samples, 44013),
        "accuracy_null_minus_chance": diagnostics.percentile_interval(primary_null - config.chance, config.bootstrap_samples, 44014),
        "accuracy_scrambled": diagnostics.percentile_interval(primary_scrambled, config.bootstrap_samples, 44015),
        "accuracy_null": diagnostics.percentile_interval(primary_null, config.bootstrap_samples, 44016),
    }
    permutation = _permutation_identity_test(*predictions_at_64, config)
    null_leak = stats["accuracy_null_minus_chance"]["lcb95"] > 0.0
    passed = stats["accuracy_intact_minus_chance"]["lcb95"] > 0.0 and stats["accuracy_intact_minus_scrambled"]["lcb95"] > 0.0 and not null_leak
    next_label = "Phase 2" if passed else ("STOP_INFORMATION_LEAKAGE" if null_leak else "STOP_ALIGNMENT_ARTIFACT_OR_NONSPECIFIC_TRACE")
    summary = {
        "phase": "Phase 1", "gate": "I1_identity_trace", "sources": config.sources, "test_replicates_per_source": len(config.test_replicates),
        "chance_accuracy": config.chance, "selected_alpha": alpha, "statistics": stats, "permutation": permutation,
        "gate_result": "PASS" if passed else "FAIL", "next": next_label,
        "pca_singular_values": pca.singular_values.tolist(),
    }
    diagnostics.dump_json(output / "results" / "phase1_summary.json", summary)
    return summary, data, pca, alpha


def run_dimension_and_content_phase(config: TraceConfig, output: Path, data: dict[str, np.ndarray], pca: classifiers.PCAProjector, alpha: float) -> dict[str, Any]:
    train, train_labels, _ = _rows_for_replicates(data["intact"], config.train_replicates)
    test_by_condition = {condition: _rows_for_replicates(data[condition], config.test_replicates) for condition in CONDITIONS}
    dimension_rows: list[dict[str, Any]] = []
    dimension_stats: dict[int, dict[str, Any]] = {}
    per_source_intact: dict[int, np.ndarray] = {}
    for dimensions in config.dimensions:
        model = classifiers.fit_ridge_classifier(pca.project(train, dimensions), train_labels, alpha, np.arange(config.sources))
        by_condition = {}
        for condition, (states, labels, _) in test_by_condition.items():
            predictions = model.predict(pca.project(states, dimensions))
            source_accuracy = _source_accuracy(predictions, labels, config.sources)
            by_condition[condition] = diagnostics.percentile_interval(source_accuracy, config.bootstrap_samples, 44020 + dimensions)
            if condition == "intact":
                per_source_intact[dimensions] = source_accuracy
        dimension_stats[dimensions] = by_condition
        dimension_rows.append({"pca_dimensions": dimensions, "intact_accuracy": by_condition["intact"]["estimate"], "intact_lcb95": by_condition["intact"]["lcb95"], "scrambled_accuracy": by_condition["scrambled"]["estimate"], "null_accuracy": by_condition["null"]["estimate"]})
    diagnostics.write_csv(output / "results" / "phase2_dimension_curve.csv", dimension_rows)
    accuracy64 = dimension_stats[64]["intact"]["estimate"]
    saturating = [dimension for dimension in config.dimensions if dimension_stats[dimension]["intact"]["estimate"] >= 0.95 * accuracy64 and (dimension_stats[dimension]["intact"]["lcb95"] - config.chance) > 0.0]
    d95 = min(saturating) if saturating else None
    label = "TRACE_LOW_DIMENSIONAL" if d95 is not None and d95 <= 4 else "TRACE_NONFUNCTIONAL_HIGH_DIM"
    # Predeclared descriptive scalar content readout; it cannot affect I1 or v0.4.3.
    responses = data["source_responses"]
    weights = data["source_weights"]
    grams = responses @ np.swapaxes(responses, 1, 2)
    features_per_source = np.column_stack((
        np.linalg.norm(weights.reshape(config.sources, -1), axis=1),
        responses.mean(axis=(1, 2)), responses.var(axis=(1, 2)),
        np.mean(responses ** 2, axis=(1, 2)), np.trace(grams, axis1=1, axis2=2),
    ))
    feature_train = np.repeat(features_per_source, len(config.train_replicates), axis=0)
    x_train = pca.project(train, 64)
    x_mean = x_train.mean(axis=0, keepdims=True)
    y_mean = feature_train.mean(axis=0, keepdims=True)
    coefficients = np.linalg.solve((x_train - x_mean).T @ (x_train - x_mean) + alpha * np.eye(x_train.shape[1]), (x_train - x_mean).T @ (feature_train - y_mean))
    feature_rows: list[dict[str, Any]] = []
    r2: dict[str, list[float]] = {}
    feature_names = ("W_A_frobenius_norm", "Y_A_mean", "Y_A_variance", "Y_A_energy", "Gram_trace")
    for condition, (states, labels, replicates) in test_by_condition.items():
        predictions = (pca.project(states, 64) - x_mean) @ coefficients + y_mean
        targets = features_per_source[labels]
        r2_values = []
        for feature_index, name in enumerate(feature_names):
            residual = float(np.sum((predictions[:, feature_index] - targets[:, feature_index]) ** 2))
            baseline = float(np.sum((targets[:, feature_index] - feature_train[:, feature_index].mean()) ** 2))
            r2_values.append(1.0 - residual / baseline if baseline > 1.0e-15 else 0.0)
        r2[condition] = r2_values
        for source_id, replicate, predicted, target in zip(labels, replicates, predictions, targets, strict=True):
            for feature_index, name in enumerate(feature_names):
                feature_rows.append({"source_id": int(source_id), "replicate": int(replicate), "condition": condition, "feature": name, "predicted": predicted[feature_index], "target": target[feature_index]})
    diagnostics.write_csv(output / "results" / "phase3_scalar_content.csv", feature_rows)
    summary = {"phase": "Phase 2/3", "d95": d95, "trace_label": label, "dimension_statistics": dimension_stats, "scalar_feature_r2_descriptive": {condition: dict(zip(feature_names, values, strict=True)) for condition, values in r2.items()}, "no_effect_on_v043_geometry_conclusion": True}
    diagnostics.dump_json(output / "results" / "phase2_3_summary.json", summary)
    return summary


def write_audit(config: TraceConfig, output: Path, completed: list[int]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    data_path = output / "results" / "replicate_states.npz"
    with np.load(data_path) as data:
        checks["expected_replicate_cells"] = data["intact"].shape == (48, 12, 128)
        checks["finite_replicate_states"] = bool(all(np.isfinite(data[key]).all() for key in ("intact", "scrambled", "null")))
        checks["scramble_norm_and_value_preservation"] = bool(np.allclose(np.linalg.norm(data["intact"], axis=2), np.linalg.norm(data["scrambled"], axis=2), rtol=0.0, atol=1.0e-12) and all(np.array_equal(np.sort(left), np.sort(right)) for left, right in zip(data["intact"].reshape(-1, 128), data["scrambled"].reshape(-1, 128), strict=True)))
        replay = generate_replicates(config)
        checks["deterministic_replay"] = bool(np.array_equal(data["intact"], replay["intact"]) and np.array_equal(data["null"], replay["null"]))
    split = [set(config.train_replicates), set(config.validation_replicates), set(config.test_replicates)]
    checks["replicate_split_disjoint"] = not (split[0] & split[1] or split[0] & split[2] or split[1] & split[2])
    checks["prediction_code_has_no_source_id"] = "source_id" not in inspect.getsource(classifiers.RidgeClassifier.predict)
    with (output / "results" / "phase1_source_identification.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    checks["expected_heldout_prediction_cells"] = len(rows) == 48 * 4 * 3 * len(DIMENSIONS)
    checks["prediction_values_finite"] = all(row["predicted_source_id"].isdigit() and row["correct"] in {"0", "1"} for row in rows)
    audit = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "completed_phases": completed}
    diagnostics.dump_json(output / "artifacts" / "audit.json", audit)
    return audit


def build_manifest(output: Path) -> dict[str, Any]:
    items = []
    for path in sorted(output.rglob("*")):
        rel = path.relative_to(output).as_posix()
        if path.is_file() and rel not in {"artifacts/manifest.json", "artifacts/hashes.json"}:
            items.append({"path": rel, "sha256": sha256(path), "bytes": path.stat().st_size})
    manifest = {"experiment": EXPERIMENT, "version": VERSION, "files": items, "self_hash_exclusion": ["artifacts/manifest.json", "artifacts/hashes.json"]}
    diagnostics.dump_json(output / "artifacts" / "manifest.json", manifest)
    return manifest


def run_pipeline(output: Path, config: TraceConfig = TraceConfig()) -> dict[str, Any]:
    for directory in (output / "results", output / "artifacts", output / "reports"):
        directory.mkdir(parents=True, exist_ok=True)
    phase0 = phase0_audit(config, output)
    completed: list[int] = []
    summaries: dict[str, Any] = {}
    if phase0["status"] != "PASS":
        decision = "STOP_PROVENANCE_OR_SPEC_MISMATCH"
    else:
        phase1, data, pca, alpha = run_identity_phase(config, output)
        summaries["phase1"] = phase1
        completed.append(1)
        if phase1["gate_result"] != "PASS":
            decision = phase1["next"]
        else:
            phase2 = run_dimension_and_content_phase(config, output, data, pca, alpha)
            summaries["phase2_3"] = phase2
            completed.extend((2, 3))
            decision = phase2["trace_label"]
    audit = write_audit(config, output, completed) if completed else {"status": "NOT_RUN"}
    if audit["status"] == "FAIL":
        decision = "STOP_INFORMATION_LEAKAGE"
    manifest = build_manifest(output)
    code_hashes = {name: sha256(ROOT / "src" / name) for name in ("trace_content.py", "classifiers.py")}
    payload = {
        "experiment": EXPERIMENT, "version": VERSION, "execution_freeze_commit": "recorded at submission", "decision": decision,
        "phase_completed": completed, "gate_results": {key: value.get("gate_result", "DESCRIPTIVE") for key, value in summaries.items()},
        "v043_geometry_conclusion_preserved": "STOP_FINGERPRINT_NOT_GEOMETRIC", "ratio_metrics_used": False,
        "gamma_sweep_performed": False, "threshold_tuning_after_results": False, "window_switching": False,
        "code_sha256": code_hashes, "prereg_sha256": sha256(ROOT / "protocol" / "preregistration_v0.4.4.json"),
        "sample_sizes": {"sources": 48, "replicates_per_source": 12, "heldout_replicates_per_source": 4},
        "primary_metrics": summaries, "audit_status": audit["status"], "manifest_file_count": len(manifest["files"]),
        "claim_firewall": "Synthetic trace-content audit only; no physical, biological, identity, consciousness, soul, or reincarnation claim is permitted.",
    }
    diagnostics.dump_json(output / "artifacts" / "decision.json", payload)
    diagnostics.dump_json(output / "artifacts" / "hashes.json", {"code": code_hashes, "prereg_sha256": payload["prereg_sha256"], "manifest_sha256": sha256(output / "artifacts" / "manifest.json")})
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
