#!/usr/bin/env python3
"""CCSRA v0.4.5 TRACE-ORIGIN-AUDIT.

This experiment is a constrained synthetic falsification audit.  It keeps the
v0.4.3 functional-geometry failure frozen, reuses the v0.4.4 original-condition
classifier without refitting it to swap/cross-encoder data, and tests what that
classifier is reading when functional identity and injected code identity differ.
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
from typing import Any, Iterable

import numpy as np

from experiments.porous_bridge.src import diagnostics
from experiments.porous_reset import porous_reset as v042
from experiments.trace_content.src import classifiers


EXPERIMENT = "CCSRA v0.4.5-TRACE-ORIGIN-AUDIT"
VERSION = "0.4.5"
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
V043 = REPO_ROOT / "experiments" / "porous_bridge"
V044 = REPO_ROOT / "experiments" / "trace_content"
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".toml", ".txt"}


class ProvenanceFailure(RuntimeError):
    """A frozen input or predeclared requirement did not match."""


class NumericalInvalidity(RuntimeError):
    """A required numerical state is missing, non-finite, or unreplayable."""


@dataclass(frozen=True)
class OriginConfig:
    sources: int = 48
    nodes: int = 128
    replicates: int = 12
    train_replicates: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    validation_replicates: tuple[int, ...] = (6, 7)
    test_replicates: tuple[int, ...] = (8, 9, 10, 11)
    source_bank_seed: int = 43000
    noise_namespace: int = 44000
    common_noise_key: int = 45400
    bootstrap_samples: int = 4999
    permutation_samples: int = 4999
    pca_dimensions: int = 64
    alpha_candidates: tuple[float, ...] = (0.001, 0.1, 10.0)
    equivalence_margin: float = 0.10

    @property
    def chance(self) -> float:
        return 1.0 / self.sources


def _json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_path(path: Path) -> str:
    """Hash a frozen file with Git-equivalent text line-ending normalization."""
    payload = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        payload = payload.replace(b"\r\n", b"\n")
    return _sha256_bytes(payload)


def array_sha256(values: np.ndarray) -> str:
    """Hash dtype, shape, and contiguous bytes rather than a platform NPZ wrapper."""
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(repr(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def canonical_json_sha256(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(text.encode("utf-8"))


def _protocol(name: str) -> Path:
    return ROOT / "protocol" / name


def _validate_finite(name: str, values: np.ndarray) -> None:
    if not np.all(np.isfinite(values)):
        raise NumericalInvalidity(f"non-finite values in {name}")


def _rows_for_replicates(states: np.ndarray, replicate_ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(states, dtype=float)
    if values.ndim != 3:
        raise ValueError("states must have source, replicate, coordinate axes")
    sources = values.shape[0]
    selected = values[:, replicate_ids, :]
    return (
        selected.reshape(sources * len(replicate_ids), values.shape[-1]),
        np.repeat(np.arange(sources), len(replicate_ids)),
        np.tile(np.asarray(replicate_ids), sources),
    )


def _source_accuracy(correct: np.ndarray, labels: np.ndarray, sources: int) -> np.ndarray:
    correct = np.asarray(correct, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if correct.shape != labels.shape:
        raise ValueError("correctness and labels must have matching shapes")
    output = np.empty(sources, dtype=float)
    for source_id in range(sources):
        selected = labels == source_id
        if not selected.any():
            raise NumericalInvalidity(f"source {source_id} has no held-out rows")
        output[source_id] = float(correct[selected].mean())
    return output


def bootstrap_interval(
    values: Iterable[float],
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[dict[str, float | int], np.ndarray]:
    values_array = np.asarray(list(values), dtype=float)
    if values_array.ndim != 1 or values_array.size == 0 or not np.all(np.isfinite(values_array)):
        raise NumericalInvalidity("bootstrap needs a non-empty finite one-dimensional source-level vector")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    indices = rng.integers(0, values_array.size, size=(samples, values_array.size))
    draws = values_array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return ({
        "estimate": float(values_array.mean()),
        "lcb": float(np.quantile(draws, alpha)),
        "ucb": float(np.quantile(draws, 1.0 - alpha)),
        "confidence": float(confidence),
        "bootstrap_samples": int(samples),
    }, draws)


def _rename_interval(interval: dict[str, float | int], suffix: str = "95") -> dict[str, float | int]:
    return {
        "estimate": interval["estimate"],
        f"lcb{suffix}": interval["lcb"],
        f"ucb{suffix}": interval["ucb"],
        "bootstrap_samples": interval["bootstrap_samples"],
        "confidence": interval["confidence"],
    }


def _upper(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float)[np.triu_indices(matrix.shape[0], k=1)]


def _distance_matrix_from_source_states(states: np.ndarray) -> np.ndarray:
    sources = states.shape[0]
    matrix = np.zeros((sources, sources), dtype=float)
    for first in range(sources):
        for second in range(first + 1, sources):
            value = diagnostics.cosine_distance(states[first], states[second])
            matrix[first, second] = matrix[second, first] = value
    return matrix


def _signature_distance_matrix(signatures: np.ndarray) -> np.ndarray:
    return _distance_matrix_from_source_states(signatures)


def _frozen_functional_distance() -> np.ndarray:
    path = V043 / "results" / "phase1_rsa.csv"
    matrix = np.zeros((48, 48), dtype=float)
    seen = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            first, second = int(row["source_id_first"]), int(row["source_id_second"])
            matrix[first, second] = matrix[second, first] = float(row["D_A"])
            seen += 1
    if seen != 48 * 47 // 2:
        raise ProvenanceFailure("frozen v0.4.3 functional-distance pair count mismatch")
    return matrix


def _frozen_environment_distance() -> np.ndarray:
    path = V043 / "results" / "phase1_rsa.csv"
    matrix = np.zeros((48, 48), dtype=float)
    seen = 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            first, second = int(row["source_id_first"]), int(row["source_id_second"])
            matrix[first, second] = matrix[second, first] = float(row["D_E_intact"])
            seen += 1
    if seen != 48 * 47 // 2:
        raise ProvenanceFailure("frozen v0.4.3 environmental-distance pair count mismatch")
    return matrix


def _rsa_source_bootstrap(
    signature_distance: np.ndarray,
    environment_distance: np.ndarray,
    functional_distance: np.ndarray,
    config: OriginConfig,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    observed_sig = diagnostics.spearman(_upper(signature_distance), _upper(environment_distance))
    observed_func = diagnostics.spearman(_upper(functional_distance), _upper(environment_distance))
    rng = np.random.default_rng(np.random.SeedSequence(45301))
    signature_draws = np.empty(config.bootstrap_samples, dtype=float)
    functional_draws = np.empty(config.bootstrap_samples, dtype=float)
    for index in range(config.bootstrap_samples):
        sampled = rng.integers(0, config.sources, size=config.sources)
        env_sample = environment_distance[np.ix_(sampled, sampled)]
        signature_draws[index] = diagnostics.spearman(
            _upper(signature_distance[np.ix_(sampled, sampled)]), _upper(env_sample)
        )
        functional_draws[index] = diagnostics.spearman(
            _upper(functional_distance[np.ix_(sampled, sampled)]), _upper(env_sample)
        )
    delta_draws = signature_draws - functional_draws
    summary = {
        "rsa_signature": {
            "estimate": float(observed_sig),
            "lcb95": float(np.quantile(signature_draws, 0.025)),
            "ucb95": float(np.quantile(signature_draws, 0.975)),
        },
        "rsa_functional_frozen": {"estimate": float(observed_func)},
        "delta_rsa_signature_minus_functional": {
            "estimate": float(observed_sig - observed_func),
            "lcb95": float(np.quantile(delta_draws, 0.025)),
            "ucb95": float(np.quantile(delta_draws, 0.975)),
        },
        "bootstrap_samples": config.bootstrap_samples,
        "resampling_unit": "source identity",
    }
    return summary, {
        "rsa_signature_draws": signature_draws,
        "rsa_functional_draws": functional_draws,
        "delta_rsa_draws": delta_draws,
    }


def _signature_rsa_permutation(
    signature_distance: np.ndarray,
    environment_distance: np.ndarray,
    config: OriginConfig,
) -> tuple[dict[str, Any], np.ndarray]:
    observed = diagnostics.spearman(_upper(signature_distance), _upper(environment_distance))
    rng = np.random.default_rng(np.random.SeedSequence(45302))
    values = np.empty(config.permutation_samples, dtype=float)
    for index in range(config.permutation_samples):
        labels = rng.permutation(config.sources)
        values[index] = diagnostics.spearman(
            _upper(signature_distance), _upper(environment_distance[np.ix_(labels, labels)])
        )
    return ({
        "observed_rsa_signature": float(observed),
        "permutations": config.permutation_samples,
        "null_mean": float(values.mean()),
        "p_one_sided": float((1 + np.count_nonzero(values >= observed)) / (config.permutation_samples + 1)),
        "values_sha256": _sha256_bytes(values.tobytes()),
        "plus_one_correction": True,
    }, values)


def _load_source_bank() -> dict[str, np.ndarray]:
    source_path = V043 / "results" / "phase1_source_states.npz"
    with np.load(source_path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def _reconstruct_encoder0(config: OriginConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence(config.source_bank_seed))
    environment = v042.EnvConfig()
    graph = v042.build_multiscale_graph(environment.n_nodes, rng, environment.long_edge_prob)
    encoder, _ = v042.make_encoder_decoder(environment.n_nodes, 8, 8, rng)
    probes = v042.generate_probe_set(v042.ExperimentConfig(), rng)
    return graph, encoder, probes


def _load_derangement(config: OriginConfig) -> np.ndarray:
    payload = _json_load(_protocol("code_swap_derangement.json"))
    bare = {
        "algorithm": payload["algorithm"],
        "seed_sequence": payload["seed_sequence"],
        "mapping": payload["mapping"],
    }
    if canonical_json_sha256(bare) != payload["mapping_canonical_sha256"]:
        raise ProvenanceFailure("derangement canonical hash mismatch")
    rng = np.random.default_rng(np.random.SeedSequence(payload["seed_sequence"]))
    while True:
        generated = rng.permutation(config.sources)
        if np.all(generated != np.arange(config.sources)):
            break
    permutation = np.asarray(payload["mapping"], dtype=int)
    if not np.array_equal(generated, permutation):
        raise ProvenanceFailure("derangement does not reproduce from its frozen seed")
    if permutation.shape != (config.sources,) or np.unique(permutation).size != config.sources or np.any(permutation == np.arange(config.sources)):
        raise ProvenanceFailure("code-swap mapping is not a true derangement")
    return permutation


def phase0_audit(config: OriginConfig, output: Path, execution_freeze_sha: str) -> dict[str, Any]:
    """Verify all inherited data, source objects, and immutable specifications."""
    preregistration = _json_load(_protocol("preregistration_v0.4.5.json"))
    expected = preregistration["frozen_provenance"]["expected_hashes"]
    paths = {
        "v043_source_bank_npz": V043 / "results" / "phase1_source_states.npz",
        "v043_decision": V043 / "artifacts" / "decision.json",
        "v043_audit": V043 / "artifacts" / "audit.json",
        "v043_preregistration": V043 / "protocol" / "preregistration_v0.4.3.json",
        "v043_phase1_rsa": V043 / "results" / "phase1_rsa.csv",
        "v044_decision": V044 / "artifacts" / "decision.json",
        "v044_audit": V044 / "artifacts" / "audit.json",
        "v044_preregistration": V044 / "protocol" / "preregistration_v0.4.4.json",
        "v044_replicate_states": V044 / "results" / "replicate_states.npz",
        "v044_prediction_rows": V044 / "results" / "phase1_source_identification.csv",
        "v044_classifier": V044 / "src" / "classifiers.py",
        "v042_environment": REPO_ROOT / "experiments" / "porous_reset" / "porous_reset.py",
    }
    observed_hashes = {name: sha256_path(path) for name, path in paths.items()}
    bank = _load_source_bank()
    graph, encoder0, probes = _reconstruct_encoder0(config)
    signatures_from_encoder = np.stack([v042.source_signature(weight, encoder0) for weight in bank["source_weights"]])
    source_hashes = {
        "source_ids_array": array_sha256(bank["source_ids"]),
        "source_weights_array": array_sha256(bank["source_weights"]),
        "source_responses_array": array_sha256(bank["source_responses"]),
        "source_signatures_array": array_sha256(bank["source_signatures"]),
        "graph_laplacian_array": array_sha256(bank["graph_laplacian"]),
        "probes_array": array_sha256(bank["probes"]),
        "encoder0_array": array_sha256(encoder0),
    }
    observed_hashes.update(source_hashes)
    decision43 = _json_load(V043 / "artifacts" / "decision.json")
    decision44 = _json_load(V044 / "artifacts" / "decision.json")
    audit43 = _json_load(V043 / "artifacts" / "audit.json")
    audit44 = _json_load(V044 / "artifacts" / "audit.json")
    with np.load(V044 / "results" / "replicate_states.npz", allow_pickle=False) as original_states:
        original_shape_ok = original_states["intact"].shape == (48, 12, 128)
        original_finite = bool(np.isfinite(original_states["intact"]).all())
    split = _json_load(_protocol("replicate_split.json"))
    config_split = {
        "train_replicates": list(config.train_replicates),
        "validation_replicates": list(config.validation_replicates),
        "held_out_test_replicates": list(config.test_replicates),
    }
    split_sets = [set(config.train_replicates), set(config.validation_replicates), set(config.test_replicates)]
    environment = v042.EnvConfig()
    permutation = _load_derangement(config)
    classifier_predict = inspect.getsource(classifiers.RidgeClassifier.predict)
    checks = {
        "all_frozen_file_hashes_match": all(observed_hashes[key] == value for key, value in expected.items()),
        "v043_decision_preserved": decision43.get("decision") == "STOP_FINGERPRINT_NOT_GEOMETRIC",
        "v044_decision_preserved": decision44.get("decision") == "TRACE_NONFUNCTIONAL_HIGH_DIM",
        "v043_audit_pass": audit43.get("status") == "PASS",
        "v044_audit_pass": audit44.get("status") == "PASS",
        "source_ids_exact": np.array_equal(bank["source_ids"], np.arange(config.sources)),
        "encoder0_reconstructs_frozen_signatures": bool(np.allclose(signatures_from_encoder, bank["source_signatures"], rtol=0.0, atol=1.0e-12)),
        "graph_reconstruction_matches": bool(np.array_equal(graph, bank["graph_laplacian"])),
        "probe_reconstruction_matches": bool(np.array_equal(probes, bank["probes"])),
        "signature_norms_are_one": bool(np.allclose(np.linalg.norm(bank["source_signatures"], axis=1), 1.0, rtol=0.0, atol=1.0e-12)),
        "replicate_split_matches": all(split[key] == value for key, value in config_split.items()),
        "replicate_split_disjoint_complete": not (split_sets[0] & split_sets[1] or split_sets[0] & split_sets[2] or split_sets[1] & split_sets[2]) and set.union(*split_sets) == set(range(config.replicates)),
        "gamma_tau_window_frozen": environment.gamma == 0.42 and environment.tau_m == 35.0 and preregistration["frozen_configuration"]["W4_delay_steps"] == 240,
        "original_state_bank_shape_and_finiteness": original_shape_ok and original_finite,
        "classifier_prediction_has_no_label_input": "source_id" not in classifier_predict and "labels" not in classifier_predict,
        "derangement_is_true": np.unique(permutation).size == config.sources and bool(np.all(permutation != np.arange(config.sources))),
        "no_parameter_sweep_in_spec": config.bootstrap_samples == 4999 and config.permutation_samples == 4999 and config.pca_dimensions == 64,
        "execution_freeze_sha_present": len(execution_freeze_sha) == 40 and all(char in "0123456789abcdef" for char in execution_freeze_sha.lower()),
    }
    result = {
        "phase": "Phase 0",
        "status": "PASS" if all(checks.values()) else "STOP_PROVENANCE_OR_SPEC_MISMATCH",
        "checks": checks,
        "observed_hashes": observed_hashes,
        "spec": {
            "gamma": environment.gamma,
            "tau_m": environment.tau_m,
            "primary_window": "W4",
            "delay_steps": 240,
            "execution_freeze_sha": execution_freeze_sha,
        },
    }
    _dump_json(output / "artifacts" / "phase0_provenance.json", result)
    return result


def _fit_frozen_original_classifier(config: OriginConfig, output: Path) -> dict[str, Any]:
    """Fit only on the already frozen v0.4.4 original-signature condition."""
    with np.load(V044 / "results" / "replicate_states.npz", allow_pickle=False) as data:
        intact = data["intact"].copy()
    train, train_labels, _ = _rows_for_replicates(intact, config.train_replicates)
    validation, validation_labels, _ = _rows_for_replicates(intact, config.validation_replicates)
    test, test_labels, test_replicates = _rows_for_replicates(intact, config.test_replicates)
    pca = classifiers.fit_pca(train, config.pca_dimensions)
    alpha, selection_rows = classifiers.select_alpha(
        pca.project(train, config.pca_dimensions), train_labels,
        pca.project(validation, config.pca_dimensions), validation_labels,
        config.alpha_candidates, np.arange(config.sources),
    )
    model = classifiers.fit_ridge_classifier(
        pca.project(train, config.pca_dimensions), train_labels, alpha, np.arange(config.sources)
    )
    predictions = model.predict(pca.project(test, config.pca_dimensions))
    correct = predictions == test_labels
    source_accuracy = _source_accuracy(correct, test_labels, config.sources)
    if alpha != 10.0:
        raise ProvenanceFailure("frozen v0.4.4 validation selection did not reproduce alpha=10.0")
    diagnostics.write_csv(output / "artifacts" / "frozen_original_classifier_selection.csv", selection_rows)
    np.savez_compressed(
        output / "artifacts" / "frozen_original_classifier.npz",
        pca_mean=pca.mean,
        pca_components=pca.components,
        pca_singular_values=pca.singular_values,
        alpha=np.asarray([model.alpha]),
        x_mean=model.x_mean,
        y_mean=model.y_mean,
        coefficients=model.coefficients,
        class_ids=model.class_ids,
        original_test_predictions=predictions,
        original_test_labels=test_labels,
        original_test_replicates=test_replicates,
    )
    metadata = {
        "classifier_family": "PCA trained on original intact train states + multi-output ridge classifier",
        "source_condition": "frozen_v0.4.4_original_signature_only",
        "train_replicates": list(config.train_replicates),
        "validation_replicates": list(config.validation_replicates),
        "held_out_replicates": list(config.test_replicates),
        "selected_alpha": alpha,
        "test_used_for_selection": False,
        "prediction_input": "environmental coordinates only",
        "prediction_prohibited_inputs": ["functional source label", "code donor label", "W_i", "Y_i", "signature vector", "encoder ID", "arm label"],
        "source_accuracy_estimate": float(source_accuracy.mean()),
    }
    _dump_json(output / "artifacts" / "frozen_original_classifier.json", metadata)
    return {
        "pca": pca,
        "model": model,
        "alpha": alpha,
        "test_labels": test_labels,
        "test_replicates": test_replicates,
        "test_predictions": predictions,
        "test_source_accuracy": source_accuracy,
    }


def _exposure_amplitude(step: int) -> float:
    return 0.75 * math.sin(2 * math.pi * step / 37.0) + 0.35 * math.sin(2 * math.pi * step / 83.0 + 0.4)


def _noise_stream(config: OriginConfig, noise_key: int, replicate: int, environment: v042.EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([config.noise_namespace, noise_key, replicate]))
    steps = environment.exposure_steps + environment.washout_steps + 240
    return rng.normal(size=(steps, environment.n_nodes)), rng.normal(size=(steps, environment.n_nodes))


def run_environment_batch(
    signatures: np.ndarray,
    graph_laplacian: np.ndarray,
    config: OriginConfig,
    noise_key: int,
    replicate: int,
) -> np.ndarray:
    """Apply only supplied code vectors; functional labels never enter this function."""
    signatures = np.asarray(signatures, dtype=float)
    environment = v042.EnvConfig()
    if signatures.ndim != 2 or signatures.shape[1] != environment.n_nodes:
        raise ValueError("signatures must have shape (codes, frozen_environment_nodes)")
    if graph_laplacian.shape != (environment.n_nodes, environment.n_nodes):
        raise ValueError("frozen graph shape mismatch")
    noise_q, noise_m = _noise_stream(config, noise_key, replicate, environment)
    q = np.zeros_like(signatures)
    m = np.zeros_like(signatures)
    index = 0
    for step in range(environment.exposure_steps):
        drive = _exposure_amplitude(step) * signatures
        dq = -environment.gamma * q - environment.diff_q * (q @ graph_laplacian.T) + drive + environment.m_to_q * m
        dm = -(1.0 / environment.tau_m) * m - environment.diff_m * (m @ graph_laplacian.T) + environment.eta_memory * np.tanh(q)
        q = q + environment.dt * dq + math.sqrt(environment.dt) * environment.noise_q * noise_q[index]
        m = m + environment.dt * dm + math.sqrt(environment.dt) * environment.noise_m * noise_m[index]
        index += 1
    zero_drive = np.zeros_like(signatures)
    for _ in range(environment.washout_steps + 240):
        dq = -environment.gamma * q - environment.diff_q * (q @ graph_laplacian.T) + zero_drive + environment.m_to_q * m
        dm = -(1.0 / environment.tau_m) * m - environment.diff_m * (m @ graph_laplacian.T) + environment.eta_memory * np.tanh(q)
        q = q + environment.dt * dq + math.sqrt(environment.dt) * environment.noise_q * noise_q[index]
        m = m + environment.dt * dm + math.sqrt(environment.dt) * environment.noise_m * noise_m[index]
        index += 1
    _validate_finite("batched environmental state", m)
    return m


def run_environment_scalar(
    signature: np.ndarray,
    graph_laplacian: np.ndarray,
    config: OriginConfig,
    noise_key: int,
    replicate: int,
) -> np.ndarray:
    """Frozen scalar v0.4.2 implementation, used only as a replay sentinel."""
    environment = v042.EnvConfig()
    noise_q, noise_m = _noise_stream(config, noise_key, replicate, environment)
    state = v042.EnvState(np.zeros(environment.n_nodes), np.zeros(environment.n_nodes))
    index = 0
    for step in range(environment.exposure_steps):
        v042.env_step(state, _exposure_amplitude(step) * signature, graph_laplacian, environment, noise_q[index], noise_m[index])
        index += 1
    zero = np.zeros(environment.n_nodes)
    for _ in range(environment.washout_steps + 240):
        v042.env_step(state, zero, graph_laplacian, environment, noise_q[index], noise_m[index])
        index += 1
    _validate_finite("scalar environmental replay", state.m)
    return state.m.copy()


def _generate_materials(bank: dict[str, np.ndarray], encoder0: np.ndarray, config: OriginConfig) -> dict[str, Any]:
    seeds = _json_load(_protocol("encoder_seeds.json"))
    random_spec = _json_load(_protocol("random_code_seeds.json"))
    encoders: list[np.ndarray] = []
    cross_signatures: list[np.ndarray] = []
    for index in range(1, 5):
        expected_seed = [seeds["namespace"], index]
        if seeds["encoders"][f"Enc_{index}"] != expected_seed:
            raise ProvenanceFailure("encoder seed file does not match preregistered namespace")
        rng = np.random.default_rng(np.random.SeedSequence(expected_seed))
        encoder = rng.normal(size=encoder0.shape) / math.sqrt(encoder0.shape[1])
        encoders.append(encoder)
        cross_signatures.append(np.stack([v042.source_signature(weight, encoder) for weight in bank["source_weights"]]))
    random_codes = np.empty((config.sources, config.nodes), dtype=float)
    for source_index in range(config.sources):
        rng = np.random.default_rng(np.random.SeedSequence([random_spec["source_indexed_codes"]["namespace"], source_index]))
        vector = rng.normal(size=config.nodes)
        random_codes[source_index] = vector / max(np.linalg.norm(vector), 1.0e-12)
    common_rng = np.random.default_rng(np.random.SeedSequence(random_spec["common_code"]["seed_sequence"]))
    common_code = common_rng.normal(size=config.nodes)
    common_code /= max(np.linalg.norm(common_code), 1.0e-12)
    encoder_hashes = [array_sha256(encoder) for encoder in encoders]
    checks = {
        "encoders_independent": len(set(encoder_hashes + [array_sha256(encoder0)])) == 5,
        "cross_signatures_unit_normalized": bool(all(np.allclose(np.linalg.norm(item, axis=1), 1.0, rtol=0.0, atol=1.0e-12) for item in cross_signatures)),
        "random_codes_unit_normalized": bool(np.allclose(np.linalg.norm(random_codes, axis=1), 1.0, rtol=0.0, atol=1.0e-12)),
        "random_code_namespace_disjoint_from_noise": random_spec["source_indexed_codes"]["namespace"] != config.noise_namespace and random_spec["common_code"]["seed_sequence"][0] != config.noise_namespace,
    }
    if not all(checks.values()):
        raise ProvenanceFailure("encoder or random-code material generation failed preregistered checks")
    return {
        "encoders": encoders,
        "cross_signatures": cross_signatures,
        "random_codes": random_codes,
        "common_code": common_code,
        "encoder_hashes": encoder_hashes,
        "checks": checks,
    }


def simulate_conditions(
    bank: dict[str, np.ndarray],
    materials: dict[str, Any],
    permutation: np.ndarray,
    config: OriginConfig,
    output: Path,
) -> dict[str, np.ndarray]:
    """Generate all new conditions with common noise within source/replicate cells."""
    weights_before = array_sha256(bank["source_weights"])
    responses_before = array_sha256(bank["source_responses"])
    signatures = bank["source_signatures"]
    graph = bank["graph_laplacian"]
    code_swap = np.empty((config.sources, config.replicates, config.nodes), dtype=float)
    cross = np.empty((4, config.sources, config.replicates, config.nodes), dtype=float)
    random_state = np.empty_like(code_swap)
    for source_index in range(config.sources):
        input_vectors = np.vstack((
            signatures[permutation[source_index]],
            *(item[source_index] for item in materials["cross_signatures"]),
            materials["random_codes"][source_index],
        ))
        for replicate in range(config.replicates):
            states = run_environment_batch(input_vectors, graph, config, noise_key=source_index, replicate=replicate)
            code_swap[source_index, replicate] = states[0]
            cross[:, source_index, replicate] = states[1:5]
            random_state[source_index, replicate] = states[5]
    common_single = np.empty((config.replicates, config.nodes), dtype=float)
    null_single = np.empty_like(common_single)
    for replicate in range(config.replicates):
        states = run_environment_batch(
            np.vstack((materials["common_code"], np.zeros(config.nodes))), graph, config,
            noise_key=config.common_noise_key, replicate=replicate,
        )
        common_single[replicate], null_single[replicate] = states
    common_state = np.repeat(common_single[None, :, :], config.sources, axis=0)
    null_state = np.repeat(null_single[None, :, :], config.sources, axis=0)
    states = {
        "code_swap": code_swap,
        "cross_encoder": cross,
        "random_code": random_state,
        "common_code": common_state,
        "null": null_state,
    }
    for name, values in states.items():
        _validate_finite(name, values)
    weights_after = array_sha256(bank["source_weights"])
    responses_after = array_sha256(bank["source_responses"])
    if weights_before != weights_after or responses_before != responses_after:
        raise ProvenanceFailure("code-swap simulation mutated frozen W_i or Y_i")
    np.savez_compressed(output / "results" / "environment_states.npz", **states)
    provenance = {
        "W_i_hash_before": weights_before,
        "W_i_hash_after": weights_after,
        "Y_i_hash_before": responses_before,
        "Y_i_hash_after": responses_after,
        "code_swap_signature_indices": permutation.tolist(),
        "common_code_identical_across_sources": bool(np.array_equal(common_state, common_state[0:1].repeat(config.sources, axis=0))),
        "null_has_no_source_dependent_drive": True,
        "source_label_provided_to_environment_dynamics": False,
        "noise_policy": "same frozen v0.4.4 source/replicate noise stream for swap/cross/random; source-invariant stream for common and null",
    }
    _dump_json(output / "artifacts" / "simulation_provenance.json", provenance)
    return states


def run_phase1(config: OriginConfig, bank: dict[str, np.ndarray], output: Path) -> dict[str, Any]:
    signature_distance = _signature_distance_matrix(bank["source_signatures"])
    environment_distance = _distance_matrix_from_source_states(bank["m_intact"])
    frozen_environment_distance = _frozen_environment_distance()
    functional_distance = _frozen_functional_distance()
    if not np.allclose(environment_distance, frozen_environment_distance, rtol=0.0, atol=1.0e-12):
        raise ProvenanceFailure("source-bank M_E distances no longer reproduce frozen v0.4.3 D_E")
    summary, bootstrap_draws = _rsa_source_bootstrap(signature_distance, environment_distance, functional_distance, config)
    permutation, permutation_values = _signature_rsa_permutation(signature_distance, environment_distance, config)
    rows: list[dict[str, Any]] = []
    for first in range(config.sources):
        for second in range(first + 1, config.sources):
            rows.append({
                "source_id_first": first,
                "source_id_second": second,
                "D_sig": signature_distance[first, second],
                "D_E_frozen": environment_distance[first, second],
                "D_func_frozen": functional_distance[first, second],
            })
    diagnostics.write_csv(output / "results" / "phase1_signature_rsa.csv", rows)
    np.savez_compressed(output / "results" / "phase1_signature_rsa_bootstrap.npz", **bootstrap_draws)
    np.save(output / "results" / "phase1_signature_rsa_permutation.npy", permutation_values)
    gates = {
        "O1a_signature_rsa_positive": bool(summary["rsa_signature"]["lcb95"] > 0.0),
        "O1b_signature_minus_functional_positive": bool(summary["delta_rsa_signature_minus_functional"]["lcb95"] > 0.0),
    }
    result = {
        "phase": "Phase 1",
        "new_simulation_required": False,
        "rsa": summary,
        "permutation": permutation,
        "gates": gates,
        "functional_geometry_rule": "RSA_func is the frozen v0.4.3 canonical value; no alternative functional metric was calculated.",
    }
    _dump_json(output / "results" / "phase1_signature_rsa_summary.json", result)
    return result


def _predict_heldout(states: np.ndarray, pca: classifiers.PCAProjector, model: classifiers.RidgeClassifier, config: OriginConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, labels, replicates = _rows_for_replicates(states, config.test_replicates)
    predictions = model.predict(pca.project(values, config.pca_dimensions))
    return predictions, labels, replicates


def run_phase2(
    states: np.ndarray,
    permutation: np.ndarray,
    original_classifier: dict[str, Any],
    config: OriginConfig,
    output: Path,
) -> dict[str, Any]:
    predictions, functional_labels, replicates = _predict_heldout(states, original_classifier["pca"], original_classifier["model"], config)
    code_labels = permutation[functional_labels]
    correct_function = predictions == functional_labels
    correct_code = predictions == code_labels
    acc_function = _source_accuracy(correct_function, functional_labels, config.sources)
    acc_code = _source_accuracy(correct_code, functional_labels, config.sources)
    delta = acc_code - acc_function
    delta_interval, delta_draws = bootstrap_interval(delta, config.bootstrap_samples, 45311)
    code_chance_interval, code_chance_draws = bootstrap_interval(acc_code - config.chance, config.bootstrap_samples, 45312)
    function_chance_interval, function_chance_draws = bootstrap_interval(acc_function - config.chance, config.bootstrap_samples, 45313)
    rows = [{
        "source_id": int(source_id),
        "functional_source_id": int(functional),
        "code_donor_id": int(donor),
        "replicate": int(replicate),
        "condition": "code_swap",
        "predicted_source_id": int(predicted),
        "correct_functional_source": int(is_function),
        "correct_code_donor": int(is_code),
    } for source_id, functional, donor, replicate, predicted, is_function, is_code in zip(
        functional_labels, functional_labels, code_labels, replicates, predictions, correct_function, correct_code, strict=True
    )]
    diagnostics.write_csv(output / "results" / "phase2_code_swap_predictions.csv", rows)
    np.savez_compressed(
        output / "results" / "phase2_code_swap_bootstrap.npz",
        delta_code_draws=delta_draws,
        code_minus_chance_draws=code_chance_draws,
        functional_minus_chance_draws=function_chance_draws,
    )
    delta_report = _rename_interval(delta_interval)
    code_report = _rename_interval(code_chance_interval)
    function_report = _rename_interval(function_chance_interval)
    code_dominant = delta_report["lcb95"] > 0.0 and code_report["lcb95"] > 0.0
    function_dominant = delta_report["ucb95"] < 0.0 and function_report["lcb95"] > 0.0
    label = "TRACE_FOLLOWS_INJECTED_CODE" if code_dominant else ("TRACE_FOLLOWS_FUNCTIONAL_SOURCE" if function_dominant else "TRACE_ORIGIN_UNRESOLVED")
    result = {
        "phase": "Phase 2",
        "primary_gate": "O2_CODE_ORIGIN",
        "acc_functional_source": _rename_interval(bootstrap_interval(acc_function, config.bootstrap_samples, 45314)[0]),
        "acc_code_donor": _rename_interval(bootstrap_interval(acc_code, config.bootstrap_samples, 45315)[0]),
        "delta_code": delta_report,
        "acc_code_donor_minus_chance": code_report,
        "acc_functional_source_minus_chance": function_report,
        "intermediate_label": label,
        "code_dominant": bool(code_dominant),
        "function_dominant": bool(function_dominant),
        "resampling_unit": "source identity",
        "held_out_replicates_only": list(config.test_replicates),
    }
    _dump_json(output / "results" / "phase2_code_swap_summary.json", result)
    return result


def run_phase3(
    states: np.ndarray,
    original_classifier: dict[str, Any],
    config: OriginConfig,
    output: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    accuracies: list[np.ndarray] = []
    by_encoder: dict[str, Any] = {}
    for encoder_index in range(4):
        predictions, labels, replicates = _predict_heldout(states[encoder_index], original_classifier["pca"], original_classifier["model"], config)
        correct = predictions == labels
        source_accuracy = _source_accuracy(correct, labels, config.sources)
        accuracies.append(source_accuracy)
        interval, _ = bootstrap_interval(source_accuracy - config.chance, config.bootstrap_samples, 45320 + encoder_index)
        by_encoder[f"Enc_{encoder_index + 1}"] = {
            "acc_cross": _rename_interval(bootstrap_interval(source_accuracy, config.bootstrap_samples, 45324 + encoder_index)[0]),
            "acc_cross_minus_chance": _rename_interval(interval),
        }
        rows.extend({
            "encoder_id": f"Enc_{encoder_index + 1}",
            "source_id": int(label),
            "replicate": int(replicate),
            "condition": "cross_encoder",
            "predicted_source_id": int(predicted),
            "correct": int(is_correct),
        } for label, replicate, predicted, is_correct in zip(labels, replicates, predictions, correct, strict=True))
    aggregate = np.mean(np.stack(accuracies), axis=0)
    aggregate_interval, aggregate_draws = bootstrap_interval(aggregate, config.bootstrap_samples, 45329)
    aggregate_chance, aggregate_chance_draws = bootstrap_interval(aggregate - config.chance, config.bootstrap_samples, 45330)
    diagnostics.write_csv(output / "results" / "phase3_cross_encoder_predictions.csv", rows)
    np.savez_compressed(output / "results" / "phase3_cross_encoder_bootstrap.npz", aggregate_draws=aggregate_draws, aggregate_minus_chance_draws=aggregate_chance_draws)
    result = {
        "phase": "Phase 3",
        "acc_cross_encoder": _rename_interval(aggregate_interval),
        "acc_cross_encoder_minus_chance": _rename_interval(aggregate_chance),
        "per_encoder": by_encoder,
        "evidence_for_encoder_invariance": bool(aggregate_chance["lcb"] > 0.0),
        "otherwise_label": "NO_EVIDENCE_FOR_CROSS_ENCODER_INVARIANCE",
        "resampling_unit": "source identity after averaging the four encoders within source",
        "classifier_refit": False,
    }
    _dump_json(output / "results" / "phase3_cross_encoder_summary.json", result)
    return result


def _fit_random_code_classifier(states: np.ndarray, config: OriginConfig) -> tuple[classifiers.PCAProjector, classifiers.RidgeClassifier, float, list[dict[str, float]]]:
    train, train_labels, _ = _rows_for_replicates(states, config.train_replicates)
    validation, validation_labels, _ = _rows_for_replicates(states, config.validation_replicates)
    pca = classifiers.fit_pca(train, config.pca_dimensions)
    alpha, selection = classifiers.select_alpha(
        pca.project(train, config.pca_dimensions), train_labels,
        pca.project(validation, config.pca_dimensions), validation_labels,
        config.alpha_candidates, np.arange(config.sources),
    )
    model = classifiers.fit_ridge_classifier(pca.project(train, config.pca_dimensions), train_labels, alpha, np.arange(config.sources))
    return pca, model, alpha, selection


def run_phase4(
    states: np.ndarray,
    original_classifier: dict[str, Any],
    config: OriginConfig,
    output: Path,
) -> dict[str, Any]:
    pca, model, alpha, selection = _fit_random_code_classifier(states, config)
    predictions, labels, replicates = _predict_heldout(states, pca, model, config)
    correct = predictions == labels
    random_accuracy = _source_accuracy(correct, labels, config.sources)
    source_accuracy = np.asarray(original_classifier["test_source_accuracy"], dtype=float)
    random_interval, random_draws = bootstrap_interval(random_accuracy, config.bootstrap_samples, 45341)
    random_chance, random_chance_draws = bootstrap_interval(random_accuracy - config.chance, config.bootstrap_samples, 45342)
    source_random_difference = source_accuracy - random_accuracy
    diff95, diff95_draws = bootstrap_interval(source_random_difference, config.bootstrap_samples, 45343)
    diff90, diff90_draws = bootstrap_interval(source_random_difference, config.bootstrap_samples, 45344, confidence=0.90)
    rows = [{
        "source_id": int(label),
        "code_index": int(label),
        "replicate": int(replicate),
        "condition": "random_matched_code",
        "predicted_code_index": int(predicted),
        "correct": int(is_correct),
    } for label, replicate, predicted, is_correct in zip(labels, replicates, predictions, correct, strict=True)]
    diagnostics.write_csv(output / "results" / "phase4_random_code_predictions.csv", rows)
    diagnostics.write_csv(output / "results" / "phase4_random_code_validation_selection.csv", selection)
    np.savez_compressed(
        output / "results" / "phase4_random_code_bootstrap.npz",
        random_draws=random_draws,
        random_minus_chance_draws=random_chance_draws,
        source_minus_random_draws_95=diff95_draws,
        source_minus_random_draws_90=diff90_draws,
    )
    equivalence = bool(diff90["lcb"] >= -config.equivalence_margin and diff90["ucb"] <= config.equivalence_margin)
    result = {
        "phase": "Phase 4",
        "selected_alpha": alpha,
        "acc_source_signature_frozen": _rename_interval(bootstrap_interval(source_accuracy, config.bootstrap_samples, 45340)[0]),
        "acc_random_code": _rename_interval(random_interval),
        "acc_random_code_minus_chance": _rename_interval(random_chance),
        "source_minus_random_ci95": _rename_interval(diff95),
        "equivalence": {
            "margin": config.equivalence_margin,
            "confidence": 0.90,
            "estimate": diff90["estimate"],
            "lcb90": diff90["lcb"],
            "ucb90": diff90["ucb"],
            "generic_code_equivalent": equivalence,
        },
        "generic_code_retention": bool(random_chance["lcb"] > 0.0),
        "source_signature_clearly_exceeds_random": bool(diff95["lcb"] > 0.0),
        "resampling_unit": "source identity",
    }
    _dump_json(output / "results" / "phase4_random_code_summary.json", result)
    return result


def run_phase5(
    common_states: np.ndarray,
    null_states: np.ndarray,
    original_classifier: dict[str, Any],
    config: OriginConfig,
    output: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    source_accuracy: dict[str, np.ndarray] = {}
    for condition, states in (("common_code", common_states), ("null", null_states)):
        predictions, labels, replicates = _predict_heldout(states, original_classifier["pca"], original_classifier["model"], config)
        correct = predictions == labels
        source_accuracy[condition] = _source_accuracy(correct, labels, config.sources)
        rows.extend({
            "source_id": int(label),
            "replicate": int(replicate),
            "condition": condition,
            "predicted_source_id": int(predicted),
            "correct": int(is_correct),
        } for label, replicate, predicted, is_correct in zip(labels, replicates, predictions, correct, strict=True))
    common_interval, common_draws = bootstrap_interval(source_accuracy["common_code"], config.bootstrap_samples, 45351)
    common_chance, common_chance_draws = bootstrap_interval(source_accuracy["common_code"] - config.chance, config.bootstrap_samples, 45352)
    null_interval, null_draws = bootstrap_interval(source_accuracy["null"], config.bootstrap_samples, 45353)
    diagnostics.write_csv(output / "results" / "phase5_common_code_predictions.csv", rows)
    np.savez_compressed(output / "results" / "phase5_common_code_bootstrap.npz", common_draws=common_draws, common_minus_chance_draws=common_chance_draws, null_draws=null_draws)
    result = {
        "phase": "Phase 5",
        "acc_common_code": _rename_interval(common_interval),
        "acc_common_code_minus_chance": _rename_interval(common_chance),
        "acc_null": _rename_interval(null_interval),
        "hard_stop_information_leakage": bool(common_chance["lcb"] > 0.0),
        "resampling_unit": "source identity",
        "common_code_input_has_no_source_dependent_vector": True,
    }
    _dump_json(output / "results" / "phase5_common_code_summary.json", result)
    return result


def _decision_label(phase2: dict[str, Any], phase3: dict[str, Any], phase4: dict[str, Any], phase5: dict[str, Any]) -> tuple[str, list[str], bool]:
    if phase5["hard_stop_information_leakage"]:
        return "STOP_INFORMATION_LEAKAGE", [], True
    secondary: list[str] = []
    if phase3["evidence_for_encoder_invariance"]:
        secondary.append("TRACE_ENCODER_INVARIANT_COMPONENT")
    if phase2["code_dominant"]:
        if phase4["generic_code_retention"] and phase4["equivalence"]["generic_code_equivalent"]:
            return "TRACE_GENERIC_CODE_RESERVOIR", secondary, False
        if phase4["source_signature_clearly_exceeds_random"]:
            return "TRACE_SOURCE_SIGNATURE_SPECIFIC", secondary, False
        return "TRACE_ORIGIN_UNRESOLVED", secondary, False
    if phase2["function_dominant"]:
        return "TRACE_FUNCTION_LINKED_IDENTITY", secondary, False
    if phase3["evidence_for_encoder_invariance"]:
        return "TRACE_ENCODER_INVARIANT_COMPONENT", secondary, False
    return "TRACE_ORIGIN_UNRESOLVED", secondary, False


def _base_decision(execution_freeze_sha: str) -> dict[str, Any]:
    bank_path = V043 / "results" / "phase1_source_states.npz"
    return {
        "experiment": EXPERIMENT,
        "version": VERSION,
        "commit_sha": execution_freeze_sha,
        "execution_freeze_sha": execution_freeze_sha,
        "code_sha256": sha256_path(Path(__file__)),
        "prereg_sha256": sha256_path(_protocol("preregistration_v0.4.5.json")),
        "source_bank_sha256": sha256_path(bank_path),
        "encoder_sha256": None,
        "derangement_sha256": sha256_path(_protocol("code_swap_derangement.json")),
        "chance_accuracy": OriginConfig().chance,
        "gamma_sweep_performed": False,
        "tau_sweep_performed": False,
        "threshold_tuning_performed": False,
        "window_switching_performed": False,
        "functional_geometry_rescue_attempted": False,
        "v043_canonical_functional_geometry": "FAIL remains unchanged: STOP_FINGERPRINT_NOT_GEOMETRIC",
        "claim_level": "Synthetic representational-origin audit only; no physical, biological, identity, qualia, consciousness, soul, or reincarnation claim.",
    }


def _write_internal_audit(
    output: Path,
    bank: dict[str, np.ndarray],
    materials: dict[str, Any],
    permutation: np.ndarray,
    config: OriginConfig,
) -> dict[str, Any]:
    with np.load(output / "results" / "environment_states.npz", allow_pickle=False) as states_file:
        states = {key: states_file[key].copy() for key in states_file.files}
    phase2_rows = list(csv.DictReader((output / "results" / "phase2_code_swap_predictions.csv").open(newline="", encoding="utf-8")))
    phase3_rows = list(csv.DictReader((output / "results" / "phase3_cross_encoder_predictions.csv").open(newline="", encoding="utf-8")))
    phase4_rows = list(csv.DictReader((output / "results" / "phase4_random_code_predictions.csv").open(newline="", encoding="utf-8")))
    phase5_rows = list(csv.DictReader((output / "results" / "phase5_common_code_predictions.csv").open(newline="", encoding="utf-8")))
    simulated = run_environment_batch(
        bank["source_signatures"][permutation[0]][None, :], bank["graph_laplacian"], config, noise_key=0, replicate=0
    )[0]
    scalar = run_environment_scalar(bank["source_signatures"][0], bank["graph_laplacian"], config, noise_key=0, replicate=0)
    with np.load(V044 / "results" / "replicate_states.npz", allow_pickle=False) as original:
        original_cell = original["intact"][0, 0]
    provenance = _json_load(output / "artifacts" / "simulation_provenance.json")
    checks = {
        "source_bank_finite": bool(all(np.isfinite(bank[name]).all() for name in ("source_weights", "source_responses", "source_signatures", "graph_laplacian", "probes"))),
        "true_derangement": bool(np.unique(permutation).size == config.sources and np.all(permutation != np.arange(config.sources))),
        "functional_and_code_labels_separate": all(row["functional_source_id"] != row["code_donor_id"] for row in phase2_rows),
        "code_swap_rows_heldout_only": {int(row["replicate"]) for row in phase2_rows} == set(config.test_replicates),
        "code_swap_expected_cells": len(phase2_rows) == config.sources * len(config.test_replicates),
        "cross_encoder_expected_cells": len(phase3_rows) == 4 * config.sources * len(config.test_replicates),
        "random_code_expected_cells": len(phase4_rows) == config.sources * len(config.test_replicates),
        "common_and_null_expected_cells": len(phase5_rows) == 2 * config.sources * len(config.test_replicates),
        "all_prediction_values_valid": all(row.get("correct", row.get("correct_code_donor", "0")) in {"0", "1"} for row in phase3_rows + phase4_rows + phase5_rows),
        "all_environment_states_finite": bool(all(np.isfinite(value).all() for value in states.values())),
        "code_swap_preserves_W_and_Y": provenance["W_i_hash_before"] == provenance["W_i_hash_after"] and provenance["Y_i_hash_before"] == provenance["Y_i_hash_after"],
        "only_code_signature_changes_under_swap": provenance["code_swap_signature_indices"] == permutation.tolist(),
        "environment_receives_no_source_label": tuple(inspect.signature(run_environment_batch).parameters) == ("signatures", "graph_laplacian", "config", "noise_key", "replicate"),
        "classifier_receives_no_label_or_encoder_input": "source_id" not in inspect.getsource(classifiers.RidgeClassifier.predict) and "labels" not in inspect.getsource(classifiers.RidgeClassifier.predict),
        "encoder_seeds_independent": materials["checks"]["encoders_independent"],
        "random_code_seeds_independent": materials["checks"]["random_code_namespace_disjoint_from_noise"],
        "common_code_has_no_source_dependent_state": bool(np.array_equal(states["common_code"], states["common_code"][0:1].repeat(config.sources, axis=0))),
        "null_has_no_source_dependent_state": bool(np.array_equal(states["null"], states["null"][0:1].repeat(config.sources, axis=0))),
        "deterministic_code_swap_replay": bool(np.array_equal(simulated, states["code_swap"][0, 0])),
        "batch_matches_frozen_scalar_equation": bool(np.allclose(run_environment_batch(bank["source_signatures"][0][None, :], bank["graph_laplacian"], config, 0, 0)[0], scalar, rtol=0.0, atol=1.0e-12)),
        "scalar_replays_v044_original_cell": bool(np.allclose(scalar, original_cell, rtol=0.0, atol=1.0e-12)),
    }
    result = {
        "validator": "implementation and structural audit; statistics are independently replayed in independent_validation.json",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "independent_validation": "PENDING",
    }
    _dump_json(output / "artifacts" / "audit.json", result)
    return result


def _ensure_clean_output(output: Path) -> None:
    for name in ("results", "artifacts", "reports"):
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        existing = [path for path in directory.iterdir() if path.is_file()]
        if existing:
            raise ProvenanceFailure(f"output directory is not clean: {directory}")


def run_pipeline(output: Path, execution_freeze_sha: str, config: OriginConfig = OriginConfig()) -> dict[str, Any]:
    _ensure_clean_output(output)
    phase0 = phase0_audit(config, output, execution_freeze_sha)
    transition = {"phase0": phase0["status"], "executed_phases": [], "status": phase0["status"]}
    if phase0["status"] != "PASS":
        decision = _base_decision(execution_freeze_sha)
        decision.update({
            "phase_status": {"phase0": phase0["status"], "phase1_to_phase5": "NOT_RUN"},
            "primary_delta_code": None,
            "primary_delta_code_ci95": None,
            "acc_functional_source": None,
            "acc_code_donor": None,
            "acc_cross_encoder": None,
            "acc_random_code": None,
            "acc_common_code": None,
            "permutation_results": {},
            "equivalence_results": {},
            "hard_stop_triggered": True,
            "final_decision": "STOP_PROVENANCE_OR_SPEC_MISMATCH",
        })
        _dump_json(output / "artifacts" / "decision.json", decision)
        _dump_json(output / "artifacts" / "phase_transition_execution.json", transition)
        return decision
    bank = _load_source_bank()
    _, encoder0, _ = _reconstruct_encoder0(config)
    permutation = _load_derangement(config)
    original_classifier = _fit_frozen_original_classifier(config, output)
    phase1 = run_phase1(config, bank, output)
    transition["executed_phases"].append(1)
    materials = _generate_materials(bank, encoder0, config)
    np.savez_compressed(
        output / "artifacts" / "code_materials.npz",
        random_codes=materials["random_codes"], common_code=materials["common_code"],
        **{f"encoder_{index + 1}": encoder for index, encoder in enumerate(materials["encoders"])},
        **{f"cross_signature_{index + 1}": signatures for index, signatures in enumerate(materials["cross_signatures"])},
    )
    _dump_json(output / "artifacts" / "code_materials.json", {"encoder_hashes": materials["encoder_hashes"], "checks": materials["checks"]})
    states = simulate_conditions(bank, materials, permutation, config, output)
    phase2 = run_phase2(states["code_swap"], permutation, original_classifier, config, output)
    transition["executed_phases"].append(2)
    phase3 = run_phase3(states["cross_encoder"], original_classifier, config, output)
    transition["executed_phases"].append(3)
    phase4 = run_phase4(states["random_code"], original_classifier, config, output)
    transition["executed_phases"].append(4)
    phase5 = run_phase5(states["common_code"], states["null"], original_classifier, config, output)
    transition["executed_phases"].append(5)
    final_label, secondary_labels, hard_stop = _decision_label(phase2, phase3, phase4, phase5)
    decision = _base_decision(execution_freeze_sha)
    decision.update({
        "encoder_sha256": array_sha256(encoder0),
        "phase_status": {
            "phase0": phase0["status"],
            "phase1": "COMPLETE_DIAGNOSTIC",
            "phase2": phase2["intermediate_label"],
            "phase3": "EVIDENCE_FOR_ENCODER_INVARIANCE" if phase3["evidence_for_encoder_invariance"] else "NO_EVIDENCE_FOR_CROSS_ENCODER_INVARIANCE",
            "phase4": "GENERIC_CODE_RETENTION" if phase4["generic_code_retention"] else "NO_EVIDENCE_FOR_GENERIC_CODE_RETENTION",
            "phase5": "STOP_INFORMATION_LEAKAGE" if phase5["hard_stop_information_leakage"] else "PASS_COMMON_CODE_NEGATIVE_CONTROL",
        },
        "primary_delta_code": phase2["delta_code"]["estimate"],
        "primary_delta_code_ci95": [phase2["delta_code"]["lcb95"], phase2["delta_code"]["ucb95"]],
        "acc_functional_source": phase2["acc_functional_source"],
        "acc_code_donor": phase2["acc_code_donor"],
        "acc_cross_encoder": phase3["acc_cross_encoder"],
        "acc_random_code": phase4["acc_random_code"],
        "acc_common_code": phase5["acc_common_code"],
        "permutation_results": {"phase1_signature_rsa": phase1["permutation"]},
        "equivalence_results": phase4["equivalence"],
        "hard_stop_triggered": hard_stop,
        "final_decision": final_label,
        "secondary_labels": secondary_labels,
        "phase_summaries": {"phase1": phase1, "phase2": phase2, "phase3": phase3, "phase4": phase4, "phase5": phase5},
    })
    _dump_json(output / "artifacts" / "decision.json", decision)
    internal_audit = _write_internal_audit(output, bank, materials, permutation, config)
    if internal_audit["status"] != "PASS":
        decision["hard_stop_triggered"] = True
        decision["final_decision"] = "STOP_NUMERICAL_INVALIDITY"
        _dump_json(output / "artifacts" / "decision.json", decision)
    transition["status"] = decision["final_decision"]
    _dump_json(output / "artifacts" / "phase_transition_execution.json", transition)
    return decision


def _ci_text(interval: dict[str, Any], lower: str = "lcb95", upper: str = "ucb95") -> str:
    return f"{interval['estimate']:.6f} [{interval[lower]:.6f}, {interval[upper]:.6f}]"


def render_report(output: Path) -> Path:
    decision = _json_load(output / "artifacts" / "decision.json")
    audit = _json_load(output / "artifacts" / "audit.json")
    validation = _json_load(output / "artifacts" / "independent_validation.json")
    phase = decision.get("phase_summaries", {})
    if not phase:
        text = "# CCSRA v0.4.5 TRACE-ORIGIN-AUDIT — result\n\n**STOP_PROVENANCE_OR_SPEC_MISMATCH**. No scientific phase was executed.\n"
    else:
        phase1, phase2, phase3, phase4, phase5 = (phase[name] for name in ("phase1", "phase2", "phase3", "phase4", "phase5"))
        text = f"""# CCSRA v0.4.5 TRACE-ORIGIN-AUDIT — result

## Decision

**`{decision['final_decision']}`**. This is a synthetic representational-origin
audit. It identifies what the v0.4.4 source-ID probe reads in the frozen model;
it does not establish physical porous-media, biological, identity, personality,
consciousness, subjective-experience, soul, or reincarnation transfer.

## Frozen provenance

- Execution-freeze commit: `{decision['execution_freeze_sha']}`
- v0.4.3 canonical functional-geometry conclusion: **unchanged** —
  `STOP_FINGERPRINT_NOT_GEOMETRIC`.
- v0.4.4 source-ID result was used only to freeze the original-condition
  PCA/ridge classifier. Swap, cross-encoder, random-code, common-code, and null
  held-out rows never entered its training or validation selection.
- No gamma/tau sweep, threshold tuning, window switching, or functional-geometry
  endpoint rescue occurred.

## Phase 1 — injected-signature geometry

| Quantity | Estimate [95% CI] |
|---|---:|
| RSA(signature, M_E) | {_ci_text(phase1['rsa']['rsa_signature'])} |
| RSA(signature, M_E) − frozen RSA(function, M_E) | {_ci_text(phase1['rsa']['delta_rsa_signature_minus_functional'])} |

The 4,999-label permutation result for signature RSA was
`p = {phase1['permutation']['p_one_sided']:.6f}`. The frozen functional RSA was
not redefined or replaced.

## Phase 2 — causal code swap

| Held-out score | Estimate [95% CI] |
|---|---:|
| Acc_F: prediction = functional source | {_ci_text(phase2['acc_functional_source'])} |
| Acc_C: prediction = code donor | {_ci_text(phase2['acc_code_donor'])} |
| Δ_CODE = Acc_C − Acc_F | {_ci_text(phase2['delta_code'])} |

Phase-2 label: **`{phase2['intermediate_label']}`**.

## Secondary tests

| Test | Result |
|---|---:|
| Cross-encoder Acc_cross | {_ci_text(phase3['acc_cross_encoder'])} |
| Random matched-code accuracy | {_ci_text(phase4['acc_random_code'])} |
| Common-code accuracy | {_ci_text(phase5['acc_common_code'])} |
| Source − random 90% CI | {phase4['equivalence']['estimate']:.6f} [{phase4['equivalence']['lcb90']:.6f}, {phase4['equivalence']['ucb90']:.6f}] |

Random-code retention above chance: **`{phase4['generic_code_retention']}`**.  The
predeclared ±0.10 equivalence criterion: **`{phase4['equivalence']['generic_code_equivalent']}`**.
Common-code leakage hard-stop: **`{phase5['hard_stop_information_leakage']}`**.

## Audit

The implementation audit is **`{audit['status']}`** and the independent
source-level bootstrap/permutation replay is **`{validation['status']}`**.
The environmental runner receives only a code-vector array and a noise key;
functional source labels, code-donor labels, W_i, Y_i, encoder IDs, and arm
labels are not inputs to its dynamics.
"""
    path = output / "reports" / "TRACE_ORIGIN_AUDIT_RESULT.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def build_manifest_and_hashes(output: Path) -> dict[str, Any]:
    excluded = {"artifacts/manifest.json", "artifacts/hashes.json"}
    files = []
    for path in sorted(output.rglob("*")):
        relative = path.relative_to(output).as_posix()
        if path.is_file() and relative not in excluded and "__pycache__" not in path.parts:
            files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_path(path)})
    manifest = {"experiment": EXPERIMENT, "version": VERSION, "files": files, "self_hash_exclusion": sorted(excluded)}
    _dump_json(output / "artifacts" / "manifest.json", manifest)
    artifact_hashes = {item["path"]: item["sha256"] for item in files}
    artifact_hashes["artifacts/manifest.json"] = sha256_path(output / "artifacts" / "manifest.json")
    hashes = {
        "algorithm": "SHA-256",
        "code_sha256": sha256_path(Path(__file__)),
        "prereg_sha256": sha256_path(_protocol("preregistration_v0.4.5.json")),
        "artifact_hashes": artifact_hashes,
        "self_hash_exclusion": "artifacts/hashes.json",
    }
    _dump_json(output / "artifacts" / "hashes.json", hashes)
    return hashes


def finalize(output: Path) -> dict[str, Any]:
    audit = _json_load(output / "artifacts" / "audit.json")
    validation = _json_load(output / "artifacts" / "independent_validation.json")
    if audit.get("status") != "PASS" or validation.get("status") != "PASS":
        raise NumericalInvalidity("cannot finalize a failed audit or independent validation")
    report = render_report(output)
    hashes = build_manifest_and_hashes(output)
    return {"status": "PASS", "report": report.as_posix(), "manifest_sha256": hashes["artifact_hashes"]["artifacts/manifest.json"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--execution-freeze-sha")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    try:
        if args.finalize:
            result = finalize(args.output)
        else:
            if args.execution_freeze_sha is None:
                parser.error("--execution-freeze-sha is required for scientific execution")
            result = run_pipeline(args.output, args.execution_freeze_sha)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ProvenanceFailure, NumericalInvalidity) as error:
        print(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
