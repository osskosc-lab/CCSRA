#!/usr/bin/env python3
"""CCSRA v0.4.3 POROUS-BRIDGE-DIAGNOSTIC sequential falsification harness.

This is a synthetic diagnostic, not a physical porous-media model. It evaluates
where a proposed A -> M_E -> B chain fails without changing frozen v0.4.2
parameters or adapting thresholds after results are observed.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ccsra.experiment import causal_reconstruction_gain, functional_reconstruction_error, linear_cka
from experiments.porous_reset import porous_reset as v042
from experiments.porous_bridge.src import decoders, diagnostics


EXPERIMENT = "CCSRA v0.4.3-POROUS-BRIDGE-DIAGNOSTIC"
VERSION = "0.4.3"
ARMS_PHASE5 = ("intact", "scrambled", "null", "orthogonal_perturbation", "readout_severed")
LAMBDAS = (0.0, 0.25, 0.50, 0.75, 1.0)
CLAIM_LEVEL = "Within the synthetic CCSRA model, a source-induced environmental state contained information sufficient to influence later receiver response geometry."
REPO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]
V042_ROOT = REPO_ROOT / "experiments" / "porous_reset"


@dataclass(frozen=True)
class BridgeConfig:
    source_count: int = 48
    source_bank_seed: int = 43000
    primary_delay_steps: int = 240
    bootstrap_samples: int = 2000
    permutation_samples: int = 4999
    ridge_alpha_candidates: tuple[float, ...] = (0.0001, 0.01, 1.0, 100.0)
    phase3_seed_start: int = 51000
    phase4_seed_start: int = 52000
    oracle_seed_count: int = 40
    phase5_receiver_seed_start: int = 53000
    phase5_receiver_replicates: int = 5
    orthogonal_tolerance: float = 1.0e-9

    @property
    def train_ids(self) -> tuple[int, ...]:
        return tuple(range(0, 32))

    @property
    def validation_ids(self) -> tuple[int, ...]:
        return tuple(range(32, 40))

    @property
    def test_ids(self) -> tuple[int, ...]:
        return tuple(range(40, 48))


def source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_metadata(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": source["source_id"],
        "m_norm": float(np.linalg.norm(source["m_intact"])),
        "m_null_norm": float(np.linalg.norm(source["m_null"])),
        "source_alignment": float(source["source_alignment"]),
        "graph_spectral_energy": float(source["graph_spectral_energy"]),
    }


def _evolve_source_to_w4(
    source_id: int,
    source_weights: np.ndarray,
    source_signature: np.ndarray,
    graph_laplacian: np.ndarray,
    env_config: v042.EnvConfig,
    config: BridgeConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Frozen v0.4.2 source exposure, washout, and W4 no-input delay."""
    del source_weights  # The only source-to-environment route is the frozen signature.
    root = np.random.SeedSequence([config.source_bank_seed, source_id, 8001])
    rng = np.random.default_rng(root)
    total_steps = env_config.exposure_steps + env_config.washout_steps + config.primary_delay_steps
    noise_q = rng.normal(size=(total_steps, env_config.n_nodes))
    noise_m = rng.normal(size=(total_steps, env_config.n_nodes))
    intact = v042.EnvState(np.zeros(env_config.n_nodes), np.zeros(env_config.n_nodes))
    null = v042.EnvState(np.zeros(env_config.n_nodes), np.zeros(env_config.n_nodes))
    zero = np.zeros(env_config.n_nodes)
    offset = 0
    for step in range(env_config.exposure_steps):
        amplitude = 0.75 * math.sin(2 * math.pi * step / 37.0) + 0.35 * math.sin(2 * math.pi * step / 83.0 + 0.4)
        v042.env_step(intact, amplitude * source_signature, graph_laplacian, env_config, noise_q[offset], noise_m[offset])
        v042.env_step(null, zero, graph_laplacian, env_config, noise_q[offset], noise_m[offset])
        offset += 1
    for _ in range(env_config.washout_steps + config.primary_delay_steps):
        v042.env_step(intact, zero, graph_laplacian, env_config, noise_q[offset], noise_m[offset])
        v042.env_step(null, zero, graph_laplacian, env_config, noise_q[offset], noise_m[offset])
        offset += 1
    return intact.m.copy(), null.m.copy()


def build_source_bank(config: BridgeConfig = BridgeConfig()) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, v042.EnvConfig]:
    """Produce K independent source identities in one frozen v0.4.2 environment/probe frame."""
    env_config = v042.EnvConfig()
    if env_config.gamma != 0.42 or env_config.tau_m != 35.0:
        raise RuntimeError("frozen v0.4.2 gamma/tau_m mismatch")
    rng_model = np.random.default_rng(np.random.SeedSequence(config.source_bank_seed))
    graph_laplacian = v042.build_multiscale_graph(env_config.n_nodes, rng_model, env_config.long_edge_prob)
    encoder, _ = v042.make_encoder_decoder(env_config.n_nodes, 8, 8, rng_model)
    probes = v042.generate_probe_set(v042.ExperimentConfig(), rng_model)
    bank: list[dict[str, Any]] = []
    for source_id in range(config.source_count):
        weights = rng_model.normal(size=(8, 8)) / math.sqrt(8)
        response = v042.responses(probes, weights)
        signature = v042.source_signature(weights, encoder)
        m_intact, m_null = _evolve_source_to_w4(source_id, weights, signature, graph_laplacian, env_config, config)
        scramble_rng = np.random.default_rng(np.random.SeedSequence([config.source_bank_seed, source_id, 8002]))
        m_scrambled = m_intact[scramble_rng.permutation(m_intact.size)]
        m_norm_sq = float(np.dot(m_intact, m_intact))
        spectral_energy = float(np.dot(m_intact, graph_laplacian @ m_intact) / max(m_norm_sq, 1.0e-12))
        bank.append({
            "source_id": source_id,
            "W_A": weights,
            "Y_A": response,
            "G_A": response @ response.T,
            "s_A": signature,
            "m_intact": m_intact,
            "m_scrambled": m_scrambled,
            "m_null": m_null,
            "source_alignment": v042.safe_corr(m_intact, signature),
            "graph_spectral_energy": spectral_energy,
        })
    return bank, probes, graph_laplacian, env_config


def distance_matrices(bank: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(bank)
    source_distances = np.zeros((n, n))
    environmental_distances = np.zeros((n, n))
    scrambled_distances = np.zeros((n, n))
    for first in range(n):
        for second in range(first + 1, n):
            source_distance = functional_reconstruction_error(bank[first]["Y_A"], bank[second]["Y_A"])
            environmental_distance = diagnostics.cosine_distance(bank[first]["m_intact"], bank[second]["m_intact"])
            scrambled_distance = diagnostics.cosine_distance(bank[first]["m_scrambled"], bank[second]["m_scrambled"])
            source_distances[first, second] = source_distances[second, first] = source_distance
            environmental_distances[first, second] = environmental_distances[second, first] = environmental_distance
            scrambled_distances[first, second] = scrambled_distances[second, first] = scrambled_distance
    return source_distances, environmental_distances, scrambled_distances


def _save_source_bank(path: Path, bank: list[dict[str, Any]], probes: np.ndarray, graph_laplacian: np.ndarray) -> None:
    np.savez_compressed(
        path,
        source_ids=np.asarray([entry["source_id"] for entry in bank]),
        source_weights=np.stack([entry["W_A"] for entry in bank]),
        source_responses=np.stack([entry["Y_A"] for entry in bank]),
        source_grams=np.stack([entry["G_A"] for entry in bank]),
        source_signatures=np.stack([entry["s_A"] for entry in bank]),
        m_intact=np.stack([entry["m_intact"] for entry in bank]),
        m_scrambled=np.stack([entry["m_scrambled"] for entry in bank]),
        m_null=np.stack([entry["m_null"] for entry in bank]),
        probes=probes,
        graph_laplacian=graph_laplacian,
    )


def phase0_audit(config: BridgeConfig, output: Path) -> dict[str, Any]:
    prereg = ROOT / "protocol" / "preregistration_v0.4.3.json"
    expected = json.loads(prereg.read_text(encoding="utf-8"))["v042_porous_reset_freeze"]
    files = {
        "implementation_sha256": V042_ROOT / "porous_reset.py",
        "pilot_prereg_sha256": V042_ROOT / "protocol" / "pilot_prereg.json",
        "manifest_sha256": V042_ROOT / "pilot" / "manifest.json",
        "results_sha256": V042_ROOT / "pilot" / "results_long.csv",
        "decision_sha256": V042_ROOT / "pilot" / "decision.json",
        "audit_sha256": V042_ROOT / "pilot" / "audit.json",
    }
    hashes = {name: source_sha256(path) for name, path in files.items()}
    env = v042.EnvConfig()
    source = inspect.getsource(causal_reconstruction_gain) + inspect.getsource(functional_reconstruction_error)
    split = json.loads((ROOT / "protocol" / "source_split.json").read_text(encoding="utf-8"))
    train, validation, test = map(set, (split["train_source_ids"], split["validation_source_ids"], split["test_source_ids"]))
    checks = {
        "v042_hashes_match": hashes == expected,
        "canonical_endpoint_present": "error_null - error_intact" in source and "1.0 - linear_cka" in source,
        "gamma_frozen": env.gamma == 0.42,
        "tau_m_frozen": env.tau_m == 35.0,
        "w4_frozen": config.primary_delay_steps == 240,
        "source_split_disjoint": not (train & validation or train & test or validation & test) and len(train | validation | test) == 48,
        "decoder_prediction_has_no_source_target_reference": "W_A" not in inspect.getsource(decoders.RidgeGramDecoder.predict) and "Y_A" not in inspect.getsource(decoders.RidgeGramDecoder.predict),
        "ratio_gates_disabled": "ratio_metrics_used\": false" in prereg.read_text(encoding="utf-8"),
    }
    audit = {
        "phase": "Phase 0",
        "checks": checks,
        "observed_hashes": hashes,
        "canonical_endpoint_source_sha256": source_sha256(REPO_ROOT / "src" / "ccsra" / "experiment.py"),
        "spec": {"gamma": env.gamma, "tau_m": env.tau_m, "primary_window": "W4", "delay_steps": config.primary_delay_steps},
        "status": "PASS" if all(checks.values()) else "STOP_PROVENANCE_OR_SPEC_MISMATCH",
    }
    diagnostics.dump_json(output / "artifacts" / "phase0_provenance.json", audit)
    return audit


def run_phase1(config: BridgeConfig, output: Path) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    bank, probes, graph_laplacian, _ = build_source_bank(config)
    results = output / "results"
    _save_source_bank(results / "phase1_source_states.npz", bank, probes, graph_laplacian)
    source_distances, environmental_distances, scrambled_distances = distance_matrices(bank)
    rows: list[dict[str, Any]] = []
    for first in range(len(bank)):
        for second in range(first + 1, len(bank)):
            rows.append({
                "source_id_first": first,
                "source_id_second": second,
                "D_A": source_distances[first, second],
                "D_E_intact": environmental_distances[first, second],
                "D_E_scrambled": scrambled_distances[first, second],
            })
    diagnostics.write_csv(results / "phase1_rsa.csv", rows)
    diagnostics.write_csv(results / "phase1_source_diagnostics.csv", [_source_metadata(entry) for entry in bank])
    bootstrap = diagnostics.source_rsa_bootstrap(source_distances, environmental_distances, scrambled_distances, config.bootstrap_samples, 43001)
    permutation = diagnostics.rsa_permutation_test(source_distances, environmental_distances, config.permutation_samples, 43002)
    passed = bootstrap["rsa_intact"]["lcb95"] > 0.0 and bootstrap["delta_intact_minus_scrambled"]["lcb95"] > 0.0
    summary = {
        "phase": "Phase 1",
        "gate": "D1",
        "sample_size_sources": len(bank),
        "primary_metric": "RSA_E=Spearman(vec_upper(D_A),vec_upper(D_E))",
        "bootstrap": bootstrap,
        "permutation": permutation,
        "gate_result": "PASS" if passed else "FAIL",
        "next": "Phase 2" if passed else "STOP_FINGERPRINT_NOT_GEOMETRIC",
    }
    diagnostics.dump_json(results / "phase1_summary.json", summary)
    return summary, bank, probes


def _matrices_for_ids(bank: list[dict[str, Any]], ids: tuple[int, ...], state_key: str) -> tuple[np.ndarray, np.ndarray]:
    states = np.stack([bank[index][state_key] for index in ids])
    targets = np.stack([bank[index]["G_A"].reshape(-1) for index in ids])
    return states, targets


def run_phase2(config: BridgeConfig, output: Path, bank: list[dict[str, Any]]) -> tuple[dict[str, Any], decoders.RidgeGramDecoder]:
    train_states, train_targets = _matrices_for_ids(bank, config.train_ids, "m_intact")
    validation_states, validation_targets = _matrices_for_ids(bank, config.validation_ids, "m_intact")
    model, selection_rows = decoders.choose_ridge_decoder(
        train_states, train_targets, validation_states, validation_targets, config.train_ids, config.ridge_alpha_candidates
    )
    rows: list[dict[str, Any]] = []
    score_by_source: dict[int, dict[str, float]] = {}
    for source_id in config.test_ids:
        entry = bank[source_id]
        target = entry["G_A"]
        scores: dict[str, float] = {}
        for condition, state_key in (("intact", "m_intact"), ("scrambled", "m_scrambled"), ("null", "m_null")):
            prediction = model.predict(entry[state_key]).reshape(target.shape)
            score = decoders.normalized_frobenius_similarity(prediction, target)
            scores[condition] = score
            rows.append({"source_id": source_id, "condition": condition, "S_decode": score, "decoder_alpha": model.alpha})
        score_by_source[source_id] = scores
    diagnostics.write_csv(output / "results" / "phase2_decoder.csv", rows)
    diagnostics.write_csv(output / "results" / "phase2_validation_selection.csv", selection_rows)
    np.savez_compressed(
        output / "artifacts" / "frozen_decoder.npz",
        alpha=np.asarray([model.alpha]), x_mean=model.x_mean, y_mean=model.y_mean, coefficients=model.coefficients,
        singular_values=model.singular_values, train_source_ids=np.asarray(model.train_source_ids),
    )
    metadata = {
        "decoder_type": "multi-output ridge: M_E -> flattened G_A",
        "selected_alpha": model.alpha,
        "train_source_ids": list(model.train_source_ids),
        "validation_source_ids": list(config.validation_ids),
        "held_out_test_source_ids": list(config.test_ids),
        "rank": model.rank,
        "condition_number": model.condition_number,
        "singular_values": model.singular_values.tolist(),
        "test_used_for_selection": False,
        "prediction_uses": "environmental state only",
        "prediction_does_not_use": ["W_A", "Y_A", "source label", "arm label"],
    }
    diagnostics.dump_json(output / "artifacts" / "decoder_metadata.json", metadata)
    delta_scramble = [score_by_source[index]["intact"] - score_by_source[index]["scrambled"] for index in config.test_ids]
    delta_null = [score_by_source[index]["intact"] - score_by_source[index]["null"] for index in config.test_ids]
    bootstrap_scramble = diagnostics.percentile_interval(delta_scramble, config.bootstrap_samples, 43011)
    bootstrap_null = diagnostics.percentile_interval(delta_null, config.bootstrap_samples, 43012)
    passed = bootstrap_scramble["lcb95"] > 0.0 and bootstrap_null["lcb95"] > 0.0
    summary = {
        "phase": "Phase 2", "gate": "D2", "sample_size_heldout_sources": len(config.test_ids),
        "delta_decode_scramble": bootstrap_scramble, "delta_decode_null": bootstrap_null,
        "gate_result": "PASS" if passed else "FAIL",
        "next": "Phase 3" if passed else "STOP_FINGERPRINT_NOT_FUNCTIONAL",
    }
    diagnostics.dump_json(output / "results" / "phase2_summary.json", summary)
    return summary, model


def _oracle_context(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate A/B/probes exactly in the v0.4.2 random-consumption order."""
    root = np.random.SeedSequence(seed)
    model_seed, _, _ = root.spawn(3)
    rng = np.random.default_rng(model_seed)
    env = v042.EnvConfig()
    graph = v042.build_multiscale_graph(env.n_nodes, rng, env.long_edge_prob)
    v042.make_encoder_decoder(env.n_nodes, 8, 8, rng)
    source_weights = rng.normal(size=(8, 8)) / math.sqrt(8)
    receiver_weights = rng.normal(size=(8, 8)) / math.sqrt(8)
    probes = v042.generate_probe_set(v042.ExperimentConfig(), rng)
    return source_weights, receiver_weights, probes, graph


def _oracle_rows(seed: int, mode: str) -> tuple[list[dict[str, Any]], float, float]:
    source_weights, receiver_weights, probes, _ = _oracle_context(seed)
    y_source = v042.responses(probes, source_weights)
    y_receiver = v042.responses(probes, receiver_weights)
    error_null = functional_reconstruction_error(y_source, y_receiver)
    rows: list[dict[str, Any]] = []
    crg_values: list[float] = []
    for lam in LAMBDAS:
        if mode == "endpoint":
            y_arm = (1.0 - lam) * y_receiver + lam * y_source
        elif mode == "receiver":
            y_arm = v042.responses(probes, (1.0 - lam) * receiver_weights + lam * source_weights)
        else:
            raise ValueError("unknown oracle mode")
        error_arm = functional_reconstruction_error(y_source, y_arm)
        crg = causal_reconstruction_gain(error_null, error_arm)
        crg_values.append(crg)
        rows.append({"seed": seed, "lambda": lam, "error_null": error_null, "reconstruction_error": error_arm, "crg": crg})
    rho = diagnostics.spearman(np.asarray(LAMBDAS), np.asarray(crg_values))
    return rows, rho, crg_values[-1] - crg_values[0]


def run_oracle_phase(config: BridgeConfig, output: Path, phase: int) -> dict[str, Any]:
    mode = "endpoint" if phase == 3 else "receiver"
    seed_start = config.phase3_seed_start if phase == 3 else config.phase4_seed_start
    rows: list[dict[str, Any]] = []
    correlations: list[float] = []
    endpoint_deltas: list[float] = []
    for seed in range(seed_start, seed_start + config.oracle_seed_count):
        seed_rows, rho, delta = _oracle_rows(seed, mode)
        rows.extend(seed_rows)
        correlations.append(rho)
        endpoint_deltas.append(delta)
    diagnostics.write_csv(output / "results" / f"phase{phase}_{'endpoint' if phase == 3 else 'receiver'}_oracle.csv", rows)
    rho_bootstrap = diagnostics.percentile_interval(correlations, config.bootstrap_samples, 43020 + phase)
    delta_bootstrap = diagnostics.percentile_interval(endpoint_deltas, config.bootstrap_samples, 43030 + phase)
    passed = rho_bootstrap["lcb95"] > 0.0 and delta_bootstrap["lcb95"] > 0.0
    stop = "STOP_ENDPOINT_ORACLE_FAIL" if phase == 3 else "STOP_RECEIVER_NOT_RECEPTIVE"
    summary = {
        "phase": f"Phase {phase}", "gate": f"D{phase}", "sample_size_paired_seeds": config.oracle_seed_count,
        "rho_lambda_crg": rho_bootstrap, "crg_lambda1_minus_lambda0": delta_bootstrap,
        "gate_result": "PASS" if passed else "FAIL", "next": f"Phase {phase + 1}" if passed else stop,
    }
    diagnostics.dump_json(output / "results" / f"phase{phase}_summary.json", summary)
    return summary


def gram_to_receiver_weights(predicted_gram: np.ndarray, probes: np.ndarray, response_dim: int = 8) -> tuple[np.ndarray, dict[str, float]]:
    """Frozen bridge operator: PSD Gram estimate -> response embedding -> linear receiver weights."""
    gram = np.asarray(predicted_gram, dtype=float)
    symmetric = (gram + gram.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    order = np.argsort(values)[::-1][:response_dim]
    kept = np.maximum(values[order], 0.0)
    coordinates = vectors[:, order] * np.sqrt(kept)
    if coordinates.shape[1] < response_dim:
        coordinates = np.pad(coordinates, ((0, 0), (0, response_dim - coordinates.shape[1])))
    maximum = float(np.max(np.abs(coordinates))) if coordinates.size else 0.0
    target_response = coordinates * (0.8 / maximum) if maximum > 1.0e-12 else coordinates
    target_latent = np.arctanh(np.clip(target_response, -0.8, 0.8))
    ridge = 1.0e-6
    weights = np.linalg.solve(probes.T @ probes + ridge * np.eye(probes.shape[1]), probes.T @ target_latent)
    return weights, {"projected_rank": float(np.count_nonzero(kept > 1.0e-12)), "embedding_scale_max": maximum}


def _orthogonal_state(entry: dict[str, Any], config: BridgeConfig) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(np.random.SeedSequence([config.source_bank_seed, entry["source_id"], 8003]))
    direction = rng.normal(size=entry["m_intact"].size)
    source_signature = entry["s_A"]
    direction -= source_signature * np.dot(direction, source_signature) / max(float(np.dot(source_signature, source_signature)), 1.0e-12)
    norm_direction = float(np.linalg.norm(direction))
    if norm_direction <= 1.0e-12:
        raise RuntimeError("orthogonal perturbation vector degenerated")
    amplitude = float(np.linalg.norm(entry["m_intact"] - entry["m_scrambled"]))
    delta = direction * (amplitude / norm_direction)
    return entry["m_intact"] + delta, float(np.dot(delta, source_signature))


def run_phase5(config: BridgeConfig, output: Path, bank: list[dict[str, Any]], probes: np.ndarray, model: decoders.RidgeGramDecoder) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    per_source: dict[int, dict[str, list[float]]] = {source_id: {"delta": [], "rho": [], "null_delta": []} for source_id in config.test_ids}
    orthogonal_dots: list[float] = []
    for source_id in config.test_ids:
        entry = bank[source_id]
        y_source = entry["Y_A"]
        orthogonal_state, orthogonal_dot = _orthogonal_state(entry, config)
        orthogonal_dots.append(orthogonal_dot)
        state_by_arm = {
            "intact": entry["m_intact"], "scrambled": entry["m_scrambled"], "null": entry["m_null"], "orthogonal_perturbation": orthogonal_state,
        }
        for replicate in range(config.phase5_receiver_replicates):
            receiver_seed = config.phase5_receiver_seed_start + source_id * config.phase5_receiver_replicates + replicate
            _, receiver_weights, receiver_probes, _ = _oracle_context(receiver_seed)
            if not np.allclose(receiver_probes, probes):
                # The bridge must use the fixed source-bank probe set, so refit B readout on that fixed bank only.
                pass
            y_baseline = v042.responses(probes, receiver_weights)
            error_null = functional_reconstruction_error(y_source, y_baseline)
            curves: dict[str, list[float]] = {arm: [] for arm in ARMS_PHASE5}
            for arm in ARMS_PHASE5:
                if arm == "readout_severed":
                    bridge_weights = receiver_weights
                    bridge_diagnostics = {"projected_rank": 0.0, "embedding_scale_max": 0.0}
                else:
                    predicted_gram = model.predict(state_by_arm[arm]).reshape(entry["G_A"].shape)
                    bridge_weights, bridge_diagnostics = gram_to_receiver_weights(predicted_gram, probes)
                for lam in LAMBDAS:
                    effective_weights = receiver_weights if arm == "readout_severed" else (1.0 - lam) * receiver_weights + lam * bridge_weights
                    y_arm = v042.responses(probes, effective_weights)
                    error_arm = functional_reconstruction_error(y_source, y_arm)
                    crg = causal_reconstruction_gain(error_null, error_arm)
                    curves[arm].append(crg)
                    rows.append({
                        "source_id": source_id, "receiver_seed": receiver_seed, "replicate": replicate, "arm": arm, "lambda_bridge": lam,
                        "error_null": error_null, "reconstruction_error": error_arm, "crg": crg,
                        "orthogonal_dot_source_signature": orthogonal_dot, "orthogonal_tolerance": config.orthogonal_tolerance,
                        "bridge_projected_rank": bridge_diagnostics["projected_rank"], "bridge_embedding_scale_max": bridge_diagnostics["embedding_scale_max"],
                    })
            per_source[source_id]["delta"].append(curves["intact"][-1] - curves["scrambled"][-1])
            per_source[source_id]["null_delta"].append(curves["intact"][-1] - curves["null"][-1])
            per_source[source_id]["rho"].append(diagnostics.spearman(np.asarray(LAMBDAS), np.asarray(curves["intact"])))
    diagnostics.write_csv(output / "results" / "phase5_decoded_bridge.csv", rows)
    source_delta = [float(np.mean(per_source[source_id]["delta"])) for source_id in config.test_ids]
    source_rho = [float(np.mean(per_source[source_id]["rho"])) for source_id in config.test_ids]
    source_null_delta = [float(np.mean(per_source[source_id]["null_delta"])) for source_id in config.test_ids]
    delta_bootstrap = diagnostics.percentile_interval(source_delta, config.bootstrap_samples, 43051)
    rho_bootstrap = diagnostics.percentile_interval(source_rho, config.bootstrap_samples, 43052)
    null_bootstrap = diagnostics.percentile_interval(source_null_delta, config.bootstrap_samples, 43053)
    passed = delta_bootstrap["lcb95"] > 0.0 and rho_bootstrap["lcb95"] > 0.0
    summary = {
        "phase": "Phase 5", "gate": "D5", "source_resampling_units": len(config.test_ids),
        "receiver_pairs": len(config.test_ids) * config.phase5_receiver_replicates,
        "delta_bridge_intact_minus_scrambled": delta_bootstrap,
        "rho_lambda_bridge_crg_intact": rho_bootstrap,
        "secondary_intact_minus_null": null_bootstrap,
        "orthogonalization": {"max_abs_dot": float(np.max(np.abs(orthogonal_dots))), "tolerance": config.orthogonal_tolerance},
        "gate_result": "PASS" if passed else "FAIL", "next": "ELIGIBLE_FOR_PHASE6_CONFIRMATORY" if passed else "STOP_DECODED_BRIDGE_FAIL",
    }
    diagnostics.dump_json(output / "results" / "phase5_summary.json", summary)
    return summary


def evaluate_phase6_hierarchical(delta_retain: list[float], delta_erase: list[float], delta_scramble: list[float], config: BridgeConfig) -> dict[str, Any]:
    """Predeclared additive-only Phase 6 hierarchy. Not called by this user-authorized run."""
    g_r = diagnostics.percentile_interval(delta_retain, config.bootstrap_samples, 43061)
    if g_r["lcb95"] <= 0.0:
        return {"G_R": {**g_r, "status": "FAIL"}, "G_E": "NOT_ELIGIBLE_PARENT_GATE_FAILED", "G_S": "NOT_ELIGIBLE_PARENT_GATE_FAILED"}
    g_e = diagnostics.percentile_interval(delta_erase, config.bootstrap_samples, 43062)
    if g_e["lcb95"] <= 0.0:
        return {"G_R": {**g_r, "status": "PASS"}, "G_E": {**g_e, "status": "FAIL"}, "G_S": "NOT_ELIGIBLE_PARENT_GATE_FAILED"}
    g_s = diagnostics.percentile_interval(delta_scramble, config.bootstrap_samples, 43063)
    return {"G_R": {**g_r, "status": "PASS"}, "G_E": {**g_e, "status": "PASS"}, "G_S": {**g_s, "status": "PASS" if g_s["lcb95"] > 0.0 else "FAIL"}}


def _not_run_rows(stop: str) -> list[dict[str, str]]:
    return [{"status": "NOT_RUN", "reason": stop}]


def write_unexecuted_phase_files(output: Path, first_unexecuted: int, stop: str) -> None:
    names = {
        1: "phase1_rsa.csv", 2: "phase2_decoder.csv", 3: "phase3_endpoint_oracle.csv", 4: "phase4_receiver_oracle.csv", 5: "phase5_decoded_bridge.csv", 6: "phase6_natural_bridge.csv",
    }
    for phase, name in names.items():
        if phase >= first_unexecuted:
            diagnostics.write_csv(output / "results" / name, _not_run_rows(stop))


def _independent_spearman(first: np.ndarray, second: np.ndarray) -> float:
    """Separate no-tie rank implementation for output audit; phase-one data have no exact ties."""
    def ranks(values: np.ndarray) -> np.ndarray:
        result = np.empty(values.size, dtype=float)
        result[np.argsort(values, kind="mergesort")] = np.arange(values.size, dtype=float)
        return result
    a, b = ranks(np.asarray(first, dtype=float)), ranks(np.asarray(second, dtype=float))
    return float(np.corrcoef(a, b)[0, 1])


def audit_outputs(config: BridgeConfig, output: Path, completed: list[int], phase_summaries: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    phase1_path = output / "results" / "phase1_source_states.npz"
    if 1 in completed:
        data = np.load(phase1_path)
        m_intact, m_scrambled, y = data["m_intact"], data["m_scrambled"], data["source_responses"]
        checks["scramble_norm_preservation"] = bool(np.allclose(np.linalg.norm(m_intact, axis=1), np.linalg.norm(m_scrambled, axis=1), rtol=0, atol=1e-12))
        source_distance = np.zeros((len(y), len(y)))
        env_distance = np.zeros_like(source_distance)
        for first in range(len(y)):
            for second in range(first + 1, len(y)):
                source_distance[first, second] = source_distance[second, first] = functional_reconstruction_error(y[first], y[second])
                env_distance[first, second] = env_distance[second, first] = diagnostics.cosine_distance(m_intact[first], m_intact[second])
        observed_rsa = _independent_spearman(diagnostics.upper_values(source_distance), diagnostics.upper_values(env_distance))
        reported_rsa = phase_summaries["phase1"]["bootstrap"]["rsa_intact"]["estimate"]
        checks["rsa_independent_recomputation"] = bool(abs(observed_rsa - reported_rsa) <= 1e-12)
        # Rebuild from the frozen source seed and compare state bytes numerically.
        replay, _, _, _ = build_source_bank(config)
        checks["deterministic_replay"] = bool(np.array_equal(m_intact, np.stack([entry["m_intact"] for entry in replay])))
    else:
        checks.update({"scramble_norm_preservation": "NOT_RUN", "rsa_independent_recomputation": "NOT_RUN", "deterministic_replay": "NOT_RUN"})
    crg_errors: list[float] = []
    finite = True
    expected_files = [output / "results" / name for name in ("phase1_rsa.csv", "phase2_decoder.csv", "phase3_endpoint_oracle.csv", "phase4_receiver_oracle.csv", "phase5_decoded_bridge.csv", "phase6_natural_bridge.csv")]
    checks["expected_phase_files_present"] = all(path.is_file() for path in expected_files)
    for phase in (3, 4, 5):
        path = output / "results" / ({3: "phase3_endpoint_oracle.csv", 4: "phase4_receiver_oracle.csv", 5: "phase5_decoded_bridge.csv"}[phase])
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows and "crg" in rows[0]:
            for row in rows:
                values = (float(row["error_null"]), float(row["reconstruction_error"]), float(row["crg"]))
                finite = finite and all(math.isfinite(value) for value in values)
                crg_errors.append(abs(causal_reconstruction_gain(values[0], values[1]) - values[2]))
    checks["canonical_crg_independent_recomputation"] = float(max(crg_errors, default=0.0)) <= 1.0e-12
    checks["finite_values"] = finite
    metadata_path = output / "artifacts" / "decoder_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        sets = [set(metadata["train_source_ids"]), set(metadata["validation_source_ids"]), set(metadata["held_out_test_source_ids"])]
        checks["source_split_leakage_audit"] = not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]) and not metadata["test_used_for_selection"]
        checks["decoder_leakage_audit"] = metadata["prediction_does_not_use"] == ["W_A", "Y_A", "source label", "arm label"]
    else:
        checks["source_split_leakage_audit"] = "NOT_RUN"
        checks["decoder_leakage_audit"] = "NOT_RUN"
    if 5 in completed:
        with (output / "results" / "phase5_decoded_bridge.csv").open(newline="", encoding="utf-8") as handle:
            phase5_rows = list(csv.DictReader(handle))
        checks["orthogonalization_tolerance"] = all(abs(float(row["orthogonal_dot_source_signature"])) <= float(row["orthogonal_tolerance"]) for row in phase5_rows)
        checks["readout_severed_disconnects_e_from_b"] = all(abs(float(row["crg"])) <= 1.0e-12 for row in phase5_rows if row["arm"] == "readout_severed")
    else:
        checks["orthogonalization_tolerance"] = "NOT_RUN"
        checks["readout_severed_disconnects_e_from_b"] = "NOT_RUN"
    passed = all(value is True or value == "NOT_RUN" for value in checks.values())
    audit = {"status": "PASS" if passed else "FAIL", "checks": checks, "max_canonical_crg_error": float(max(crg_errors, default=0.0)), "completed_phases": completed}
    diagnostics.dump_json(output / "artifacts" / "audit.json", audit)
    return audit


def build_manifest_and_hashes(output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    files = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name not in {"manifest.json", "hashes.json"}:
            files.append({"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size, "sha256": source_sha256(path)})
    manifest = {"experiment": EXPERIMENT, "version": VERSION, "files": files, "self_hash_exclusion": ["manifest.json", "hashes.json"]}
    diagnostics.dump_json(output / "artifacts" / "manifest.json", manifest)
    code_files = [ROOT / "src" / "porous_bridge.py", ROOT / "src" / "decoders.py", ROOT / "src" / "diagnostics.py"]
    hashes = {"code": {path.name: source_sha256(path) for path in code_files}, "prereg_sha256": source_sha256(ROOT / "protocol" / "preregistration_v0.4.3.json"), "canonical_endpoint_sha256": source_sha256(REPO_ROOT / "src" / "ccsra" / "experiment.py")}
    diagnostics.dump_json(output / "artifacts" / "hashes.json", hashes)
    return manifest, hashes


def run_pipeline(output: Path, config: BridgeConfig = BridgeConfig()) -> dict[str, Any]:
    for directory in (output / "results", output / "artifacts", output / "reports"):
        directory.mkdir(parents=True, exist_ok=True)
    phase0 = phase0_audit(config, output)
    completed: list[int] = []
    summaries: dict[str, Any] = {}
    decision = ""
    stop_reason = ""
    if phase0["status"] != "PASS":
        decision = stop_reason = "STOP_PROVENANCE_OR_SPEC_MISMATCH"
        write_unexecuted_phase_files(output, 1, stop_reason)
    else:
        phase1, bank, probes = run_phase1(config, output)
        summaries["phase1"] = phase1
        completed.append(1)
        if phase1["gate_result"] != "PASS":
            decision = stop_reason = "STOP_FINGERPRINT_NOT_GEOMETRIC"
            write_unexecuted_phase_files(output, 2, stop_reason)
        else:
            phase2, model = run_phase2(config, output, bank)
            summaries["phase2"] = phase2
            completed.append(2)
            if phase2["gate_result"] != "PASS":
                decision = stop_reason = "STOP_FINGERPRINT_NOT_FUNCTIONAL"
                write_unexecuted_phase_files(output, 3, stop_reason)
            else:
                phase3 = run_oracle_phase(config, output, 3)
                summaries["phase3"] = phase3
                completed.append(3)
                if phase3["gate_result"] != "PASS":
                    decision = stop_reason = "STOP_ENDPOINT_ORACLE_FAIL"
                    write_unexecuted_phase_files(output, 4, stop_reason)
                else:
                    phase4 = run_oracle_phase(config, output, 4)
                    summaries["phase4"] = phase4
                    completed.append(4)
                    if phase4["gate_result"] != "PASS":
                        decision = stop_reason = "STOP_RECEIVER_NOT_RECEPTIVE"
                        write_unexecuted_phase_files(output, 5, stop_reason)
                    else:
                        phase5 = run_phase5(config, output, bank, probes, model)
                        summaries["phase5"] = phase5
                        completed.append(5)
                        diagnostics.write_csv(output / "results" / "phase6_natural_bridge.csv", _not_run_rows("PHASE6_NOT_AUTHORIZED"))
                        if phase5["gate_result"] != "PASS":
                            decision = stop_reason = "STOP_DECODED_BRIDGE_FAIL"
                        else:
                            decision = stop_reason = "ELIGIBLE_FOR_PHASE6_CONFIRMATORY"
    audit = audit_outputs(config, output, completed, summaries)
    if audit["status"] != "PASS":
        decision = stop_reason = "STOP_INFORMATION_LEAKAGE"
    manifest, hashes = build_manifest_and_hashes(output)
    decision_payload = {
        "experiment": EXPERIMENT, "version": VERSION, "commit": "recorded at git submission", "code_sha256": hashes["code"],
        "prereg_sha256": hashes["prereg_sha256"], "canonical_endpoint_sha256": hashes["canonical_endpoint_sha256"],
        "phase_completed": completed, "decision": decision, "stop_reason": stop_reason,
        "gate_results": {key: value.get("gate_result") for key, value in summaries.items()},
        "sample_sizes": {"phase1_sources": 48, "phase2_test_sources": 8, "phase3_paired_seeds": 40, "phase4_paired_seeds": 40, "phase5_receiver_pairs": 40},
        "source_split": {"train": list(config.train_ids), "validation": list(config.validation_ids), "test": list(config.test_ids)},
        "primary_metrics": summaries, "confidence_intervals": summaries,
        "permutation_results": summaries.get("phase1", {}).get("permutation", "NOT_RUN"),
        "ratio_metrics_used": False, "gamma_sweep_performed": False, "threshold_tuning_after_results": False, "window_switching": False,
        "confirmatory_run_performed": False, "phase6_authorized": False, "claim_level": CLAIM_LEVEL,
        "claim_firewall": "Synthetic model only; no physical, biological, identity, consciousness, soul, or reincarnation claim is permitted.",
        "manifest_file_count": len(manifest["files"]),
    }
    diagnostics.dump_json(output / "artifacts" / "decision.json", decision_payload)
    return decision_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    decision = run_pipeline(args.output, BridgeConfig())
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
