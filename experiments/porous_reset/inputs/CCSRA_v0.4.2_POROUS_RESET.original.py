#!/usr/bin/env python3
"""
CCSRA v0.4.2-POROUS-RESET
Synthetic falsification harness for environment-mediated history effects.

IMPORTANT
---------
This is an abstract dynamical-system simulator, not a physical porous-media solver
and not evidence for biological memory, consciousness transfer, or reincarnation.

The default CRG implementation is a SURROGATE response-geometry score:
correlation between pairwise-distance geometries of source A and receiver B.
If CCSRA already has a frozen CRG definition, replace `crg_score()` ONLY before
confirmatory freeze and record the resulting code/config hashes.

Primary causal question
-----------------------
Does disrupting the slow internal environmental state M_E reduce later A-like
response geometry in B, while sham intervention does not?

Causal skeleton:
    A -> M_E -> B

Arms:
    null, retain, sham, erase, scramble, pulse_control, direct_leak

Primary endpoint:
    CRG at W4 (longest preregistered delay)

Design notes:
- fast environmental state q and slow history state m are separated
- gamma controls fast damping; tau_m controls slow forgetting
- paired/common-random-number seeds are used across arms
- all arms receive equal post-exposure elapsed time
- scramble preserves ||m|| and its value distribution, but destroys spatial layout
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


ARMS = (
    "null",
    "retain",
    "sham",
    "erase",
    "scramble",
    "pulse_control",
    "direct_leak",
)


@dataclass(frozen=True)
class EnvConfig:
    n_nodes: int = 128
    gamma: float = 0.42          # fast damping / resistance candidate
    tau_m: float = 35.0          # slow history decay; DO NOT conflate with gamma
    diff_q: float = 0.10
    diff_m: float = 0.015
    eta_memory: float = 0.30
    m_to_q: float = 0.08
    dt: float = 0.05
    noise_q: float = 0.015
    noise_m: float = 0.003
    exposure_steps: int = 240
    washout_steps: int = 160
    reset_strength: float = 0.90
    pulse_strength: float = 0.90
    long_edge_prob: float = 0.035


@dataclass(frozen=True)
class ExperimentConfig:
    input_dim: int = 8
    response_dim: int = 8
    n_probes: int = 24
    n_seeds: int = 40
    window_delays: Tuple[int, int, int, int] = (10, 50, 120, 240)
    coupling_to_B: float = 0.55
    bootstrap_B: int = 2000
    alpha: float = 0.05
    # preregistered gate candidates; calibrate in pilot, then freeze
    erase_ratio_ucb_max: float = 0.50
    scramble_ratio_ucb_max: float = 0.70
    sham_ratio_lcb_min: float = 0.80
    retain_minus_null_lcb_min: float = 0.00
    direct_leak_minus_null_ucb_max: float = 0.05


@dataclass
class EnvState:
    q: np.ndarray
    m: np.ndarray

    def copy(self) -> "EnvState":
        return EnvState(self.q.copy(), self.m.copy())


def stable_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_multiscale_graph(n: int, rng: np.random.Generator,
                           long_edge_prob: float) -> np.ndarray:
    """
    Abstract porous mesh: local ring connections + sparse longer-range links.
    Returns symmetric normalized graph Laplacian L.
    """
    A = np.zeros((n, n), dtype=float)
    # local connections at multiple scales
    for step, weight in ((1, 1.0), (2, 0.6), (4, 0.35)):
        for i in range(n):
            j = (i + step) % n
            A[i, j] = max(A[i, j], weight)
            A[j, i] = max(A[j, i], weight)

    # sparse long edges
    mask = rng.random((n, n)) < long_edge_prob
    mask = np.triu(mask, 1)
    weights = rng.uniform(0.08, 0.25, size=(n, n))
    extra = mask * weights
    A += extra + extra.T

    deg = A.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    Dm12 = np.diag(inv_sqrt)
    L = np.eye(n) - Dm12 @ A @ Dm12
    return L


def env_step(
    state: EnvState,
    drive: np.ndarray,
    L: np.ndarray,
    cfg: EnvConfig,
    noise_q: np.ndarray,
    noise_m: np.ndarray,
) -> None:
    """
    Fast flow-like state q + slow history state m.

    dq/dt = -gamma q - diff_q Lq + drive + m_to_q m + noise
    dm/dt = -m/tau_m - diff_m Lm + eta tanh(q) + noise
    """
    q, m = state.q, state.m
    dq = (
        -cfg.gamma * q
        - cfg.diff_q * (L @ q)
        + drive
        + cfg.m_to_q * m
    )
    dm = (
        -(1.0 / cfg.tau_m) * m
        - cfg.diff_m * (L @ m)
        + cfg.eta_memory * np.tanh(q)
    )
    state.q = q + cfg.dt * dq + math.sqrt(cfg.dt) * cfg.noise_q * noise_q
    state.m = m + cfg.dt * dm + math.sqrt(cfg.dt) * cfg.noise_m * noise_m


def pairwise_geometry(Y: np.ndarray) -> np.ndarray:
    """Upper-triangle Euclidean distances between probe responses."""
    diff = Y[:, None, :] - Y[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(Y.shape[0], k=1)
    return D[iu]


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size != y.size or x.size < 3:
        return np.nan
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def crg_score(source_responses: np.ndarray, receiver_responses: np.ndarray) -> float:
    """
    SURROGATE ONLY.
    Replace with the already-frozen CCSRA CRG if one exists.
    """
    return safe_corr(
        pairwise_geometry(source_responses),
        pairwise_geometry(receiver_responses),
    )


def make_encoder_decoder(
    n_nodes: int,
    input_dim: int,
    response_dim: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Frozen synthetic coupling between a source dynamical signature and E.
    This exists only to create a controlled positive mechanism A -> E -> B.
    """
    p = input_dim * response_dim
    E = rng.normal(size=(n_nodes, p)) / np.sqrt(p)
    # regularized pseudoinverse for stable decoding
    reg = 1e-3
    D = np.linalg.solve(E.T @ E + reg * np.eye(p), E.T)
    return E, D


def source_signature(W_A: np.ndarray, encoder: np.ndarray) -> np.ndarray:
    s = encoder @ W_A.reshape(-1)
    return s / max(np.linalg.norm(s), 1e-12)


def generate_probe_set(cfg: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    X = rng.normal(size=(cfg.n_probes, cfg.input_dim))
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def responses(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.tanh(X @ W)


def apply_reset(
    arm: str,
    state: EnvState,
    cfg: EnvConfig,
    rng: np.random.Generator,
) -> None:
    """
    Interventions act after source washout.

    erase:
        attenuate slow state m.
    scramble:
        permutation of m; exactly preserves values and L2 norm.
    pulse_control:
        disturb only fast state q, leaving m untouched.
        This is a control for a non-specific mechanical/flow pulse.
    retain/sham:
        no change. Timing is matched externally.
    """
    if arm in ("retain", "sham", "null", "direct_leak"):
        return
    if arm == "erase":
        state.m *= (1.0 - cfg.reset_strength)
        return
    if arm == "scramble":
        state.m = state.m[rng.permutation(state.m.size)]
        return
    if arm == "pulse_control":
        v = rng.normal(size=state.q.size)
        v /= max(np.linalg.norm(v), 1e-12)
        amp = cfg.pulse_strength * max(np.linalg.norm(state.m), 1e-12)
        state.q = state.q + amp * v
        return
    raise ValueError(f"unknown arm: {arm}")


def evolve_no_input(
    state: EnvState,
    steps: int,
    L: np.ndarray,
    cfg: EnvConfig,
    nq: np.ndarray,
    nm: np.ndarray,
    offset: int,
) -> int:
    z = np.zeros(cfg.n_nodes)
    for _ in range(steps):
        env_step(state, z, L, cfg, nq[offset], nm[offset])
        offset += 1
    return offset


def run_seed(seed: int, ecfg: EnvConfig, xcfg: ExperimentConfig) -> List[dict]:
    """
    One paired seed produces all arms with shared source, receiver, graph, probes,
    and matched stochastic streams where scientifically appropriate.
    """
    root = np.random.SeedSequence(seed)
    ss_model, ss_noise, ss_reset = root.spawn(3)
    rng_model = np.random.default_rng(ss_model)
    rng_reset_master = np.random.default_rng(ss_reset)

    L = build_multiscale_graph(ecfg.n_nodes, rng_model, ecfg.long_edge_prob)
    encoder, decoder = make_encoder_decoder(
        ecfg.n_nodes, xcfg.input_dim, xcfg.response_dim, rng_model
    )

    W_A = rng_model.normal(size=(xcfg.input_dim, xcfg.response_dim)) / np.sqrt(xcfg.input_dim)
    W_B = rng_model.normal(size=(xcfg.input_dim, xcfg.response_dim)) / np.sqrt(xcfg.input_dim)
    X = generate_probe_set(xcfg, rng_model)
    Y_A = responses(X, W_A)
    sig_A = source_signature(W_A, encoder)

    total_steps = (
        ecfg.exposure_steps
        + ecfg.washout_steps
        + max(xcfg.window_delays)
        + 32
    )
    rng_noise = np.random.default_rng(ss_noise)
    common_nq = rng_noise.normal(size=(total_steps, ecfg.n_nodes))
    common_nm = rng_noise.normal(size=(total_steps, ecfg.n_nodes))

    # Source exposure once, then clone the environment into intervention arms.
    base = EnvState(np.zeros(ecfg.n_nodes), np.zeros(ecfg.n_nodes))
    off = 0
    for t in range(ecfg.exposure_steps):
        # deterministic multitone envelope; source identity is in sig_A
        a = (
            0.75 * math.sin(2 * math.pi * t / 37.0)
            + 0.35 * math.sin(2 * math.pi * t / 83.0 + 0.4)
        )
        drive = a * sig_A
        env_step(base, drive, L, ecfg, common_nq[off], common_nm[off])
        off += 1

    off = evolve_no_input(
        base, ecfg.washout_steps, L, ecfg,
        common_nq, common_nm, off
    )

    # Null state follows identical elapsed time/noise but never receives A drive.
    null_state = EnvState(np.zeros(ecfg.n_nodes), np.zeros(ecfg.n_nodes))
    off_null = 0
    z = np.zeros(ecfg.n_nodes)
    for _ in range(ecfg.exposure_steps + ecfg.washout_steps):
        env_step(null_state, z, L, ecfg, common_nq[off_null], common_nm[off_null])
        off_null += 1

    records: List[dict] = []

    for arm_index, arm in enumerate(ARMS):
        if arm == "null":
            state0 = null_state.copy()
            base_offset = off_null
        else:
            state0 = base.copy()
            base_offset = off

        # Independent reset randomization, deterministic from seed+arm.
        arm_rng = np.random.default_rng(
            np.random.SeedSequence([seed, 99173, arm_index])
        )
        apply_reset(arm, state0, ecfg, arm_rng)

        previous_delay = 0
        state = state0.copy()
        local_offset = base_offset

        for wi, delay in enumerate(xcfg.window_delays, start=1):
            increment = delay - previous_delay
            local_offset = evolve_no_input(
                state, increment, L, ecfg,
                common_nq, common_nm, local_offset
            )
            previous_delay = delay

            # Decode E's slow state into a perturbation of receiver dynamics.
            if arm == "direct_leak":
                # placebo bypass: B does not read environment
                W_eff = W_B.copy()
            else:
                decoded = (decoder @ state.m).reshape(W_B.shape)
                # Preserve environmental-state amplitude. Normalizing each decoded
                # matrix here would make null noise and erased states look equally
                # strong, destroying the causal meaning of the reset.
                decoded = np.tanh(decoded)
                W_eff = W_B + xcfg.coupling_to_B * decoded

            Y_B = responses(X, W_eff)
            crg = crg_score(Y_A, Y_B)

            # Diagnostics of environmental state, not claims of information transfer.
            source_alignment = safe_corr(state.m, sig_A)
            rec = {
                "seed": seed,
                "arm": arm,
                "window": f"W{wi}",
                "delay_steps": delay,
                "crg": crg,
                "m_norm": float(np.linalg.norm(state.m)),
                "q_norm": float(np.linalg.norm(state.q)),
                "source_alignment": source_alignment,
                "gamma": ecfg.gamma,
                "tau_m": ecfg.tau_m,
            }
            records.append(rec)

    return records


def bootstrap_mean_diff(
    x: np.ndarray,
    y: np.ndarray,
    B: int,
    alpha: float,
    rng: np.random.Generator,
) -> Tuple[float, float, float]:
    """Paired bootstrap for mean(x-y)."""
    d = np.asarray(x) - np.asarray(y)
    n = d.size
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        vals[b] = d[idx].mean()
    lo = float(np.quantile(vals, alpha / 2))
    hi = float(np.quantile(vals, 1 - alpha / 2))
    return float(d.mean()), lo, hi


def bootstrap_ratio(
    x: np.ndarray,
    ref: np.ndarray,
    B: int,
    alpha: float,
    rng: np.random.Generator,
) -> Tuple[float, float, float]:
    """Paired-seed bootstrap of mean(x)/mean(ref)."""
    x, ref = np.asarray(x), np.asarray(ref)
    n = x.size
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        den = ref[idx].mean()
        vals[b] = x[idx].mean() / den if abs(den) > 1e-12 else np.nan
    vals = vals[np.isfinite(vals)]
    est = x.mean() / ref.mean() if abs(ref.mean()) > 1e-12 else np.nan
    return (
        float(est),
        float(np.quantile(vals, alpha / 2)),
        float(np.quantile(vals, 1 - alpha / 2)),
    )


def records_to_arrays(records: List[dict], window: str = "W4") -> Dict[str, np.ndarray]:
    by_arm: Dict[str, List[Tuple[int, float]]] = {a: [] for a in ARMS}
    for r in records:
        if r["window"] == window:
            by_arm[r["arm"]].append((r["seed"], r["crg"]))

    out = {}
    expected = None
    for arm in ARMS:
        pairs = sorted(by_arm[arm], key=lambda z: z[0])
        seeds = [s for s, _ in pairs]
        if expected is None:
            expected = seeds
        elif seeds != expected:
            raise RuntimeError("Paired seed alignment failed across arms.")
        out[arm] = np.array([v for _, v in pairs], dtype=float)
    return out


def evaluate_gates(records: List[dict], xcfg: ExperimentConfig) -> dict:
    A = records_to_arrays(records, "W4")
    rng = np.random.default_rng(20260815)
    B = xcfg.bootstrap_B
    alpha = xcfg.alpha

    retain_null = bootstrap_mean_diff(A["retain"], A["null"], B, alpha, rng)
    erase_ratio = bootstrap_ratio(A["erase"], A["retain"], B, alpha, rng)
    scramble_ratio = bootstrap_ratio(A["scramble"], A["retain"], B, alpha, rng)
    sham_ratio = bootstrap_ratio(A["sham"], A["retain"], B, alpha, rng)
    direct_null = bootstrap_mean_diff(A["direct_leak"], A["null"], B, alpha, rng)

    gates = {
        "G2_retain_gt_null": {
            "estimate": retain_null[0], "ci95": [retain_null[1], retain_null[2]],
            "pass": retain_null[1] > xcfg.retain_minus_null_lcb_min,
        },
        "G3_erase_suppresses": {
            "estimate_ratio": erase_ratio[0], "ci95": [erase_ratio[1], erase_ratio[2]],
            "pass": erase_ratio[2] < xcfg.erase_ratio_ucb_max,
        },
        "G4_scramble_suppresses": {
            "estimate_ratio": scramble_ratio[0], "ci95": [scramble_ratio[1], scramble_ratio[2]],
            "pass": scramble_ratio[2] < xcfg.scramble_ratio_ucb_max,
        },
        "G5_sham_preserves": {
            "estimate_ratio": sham_ratio[0], "ci95": [sham_ratio[1], sham_ratio[2]],
            "pass": sham_ratio[1] > xcfg.sham_ratio_lcb_min,
        },
        "G6_direct_leak_placebo": {
            "estimate_diff_vs_null": direct_null[0],
            "ci95": [direct_null[1], direct_null[2]],
            "pass": direct_null[2] < xcfg.direct_leak_minus_null_ucb_max,
        },
    }

    # Conservative overall label. Numerical/provenance gates must be added by the
    # external preregistration/audit wrapper before any confirmatory claim.
    core_pass = all(g["pass"] for g in gates.values())
    if core_pass:
        verdict = "PASS_RESET_MEDIATION_CORE"
    elif gates["G3_erase_suppresses"]["pass"] and not gates["G4_scramble_suppresses"]["pass"]:
        verdict = "PASS_NONSTRUCTURAL_CORE"
    else:
        verdict = "REJECT_OR_INCONCLUSIVE_CORE"

    return {"gates": gates, "verdict": verdict}


def write_csv(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--gamma", type=float, default=0.42)
    ap.add_argument("--outdir", type=Path, default=Path("ccsra_v042_output"))
    args = ap.parse_args()

    ecfg = dataclasses.replace(EnvConfig(), gamma=args.gamma)
    xcfg = dataclasses.replace(ExperimentConfig(), n_seeds=args.n_seeds)

    manifest = {
        "experiment": "CCSRA_v0.4.2-POROUS-RESET",
        "status": "PILOT unless externally frozen as confirmatory",
        "env_config": asdict(ecfg),
        "experiment_config": asdict(xcfg),
        "arms": ARMS,
        "primary_window": "W4",
        "primary_endpoint": "CRG surrogate unless replaced before freeze",
        "config_sha256": stable_hash({
            "env": asdict(ecfg),
            "experiment": asdict(xcfg),
            "arms": ARMS,
        }),
    }

    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    records: List[dict] = []
    for seed in range(xcfg.n_seeds):
        records.extend(run_seed(seed, ecfg, xcfg))

    write_csv(args.outdir / "results_long.csv", records)
    decision = evaluate_gates(records, xcfg)
    with (args.outdir / "decision.json").open("w", encoding="utf-8") as f:
        json.dump(decision, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
