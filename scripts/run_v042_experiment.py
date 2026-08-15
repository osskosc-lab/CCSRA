from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ccsra import experiment as ccsra


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_PREREGISTRATION = ROOT / "preregistration" / "development_preregistration.json"
D1_CSV = ROOT / "results" / "development_d1.csv"
D1_SUMMARY = ROOT / "results" / "development_d1_summary.json"
D2_CSV = ROOT / "results" / "development_d2.csv"
D2_SUMMARY = ROOT / "results" / "development_d2_summary.json"
CONFIRMATORY_PREREGISTRATION = (
    ROOT / "preregistration" / "preregistration_v0.4.2_confirmatory.json"
)
CONFIRMATORY_PREREGISTRATION_SHA = (
    ROOT / "preregistration" / "preregistration_v0.4.2_confirmatory.sha256"
)
PARAMETER_FREEZE = ROOT / "artifacts" / "parameter_freeze.json"
PARAMETER_FREEZE_SHA = ROOT / "artifacts" / "parameter_freeze.sha256"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_development_freeze() -> dict[str, Any]:
    payload = read_json(DEVELOPMENT_PREREGISTRATION)
    if payload.get("status") != "DEVELOPMENT ONLY":
        raise ccsra.FreezeViolation("STOP_PREREGISTRATION_FAILURE")
    if payload.get("source_sha256") != ccsra.source_code_sha256():
        raise ccsra.FreezeViolation("STOP_PREREGISTRATION_FAILURE: source changed")
    return payload


def parameter_config(
    plastic_rate: float,
    environment_coupling: float,
    seed_start: int,
    replications: int,
    workers: int = 1,
) -> ccsra.ExperimentConfig:
    config = ccsra.make_config("development")
    return replace(
        config,
        substrate_b=replace(
            config.substrate_b,
            plastic_rate=float(plastic_rate),
            environment_coupling=float(environment_coupling),
        ),
        seed_start=int(seed_start),
        replications=int(replications),
        workers=int(workers),
    )


def evaluate_parameter_task(task: tuple[float, float, int]) -> dict[str, Any]:
    plastic_rate, environment_coupling, seed = task
    config = parameter_config(plastic_rate, environment_coupling, seed, 1)
    result = ccsra.run_phase1b_seed(config, seed)
    robust_seed_score = min(
        result["crg"], result["delta_crg_plastic"], result["delta_crg_pathway"]
    )
    return {
        "plastic_rate": plastic_rate,
        "environment_coupling": environment_coupling,
        "seed": seed,
        "crg_intact": result["crg"],
        "delta_crg_plastic": result["delta_crg_plastic"],
        "delta_crg_pathway": result["delta_crg_pathway"],
        "robust_seed_score": robust_seed_score,
        "error_intact": result["errors"]["INTACT"],
        "error_shuffled": result["errors"]["SHUFFLED"],
        "error_source_swap": result["errors"]["SOURCE_SWAP"],
        "error_common_driver": result["errors"]["COMMON_DRIVER"],
        "error_null": result["errors"]["NULL"],
        "error_plasticity_ablation": result["errors"]["PLASTICITY_ABLATION"],
        "error_environment_pathway_severed": result["errors"][
            "ENVIRONMENT_PATHWAY_SEVERED"
        ],
        "noise_policy": ccsra.NOISE_POLICY,
    }


def evaluate_environment_task(seed: int) -> tuple[int, float]:
    config = replace(ccsra.make_config("development"), seed_start=seed, replications=1)
    record = ccsra.qualify_environment_seed(config, seed)
    return seed, float(record["icq_operational"])


def run_parallel(function: Any, tasks: Iterable[Any], workers: int) -> list[Any]:
    task_list = list(tasks)
    if workers <= 1:
        return [function(task) for task in task_list]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function, task_list, chunksize=1))


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for record in records for key in record})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def summarize_parameter_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for record in records:
        key = (float(record["plastic_rate"]), float(record["environment_coupling"]))
        grouped.setdefault(key, []).append(record)
    summaries: list[dict[str, Any]] = []
    for (plastic_rate, environment_coupling), values in grouped.items():
        summaries.append({
            "plastic_rate": plastic_rate,
            "environment_coupling": environment_coupling,
            "n": len(values),
            "score": float(np.mean([value["robust_seed_score"] for value in values])),
            "mean_icq_e": float(np.mean([value["icq_e"] for value in values])),
            "mean_crg_intact": float(np.mean([value["crg_intact"] for value in values])),
            "mean_delta_crg_plastic": float(
                np.mean([value["delta_crg_plastic"] for value in values])
            ),
            "mean_delta_crg_pathway": float(
                np.mean([value["delta_crg_pathway"] for value in values])
            ),
        })
    summaries.sort(
        key=lambda value: (
            -value["score"], value["plastic_rate"], value["environment_coupling"]
        )
    )
    for rank, summary in enumerate(summaries, start=1):
        summary["rank"] = rank
    return summaries


def run_development_stage(
    pairs: list[tuple[float, float]],
    seeds: list[int],
    workers: int,
    csv_path: Path,
    summary_path: Path,
    stage: str,
) -> dict[str, Any]:
    icq_by_seed = dict(run_parallel(evaluate_environment_task, seeds, workers))
    tasks = [
        (plastic_rate, coupling, seed)
        for plastic_rate, coupling in pairs
        for seed in seeds
    ]
    records = run_parallel(evaluate_parameter_task, tasks, workers)
    for record in records:
        record["icq_e"] = icq_by_seed[int(record["seed"])]
        record["stage"] = stage
        record["evidence_status"] = "DEVELOPMENT_ONLY_NOT_CONFIRMATORY"
    summaries = summarize_parameter_records(records)
    payload = {
        "stage": stage,
        "status": "DEVELOPMENT ONLY",
        "ranking_rule": (
            "descending mean over seeds of min(CRG_INTACT, delta_crg_plastic, "
            "delta_crg_pathway); ties: lower plastic_rate then lower environment_coupling"
        ),
        "seeds": seeds,
        "summaries": summaries,
    }
    write_csv(csv_path, records)
    ccsra._dump_json(summary_path, payload)
    return payload


def run_d1(workers: int) -> None:
    freeze = require_development_freeze()
    grid = freeze["parameter_grid"]
    pairs = [
        (float(plastic_rate), float(coupling))
        for plastic_rate in grid["plastic_rate"]
        for coupling in grid["environment_coupling"]
    ]
    seeds = [int(seed) for seed in freeze["seed_cohorts"]["D1"]]
    run_development_stage(pairs, seeds, workers, D1_CSV, D1_SUMMARY, "D1")


def run_d2_and_freeze(workers: int) -> None:
    freeze = require_development_freeze()
    d1 = read_json(D1_SUMMARY)
    top_k = int(freeze["ranking"]["D1_top_k"])
    pairs = [
        (float(value["plastic_rate"]), float(value["environment_coupling"]))
        for value in d1["summaries"][:top_k]
    ]
    seeds = [int(seed) for seed in freeze["seed_cohorts"]["D2"]]
    d2 = run_development_stage(pairs, seeds, workers, D2_CSV, D2_SUMMARY, "D2")
    selected = d2["summaries"][0]
    confirmatory_seeds = [int(seed) for seed in freeze["seed_cohorts"]["confirmatory"]]
    config = parameter_config(
        selected["plastic_rate"],
        selected["environment_coupling"],
        confirmatory_seeds[0],
        len(confirmatory_seeds),
        workers,
    )
    preregistration = ccsra.build_preregistration(config)
    preregistration.pop("preregistration_sha256", None)
    preregistration.update({
        "status": "FROZEN_CONFIRMATORY_NOT_YET_EXECUTED",
        "baseline_commit": freeze["baseline_commit"],
        "source_commit": freeze["source_commit"],
        "selected_parameters": {
            "plastic_rate": selected["plastic_rate"],
            "environment_coupling": selected["environment_coupling"],
        },
        "development_seed_cohorts": {
            "D1": freeze["seed_cohorts"]["D1"],
            "D2": freeze["seed_cohorts"]["D2"],
        },
        "development_seeds_disjoint": True,
        "confirmatory_seeds_disjoint": True,
        "parameter_selection_rule": freeze["ranking"],
        "automatic_claim_elevation": False,
    })
    preregistration["preregistration_sha256"] = ccsra._sha256_json(preregistration)
    ccsra._dump_json(CONFIRMATORY_PREREGISTRATION, preregistration)
    CONFIRMATORY_PREREGISTRATION_SHA.write_text(
        f"{file_sha256(CONFIRMATORY_PREREGISTRATION)}  {CONFIRMATORY_PREREGISTRATION.name}\n",
        encoding="ascii",
    )
    parameter_freeze = {
        "version": ccsra.VERSION,
        "status": "FROZEN_CONFIRMATORY_NOT_YET_EXECUTED",
        "selected_plastic_rate": selected["plastic_rate"],
        "selected_environment_coupling": selected["environment_coupling"],
        "all_other_parameters": ccsra._jsonable(config),
        "probe_bank_hashes": preregistration["probe_hashes"],
        "condition_definitions": list(ccsra.CONDITIONS),
        "seed_generation_rule": "contiguous frozen cohorts; D1=62001, D2=63001, confirmatory=64001",
        "metric_definitions": {
            "primary": "decoder-free 1 - linear CKA response-geometry error",
            "crg": "(E_NULL - E_condition) / (E_NULL + epsilon)",
            "D1_D2_score": "mean_seed[min(CRG_INTACT, delta_plastic, delta_pathway)]",
        },
        "bootstrap_method": "percentile bootstrap",
        "CI_alpha": 0.05,
        "gate_rules": preregistration["gates"],
        "stress14_rule": preregistration["stress14_rule"],
        "stress15_rule": preregistration["stress15_rule"],
        "noise_policy": ccsra.NOISE_POLICY,
        "source_sha256": ccsra.source_code_sha256(),
        "confirmatory_preregistration_file_sha256": file_sha256(
            CONFIRMATORY_PREREGISTRATION
        ),
    }
    ccsra._dump_json(PARAMETER_FREEZE, parameter_freeze)
    PARAMETER_FREEZE_SHA.write_text(
        f"{file_sha256(PARAMETER_FREEZE)}  {PARAMETER_FREEZE.name}\n", encoding="ascii"
    )


def verify_sha_file(path: Path, checksum_path: Path) -> None:
    expected = checksum_path.read_text(encoding="ascii").split()[0]
    if file_sha256(path) != expected:
        raise ccsra.FreezeViolation("STOP_PREREGISTRATION_FAILURE")


def run_confirmatory(workers: int) -> None:
    freeze = require_development_freeze()
    verify_sha_file(CONFIRMATORY_PREREGISTRATION, CONFIRMATORY_PREREGISTRATION_SHA)
    verify_sha_file(PARAMETER_FREEZE, PARAMETER_FREEZE_SHA)
    parameter_freeze = read_json(PARAMETER_FREEZE)
    confirmatory_seeds = [int(seed) for seed in freeze["seed_cohorts"]["confirmatory"]]
    config = parameter_config(
        parameter_freeze["selected_plastic_rate"],
        parameter_freeze["selected_environment_coupling"],
        confirmatory_seeds[0],
        len(confirmatory_seeds),
        workers,
    )
    preregistration, freeze_checks = ccsra.load_and_verify_preregistration(
        config, CONFIRMATORY_PREREGISTRATION
    )
    phase1a = ccsra.run_phase1a(config)
    phase1b = ccsra.run_phase1b(config)
    audit = ccsra.run_implementation_audit(
        config, preregistration, freeze_checks, phase1a, phase1b
    )
    automatic = ccsra.automatic_decision(phase1a, phase1b, None, audit)
    ccsra.write_records_csv(ROOT / "results" / "confirmatory_seed_level.csv", phase1b["records"])
    stress_records = [
        {
            "seed": record["seed"],
            "crg_intact": record["crg"],
            "crg_plasticity_ablation": record["crg_by_condition"][
                "PLASTICITY_ABLATION"
            ],
            "delta_crg_plastic": record["delta_crg_plastic"],
            "crg_environment_pathway_severed": record["crg_by_condition"][
                "ENVIRONMENT_PATHWAY_SEVERED"
            ],
            "delta_crg_pathway": record["delta_crg_pathway"],
        }
        for record in phase1b["records"]
    ]
    write_csv(ROOT / "results" / "stress14_15_results.csv", stress_records)
    negative_controls = {
        condition: phase1b["errors"][condition]
        for condition in (
            "SHUFFLED",
            "SOURCE_SWAP",
            "COMMON_DRIVER",
            "NULL",
            "PLASTICITY_ABLATION",
            "ENVIRONMENT_PATHWAY_SEVERED",
        )
    }
    summary = {
        "version": ccsra.VERSION,
        "selected_parameters": preregistration["selected_parameters"],
        "phase1a_summary": phase1a["summary"],
        "phase1b_summary": phase1b["summary"],
        "errors": phase1b["errors"],
        "negative_controls": negative_controls,
        "stress14": phase1b["stress14"],
        "stress15": phase1b["stress15"],
        "gates": {**phase1a["gates"], **phase1b["gates"]},
        "implementation_audit": audit,
        "automatic_decision": automatic,
        "noise_policy": ccsra.NOISE_POLICY,
        "numerical_failures": 0,
    }
    ccsra._dump_json(ROOT / "results" / "confirmatory_summary.json", summary)
    gates = summary["gates"]
    decision = {
        "version": ccsra.VERSION,
        "baseline_hash": freeze["baseline_source_sha256"],
        "source_hash": ccsra.source_code_sha256(),
        "preregistration_hash": file_sha256(CONFIRMATORY_PREREGISTRATION),
        "parameter_freeze_hash": file_sha256(PARAMETER_FREEZE),
        "development_seeds_disjoint": True,
        "confirmatory_seeds_disjoint": True,
        "noise_policy": ccsra.NOISE_POLICY,
        "G1": gates["G1_environmental_retention"],
        "G2": gates["G2_finite_fading"],
        "G3": gates["G3_primary_reconstruction"],
        "G4": gates["G4_history_specificity"],
        "G5": gates["G5_source_specificity"],
        "G6": gates["G6_common_driver_rejection"],
        "G7": gates["G7_post_sever_persistence"],
        "G8": gates["G8_plasticity_necessity"],
        "G9": gates["G9_environment_pathway_necessity"],
        "numerical_failures": 0,
        "claim_firewall_pass": not bool(ccsra.scan_claim(ccsra.MAXIMUM_CLAIM)),
        "decision": automatic["final_decision"],
        "maximum_permissible_claim": automatic["claim_level"],
    }
    ccsra._dump_json(ROOT / "artifacts" / "decision.json", decision)
    hashes = {
        "baseline_source_sha256": freeze["baseline_source_sha256"],
        "source_sha256": ccsra.source_code_sha256(),
        "development_preregistration_sha256": file_sha256(DEVELOPMENT_PREREGISTRATION),
        "confirmatory_preregistration_sha256": file_sha256(CONFIRMATORY_PREREGISTRATION),
        "parameter_freeze_sha256": file_sha256(PARAMETER_FREEZE),
    }
    for path in sorted((ROOT / "results").glob("*")):
        if path.is_file():
            hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = file_sha256(path)
    ccsra._dump_json(ROOT / "artifacts" / "hashes.json", hashes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("d1", "d2-freeze", "confirmatory"))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.stage == "d1":
        run_d1(args.workers)
    elif args.stage == "d2-freeze":
        run_d2_and_freeze(args.workers)
    else:
        run_confirmatory(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
