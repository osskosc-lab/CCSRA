from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def close(first: float, second: float, tolerance: float = 1.0e-12) -> bool:
    return abs(first - second) <= tolerance * max(1.0, abs(first), abs(second))


def main() -> int:
    decision = load_json(ROOT / "artifacts" / "decision.json")
    summary = load_json(ROOT / "results" / "confirmatory_summary.json")
    development = load_json(ROOT / "preregistration" / "development_preregistration.json")
    parameter_freeze = load_json(ROOT / "artifacts" / "parameter_freeze.json")
    with (ROOT / "results" / "confirmatory_seed_level.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        records = list(csv.DictReader(handle))

    checks: dict[str, bool] = {}
    checks["confirmatory_row_count_40"] = len(records) == 40
    seeds = [int(record["seed"]) for record in records]
    checks["confirmatory_seeds_unique"] = len(seeds) == len(set(seeds)) == 40
    checks["confirmatory_seed_manifest_match"] = seeds == development["seed_cohorts"][
        "confirmatory"
    ]
    d1 = set(development["seed_cohorts"]["D1"])
    d2 = set(development["seed_cohorts"]["D2"])
    confirmatory = set(seeds)
    checks["seed_cohorts_disjoint"] = (
        d1.isdisjoint(d2) and d1.isdisjoint(confirmatory) and d2.isdisjoint(confirmatory)
    )

    numeric_fields = (
        "crg",
        "delta_crg_plastic",
        "delta_crg_pathway",
        "errors.INTACT",
        "errors.NULL",
        "crg_by_condition.PLASTICITY_ABLATION",
        "crg_by_condition.ENVIRONMENT_PATHWAY_SEVERED",
    )
    checks["all_recomputed_values_finite"] = all(
        math.isfinite(float(record[field])) for record in records for field in numeric_fields
    )
    checks["plastic_delta_identity"] = all(
        close(
            float(record["delta_crg_plastic"]),
            float(record["crg"])
            - float(record["crg_by_condition.PLASTICITY_ABLATION"]),
        )
        for record in records
    )
    checks["pathway_delta_identity"] = all(
        close(
            float(record["delta_crg_pathway"]),
            float(record["crg"])
            - float(record["crg_by_condition.ENVIRONMENT_PATHWAY_SEVERED"]),
        )
        for record in records
    )
    recomputed_means = {
        field: sum(float(record[field]) for record in records) / len(records)
        for field in ("crg", "delta_crg_plastic", "delta_crg_pathway")
    }
    reported = summary["phase1b_summary"]
    checks["reported_means_match_seed_level"] = (
        close(recomputed_means["crg"], reported["crg"]["mean"])
        and close(
            recomputed_means["delta_crg_plastic"],
            reported["delta_crg_plastic"]["mean"],
        )
        and close(
            recomputed_means["delta_crg_pathway"],
            reported["delta_crg_pathway"]["mean"],
        )
    )
    checks["paired_noise_policy_at_seed_level"] = all(
        record["noise_policy"] == "PAIRED_COMMON_RANDOM_NUMBERS" for record in records
    )
    checks["source_hash_match"] = sha256(ROOT / "src" / "ccsra" / "experiment.py") == decision[
        "source_hash"
    ]
    checks["baseline_hash_match"] = sha256(
        ROOT / "ccsra_v041_code" / "ccsra_v041.py"
    ) == decision["baseline_hash"]
    checks["preregistration_hash_match"] = sha256(
        ROOT / "preregistration" / "preregistration_v0.4.2_confirmatory.json"
    ) == decision["preregistration_hash"]
    checks["parameter_freeze_hash_match"] = sha256(
        ROOT / "artifacts" / "parameter_freeze.json"
    ) == decision["parameter_freeze_hash"]
    checks["selected_parameters_match"] = (
        parameter_freeze["selected_plastic_rate"]
        == summary["selected_parameters"]["plastic_rate"]
        and parameter_freeze["selected_environment_coupling"]
        == summary["selected_parameters"]["environment_coupling"]
    )
    gate_map = {
        "G1": "G1_environmental_retention",
        "G2": "G2_finite_fading",
        "G3": "G3_primary_reconstruction",
        "G4": "G4_history_specificity",
        "G5": "G5_source_specificity",
        "G6": "G6_common_driver_rejection",
        "G7": "G7_post_sever_persistence",
        "G8": "G8_plasticity_necessity",
        "G9": "G9_environment_pathway_necessity",
    }
    checks["decision_gates_match_summary"] = all(
        decision[short] == summary["gates"][long] for short, long in gate_map.items()
    )
    checks["decision_taxonomy_consistent"] = (
        decision["G1"] == "PASS"
        and decision["G2"] == "PASS"
        and all(decision[f"G{index}"] == "FAIL" for index in range(3, 10))
        and decision["decision"] == "SUPPORT_RETENTION_ONLY"
    )
    checks["claim_firewall_pass"] = bool(decision["claim_firewall_pass"])
    checks["numerical_failures_zero"] = decision["numerical_failures"] == 0

    validation = {
        "validator": "independent standard-library recomputation from seed-level CSV",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "recomputed_means": recomputed_means,
        "decision": decision["decision"],
    }
    output = ROOT / "artifacts" / "independent_validation.json"
    output.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0 if validation["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
