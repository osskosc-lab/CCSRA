#!/usr/bin/env python3
"""Independent structural/provenance validator for POROUS-RESET pilot outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ARMS = ("null", "retain", "sham", "erase", "scramble", "pulse_control", "direct_leak")
WINDOWS = ("W1", "W2", "W3", "W4")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    pilot = root / "pilot"
    source = root / "porous_reset.py"
    prereg = root / "protocol" / "pilot_prereg.json"
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    decision = json.loads((pilot / "decision.json").read_text(encoding="utf-8"))
    with (pilot / "results_long.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    checks: dict[str, dict] = {}

    def record(name: str, passed: bool, evidence: object) -> None:
        checks[name] = {"pass": bool(passed), "evidence": evidence}

    record("source_hash", sha256(source) == manifest["source_sha256"], manifest["source_sha256"])
    record("prereg_hash", sha256(prereg) == manifest["prereg_sha256"], manifest["prereg_sha256"])
    record("phase", manifest["status"] == "PILOT", manifest["status"])
    record("seed_range", manifest["seed_range"] == [0, 39], manifest["seed_range"])
    record("primary_window", manifest["primary_window"] == "W4", manifest["primary_window"])
    record("gamma_not_selected_post_hoc", {float(r["gamma"]) for r in rows} == {0.42}, sorted({r["gamma"] for r in rows}))

    keys = {(int(r["seed"]), r["arm"], r["window"]) for r in rows}
    expected = {(seed, arm, window) for seed in range(40) for arm in ARMS for window in WINDOWS}
    record("complete_paired_cells", keys == expected and len(rows) == len(expected), {"observed": len(rows), "expected": len(expected)})

    numeric_fields = ("crg", "reconstruction_error", "m_norm", "q_norm", "source_alignment", "gamma", "tau_m")
    finite = all(math.isfinite(float(row[field])) for row in rows for field in numeric_fields)
    record("finite_outputs", finite, {"rows": len(rows), "numeric_fields": list(numeric_fields)})

    null_errors = {(int(r["seed"]), r["window"]): float(r["reconstruction_error"]) for r in rows if r["arm"] == "null"}
    max_identity_error = 0.0
    for row in rows:
        null_error = null_errors[(int(row["seed"]), row["window"])]
        expected_crg = (null_error - float(row["reconstruction_error"])) / (null_error + 1.0e-12)
        max_identity_error = max(max_identity_error, abs(float(row["crg"]) - expected_crg))
    record("canonical_crg_identity", max_identity_error <= 1.0e-12, {"max_abs_error": max_identity_error})

    original_hashes = {
        "CCSRA_v0.4.2_POROUS_RESET.original.py": "28ca089c089c938ecb73c741f06423360ddb842b0abe3b7682bb4dd9ddab8fde",
        "CCSRA_v0.4.2_POROUS_RESET_prereg.original.json": "4cdf5c7ca4d3eb486c912dfafb36f446ec909e2c32e259a22e0fdca53f0f1e82",
    }
    observed_hashes = {name: sha256(root / "inputs" / name) for name in original_hashes}
    record("received_input_hashes", observed_hashes == original_hashes, observed_hashes)
    record(
        "ratio_stop_enforced",
        decision["verdict"] == "STOP_RATIO_DENOMINATOR_UNSTABLE" and not decision["ratio_denominator_diagnostic"]["stable"],
        {"verdict": decision["verdict"], "diagnostic": decision["ratio_denominator_diagnostic"]},
    )

    passed = all(item["pass"] for item in checks.values())
    result = {
        "validator": "independent stdlib artifact validator",
        "overall": "PASS" if passed else "FAIL",
        "checks": checks,
        "claim_status": "NO_CONFIRMATORY_CLAIM_PILOT_STOP",
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
