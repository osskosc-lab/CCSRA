# CCSRA v0.4.2

CCSRA v0.4.2 is an auditable synthetic falsification experiment that separates environmental historical retention from causal substrate reconstruction in an `A -> E -> B` pathway.

The frozen confirmatory decision is `SUPPORT_RETENTION_ONLY`: environmental retention gates G1/G2 passed, while causal reconstruction and necessity gates G3-G9 failed. This is a valid negative result. It is not an implementation stop.

## Reproduce the checks

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m unittest discover -s tests -v
python scripts\validate_v042_artifacts.py
```

Do not rerun the confirmatory cohort as new evidence. Its seeds, source, parameters, gates, and hashes are frozen in `preregistration/` and `artifacts/`.

## Repository map

- `ccsra_v041_code/`: unchanged discovered v0.4.1 baseline source and test file.
- `baseline_outputs_v041/`: existing v0.4.1 output evidence.
- `src/ccsra/`: v0.4.2 implementation.
- `tests/`: v0.4.2 regression suite.
- `preregistration/`: development and confirmatory frozen protocols.
- `results/`: D1, D2, and confirmatory seed-level results.
- `artifacts/`: baseline, parameter-freeze, hash, validation, and decision records.
- `reports/CCSRA_v0.4.2_experiment_report.md`: complete audited interpretation.

## Claim boundary

Development performance is not confirmatory evidence. Retention is not reconstruction. Even if all gates had passed, the code would only mark the result eligible for human claim review; it would not automatically elevate the claim ceiling.

