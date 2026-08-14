# CCSRA v0.4.2 Experiment Report

## 1. Executive decision

The frozen machine decision is `SUPPORT_RETENTION_ONLY`. G1 and G2 passed; G3 through G9 failed. The experiment completed with zero numerical failures and no implementation stop. The maximum permissible claim is: **environmental historical retention observed; causal reconstruction not established**.

## 2. Repository provenance

- Repository: `https://github.com/osskosc-lab/CCSRA.git`
- Baseline commit: `3f96a5e6cdf31b878211306128810f10dc40141c`
- v0.4.2 implementation commit: `326aa92b263d9da28c6094df59e38c7c433b9612`
- Branch: `codex/ccsra-v0.4.2`
- Baseline source SHA256: `cf01da2d1f2c06f9dff7c7ea65c02e88a517b07c85ba2fee942995a66aa0af17`
- v0.4.2 source SHA256: `c57b0b818620ad8f9b2aeeae98f5feb086e3203896b3901a9ea584f017fe2a3f`
- Confirmatory preregistration SHA256: `58a2d15e81df3b4723472424f0c42041237b798c65c5ecbbfc8e690273c5a709`
- Parameter-freeze SHA256: `63d3e9333f8f0f8ae8e61304953ddb7e44c8f59b707b126ad3eb0bffec30c2f2`

## 3. Baseline v0.4.1 status

The GitHub repository was empty. Local discovery found multiple v0.4.1-labeled files. Only `ccsra_v041.py` matched the existing frozen preregistration's embedded source hash and passed its own freeze verification, so it was selected as the baseline. The separately downloaded r2 ZIP did not match that preregistration and was excluded. The discovered test file targeted the later r2 interface and produced 1 failure and 6 errors against the selected source; that mismatch was preserved rather than repaired in the baseline commit.

## 4. v0.4.2 implementation corrections

The implementation added controlled source-provenance resolution, correct two-sided percentile bootstrap bounds, explicit Phase 1C grid validation, primary paired common random numbers, unique pathway provenance labels, independent G2 threshold semantics without numeric retuning, deterministic ARPACK spectral-radius estimation with exact fallback, and formal plasticity/pathway ablations.

## 5. Regression-test results

All 12 v0.4.2 regression tests passed. They cover source hashing without `__file__`, safe provenance failure, 2.5/97.5 bootstrap quantiles, undefined-grid rejection, unique condition labels, paired-CRN reproducibility, independent G2 semantics, spectral parity, quick-preset completion, finite reporting, and the claim firewall. The quick scientific run completed as G1/G2 PASS and G3-G9 FAIL; this was accepted as a scientific result rather than mislabeled as implementation failure.

## 6. Development D1 results

D1 evaluated 30 frozen parameter pairs with 12 fresh seeds per pair (360 seed-pair runs). The frozen top three were:

1. `plastic_rate=5e-5`, `environment_coupling=0.35`, score `0.0020452654`.
2. `plastic_rate=0`, `environment_coupling=0`, score `0`.
3. `plastic_rate=0`, `environment_coupling=0.15`, score `-3.7776e-7`.

D1 was candidate generation only and was not used for a scientific claim.

## 7. Development D2 parameter freeze

D2 re-evaluated only the D1 top three with 40 fresh development seeds. The frozen ranking selected `plastic_rate=0` and `environment_coupling=0`, score `0`. The D1-leading nonzero pair ranked third in D2 with score `-0.0081705257`. No manual exclusion or retuning was applied. The selected pair, all other configuration values, probes, seeds, metrics, bootstrap method, gates, source hash, and preregistration were frozen before confirmatory execution.

## 8. Confirmatory results

Forty fresh confirmatory seeds were run. Operational ICQ_E had mean `1.7105246773` with 95% interval `[1.6767482405, 1.7444111198]`. Finite-fading and input-separability fractions were both `1.0`. In contrast, mean CRG_INTact was exactly `0`, with 95% interval `[0, 0]`. The selected zero/zero parameters yielded indistinguishable decoder-free reconstruction error across INTACT, NULL, SHUFFLED, SOURCE_SWAP, PLASTICITY_ABLATION, and ENVIRONMENT_PATHWAY_SEVERED (all means `0.6936514537`; COMMON_DRIVER differed only by approximately `-2.62e-8`).

## 9. G1-G9 gate table

| Gate | Result | Basis |
|---|---|---|
| G1 | PASS | Positive preregistered-delay ICQ lower bounds |
| G2 | PASS | Fading fraction 1.0, separability fraction 1.0, negligible washout |
| G3 | FAIL | CRG mean and LCB were 0 |
| G4 | FAIL | History-specificity gain mean and LCB were 0 |
| G5 | FAIL | Source-specificity gain mean and LCB were 0 |
| G6 | FAIL | COMMON_DRIVER gap LCB was negative |
| G7 | FAIL | Post-sever window LCBs were not all positive |
| G8 | FAIL | Plasticity-necessity delta LCB was 0 |
| G9 | FAIL | Environment-pathway-necessity delta LCB was 0 |

## 10. Stress 14 result

`PLASTICITY_ABLATION` set `plastic_rate=0` while retaining the E state and E-to-B coupling semantics. Because the frozen selected INTACT parameter already had `plastic_rate=0`, CRG_INTact and CRG_PLASTICITY_ABLATION were identical for every confirmatory seed. The delta mean, LCB, and UCB were all `0`; G8 failed.

## 11. Stress 15 result

`ENVIRONMENT_PATHWAY_SEVERED` continued evolving E while suppressing only E-to-B transmission. CRG_INTact and CRG_ENVIRONMENT_PATHWAY_SEVERED were identical for every confirmatory seed. The delta mean, LCB, and UCB were all `0`; G9 failed.

## 12. Negative-control audit

SHUFFLED, SOURCE_SWAP, NULL, PLASTICITY_ABLATION, and ENVIRONMENT_PATHWAY_SEVERED had the same mean reconstruction error as INTACT. COMMON_DRIVER was practically identical and its preregistered gap interval crossed zero. These controls do not support an A-to-E-to-B reconstruction interpretation.

## 13. Numerical/runtime audit

All reported seed-level and summary values were finite. Numerical failures were zero. Spectral-radius validation matched exact eigendecomposition on the deterministic test bank. The implementation audit had no failures and one warning, `metric_saturation`, caused by the confirmatory reconstruction errors being effectively identical across conditions. D1 execution used the full development preset; D2 and confirmatory additionally constrained BLAS thread counts to avoid process/thread oversubscription without changing any scientific setting.

## 14. Claim-firewall audit

The existing claim rules and banned-claim scanner remained active. No banned claim appeared in the maximum permitted output. Passing all gates would only produce `ELIGIBLE_FOR_HUMAN_CLAIM_REVIEW`, never automatic claim elevation. The independent validator passed all 18 artifact, recomputation, seed, hash, gate, and decision checks.

## 15. Falsification interpretation

The environment retained strong, detectable source-history information, but the selected and frozen B dynamics did not reconstruct the decoder-free response geometry. This cleanly demonstrates that information retention in E does not imply causal reconstruction in B under the tested dynamics.

## 16. Maximum permissible claim

`environmental historical retention observed; causal reconstruction not established`

No identity, consciousness, qualia, biological, or natural-environment claim is permitted.

## 17. Remaining failure modes

- The D2 ranking selected a degenerate zero/zero parameter pair because all nonzero candidates had lower frozen robust scores; this is a valid outcome of the preregistered rule but limits what the confirmatory run can test about necessity.
- Decoder-free CKA may be insensitive to other forms of reconstruction, but target-trained decoder success is intentionally excluded from primary CCSRA success.
- Synthetic dynamics do not establish generality to natural environments or biological substrates.
- The metric-saturation warning shows that the confirmatory configuration produced essentially no between-condition dynamic range.
- A future experiment requires a new version and new preregistration; the current frozen results must not be overwritten or reinterpreted as tunable development data.

## Scientific summary

The environment retained detectable source-history information, but no confirmatory evidence of causal substrate reconstruction was established under the tested dynamics.
