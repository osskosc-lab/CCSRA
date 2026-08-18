# CCSRA v0.4.5 TRACE-ORIGIN-AUDIT — result

## Decision

**`STOP_NUMERICAL_INVALIDITY`**. This is a synthetic representational-origin
audit. It identifies what the v0.4.4 source-ID probe reads in the frozen model;
it does not establish physical porous-media, biological, identity, personality,
consciousness, subjective-experience, soul, or reincarnation transfer.

## Hard stop

The precommitted implementation check required exact (`np.array_equal`) replay
of the saved code-swap state. It failed at 31 coordinates; the largest absolute
difference was `4.163336342344337e-17`. Although this is within `1e-12`, no
tolerance relaxation, code modification, or rerun was made after the outcome.
Accordingly, every numerical estimate below is descriptive only and cannot be
used to upgrade the experiment's final conclusion.

## Frozen provenance

- Execution-freeze commit: `aad1a4e76fd53d6c9988f3019c56d038002add2c`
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
| RSA(signature, M_E) | 0.336067 [0.281388, 0.473618] |
| RSA(signature, M_E) − frozen RSA(function, M_E) | 0.335762 [0.166978, 0.453382] |

The 4,999-label permutation result for signature RSA was
`p = 0.000200`. The frozen functional RSA was
not redefined or replaced.

## Phase 2 — causal code swap

| Held-out score | Estimate [95% CI] |
|---|---:|
| Acc_F: prediction = functional source | 0.005208 [0.000000, 0.015625] |
| Acc_C: prediction = code donor | 0.786458 [0.723958, 0.848958] |
| Δ_CODE = Acc_C − Acc_F | 0.781250 [0.713542, 0.848958] |

Phase-2 label: **`TRACE_FOLLOWS_INJECTED_CODE`**.

## Secondary tests

| Test | Result |
|---|---:|
| Cross-encoder Acc_cross | 0.015625 [0.006510, 0.027344] |
| Random matched-code accuracy | 0.770833 [0.697917, 0.843750] |
| Common-code accuracy | 0.020833 [0.000000, 0.046875] |
| Source − random 90% CI | 0.031250 [-0.052083, 0.119792] |

Random-code retention above chance: **`True`**.  The
predeclared ±0.10 equivalence criterion: **`False`**.
Common-code leakage hard-stop: **`False`**.

## Audit

The implementation audit is **`FAIL`** and the independent
source-level bootstrap/permutation replay is **`PASS`**.
The environmental runner receives only a code-vector array and a noise key;
functional source labels, code-donor labels, W_i, Y_i, encoder IDs, and arm
labels are not inputs to its dynamics.

## Test record

The v0.4.5 targeted suite passed **11/11** and the directly consumed v0.4.4
trace-content suite passed **9/9** before execution. One inherited v0.4.3
provenance test remains failing because its own Phase 0 reaches back to mutable
v0.4.2 pilot artifacts whose hashes no longer match that older preregistration.
It was recorded in `artifacts/test_results.json`, not repaired, excluded, or
used to change the v0.4.5 source bank. The repository-wide legacy test status is
therefore not fully green.
