# CCSRA v0.4.4-TRACE-CONTENT-AUDIT — result

## Decision

**`TRACE_NONFUNCTIONAL_HIGH_DIM`**. The environmental state supports reliable
source identification across new noise replicates, but the identity signal did
not saturate in the preregistered low-dimensional range. This does not revise the
frozen v0.4.3 conclusion that canonical source functional geometry was not
preserved.

## Phase 0

The v0.4.3 source-state bank, preregistration, decision, and independent audit
hashes matched exactly. The inherited gamma = 0.42, tau_m = 35, and W4 definition
were verified before new replicates were generated.

## Phase 1: held-out source identification

Forty-eight source identities each received 12 new noise replicates. Replicates
0--5 were training data, 6--7 validation data, and 8--11 held-out tests. The
linear ridge probe was chosen on validation only and receives environmental state
coordinates only; source ID is never an input.

| Quantity at PCA d=64 | Estimate | 95% CI |
|---|---:|---:|
| Intact held-out accuracy | 0.802083 | [0.723958, 0.875000] |
| Intact − 48-way chance | 0.781250 | [0.703125, 0.854167] |
| Intact − scrambled | 0.760417 | [0.677083, 0.833333] |
| Null − chance | −0.010417 | [−0.020833, 0.005208] |

The 4,999-label permutation test gave p = 0.0002. I1 therefore passed: an
identity trace exists, its performance depends on the source-specific spatial
arrangement, and the null control showed no evidence of source-label leakage.

## Phase 2: information dimension

The preregistered dimension curve for intact states was: d=1, 4.17%; d=2,
7.29%; d=4, 14.58%; d=8, 31.77%; d=16, 52.60%; d=32, 69.27%; and d=64,
80.21%. The d=64 point was the first to reach 95% of the d=64 reference
accuracy; therefore d95 = 64. This is not a low-dimensional tag in the
preregistered `d <= 4` sense.

## Phase 3: fixed scalar-content diagnostics

The descriptive intact R² values for the five predeclared scalar source features
were low: W_A norm 0.073, response mean 0.152, response variance 0.083, response
energy 0.085, and Gram trace 0.085. These diagnostics do not constitute a new
functional-geometry endpoint and do not change the v0.4.3 result.

## Arrow-by-arrow interpretation

- `A -> M_E` source identity trace: **supported** across held-out noise
  replicates.
- Low-dimensional source tag: **not supported** under the predeclared d95 rule.
- `A functional geometry -> M_E canonical CKA geometry`: **not supported**;
  v0.4.3 D1 remains frozen as FAIL.
- `M_E -> held-out functional geometry decoder`, `decoder -> B`, and natural
  bridge: **not tested by this audit**.

The useful distinction is therefore: source trace exists, but it is neither a
low-dimensional tag nor evidence of canonical functionally reconstructive source
geometry.

## Audit and claim firewall

An independent validator recomputed source-level bootstrap intervals and all
4,999 permutation values from prediction rows, checked held-out replicate IDs,
verified the original source bank and execution-code hashes, confirmed finite
values, scramble norm/value preservation, deterministic replay, and the absence
of sweeps, threshold tuning, or window switching.

This abstract synthetic audit does not validate physical porous media or support
claims about biological memory, identity/personality, consciousness, subjective
experience, souls, or reincarnation.
