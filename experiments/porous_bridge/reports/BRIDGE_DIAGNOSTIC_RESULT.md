# CCSRA v0.4.3-POROUS-BRIDGE-DIAGNOSTIC — result

## Decision

**`STOP_FINGERPRINT_NOT_GEOMETRIC` at Phase 1 (D1).** Phase 0 provenance and
specification audit passed. The preregistered Phase 1 source-level test did not
find evidence that source functional geometry was preserved in the environmental
slow-state geometry; therefore Phases 2--5 and the prohibited Phase 6 were not
executed.

## Frozen design

- 48 independent source identities; source identity, not pair cells, was the
  inferential unit.
- Existing v0.4.2-POROUS-RESET conditions were retained: gamma = 0.42, tau_m =
  35, W4 = 240 no-input delay steps, frozen porous topology, source/receiver
  generation, probes, and canonical CRG.
- Primary Phase 1 source distance: `1 - linear_CKA(Y_Aj, Y_Ak)`.
- Primary environmental distance: `1 - cosine(M_Ej, M_Ek)`.
- Primary statistic: Spearman RSA on upper-triangle distances; 2,000
  source-level bootstrap resamples and 4,999 source-label permutations.
- No ratio gate, gamma/tau sweep, topology optimization, threshold adjustment,
  endpoint change, or primary-window switch occurred.

## Phase 0

All frozen v0.4.2-POROUS-RESET hashes matched: implementation, pilot
preregistration, manifest, raw results, decision, and audit. The canonical CRG
implementation, gamma/tau values, W4 definition, source split, and no-source
target decoder interface all passed audit.

## Phase 1: environmental representational geometry

| Quantity | Estimate | 95% CI / test |
|---|---:|---:|
| RSA intact | 0.000304 | [−0.030932, 0.162828] |
| RSA scrambled | −0.017310 | descriptive |
| Intact − scrambled RSA | 0.017615 | [−0.113128, 0.151219] |
| Permutation p (one-sided) | 0.4918 | 4,999 permutations |

D1 required both lower confidence bounds to exceed zero. Neither did. The
source-geometry relationship is therefore not supported in this frozen model
configuration.

## Arrow-by-arrow interpretation

- `A -> M_E` detectable source-alignment trace: observed previously in the
  frozen v0.4.2-POROUS-RESET pilot, but that prior result was not modified.
- `A functional geometry -> M_E representational geometry`: **not supported**
  by v0.4.3 Phase 1.
- `M_E -> held-out functional source geometry`: not tested; D1 parent gate
  failed.
- `canonical endpoint oracle`: not tested; D1 parent gate failed.
- `receiver receptivity oracle`: not tested; D1 parent gate failed.
- `decoded bridge -> B`: not tested; D1 parent gate failed.
- `natural E -> B` (Phase 6 N=200): not executed and not authorized.

The correct result is not that the porous model globally “failed.” It isolates a
specific break: a detectable single-source fingerprint need not preserve the
between-source functional geometry required for reconstruction.

## Independent audit

The independent validator recomputed source distances, RSA, all 4,999 permutation
values, pair-cell completeness (1,128 expected pairs), finiteness, scramble norm
and value preservation, and deterministic replay from raw saved environmental
states. It also confirmed that Phase 2--6 files contain only preregistered
`NOT_RUN` placeholders after the D1 stop.

## Claim firewall

This is an abstract synthetic dynamical-system falsification experiment. It does
not validate physical porous media and does not support claims about biological
memory, identity, personality, consciousness, subjective experience, souls, or
reincarnation. The maximum permissible claim remains: “Within the synthetic
CCSRA model, a source-induced environmental state contained information sufficient
to influence later receiver response geometry.” This run did not reach evidence
for that claim.
