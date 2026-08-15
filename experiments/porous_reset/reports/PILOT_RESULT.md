# CCSRA v0.4.2-POROUS-RESET — pilot result

## Outcome

**STOP before confirmatory execution.** The N=40 development pilot did not
identify a positive retain effect under the frozen canonical CCSRA endpoint, and
the retain denominator was unstable for the preregistered ratio gates. No N=200
confirmatory run was performed, no threshold was tuned, and no gamma sweep was
performed.

This is a valid negative/stopping result, not a confirmatory rejection. The pilot
supports no claim that the simulated environmental state reconstructs source-like
receiver response geometry.

## Frozen endpoint and design

- Received draft code SHA-256:
  `28ca089c089c938ecb73c741f06423360ddb842b0abe3b7682bb4dd9ddab8fde`
- Received draft preregistration SHA-256:
  `4cdf5c7ca4d3eb486c912dfafb36f446ec909e2c32e259a22e0fdca53f0f1e82`
- Audited implementation SHA-256:
  `61fd77c5fbcc4ce9b42db0b5b9e4bbde876bad37e3a7794ebcfdbd2027676463`
- Pilot preregistration SHA-256:
  `69736d2475cdcfcd892a7570a85eb39ea405587c910cb5b471e92c4b1b43d5a9`
- Seeds: 0--39, paired across seven arms
- Primary window: W4 (240 delay steps)
- Gamma: 0.42, fixed exploratory candidate
- Endpoint: `CRG_arm = (E_null - E_arm) / (E_null + 1e-12)`, with
  `E = 1 - linear_CKA`
- Interval: paired percentile bootstrap, 2,000 resamples, 95% interval

The attachment's surrogate pairwise-distance correlation was replaced before the
pilot because a frozen canonical v0.4.2 CRG already existed. This change follows
the attached draft's explicit replacement rule.

## Primary W4 results

| Gate | Estimate (95% CI) | Result |
|---|---:|---|
| G2 retain − null | −0.003170 (−0.007262, 0.001132) | FAIL |
| G3 erase / retain | 0.9356 (−7.3638, 13.4073) | NOT INTERPRETABLE; denominator unstable |
| G4 scramble / retain | 1.9540 (−24.4022, 33.1585) | NOT INTERPRETABLE; denominator unstable |
| G5 sham / retain | 1.0000 (1.0000, 1.0000) | PASS by construction |
| G6 direct-leak-placebo − null | −0.007699 (−0.016032, 0.000552) | PASS |
| G7 retain fingerprint − null | 0.421269 (0.412093, 0.431060) | PASS |

Mean W4 CRG by arm was: null 0; retain −0.003170; sham −0.003170;
erase −0.002965; scramble −0.006194; pulse control −0.000449; and the
legacy-labeled direct-leak placebo −0.007699.

The decisive transition diagnostic was the retain CRG denominator: mean
−0.0031698, bootstrap near-zero fraction 0.05%, and sign-flip fraction 6.9%.
The preregistered stability rule allowed at most 1% sign flips, so Phase 2 was
not eligible.

## Full gate disposition

- G0 provenance/hash match: PASS.
- G1 numerical stability and paired alignment: PASS (1,120/1,120 expected
  seed-arm-window cells; all numeric values finite).
- G2 positive retain effect: FAIL.
- G3 erase suppression ratio: NOT INTERPRETABLE after denominator stop.
- G4 scramble suppression ratio: NOT INTERPRETABLE after denominator stop.
- G5 sham preservation: PASS, but uninformative because retain and sham are
  identical no-op arms in the supplied design.
- G6 severed E-to-B readout placebo: PASS.
- G7 source fingerprint diagnostic: PASS under the pilot-frozen
  `corr(m, sig_A)` operationalization.
- G8 W4 effect without window switching: FAIL substantively; W4 was used as
  registered, but the retain effect was not positive.
- G9 no post-hoc gamma selection: PASS.
- G10 artifact/audit completeness: PASS.

The independent validator passed every structural and provenance check and
recomputed the canonical CRG identity with maximum absolute error 0.

## Interpretation and limitations

The environment retained a detectable spatial alignment with the injected source
signature (G7), but that alignment did not yield improved source-like response
geometry in B under the canonical CRG. Thus the proposed `A -> M_E -> B` chain is
not supported at the response endpoint in this pilot configuration.

The supplied `sham` is a no-op and is exactly equal to `retain`; its gate cannot
establish placebo robustness. The arm named `direct_leak` actually severs the
environment-to-B readout and is reported as a legacy-labeled placebo. Gamma 0.42
has no verified earlier-sweep provenance and remains exploratory.

This abstract simulator is not a physical porous-media solver. The result does
not support claims about biological memory, identity/personality transfer,
consciousness transfer, or reincarnation.

## Artifact hashes

- `manifest.json`: `47a29c6565a8678ff27fbf606a57db27f205e7fc63095a5514443e0cb1a073f2`
- `results_long.csv`: `58a2bddc68cf51244b1f250aa1643edf8fecdacfb457b22c7d519811c6d5c492`
- `decision.json`: `2022fd25f327047ffe7754038e5555feb67d3c0cf3d52d05e9302d87b3073122`
- `audit.json`: `daf7dc9ba4822dd3f16504ea91cac43e0cd15e9343afd39fa45ef186c61aa91c`
