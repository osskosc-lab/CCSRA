# CCSRA v0.4.2-POROUS-RESET extension

This directory preserves the two received draft inputs byte-for-byte under
`inputs/` and contains an audited implementation in `porous_reset.py`.

The draft surrogate correlation is not used as CRG. The extension imports the
frozen v0.4.2 endpoint from `src/ccsra/experiment.py`: reconstruction error is
`1 - linear CKA`, and each arm's CRG is its reduction in error relative to the
paired NULL arm.

The experiment remains a synthetic falsification harness. Even a full gate pass
would only support causal relevance of the simulated environmental state to the
simulated receiver response geometry. It cannot validate physical porous media
or claims about biological memory, identity, consciousness, or reincarnation.

## Phase policy

1. Phase 0 checks source provenance, intervention invariants, finite outputs,
   paired seeds, and the canonical endpoint identity.
2. Pilot uses paired seeds 0--39 and supports no claim.
3. Confirmatory execution is permitted only if the ratio denominator is stable.
   It uses a separately committed preregistration and disjoint seeds.
4. Candidate thresholds are carried forward unchanged; they are not fitted to
   pilot outcomes.
