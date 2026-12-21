---
name: anti-treadmill-gate
description: Pre-flight structural quality gate and permanent DE-XXXX dead-end ledger workflow preventing wasted formalisation or computation on mirages, foil-symmetric invariants, and trivial offsets.
---

<!-- APAF Metadata
last_verified_date: 2026-12-21
apaf_approved: true
apaf_version: 1.0.0
apaf_org: APAF Bioinformatics
-->

# Anti-Treadmill Structural Gate

Apply this workflow before writing any new probe code, running large experiments, or starting a Lean 4 formalisation campaign.

## 1. Mandatory Pre-Code Paper Check

Run `prooflab paper-gate --template` to generate a 6-gate intake worksheet and verify every candidate clears:

1. **`G1_foil_asymmetry`:** Fails on realistic non-trivial adversarial foils, not merely degenerate boundary cases.
2. **`G2_scaling_covariance`:** Survives rescaling, gauge shifts, and symmetry normalisation.
3. **`G3_norm_or_averaging_bypass`:** Preserves sign/phase structure and distinguishes zero survivors from one.
4. **`G4_global_nonconvex_coupling`:** Couples interacting steps simultaneously without time-free convex capacity dilution.
5. **`G5_trivial_offset_subtraction`:** Subtracts known algebraic offsets and matches random nulls by size, degree, or height.
6. **`G6_multiscale_preregistration`:** Pre-registers a monotone margin across increasing scales before coding.

## 2. Permanent Dead-End Ledger (`DE-XXXX`)

- Read `DEAD_ENDS_CATALOGUE.md` before proposing any new hypothesis.
- Allocate the next sequential ID with `prooflab dead-end next --catalogue DEAD_ENDS_CATALOGUE.md`.
- Record every killed probe with its exact counterexample, scale, and hard rule so future sessions never repeat the same turn.
- Keep mirror catalogues byte-identical (`prooflab dead-end sync --catalogue ... --mirror ...`).

<!-- APAF Bioinformatics | anti-treadmill-gate/SKILL.md | Approved | 2026-12-21 -->
