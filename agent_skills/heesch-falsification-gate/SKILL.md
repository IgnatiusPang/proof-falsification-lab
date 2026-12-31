---
name: heesch-falsification-gate
description: >-
  Paper-first falsification gate, 5-foil non-tiling screening (fillable-hole 9-omino,
  off-grid sliding, non-isohedral aperiodic tilers, reflection tilers, and holed topology),
  Epoch AI prize bounds, and Lane B private isolation workflow for Heesch number research.
---

<!-- APAF Metadata -->
<!-- last_verified_date: 2026-12-31 -->
<!-- apaf_approved: true -->
<!-- apaf_version: "1.0.0" -->
<!-- apaf_org: APAF Bioinformatics -->

# Heesch Number Falsification & Verification Gate (`heesch-falsification-gate`)

Apply this skill before proposing, searching, or formalising any polyform family, corona solver, or non-tiling proof targeting Finite Heesch Number $\ge 7$.

## 1. Mandatory 6-Gate Paper Filter (`prooflab paper-gate --profile heesch`)

Do not write search or Lean 4 code until the candidate passes all six gates on paper:
1. `H1_fillable_hole_safety`: Refutes **relaxed (hole-allowing)** coronas, never disk-prefix only (catches `Foil H1`).
2. `H2_euclidean_snapping`: Allows reflections and states exact lattice-snapping preconditions (catches `Foil H2`/`H4`).
3. `H3_non_isohedral_nontiling`: Proves global non-tiling via Extension Theorem UNSAT or exact invariant, never isohedral-only checks (catches `Foil H3`).
4. `H4_epoch_ai_prize_bounds`: Declares Epoch AI limits (connected, hole-free, unmarked polyform, $\le 200$ cells, $\mathrm{span}_x + \mathrm{span}_y \le 29$) or general research scope (catches `Foil H5`).
5. `H5_beyond_basic_deadlock`: Explains how the family breaks `heesch_number_4`'s shared layer-7 rod deadlock (`DE-0002`).
6. `H6_multiscale_benchmark_repro`: Pre-registers exact `H = 0..6` + `Foil H1..H5` verification parity before large sweeps.

## 2. Fail-Closed Witness Verification & Lane B Hygiene

- Independently replay every candidate patch through `prooflab heesch-verify <witness.json>` before citing a corona count.
- Every UNSAT non-tiling proof must emit an LRAT certificate verifiable independently in Rust and Lean 4 (zero `native_decide`).
- Keep prize-targeting repositories strictly **private** with zero public Zenodo deposits until after public `rStation` first-publication + `math@epoch.ai` verification.

<!-- APAF Bioinformatics | SKILL.md | Approved | 2026-12-31 -->
