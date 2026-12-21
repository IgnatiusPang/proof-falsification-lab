---
name: falsification-lab
description: Rapid Python/SymPy falsification workflow using FoilGate, RapidTriageRunner, and zero-loop AST hygiene before promoting any hypothesis to formal Lean 4 proof.
---

<!-- APAF Metadata
last_verified_date: 2026-12-21
apaf_approved: true
apaf_version: 1.0.0
apaf_org: APAF Bioinformatics
-->

# Falsification Lab Workflow

Decouple rapid discovery from heavy formalisation:

1. **Extend, do not fork:** Register new experiments via `ExperimentRegistry` and inherit `BaseDomainAnalyzer`, `BaseProbe`, and `BaseSymbolicEngine` from `proof_lab.core`.
2. **Screen foils first:** Encode mimic systems and known counterexamples as `FoilCase[T]` items inside `FoilGate`. Track primitive and scaled foils separately.
3. **Run multi-scale triage:** Pass declarative `TriageHypothesisSpec` entries into `RapidTriageRunner`. Always inspect `foil_margin_last` (catches `foil >= target` inversions hidden by `abs(target - foil)`).
4. **Promote only genuine survivors:** Start Lean 4 formalisation only when a hypothesis clears all scales, matched nulls, positive controls, and exact rational verification (`verify_exact_rat_lp_dual`).
5. **Enforce code hygiene:** Run `prooflab audit-ast src tests examples --max-lines 500` after every edit.

<!-- APAF Bioinformatics | falsification-lab/SKILL.md | Approved | 2026-12-21 -->
