---
name: open-shelf-discovery
description: Open-shelf inverse-obstruction discovery loop combining fine-grained micro-morphism hybrid search, quantitative stepping-stone ladders, caveat-aware external theorem compilation, twin-world CEGIS invariant screening, and 0-bit auto-handle distillation.
---

<!-- APAF Metadata
last_verified_date: 2027-01-01
apaf_approved: true
apaf_version: "1.0.0"
apaf_org: APAF Bioinformatics
-->

# Open-Shelf Inverse-Obstruction Discovery Loop (`v0.4.0`)

Use this workflow on deep open conjectures where closed-shelf handle synthesis (`prooflab handle-synth`) returns `UNSAT` over currently proved primitives.

## 1. Five-Stage Open-Shelf Discovery Cycle

1. **Micro-Morphism Hybrid Seams (`1-Bridge-Away`):**
   ```bash
   prooflab micro-synth --regime wall1c_micro
   prooflab micro-synth --regime wall2_micro_eff
   ```
   Identifies clean proved `(prefix, suffix)` pairs across paradigm boundaries where one missing bridge closes the theorem without triggering poisoned handles.
2. **Quantitative Stepping-Stone Ladders:**
   ```bash
   prooflab bridge-ladder --regime wall2_micro_eff
   ```
   Emits an ordered baby-lemma ladder paired with ready-to-audit `PaperGateSubmission` and `RapidTriageConfig` schemas inheriting all mandatory foils.
3. **Spec-Driven Literature Queries & Caveat-Aware Theorem Cards:**
   ```bash
   prooflab lit-spec --regime p5_twin
   prooflab lit-spec --regime p5_twin --card eberhard_varju_2021
   ```
   Auto-blocks external papers whose caveats violate the target regime (prime-field-only, almost-all-moduli, polynomial-subgroup, carry-blind, or ineffective constants).
4. **Twin-World CEGIS Invariant Screening:**
   ```bash
   prooflab twin-sieve --domain collatz_wall1c
   prooflab twin-sieve --domain erdos470
   ```
   Screens candidate invariants against exact scale-matched adversarial twins, champion controls, and odd-$c$ rescaled gauge copies.
5. **Automatic `0`-Bit-Gated Handle Distillation:**
   ```bash
   prooflab auto-handle --domain collatz_wall1c --existing H_W1C_SIGN_SYMMETRY
   ```
   Promotes only genuinely informative counterexamples (`> 0` marginal bits) to `DE-XXXX` skeletons while tagging `0`-bit repeats `REDUNDANT_SKIP`.

<!-- APAF Bioinformatics | open-shelf-discovery/SKILL.md | Approved | 2027-01-01 -->
