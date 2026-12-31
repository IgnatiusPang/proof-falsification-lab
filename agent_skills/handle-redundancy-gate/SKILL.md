---
name: handle-redundancy-gate
description: Pre-flight 0-bit handle redundancy alarm and inverse-obstruction proof-architecture synthesis workflow halting redundant research probes before coding or compute.
---

<!-- APAF Metadata
last_verified_date: 2027-01-01
apaf_approved: true
apaf_version: 1.0.0
apaf_org: APAF Bioinformatics
-->

# Handle Redundancy & Inverse-Obstruction Synthesis Gate

Run this gate before starting a new research wave, probe script, or Lean 4 formalisation track so that any candidate repeating already-active obstruction handles (`0.000` bits of new pruning) halts immediately.

## 1. Mandatory Pre-Wave `0`-Bit Redundancy Check

- **Wall 3 Collatz (`p3_a1`, `p3_subcrit`, `p5_twin`):**
  ```bash
  prooflab handle-redundancy --regime p5_twin \
    --candidate H1_ABSTRACT_MARTINGALE_L2_BMO \
    --ledger /path/to/wall3_q1_family_ledger.json
  ```
- **Wall 2 / Wall 1C / `Erdős #470` (or any custom regime):**
  ```bash
  prooflab handle-redundancy --regime erdos470_odd_weird \
    --candidate H_E470_ABUNDANT_PSEUDOPERFECT_FOIL \
    --existing H_E470_ABUNDANT_PSEUDOPERFECT_FOIL
  ```
- **Exit-code contract:** Exit code `1` (`ZERO_BIT_REDUNDANT_ALARM`) halts the probe immediately unless a reproducible counterexample breaks the existing handle witness. Exit code `0` (`NEW_CONSTRAINT_INFORMATION`) authorises proceeding to the paper-gate and fast falsifier.

## 2. Architecture Synthesis & `UNSAT` Gap-Driven Literature Queries

Run `prooflab handle-synth --regime <id>` to inspect surviving bilinear operator-splitting corridors (`SAT`) or exact Minimal Unsatisfiable Cores and `MissingPrimitiveSpec` targets (`UNSAT`) before running broad literature sweeps.

<!-- APAF Bioinformatics | handle-redundancy-gate/SKILL.md | Approved | 2027-01-01 -->
