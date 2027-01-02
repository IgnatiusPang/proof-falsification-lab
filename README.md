# `proof-falsification-lab`

A lightweight, **domain-agnostic** Python engine for running disciplined, falsification-first mathematical and scientific research (Zenodo Concept DOI `10.5281/zenodo.25548622`, `v0.7.0`), distilled from the formal-verification and rapid-triage workbench of [`collatz-lean4-draft-manuscripts`](references.md) (Concept DOI `10.5281/zenodo.24750297`).

Zero hardcoding to any specific conjecture: drop it onto number theory, combinatorics, graph theory, Lean 4 formalisation projects, or rigorous bioinformatics workflows.

## Why Use This Engine?

Most failed research campaigns waste weeks polishing proofs or running heavy simulations on ideas that could have been killed in five minutes. `proof-falsification-lab` enforces five practical habits:

1. **Paper-first gating (`paper_gate.py`):** Block coding until a candidate explains why it fails on adversarial foils, resists rescaling covariance, avoids premature norm/averaging collapse, subtracts trivial offsets, and pre-registers a multi-scale prediction.
2. **Adversarial foil screening (`foil_gate.py`):** Separate real target systems from mimic foils (sign flips, rescaled copies, local ghosts, or dense random decoys), tracking primitive and scaled cases independently.
3. **3-stage multi-scale triage (`rapid_triage.py`):** Catch small-scale mirages, closing margins, and `foil >= target` inversions (`foil_margin_last`) automatically, emitting ready-to-log `DE-XXXX` dead-end skeletons.
4. **Exact rational verification (`exact_algebra.py`):** Verify Farkas LP duals strictly in `fractions.Fraction` arithmetic (zero floating-point phantom models), cross-check integer transfer matrices against SymPy resolvents `(I - z T)^{-1}`, and emit clean Lean 4 candidate theorem stubs.
5. **Continuous proof & manuscript hygiene (`lean_auditor.py`, `manuscript_auditor.py`, `zenodo_release.py`):** Audit Lean 4 trees for zero `sorry`/`admit`/`native_decide`, standard axiom footprints, file-size modularity, transitive import cones, exact `.tex`-to-`.lean` line references, `>= 300` DPI PNG metadata, British spelling, zero em dashes, zero-loop Python AST compliance, and committed-tree Zenodo releases.

## Installation

Core requires **Python >= 3.9** and **zero third-party dependencies**:

```bash
# Minimal stdlib-only install
pip install --no-deps -e .

# With optional SymPy (symbolic resolvents) and SciPy (HiGHS LP solver)
pip install -e ".[all]"
```

## 4-Step Quickstart for a Brand-New Problem

```bash
# 1. Scaffold a new research workspace
prooflab init-project ../my-new-conjecture --name "My New Conjecture"

# 2. Fill out the 6-gate paper worksheet before writing any probe code
cat ../my-new-conjecture/PAPER_GATE_WORKSHEET.md

# 3. Screen candidate ideas with FoilGate, RapidTriageRunner, and exact duals
#    (see examples/number_theory_demo.py and examples/graph_motif_demo.py)
python3 examples/number_theory_demo.py
python3 examples/graph_motif_demo.py

# 4. Log killed hypotheses permanently & audit code/proofs/manuscripts
prooflab dead-end next --catalogue ../my-new-conjecture/DEAD_ENDS_CATALOGUE.md
prooflab audit-ast src tests examples --max-lines 500
```

## Architecture

| Module | Primary Symbols | Purpose |
| :--- | :--- | :--- |
| `proof_lab.core` | `Verdict`, `ProbeResult`, `BaseDomainAnalyzer`, `BaseProbe`, `BaseSymbolicEngine`, `ExperimentRegistry` | Zero-cycle OOP ABC hierarchy, result envelopes, and declarative experiment registry. |
| `proof_lab.paper_gate` | `DEFAULT_PAPER_GATES`, `PaperGateQuestion`, `PaperGateSubmission`, `PaperGateAuditor` | Configurable 6-gate pre-code intake audit and Markdown worksheet generator. |
| `proof_lab.foil_gate` | `Hypothesis`, `FoilCase`, `FoilGate`, `FoilReport` | Generic adversarial foil harness separating primitive and scaled test cases. |
| `proof_lab.rapid_triage` | `TriageHypothesisSpec`, `TriageMetric`, `RapidTriageConfig`, `RapidTriageRunner` | 3-stage multi-scale funnel with `foil_margin_last` reversal detection and `DE-XXXX` skeletons. |
| `proof_lab.dead_end_ledger` | `DeadEndEntry`, `DeadEndLedger`, `init_empty_catalogue` | Permanent `DE-XXXX` catalogue parser, ID allocator, mirror-sync checker, and taxonomy builder. |
| `proof_lab.exact_algebra` | `rref_rank`, `exact_det`, `log2_rational_bounds`, `verify_exact_rat_lp_dual`, `solve_and_certify_lp`, `TransferMatrixResolvent`, `LeanIdentityEmitter` | Pure-`Fraction` exact linear algebra, Farkas LP dual certification, guarded SymPy resolvents, and Lean 4 stub emission. |
| `proof_lab.lean_auditor` | `LeanAuditConfig`, `LeanKernelAuditor`, `parse_axiom_log` | Lean 4 axiom allowlist, forbidden-tactic scanner, file-size ceiling, and import-cone stats. |
| `proof_lab.manuscript_auditor` | `ManuscriptAuditConfig`, `ManuscriptAuditor`, `audit_python_ast`, `png_dpi` | Bidirectional `.tex`/`.md` to Lean line check, `DE-XXXX` refs, PNG `pHYs` DPI check, style hygiene, and AST zero-loop linter. |
| `proof_lab.zenodo_release` | `ZenodoConfig`, `VersionBumper`, `GitArchivePackager`, `ZenodoPublisher` | Semver bumper, committed-tree `git archive` packager, and Concept-DOI Zenodo API client. |
| `proof_lab.domains.heesch` | `HEESCH_PAPER_GATES`, `HEESCH_FAMILY_RULES`, `HeeschTileSpec`, `HeeschPatchWitness`, `build_heesch_foil_gate`, `verify_heesch_witness`, `parse_heesch_sat_text` | Pluggable Heesch-number domain pack: 6-gate paper profile, Foils H1--H5, and fail-closed stdlib polyform/corona verifier. |
| `proof_lab.handle_synth` | `AsymptoticRate`, `ProofMorphism`, `HandlePredicate`, `HandleSynthesisEngine`, `parse_wall3_family_ledger`, `run_benchmark_suite`, `get_benchmark_context` | Inverse-obstruction proof-architecture synthesis, symbolic asymptotic budget closure, drop-one-handle ablation, Minimal Unsatisfiable Core (MUS), and `0`-bit handle redundancy alarm across Wall 3, Wall 2, Wall 1C, and `Erdős #470`. |
| `proof_lab.micro_morphisms` & `bridge_interp` & `lit_compiler` & `twin_world_cegis` & `auto_handle` | `synthesise_hybrid_bridges`, `get_bridge_ladder`, `compile_theorem_card`, `test_card_against_regime`, `TwinWorldSandbox`, `run_twin_calibration`, `distil_from_twin_verdict` | Open-shelf discovery loop (`v0.4.0`): `1-Bridge-Away` micro-morphism hybrid search, quantitative stepping-stone ladders, caveat-aware external theorem compiler, exact Twin-World CEGIS sandbox, and `0`-bit auto-handle distillation. |
| `proof_lab.cegis_expr` & `cegis_evolve` & `domains.collatz_plus1_evolve` | `ExprNode`, `audit_ast_stage0`, `fit_exact_rational_combination`, `run_coevolutionary_cegis`, `run_mode1_positivity_coevolution`, `run_baby_b_asymmetric_majorant_coevolution` | Zero-quota co-evolutionary CEGIS discovery (`v0.5.0`): MAP-Elites AST evolution with Stage 0 coboundary/cheat blocking, exact `Fraction` inner-loop weight fitting, Player-2 adversarial holdout hunting, Mode I positivity sandbox, and certified mod-`2^B` window majorants. |
| `proof_lab.farkas_lp` & `farkas_colgen` & `seq_dsl` & `domains.collatz_seq_colgen` | `solve_l1_max_margin_master`, `eliminate_feature_subspace`, `farkas_reduced_cost`, `run_farkas_column_generation`, `SeqTrace`, `SeqExpr`, `evolve_pricing_candidates`, `run_mode2_seq_colgen_discovery` | Farkas dual-guided column generation and compositional sequence DSL (`v0.6.0`): exact unit-`L1` max-margin LP (HiGHS plus pure-stdlib Bland-rule Simplex fallback), exact `Fraction` weak-duality certification, linear/quadratic subspace elimination, reduced-cost guidance, behavioural foil-mask niching, and Stage-0/gauge-checked sequence discovery. |
| `proof_lab.cli` | `build_parser`, `main` (`prooflab`) | Unified CLI exposing all workflows (`heesch-*`, `handle-*`, `micro-synth`, `bridge-ladder`, `lit-spec`, `twin-sieve`, `auto-handle`, `cegis-evolve`, `farkas-elim`, `colgen-discover`). |

## CLI Reference

| Command | Example |
| :--- | :--- |
| `prooflab init-project` | `prooflab init-project ./study --name "Study"` |
| `prooflab paper-gate` | `prooflab paper-gate --profile heesch --template` or `--spec candidate.json` |
| `prooflab heesch-verify` | `prooflab heesch-verify witness.json` (or `.heesch` plain-text witness) |
| `prooflab heesch-foils` | `prooflab heesch-foils` (lists Foils H1--H5 & positive controls) |
| `prooflab dead-end` | `prooflab dead-end next|stats|sync --catalogue DEAD_ENDS_CATALOGUE.md [--mirror M]` |
| `prooflab audit-ast` | `prooflab audit-ast src tests examples --max-lines 500` |
| `prooflab audit-lean` | `prooflab audit-lean ./lean4 --axiom-log AXIOM_AUDIT_LOG.txt --cone Main.lean` |
| `prooflab audit-manuscript` | `prooflab audit-manuscript --files paper.tex README.md --python-files scripts/` |
| `prooflab symbolic-matrix` | `prooflab symbolic-matrix --rows "1,1;1,0" --label no00 --terms 8` |
| `prooflab handle-synth` | `prooflab handle-synth --regime all` (or `p3_a1`, `p5_twin`, `wall1c_positive_cycles`, `erdos470_odd_weird`) |
| `prooflab handle-ablation` | `prooflab handle-ablation --regime p3_a1 --ledger wall3_q1_family_ledger.json --cutoff-de 623` |
| `prooflab handle-redundancy` | `prooflab handle-redundancy --regime p5_twin --candidate H1_ABSTRACT_MARTINGALE_L2_BMO --ledger wall3_q1_family_ledger.json` |
| `prooflab micro-synth` | `prooflab micro-synth --regime wall1c_micro` (or `wall2_micro_eff`, `wall2_micro_full`) |
| `prooflab bridge-ladder` | `prooflab bridge-ladder --regime wall2_micro_eff` (emits `PaperGate` + `RapidTriage` rung schemas) |
| `prooflab lit-spec` | `prooflab lit-spec --regime p5_twin [--card eberhard_varju_2021]` (query briefs & Wall XII caveat audit) |
| `prooflab twin-sieve` | `prooflab twin-sieve --domain collatz_wall1c` (or `collatz_wall1c_multiscale`, `collatz_wall2`, `collatz_wall3`, `collatz_plus1_mode1`, `erdos470`) |
| `prooflab cegis-evolve` | `prooflab cegis-evolve --profile mode1_positivity --generations 25 --rounds 3` (or `--profile baby_b_halo`) |
| `prooflab farkas-elim` | `prooflab farkas-elim --domain all --degree 2 [--stdlib-only]` (exact linear/quadratic subspace elimination) |
| `prooflab colgen-discover` | `prooflab colgen-discover --profile planted_seq --rounds 4 --evals 180` (or `mode2_seq`, `multiwall_audit`) |
| `prooflab auto-handle` | `prooflab auto-handle --domain collatz_wall1c --existing H_W1C_SIGN_SYMMETRY` (`0`-bit-gated distillation) |
| `prooflab zenodo` | `prooflab zenodo --root . --slug my-repo --bump patch` or `--package-only` |

## Reusable AI Agent Skills

Ready-to-copy, domain-agnostic skill definitions live in `agent_skills/` (`anti-treadmill-gate`, `falsification-lab`, `exact-dual-gate`, `heesch-falsification-gate`, `handle-redundancy-gate`, `open-shelf-discovery`). Copy any folder into a new repository's `.agents/skills/` directory to reuse the same disciplined workflow across projects.

## Running Tests & Audits

```bash
# Bare stdlib Python (zero optional dependencies)
PYTHONPATH=src python3 -m unittest discover -s tests -t . -p "test_*.py" -v

# Zero-loop AST & hygiene self-audit
PYTHONPATH=src python3 -m proof_lab audit-ast src tests examples --max-lines 500

# Worked examples
PYTHONPATH=src python3 examples/number_theory_demo.py
PYTHONPATH=src python3 examples/graph_motif_demo.py
```

## Engineering Conventions

- Python `>= 3.9` compatible (`from __future__ import annotations`, no `dataclass(slots=True)`, no `int.bit_count()`).
- Strictly AST-audited **zero imperative loops** (`map`, `filter`, `functools.reduce`, `itertools`; zero `for`/`while`, zero multi/filtered comprehensions).
- British spelling in prose and docstrings, zero Unicode em dashes (`U+2014`), and `< 500` lines per module.

## Citation & Licence

Licensed under the [Apache License, Version 2.0](LICENSE). If you use this toolkit, please cite [CITATION.cff](CITATION.cff) (Zenodo Concept DOI `10.5281/zenodo.25548622`, `v0.6.0`; see [references.md](references.md)). Extracted from [`collatz-lean4-draft-manuscripts`](references.md) (Zenodo Concept DOI `10.5281/zenodo.24750297`).

<!-- APAF Bioinformatics | README.md | Approved | 2027-01-02 -->
