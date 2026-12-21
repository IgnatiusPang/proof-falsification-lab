---
name: exact-dual-gate
description: Exact rational Farkas LP dual verification and surgical SymPy transfer-matrix protocol eliminating floating-point phantom models before Lean 4 formalisation.
---

<!-- APAF Metadata
last_verified_date: 2026-12-21
apaf_approved: true
apaf_version: 1.0.0
apaf_org: APAF Bioinformatics
-->

# Exact Dual Verification Gate

Never trust floating-point LP/SDP solvers alone to prove infeasibility or upper bounds:

1. **Rationalise and certify:** Run `solve_and_certify_lp(...)` (uses SciPy HiGHS when installed) and require `verify_exact_rat_lp_dual(...)` to return `certified=True` strictly in Python `Fraction` arithmetic.
2. **Reject negative multipliers or slack violations:** Any `y_ub < 0` or `A^T y_ub + A_eq^T y_eq < c` is an invalid dual (potential phantom model).
3. **Cross-check symbolic identities:** Use `TransferMatrixResolvent.analyse(...)` to verify `exact_viols == 0` between pure-integer series counts and SymPy rational resolvents `(I - z T)^{-1}`.
4. **Emit Lean 4 stubs:** Only after exact certification, export verified rational bounds via `LeanIdentityEmitter`.

<!-- APAF Bioinformatics | exact-dual-gate/SKILL.md | Approved | 2026-12-21 -->
