"""Unified multi-domain benchmarks for `HandleSynthesisEngine`.

Combines Wall 3 (`handle_wall3.py`) with Wall 2 fixed-barrier power saving,
Wall 1C positive-cycle exclusion, and cross-domain `Erdos #470` portability.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from ..handle_synth import HandleSynthesisEngine
from ..handle_types import (
    AsymptoticRate,
    HandlePredicate,
    ProofMorphism,
    RegimeSpec,
    SynthesisReport,
    pipeline_tags,
)
from .handle_wall3 import (
    build_measure_floor_morphisms,
    build_wall3_handles,
    build_wall3_regimes,
)


def _ok(_regime: RegimeSpec) -> Tuple[bool, str]:
    return (True, "ok")


def _rate_const(rate: AsymptoticRate):
    return lambda _regime: rate


# =============================================================================
# 1. Wall 2 Fixed-Barrier Domain (Beyond 0.050044 vs. Beyond Lundberg c' = 1)
# =============================================================================


def build_wall2_morphisms() -> Tuple[ProofMorphism, ...]:
    """Generic fixed-barrier stopping-time morphisms for Wall 2."""

    def _req_allow_ineff(r: RegimeSpec) -> Tuple[bool, str]:
        return (
            (True, "ok")
            if r.param_bool("allow_ineffective_diophantine")
            else (False, "requires ineffective Subspace/abc axiom")
        )

    return (
        ProofMorphism("one_window_terras_cramer", "1-Window Terras/Cramer Binomial Bound (PT #337)", "RAW_ORBIT_SPACE", "ONE_WINDOW_CRAMER", frozenset(("sign_symmetric", "one_window", "effective")), _rate_const(AsymptoticRate(label="c'=0.050044")), _ok),
        ProofMorphism("coset_parseval_two_window", "Un-Excised 2-Window Coset-Parseval / Quartic Bound (PT #339)", "ONE_WINDOW_CRAMER", "BEYOND_CRAMER", frozenset(("sign_symmetric", "coset_parseval_satellite", "effective")), _rate_const(AsymptoticRate(constant_cap=0.04853, label="cap(0.04853<c0)")), _ok),
        ProofMorphism("subspace_diophantine_multiwindow", "Super-Linear Chunk Concentration + Subspace Theorem / Gowers U^3", "ONE_WINDOW_CRAMER", "BEYOND_CRAMER", frozenset(("sign_symmetric", "diophantine_s_unit", "ineffective")), _rate_const(AsymptoticRate(label="c'=0.07014")), _req_allow_ineff),
        ProofMorphism("effective_multiwindow_carry_cancel_ABSTRACT", "Effective Zero-Axiom Power-of-3 Excised Multi-Window Decay", "ONE_WINDOW_CRAMER", "BEYOND_CRAMER", frozenset(("sign_symmetric", "effective", "excised_power_of_3")), _rate_const(AsymptoticRate(label="c'>0.050044")), _ok, is_proved=False, abstract_spec="Prove an effective zero-axiom bound excising the 26 power-of-3 quartic spikes and bypassing PT #339 Coset-Parseval satellite floors."),
        ProofMorphism("gowers_higher_window_push", "Higher-Order Gowers U^s Multi-Window Amplification", "BEYOND_CRAMER", "BEYOND_LUNDBERG_ONE", frozenset(("sign_symmetric", "gowers_modular")), _rate_const(AsymptoticRate(constant_cap=0.08, label="B_crit=3.8992<4")), _ok),
        ProofMorphism("plus1_asymmetric_orbit_closure_ABSTRACT", "Non-Symmetric +1 Global Orbit Exclusion Breaking Lundberg theta_* = 1", "BEYOND_CRAMER", "BEYOND_LUNDBERG_ONE", frozenset(("sign_asymmetric_plus1", "global_integrality")), _rate_const(AsymptoticRate(label="c'>1")), _ok, is_proved=False, abstract_spec="Couple real integer positivity and +1 asymmetry to beat Lundberg theta_* = 1 while failing explicitly on 3x + 5 positive cycles {19, 23}."),
    )


def build_wall2_handles() -> Tuple[HandlePredicate, ...]:
    """Handle constraints for Wall 2 (`DE-0670..DE-0677`, `PT #339`, `post/235`)."""

    def _w2_sat(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "blocked by PT #339 Coset-Parseval satellite and 73.99% power-of-3 quartic mass") if "coset_parseval_satellite" in pipeline_tags(p) else (False, "ok")

    def _w2_gowers(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "blocked by post/235 Gowers U^inf ceiling B_crit = 3.8992 < 4") if "gowers_modular" in pipeline_tags(p) else (False, "ok")

    def _w2_lundberg(p: Tuple[ProofMorphism, ...], r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "sign-symmetric fixed-barrier rate cannot exceed Lundberg theta_* = 1 (3x+5 cycles)") if (r.goal_state == "BEYOND_LUNDBERG_ONE" and "sign_asymmetric_plus1" not in pipeline_tags(p)) else (False, "ok")

    return (
        HandlePredicate("H_W2_COSET_PARSEVAL", "PT #339 Coset-Parseval & Power-of-3 Spike", "PT339_Satellite", ("DE-0670", "DE-0673", "DE-0676"), _w2_sat, "Excise power-of-3 quartic spikes and bypass Coset-Parseval."),
        HandlePredicate("H_W2_GOWERS_BCRIT", "Gowers U^inf B_crit = 3.8992 Ceiling", "rStation_post235", ("DE-0674", "DE-0677"), _w2_gowers, "Do not rely on higher-window Gowers amplification to pass c' = 1."),
        HandlePredicate("H_W2_LUNDBERG_SIGN", "Lundberg theta_* = 1 & 3x+5 Symmetry Wall", "3x+5@19,23", ("DE-0670", "DE-0681"), _w2_lundberg, "Must break 3x+5 / 3x-1 symmetry to push c' > 1."),
    )


def build_wall2_regimes() -> Dict[str, RegimeSpec]:
    """Return Wall 2 fixed-barrier test regimes."""
    return {
        "wall2_beyond_cramer_ineff": RegimeSpec("wall2_beyond_cramer_ineff", "wall2_fixed_barrier", "RAW_ORBIT_SPACE", "BEYOND_CRAMER", False, {"allow_ineffective_diophantine": True}, frozenset(("PT339_Satellite",)), "Wall 2 prose regime: beating c' = 0.050044 allowing ineffective Subspace Theorem.", "Closed in prose by rStation 67/93/102/498 (c' = 0.07014); collatz_conjecture_closed = false"),
        "wall2_beyond_cramer_eff": RegimeSpec("wall2_beyond_cramer_eff", "wall2_fixed_barrier", "RAW_ORBIT_SPACE", "BEYOND_CRAMER", False, {"allow_ineffective_diophantine": False}, frozenset(("PT339_Satellite",)), "Wall 2 zero-axiom effective Lean 4 regime: beating c' = 0.050044 without Subspace/abc.", "unconditional_c_prime_gt_cramer_achieved = false (open effective Lean 4 target)"),
        "wall2_beyond_lundberg_one": RegimeSpec("wall2_beyond_lundberg_one", "wall2_fixed_barrier", "RAW_ORBIT_SPACE", "BEYOND_LUNDBERG_ONE", False, {"allow_ineffective_diophantine": True}, frozenset(("PT339_Satellite", "rStation_post235", "3x+5@19,23")), "Wall 2 full-closure pincer: pushing c' > 1 to exclude all cycles and divergence.", "collatz_conjecture_closed = false"),
    }


# =============================================================================
# 2. Wall 1C Positive-Cycle Domain (DE-0001..DE-0682, Walls I..VIII)
# =============================================================================


def build_wall1c_morphisms() -> Tuple[ProofMorphism, ...]:
    """Representative 2015-2026 Wall 1C proof paradigms + missing-primitive placeholder."""
    return (
        ProofMorphism("unsigned_parseval_mellin", "Unsigned Parseval / L^4 Mellin Halo Bound", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("unsigned_fourier", "sign_symmetric")), _rate_const(AsymptoticRate(constant_cap=0.9637, label="top_3.63pct_halo")), _ok),
        ProofMorphism("baker_wu_linear_forms", "Baker / Rhin / Wu Linear Forms in log 2, log 3", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("linear_forms_log", "sign_asymmetric_plus1")), _rate_const(AsymptoticRate(constant_cap=0.5, label="dirichlet_convergents")), _ok),
        ProofMorphism("convex_lp_sdp_box", "Finite-Box Convex LP / SDP / Newman Relaxation", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("convex_relaxation",)), _rate_const(AsymptoticRate(constant_cap=0.6667, label="soliton_2_3")), _ok),
        ProofMorphism("fixed_arity_s_unit_subspace", "Fixed-Arity S-Unit / Subspace / Zsigmondy Bound", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("fixed_arity_s_unit",)), _rate_const(AsymptoticRate(exp_rate=0.241, label="hmin2_arity_0.241L")), _ok),
        ProofMorphism("pure_modular_terras_sieve", "Pure mod 2^k / mod 3^N / Adaptive Carry Transducer", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("pure_modular", "sign_symmetric")), _rate_const(AsymptoticRate(exp_rate=math.log(4.0), label="transducer_4^K")), _ok),
        ProofMorphism("statistical_atom_floor_transfer", "Uniform 3-Adic Atom Floor / Statistical Averaging", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("statistical_averaging", "sign_symmetric")), _rate_const(AsymptoticRate(constant_cap=0.99, label="poisson_0_vs_1")), _ok),
        ProofMorphism("non_modular_positivity_carry_coupling_ABSTRACT", "Non-Modular Real Positivity x_j >= 1 Coupled to +1 Carry Propagation", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", frozenset(("positivity_carry_lock", "sign_asymmetric_plus1", "global_integrality", "handles_hmin2", "kills_z6_ghosts")), _rate_const(AsymptoticRate(label="exact_zero")), _ok, is_proved=False, abstract_spec="Couple real integer positivity (x_j >= 1) directly to +1 binary carry propagation across Theta(L) h_min = 2 runs without Baker/Wu, unsigned Parseval, or convex box relaxations, failing on 3x-1 (5,17), 3x+5 (19,23), and wEvader65."),
    )


def build_wall1c_handles() -> Tuple[HandlePredicate, ...]:
    """Core irreducible Wall 1C handles distilled from `DE-0001..DE-0682`."""

    def _w1_sign(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails Wall I: symmetric under (c, slope) -> (-c, other side) on 3x-1 & 3x+5") if ("sign_asymmetric_plus1" not in pipeline_tags(p)) else (False, "ok")

    def _w1_parseval(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails Wall III: 50/50 Parseval equipartition & top-3.63% Mellin halo") if ("unsigned_fourier" in pipeline_tags(p)) else (False, "ok")

    def _w1_ghost(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        t = pipeline_tags(p)
        return (True, "fails Wall IV: admits Z_(6) rational ghost wEvader65 or 2/3 soliton phantom") if ("convex_relaxation" in t or "pure_modular" in t) else (False, "ok")

    def _w1_dirichlet(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails Wall V: Dirichlet convergent wall & 2^(0.949956 S) entropy chasm") if ("linear_forms_log" in pipeline_tags(p)) else (False, "ok")

    def _w1_hmin2(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails Wall VI: linear-arity h_min = 2 carry chains (0.241 L runs) & 4^K blow-up") if ("handles_hmin2" not in pipeline_tags(p)) else (False, "ok")

    def _w1_poisson(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails Wall II: Poisson variance floor cannot separate 0 from 1 integer") if ("statistical_averaging" in pipeline_tags(p)) else (False, "ok")

    return (
        HandlePredicate("H_W1C_SIGN_SYMMETRY", "Wall I: 3x-1 / 3x+5 Sign-Reflection Symmetry", "3x-1@5,17_and_3x+5@19,23", ("DE-0016", "DE-0625", "DE-0682"), _w1_sign, "Must break 3x-1 and 3x+5 symmetry."),
        HandlePredicate("H_W1C_POISSON_ZERO_ONE", "Wall II: Poisson 0-vs-1 Averaging Floor", "SB612_PoissonFloor", ("DE-0183", "DE-0219"), _w1_poisson, "Must prove exact emptiness, not density-0 averaging."),
        HandlePredicate("H_W1C_PARSEVAL_HALO", "Wall III: 50/50 Parseval & Top-3.63% Mellin Halo", "SB595_SB615", ("DE-0219", "DE-0267"), _w1_parseval, "Must preserve signed phase cancellation across a*3^v rays."),
        HandlePredicate("H_W1C_Z6_SOLITON_GHOST", "Wall IV: Z_(6) Ghosts & Convex Soliton Phantoms", "wEvader65_and_F8F9", ("DE-0016", "DE-0682"), _w1_ghost, "Must forbid rational Z_(6) cycles and fractional convex phantoms."),
        HandlePredicate("H_W1C_DIRICHLET_ENTROPY", "Wall V: Dirichlet Convergents & 2^(0.95 S) Entropy", "Convergents_log2_3", ("DE-0042", "DE-0043"), _w1_dirichlet, "Must close super-polynomial height without Baker/Wu alone."),
        HandlePredicate("H_W1C_REGIMEB_HMIN2", "Wall VI: Linear-Arity h_min = 2 Carry Chains", "RegimeB_0.241L", ("DE-0247", "DE-0254", "DE-0326"), _w1_hmin2, "Must handle Theta(L) short carry-coupled runs."),
    )


def build_wall1c_regime() -> RegimeSpec:
    """Return Wall 1C universal positive-cycle exclusion regime."""
    return RegimeSpec("wall1c_positive_cycles", "wall1c_cycles", "RAW_CYCLE_EQ", "UNIVERSAL_NO_CYCLES", False, {"entropy": 0.949956, "hmin2_density": 0.241}, frozenset(("3x-1@5,17", "3x+5@19,23", "wEvader65", "F8_F9_soliton", "RegimeB_hmin2")), "Universal positive non-trivial Collatz cycle exclusion (Wall 1C).", "collatz_conjecture_closed = false (open classical problem)")


# =============================================================================
# 3. Cross-Domain Portability Outside Collatz: Erdos #470 (Odd & Primitive Weird)
# =============================================================================


def build_erdos470_morphisms() -> Tuple[ProofMorphism, ...]:
    """Elementary number-theory morphisms for Erdos #470 (weird numbers)."""
    return (
        ProofMorphism("abundancy_monotonicity_only", "Pure Abundancy-Index Upper Bound Without Subset-Sum Check", "RAW_WEIRD_PRED", "OMEGA_GE_6_THEOREM", frozenset(("abundancy_only",)), _rate_const(AsymptoticRate(constant_cap=0.5, label="fails_omega_3_to_5")), _ok),
        ProofMorphism("finite_n_brute_search", "Bounded Finite-n Search Below 10^21 (No Universal Closure)", "RAW_WEIRD_PRED", "OMEGA_GE_6_THEOREM", frozenset(("finite_horizon",)), _rate_const(AsymptoticRate(constant_cap=0.5, label="bounded_n")), _ok),
        ProofMorphism("euler_product_support_pruning", "Euler-Product Abundancy Bound sigma(n)/n < prod p/(p-1) -> Finite Prime Patterns", "RAW_WEIRD_PRED", "FINITE_PRIME_SUPPORT_TREE", frozenset(("euler_abundancy", "universal_omega")), _rate_const(AsymptoticRate(label="O(1)")), _ok),
        ProofMorphism("subset_sum_pseudoperfect_cert", "Explicit Divisor Subset-Sum Certificate Ruling Out All Surviving Patterns", "FINITE_PRIME_SUPPORT_TREE", "OMEGA_GE_6_THEOREM", frozenset(("subset_sum_cert", "universal_omega")), _rate_const(AsymptoticRate(label="O(1)")), _ok),
        ProofMorphism("prime_gap_semi_primitive_2kpq", "Melfi (2015) Semi-Primitive 2^k p q Construction Under Prime-Gap Bound", "PRIME_GAP_HYP", "INF_PRIMITIVE_WEIRDS", frozenset(("prime_gap_lift", "explicit_weird_family")), _rate_const(AsymptoticRate(label="O(1)")), _ok),
        ProofMorphism("naive_multiples_of_70", "Taking Multiples 70*m (Fails Primitivity Requirement)", "PRIME_GAP_HYP", "INF_PRIMITIVE_WEIRDS", frozenset(("non_primitive_multiples",)), _rate_const(AsymptoticRate(constant_cap=0.0, label="not_primitive")), _ok),
    )


def build_erdos470_handles() -> Tuple[HandlePredicate, ...]:
    """Domain handles for Erdos #470 odd weird omega(n) >= 6 and primitive weirds."""

    def _e_abun(p: Tuple[ProofMorphism, ...], r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "abundancy > 2 alone admits odd abundant pseudoperfect numbers like 945 (omega = 3)") if (r.goal_state == "OMEGA_GE_6_THEOREM" and "subset_sum_cert" not in pipeline_tags(p)) else (False, "ok")

    def _e_fin(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "finite-n scan cannot close universal odd-weird omega(n) >= 6") if "finite_horizon" in pipeline_tags(p) else (False, "ok")

    def _e_prim(p: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "multiples of 70 are weird yet not primitive weird (divisible by 70)") if "non_primitive_multiples" in pipeline_tags(p) else (False, "ok")

    return (
        HandlePredicate("H_E470_ABUNDANT_PSEUDOPERFECT_FOIL", "Odd Abundant Pseudoperfect Foil (n = 945, omega = 3)", "n=945_pseudoperfect", ("E470-F1",), _e_abun, "Must couple Euler abundancy pruning with explicit divisor subset-sum exclusion."),
        HandlePredicate("H_E470_FINITE_SCAN_NO_CLOSURE", "Finite-n Verification Cutoff Barrier (Fang 10^21)", "Fang_1e21_cutoff", ("E470-F2",), _e_fin, "Must quantify universally over all prime supports via Euler product."),
        HandlePredicate("H_E470_NON_PRIMITIVE_FOIL", "Non-Primitive Weird Multiple Foil (70 * p)", "70_multiples", ("E470-F3",), _e_prim, "Must certify no proper divisor is already weird."),
    )


def build_erdos470_regimes() -> Dict[str, RegimeSpec]:
    """Return cross-domain Erdos #470 portability benchmarks."""
    return {
        "erdos470_odd_weird": RegimeSpec("erdos470_odd_weird", "erdos470", "RAW_WEIRD_PRED", "OMEGA_GE_6_THEOREM", False, {"omega_bound": 6}, frozenset(("n=945_pseudoperfect", "Fang_1e21_cutoff")), "Erdos #470 Tier-1 target: Liddy-Riedl (2018) omega(n) >= 6 for every odd weird n.", "Proved in literature (Liddy-Riedl 2018); ready for pure-kernel Lean 4 formalisation"),
        "erdos470_prim_weird": RegimeSpec("erdos470_prim_weird", "erdos470", "PRIME_GAP_HYP", "INF_PRIMITIVE_WEIRDS", False, {"gap_const": 0.1}, frozenset(("70_multiples",)), "Erdos #470 Tier-1 target: Melfi (2015) prime_gap_imp_inf_prim_weird.", "Proved in literature (Melfi 2015); ready for pure-kernel Lean 4 formalisation"),
    }


def run_benchmark_suite(max_len: int = 4) -> Dict[str, SynthesisReport]:
    """Run all 9 benchmark regimes across Wall 3, Wall 2, Wall 1C, and Erdos #470."""
    w3_eng = HandleSynthesisEngine(build_measure_floor_morphisms())
    w3_h = build_wall3_handles()
    w2_eng = HandleSynthesisEngine(build_wall2_morphisms())
    w2_h = build_wall2_handles()
    w1_eng = HandleSynthesisEngine(build_wall1c_morphisms())
    w1_reg = build_wall1c_regime()
    e4_eng = HandleSynthesisEngine(build_erdos470_morphisms())
    e4_h = build_erdos470_handles()

    pairs: Tuple[Tuple[str, SynthesisReport], ...] = (
        tuple(map(lambda kv: (kv[0], w3_eng.synthesise(kv[1], w3_h, max_len=max_len)), build_wall3_regimes().items()))
        + tuple(map(lambda kv: (kv[0], w2_eng.synthesise(kv[1], w2_h, max_len=max_len)), build_wall2_regimes().items()))
        + ((w1_reg.regime_id, w1_eng.synthesise(w1_reg, build_wall1c_handles(), max_len=max_len)),)
        + tuple(map(lambda kv: (kv[0], e4_eng.synthesise(kv[1], e4_h, max_len=max_len)), build_erdos470_regimes().items()))
    )
    return dict(pairs)


def get_benchmark_context(
    regime_id: str,
) -> Tuple[HandleSynthesisEngine, RegimeSpec, Tuple[HandlePredicate, ...]]:
    """Return `(engine, regime, handles)` for any built-in benchmark regime."""
    w3_regs = build_wall3_regimes()
    if regime_id in w3_regs:
        return (HandleSynthesisEngine(build_measure_floor_morphisms()), w3_regs[regime_id], build_wall3_handles())
    w2_regs = build_wall2_regimes()
    if regime_id in w2_regs:
        return (HandleSynthesisEngine(build_wall2_morphisms()), w2_regs[regime_id], build_wall2_handles())
    w1_reg = build_wall1c_regime()
    if regime_id == w1_reg.regime_id:
        return (HandleSynthesisEngine(build_wall1c_morphisms()), w1_reg, build_wall1c_handles())
    e4_regs = build_erdos470_regimes()
    if regime_id in e4_regs:
        return (HandleSynthesisEngine(build_erdos470_morphisms()), e4_regs[regime_id], build_erdos470_handles())
    valid = ", ".join(list_benchmark_regime_ids())
    raise ValueError(f"Unknown regime '{regime_id}'; expected one of: {valid}")


def list_benchmark_regime_ids() -> Tuple[str, ...]:
    """Return sorted tuple of all built-in benchmark regime identifiers."""
    return tuple(
        sorted(
            tuple(build_wall3_regimes().keys())
            + tuple(build_wall2_regimes().keys())
            + (build_wall1c_regime().regime_id,)
            + tuple(build_erdos470_regimes().keys())
        )
    )


def run_single_benchmark(regime_id: str, max_len: int = 4) -> SynthesisReport:
    """Run one named benchmark regime from `list_benchmark_regime_ids()`."""
    eng, reg, handles = get_benchmark_context(regime_id)
    return eng.synthesise(reg, handles, max_len=max_len)


__all__ = [
    "build_erdos470_handles",
    "build_erdos470_morphisms",
    "build_erdos470_regimes",
    "build_measure_floor_morphisms",
    "build_wall1c_handles",
    "build_wall1c_morphisms",
    "build_wall1c_regime",
    "build_wall2_handles",
    "build_wall2_morphisms",
    "build_wall2_regimes",
    "build_wall3_handles",
    "build_wall3_regimes",
    "get_benchmark_context",
    "list_benchmark_regime_ids",
    "run_benchmark_suite",
    "run_single_benchmark",
]

# APAF Bioinformatics | handle_benchmarks.py | Approved | 2027-01-01
