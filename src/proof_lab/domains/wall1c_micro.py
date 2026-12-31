"""Fine-grained micro-morphism decomposition of Wall 1C positive-cycle exclusion.

Splits monolithic 2015-2026 Wall 1C paradigms (Baker/Wu, Fourier/Mellin, block-Wu
word peeling, carry transducers, convex relaxations, and statistical atom floors)
into 15 composable sub-lemmas so `synthesise_hybrid_bridges` can identify exact
`1-Bridge-Away` cross-paradigm seams while rejecting all poisoned routes.
"""

from __future__ import annotations

import math
from typing import Tuple

from ..handle_synth import HandleSynthesisEngine
from ..handle_types import AsymptoticRate, HandlePredicate, ProofMorphism, RegimeSpec
from .handle_benchmarks import build_wall1c_handles, build_wall1c_regime


def _ok(_regime: RegimeSpec) -> Tuple[bool, str]:
    return (True, "ok")


def _rate(rate: AsymptoticRate):
    return lambda _regime: rate


def build_wall1c_micro_morphisms() -> Tuple[ProofMorphism, ...]:
    """Return 15 fine-grained Wall 1C sub-lemmas + 1 abstract missing bridge."""
    return (
        ProofMorphism(
            morphism_id="cycle_product_positivity_lift",
            title="Exact Positive-Orbit Product Identity 2^S / 3^m = prod (1 + 1/(3 x_j))",
            input_state="RAW_CYCLE_EQ",
            output_state="POSITIVITY_RATIO_IDENTITY",
            tags=frozenset(("sign_asymmetric_plus1", "positivity_product", "kills_z6_ghosts")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="positive_integer_divisibility_lift",
            title="Integral Divisibility Coupling (2^S - 3^m) | C(w) with x_min >= 1",
            input_state="POSITIVITY_RATIO_IDENTITY",
            output_state="DIVISIBILITY_COUPLED_CORE",
            tags=frozenset(("sign_asymmetric_plus1", "global_integrality", "kills_z6_ghosts")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="linear_form_log_ceiling",
            title="Baker / Rhin / Wu Linear Forms Lower Bound on |S log 2 - m log 3|",
            input_state="POSITIVITY_RATIO_IDENTITY",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("linear_forms_log", "sign_asymmetric_plus1")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.5, label="dirichlet_convergents")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="barina_computational_floor_patch",
            title="Computational Floor x_min >= 2^71 + Hercher Finite-m Cascade (m <= 91)",
            input_state="POSITIVITY_RATIO_IDENTITY",
            output_state="FINITE_M_EXCLUSION",
            tags=frozenset(("sign_asymmetric_plus1", "finite_horizon")),
            cost_fn=_rate(AsymptoticRate(label="m<=91")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="finite_m_to_universal_invalid",
            title="Attempted Extrapolation of Finite-m Cascade to All m -> infinity",
            input_state="FINITE_M_EXCLUSION",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("linear_forms_log", "finite_horizon")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.5, label="finite_m_cap")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="off_backbone_mellin_clearance",
            title="Unconditional L^4 Off-Backbone Mellin Clearance (SB #595: 96.374%)",
            input_state="RAW_CYCLE_EQ",
            output_state="HALO_RESIDUAL_3P63PCT",
            tags=frozenset(("mellin_l4_clearance",)),
            cost_fn=_rate(AsymptoticRate(label="96.374pct_cleared")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="unsigned_parseval_closure",
            title="Unsigned Cauchy-Schwarz / Parseval Closure Across Top-3.63% Halo (SB #615)",
            input_state="HALO_RESIDUAL_3P63PCT",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("unsigned_fourier", "sign_symmetric")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.9669, label="50_50_parseval_cap")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="sparse_block_wu_peeling",
            title="Zero-Axiom Block-Count Wu & (1^A,0^B)-Free Peeling (SB #622, #742-#748)",
            input_state="RAW_CYCLE_EQ",
            output_state="APERIODIC_HMIN2_CORE",
            tags=frozenset(("block_wu_peeling", "global_integrality")),
            cost_fn=_rate(AsymptoticRate(label="R(w)<=c*log(L)_cleared")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fixed_arity_s_unit_closure",
            title="Fixed-Arity S-Unit / Subspace / Zsigmondy Closure on h_min = 2 Core",
            input_state="APERIODIC_HMIN2_CORE",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("fixed_arity_s_unit",)),
            cost_fn=_rate(AsymptoticRate(exp_rate=0.241, label="hmin2_arity_0.241L")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fixed_total_numerator_injectivity",
            title="Exact Fixed-(L, m) Word-to-Numerator Injectivity C(w)",
            input_state="RAW_CYCLE_EQ",
            output_state="INJECTIVE_WORD_REPRESENTATION",
            tags=frozenset(("injective_word_map",)),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="exact_carry_transducer_system",
            title="Exact Base-2 / Base-3 Binary Carry Propagation Recurrence",
            input_state="RAW_CYCLE_EQ",
            output_state="CARRY_COUPLED_SYSTEM",
            tags=frozenset(("carry_recurrence",)),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="finite_state_transducer_hull",
            title="Adaptive Depth-K Transducer / mod 2^k Parity Closure (DE-0326)",
            input_state="CARRY_COUPLED_SYSTEM",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("pure_modular", "sign_symmetric")),
            cost_fn=_rate(AsymptoticRate(exp_rate=math.log(4.0), label="transducer_4^K")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="convex_lp_sdp_relaxation",
            title="Finite-Box Degree-r Convex LP / SDP / Newman Relaxation (SB #617)",
            input_state="RAW_CYCLE_EQ",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("convex_relaxation",)),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.6667, label="soliton_2_3")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="statistical_atom_floor_projection",
            title="Uniform 3-Adic Atom Floor / Statistical Averaging Projection (SB #612)",
            input_state="RAW_CYCLE_EQ",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("statistical_averaging", "sign_symmetric")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.99, label="poisson_0_vs_1")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="positivity_carry_divisibility_bridge_ABSTRACT",
            title="Non-Modular +1 Carry Propagation Coupled to Integral Divisibility on h_min = 2",
            input_state="DIVISIBILITY_COUPLED_CORE",
            output_state="UNIVERSAL_NO_CYCLES",
            tags=frozenset(("positivity_carry_lock", "sign_asymmetric_plus1", "global_integrality", "handles_hmin2", "kills_z6_ghosts")),
            cost_fn=_rate(AsymptoticRate(label="exact_zero")),
            precondition_fn=_ok,
            is_proved=False,
            abstract_spec=(
                "Couple the proved positivity-divisibility core ((2^S - 3^m) | C(w), x_j >= 1) "
                "directly to +1 binary carry propagation across Theta(L) h_min = 2 runs without "
                "Baker/Wu linear forms, unsigned Parseval, or convex box relaxations."
            ),
        ),
    )


def build_wall1c_micro_context() -> Tuple[HandleSynthesisEngine, RegimeSpec, Tuple[HandlePredicate, ...]]:
    """Return `(engine, regime, handles)` for fine-grained Wall 1C micro-synthesis."""
    base = build_wall1c_regime()
    reg = RegimeSpec(
        regime_id="wall1c_micro",
        domain=base.domain,
        start_state=base.start_state,
        goal_state=base.goal_state,
        require_summable_budget=base.require_summable_budget,
        params=base.params,
        active_foils=base.active_foils,
        description="Fine-grained 15-sublemma Wall 1C micro-morphism regime.",
        closure_note=base.closure_note,
    )
    return (HandleSynthesisEngine(build_wall1c_micro_morphisms()), reg, build_wall1c_handles())


__all__ = [
    "build_wall1c_micro_context",
    "build_wall1c_micro_morphisms",
]

# APAF Bioinformatics | wall1c_micro.py | Approved | 2027-01-01
