"""Fine-grained micro-morphism decomposition of Wall 3 `F2-A` and `F2-B` (`SB #758`, `#763`--`#765`).

Feeds the machine-checked Lean 4 building blocks from `SB #758` (Postnikov
Complex-Hadamard flatness), `SB #763` (zero-Jacobian fixed-total shell
disintegration, dead-coset vanishing, coset-orthogonal recursion), `SB #764`
(same-coset cross-term decomposition, projected `m <= n` conductor Parseval and
`L^2 -> L^1` mixing), and `SB #765` (coarse-fibre weighted high-conductor
Parseval, all-depth finite telescoping floor, `n = 3` Ramanujan lift-hit sign
dichotomy) back into `micro-synth` while preserving `handle_wall3.py`'s clean
pre-Wave-50 anti-hindsight back-test.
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
    pipeline_tags,
)
from .handle_wall3 import build_wall3_handles


def _ok(_regime: RegimeSpec) -> Tuple[bool, str]:
    return (True, "ok")


def _rate(rate: AsymptoticRate):
    return lambda _regime: rate


def build_wall3_micro_morphisms() -> Tuple[ProofMorphism, ...]:
    """Return proved `SB #758`/`#763`--`#765` micro-morphisms, dead-end traps, and gap specs."""

    def _req_positive_fibre_l2(r: RegimeSpec) -> Tuple[bool, str]:
        return (
            (True, "ok")
            if r.param_bool("supports_coarse_fibre_l2_linf")
            else (
                False,
                "1-step coarse-fibre L^2 -> L^infty defect delta > 1 (p5_twin Wave 140 min delta = 1.159)",
            )
        )

    def _req_deep_subcrit(r: RegimeSpec) -> Tuple[bool, str]:
        return (
            (True, "ok")
            if r.param_bool("is_deep_subcrit_wiener")
            else (False, "requires p * c_2(p, alpha) < 1 (alpha < log_2((p^2+1)/(p^2-1)))")
        )

    def _kl_cost(r: RegimeSpec) -> AsymptoticRate:
        kl = r.param_float("kl_box_mismatch", 0.0)
        return AsymptoticRate(exp_rate=kl, poly_deg=0.5, label="sqrt(d)*exp(D_KL*d)")

    return (
        ProofMorphism(
            morphism_id="sb763_zero_jacobian_shell_disintegration",
            title="SB #763 Zero-Jacobian Negative-Binomial Fixed-Total Shell Disintegration",
            input_state="RAW_MEASURE",
            output_state="FIXED_TOTAL_SHELL_DISINTEGRATION",
            tags=frozenset(("arithmetic_word", "fixed_total_conditioned", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(label="O(1) [zero KL mismatch]")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="sb763_coset_orthog_and_n2_anticlustering",
            title="SB #763 All-n Coset-Orthogonal Recursion, Diagonal p-Cancellation & n = 2 Anti-Clustering",
            input_state="FIXED_TOTAL_SHELL_DISINTEGRATION",
            output_state="SHELL_COSET_RECURSION_STATE",
            tags=frozenset(("arithmetic_word", "fixed_total_conditioned", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="sb764_same_coset_cross_and_projected_parseval",
            title="SB #764 Exact Same-Coset Cross-Term Split & Projected m <= n Conductor Parseval",
            input_state="SHELL_COSET_RECURSION_STATE",
            output_state="PROJECTED_CONDUCTOR_STRATIFIED_SHELL",
            tags=frozenset(("arithmetic_word", "fixed_total_conditioned", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="sb765_coarse_fibre_weighted_parseval",
            title="SB #765 Exact Coarse-Fibre Weighted High-Conductor Parseval & Within-Fibre L^2 -> L^infty",
            input_state="PROJECTED_CONDUCTOR_STRATIFIED_SHELL",
            output_state="COARSE_FIBRE_HIGH_CONDUCTOR_TAIL",
            tags=frozenset(
                ("arithmetic_word", "fixed_total_conditioned", "untruncated_multipath", "subset_lower_kernel")
            ),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_req_positive_fibre_l2,
        ),
        ProofMorphism(
            morphism_id="sb758_universal_postnikov_hadamard_atlas",
            title="SB #758 Universal Odd-Prime Postnikov Complex-Hadamard Flatness (G^* G = p I)",
            input_state="RAW_MEASURE",
            output_state="POSTNIKOV_HADAMARD_PRIMITIVE_ATLAS",
            tags=frozenset(("arithmetic_word", "fourier", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_req_deep_subcrit,
        ),
        ProofMorphism(
            morphism_id="sb765_all_depth_coarse_fibre_telescoping",
            title="SB #765 All-Depth Coarse-Fibre Telescoping Product Floor -> Mixture Floor",
            input_state="SUMMABLE_WORST_FIBRE_DEFECTS",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(
                ("arithmetic_word", "multiscale_telescoping", "subset_lower_kernel", "untruncated_multipath")
            ),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_req_positive_fibre_l2,
        ),
        ProofMorphism(
            morphism_id="sb763_selected_block_shell_telescoping",
            title="SB #763/El Jaouhari Fixed-Total Selected-Block L^1 -> L^infty + Multiscale Telescoping",
            input_state="L1_CLOSE_FIXED_TOTAL",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(
                (
                    "arithmetic_word",
                    "fixed_total_conditioned",
                    "subset_lower_kernel",
                    "untruncated_multipath",
                    "l1_to_linf",
                    "multiscale_telescoping",
                )
            ),
            cost_fn=_rate(AsymptoticRate(label="O(1) [typical sqrt(n)-window]")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="de0466_raw_holder_lasota_yorke",
            title="Raw 1-Step Ultrametric C^gamma / Besov Lasota-Yorke RPF (DE-0466)",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("single_step_spectral_gap", "arithmetic_word")),
            cost_fn=_rate(AsymptoticRate(constant_cap=1.0, label="cap(theta_gamma>=p^gamma)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="de0471_one_step_primitive_l2_opnorm",
            title="1-Step Primitive Operator Norm ||T_k||_{2->2} >= 1 (DE-0471 / SB #759)",
            input_state="POSTNIKOV_HADAMARD_PRIMITIVE_ATLAS",
            output_state="SUMMABLE_WORST_FIBRE_DEFECTS",
            tags=frozenset(("single_step_spectral_gap", "arithmetic_word")),
            cost_fn=_rate(AsymptoticRate(constant_cap=1.0, label="cap(sigmaPlusP>1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="de0472_pole_free_paley_zygmund",
            title="Pole-Free L^infty Boundedness + Paley-Zygmund Positive Measure (DE-0472)",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("global_linf_full_support", "fixed_horizon", "arithmetic_word")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.5, label="cap(pos_meas_only)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="de0664_raw_kl_box_packing",
            title="Unconditioned Raw Box Packing Without Fixed-Total Disintegration (DE-0664)",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "multiscale_telescoping")),
            cost_fn=_kl_cost,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="de0683_pin1_excised_shell_l2",
            title="Pin-1-Excised Multinomial Shell + Raw L^2 Ancestor CS (DE-0683)",
            input_state="FIXED_TOTAL_SHELL_DISINTEGRATION",
            output_state="SUMMABLE_WORST_FIBRE_DEFECTS",
            tags=frozenset(("pin1_empty_fibre_trap", "arithmetic_word")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.5, label="cap(DE0683_empty_fibre)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="f2a_summable_worst_fibre_defect_ABSTRACT",
            title="Summable Worst-Fibre 1-Step Defect Bound sum_k sqrt(p * max_v E_fibre(v; k -> k+1)) < infty",
            input_state="COARSE_FIBRE_HIGH_CONDUCTOR_TAIL",
            output_state="SUMMABLE_WORST_FIBRE_DEFECTS",
            tags=frozenset(("arithmetic_word", "fixed_total_conditioned", "subset_lower_kernel", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_req_positive_fibre_l2,
            is_proved=False,
            abstract_spec=(
                "Prove uniform-in-v summable 1-step coarse-fibre L^2 excess decay "
                "sum_{k >= m_0} sqrt(p * max_v E_fibre(v; k -> k+1)) < infty on subcritical p = 3 "
                "(closing F2-A via SB #765's shell_coarse_fibre_telescoping_floor)."
            ),
        ),
        ProofMorphism(
            morphism_id="f2a_deep_two_step_postnikov_contraction_ABSTRACT",
            title="Uniform 2-Step Primitive Operator Contraction ||T_{k+1} T_k||_{2->2} < 1/p via SB #758",
            input_state="POSTNIKOV_HADAMARD_PRIMITIVE_ATLAS",
            output_state="SUMMABLE_WORST_FIBRE_DEFECTS",
            tags=frozenset(("arithmetic_word", "fourier", "subset_lower_kernel", "untruncated_multipath")),
            cost_fn=_rate(AsymptoticRate(poly_deg=-2.0, label="theta^(k/2)")),
            precondition_fn=_req_deep_subcrit,
            is_proved=False,
            abstract_spec=(
                "Use SB #758 exact Postnikov Complex-Hadamard flatness to bound the off-diagonal "
                "2-step sum in DE-0471 so ||T_{k+1} T_k||_{2->2} < 1/p uniformly for all k >= k_0."
            ),
        ),
        ProofMorphism(
            morphism_id="f2_offcentral_same_coset_l1_mixing_ABSTRACT",
            title="Off-Central Fixed-Total Shell L^1 Mixing via Uniform Same-Coset Cross-Term Control",
            input_state="PROJECTED_CONDUCTOR_STRATIFIED_SHELL",
            output_state="L1_CLOSE_FIXED_TOTAL",
            tags=frozenset(("arithmetic_word", "fourier", "l1_mixing", "fixed_total_conditioned")),
            cost_fn=_rate(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_ok,
            is_proved=False,
            abstract_spec=(
                "Bound the n >= 3 same-coset cross-terms ((p - 1) | (b - a)) from SB #764 uniformly "
                "so projected off-central shells U_{p, n, s} mod p^m mix in L^1 at rate o(n^(-1/2)) "
                "into the selected-block L^1 -> L^infty kernel (valid for both F2-A and F2-B p5_twin)."
            ),
        ),
    )


def build_wall3_micro_handles() -> Tuple[HandlePredicate, ...]:
    """Extend Wall 3 handles with the `DE-0683` pin-1 empty-fibre obstruction."""
    base = build_wall3_handles()

    def _h6_pin1(path: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        if "pin1_empty_fibre_trap" in pipeline_tags(path):
            return (True, "DE-0683: pin-1-excised multinomial shells suffer empty fibres & R_infty blow-up")
        return (False, "ok")

    return base + (
        HandlePredicate(
            "H6_PIN1_EMPTY_FIBRE_TRAP",
            "DE-0683 Pin-1-Excised Empty-Fibre & Raw L^2 Ancestor CS Trap",
            "Pin1Excised_EmptyFibre_p3_p5",
            ("DE-0683",),
            _h6_pin1,
            "Condition on un-excised fixed-total shells (SB #763) and control within-coarse-fibre tails (SB #765).",
        ),
    )


def build_wall3_micro_regimes() -> Dict[str, RegimeSpec]:
    """Return fine-grained post-`SB #765` micro-regimes for `F2-A` and `F2-B`."""
    return {
        "wall3_f2a_micro": RegimeSpec(
            regime_id="wall3_f2a_micro",
            domain="wall3_q1_micro",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 3.0,
                "alpha": 0.65,
                "is_l2_bounded": True,
                "is_central_slope": False,
                "kl_box_mismatch": 0.0156,
                "has_unbounded_poles": True,
                "supports_coarse_fibre_l2_linf": True,
                "is_deep_subcrit_wiener": False,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "kakutani_pole", "DE0664_kl_box", "DE0683")),
            description="Post-SB #765 Wall 3 F2-A micro-regime (p = 3, subcritical alpha in [0.50, 0.80]).",
            closure_note="wall3_subcrit_closed = false; 1-Bridge-Away via SB #763-#765 coarse-fibre telescoping",
        ),
        "wall3_f2a_deep_micro": RegimeSpec(
            regime_id="wall3_f2a_deep_micro",
            domain="wall3_q1_micro",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 3.0,
                "alpha": 0.25,
                "is_l2_bounded": True,
                "is_central_slope": False,
                "kl_box_mismatch": 0.095,
                "has_unbounded_poles": False,
                "supports_coarse_fibre_l2_linf": True,
                "is_deep_subcrit_wiener": True,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "DE0471", "DE0472", "DE0664_kl_box")),
            description="Post-SB #765 deep subcritical Wall 3 F2-A micro-regime (p = 3, alpha < log_2(5/4) = 0.3219).",
            closure_note="wall3_subcrit_closed = false; 1-Bridge-Away via SB #758 2-step contraction or SB #765 telescoping",
        ),
        "wall3_f2b_micro": RegimeSpec(
            regime_id="wall3_f2b_micro",
            domain="wall3_q1_micro",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 5.0,
                "alpha": 0.65091864,
                "is_l2_bounded": False,
                "is_central_slope": False,
                "kl_box_mismatch": math.log(1.11017),
                "has_unbounded_poles": True,
                "supports_coarse_fibre_l2_linf": False,
                "is_deep_subcrit_wiener": False,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "SB731_non_L2", "DE0664_kl_box", "DE0683")),
            description="Post-SB #765 Wall 3 F2-B micro-regime (p = 5, p5_twin, alpha = s_*(5) = 0.65091864).",
            closure_note="p5_twin_q1_closed_ours = false; unique 1-Bridge-Away seam via off-central same-coset L^1 mixing",
        ),
    }


def build_wall3_micro_context(
    regime_id: str = "wall3_f2a_micro",
) -> Tuple[HandleSynthesisEngine, RegimeSpec, Tuple[HandlePredicate, ...]]:
    """Return `(engine, regime, handles)` for one post-`SB #765` Wall 3 micro-regime."""
    regs = build_wall3_micro_regimes()
    if regime_id not in regs:
        valid = ", ".join(sorted(regs))
        raise ValueError(f"Unknown Wall 3 micro regime '{regime_id}'; expected one of: {valid}")
    return (HandleSynthesisEngine(build_wall3_micro_morphisms()), regs[regime_id], build_wall3_micro_handles())


__all__ = [
    "build_wall3_micro_context",
    "build_wall3_micro_handles",
    "build_wall3_micro_morphisms",
    "build_wall3_micro_regimes",
]

# APAF Bioinformatics | wall3_micro.py | Approved | 2027-01-01
