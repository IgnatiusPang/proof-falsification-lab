"""Generic Wall 3 `p`-adic measure-floor morphism library, handles, and regimes.

Provides strictly textbook-level analytic, probabilistic, and combinatorial
morphisms for `p3_a1` (retrospective back-test), `p3_subcrit` (`F2-A`), and
`p5_twin` (`F2-B`), without bespoke solver names or post-Wave-50 leakage.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from ..handle_types import (
    AsymptoticRate,
    HandlePredicate,
    ProofMorphism,
    RegimeSpec,
    pipeline_tags,
)


def _ok(_regime: RegimeSpec) -> Tuple[bool, str]:
    return (True, "ok")


def _rate_const(rate: AsymptoticRate):
    return lambda _regime: rate


def build_measure_floor_morphisms() -> Tuple[ProofMorphism, ...]:
    """Generic analytic, probabilistic, and combinatorial morphisms for atom-floor proofs."""

    def _mixing_rate(r: RegimeSpec) -> AsymptoticRate:
        mode = str(r.params.get("mixing_mode", "superpoly"))
        if mode == "subexp_log53":
            return AsymptoticRate(subexp_coeff=-0.12, subexp_power=5.0 / 3.0, label="exp(-c(ln d)^(5/3))")
        return AsymptoticRate(poly_deg=-10.0, label="d^(-A)")

    def _fourier_l1_cost(r: RegimeSpec) -> AsymptoticRate:
        p = r.param_float("prime", 3.0)
        return AsymptoticRate(exp_rate=0.5 * math.log(p), label="p^(d/2)")

    def _raw_packing_cost(r: RegimeSpec) -> AsymptoticRate:
        kl = r.param_float("kl_box_mismatch", 0.0)
        return AsymptoticRate(exp_rate=kl, poly_deg=0.5, label="sqrt(d)*exp(D_KL*d)")

    def _req_l2(r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "ok") if r.param_bool("is_l2_bounded") else (False, "density not in L^2 (q_* <= 2)")

    def _req_central(r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "ok") if r.param_bool("is_central_slope") else (False, "off-central slope (alpha != 1)")

    def _req_offcentral(r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "ok") if not r.param_bool("is_central_slope") else (False, "already on central slope")

    return (
        ProofMorphism(
            morphism_id="fourier_decay_to_l1_mixing",
            title="Multiplicative Fourier Decay -> Coarse-Scale L^1 / TV Mixing",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_TO_HAAR",
            tags=frozenset(("fourier", "l1_mixing", "arithmetic_word")),
            cost_fn=_mixing_rate,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="central_shell_local_clt_mixing",
            title="Central Fixed-Total Shell Local-CLT / Fourier L^1 Mixing",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_FIXED_TOTAL",
            tags=frozenset(("fourier", "l1_mixing", "arithmetic_word", "fixed_total_conditioned")),
            cost_fn=_mixing_rate,
            precondition_fn=_req_central,
        ),
        ProofMorphism(
            morphism_id="offcentral_shell_mixing_ABSTRACT",
            title="Off-Central Fixed-Total Shell L^1 Mixing at s ~ mu_alpha * d",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_FIXED_TOTAL",
            tags=frozenset(("fourier", "l1_mixing", "arithmetic_word", "fixed_total_conditioned")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_req_offcentral,
            is_proved=False,
            abstract_spec=(
                "Prove L^1 / TV mixing on fixed-total composition shells U_{p,d,s} at "
                "off-central slope s ~ mu_alpha * d with error o(d^(-1/2)) (summably)."
            ),
        ),
        ProofMorphism(
            morphism_id="fourier_l1_direct_inversion",
            title="Direct Pointwise l^1 Fourier Inversion on Raw Density",
            input_state="RAW_MEASURE",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("fourier", "fourier_l1_inversion", "arithmetic_word")),
            cost_fn=_fourier_l1_cost,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fourier_l1_from_mixing",
            title="Pointwise l^1 Fourier Inversion After L^1 Mixing",
            input_state="L1_CLOSE_TO_HAAR",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("fourier", "fourier_l1_inversion", "arithmetic_word")),
            cost_fn=_fourier_l1_cost,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="l2_uniform_norm_control",
            title="Uniform L^2 / Collision-Energy Norm Control",
            input_state="RAW_MEASURE",
            output_state="L2_BOUNDED_DENSITY",
            tags=frozenset(("pure_martingale", "l2_norm")),
            cost_fn=_rate_const(AsymptoticRate(label="O(1)")),
            precondition_fn=_req_l2,
        ),
        ProofMorphism(
            morphism_id="reverse_holder_muckenhoupt_lift",
            title="Ultrametric Reverse-Holder / Muckenhoupt A_inf Lower Bound",
            input_state="L2_BOUNDED_DENSITY",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("pure_martingale", "l2_norm", "muckenhoupt")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="bmo_john_nirenberg_lift",
            title="Ultrametric Log-BMO / John-Nirenberg Negative-Moment Lift",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("pure_martingale", "bmo", "neg_moment")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="martingale_neg_moment_recursion",
            title="Pure Martingale Negative-Moment / Spine-Tilt Recursion",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("pure_martingale", "neg_moment")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="l2_chebyshev_pointwise_exclusion",
            title="L^2 Chebyshev / Riesz-Energy Pointwise Lower Bound",
            input_state="L2_BOUNDED_DENSITY",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("pure_martingale", "l2_norm")),
            cost_fn=_fourier_l1_cost,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="l2_arithmetic_covering_smoothing_ABSTRACT",
            title="L^2-Buffered Arithmetic Convolution Lower Kernel (q_* > 2)",
            input_state="L2_BOUNDED_DENSITY",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "l2_to_linf")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_req_l2,
            is_proved=False,
            abstract_spec=(
                "Exploit finite L^2 energy (q_* > 2 on subcritical p = 3) coupled with "
                "exact Syracuse residue covering to obtain a summable pointwise lower kernel."
            ),
        ),
        ProofMorphism(
            morphism_id="global_linf_full_support_control",
            title="Global Full-Support L^infty Density & Backward-Mixing Control",
            input_state="RAW_MEASURE",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("global_linf_full_support", "arithmetic_word", "untruncated_multipath")),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=-2.0, label="d^(-2)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="single_word_path_covering",
            title="Single-Word Greedy Covering Bound",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("single_word_cover", "arithmetic_word")),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=0.7925, label="cap(2^(-2d))")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="truncated_alphabet_ifs_contraction",
            title="Finite-K Truncated-Step IFS Lower Bound",
            input_state="RAW_MEASURE",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("truncated_step_alphabet", "arithmetic_word")),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=0.7500, label="cap(fixed_pt)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fixed_horizon_bellman_min",
            title="Fixed-Horizon Bellman / Sinkhorn / Collatz-Wielandt Bound",
            input_state="RAW_MEASURE",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("fixed_horizon", "arithmetic_word")),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=0.8071, label="cap(rho_B)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="reversible_markov_spectral_gap",
            title="1-Step Reversible / Amenable Aff(Z_p) Spectral Gap Mixing",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_TO_HAAR",
            tags=frozenset(("single_step_spectral_gap", "arithmetic_word")),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=1.0, label="norm_1_folner")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="raw_box_packing_without_mixing",
            title="Unmixed Finite-Block Box Packing on Adversarial Input",
            input_state="RAW_MEASURE",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "fixed_horizon")),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=0.5000, label="cap(unmixed)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="injective_multipath_l1_to_linf_kernel",
            title="Selected-Subset Injective Multi-Path Packing (L^1 -> L^infty Kernel)",
            input_state="L1_CLOSE_TO_HAAR",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "l1_to_linf")),
            cost_fn=_raw_packing_cost,
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fixed_total_conditioned_l1_to_linf_kernel",
            title="Fixed-Total Shell Injective Packing (L^1 -> L^infty Kernel)",
            input_state="L1_CLOSE_FIXED_TOTAL",
            output_state="LOCAL_LINF_FLOOR",
            tags=frozenset(
                ("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "l1_to_linf", "fixed_total_conditioned")
            ),
            cost_fn=_rate_const(AsymptoticRate(poly_deg=0.5, label="sqrt(d)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="multiscale_summable_telescoping",
            title="Growing-Block Multiplicative Telescoping (prod(1 - eps_k) > 0)",
            input_state="LOCAL_LINF_FLOOR",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("multiscale_telescoping",)),
            cost_fn=_rate_const(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fixed_depth_seed_boost",
            title="Fixed-Depth Finite Seed Induction Without Growing Blocks",
            input_state="LOCAL_LINF_FLOOR",
            output_state="UNIFORM_ATOM_FLOOR",
            tags=frozenset(("fixed_horizon",)),
            cost_fn=_rate_const(AsymptoticRate(constant_cap=0.8500, label="cap(fixed_depth)")),
            precondition_fn=_ok,
        ),
    )


def build_wall3_handles() -> Tuple[HandlePredicate, ...]:
    """Build the 5 dual Handle constraints extracted strictly from pre-Wave-50 Wall 3 DEs."""

    def _h1(path: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        return (True, "fails SB #677 Mandelbrot cascade foil") if "arithmetic_word" not in pipeline_tags(path) else (False, "ok")

    def _h2(path: Tuple[ProofMorphism, ...], r: RegimeSpec) -> Tuple[bool, str]:
        tags = pipeline_tags(path)
        if r.param_bool("has_unbounded_poles", True) and "global_linf_full_support" in tags:
            return (True, "global full-support L^infty control fails on unbounded Kakutani poles")
        return (False, "ok")

    def _h3(path: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        tags = pipeline_tags(path)
        if "single_word_cover" in tags:
            return (True, "single-word covering capped at 2*log2/log p")
        if "truncated_step_alphabet" in tags:
            return (True, "finite-K step truncation admits 1/13 rational fixed-point starvation")
        return (False, "ok")

    def _h4(path: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        tags = pipeline_tags(path)
        if "fourier_l1_inversion" in tags:
            return (True, "pointwise l^1 Fourier inversion diverges at Rayleigh sqrt(pi)/2 * p^(d/2)")
        if "single_step_spectral_gap" in tags:
            return (True, "amenable Aff(Z_p) / reversible 1-step operator norm pins to 1 (SB #735)")
        return (False, "ok")

    def _h5(path: Tuple[ProofMorphism, ...], _r: RegimeSpec) -> Tuple[bool, str]:
        tags = pipeline_tags(path)
        if "fixed_horizon" in tags or (
            "multiscale_telescoping" not in tags
            and "pure_martingale" not in tags
            and "single_word_cover" not in tags
        ):
            return (True, "fixed-horizon bound saturates at rho_B < 1 without multi-scale telescoping")
        return (False, "ok")

    return (
        HandlePredicate(
            "H1_ABSTRACT_MARTINGALE_L2_BMO",
            "SB #677 Scalar Total-Mass vs. Negative-Leaf-Moment Separation",
            "SB677_MandelbrotCascade",
            ("DE-0412", "DE-0463", "DE-0603", "DE-0607"),
            _h1,
            "Require exact arithmetic Syracuse word coupling (note: SB #677 separates scalar total-mass L^2 from negative leaf moments; spatial E[H_M^2] diverges, Kahane-Peyrière 1976).",
        ),
        HandlePredicate("H2_POLE_GLOBAL_LINF_HIJACK", "Kakutani Hot-Pole & Global L^infty Hijack", "KakutaniPole_Minus1_And_OneEighth", ("DE-0394", "DE-0400", "DE-0454", "DE-0566"), _h2, "Use selected typical-word subset lower kernel."),
        HandlePredicate("H3_SINGLE_WORD_TRUNC_K_COVERING", "Single-Word 1.262 Cap & Truncated-K Fixed-Point Traps", "TruncatedK_FixedPoint_OneThirteenth", ("DE-0467", "DE-0523", "DE-0524", "DE-0553"), _h3, "Sum untruncated multi-path fixed-total shells."),
        HandlePredicate("H4_FOURIER_L1_RAYLEIGH_AMENABLE", "Fourier l^1 Rayleigh Blow-Up & Amenable Norm-1 Wall", "RayleighSqrtPiOver2_And_AmenableAff", ("DE-0333", "DE-0438", "DE-0540", "DE-0623"), _h4, "Use Fourier decay only for L^1 mixing into an L^1 -> L^infty kernel."),
        HandlePredicate("H5_FIXED_HORIZON_BELLMAN_MARKOV", "Fixed-Horizon Bellman Saturation & 7 mod 9 Dips", "FixedDepthBellman_And_7Mod9_Dip", ("DE-0386", "DE-0408", "DE-0456", "DE-0542"), _h5, "Telescope multiplicatively across growing block lengths."),
    )


def build_wall3_regimes() -> Dict[str, RegimeSpec]:
    """Return classical `p3_a1`, subcritical `p3_subcrit` (`F2-A`), and `p5_twin` (`F2-B`)."""
    return {
        "p3_a1": RegimeSpec(
            regime_id="p3_a1",
            domain="wall3_q1",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 3.0,
                "alpha": 1.0,
                "is_l2_bounded": False,
                "is_central_slope": True,
                "kl_box_mismatch": 0.0,
                "mixing_mode": "superpoly",
                "has_unbounded_poles": True,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "kakutani_pole")),
            description="Classical Wall 3 Q1 on (p = 3, alpha = 1, c = 1).",
            closure_note="wall3_classical_p3_a1_closed_externally = true (El Jaouhari 2026); wall3_q1_closed_ours = false",
        ),
        "p3_subcrit": RegimeSpec(
            regime_id="p3_subcrit",
            domain="wall3_q1",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 3.0,
                "alpha": 0.80,
                "is_l2_bounded": True,
                "is_central_slope": False,
                "kl_box_mismatch": 0.0156,
                "mixing_mode": "superpoly",
                "has_unbounded_poles": True,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "kakutani_pole", "DE0664_kl_box")),
            description="Open un-scooped Wall 3 sequel F2-A: subcritical p = 3, alpha = 0.80 (empirically L^2-bounded; diagonal c_2 < 1 alone does not imply L^2 without overlap control I_k >= 0).",
            closure_note="wall3_subcrit_closed = false (open frontier sequel; adjacent prior art: collatz_422 v1)",
        ),
        "p5_twin": RegimeSpec(
            regime_id="p5_twin",
            domain="wall3_q1",
            start_state="RAW_MEASURE",
            goal_state="UNIFORM_ATOM_FLOOR",
            require_summable_budget=True,
            params={
                "prime": 5.0,
                "alpha": 0.65091864,
                "is_l2_bounded": False,
                "is_central_slope": False,
                "kl_box_mismatch": math.log(1.11017),
                "mixing_mode": "subexp_log53",
                "has_unbounded_poles": True,
            },
            active_foils=frozenset(("SB677", "p3_a2", "p5_a1", "SB731_non_L2", "DE0664_kl_box")),
            description="Open un-scooped Wall 3 sequel F2-B: p = 5, alpha = s_*(5) (unique prime p >= 5 with diagonal L^2-supercriticality c_2 > 1; worst-cylinder exponent d_cyl < 9/7).",
            closure_note="p5_twin_q1_closed_ours = false (open frontier sequel; finite-level d_cyl upper-bounds pointwise upper local dimensions)",
        ),
    }


__all__ = [
    "build_measure_floor_morphisms",
    "build_wall3_handles",
    "build_wall3_regimes",
]

# APAF Bioinformatics | handle_wall3.py | Approved | 2027-01-01
