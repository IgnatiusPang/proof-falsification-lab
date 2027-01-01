"""Fine-grained micro-morphism decomposition of Wall 2 fixed-barrier power saving.

Splits the `0.050044 -> 0.05289 -> 0.07014 -> 1.000` fixed-barrier hierarchy into
12 composable sub-lemmas (Terras/Cramer, Younso record charging, Shaik reverse-loss
transport, Fourier Wren Gevrey telescoping, Subspace/U^3, PT #339 Coset-Parseval,
Gowers B_crit = 3.8992, and the El Jaouhari-Mazur Lundberg pincer).
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..handle_synth import HandleSynthesisEngine
from ..handle_types import AsymptoticRate, HandlePredicate, ProofMorphism, RegimeSpec, pipeline_tags
from .handle_benchmarks import build_wall2_handles


def _ok(_regime: RegimeSpec) -> Tuple[bool, str]:
    return (True, "ok")


def _rate(rate: AsymptoticRate):
    return lambda _regime: rate


def build_wall2_micro_morphisms() -> Tuple[ProofMorphism, ...]:
    """Return 12 fine-grained Wall 2 sub-lemmas + 2 abstract gap bridges."""

    def _req_ineff(r: RegimeSpec) -> Tuple[bool, str]:
        return (
            (True, "ok")
            if r.param_bool("allow_ineffective_diophantine")
            else (False, "requires ineffective Subspace Theorem / abc axiom")
        )

    return (
        ProofMorphism(
            morphism_id="terras_one_window_cramer",
            title="1-Window Terras/Cramer Binomial Bound (PT #337: c' = 0.05004447)",
            input_state="RAW_ORBIT_SPACE",
            output_state="ONE_WINDOW_CRAMER",
            tags=frozenset(("sign_symmetric", "one_window", "effective")),
            cost_fn=_rate(AsymptoticRate(label="c'=0.050044")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="younso_record_charging",
            title="Younso Record-Charging Lemma (2612.01860v1, zero independence assumption)",
            input_state="ONE_WINDOW_CRAMER",
            output_state="RECORD_CHARGED_LANDINGS",
            tags=frozenset(("sign_symmetric", "effective", "record_charging")),
            cost_fn=_rate(AsymptoticRate(label="O((1+L)^3)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="shaik_reverse_loss_transport",
            title="Shaik Reverse-Loss Fibre Transport (doi:10.5281/zenodo.23132901)",
            input_state="RECORD_CHARGED_LANDINGS",
            output_state="TRANSPORTED_CHUNKS",
            tags=frozenset(("sign_symmetric", "effective", "reverse_loss")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="fourier_wren_gevrey_telescoping",
            title="Fourier Wren Gevrey-2 Scale Telescoping (rStation 55)",
            input_state="TRANSPORTED_CHUNKS",
            output_state="DECOUPLED_SCALE_CHUNKS",
            tags=frozenset(("sign_symmetric", "effective", "gevrey_telescoping")),
            cost_fn=_rate(AsymptoticRate(label="O(1)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="coset_parseval_two_window_raw",
            title="Un-Excised 2-Window Coset-Parseval Bound (PT #339)",
            input_state="ONE_WINDOW_CRAMER",
            output_state="BEYOND_CRAMER_00529",
            tags=frozenset(("sign_symmetric", "coset_parseval_satellite", "effective")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.04853, label="cap(0.04853<c0)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="unexcised_quartic_power3_bound",
            title="Un-Excised Quartic Power-of-3 Spike Bound (DE-0670: 73.99% mass on +-3^r)",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            tags=frozenset(("sign_symmetric", "coset_parseval_satellite", "effective")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.04853, label="cap(power3_spike)")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="superlinear_chunk_subspace_prose",
            title="Super-Linear Chunk Concentration + Subspace Input (rStation 67/93/102: 0.05289)",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            tags=frozenset(("sign_symmetric", "diophantine_s_unit", "ineffective")),
            cost_fn=_rate(AsymptoticRate(label="c'=0.05289")),
            precondition_fn=_req_ineff,
        ),
        ProofMorphism(
            morphism_id="gowers_u3_six_window_prose",
            title="6-Window Gowers U^3 + Subspace Theorem Amplification (rStation 498: 0.07014)",
            input_state="BEYOND_CRAMER_00529",
            output_state="BEYOND_CRAMER_00701",
            tags=frozenset(("sign_symmetric", "diophantine_s_unit", "ineffective")),
            cost_fn=_rate(AsymptoticRate(label="c'=0.07014")),
            precondition_fn=_req_ineff,
        ),
        ProofMorphism(
            morphism_id="gowers_higher_order_extrapolation",
            title="Higher-Order Gowers U^s Multi-Window Push Past c' = 1 (post/235)",
            input_state="BEYOND_CRAMER_00701",
            output_state="BEYOND_LUNDBERG_ONE",
            tags=frozenset(("sign_symmetric", "gowers_modular")),
            cost_fn=_rate(AsymptoticRate(constant_cap=0.08, label="B_crit=3.8992<4")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="eljaouhari_mazur_pincer_closure",
            title="El Jaouhari-Mazur Basin Pincer (PT #323: c' > 1 => Universal Convergence)",
            input_state="BEYOND_LUNDBERG_ONE",
            output_state="FULL_UNIVERSAL_CONVERGENCE",
            tags=frozenset(("pincer_bridge",)),
            cost_fn=_rate(AsymptoticRate(label="N0<=1+(2K/c0)^(1/(c'-1))")),
            precondition_fn=_ok,
        ),
        ProofMorphism(
            morphism_id="effective_power3_excision_ABSTRACT",
            title="Effective Zero-Axiom Power-of-3 Spike Excision Past PT #339",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            tags=frozenset(("sign_symmetric", "effective", "excised_power_of_3")),
            cost_fn=_rate(AsymptoticRate(label="c'>0.050044")),
            precondition_fn=_ok,
            is_proved=False,
            abstract_spec=(
                "Replace Subspace/abc with an effective zero-axiom bound excising the 26 "
                "power-of-3 quartic spikes and beating PT #339 Coset-Parseval satellites."
            ),
        ),
        ProofMorphism(
            morphism_id="plus1_lundberg_break_ABSTRACT",
            title="Non-Symmetric +1 Orbit Concentration Breaking Lundberg theta_* = 1",
            input_state="BEYOND_CRAMER_00701",
            output_state="BEYOND_LUNDBERG_ONE",
            tags=frozenset(("sign_asymmetric_plus1", "global_integrality")),
            cost_fn=_rate(AsymptoticRate(label="c'>1")),
            precondition_fn=_ok,
            is_proved=False,
            abstract_spec=(
                "Break 3x + 5 / 3x - 1 symmetry and Gowers B_crit = 3.8992 to push fixed-barrier "
                "power saving strictly past Lundberg theta_* = 1."
            ),
        ),
    )


def build_wall2_micro_handles() -> Tuple[HandlePredicate, ...]:
    """Extend Wall 2 handles so `FULL_UNIVERSAL_CONVERGENCE` also requires `+1` asymmetry."""
    base = build_wall2_handles()

    def _w2_full(p: Tuple[ProofMorphism, ...], r: RegimeSpec) -> Tuple[bool, str]:
        if r.goal_state in ("BEYOND_LUNDBERG_ONE", "FULL_UNIVERSAL_CONVERGENCE") and (
            "sign_asymmetric_plus1" not in pipeline_tags(p)
        ):
            return (True, "sign-symmetric fixed-barrier rate cannot exceed Lundberg theta_* = 1 (3x+5 cycles)")
        return (False, "ok")

    def _w2_bounded_ray(p: Tuple[ProofMorphism, ...], r: RegimeSpec) -> Tuple[bool, str]:
        if "bounded_ray_excision" in pipeline_tags(p):
            return (True, "DE-0684: bounded-cofactor +-a*3^r ray excision saturates with O(1/T) shift and leaves >=23% on dyadic coset twins")
        return (False, "ok")

    return (
        base[0],
        base[1],
        HandlePredicate(
            "H_W2_BOUNDED_RAY_SATURATION",
            "Bounded-Cofactor Single-Prime Ray Excision Saturation (DE-0684)",
            "PT339_DyadicCosetTwin",
            ("DE-0684",),
            _w2_bounded_ray,
            "Must break single-prime dyadic coset twins +- (2^{T-k} - 3^r) rather than excising bounded +-a*3^r rays.",
        ),
        HandlePredicate(
            "H_W2_LUNDBERG_SIGN",
            "Lundberg theta_* = 1 & 3x+5 Symmetry Wall",
            "3x+5@19,23",
            ("DE-0670", "DE-0681"),
            _w2_full,
            "Must break 3x+5 / 3x-1 symmetry to push c' > 1.",
        ),
    )


def build_wall2_micro_regimes() -> Dict[str, RegimeSpec]:
    """Return fine-grained Wall 2 micro-regimes (effective > 0.050, prose 0.070, full c' > 1)."""
    return {
        "wall2_micro_eff": RegimeSpec(
            regime_id="wall2_micro_eff",
            domain="wall2_fixed_barrier",
            start_state="RAW_ORBIT_SPACE",
            goal_state="BEYOND_CRAMER_00529",
            require_summable_budget=False,
            params={"allow_ineffective_diophantine": False},
            active_foils=frozenset(("PT339_Satellite",)),
            description="Fine-grained Wall 2 zero-axiom effective regime beating c' = 0.050044.",
            closure_note="unconditional_c_prime_gt_cramer_achieved = false (open effective Lean 4 target)",
        ),
        "wall2_micro_prose_0070": RegimeSpec(
            regime_id="wall2_micro_prose_0070",
            domain="wall2_fixed_barrier",
            start_state="RAW_ORBIT_SPACE",
            goal_state="BEYOND_CRAMER_00701",
            require_summable_budget=False,
            params={"allow_ineffective_diophantine": True},
            active_foils=frozenset(("PT339_Satellite",)),
            description="Fine-grained Wall 2 prose regime recovering rStation 498 (c' = 0.07014).",
            closure_note="Closed in prose by rStation 67/93/102/498; collatz_conjecture_closed = false",
        ),
        "wall2_micro_full": RegimeSpec(
            regime_id="wall2_micro_full",
            domain="wall2_fixed_barrier",
            start_state="RAW_ORBIT_SPACE",
            goal_state="FULL_UNIVERSAL_CONVERGENCE",
            require_summable_budget=False,
            params={"allow_ineffective_diophantine": True},
            active_foils=frozenset(("PT339_Satellite", "rStation_post235", "3x+5@19,23")),
            description="Fine-grained Wall 2 full-closure pincer requiring c' > 1.",
            closure_note="collatz_conjecture_closed = false",
        ),
    }


def build_wall2_micro_context(
    regime_id: str = "wall2_micro_eff",
) -> Tuple[HandleSynthesisEngine, RegimeSpec, Tuple[HandlePredicate, ...]]:
    """Return `(engine, regime, handles)` for one fine-grained Wall 2 micro-regime."""
    regs = build_wall2_micro_regimes()
    if regime_id not in regs:
        valid = ", ".join(sorted(regs))
        raise ValueError(f"Unknown Wall 2 micro regime '{regime_id}'; expected one of: {valid}")
    return (HandleSynthesisEngine(build_wall2_micro_morphisms()), regs[regime_id], build_wall2_micro_handles())


__all__ = [
    "build_wall2_micro_context",
    "build_wall2_micro_handles",
    "build_wall2_micro_morphisms",
    "build_wall2_micro_regimes",
]

# APAF Bioinformatics | wall2_micro.py | Approved | 2027-01-01
