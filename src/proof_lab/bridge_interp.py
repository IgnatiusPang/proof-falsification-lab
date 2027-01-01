"""Quantitative Stepping-Stone Bridge Interpolator (`bridge_interp`).

Turns coarse `UNSAT` proof gaps into ordered, falsifiable intermediate baby-lemma
ladders (`BridgeTargetSpec`), emitting ready-to-audit `PaperGateSubmission` and
`RapidTriageConfig` templates so every stepping stone inherits adversarial foils.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, Sequence, Tuple

from .paper_gate import DEFAULT_PAPER_GATES, GateAnswer, PaperGateSubmission
from .rapid_triage import RapidTriageConfig


@dataclass(frozen=True)
class BridgeRung:
    """One quantitative stepping stone along an open gap ladder."""

    rung_index: int
    rung_id: str
    title: str
    metric_name: str
    threshold_value: float
    threshold_direction: str
    status: str
    description: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise rung to JSON-compatible mapping."""
        return {
            "rung_index": self.rung_index,
            "rung_id": self.rung_id,
            "title": self.title,
            "metric_name": self.metric_name,
            "threshold_value": self.threshold_value,
            "threshold_direction": self.threshold_direction,
            "status": self.status,
            "description": self.description,
        }


@dataclass(frozen=True)
class BridgeTargetSpec:
    """Graded stepping-stone specification paired with paper-gate and triage schemas."""

    target_id: str
    regime_id: str
    domain: str
    metric_name: str
    current_verified_metric: float
    next_rung_threshold: float
    full_closure_threshold: float
    required_foils: Tuple[str, ...]
    scales: Tuple[int, ...]
    rungs: Tuple[BridgeRung, ...]
    next_rung_id: str
    next_rung_summary: str

    def to_paper_gate_submission(self, draft_passed: bool = False) -> PaperGateSubmission:
        """Emit a structured 6-gate `PaperGateSubmission` skeleton for the next rung."""
        foils_str = ", ".join(self.required_foils)
        scales_str = ", ".join(map(str, self.scales))
        rationales = (
            f"Must explicitly fail on mandatory foils: {foils_str}.",
            "Must remain non-covariant under odd-c / gauge rescaling.",
            "Must avoid premature norm/averaging collapse before key constraint.",
            "Must couple interacting steps globally without convex capacity dilution.",
            "Must subtract known algebraic offsets against matched random nulls.",
            f"Pre-registered next rung {self.next_rung_id} ({self.metric_name} -> {self.next_rung_threshold}) over scales [{scales_str}].",
        )
        answers = tuple(
            map(
                lambda pair: GateAnswer(
                    gate_id=pair[0].gate_id,
                    passed=draft_passed,
                    rationale=pair[1],
                ),
                zip(DEFAULT_PAPER_GATES, rationales),
            )
        )
        return PaperGateSubmission(
            candidate_id=self.next_rung_id,
            title=f"Stepping-stone rung for {self.regime_id}: {self.next_rung_summary}",
            source_field=self.domain,
            claim_summary=(
                f"Advance {self.metric_name} from verified {self.current_verified_metric} "
                f"past {self.next_rung_threshold} (full closure: {self.full_closure_threshold})."
            ),
            answers=answers,
        )

    def to_triage_config(self, date_str: str = "2027-01-01") -> RapidTriageConfig:
        """Emit a ready-to-run `RapidTriageConfig` calibrated to this ladder's scales."""
        return RapidTriageConfig(
            scales=self.scales,
            foil_tol=1e-6,
            null_tol=1e-6,
            min_foil_margin=0.0,
            check_foil_reversal=True,
            require_non_closing_slope=True,
            date_str=date_str,
        )

    def to_dict(self) -> Dict[str, object]:
        """Serialise stepping-stone specification to JSON-compatible dictionary."""
        sub = self.to_paper_gate_submission(draft_passed=False)
        cfg = self.to_triage_config()
        return {
            "target_id": self.target_id,
            "regime_id": self.regime_id,
            "domain": self.domain,
            "collatz_conjecture_closed": False,
            "metric_name": self.metric_name,
            "current_verified_metric": self.current_verified_metric,
            "next_rung_threshold": self.next_rung_threshold,
            "full_closure_threshold": self.full_closure_threshold,
            "next_rung_id": self.next_rung_id,
            "next_rung_summary": self.next_rung_summary,
            "required_foils": list(self.required_foils),
            "scales": list(self.scales),
            "rungs": list(map(lambda r: r.to_dict(), self.rungs)),
            "paper_gate_candidate": {
                "candidate_id": sub.candidate_id,
                "title": sub.title,
                "source_field": sub.source_field,
                "claim_summary": sub.claim_summary,
                "answers": list(
                    map(
                        lambda a: {"gate_id": a.gate_id, "passed": a.passed, "rationale": a.rationale},
                        sub.answers,
                    )
                ),
            },
            "triage_config": {
                "scales": list(cfg.scales),
                "foil_tol": cfg.foil_tol,
                "null_tol": cfg.null_tol,
                "check_foil_reversal": cfg.check_foil_reversal,
                "require_non_closing_slope": cfg.require_non_closing_slope,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Render stepping-stone specification as indented JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def build_custom_bridge_ladder(
    target_id: str,
    regime_id: str,
    domain: str,
    metric_name: str,
    current_verified: float,
    full_closure: float,
    rungs: Sequence[BridgeRung],
    required_foils: Sequence[str],
    scales: Sequence[int],
) -> BridgeTargetSpec:
    """Construct a generic `BridgeTargetSpec` for any open problem domain."""
    rung_t = tuple(rungs)
    open_rungs = tuple(filter(lambda r: r.status == "OPEN_NEXT", rung_t))
    nxt = open_rungs[0] if open_rungs else rung_t[-1]
    return BridgeTargetSpec(
        target_id=target_id,
        regime_id=regime_id,
        domain=domain,
        metric_name=metric_name,
        current_verified_metric=current_verified,
        next_rung_threshold=nxt.threshold_value,
        full_closure_threshold=full_closure,
        required_foils=tuple(required_foils),
        scales=tuple(scales),
        rungs=rung_t,
        next_rung_id=nxt.rung_id,
        next_rung_summary=nxt.title,
    )


def build_bridge_ladders() -> Dict[str, BridgeTargetSpec]:
    """Return built-in quantitative stepping-stone ladders across 4 domains."""
    wall2 = build_custom_bridge_ladder(
        target_id="LADDER_WALL2_FIXED_BARRIER",
        regime_id="wall2_micro_eff",
        domain="wall2_fixed_barrier",
        metric_name="fixed_barrier_exponent_c_prime",
        current_verified=0.05004447,
        full_closure=1.0,
        rungs=(
            BridgeRung(0, "W2-R0", "PT #337 1-Window Terras/Cramer Ceiling (Lean Verified)", "c_prime", 0.05004447, "higher", "VERIFIED_LEAN", "Zero-axiom Lean 4 formalisation on literal collatzStep."),
            BridgeRung(1, "W2-R1", "Effective Zero-Axiom Power-of-3 Excised Breach Past PT #339", "c_prime", 0.05010, "higher", "OPEN_NEXT", "First zero-axiom Lean 4 bound strictly exceeding 1 - h_2(1/log_2 3)."),
            BridgeRung(2, "W2-R2", "Effective Replacement of rStation 102 Super-Linear Rate", "c_prime", 0.05289, "higher", "OPEN_FUTURE", "Matches Lyapunov Weaver + Fourier Wren without ineffective Subspace axiom."),
            BridgeRung(3, "W2-R3", "Effective Replacement of rStation 498 6-Window Gowers U^3", "c_prime", 0.07014, "higher", "OPEN_FUTURE", "Matches 6-window prose world record effectively."),
            BridgeRung(4, "W2-R4", "Lundberg Threshold Breach (c' > 1 -> Full Collatz)", "c_prime", 1.00001, "higher", "OPEN_CLIFF", "Requires +1 asymmetry breaking 3x+5 cycles and Gowers B_crit = 3.8992."),
        ),
        required_foils=("PT339_CosetParseval", "PowerOf3_26Spikes", "3x+5@19,23", "rStation_post235"),
        scales=(10, 12, 14, 16),
    )
    wall1c = build_custom_bridge_ladder(
        target_id="LADDER_WALL1C_CYCLES",
        regime_id="wall1c_micro",
        domain="wall1c_cycles",
        metric_name="signed_clearance_or_excluded_entropy_fraction",
        current_verified=0.96374,
        full_closure=1.0,
        rungs=(
            BridgeRung(0, "W1C-R0", "SB #595 L^4 Off-Backbone Mellin & SB #622 Block-Wu (Lean Verified)", "clearance_frac", 0.96374, "higher", "VERIFIED_LEAN", "Clears 96.374% off-backbone Mellin and R(w) <= c log L."),
            BridgeRung(1, "W1C-R1", "Signed a*3^v Phase Cancellation Past Unsigned CS Ceiling", "clearance_frac", 0.96694, "higher", "OPEN_NEXT", "Strictly beats 96.693% unsigned Cauchy-Schwarz ceiling while failing on 3x-1 & 3x+5."),
            BridgeRung(2, "W1C-R2", "Super-Logarithmic h_min = 2 Carry Run Exclusion (R(w) <= c L^delta)", "clearance_frac", 0.98500, "higher", "OPEN_FUTURE", "Breaks SB #622 gamma_ss staircase unconditionally with zero axioms."),
            BridgeRung(3, "W1C-R3", "Full Non-Modular Positivity-Carry Closure (100% of C_L^aper)", "clearance_frac", 1.00000, "higher", "OPEN_CLIFF", "Excludes all non-trivial positive 3x+1 cycles universally."),
        ),
        required_foils=("3x-1@5,17,11025", "3x+5@19,23", "wEvader65_Z6", "F8_F9_Soliton", "Champ_27_703"),
        scales=(12, 14, 16, 18),
    )
    wall3_f2b = build_custom_bridge_ladder(
        target_id="LADDER_WALL3_P5_TWIN",
        regime_id="p5_twin",
        domain="wall3_q1",
        metric_name="d_cyl (worst-cylinder exponent upper-bounding pointwise local dimensions)",
        current_verified=1.285714,
        full_closure=1.0,
        rungs=(
            BridgeRung(0, "W3-P5-R0", "SB #762 Pure-Kernel Fekete Floor (d_cyl < 9/7, Lean Verified)", "d_cyl", 1.285714, "lower", "VERIFIED_LEAN", "Machine-checked 632/1000 <= rhoStar across 5/5 local kernels; upper-bounds pointwise upper local dimensions via positive level-1 seed comparison."),
            BridgeRung(1, "W3-P5-R1", "Off-Central Fixed-Total Shell U_{5,n,s} L^1 Mixing at s ~ 2.7539 n", "d_cyl", 1.150000, "lower", "OPEN_NEXT", "Breaks raw box-packing 1.11017^d barrier by conditioning on fixed total s."),
            BridgeRung(2, "W3-P5-R2", "Full p5_twin Q1 Resolution (d_cyl = 1 or Disproof rho_* < 1)", "d_cyl", 1.000000, "lower", "OPEN_FUTURE", "Settles F2-B decisively despite diagonal L^2-supercriticality (c_2 > 1, SB #731)."),
        ),
        required_foils=("SB677_Cascade", "p3_a2_Frozen", "p5_a1_Frozen", "DE0664_1p11017d"),
        scales=(6, 7, 8, 9),
    )
    wall3_f2a = build_custom_bridge_ladder(
        target_id="LADDER_WALL3_P3_SUBCRIT",
        regime_id="p3_subcrit",
        domain="wall3_q1",
        metric_name="d_cyl (subcritical p = 3, alpha in (0, 1) worst-cylinder exponent)",
        current_verified=1.180000,
        full_closure=1.0,
        rungs=(
            BridgeRung(0, "W3-P3S-R0", "SB #731/#753 Subcritical L^2-Bounded Regime (q_* > 2, Lean Verified)", "d_cyl", 1.180000, "lower", "VERIFIED_LEAN", "Diagonal L^2-subcriticality c_2 < 1 holds on p = 3, alpha in (0, 1), contrasting p5_twin."),
            BridgeRung(1, "W3-P3S-R1", "Off-Central Fixed-Total Shell U_{3,n,s} L^1 Mixing or L^2-Buffered Arithmetic Cover", "d_cyl", 1.050000, "lower", "OPEN_NEXT", "Avoids DE-0683 pin-1 excision and raw L^2-ancestor CS circularity."),
            BridgeRung(2, "W3-P3S-R2", "Full Subcritical p = 3 Uniform Atom Floor (rho_*(3, alpha) = 1)", "d_cyl", 1.000000, "lower", "OPEN_FUTURE", "Un-scooped extension of El Jaouhari (2026) from central alpha = 1 to subcritical alpha in (0, 1)."),
        ),
        required_foils=("SB677_Cascade", "p3_a2_Frozen", "p5_a1_Frozen", "DE0683_Pin1AndL2CS"),
        scales=(6, 8, 10, 12),
    )
    erdos470 = build_custom_bridge_ladder(
        target_id="LADDER_ERDOS470_ODD_WEIRD",
        regime_id="erdos470_odd_weird",
        domain="erdos470",
        metric_name="min_distinct_prime_factors_omega",
        current_verified=3.0,
        full_closure=6.0,
        rungs=(
            BridgeRung(0, "E470-R0", "Mathlib Nat.Weird + Euler Pruning Ruling Out omega <= 2", "omega_min", 3.0, "higher", "VERIFIED_LEAN", "Baseline elementary Euler-product abundancy check."),
            BridgeRung(1, "E470-R1", "Liddy-Riedl (2018) Pure-Kernel CertTree Proving omega(n) >= 6", "omega_min", 6.0, "higher", "OPEN_NEXT", "Couples Euler support tree with explicit divisor subset-sum exclusion."),
            BridgeRung(2, "E470-R2", "Structural Extension Targeting omega(n) >= 7 or P^-(n) Bounds", "omega_min", 7.0, "higher", "OPEN_FUTURE", "Open number-theory frontier beyond Liddy-Riedl."),
        ),
        required_foils=("n=945_AbundantPseudoperfect", "Fang_1e21_FiniteCutoff", "70p_NonPrimitive"),
        scales=(3, 4, 5, 6),
    )
    return {
        "wall2_micro_eff": wall2,
        "wall2_beyond_cramer_eff": wall2,
        "wall2_micro_full": wall2,
        "wall1c_micro": wall1c,
        "wall1c_positive_cycles": wall1c,
        "p5_twin": wall3_f2b,
        "p3_subcrit": wall3_f2a,
        "erdos470_odd_weird": erdos470,
    }


def get_bridge_ladder(regime_id: str) -> BridgeTargetSpec:
    """Return the `BridgeTargetSpec` for `regime_id`."""
    ladders = build_bridge_ladders()
    if regime_id not in ladders:
        valid = ", ".join(sorted(ladders))
        raise ValueError(f"Unknown bridge ladder regime '{regime_id}'; expected one of: {valid}")
    return ladders[regime_id]


__all__ = [
    "BridgeRung",
    "BridgeTargetSpec",
    "build_bridge_ladders",
    "build_custom_bridge_ladder",
    "get_bridge_ladder",
]

# APAF Bioinformatics | bridge_interp.py | Approved | 2027-01-01
