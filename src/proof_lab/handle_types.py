"""Typed dataclasses and symbolic asymptotic rate algebra for `handle_synth`.

Provides strictly immutable, zero-loop building blocks (`AsymptoticRate`,
`RegimeSpec`, `ProofMorphism`, `HandlePredicate`, and evaluation reports) shared
across `HandleSynthesisEngine` and domain benchmark packs.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import math
from typing import Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AsymptoticRate:
    """Symbolic asymptotic scaling factor as block horizon `d -> infinity`.

    Represents `exp(exp_rate * d) * exp(subexp_coeff * (ln d)^subexp_power) * d^poly_deg`,
    optionally bounded away from zero by `constant_cap` (for saturating bounds).
    """

    exp_rate: float = 0.0
    subexp_coeff: float = 0.0
    subexp_power: float = 0.0
    poly_deg: float = 0.0
    constant_cap: Optional[float] = None
    label: str = "O(1)"

    def compose(self, other: AsymptoticRate) -> AsymptoticRate:
        """Multiply two asymptotic scaling rates cleanly."""
        eps = 1e-12
        cap = (
            other.constant_cap
            if self.constant_cap is None
            else (
                self.constant_cap
                if other.constant_cap is None
                else min(self.constant_cap, other.constant_cap)
            )
        )
        p1, c1 = self.subexp_power, self.subexp_coeff
        p2, c2 = other.subexp_power, other.subexp_coeff
        if abs(c1) <= eps:
            sub_p, sub_c = p2, c2
        elif abs(c2) <= eps:
            sub_p, sub_c = p1, c1
        elif abs(p1 - p2) <= eps:
            sub_p, sub_c = p1, c1 + c2
        elif p1 > p2:
            sub_p, sub_c = p1, c1
        else:
            sub_p, sub_c = p2, c2
        return AsymptoticRate(
            exp_rate=self.exp_rate + other.exp_rate,
            subexp_coeff=sub_c,
            subexp_power=sub_p,
            poly_deg=self.poly_deg + other.poly_deg,
            constant_cap=cap,
            label=f"({self.label}) * ({other.label})",
        )

    def is_summable(self, eps: float = 1e-12) -> bool:
        """Return True iff `sum_{d >= 1} R(d) < infinity` asymptotically."""
        if self.constant_cap is not None:
            return False
        if self.exp_rate > eps:
            return False
        if self.exp_rate < -eps:
            return True
        if self.subexp_power > 1.0 + eps and abs(self.subexp_coeff) > eps:
            return self.subexp_coeff < -eps
        if abs(self.subexp_power - 1.0) <= eps and abs(self.subexp_coeff) > eps:
            return (self.poly_deg + self.subexp_coeff) < (-1.0 - eps)
        return self.poly_deg < (-1.0 - eps)

    def is_bounded_or_decaying(self, eps: float = 1e-12) -> bool:
        """Return True iff `R(d)` does not diverge as `d -> infinity`."""
        if self.exp_rate > eps:
            return False
        if self.exp_rate < -eps:
            return True
        if self.subexp_power > 1.0 + eps and self.subexp_coeff > eps:
            return False
        if self.subexp_power > 1.0 + eps and self.subexp_coeff < -eps:
            return True
        if abs(self.subexp_power - 1.0) <= eps:
            return (self.poly_deg + self.subexp_coeff) <= eps
        return self.poly_deg <= eps

    def dominant_summary(self, eps: float = 1e-12) -> str:
        """Return compact human-readable description of the leading term."""
        if self.constant_cap is not None:
            return f"saturates_cap({self.constant_cap:.4f})"
        if abs(self.exp_rate) > eps:
            return f"exp({self.exp_rate:+.5f}*d)"
        if self.subexp_power > 1.0 + eps and abs(self.subexp_coeff) > eps:
            return f"exp({self.subexp_coeff:+.4f}*(ln d)^{self.subexp_power:.2f})"
        if abs(self.poly_deg) > eps:
            return f"d^({self.poly_deg:+.2f})"
        return "O(1)"

    def score_tuple(self) -> Tuple[int, float, float, float]:
        """Ordering tuple where smaller values mean strictly faster decay."""
        cap_flag = 1 if self.constant_cap is not None else 0
        sub_eff = self.subexp_coeff if self.subexp_power > 1.0 else 0.0
        return (cap_flag, round(self.exp_rate, 9), round(sub_eff, 9), round(self.poly_deg, 9))

    def to_dict(self) -> Dict[str, object]:
        """Serialise rate to a JSON-compatible dictionary."""
        return {
            "exp_rate": round(self.exp_rate, 6),
            "subexp_coeff": round(self.subexp_coeff, 6),
            "subexp_power": round(self.subexp_power, 6),
            "poly_deg": round(self.poly_deg, 6),
            "constant_cap": self.constant_cap,
            "is_summable": self.is_summable(),
            "dominant": self.dominant_summary(),
        }


@dataclass(frozen=True)
class RegimeSpec:
    """Parametrised target problem regime (domain-agnostic)."""

    regime_id: str
    domain: str
    start_state: str
    goal_state: str
    require_summable_budget: bool
    params: Mapping[str, object]
    active_foils: FrozenSet[str]
    description: str
    closure_note: str = "open"

    def param_float(self, key: str, default: float = 0.0) -> float:
        """Read a floating-point regime parameter safely."""
        val = self.params.get(key, default)
        return float(val) if isinstance(val, (int, float)) else default

    def param_bool(self, key: str, default: bool = False) -> bool:
        """Read a boolean regime parameter safely."""
        return bool(self.params.get(key, default))


@dataclass(frozen=True)
class ProofMorphism:
    """One typed atomic mathematical operator in a proof architecture."""

    morphism_id: str
    title: str
    input_state: str
    output_state: str
    tags: FrozenSet[str]
    cost_fn: Callable[[RegimeSpec], AsymptoticRate]
    precondition_fn: Callable[[RegimeSpec], Tuple[bool, str]]
    is_proved: bool = True
    abstract_spec: str = ""


@dataclass(frozen=True)
class HandlePredicate:
    """Dualised dead-end obstruction constraint acting on a composed pipeline."""

    handle_id: str
    title: str
    witness_foil: str
    source_de_ids: Tuple[str, ...]
    blocks_pipeline: Callable[[Tuple[ProofMorphism, ...], RegimeSpec], Tuple[bool, str]]
    escape_requirement: str


@dataclass(frozen=True)
class PipelineEvaluation:
    """Full audit result for one type-valid candidate pipeline."""

    morphism_ids: Tuple[str, ...]
    states: Tuple[str, ...]
    uses_abstract: bool
    abstract_ids: Tuple[str, ...]
    preconditions_ok: bool
    precondition_failures: Tuple[str, ...]
    net_rate: AsymptoticRate
    budget_ok: bool
    violated_handles: Tuple[str, ...]
    handle_reasons: Tuple[str, ...]
    is_sat: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise pipeline evaluation to JSON-compatible dictionary."""
        return {
            "morphism_ids": list(self.morphism_ids),
            "states": list(self.states),
            "uses_abstract": self.uses_abstract,
            "abstract_ids": list(self.abstract_ids),
            "preconditions_ok": self.preconditions_ok,
            "precondition_failures": list(self.precondition_failures),
            "net_rate": self.net_rate.to_dict(),
            "budget_ok": self.budget_ok,
            "violated_handles": list(self.violated_handles),
            "handle_reasons": list(self.handle_reasons),
            "is_sat": self.is_sat,
        }


@dataclass(frozen=True)
class HandleAblationRow:
    """Drop-one-handle ablation metrics quantifying one handle's constraint power."""

    handle_id: str
    title: str
    surviving_with_all_type: int
    surviving_without_handle_type: int
    uniquely_blocked_type: int
    marginal_bits_type: float
    surviving_with_all_full: int
    surviving_without_handle_full: int
    uniquely_blocked_full: int
    marginal_bits_full: float

    def to_dict(self) -> Dict[str, object]:
        """Serialise ablation row into JSON mapping."""
        return {
            "handle_id": self.handle_id,
            "title": self.title,
            "surviving_with_all_type": self.surviving_with_all_type,
            "surviving_without_handle_type": self.surviving_without_handle_type,
            "uniquely_blocked_type": self.uniquely_blocked_type,
            "marginal_bits_type": round(self.marginal_bits_type, 4),
            "surviving_with_all_full": self.surviving_with_all_full,
            "surviving_without_handle_full": self.surviving_without_handle_full,
            "uniquely_blocked_full": self.uniquely_blocked_full,
            "marginal_bits_full": round(self.marginal_bits_full, 4),
        }


@dataclass(frozen=True)
class MissingPrimitiveSpec:
    """Exact signature of an unproved morphism whose addition turns `UNSAT` into `SAT`."""

    morphism_id: str
    title: str
    input_state: str
    output_state: str
    required_spec: str
    closing_pipeline: Tuple[str, ...]
    resulting_rate: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        """Serialise missing-primitive specification."""
        return {
            "morphism_id": self.morphism_id,
            "title": self.title,
            "input_state": self.input_state,
            "output_state": self.output_state,
            "required_spec": self.required_spec,
            "closing_pipeline": list(self.closing_pipeline),
            "resulting_rate": dict(self.resulting_rate),
        }


@dataclass(frozen=True)
class ChronologicalStep:
    """One chronological dead-end family step in the information-gain curve."""

    step_index: int
    min_de_num: int
    record_id: str
    primary_handle: str
    newly_activated_handles: Tuple[str, ...]
    surviving_before: int
    surviving_after: int
    bits_gained: float
    is_zero_bit_redundant: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise chronological step."""
        return {
            "step_index": self.step_index,
            "min_de_num": self.min_de_num,
            "record_id": self.record_id,
            "primary_handle": self.primary_handle,
            "newly_activated_handles": list(self.newly_activated_handles),
            "surviving_before": self.surviving_before,
            "surviving_after": self.surviving_after,
            "bits_gained": round(self.bits_gained, 4),
            "is_zero_bit_redundant": self.is_zero_bit_redundant,
        }


@dataclass(frozen=True)
class SynthesisReport:
    """Full structured output of `HandleSynthesisEngine.synthesise`."""

    regime_id: str
    domain: str
    status: str
    closure_note: str
    total_type_valid_proved: int
    handle_only_survivors_proved: int
    precond_and_budget_survivors_proved: int
    sat_pipelines: Tuple[PipelineEvaluation, ...]
    rejected_count: int
    ablation: Tuple[HandleAblationRow, ...]
    minimal_unsat_core: Tuple[str, ...]
    missing_primitives: Tuple[MissingPrimitiveSpec, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise synthesis report to JSON-compatible dictionary."""
        return {
            "regime_id": self.regime_id,
            "domain": self.domain,
            "status": self.status,
            "closure_note": self.closure_note,
            "total_type_valid_proved": self.total_type_valid_proved,
            "handle_only_survivors_proved": self.handle_only_survivors_proved,
            "precond_and_budget_survivors_proved": self.precond_and_budget_survivors_proved,
            "sat_count": len(self.sat_pipelines),
            "sat_pipelines": list(map(lambda p: p.to_dict(), self.sat_pipelines)),
            "rejected_count": self.rejected_count,
            "ablation": list(map(lambda a: a.to_dict(), self.ablation)),
            "minimal_unsat_core": list(self.minimal_unsat_core),
            "missing_primitives": list(map(lambda m: m.to_dict(), self.missing_primitives)),
        }

    def to_json(self, indent: int = 2) -> str:
        """Format synthesis report as indented JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def safe_bits(before: int, after: int) -> float:
    """Return non-negative Shannon bits gained when pruning `before -> after` candidates."""
    if before <= 0:
        return 0.0
    if after <= 0:
        return math.log2(before + 1.0)
    if before <= after:
        return 0.0
    return math.log2(float(before) / float(after))


def pipeline_tags(pipeline: Sequence[ProofMorphism]) -> FrozenSet[str]:
    """Return the union of all structural tags across `pipeline`."""
    return functools.reduce(lambda acc, m: acc | m.tags, pipeline, frozenset())


__all__ = [
    "AsymptoticRate",
    "ChronologicalStep",
    "HandleAblationRow",
    "HandlePredicate",
    "MissingPrimitiveSpec",
    "PipelineEvaluation",
    "ProofMorphism",
    "RegimeSpec",
    "SynthesisReport",
    "pipeline_tags",
    "safe_bits",
]

# APAF Bioinformatics | handle_types.py | Approved | 2027-01-01
