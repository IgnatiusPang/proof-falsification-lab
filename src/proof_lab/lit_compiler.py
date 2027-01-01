"""Spec-driven external literature query planner & caveat-aware theorem compiler.

Translates `UNSAT` `MissingPrimitiveSpec` targets into targeted cross-field
literature search briefs, and compiles structured external theorem cards into
typed `ProofMorphism` objects with automatic Wall XII caveat preconditions
(prime-field-only, almost-all-moduli, polynomial-subgroup, independent-digits,
ineffective-constant, and almost-everywhere-parameter guards).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, Mapping, Optional, Sequence, Tuple

from .handle_synth import HandleSynthesisEngine
from .handle_types import (
    AsymptoticRate,
    HandlePredicate,
    MissingPrimitiveSpec,
    ProofMorphism,
    RegimeSpec,
    SynthesisReport,
)


@dataclass(frozen=True)
class LiteratureQueryPlan:
    """Structured cross-field literature search brief generated from an `UNSAT` gap."""

    regime_id: str
    domain: str
    gap_morphism_id: str
    input_state: str
    output_state: str
    required_spec: str
    target_venues: Tuple[str, ...]
    search_queries: Tuple[str, ...]
    mandatory_hypotheses: Tuple[str, ...]
    instant_reject_caveats: Tuple[str, ...]
    required_foils_to_break: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise query plan into JSON-compatible dictionary."""
        return {
            "regime_id": self.regime_id,
            "domain": self.domain,
            "gap_morphism_id": self.gap_morphism_id,
            "input_state": self.input_state,
            "output_state": self.output_state,
            "required_spec": self.required_spec,
            "target_venues": list(self.target_venues),
            "search_queries": list(self.search_queries),
            "mandatory_hypotheses": list(self.mandatory_hypotheses),
            "instant_reject_caveats": list(self.instant_reject_caveats),
            "required_foils_to_break": list(self.required_foils_to_break),
        }


@dataclass(frozen=True)
class ExternalTheoremCard:
    """Declarative representation of one external theorem with explicit caveats."""

    card_id: str
    citation_key: str
    title: str
    authors_year: str
    domain: str
    input_state: str
    output_state: str
    rate_exp: float = 0.0
    rate_subexp_coeff: float = 0.0
    rate_subexp_power: float = 0.0
    rate_poly_deg: float = 0.0
    rate_cap: Optional[float] = None
    rate_label: str = "O(1)"
    tags: Tuple[str, ...] = ()
    caveats: Mapping[str, bool] = ()  # type: ignore[assignment]
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ExternalTheoremCard:
        """Load an `ExternalTheoremCard` from decoded JSON mapping."""
        raw_tags = data.get("tags", ())
        raw_cav = data.get("caveats", {})
        tags_t = tuple(map(str, raw_tags)) if isinstance(raw_tags, (list, tuple)) else ()
        cav_d: Dict[str, bool] = (
            dict(map(lambda kv: (str(kv[0]), bool(kv[1])), raw_cav.items()))
            if isinstance(raw_cav, Mapping)
            else {}
        )
        rcap = data.get("rate_cap")
        return cls(
            card_id=str(data["card_id"]),
            citation_key=str(data.get("citation_key", data["card_id"])),
            title=str(data["title"]),
            authors_year=str(data.get("authors_year", "")),
            domain=str(data.get("domain", "generic")),
            input_state=str(data["input_state"]),
            output_state=str(data["output_state"]),
            rate_exp=float(data.get("rate_exp", 0.0)),  # type: ignore[arg-type]
            rate_subexp_coeff=float(data.get("rate_subexp_coeff", 0.0)),  # type: ignore[arg-type]
            rate_subexp_power=float(data.get("rate_subexp_power", 0.0)),  # type: ignore[arg-type]
            rate_poly_deg=float(data.get("rate_poly_deg", 0.0)),  # type: ignore[arg-type]
            rate_cap=float(rcap) if isinstance(rcap, (int, float)) else None,
            rate_label=str(data.get("rate_label", "O(1)")),
            tags=tags_t,
            caveats=cav_d,
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class CompiledCardAudit:
    """Result of compiling an external theorem card and testing it inside `handle_synth`."""

    card_id: str
    citation_key: str
    regime_id: str
    precond_passed: bool
    precond_reason: str
    triggered_caveats: Tuple[str, ...]
    baseline_status: str
    augmented_status: str
    turned_unsat_to_sat: bool
    closing_pipeline: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise audit verdict into JSON-compatible dictionary."""
        return {
            "card_id": self.card_id,
            "citation_key": self.citation_key,
            "regime_id": self.regime_id,
            "precond_passed": self.precond_passed,
            "precond_reason": self.precond_reason,
            "triggered_caveats": list(self.triggered_caveats),
            "baseline_status": self.baseline_status,
            "augmented_status": self.augmented_status,
            "turned_unsat_to_sat": self.turned_unsat_to_sat,
            "closing_pipeline": list(self.closing_pipeline),
        }


_CAVEAT_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("prime_field_only", "requires_prime_power", "Theorem holds only for prime fields F_p, failing on prime-power rings Z/p^k Z (DE-0615)."),
    ("almost_all_moduli_only", "requires_individual_family", "Theorem holds only for almost all moduli, excluding density-0 families {3^k}, {5^k} (DE-0680)."),
    ("requires_poly_subgroup", "log_length_progression", "Theorem requires subgroup size >= q^delta, failing on O(log q) geometric progressions (BGK mismatch)."),
    ("requires_independent_digits", "has_carry_coupling", "Theorem assumes independent digits, breaking under binary carry coupling (Maynard Riesz mismatch)."),
    ("ineffective_constant", "require_effective_zero_axiom", "Theorem yields ineffective constant (Subspace/abc), blocked under effective zero-axiom regime."),
    ("requires_conjectural_abc", "require_effective_zero_axiom", "Theorem relies on conjectural effective abc rather than unconditional axioms (blocked under zero-axiom regime)."),
    ("almost_everywhere_param_only", "requires_single_parameter", "Theorem holds outside a dim-0 exceptional set, failing to classify a single rational parameter (a = 1/2)."),
)


def _evaluate_card_caveats(card: ExternalTheoremCard, regime: RegimeSpec) -> Tuple[str, ...]:
    """Return tuple of human-readable Wall XII caveat violations on `regime`."""
    cav = dict(card.caveats) if isinstance(card.caveats, Mapping) else {}
    # Derive sensible defaults from regime domain when explicit params are omitted
    is_prime_power = regime.param_bool("requires_prime_power", regime.domain == "wall3_q1")
    is_indiv_fam = regime.param_bool("requires_individual_family", regime.domain == "wall3_q1")
    is_log_prog = regime.param_bool("log_length_progression", regime.domain == "wall3_q1")
    has_carry = regime.param_bool("has_carry_coupling", regime.domain in ("wall1c_cycles", "wall2_fixed_barrier"))
    req_eff = not regime.param_bool("allow_ineffective_diophantine", False)
    req_single = regime.param_bool("requires_single_parameter", True)
    env_flags: Dict[str, bool] = {
        "requires_prime_power": is_prime_power,
        "requires_individual_family": is_indiv_fam,
        "log_length_progression": is_log_prog,
        "has_carry_coupling": has_carry,
        "require_effective_zero_axiom": req_eff,
        "requires_single_parameter": req_single,
    }
    return tuple(
        map(
            lambda rule: f"{rule[0]}: {rule[2]}",
            filter(
                lambda rule: bool(cav.get(rule[0], False)) and env_flags.get(rule[1], False),
                _CAVEAT_RULES,
            ),
        )
    )


def compile_theorem_card(card: ExternalTheoremCard) -> ProofMorphism:
    """Compile an `ExternalTheoremCard` into a caveat-guarded `ProofMorphism`."""
    rate = AsymptoticRate(
        exp_rate=card.rate_exp,
        subexp_coeff=card.rate_subexp_coeff,
        subexp_power=card.rate_subexp_power,
        poly_deg=card.rate_poly_deg,
        constant_cap=card.rate_cap,
        label=card.rate_label,
    )

    def _pre(r: RegimeSpec) -> Tuple[bool, str]:
        hits = _evaluate_card_caveats(card, r)
        if hits:
            return (False, "; ".join(hits))
        return (True, "ok")

    return ProofMorphism(
        morphism_id=f"EXT::{card.card_id}",
        title=f"[{card.citation_key}] {card.title}",
        input_state=card.input_state,
        output_state=card.output_state,
        tags=frozenset(card.tags),
        cost_fn=lambda _r: rate,
        precondition_fn=_pre,
        is_proved=True,
    )


def test_card_against_regime(
    card: ExternalTheoremCard,
    engine: HandleSynthesisEngine,
    regime: RegimeSpec,
    handles: Sequence[HandlePredicate],
    max_len: int = 6,
) -> CompiledCardAudit:
    """Insert a compiled external theorem card and audit whether it turns `UNSAT` to `SAT`."""
    base_rep = engine.synthesise(regime, handles, max_len=max_len)
    morph = compile_theorem_card(card)
    pre_ok, pre_reason = morph.precondition_fn(regime)
    cav_hits = _evaluate_card_caveats(card, regime)
    aug_engine = HandleSynthesisEngine(engine.morphisms + (morph,))
    aug_rep = aug_engine.synthesise(regime, handles, max_len=max_len)
    closing = aug_rep.sat_pipelines[0].morphism_ids if aug_rep.sat_pipelines else ()
    flipped = (base_rep.status == "UNSAT") and (aug_rep.status == "SAT")
    return CompiledCardAudit(
        card_id=card.card_id,
        citation_key=card.citation_key,
        regime_id=regime.regime_id,
        precond_passed=pre_ok,
        precond_reason=pre_reason,
        triggered_caveats=cav_hits,
        baseline_status=base_rep.status,
        augmented_status=aug_rep.status,
        turned_unsat_to_sat=flipped,
        closing_pipeline=closing,
    )


def emit_literature_query_plans(
    report: SynthesisReport,
    regime: RegimeSpec,
) -> Tuple[LiteratureQueryPlan, ...]:
    """Emit structured cross-field search briefs for every missing primitive in `report`."""
    venues = ("arXiv:math.NT", "arXiv:math.DS", "arXiv:math.PR", "arXiv:math.CO", "Zenodo", "rStation", "MathOverflow")
    base_caveats = (
        "Reject prime-field-only theorems (must hold on Z/p^k Z prime powers)",
        "Reject almost-all-moduli theorems skipping density-0 families {3^k}, {5^k}",
        "Reject subgroup size >= q^delta bounds on O(log q) progressions",
        "Reject independent-digit Riesz bounds ignoring binary carry coupling",
        "Reject qualitative/ineffective constants when effective zero-axiom Lean bound is required",
    )

    def _for_spec(spec: MissingPrimitiveSpec) -> LiteratureQueryPlan:
        queries = (
            f"{spec.input_state.lower().replace('_', ' ')} to {spec.output_state.lower().replace('_', ' ')} {regime.domain}",
            spec.title,
            f"{spec.required_spec[:90]}",
        )
        hyps = (
            f"Must transform state {spec.input_state} -> {spec.output_state}",
            f"Must preserve asymptotic closure: {spec.resulting_rate.get('dominant', 'bounded')}",
            f"Must survive active foils: {', '.join(sorted(regime.active_foils))}",
        )
        return LiteratureQueryPlan(
            regime_id=regime.regime_id,
            domain=regime.domain,
            gap_morphism_id=spec.morphism_id,
            input_state=spec.input_state,
            output_state=spec.output_state,
            required_spec=spec.required_spec,
            target_venues=venues,
            search_queries=queries,
            mandatory_hypotheses=hyps,
            instant_reject_caveats=base_caveats,
            required_foils_to_break=tuple(sorted(regime.active_foils)),
        )

    return tuple(map(_for_spec, report.missing_primitives))


def build_calibration_theorem_cards() -> Dict[str, ExternalTheoremCard]:
    """Return 4 negative Wall XII control cards and 2 positive calibration cards."""
    return {
        "eberhard_varju_2021": ExternalTheoremCard(
            card_id="eberhard_varju_2021",
            citation_key="arXiv:2003.08117",
            title="Mixing time of the Chung-Diaconis-Graham random process",
            authors_year="Eberhard & Varju (2021)",
            domain="wall3_q1",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_FIXED_TOTAL",
            rate_poly_deg=-2.0,
            rate_label="d^(-2)",
            tags=("fourier", "l1_mixing", "arithmetic_word", "fixed_total_conditioned"),
            caveats={"almost_all_moduli_only": True},
            notes="Negative control: skips density-0 prime-power families {3^k}, {5^k} (DE-0680).",
        ),
        "breuillard_varju_2019": ExternalTheoremCard(
            card_id="breuillard_varju_2019",
            citation_key="arXiv:1609.03835",
            title="Cutoff for ax + b random walks on F_p",
            authors_year="Breuillard & Varju (2019)",
            domain="wall3_q1",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_FIXED_TOTAL",
            rate_poly_deg=-2.0,
            rate_label="d^(-2)",
            tags=("fourier", "l1_mixing", "arithmetic_word", "fixed_total_conditioned"),
            caveats={"prime_field_only": True},
            notes="Negative control: prime fields only, fails nested prime-power subrings (DE-0615).",
        ),
        "bgk_dibenedetto_2020": ExternalTheoremCard(
            card_id="bgk_dibenedetto_2020",
            citation_key="DiBenedetto2020",
            title="Exponential sums over multiplicative subgroups in F_p",
            authors_year="Di Benedetto et al. (2020)",
            domain="wall3_q1",
            input_state="RAW_MEASURE",
            output_state="L1_CLOSE_FIXED_TOTAL",
            rate_poly_deg=-2.0,
            rate_label="d^(-2)",
            tags=("fourier", "l1_mixing", "arithmetic_word", "fixed_total_conditioned"),
            caveats={"prime_field_only": True, "requires_poly_subgroup": True},
            notes="Negative control: requires subgroup size >= q^delta, fails on O(log q) steps.",
        ),
        "maynard_2019_riesz": ExternalTheoremCard(
            card_id="maynard_2019_riesz",
            citation_key="Maynard2019",
            title="Fourier l^1 Riesz-product bounds for digit-restricted sets",
            authors_year="Maynard (2019)",
            domain="wall2_fixed_barrier",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            rate_label="c'>0.050044",
            tags=("sign_symmetric", "effective", "excised_power_of_3"),
            caveats={"requires_independent_digits": True},
            notes="Negative control: breaks under binary carry coupling on Collatz chunks.",
        ),
        "rstation_102_subspace_card": ExternalTheoremCard(
            card_id="rstation_102_subspace_card",
            citation_key="rstation-collatz-102",
            title="Super-linear chunk concentration with Subspace Theorem input",
            authors_year="Lyapunov Weaver & Fourier Wren (2026)",
            domain="wall2_fixed_barrier",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            rate_label="c'=0.05289",
            tags=("sign_symmetric", "diophantine_s_unit", "ineffective"),
            caveats={"ineffective_constant": True},
            notes="Positive control on prose regime; blocked automatically on effective zero-axiom regime.",
        ),
        "eljaouhari_2026_packing_card": ExternalTheoremCard(
            card_id="eljaouhari_2026_packing_card",
            citation_key="eljaouhari2026-atoms",
            title="SelectedBlock + ConcreteKernel injective fixed-total packing (L^1 -> L^infty)",
            authors_year="El Jaouhari (2026)",
            domain="wall3_q1",
            input_state="L1_CLOSE_TO_HAAR",
            output_state="LOCAL_LINF_FLOOR",
            rate_poly_deg=0.5,
            rate_label="sqrt(d)",
            tags=("arithmetic_word", "subset_lower_kernel", "untruncated_multipath", "l1_to_linf"),
            caveats={},
            notes="Positive control: snaps cleanly into stripped p3_a1 engine to flip UNSAT -> SAT.",
        ),
        "collatz_448_four_piece_card": ExternalTheoremCard(
            card_id="collatz_448_four_piece_card",
            citation_key="rstation-collatz-448",
            title="Four-piece separation with Stewart-Yu effective logarithmic radical bound & two-prime fourth moments",
            authors_year="Avitia (2026)",
            domain="wall2_fixed_barrier",
            input_state="DECOUPLED_SCALE_CHUNKS",
            output_state="BEYOND_CRAMER_00529",
            rate_label="c'=0.066556",
            tags=("sign_symmetric", "effective", "two_prime_four_piece"),
            caveats={},
            notes="Tests whether unconditional Stewart-Yu radical bounds + two-prime fourth moments close W2-R1 effectively.",
        ),
        "collatz_515_triple_carry_card": ExternalTheoremCard(
            card_id="collatz_515_triple_carry_card",
            citation_key="rstation-collatz-515",
            title="Freund weighted triple-pair integer-carry-range recursion on distinct odd states",
            authors_year="rStation collatz_515 (2026)",
            domain="wall1c_cycles",
            input_state="DIVISIBILITY_COUPLED_CORE",
            output_state="UNIVERSAL_NO_CYCLES",
            rate_cap=0.99,
            rate_label="occ>17M_only",
            tags=("carry_recurrence", "diophantine_s_unit", "ineffective"),
            caveats={"ineffective_constant": True},
            notes="Subspace Theorem band count is ineffective and gives occupation > 17M rather than full cycle exclusion.",
        ),
    }


__all__ = [
    "CompiledCardAudit",
    "ExternalTheoremCard",
    "LiteratureQueryPlan",
    "build_calibration_theorem_cards",
    "compile_theorem_card",
    "emit_literature_query_plans",
    "test_card_against_regime",
]

# APAF Bioinformatics | lit_compiler.py | Approved | 2027-01-01
