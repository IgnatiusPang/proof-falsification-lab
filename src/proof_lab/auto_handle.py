"""Automatic counterexample-to-handle distiller with `0`-bit redundancy gating.

Converts killed `TwinScreeningVerdict`, `TriageScoreRow`, or `FoilReport` records
into structured handle decisions (`PROMOTE_NEW_HANDLE` vs. `REDUNDANT_SKIP`) and
ready-to-append `DeadEndEntry` Markdown skeletons without bloating redundant loops.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, Mapping, Sequence, Tuple

from .dead_end_ledger import DeadEndEntry
from .handle_synth import HandleSynthesisEngine
from .handle_types import HandlePredicate, RegimeSpec
from .twin_world_cegis import TwinScreeningVerdict


@dataclass(frozen=True)
class DistilledHandleDecision:
    """Structured outcome of distilling one falsified probe into handle constraints."""

    source_id: str
    domain: str
    regime_id: str
    inferred_handle_ids: Tuple[str, ...]
    novel_handle_ids: Tuple[str, ...]
    marginal_bits: float
    is_redundant: bool
    decision: str
    witness_summary: str
    dead_end_markdown: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise distillation decision to JSON-compatible dictionary."""
        return {
            "source_id": self.source_id,
            "domain": self.domain,
            "regime_id": self.regime_id,
            "inferred_handle_ids": list(self.inferred_handle_ids),
            "novel_handle_ids": list(self.novel_handle_ids),
            "marginal_bits": round(self.marginal_bits, 4),
            "is_redundant": self.is_redundant,
            "decision": self.decision,
            "witness_summary": self.witness_summary,
            "dead_end_markdown": self.dead_end_markdown,
        }

    def to_json(self, indent: int = 2) -> str:
        """Render distillation decision as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _build_decision(
    source_id: str,
    title: str,
    probe_name: str,
    idea: str,
    witness_summary: str,
    inferred_handle_ids: Sequence[str],
    engine: HandleSynthesisEngine,
    regime: RegimeSpec,
    handles: Sequence[HandlePredicate],
    existing_handle_ids: Sequence[str],
    next_de_id: str = "DE-NEXT",
    date_str: str = "2027-01-01",
    max_len: int = 6,
) -> DistilledHandleDecision:
    cand = tuple(inferred_handle_ids)
    alarm = engine.check_redundancy_alarm(
        regime,
        candidate_handle_ids=cand,
        existing_handle_ids=tuple(existing_handle_ids),
        handles=handles,
        max_len=max_len,
    )
    bits = float(alarm["marginal_bits"])  # type: ignore[arg-type]
    is_red = bool(alarm["alarm_triggered"])
    novel = tuple(map(str, alarm["novel_handles"]))  # type: ignore[arg-type]
    decision = "REDUNDANT_SKIP" if is_red else "PROMOTE_NEW_HANDLE"
    md = ""
    if not is_red:
        entry = DeadEndEntry(
            de_id=next_de_id,
            title=title,
            date_str=date_str,
            probe=probe_name,
            idea=idea,
            kill_mechanism=witness_summary,
            hard_rule=(
                f"Active handle(s) {', '.join(cand)} add {bits:.4f} bits of pruning on "
                f"{regime.regime_id}; halt future 0-bit repeats via handle-redundancy."
            ),
        )
        md = entry.to_markdown()
    return DistilledHandleDecision(
        source_id=source_id,
        domain=regime.domain,
        regime_id=regime.regime_id,
        inferred_handle_ids=cand,
        novel_handle_ids=novel,
        marginal_bits=bits,
        is_redundant=is_red,
        decision=decision,
        witness_summary=witness_summary,
        dead_end_markdown=md,
    )


def distil_from_twin_verdict(
    verdict: TwinScreeningVerdict,
    engine: HandleSynthesisEngine,
    regime: RegimeSpec,
    handles: Sequence[HandlePredicate],
    existing_handle_ids: Sequence[str],
    next_de_id: str = "DE-NEXT",
    date_str: str = "2027-01-01",
    max_len: int = 6,
) -> DistilledHandleDecision:
    """Distil one killed `TwinScreeningVerdict` into a handle decision and DE skeleton."""
    if verdict.promoted_morphism_ready:
        return DistilledHandleDecision(
            source_id=verdict.invariant_id,
            domain=regime.domain,
            regime_id=regime.regime_id,
            inferred_handle_ids=(),
            novel_handle_ids=(),
            marginal_bits=0.0,
            is_redundant=False,
            decision="SURVIVED_PROMOTE_MORPHISM",
            witness_summary=verdict.killed_reason,
            dead_end_markdown="",
        )
    return _build_decision(
        source_id=verdict.invariant_id,
        title=f"{verdict.invariant_id}: {verdict.title}",
        probe_name="twin_world_cegis",
        idea=f"Twin-world candidate invariant ({verdict.family_tag}): {verdict.title}",
        witness_summary=f"{verdict.status}: {verdict.killed_reason}",
        inferred_handle_ids=verdict.handle_tags,
        engine=engine,
        regime=regime,
        handles=handles,
        existing_handle_ids=existing_handle_ids,
        next_de_id=next_de_id,
        date_str=date_str,
        max_len=max_len,
    )


def distil_from_report_dict(
    report_dict: Mapping[str, object],
    inferred_handle_ids: Sequence[str],
    engine: HandleSynthesisEngine,
    regime: RegimeSpec,
    handles: Sequence[HandlePredicate],
    existing_handle_ids: Sequence[str],
    next_de_id: str = "DE-NEXT",
    date_str: str = "2027-01-01",
    max_len: int = 6,
) -> DistilledHandleDecision:
    """Distil a generic killed `FoilReport` or `TriageScoreRow` dict into a handle decision."""
    src_id = str(report_dict.get("hypothesis_id") or report_dict.get("hypothesis_name") or "unknown_probe")
    verdict_s = str(report_dict.get("verdict", "KILLED"))
    killed_by = report_dict.get("killed_by")
    witness = (
        f"verdict={verdict_s}; killed_by={killed_by}"
        if killed_by
        else f"verdict={verdict_s}; foil_margin_last={report_dict.get('foil_margin_last', 'n/a')}"
    )
    return _build_decision(
        source_id=src_id,
        title=str(report_dict.get("description", src_id)),
        probe_name="proof_lab_report",
        idea=str(report_dict.get("description", src_id)),
        witness_summary=witness,
        inferred_handle_ids=inferred_handle_ids,
        engine=engine,
        regime=regime,
        handles=handles,
        existing_handle_ids=existing_handle_ids,
        next_de_id=next_de_id,
        date_str=date_str,
        max_len=max_len,
    )


__all__ = [
    "DistilledHandleDecision",
    "distil_from_report_dict",
    "distil_from_twin_verdict",
]

# APAF Bioinformatics | auto_handle.py | Approved | 2027-01-01
