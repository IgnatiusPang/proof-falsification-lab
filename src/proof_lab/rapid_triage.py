"""Generic 3-stage multi-scale rapid-triage funnel (`RapidTriageRunner`).

Catches doomed hypotheses before heavy formalisation or large-scale computation:
- Stage 0 (Instant Kill): rejects norm/phase-collapsed invariants and hypotheses that
  fail to separate target from adversarial foil at the smallest scale.
- Stage 1 (Multi-Scale Null, Reversal, & Slope Check): tracks `foil_margin_last`
  explicitly to flag `foil >= target` inversions, compares against matched random nulls,
  and checks whether the margin widens or collapses across increasing scales.
- Stage 2 (Scoreboard & Auto `DE-XXXX` Skeletons): returns a compact scoreboard plus
  ready-to-append dead-end catalogue entries for every killed hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Callable, Dict, Optional, Sequence, Tuple


class TriageVerdict(Enum):
    """Compact triage outcome classification for one hypothesis."""

    SURVIVED = "SURVIVED"
    KILLED_FOIL = "KILLED_FOIL"
    KILLED_NORM_COLLAPSE = "KILLED_NORM_COLLAPSE"
    KILLED_NULL = "KILLED_NULL"
    KILLED_SLOPE = "KILLED_SLOPE"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"


@dataclass(frozen=True)
class TriageMetric:
    """Single-scale evaluation returned by a `TriageHypothesisSpec.eval_fn`."""

    scale: int
    target_val: float
    foil_val: float
    null_val: float
    collapsed_val: float
    detail: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        """Serialise single-scale metric to a JSON-compatible dictionary."""
        return {
            "scale": self.scale,
            "target_val": round(self.target_val, 8),
            "foil_val": round(self.foil_val, 8),
            "null_val": round(self.null_val, 8),
            "collapsed_val": round(self.collapsed_val, 8),
            "detail": dict(self.detail),
        }


EvalFn = Callable[[int], TriageMetric]


@dataclass(frozen=True)
class TriageHypothesisSpec:
    """Declarative specification for one hypothesis screened by `RapidTriageRunner`."""

    hypothesis_id: str
    category: str
    description: str
    preserves_structure: bool
    target_direction: str
    eval_fn: EvalFn
    positive_control_fn: Optional[Callable[[], int]] = None


@dataclass(frozen=True)
class TriageScoreRow:
    """Scored outcome for one hypothesis across the 3-stage triage funnel."""

    hypothesis_id: str
    category: str
    description: str
    verdict: TriageVerdict
    stage_killed: Optional[int]
    foil_gap_max: float
    foil_margin_last: float
    null_margin_first: float
    null_margin_last: float
    slope_trend: str
    positive_control_false_kills: int
    horizon_metrics: Tuple[TriageMetric, ...]
    dead_end_skeleton: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise scored row to a JSON-compatible dictionary."""
        return {
            "hypothesis_id": self.hypothesis_id,
            "category": self.category,
            "description": self.description,
            "verdict": self.verdict.value,
            "stage_killed": self.stage_killed,
            "foil_gap_max": round(self.foil_gap_max, 8),
            "foil_margin_last": round(self.foil_margin_last, 8),
            "null_margin_first": round(self.null_margin_first, 8),
            "null_margin_last": round(self.null_margin_last, 8),
            "slope_trend": self.slope_trend,
            "positive_control_false_kills": self.positive_control_false_kills,
            "horizon_metrics": list(map(lambda m: m.to_dict(), self.horizon_metrics)),
            "dead_end_skeleton": self.dead_end_skeleton,
        }


@dataclass(frozen=True)
class RapidTriageConfig:
    """Configuration controlling multi-scale triage tolerances and filters."""

    scales: Tuple[int, ...] = (6, 8, 10, 12)
    category_filter: Optional[str] = None
    foil_tol: float = 1e-6
    null_tol: float = 1e-6
    min_foil_margin: float = 0.0
    check_foil_reversal: bool = True
    require_non_closing_slope: bool = True
    date_str: str = "2026-12-21"


@dataclass(frozen=True)
class RapidTriageReport:
    """Aggregate report emitted by `RapidTriageRunner.run`."""

    category_filter: str
    scales: Tuple[int, ...]
    total_tested: int
    survived_count: int
    killed_counts: Dict[str, int]
    exact_viols: int
    scoreboard: Tuple[TriageScoreRow, ...]
    dead_end_markdown_batch: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise aggregate report into a JSON-compatible dictionary."""
        return {
            "category_filter": self.category_filter,
            "scales": list(self.scales),
            "total_tested": self.total_tested,
            "survived_count": self.survived_count,
            "killed_counts": dict(self.killed_counts),
            "exact_viols": self.exact_viols,
            "scoreboard": list(map(lambda r: r.to_dict(), self.scoreboard)),
            "dead_end_markdown_batch": self.dead_end_markdown_batch,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise aggregate report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _oriented_margin(lhs: float, rhs: float, direction: str) -> float:
    return (lhs - rhs) if direction == "greater" else (rhs - lhs)


def _classify_slope(m_first: float, m_last: float, tol: float = 1e-6) -> str:
    if m_last > m_first + tol:
        return "WIDENING"
    if m_last < m_first - tol:
        return "CLOSING"
    return "FLAT"


def _format_skeleton(spec: TriageHypothesisSpec, verdict: TriageVerdict, date_str: str, detail: str) -> str:
    return (
        f"### `DE-XXXX`: {spec.hypothesis_id} ({spec.category})\n"
        f"- **Date & Probe:** `{date_str}` | `rapid_triage` (`{spec.hypothesis_id}`, verdict=`{verdict.value}`)\n"
        f"- **Tempting Idea:** {spec.description}\n"
        f"- **Exact Kill Mechanism:** {detail}\n"
        f"- **Hard Rule:** Do **not** formalise or extend this hypothesis without breaking the recorded obstruction.\n"
    )


class RapidTriageRunner:
    """Executes declarative `TriageHypothesisSpec` batches through the 3-stage funnel."""

    def __init__(self, config: Optional[RapidTriageConfig] = None) -> None:
        self._cfg = config if config is not None else RapidTriageConfig()

    def _score_one(self, spec: TriageHypothesisSpec) -> TriageScoreRow:
        cfg = self._cfg
        if spec.target_direction == "diagnostic":
            metrics = tuple(map(spec.eval_fn, cfg.scales))
            return TriageScoreRow(
                hypothesis_id=spec.hypothesis_id,
                category=spec.category,
                description=spec.description,
                verdict=TriageVerdict.DIAGNOSTIC_ONLY,
                stage_killed=None,
                foil_gap_max=max(map(lambda m: abs(m.target_val - m.foil_val), metrics)),
                foil_margin_last=0.0,
                null_margin_first=0.0,
                null_margin_last=0.0,
                slope_trend="DIAGNOSTIC",
                positive_control_false_kills=0,
                horizon_metrics=metrics,
                dead_end_skeleton="",
            )

        if not spec.preserves_structure:
            m0 = spec.eval_fn(cfg.scales[0])
            skel = _format_skeleton(
                spec,
                TriageVerdict.KILLED_NORM_COLLAPSE,
                cfg.date_str,
                f"Collapsed norm/phase before exploiting the distinguishing constraint (scale={m0.scale}).",
            )
            return TriageScoreRow(
                hypothesis_id=spec.hypothesis_id,
                category=spec.category,
                description=spec.description,
                verdict=TriageVerdict.KILLED_NORM_COLLAPSE,
                stage_killed=0,
                foil_gap_max=abs(m0.target_val - m0.foil_val),
                foil_margin_last=_oriented_margin(m0.target_val, m0.foil_val, spec.target_direction),
                null_margin_first=0.0,
                null_margin_last=0.0,
                slope_trend="COLLAPSED",
                positive_control_false_kills=0,
                horizon_metrics=(m0,),
                dead_end_skeleton=skel,
            )

        metrics = tuple(map(spec.eval_fn, cfg.scales))
        foil_gaps = tuple(map(lambda m: abs(m.target_val - m.foil_val), metrics))
        foil_gap_max = max(foil_gaps)
        foil_margin_last = _oriented_margin(metrics[-1].target_val, metrics[-1].foil_val, spec.target_direction)
        null_first = _oriented_margin(metrics[0].target_val, metrics[0].null_val, spec.target_direction)
        null_last = _oriented_margin(metrics[-1].target_val, metrics[-1].null_val, spec.target_direction)
        slope = _classify_slope(null_first, null_last)
        false_kills = int(spec.positive_control_fn()) if spec.positive_control_fn is not None else 0

        if foil_gap_max <= cfg.foil_tol:
            verdict, stage = TriageVerdict.KILLED_FOIL, 0
            why = f"Target and adversarial foil agree within tolerance (max_gap={foil_gap_max:.3e})."
        elif cfg.check_foil_reversal and foil_margin_last <= cfg.min_foil_margin:
            verdict, stage = TriageVerdict.KILLED_FOIL, 1
            why = f"Adversarial foil reversed or matched target at largest scale (foil_margin_last={foil_margin_last:.6f})."
        elif null_last <= cfg.null_tol:
            verdict, stage = TriageVerdict.KILLED_NULL, 1
            why = f"Target failed to beat matched null at largest scale (null_margin_last={null_last:.6f})."
        elif cfg.require_non_closing_slope and slope == "CLOSING":
            verdict, stage = TriageVerdict.KILLED_SLOPE, 1
            why = f"Null margin is closing across scales ({null_first:.6f} -> {null_last:.6f})."
        elif false_kills > 0:
            verdict, stage = TriageVerdict.KILLED_FOIL, 1
            why = f"Rejected {false_kills} known positive control instance(s)."
        else:
            verdict, stage, why = TriageVerdict.SURVIVED, None, ""

        skel = _format_skeleton(spec, verdict, cfg.date_str, why) if stage is not None else ""
        return TriageScoreRow(
            hypothesis_id=spec.hypothesis_id,
            category=spec.category,
            description=spec.description,
            verdict=verdict,
            stage_killed=stage,
            foil_gap_max=foil_gap_max,
            foil_margin_last=foil_margin_last,
            null_margin_first=null_first,
            null_margin_last=null_last,
            slope_trend=slope,
            positive_control_false_kills=false_kills,
            horizon_metrics=metrics,
            dead_end_skeleton=skel,
        )

    def run(self, specs: Sequence[TriageHypothesisSpec]) -> RapidTriageReport:
        """Run all matching hypothesis specs through the 3-stage triage funnel."""
        cat = self._cfg.category_filter
        active = (
            tuple(specs)
            if (cat is None or cat == "all")
            else tuple(filter(lambda s: s.category == cat, specs))
        )
        rows = tuple(map(self._score_one, active))
        survived = len(tuple(filter(lambda r: r.verdict == TriageVerdict.SURVIVED, rows)))
        killed_rows = tuple(filter(lambda r: r.stage_killed is not None, rows))
        killed_keys = sorted(set(map(lambda r: r.verdict.value, killed_rows)))
        killed_counts: Dict[str, int] = dict(
            map(lambda k: (k, len(tuple(filter(lambda r: r.verdict.value == k, killed_rows)))), killed_keys)
        )
        exact_viols = sum(
            map(
                lambda r: sum(map(lambda m: int(m.detail.get("exact_viols", 0)), r.horizon_metrics)),
                rows,
            )
        )
        md_batch = "\n".join(filter(None, map(lambda r: r.dead_end_skeleton, rows)))
        return RapidTriageReport(
            category_filter=cat if cat is not None else "all",
            scales=self._cfg.scales,
            total_tested=len(rows),
            survived_count=survived,
            killed_counts=killed_counts,
            exact_viols=exact_viols,
            scoreboard=rows,
            dead_end_markdown_batch=md_batch,
        )


__all__ = [
    "EvalFn",
    "RapidTriageConfig",
    "RapidTriageReport",
    "RapidTriageRunner",
    "TriageHypothesisSpec",
    "TriageMetric",
    "TriageScoreRow",
    "TriageVerdict",
]

# APAF Bioinformatics | rapid_triage.py | Approved | 2026-12-21
