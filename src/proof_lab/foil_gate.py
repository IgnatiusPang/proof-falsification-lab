"""Generic adversarial foil screening gate (`FoilGate[T]`).

Tests whether a candidate obstruction or classifier correctly separates target
objects from adversarial mimic foils (sign flips, rescaled copies, local ghosts,
or synthetic counterexamples) while tracking primitive vs scaled cases separately.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from typing import Dict, Generic, Sequence, Tuple, TypeVar

from .core import Verdict

T = TypeVar("T")


class Hypothesis(ABC, Generic[T]):
    """Abstract candidate obstruction or discriminator screened by `FoilGate`."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this candidate hypothesis."""

    @abstractmethod
    def forbids(self, item: T) -> bool:
        """Return `True` iff this hypothesis claims `item` is forbidden or rejected."""

    def rationale(self) -> str:
        """Optional plain-text explanation of the hypothesis mechanism."""
        return ""


@dataclass(frozen=True)
class FoilCase(Generic[T]):
    """One labelled test case inside a `FoilGate` adversarial benchmark suite."""

    name: str
    family: str
    item: T
    expected_forbid: bool
    is_primitive: bool = True
    description: str = ""


@dataclass(frozen=True)
class FoilCaseResult:
    """Outcome of evaluating one `Hypothesis` on one `FoilCase`."""

    case_name: str
    family: str
    is_primitive: bool
    expected_forbid: bool
    forbids: bool
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise case outcome to a JSON-compatible dictionary."""
        return {
            "case_name": self.case_name,
            "family": self.family,
            "is_primitive": self.is_primitive,
            "expected_forbid": self.expected_forbid,
            "forbids": self.forbids,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class FoilReport:
    """Aggregate adversarial screening report separating primitive vs scaled cases."""

    hypothesis_name: str
    verdict: Verdict
    case_results: Tuple[FoilCaseResult, ...]
    primitive_summary: Dict[str, int]
    scaled_summary: Dict[str, int]
    killed_by: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise full report into a JSON-compatible dictionary."""
        return {
            "hypothesis_name": self.hypothesis_name,
            "verdict": self.verdict.value,
            "primitive_summary": dict(self.primitive_summary),
            "scaled_summary": dict(self.scaled_summary),
            "killed_by": list(self.killed_by),
            "case_results": list(map(lambda r: r.to_dict(), self.case_results)),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise full report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _count_summary(results: Sequence[FoilCaseResult]) -> Dict[str, int]:
    total = len(results)
    passed = len(tuple(filter(lambda r: r.passed, results)))
    return {"total": total, "passed": passed, "failed": total - passed}


class FoilGate(Generic[T]):
    """Screens hypotheses against a fixed suite of primitive and scaled `FoilCase` objects."""

    def __init__(self, cases: Sequence[FoilCase[T]]) -> None:
        self._cases: Tuple[FoilCase[T], ...] = tuple(cases)

    @property
    def cases(self) -> Tuple[FoilCase[T], ...]:
        """Return configured foil cases."""
        return self._cases

    def screen(self, hypothesis: Hypothesis[T]) -> FoilReport:
        """Evaluate `hypothesis` across every configured `FoilCase`."""
        def _eval(case: FoilCase[T]) -> FoilCaseResult:
            got = bool(hypothesis.forbids(case.item))
            return FoilCaseResult(
                case_name=case.name,
                family=case.family,
                is_primitive=case.is_primitive,
                expected_forbid=case.expected_forbid,
                forbids=got,
                passed=(got == case.expected_forbid),
            )

        results = tuple(map(_eval, self._cases))
        prim = tuple(filter(lambda r: r.is_primitive, results))
        scaled = tuple(filter(lambda r: not r.is_primitive, results))
        killed_by = tuple(map(lambda r: r.case_name, filter(lambda r: not r.passed, results)))
        verdict = Verdict.PASSED if not killed_by else Verdict.FALSIFIED
        return FoilReport(
            hypothesis_name=hypothesis.name,
            verdict=verdict,
            case_results=results,
            primitive_summary=_count_summary(prim),
            scaled_summary=_count_summary(scaled),
            killed_by=killed_by,
        )

    def screen_many(self, hypotheses: Sequence[Hypothesis[T]]) -> Tuple[FoilReport, ...]:
        """Evaluate multiple hypotheses against the same suite in order."""
        return tuple(map(self.screen, hypotheses))


__all__ = [
    "FoilCase",
    "FoilCaseResult",
    "FoilGate",
    "FoilReport",
    "Hypothesis",
]

# APAF Bioinformatics | foil_gate.py | Approved | 2026-12-21
