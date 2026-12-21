"""Core domain-agnostic abstractions, immutable contracts, and registry for `proof_lab`.

Provides the zero-cycle OOP root hierarchy (`BaseDomainAnalyzer`, `BaseProbe`,
`BaseSymbolicEngine`), standardised result envelopes (`Verdict`, `ProbeResult`),
declarative experiment registration (`ExperimentRecord`, `ExperimentRegistry`), and
pure loop-free helpers (`mean_float`, `sample_seeded`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import json
import random
from typing import Callable, Dict, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


class Verdict(Enum):
    """Standardised verdict across probes, foil gates, and exact dual auditors."""

    PASSED = "PASSED"
    FALSIFIED = "FALSIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"
    DIAGNOSTIC_ONLY = "DIAGNOSTIC_ONLY"
    BLOCKED_PAPER_GATE = "BLOCKED_PAPER_GATE"


@dataclass(frozen=True)
class ProbeResult:
    """Typed, presentation-free output returned by every `BaseProbe`."""

    probe_name: str
    verdict: Verdict
    evidence_mode: str
    seed: Optional[int]
    metrics: Dict[str, object]
    witnesses: Tuple[Dict[str, object], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        """Serialise result into a JSON-compatible dictionary."""
        return {
            "probe_name": self.probe_name,
            "verdict": self.verdict.value,
            "evidence_mode": self.evidence_mode,
            "seed": self.seed,
            "metrics": dict(self.metrics),
            "witnesses": list(self.witnesses),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise result as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_dead_end_skeleton(self, de_id: str = "DE-XXXX", date_str: str = "2026-12-21") -> str:
        """Format a structured Markdown entry ready for a `DEAD_ENDS_CATALOGUE.md` file."""
        witness_preview = json.dumps(self.witnesses[:2]) if self.witnesses else "{}"
        metrics_preview = json.dumps(self.metrics)
        return (
            f"### `{de_id}`: <Concise Title for {self.probe_name}>\n"
            f"- **Date & Probe:** `{date_str}` | `{self.probe_name}` (mode=`{self.evidence_mode}`, "
            f"verdict=`{self.verdict.value}`, seed=`{self.seed}`)\n"
            f"- **Tempting Idea:** <State the falsified universal hypothesis>\n"
            f"- **Exact Counterexample / Kill Mechanism:** Metrics `{metrics_preview}`; "
            f"witnesses `{witness_preview}`.\n"
            f"- **Hard Rule:** Do **not** formalise or re-probe this obstruction class "
            f"until a new mechanism breaks the recorded counterexample.\n"
        )


class BaseDomainAnalyzer(ABC):
    """Root abstract base class shared by all domain analysers and facades."""

    @property
    @abstractmethod
    def domain_name(self) -> str:
        """Canonical identifier for this mathematical or scientific domain analyser."""

    def summarize(self) -> Dict[str, object]:
        """Return a minimal structured identity summary for this analyser."""
        return {"domain": self.domain_name, "analyzer": type(self).__name__}


class BaseProbe(ABC):
    """Abstract base class for modular computational or symbolic falsification probes."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique probe identifier."""

    @abstractmethod
    def run(self, config: object | None = None) -> ProbeResult:
        """Execute the probe and return a structured `ProbeResult`."""


class BaseSymbolicEngine(ABC):
    """Abstract base class for surgical exact-algebra / symbolic engines."""

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Canonical identifier for this symbolic engine."""

    @abstractmethod
    def analyse(self, scale: int) -> object:
        """Run exact symbolic analysis at small depth/size `scale`."""


@dataclass(frozen=True)
class ExperimentRecord:
    """Declarative metadata record registering one experiment batch or research round."""

    experiment_id: str
    batch_name: str
    module_name: str
    analyzer_cls: str
    triage_specs_fn: Optional[Callable[[], Sequence[object]]] = None
    symbolic_mode: Optional[str] = None
    symbolic_engine_cls: Optional[str] = None
    de_id: Optional[str] = None
    category: str = "general"
    summary: str = ""


class ExperimentRegistry:
    """Immutable declarative registry mapping batch names and symbolic modes to experiments."""

    def __init__(self, records: Sequence[ExperimentRecord] = ()) -> None:
        self._records: Tuple[ExperimentRecord, ...] = tuple(records)

    @property
    def records(self) -> Tuple[ExperimentRecord, ...]:
        """Return all registered experiment records in declaration order."""
        return self._records

    def register(self, record: ExperimentRecord) -> ExperimentRegistry:
        """Return a new `ExperimentRegistry` with `record` appended (rejects duplicate IDs)."""
        existing = frozenset(map(lambda r: r.experiment_id, self._records))
        if record.experiment_id in existing:
            raise ValueError(f"Duplicate experiment_id: {record.experiment_id}")
        return ExperimentRegistry(self._records + (record,))

    def by_batch(self, batch_name: str) -> Optional[ExperimentRecord]:
        """Look up an experiment record by its `batch_name`."""
        return next(filter(lambda r: r.batch_name == batch_name, self._records), None)

    def by_symbolic_mode(self, mode: str) -> Optional[ExperimentRecord]:
        """Look up an experiment record by its `symbolic_mode`."""
        return next(filter(lambda r: r.symbolic_mode == mode, self._records), None)

    def batch_names(self) -> Tuple[str, ...]:
        """Return all registered batch names."""
        return tuple(map(lambda r: r.batch_name, self._records))

    def symbolic_modes(self) -> Tuple[str, ...]:
        """Return all non-null registered symbolic modes."""
        return tuple(
            map(
                lambda r: str(r.symbolic_mode),
                filter(lambda r: r.symbolic_mode is not None, self._records),
            )
        )


def mean_float(vals: Sequence[float]) -> float:
    """Return arithmetic mean of `vals`, or `0.0` when empty."""
    return (sum(vals) / float(len(vals))) if vals else 0.0


def sample_seeded(
    items: Sequence[T],
    max_sample: int,
    rng: Optional[random.Random] = None,
    seed: int = 42,
    preserve_order: bool = False,
) -> Tuple[T, ...]:
    """Deterministically subsample up to `max_sample` items without imperative loops."""
    if len(items) <= max_sample:
        return tuple(items)
    eff_rng = rng if rng is not None else random.Random(seed)
    if preserve_order:
        idxs = sorted(eff_rng.sample(range(len(items)), max_sample))
        return tuple(map(lambda i: items[i], idxs))
    return tuple(eff_rng.sample(list(items), max_sample))


__all__ = [
    "BaseDomainAnalyzer",
    "BaseProbe",
    "BaseSymbolicEngine",
    "ExperimentRecord",
    "ExperimentRegistry",
    "ProbeResult",
    "Verdict",
    "mean_float",
    "sample_seeded",
]

# APAF Bioinformatics | core.py | Approved | 2026-12-21
