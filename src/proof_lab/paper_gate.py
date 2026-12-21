"""Pre-code Paper-First Kill Filter and reusable intake worksheet generator.

Blocks premature coding or formalisation until a candidate hypothesis clears every
mandatory pen-and-paper gate (foil asymmetry, scaling covariance, norm/averaging
bypass, global non-convex coupling, trivial-offset subtraction, and pre-registered
multi-scale prediction).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, Mapping, Sequence, Tuple

from .core import Verdict


@dataclass(frozen=True)
class PaperGateQuestion:
    """One mandatory pre-code screening gate in a paper-first intake audit."""

    gate_id: str
    title: str
    requirement: str
    instant_kill_trigger: str


DEFAULT_PAPER_GATES: Tuple[PaperGateQuestion, ...] = (
    PaperGateQuestion(
        gate_id="G1_foil_asymmetry",
        title="Non-trivial adversarial foil asymmetry",
        requirement="Explain why the argument provably fails on realistic non-trivial foil systems.",
        instant_kill_trigger="Works equally well on a known counterexample or mimic foil.",
    ),
    PaperGateQuestion(
        gate_id="G2_scaling_covariance",
        title="Scaling / symmetry non-covariance",
        requirement="Prove the invariant is not trivially covariant under rescaling or gauge shifts.",
        instant_kill_trigger="Vanishes or becomes identical after rescaling/normalising by a group action.",
    ),
    PaperGateQuestion(
        gate_id="G3_norm_or_averaging_bypass",
        title="Phase / non-averaging bypass",
        requirement="Avoid taking absolute values, Cauchy-Schwarz, or variance averaging before using the key sign or constraint.",
        instant_kill_trigger="Collapses sign/phase structure or cannot distinguish 0 survivors from 1.",
    ),
    PaperGateQuestion(
        gate_id="G4_global_nonconvex_coupling",
        title="Global non-convex coupling",
        requirement="Couple all interacting steps simultaneously without time-free convex capacity dilution.",
        instant_kill_trigger="Peels steps locally or relies on uncertified floating-point LP/SDP relaxations.",
    ),
    PaperGateQuestion(
        gate_id="G5_trivial_offset_subtraction",
        title="Trivial-offset & null subtraction",
        requirement="Explicitly subtract known algebraic offsets and match random nulls by size/degree/height.",
        instant_kill_trigger="Compares raw uncentred statistics against unmatched random baselines.",
    ),
    PaperGateQuestion(
        gate_id="G6_multiscale_preregistration",
        title="Pre-registered multi-scale falsification target",
        requirement="State the exact monotone margin expected across increasing scales before writing code.",
        instant_kill_trigger="Only predicts separation at one tiny fixed size or special boundary case.",
    ),
)


@dataclass(frozen=True)
class GateAnswer:
    """Author-supplied answer for one `PaperGateQuestion`."""

    gate_id: str
    passed: bool
    rationale: str


@dataclass(frozen=True)
class PaperGateSubmission:
    """Structured pre-code intake submission for one candidate hypothesis."""

    candidate_id: str
    title: str
    source_field: str
    claim_summary: str
    answers: Tuple[GateAnswer, ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PaperGateSubmission:
        """Construct a `PaperGateSubmission` from a decoded JSON mapping."""
        raw_answers = data.get("answers", ())
        ans_tuple = tuple(
            map(
                lambda a: GateAnswer(
                    gate_id=str(a["gate_id"]),
                    passed=bool(a["passed"]),
                    rationale=str(a.get("rationale", "")).strip(),
                ),
                raw_answers,  # type: ignore[arg-type]
            )
        )
        return cls(
            candidate_id=str(data["candidate_id"]),
            title=str(data["title"]),
            source_field=str(data.get("source_field", "")),
            claim_summary=str(data.get("claim_summary", "")),
            answers=ans_tuple,
        )


@dataclass(frozen=True)
class PaperGateReport:
    """Audit decision returned by `PaperGateAuditor.audit`."""

    candidate_id: str
    title: str
    verdict: Verdict
    passed_gates: Tuple[str, ...]
    blocked_gates: Tuple[str, ...]
    missing_rationale_gates: Tuple[str, ...]
    total_gates: int

    def to_dict(self) -> Dict[str, object]:
        """Serialise audit decision into a JSON-compatible dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "title": self.title,
            "verdict": self.verdict.value,
            "passed_gates": list(self.passed_gates),
            "blocked_gates": list(self.blocked_gates),
            "missing_rationale_gates": list(self.missing_rationale_gates),
            "total_gates": self.total_gates,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise audit decision as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class PaperGateAuditor:
    """Evaluates candidate hypotheses against a configurable sequence of pre-code gates."""

    def __init__(self, gates: Sequence[PaperGateQuestion] = DEFAULT_PAPER_GATES) -> None:
        self._gates: Tuple[PaperGateQuestion, ...] = tuple(gates)

    @property
    def gates(self) -> Tuple[PaperGateQuestion, ...]:
        """Return configured pre-code gates."""
        return self._gates

    def audit(self, submission: PaperGateSubmission) -> PaperGateReport:
        """Check that every required gate is answered `passed=True` with a non-empty rationale."""
        by_id: Dict[str, GateAnswer] = dict(map(lambda a: (a.gate_id, a), submission.answers))

        def _classify(q: PaperGateQuestion) -> Tuple[str, str]:
            ans = by_id.get(q.gate_id)
            if ans is None or not ans.passed:
                return (q.gate_id, "blocked")
            if not ans.rationale.strip():
                return (q.gate_id, "no_rationale")
            return (q.gate_id, "passed")

        outcomes = tuple(map(_classify, self._gates))
        passed = tuple(map(lambda p: p[0], filter(lambda p: p[1] == "passed", outcomes)))
        blocked = tuple(map(lambda p: p[0], filter(lambda p: p[1] == "blocked", outcomes)))
        no_rat = tuple(map(lambda p: p[0], filter(lambda p: p[1] == "no_rationale", outcomes)))
        verdict = Verdict.PASSED if (not blocked and not no_rat) else Verdict.BLOCKED_PAPER_GATE
        return PaperGateReport(
            candidate_id=submission.candidate_id,
            title=submission.title,
            verdict=verdict,
            passed_gates=passed,
            blocked_gates=blocked,
            missing_rationale_gates=no_rat,
            total_gates=len(self._gates),
        )

    def render_worksheet_markdown(self, date_str: str = "2026-12-21") -> str:
        """Render a fill-in-the-blank Markdown worksheet for pen-and-paper screening."""
        rows = "\n".join(
            map(
                lambda q: (
                    f"| `{q.gate_id}` | {q.title} | {q.requirement} | {q.instant_kill_trigger} |"
                ),
                self._gates,
            )
        )
        checklist = "\n".join(
            map(
                lambda q: f"- [ ] **`{q.gate_id}` ({q.title}):** [PASS / KILL] -- [exact proof or counterexample]",
                self._gates,
            )
        )
        return (
            f"# Paper-First Pre-Code Intake Worksheet\n\n"
            f"**Date:** `{date_str}`  \n"
            f"**Rule:** Do not write probe or Lean 4 code until every gate below passes on paper.\n\n"
            f"| Gate ID | Title | Requirement | Instant Kill Trigger |\n"
            f"| :--- | :--- | :--- | :--- |\n"
            f"{rows}\n\n"
            f"## Candidate Record\n\n"
            f"- **Candidate ID:** `[CAND-001]`\n"
            f"- **Source / Field:** `[paper, theorem, or conjecture]`\n"
            f"- **Exact Mathematical Claim:** `[2-4 lines]`\n\n"
            f"## Gate Checklist\n\n"
            f"{checklist}\n\n"
            f"## Decision\n\n"
            f"- [ ] `BLOCKED_PAPER_GATE` (stop; log novel obstruction as `DE-XXXX`)\n"
            f"- [ ] `PASSED` (authorise `RapidTriageRunner` probe implementation)\n\n"
            f"<!-- APAF Bioinformatics | PAPER_GATE_WORKSHEET.md | Approved | {date_str} -->\n"
        )


__all__ = [
    "DEFAULT_PAPER_GATES",
    "GateAnswer",
    "PaperGateAuditor",
    "PaperGateQuestion",
    "PaperGateReport",
    "PaperGateSubmission",
]

# APAF Bioinformatics | paper_gate.py | Approved | 2026-12-21
