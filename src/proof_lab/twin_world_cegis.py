"""Domain-agnostic Twin-World CEGIS Symbolic Invariant Sandbox (`twin_world_cegis`).

Screens candidate mathematical invariants against scale-matched adversarial mimic
twins, positive champion controls, and rescaled gauge copies so only genuine
non-covariant, foil-separating invariants can promote to `ProofMorphism` candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable, Dict, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class TwinInstance:
    """One labelled object inside a twin-world calibration or discovery sandbox.

    `role` must be one of `"target"`, `"adversarial_twin"`, `"champion_control"`,
    or `"rescaled_gauge"`.
    """

    instance_id: str
    scale: int
    role: str
    payload: Mapping[str, object]
    gauge_partner_id: str = ""
    description: str = ""


@dataclass(frozen=True)
class CandidateInvariant:
    """One declarative candidate invariant screened by `TwinWorldSandbox`."""

    invariant_id: str
    title: str
    family_tag: str
    handle_tags: Tuple[str, ...]
    eval_score: Callable[[TwinInstance], float]
    threshold: float = 0.5
    target_above_threshold: bool = True
    uses_raw_constant_cheat: bool = False
    uses_height_cutoff_cheat: bool = False


@dataclass(frozen=True)
class TwinScreeningVerdict:
    """Full audit verdict for one `CandidateInvariant` across a `TwinWorldSandbox`."""

    invariant_id: str
    title: str
    family_tag: str
    handle_tags: Tuple[str, ...]
    status: str
    killed_reason: str
    target_scores: Dict[str, float]
    twin_scores: Dict[str, float]
    champion_false_kills: int
    gauge_cheat_detected: bool
    min_separation_margin: float
    largest_scale_margin: float
    promoted_morphism_ready: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise screening verdict to a JSON-compatible dictionary."""
        return {
            "invariant_id": self.invariant_id,
            "title": self.title,
            "family_tag": self.family_tag,
            "handle_tags": list(self.handle_tags),
            "status": self.status,
            "killed_reason": self.killed_reason,
            "target_scores": dict(self.target_scores),
            "twin_scores": dict(self.twin_scores),
            "champion_false_kills": self.champion_false_kills,
            "gauge_cheat_detected": self.gauge_cheat_detected,
            "min_separation_margin": round(self.min_separation_margin, 6),
            "largest_scale_margin": round(self.largest_scale_margin, 6),
            "promoted_morphism_ready": self.promoted_morphism_ready,
        }


@dataclass(frozen=True)
class TwinBatchReport:
    """Aggregate report returned by `TwinWorldSandbox.screen_batch`."""

    domain: str
    sandbox_name: str
    total_screened: int
    survived_count: int
    killed_count: int
    verdicts: Tuple[TwinScreeningVerdict, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise batch report into a JSON-compatible dictionary."""
        return {
            "domain": self.domain,
            "sandbox_name": self.sandbox_name,
            "collatz_conjecture_closed": False,
            "total_screened": self.total_screened,
            "survived_count": self.survived_count,
            "killed_count": self.killed_count,
            "verdicts": list(map(lambda v: v.to_dict(), self.verdicts)),
        }

    def to_json(self, indent: int = 2) -> str:
        """Render batch report as indented JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class TwinWorldSandbox:
    """Screens candidate invariants across targets, adversarial twins, champions, and gauges."""

    def __init__(
        self,
        domain: str,
        sandbox_name: str,
        instances: Sequence[TwinInstance],
        margin_tol: float = 1e-9,
    ) -> None:
        self._domain = domain
        self._name = sandbox_name
        self._instances: Tuple[TwinInstance, ...] = tuple(instances)
        self._margin_tol = margin_tol

    @property
    def domain(self) -> str:
        """Return problem domain identifier."""
        return self._domain

    @property
    def instances(self) -> Tuple[TwinInstance, ...]:
        """Return all registered `TwinInstance` fixtures."""
        return self._instances

    def screen_candidate(self, cand: CandidateInvariant) -> TwinScreeningVerdict:
        """Screen one `CandidateInvariant` with gauge, champion, and multi-scale twin guards."""
        by_id: Dict[str, TwinInstance] = dict(map(lambda inst: (inst.instance_id, inst), self._instances))
        score_map: Dict[str, float] = dict(
            map(lambda inst: (inst.instance_id, float(cand.eval_score(inst))), self._instances)
        )

        targets = tuple(filter(lambda i: i.role == "target", self._instances))
        twins = tuple(filter(lambda i: i.role == "adversarial_twin", self._instances))
        champs = tuple(filter(lambda i: i.role == "champion_control", self._instances))
        gauges = tuple(filter(lambda i: i.role == "rescaled_gauge", self._instances))

        t_scores = dict(map(lambda i: (i.instance_id, round(score_map[i.instance_id], 6)), targets))
        w_scores = dict(map(lambda i: (i.instance_id, round(score_map[i.instance_id], 6)), twins))

        def _is_flagged(val: float) -> bool:
            return (val >= cand.threshold) if cand.target_above_threshold else (val <= cand.threshold)

        # 1. Explicit + runtime rescaled-gauge cheat check (G2 non-covariance)
        def _gauge_broken(g: TwinInstance) -> bool:
            partner = by_id.get(g.gauge_partner_id)
            if partner is None:
                return False
            return _is_flagged(score_map[g.instance_id]) != _is_flagged(score_map[partner.instance_id])

        runtime_gauge_fail = any(map(_gauge_broken, gauges))
        gauge_cheat = cand.uses_raw_constant_cheat or cand.uses_height_cutoff_cheat or runtime_gauge_fail

        # 2. Positive champion controls must NEVER be falsely flagged as target violations
        champ_kills = len(tuple(filter(lambda c: _is_flagged(score_map[c.instance_id]), champs)))

        # 3. Target vs. adversarial twin separation across all scales and at top scale
        t_vals = tuple(map(lambda i: score_map[i.instance_id], targets))
        w_vals = tuple(map(lambda i: score_map[i.instance_id], twins))
        if t_vals and w_vals:
            min_margin = (
                (min(t_vals) - max(w_vals))
                if cand.target_above_threshold
                else (min(w_vals) - max(t_vals))
            )
            max_t_scale = max(map(lambda i: i.scale, targets))
            max_w_scale = max(map(lambda i: i.scale, twins))
            top_t = tuple(map(lambda i: score_map[i.instance_id], filter(lambda i: i.scale == max_t_scale, targets)))
            top_w = tuple(map(lambda i: score_map[i.instance_id], filter(lambda i: i.scale == max_w_scale, twins)))
            top_margin = (
                (min(top_t) - max(top_w))
                if cand.target_above_threshold
                else (min(top_w) - max(top_t))
            )
        else:
            min_margin = 0.0
            top_margin = 0.0

        targets_ok = all(map(lambda v: _is_flagged(v), t_vals))
        twins_clean = all(map(lambda v: not _is_flagged(v), w_vals))

        if gauge_cheat:
            status = "KILLED_GAUGE_CHEAT"
            reason = "Failed G2 odd-c/gauge covariance guard or used forbidden raw constant/height cutoff."
        elif champ_kills > 0:
            status = "KILLED_CHAMPION_FALSE_POSITIVE"
            reason = f"Falsely flagged {champ_kills} genuine champion control(s)."
        elif (not targets_ok) or (not twins_clean) or (min_margin <= self._margin_tol) or (top_margin <= self._margin_tol):
            status = "KILLED_BY_TWIN"
            reason = (
                f"Failed to separate target from adversarial twin(s) "
                f"(min_margin={min_margin:.6f}, top_scale_margin={top_margin:.6f})."
            )
        else:
            status = "SURVIVED_PROMOTE_CANDIDATE"
            reason = "Cleared gauge, champion, and multi-scale adversarial twin checks."

        return TwinScreeningVerdict(
            invariant_id=cand.invariant_id,
            title=cand.title,
            family_tag=cand.family_tag,
            handle_tags=cand.handle_tags,
            status=status,
            killed_reason=reason,
            target_scores=t_scores,
            twin_scores=w_scores,
            champion_false_kills=champ_kills,
            gauge_cheat_detected=gauge_cheat,
            min_separation_margin=min_margin,
            largest_scale_margin=top_margin,
            promoted_morphism_ready=(status == "SURVIVED_PROMOTE_CANDIDATE"),
        )

    def screen_batch(self, candidates: Sequence[CandidateInvariant]) -> TwinBatchReport:
        """Screen a sequence of candidate invariants and summarise outcomes."""
        verdicts = tuple(map(self.screen_candidate, candidates))
        survived = len(tuple(filter(lambda v: v.promoted_morphism_ready, verdicts)))
        return TwinBatchReport(
            domain=self._domain,
            sandbox_name=self._name,
            total_screened=len(verdicts),
            survived_count=survived,
            killed_count=len(verdicts) - survived,
            verdicts=verdicts,
        )


__all__ = [
    "CandidateInvariant",
    "TwinBatchReport",
    "TwinInstance",
    "TwinScreeningVerdict",
    "TwinWorldSandbox",
]

# APAF Bioinformatics | twin_world_cegis.py | Approved | 2027-01-01
