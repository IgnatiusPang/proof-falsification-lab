"""Worked example 2: non-number-theory graph/network motif falsification with `proof_lab`.

Shows how the exact same `PaperGateAuditor`, `FoilGate`, and `RapidTriageRunner` machinery
screens bioinformatics/network hypotheses against adversarial mimic graphs and degree-matched nulls.
"""

from __future__ import annotations

from dataclasses import dataclass
import json

from proof_lab import (
    FoilCase,
    FoilGate,
    GateAnswer,
    Hypothesis,
    PaperGateAuditor,
    PaperGateSubmission,
    RapidTriageConfig,
    RapidTriageRunner,
    TriageHypothesisSpec,
    TriageMetric,
)


@dataclass(frozen=True)
class MotifSummary:
    """Compact summary of a biological or synthetic network motif."""

    density: float
    clustering: float
    degree_matched_z: float


class RawDensityOnly(Hypothesis[MotifSummary]):
    """Naive hypothesis fooled by dense random decoy graphs."""

    @property
    def name(self) -> str:
        return "raw_density_threshold"

    def forbids(self, item: MotifSummary) -> bool:
        return item.density < 0.25


class DegreeMatchedClustering(Hypothesis[MotifSummary]):
    """Rejects graphs lacking elevated degree-matched clustering."""

    @property
    def name(self) -> str:
        return "degree_matched_clustering_z"

    def forbids(self, item: MotifSummary) -> bool:
        return item.degree_matched_z < 2.0


def main() -> int:
    # 1. Pre-code paper gate (blocks incomplete submissions)
    sub_blocked = PaperGateSubmission(
        candidate_id="BIO-001",
        title="Raw motif density discriminator",
        source_field="network_biology",
        claim_summary="Dense subgraphs identify functional modules.",
        answers=(
            GateAnswer("G1_foil_asymmetry", False, "Dense random ER graphs also pass."),
        ),
    )
    paper_report = PaperGateAuditor().audit(sub_blocked)

    # 2. FoilGate over realistic target modules vs dense random decoys
    cases = (
        FoilCase("real_complex", "target", MotifSummary(0.40, 0.72, 4.5), expected_forbid=False),
        FoilCase("dense_random_decoy", "foil", MotifSummary(0.42, 0.19, 0.3), expected_forbid=True),
        FoilCase("sparse_hub_artifact", "foil", MotifSummary(0.15, 0.05, -0.4), expected_forbid=True),
    )
    gate = FoilGate(cases)
    foil_verdicts = dict(
        map(lambda r: (r.hypothesis_name, r.verdict.value), gate.screen_many((RawDensityOnly(), DegreeMatchedClustering())))
    )

    # 3. Multi-scale triage comparing motif z-score against degree-preserving random null
    spec = TriageHypothesisSpec(
        hypothesis_id="NET-CLUST-Z",
        category="network",
        description="Degree-matched clustering z-score grows with module size",
        preserves_structure=True,
        target_direction="greater",
        eval_fn=lambda n: TriageMetric(
            scale=n,
            target_val=2.0 + 0.15 * n,
            foil_val=0.35,
            null_val=0.05,
            collapsed_val=0.05,
            detail={"exact_viols": 0},
        ),
    )
    triage = RapidTriageRunner(RapidTriageConfig(scales=(10, 20, 40))).run((spec,))

    print(
        json.dumps(
            {
                "paper_gate_verdict": paper_report.verdict.value,
                "blocked_gates": list(paper_report.blocked_gates),
                "foil_verdicts": foil_verdicts,
                "triage_survived": triage.survived_count,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# APAF Bioinformatics | graph_motif_demo.py | Approved | 2026-12-21
