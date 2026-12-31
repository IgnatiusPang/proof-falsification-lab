"""Worked Heesch number falsification demo using `proof_lab.domains.heesch`."""

from __future__ import annotations

import json

from proof_lab import (
    HEESCH_PAPER_GATES,
    HeeschPatchWitness,
    HeeschPlacement,
    HeeschTileSpec,
    Hypothesis,
    PaperGateAuditor,
    build_heesch_foil_gate,
    check_epoch_ai_bounds,
    verify_heesch_witness,
)


class _StrictNonTilerFilter(Hypothesis[HeeschTileSpec]):
    @property
    def name(self) -> str:
        return "strict_snapping_nontiler_filter"

    def forbids(self, item: HeeschTileSpec) -> bool:
        ok_bounds, _ = check_epoch_ai_bounds(item)
        return item.tiles_plane or (not item.snaps_to_grid) or (not ok_bounds)


def main() -> int:
    gate = build_heesch_foil_gate()
    foil_report = gate.screen(_StrictNonTilerFilter())
    monomino = HeeschTileSpec("unit_square", "square", ((0, 0),), None, True)
    surround = (HeeschPlacement(0, 0, 0, 0),) + tuple(
        map(
            lambda d: HeeschPlacement(1, 0, d[0], d[1]),
            ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)),
        )
    )
    witness_report = verify_heesch_witness(HeeschPatchWitness(monomino, surround, claimed_coronas=1))
    summary = {
        "heesch_paper_gates": len(HEESCH_PAPER_GATES),
        "foil_verdict": foil_report.verdict.value,
        "foil_killed_by": list(foil_report.killed_by),
        "witness_passed": witness_report.passed,
        "verified_coronas": witness_report.verified_coronas,
        "worksheet_has_H1": "H1_fillable_hole_safety" in PaperGateAuditor(HEESCH_PAPER_GATES).render_worksheet_markdown(),
    }
    print(json.dumps(summary, indent=2))
    return 0 if (foil_report.verdict.value == "PASSED" and witness_report.passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())

# APAF Bioinformatics | heesch_demo.py | Approved | 2026-12-31
