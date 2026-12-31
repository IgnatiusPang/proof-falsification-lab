"""Heesch number domain pack: 6-gate paper intake, adversarial foils, and taxonomy rules.

Encodes the mathematical and verification traps surfaced in late-2026 Heesch number
research (fillable-hole disk-prefix mirages, off-grid Euclidean sliding, non-isohedral
and aperiodic tilers, reflection-dependent tilers, holed pseudo-polyforms, and single-rod
Basic-strip layer-7 deadlocks) without hardcoding domain logic into `proof_lab` core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from ..foil_gate import FoilCase, FoilGate
from ..paper_gate import PaperGateQuestion

HEESCH_PAPER_GATES: Tuple[PaperGateQuestion, ...] = (
    PaperGateQuestion(
        gate_id="H1_fillable_hole_safety",
        title="Relaxed (hole-allowing) vs. disk-prefix corona safety",
        requirement=(
            "Explicitly separate relaxed (hole-allowing) coronas from disk-prefix coronas "
            "and show the classifier does not mislabel a tiling fillable-hole shape as finite."
        ),
        instant_kill_trigger=(
            "Claims non-tiling solely from a hole-free/disk-prefix SAT UNSAT check "
            "(fails on Foil H1, the heesch_number_2 tiling 9-omino)."
        ),
    ),
    PaperGateQuestion(
        gate_id="H2_euclidean_snapping",
        title="Grid-to-Euclidean snapping & full isometry coverage",
        requirement=(
            "Allow all Euclidean isometries including reflections and state the snapping "
            "precondition ruling out off-grid slides or irrational rotations."
        ),
        instant_kill_trigger=(
            "Restricts to translations/rotations only or assumes grid UNSAT implies "
            "Euclidean non-tiling on a shape with sliding straight interfaces (Foil H2/H4)."
        ),
    ),
    PaperGateQuestion(
        gate_id="H3_non_isohedral_nontiling",
        title="Global non-tiling beyond isohedral/periodic exclusion",
        requirement=(
            "Certify non-tiling via full relaxed (K+1)-corona UNSAT (Heesch Extension Theorem) "
            "or a proved global obstruction, not merely isohedral/periodic tiling exclusion."
        ),
        instant_kill_trigger=(
            "Only checks isohedral or small-period tilings (fails on non-isohedral or "
            "aperiodic monotiles such as Hat/Spectre, Foil H3)."
        ),
    ),
    PaperGateQuestion(
        gate_id="H4_epoch_ai_prize_bounds",
        title="Explicit target scope & Epoch AI prize constraints",
        requirement=(
            "State whether the family targets the Epoch AI prize limits (connected, hole-free, "
            "unmarked polyform, <= 200 cells, span_x + span_y <= 29) or general rStation research."
        ),
        instant_kill_trigger=(
            "Emits disconnected, holed, marked, or > 200-cell shapes while claiming Epoch AI "
            "prize eligibility (Foil H5)."
        ),
    ),
    PaperGateQuestion(
        gate_id="H5_beyond_basic_deadlock",
        title="Structural escape beyond single-rod Basic-strip layer-7 deadlock",
        requirement=(
            "Explain the geometric mechanism (multi-track parity counters, curvature frustration, "
            "or polykite motifs) breaking the shared 2-cell / 4-copy layer-7 bottleneck."
        ),
        instant_kill_trigger=(
            "Performs blind random polyform trawling or single-cell boundary CEGIS on a "
            "single-rod Basic strip already saturated in heesch_number_4 / DE-0002."
        ),
    ),
    PaperGateQuestion(
        gate_id="H6_multiscale_benchmark_repro",
        title="Pre-registered benchmark reproduction before H >= 7 search",
        requirement=(
            "Pre-register exact verification on benchmark controls (H = 0..6 and Foils H1..H5) "
            "and cross-check witnesses independently before running large H >= 7 sweeps."
        ),
        instant_kill_trigger=(
            "Launches uncalibrated search without verifying exact benchmark parity and "
            "fail-closed witness replay."
        ),
    ),
)

HEESCH_FAMILY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Fillable-Hole & Disk-Prefix Mirages", ("hole", "disk-prefix", "fillable", "simply connected", "h1")),
    ("Off-Grid Sliding & Snapping Failures", ("snap", "sliding", "off-grid", "irrational", "reflection", "h2")),
    ("Non-Isohedral & Aperiodic Tilers", ("isohedral", "aperiodic", "hat", "spectre", "periodic", "tiler", "h3")),
    ("Basic-Strip & Polydrafter Deadlocks", ("basic", "strip", "rod", "polydrafter", "cegis", "2-dead", "end-cap")),
    ("SAT Encoding & Symmetry Blow-Up", ("sat", "cnf", "lrat", "drat", "dlx", "symmetry", "blow-up")),
    ("Epoch AI Bounds & Topology", ("200", "span", "disconnected", "marked", "epoch", "bounds")),
)


@dataclass(frozen=True)
class HeeschTileSpec:
    """Immutable specification of a polyform or plane tile used in foil screening."""

    name: str
    grid: str
    cells: Tuple[Tuple[int, ...], ...]
    expected_heesch: Optional[int]
    tiles_plane: bool
    snaps_to_grid: bool = True
    requires_reflection_to_tile: bool = False
    has_fillable_hole_trap: bool = False
    is_marked: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, object]:
        """Serialise tile spec to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "grid": self.grid,
            "cells": list(map(list, self.cells)),
            "expected_heesch": self.expected_heesch,
            "tiles_plane": self.tiles_plane,
            "snaps_to_grid": self.snaps_to_grid,
            "requires_reflection_to_tile": self.requires_reflection_to_tile,
            "has_fillable_hole_trap": self.has_fillable_hole_trap,
            "is_marked": self.is_marked,
            "description": self.description,
        }


@dataclass(frozen=True)
class HeeschPlacement:
    """Single lattice-isometric tile placement inside a corona witness patch."""

    layer: int
    orient: int
    tx: int
    ty: int

    def to_dict(self) -> Dict[str, int]:
        """Serialise placement to a JSON-compatible dictionary."""
        return {
            "layer": self.layer,
            "orient": self.orient,
            "tx": self.tx,
            "ty": self.ty,
        }


@dataclass(frozen=True)
class HeeschPatchWitness:
    """Structured corona witness patch paired with optional non-tiling proof metadata."""

    tile: HeeschTileSpec
    placements: Tuple[HeeschPlacement, ...]
    mode: str = "relaxed"
    claimed_coronas: int = 0
    nontiling_proof_sha256: Optional[str] = None
    nontiling_mode: str = "unverified"


# Canonical benchmark and adversarial foil fixtures (Foil H1..H5 + positive non-tilers).
DEFAULT_HEESCH_FOILS: Tuple[FoilCase[HeeschTileSpec], ...] = (
    FoilCase(
        name="Foil_H1_fillable_hole_9omino_tiler",
        family="fillable_hole_mirage",
        item=HeeschTileSpec(
            name="fillable_hole_9omino_tiler",
            grid="square",
            cells=(
                (0, 0), (1, 0), (2, 0), (3, 0),
                (0, 1), (3, 1),
                (0, 2), (1, 2), (3, 2),
            ),
            expected_heesch=None,
            tiles_plane=True,
            snaps_to_grid=True,
            has_fillable_hole_trap=True,
            description=(
                "C-hook 9-omino tiling fixture modelling the heesch_number_2 fillable-hole "
                "trap: tiles the plane (H = inf) via temporary enclosed voids filled later."
            ),
        ),
        expected_forbid=True,
        is_primitive=True,
        description="A valid non-tiler classifier MUST reject this tiling shape despite disk-prefix gaps.",
    ),
    FoilCase(
        name="Foil_H2_offgrid_sliding_domino",
        family="offgrid_sliding",
        item=HeeschTileSpec(
            name="offgrid_sliding_domino",
            grid="square",
            cells=((0, 0), (1, 0)),
            expected_heesch=None,
            tiles_plane=True,
            snaps_to_grid=False,
            description=(
                "2x1 domino admits continuous horizontal sliding along parallel rows; "
                "fails strict Euclidean snapping and tiles the plane."
            ),
        ),
        expected_forbid=True,
        is_primitive=True,
        description="Tests detection of continuous off-grid sliding degrees of freedom and tilers.",
    ),
    FoilCase(
        name="Foil_H3_aperiodic_hat_polykite",
        family="non_isohedral_tiler",
        item=HeeschTileSpec(
            name="aperiodic_hat_polykite",
            grid="kite",
            cells=(
                (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3),
                (1, 0, 3), (1, 0, 4), (0, -1, 1), (0, -1, 2),
            ),
            expected_heesch=None,
            tiles_plane=True,
            snaps_to_grid=True,
            requires_reflection_to_tile=True,
            description=(
                "Smith-Myers-Kaplan-Goodman-Strauss Hat 8-kite aperiodic monotile: "
                "has zero periodic/isohedral tilings yet tiles the entire plane (H = inf)."
            ),
        ),
        expected_forbid=True,
        is_primitive=True,
        description="Kills isohedral-only or periodic-only non-tiling classifiers.",
    ),
    FoilCase(
        name="Foil_H4_reflection_dependent_heptomino_tiler",
        family="reflection_tiler",
        item=HeeschTileSpec(
            name="chiral_reflection_tiler",
            grid="square",
            cells=((0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (1, -1)),
            expected_heesch=None,
            tiles_plane=True,
            snaps_to_grid=True,
            requires_reflection_to_tile=True,
            description=(
                "Chiral polyomino whose plane tiling relies on reflected copies; "
                "kills rotation-only surround engines."
            ),
        ),
        expected_forbid=True,
        is_primitive=True,
        description="Verifies reflections are enabled in Euclidean isometry checks.",
    ),
    FoilCase(
        name="Foil_H5_holed_8omino_ring",
        family="invalid_topology",
        item=HeeschTileSpec(
            name="holed_8omino_ring",
            grid="square",
            cells=(
                (0, 0), (1, 0), (2, 0),
                (0, 1), (2, 1),
                (0, 2), (1, 2), (2, 2),
            ),
            expected_heesch=0,
            tiles_plane=False,
            snaps_to_grid=True,
            description="3x3 ring missing (1,1): violates Epoch AI hole-free polyform requirement.",
        ),
        expected_forbid=True,
        is_primitive=True,
        description="Verifies topological hole rejection for Epoch AI prize eligibility.",
    ),
    FoilCase(
        name="Ctrl_H1_unmarked_7omino_nontiler",
        family="positive_control_nontiler",
        item=HeeschTileSpec(
            name="kaplan_h1_7omino",
            grid="square",
            cells=((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2), (0, -1)),
            expected_heesch=1,
            tiles_plane=False,
            snaps_to_grid=True,
            description="Connected, hole-free unmarked non-tiling 7-omino positive control (H = 1).",
        ),
        expected_forbid=False,
        is_primitive=True,
        description="Genuine connected hole-free non-tiler MUST NOT be falsely forbidden.",
    ),
    FoilCase(
        name="Ctrl_H2_unmarked_polyhex_nontiler",
        family="positive_control_nontiler",
        item=HeeschTileSpec(
            name="classic_h1_polyhex",
            grid="hex",
            cells=((0, 0), (1, 0), (2, 0), (0, 1), (2, -1), (1, -1)),
            expected_heesch=1,
            tiles_plane=False,
            snaps_to_grid=True,
            description="Connected, hole-free unmarked hex non-tiler positive control.",
        ),
        expected_forbid=False,
        is_primitive=False,
        description="Non-square positive control verifying hex-lattice support.",
    ),
)


def build_heesch_foil_gate(
    extra_cases: Sequence[FoilCase[HeeschTileSpec]] = (),
) -> FoilGate[HeeschTileSpec]:
    """Construct a `FoilGate[HeeschTileSpec]` preloaded with Foils H1..H5 and controls."""
    return FoilGate(DEFAULT_HEESCH_FOILS + tuple(extra_cases))


__all__ = [
    "DEFAULT_HEESCH_FOILS",
    "HEESCH_FAMILY_RULES",
    "HEESCH_PAPER_GATES",
    "HeeschPatchWitness",
    "HeeschPlacement",
    "HeeschTileSpec",
    "build_heesch_foil_gate",
]

# APAF Bioinformatics | domains/heesch.py | Approved | 2026-12-31
