"""Fail-closed, zero-loop, stdlib-only Heesch polyform & corona patch verifier.

Supports exact grid symmetries (including reflections) across `square` (D_4),
`hex` (axial D_6), `tri` (D_6), `kite` ([3.4.6.4] D_6), and `drafter` ([4.6.12] D_6)
lattices, checking connectivity, hole-freeness, Epoch AI prize bounds (<= 200 cells,
span_x + span_y <= 29), zero overlap, layer-by-layer contact, and full surround.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
import json
from typing import Dict, FrozenSet, Sequence, Tuple

from .heesch import HeeschPatchWitness, HeeschPlacement, HeeschTileSpec

Cell = Tuple[int, ...]

_SQ_EDGE_DIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_SQ_SURROUND_DIRS: Tuple[Tuple[int, int], ...] = (
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
)
_HEX_DIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
_TRI_TOUCH_UP: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 1), (-1, 0, 1), (0, -1, 1),
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, -1, 0), (-1, 1, 0),
    (-1, -1, 1), (1, -1, 1), (-1, 1, 1),
)
_TRI_TOUCH_DOWN: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0),
    (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, -1, 1), (-1, 1, 1),
    (1, 1, 0), (1, -1, 0), (-1, 1, 0),
)


@dataclass(frozen=True)
class HeeschVerificationReport:
    """Structured fail-closed verification output for a Heesch tile and patch witness."""

    tile_name: str
    grid: str
    cell_count: int
    span_x: int
    span_y: int
    is_connected: bool
    is_hole_free: bool
    epoch_ai_eligible: bool
    verified_coronas: int
    mode: str
    has_nontiling_cert: bool
    passed: bool
    errors: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise verification report into a JSON-compatible dictionary."""
        return {
            "tile_name": self.tile_name,
            "grid": self.grid,
            "cell_count": self.cell_count,
            "span_x": self.span_x,
            "span_y": self.span_y,
            "is_connected": self.is_connected,
            "is_hole_free": self.is_hole_free,
            "epoch_ai_eligible": self.epoch_ai_eligible,
            "verified_coronas": self.verified_coronas,
            "mode": self.mode,
            "has_nontiling_cert": self.has_nontiling_cert,
            "passed": self.passed,
            "errors": list(self.errors),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise verification report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _edge_neighbours(grid: str, cell: Cell) -> Tuple[Cell, ...]:
    if grid == "square":
        x, y = cell[0], cell[1]
        return tuple(map(lambda d: (x + d[0], y + d[1]), _SQ_EDGE_DIRS))
    if grid == "hex":
        q, r = cell[0], cell[1]
        return tuple(map(lambda d: (q + d[0], r + d[1]), _HEX_DIRS))
    if grid == "tri":
        x, y, p = cell[0], cell[1], cell[2]
        if p == 0:
            return ((x, y, 1), (x - 1, y, 1), (x, y - 1, 1))
        return ((x, y, 0), (x + 1, y, 0), (x, y + 1, 0))
    if grid == "kite":
        q, r, k = cell[0], cell[1], cell[2]
        dq0, dr0 = _HEX_DIRS[k % 6]
        dq1, dr1 = _HEX_DIRS[(k + 1) % 6]
        return (
            (q, r, (k + 1) % 6),
            (q, r, (k + 5) % 6),
            (q + dq0, r + dr0, (k + 2) % 6),
            (q + dq1, r + dr1, (k + 4) % 6),
        )
    if grid == "drafter":
        q, r, d = cell[0], cell[1], cell[2]
        k = d // 2
        if d % 2 == 0:
            dq, dr = _HEX_DIRS[k % 6]
            return (
                (q, r, (d + 11) % 12),
                (q, r, (d + 1) % 12),
                (q + dq, r + dr, (d + 5) % 12),
            )
        dq, dr = _HEX_DIRS[(k + 1) % 6]
        return (
            (q, r, (d + 11) % 12),
            (q, r, (d + 1) % 12),
            (q + dq, r + dr, (d + 7) % 12),
        )
    raise ValueError(f"Unsupported grid: {grid}")


def _contact_neighbours(grid: str, cell: Cell) -> Tuple[Cell, ...]:
    if grid == "square":
        x, y = cell[0], cell[1]
        return tuple(map(lambda d: (x + d[0], y + d[1]), _SQ_SURROUND_DIRS))
    if grid == "hex":
        return _edge_neighbours("hex", cell)
    if grid == "tri":
        x, y, p = cell[0], cell[1], cell[2]
        dirs = _TRI_TOUCH_UP if p == 0 else _TRI_TOUCH_DOWN
        return tuple(map(lambda d: (x + d[0], y + d[1], d[2]), dirs))
    if grid == "kite":
        q, r, k = cell[0], cell[1], cell[2]
        dq0, dr0 = _HEX_DIRS[k % 6]
        dq1, dr1 = _HEX_DIRS[(k + 1) % 6]
        same_hex = tuple(map(lambda j: (q, r, j), filter(lambda j: j != k, range(6))))
        return same_hex + (
            (q + dq0, r + dr0, (k + 2) % 6),
            (q + dq0, r + dr0, (k + 3) % 6),
            (q + dq1, r + dr1, (k + 3) % 6),
            (q + dq1, r + dr1, (k + 4) % 6),
        )
    return _edge_neighbours(grid, cell)


def _bfs_reachable(
    grid: str,
    allowed: FrozenSet[Cell],
    start: Cell,
) -> FrozenSet[Cell]:
    def _step(seen: FrozenSet[Cell], frontier: FrozenSet[Cell]) -> FrozenSet[Cell]:
        if not frontier:
            return seen
        nbrs = reduce(
            lambda acc, c: acc | frozenset(_edge_neighbours(grid, c)),
            frontier,
            frozenset(),
        )
        nxt = (nbrs & allowed) - seen
        return _step(seen | nxt, nxt)

    return _step(frozenset((start,)), frozenset((start,)))


def _bounding_span(cells: Sequence[Cell]) -> Tuple[int, int, int, int]:
    xs = tuple(map(lambda c: c[0], cells))
    ys = tuple(map(lambda c: c[1], cells))
    return (min(xs), max(xs), min(ys), max(ys))


def _padded_box_cells(grid: str, min_x: int, max_x: int, min_y: int, max_y: int) -> FrozenSet[Cell]:
    xr = tuple(range(min_x - 1, max_x + 2))
    yr = tuple(range(min_y - 1, max_y + 2))
    if grid in ("square", "hex"):
        return frozenset(
            reduce(
                lambda acc, x: acc + tuple(map(lambda y: (x, y), yr)),
                xr,
                (),
            )
        )
    sub_n = 2 if grid == "tri" else (6 if grid == "kite" else 12)
    sr = tuple(range(sub_n))
    xy_pairs = reduce(lambda acc, x: acc + tuple(map(lambda y: (x, y), yr)), xr, ())
    return frozenset(
        reduce(
            lambda acc, xy: acc + tuple(map(lambda s: (xy[0], xy[1], s), sr)),
            xy_pairs,
            (),
        )
    )


def check_polyform_topology(grid: str, cells: Sequence[Cell]) -> Tuple[bool, bool]:
    """Return `(is_connected, is_hole_free)` for a finite polyform cell tuple."""
    cell_set = frozenset(cells)
    if not cell_set:
        return (False, False)
    start = min(cell_set)
    is_conn = len(_bfs_reachable(grid, cell_set, start)) == len(cell_set)
    min_x, max_x, min_y, max_y = _bounding_span(tuple(cell_set))
    box = _padded_box_cells(grid, min_x, max_x, min_y, max_y)
    empties = box - cell_set
    corner = (min_x - 1, min_y - 1) if grid in ("square", "hex") else (min_x - 1, min_y - 1, 0)
    exterior = _bfs_reachable(grid, empties, corner)
    return (is_conn, len(exterior) == len(empties))


def check_epoch_ai_bounds(tile: HeeschTileSpec) -> Tuple[bool, Tuple[str, ...]]:
    """Validate Epoch AI FrontierMath eligibility (`<= 200` cells, `span_x + span_y <= 29`)."""
    cell_set = frozenset(tile.cells)
    errs: Tuple[str, ...] = ()
    if len(cell_set) != len(tile.cells):
        errs = errs + ("Duplicate cells in tile specification.",)
    if not cell_set:
        return (False, errs + ("Tile has zero cells.",))
    if tile.is_marked:
        errs = errs + ("Marked tiles are ineligible for Epoch AI unmarked polyform prize.",)
    if len(cell_set) > 200:
        errs = errs + (f"Cell count {len(cell_set)} exceeds Epoch AI limit 200.",)
    min_x, max_x, min_y, max_y = _bounding_span(tuple(cell_set))
    span_x = max_x - min_x + 1
    span_y = max_y - min_y + 1
    if span_x + span_y > 29:
        errs = errs + (f"Span sum {span_x} + {span_y} = {span_x + span_y} exceeds Epoch AI limit 29.",)
    is_conn, is_hf = check_polyform_topology(tile.grid, tuple(cell_set))
    if not is_conn:
        errs = errs + ("Polyform is disconnected.",)
    if not is_hf:
        errs = errs + ("Polyform contains an interior hole.",)
    return (len(errs) == 0, errs)


def _transform_square(orient: int, x: int, y: int) -> Tuple[int, int]:
    rot = orient % 4
    rx, ry = (-x, y) if orient >= 4 else (x, y)
    if rot == 0:
        return (rx, ry)
    if rot == 1:
        return (-ry, rx)
    if rot == 2:
        return (-rx, -ry)
    return (ry, -rx)


def _rot60_hex(q: int, r: int) -> Tuple[int, int]:
    s = -q - r
    return (-r, -s)


def _transform_hex(orient: int, q: int, r: int) -> Tuple[int, int]:
    bq, br = (r, q) if orient >= 6 else (q, r)
    steps = orient % 6
    return reduce(lambda acc, _: _rot60_hex(acc[0], acc[1]), range(steps), (bq, br))


def _rot60_tri(q: int, r: int, p: int) -> Tuple[int, int, int]:
    if p == 0:
        return (-r - 1, q + r, 1)
    return (-r - 1, q + r + 1, 0)


def apply_grid_transform(grid: str, orient: int, tx: int, ty: int, cell: Cell) -> Cell:
    """Apply a discrete grid isometry (`orient` in `D_4` or `D_6`, plus translation `(tx, ty)`)."""
    if grid == "square":
        nx, ny = _transform_square(orient % 8, cell[0], cell[1])
        return (nx + tx, ny + ty)
    if grid == "hex":
        nq, nr = _transform_hex(orient % 12, cell[0], cell[1])
        return (nq + tx, nr + ty)
    if grid == "tri":
        o = orient % 12
        bq, br = (cell[1], cell[0]) if o >= 6 else (cell[0], cell[1])
        nq, nr, np = reduce(lambda acc, _: _rot60_tri(*acc), range(o % 6), (bq, br, cell[2]))
        return (nq + tx, nr + ty, np)
    if grid == "kite":
        o = orient % 12
        nq, nr = _transform_hex(o, cell[0], cell[1])
        k = (-cell[2]) % 6 if o >= 6 else cell[2]
        nk = (k + (o % 6)) % 6
        return (nq + tx, nr + ty, nk)
    if grid == "drafter":
        o = orient % 12
        nq, nr = _transform_hex(o, cell[0], cell[1])
        d = (1 - cell[2]) % 12 if o >= 6 else cell[2]
        nd = (d + 2 * (o % 6)) % 12
        return (nq + tx, nr + ty, nd)
    raise ValueError(f"Unsupported grid: {grid}")


def _placed_cells(tile: HeeschTileSpec, pl: HeeschPlacement) -> FrozenSet[Cell]:
    return frozenset(
        map(lambda c: apply_grid_transform(tile.grid, pl.orient, pl.tx, pl.ty, c), tile.cells)
    )


def verify_heesch_witness(witness: HeeschPatchWitness) -> HeeschVerificationReport:
    """Independently verify tile topology, bounds, non-overlap, and complete corona layers."""
    tile = witness.tile
    cell_set = frozenset(tile.cells)
    if not cell_set:
        return HeeschVerificationReport(
            tile.name, tile.grid, 0, 0, 0, False, False, False, 0,
            witness.mode, False, False, ("Tile has zero cells.",),
        )
    min_x, max_x, min_y, max_y = _bounding_span(tuple(cell_set))
    span_x = max_x - min_x + 1
    span_y = max_y - min_y + 1
    is_conn, is_hf = check_polyform_topology(tile.grid, tuple(cell_set))
    epoch_ok, _epoch_errs = check_epoch_ai_bounds(tile)
    errs: Tuple[str, ...] = ()
    if not is_conn:
        errs = errs + ("Base polyform is disconnected.",)
    if not is_hf:
        errs = errs + ("Base polyform contains an interior hole.",)

    placed_sets = tuple(map(lambda pl: _placed_cells(tile, pl), witness.placements))
    total_placed_cells = sum(map(len, placed_sets))
    union_all = reduce(lambda a, b: a | b, placed_sets, frozenset())
    if len(union_all) != total_placed_cells:
        errs = errs + (
            f"Overlapping tiles detected: sum={total_placed_cells} > union={len(union_all)}.",
        )

    layers = sorted(set(map(lambda pl: pl.layer, witness.placements)))
    if not layers or layers[0] != 0:
        errs = errs + ("Missing layer 0 seed placement.",)
        max_k = 0
    else:
        max_k = max(layers)
        if tuple(layers) != tuple(range(max_k + 1)):
            errs = errs + (f"Non-contiguous layer indices: {layers}.",)

    def _layer_union(k: int) -> FrozenSet[Cell]:
        matching = tuple(
            map(
                lambda pair: pair[1],
                filter(lambda pair: pair[0].layer == k, zip(witness.placements, placed_sets)),
            )
        )
        return reduce(lambda a, b: a | b, matching, frozenset())

    layer_unions = tuple(map(_layer_union, range(max_k + 1))) if layers and layers[0] == 0 else ()

    def _check_layer(k: int) -> Tuple[str, ...]:
        prev_cum = reduce(lambda a, b: a | b, layer_unions[:k], frozenset())
        cur_cum = prev_cum | layer_unions[k]
        l_errs: Tuple[str, ...] = ()
        # Every boundary neighbour of prev_cum must be covered by cur_cum (complete surround).
        boundary_nbrs = reduce(
            lambda acc, c: acc | frozenset(_contact_neighbours(tile.grid, c)),
            prev_cum,
            frozenset(),
        ) - prev_cum
        uncovered = boundary_nbrs - cur_cum
        if uncovered:
            l_errs = l_errs + (f"Layer {k} incomplete surround: {len(uncovered)} uncovered boundary cell(s).",)
        # Every tile in layer k must contact prev_cum.
        k_tiles = tuple(
            map(
                lambda pair: pair[1],
                filter(lambda pair: pair[0].layer == k, zip(witness.placements, placed_sets)),
            )
        )
        floating = tuple(
            filter(
                lambda cs: not (
                    reduce(lambda a, c: a | frozenset(_contact_neighbours(tile.grid, c)), cs, frozenset())
                    & prev_cum
                ),
                k_tiles,
            )
        )
        if floating:
            l_errs = l_errs + (f"Layer {k} has {len(floating)} tile(s) not touching layer {k - 1}.",)
        return l_errs

    layer_errs = sum(map(_check_layer, range(1, max_k + 1)), ()) if layer_unions else ()
    errs = errs + layer_errs
    if witness.claimed_coronas > 0 and max_k < witness.claimed_coronas:
        errs = errs + (f"Claimed {witness.claimed_coronas} coronas but only {max_k} present.",)
    has_cert = bool(witness.nontiling_proof_sha256) and witness.nontiling_mode == "relaxed_unsat"
    passed = len(errs) == 0
    return HeeschVerificationReport(
        tile_name=tile.name,
        grid=tile.grid,
        cell_count=len(cell_set),
        span_x=span_x,
        span_y=span_y,
        is_connected=is_conn,
        is_hole_free=is_hf,
        epoch_ai_eligible=epoch_ok,
        verified_coronas=max_k if passed else 0,
        mode=witness.mode,
        has_nontiling_cert=has_cert,
        passed=passed,
        errors=errs,
    )


def parse_heesch_sat_text(text: str) -> HeeschPatchWitness:
    """Parse a JSON or plain-text `heesch-sat` witness file into `HeeschPatchWitness`."""
    stripped = text.strip()
    if stripped.startswith("{"):
        d = json.loads(stripped)
        td = d["tile"]
        tile = HeeschTileSpec(
            name=str(td.get("name", "unnamed")),
            grid=str(td["grid"]),
            cells=tuple(map(lambda c: tuple(map(int, c)), td["cells"])),
            expected_heesch=td.get("expected_heesch"),
            tiles_plane=bool(td.get("tiles_plane", False)),
            snaps_to_grid=bool(td.get("snaps_to_grid", True)),
            is_marked=bool(td.get("is_marked", False)),
        )
        pls = tuple(
            map(
                lambda p: HeeschPlacement(int(p["layer"]), int(p["orient"]), int(p["tx"]), int(p["ty"])),
                d.get("placements", ()),
            )
        )
        return HeeschPatchWitness(
            tile=tile,
            placements=pls,
            mode=str(d.get("mode", "relaxed")),
            claimed_coronas=int(d.get("claimed_coronas", 0)),
            nontiling_proof_sha256=d.get("nontiling_proof_sha256"),
            nontiling_mode=str(d.get("nontiling_mode", "unverified")),
        )

    lines = tuple(
        filter(lambda ln: ln and not ln.startswith("#"), map(str.strip, stripped.splitlines()))
    )
    kv = dict(
        map(
            lambda ln: tuple(map(str.strip, ln.split("=", 1))),
            filter(lambda ln: "=" in ln and not ln.startswith(("cell ", "tile ")), lines),
        )
    )
    cells = tuple(
        map(
            lambda ln: tuple(map(int, ln.split()[1:])),
            filter(lambda ln: ln.startswith("cell "), lines),
        )
    )
    placements = tuple(
        map(
            lambda ln: HeeschPlacement(*tuple(map(int, ln.split()[1:5]))),
            filter(lambda ln: ln.startswith("tile "), lines),
        )
    )
    tile = HeeschTileSpec(
        name=kv.get("name", "unnamed"),
        grid=kv.get("grid", "square"),
        cells=cells,
        expected_heesch=int(kv["expected_heesch"]) if "expected_heesch" in kv else None,
        tiles_plane=kv.get("tiles_plane", "false").lower() == "true",
    )
    return HeeschPatchWitness(
        tile=tile,
        placements=placements,
        mode=kv.get("mode", "relaxed"),
        claimed_coronas=int(kv.get("claimed_coronas", "0")),
        nontiling_proof_sha256=kv.get("nontiling_proof_sha256"),
        nontiling_mode=kv.get("nontiling_mode", "unverified"),
    )


__all__ = [
    "HeeschVerificationReport",
    "apply_grid_transform",
    "check_epoch_ai_bounds",
    "check_polyform_topology",
    "parse_heesch_sat_text",
    "verify_heesch_witness",
]

# APAF Bioinformatics | domains/heesch_verifier.py | Approved | 2026-12-31
