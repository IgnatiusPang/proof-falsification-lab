"""Unit tests for the `proof_lab.domains.heesch` & `heesch_verifier` domain pack."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from proof_lab import (
    DEFAULT_HEESCH_FOILS,
    HEESCH_FAMILY_RULES,
    HEESCH_PAPER_GATES,
    DeadEndEntry,
    DeadEndLedger,
    GateAnswer,
    HeeschPatchWitness,
    HeeschPlacement,
    HeeschTileSpec,
    Hypothesis,
    PaperGateAuditor,
    PaperGateSubmission,
    Verdict,
    build_heesch_foil_gate,
    check_epoch_ai_bounds,
    check_polyform_topology,
    get_family_rules,
    get_paper_gates,
    parse_heesch_sat_text,
    verify_heesch_witness,
)
from proof_lab.cli import main as cli_main


class _StrictHeeschHyp(Hypothesis[HeeschTileSpec]):
    @property
    def name(self) -> str:
        return "strict_heesch_classifier"

    def forbids(self, item: HeeschTileSpec) -> bool:
        ok_bounds, _ = check_epoch_ai_bounds(item)
        return item.tiles_plane or (not item.snaps_to_grid) or (not ok_bounds)


class _NaiveDiskPrefixHyp(Hypothesis[HeeschTileSpec]):
    @property
    def name(self) -> str:
        return "naive_disk_prefix_classifier"

    def forbids(self, item: HeeschTileSpec) -> bool:
        # Deliberately fails on Foil H1 (fillable-hole tiler) by trusting disk-prefix UNSAT.
        if item.has_fillable_hole_trap:
            return False
        ok_bounds, _ = check_epoch_ai_bounds(item)
        return item.tiles_plane or (not item.snaps_to_grid) or (not ok_bounds)


class TestHeeschDomainPack(unittest.TestCase):
    def test_profiles_and_paper_gate(self) -> None:
        self.assertEqual(get_paper_gates("heesch"), HEESCH_PAPER_GATES)
        self.assertEqual(get_family_rules("heesch"), HEESCH_FAMILY_RULES)
        with self.assertRaises(ValueError):
            get_paper_gates("nonexistent")
        aud = PaperGateAuditor(get_paper_gates("heesch"))
        ws = aud.render_worksheet_markdown("2026-12-31")
        self.assertIn("H1_fillable_hole_safety", ws)
        self.assertIn("H5_beyond_basic_deadlock", ws)
        good = tuple(map(lambda q: GateAnswer(q.gate_id, True, f"Checked {q.gate_id}"), HEESCH_PAPER_GATES))
        rep = aud.audit(PaperGateSubmission("H-CAND-1", "Multi-track hex", "tilings", "claim", good))
        self.assertEqual(rep.verdict, Verdict.PASSED)

    def test_foil_gate_catches_fillable_hole_and_passes_strict(self) -> None:
        self.assertEqual(len(DEFAULT_HEESCH_FOILS), 7)
        gate = build_heesch_foil_gate()
        rep_ok = gate.screen(_StrictHeeschHyp())
        self.assertEqual(rep_ok.verdict, Verdict.PASSED)
        self.assertEqual(rep_ok.killed_by, ())

        rep_naive = gate.screen(_NaiveDiskPrefixHyp())
        self.assertEqual(rep_naive.verdict, Verdict.FALSIFIED)
        self.assertEqual(rep_naive.killed_by, ("Foil_H1_fillable_hole_9omino_tiler",))

    def test_topology_and_epoch_ai_bounds(self) -> None:
        # 3x3 ring missing (1,1): connected but has an interior hole.
        ring = ((0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2))
        self.assertEqual(check_polyform_topology("square", ring), (True, False))
        ok_ring, errs_ring = check_epoch_ai_bounds(HeeschTileSpec("ring", "square", ring, 0, False))
        self.assertFalse(ok_ring)
        self.assertTrue(any(map(lambda e: "hole" in e, errs_ring)))

        # Disconnected pair.
        self.assertEqual(check_polyform_topology("square", ((0, 0), (2, 0))), (False, True))

        # Span overflow: 30x1 bar has span_x + span_y = 31 > 29.
        bar30 = tuple(map(lambda x: (x, 0), range(30)))
        ok_bar, errs_bar = check_epoch_ai_bounds(HeeschTileSpec("bar30", "square", bar30, None, True))
        self.assertFalse(ok_bar)
        self.assertTrue(any(map(lambda e: "29" in e, errs_bar)))

        # Clean hex positive control.
        hex_tile = HeeschTileSpec("h1_hex", "hex", ((0, 0), (1, 0), (0, 1)), None, True)
        ok_hex, errs_hex = check_epoch_ai_bounds(hex_tile)
        self.assertTrue(ok_hex)
        self.assertEqual(errs_hex, ())

    def test_witness_verifier_square_and_hex_and_parse(self) -> None:
        # Valid 1-corona of unit square (8 neighbours in square surround).
        sq = HeeschTileSpec("monomino", "square", ((0, 0),), None, True)
        pls = (HeeschPlacement(0, 0, 0, 0),) + tuple(
            map(
                lambda d: HeeschPlacement(1, 0, d[0], d[1]),
                ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)),
            )
        )
        rep = verify_heesch_witness(HeeschPatchWitness(sq, pls, claimed_coronas=1))
        self.assertTrue(rep.passed)
        self.assertEqual(rep.verified_coronas, 1)
        self.assertTrue(rep.epoch_ai_eligible)

        # Missing one corner fails complete surround.
        rep_gap = verify_heesch_witness(HeeschPatchWitness(sq, pls[:-1], claimed_coronas=1))
        self.assertFalse(rep_gap.passed)
        self.assertTrue(any(map(lambda e: "incomplete surround" in e, rep_gap.errors)))

        # Overlapping placement fails.
        rep_ov = verify_heesch_witness(HeeschPatchWitness(sq, pls + (HeeschPlacement(1, 0, 1, 1),)))
        self.assertFalse(rep_ov.passed)
        self.assertTrue(any(map(lambda e: "Overlapping" in e, rep_ov.errors)))

        # Plain-text heesch-sat parsing & hex 1-corona (6 axial neighbours).
        hex_txt = (
            "name = monohex\n"
            "grid = hex\n"
            "claimed_coronas = 1\n"
            "cell 0 0\n"
            "tile 0 0 0 0\n"
            "tile 1 0 1 0\n"
            "tile 1 0 1 -1\n"
            "tile 1 0 0 -1\n"
            "tile 1 0 -1 0\n"
            "tile 1 0 -1 1\n"
            "tile 1 0 0 1\n"
        )
        parsed = parse_heesch_sat_text(hex_txt)
        rep_hex = verify_heesch_witness(parsed)
        self.assertTrue(rep_hex.passed)
        self.assertEqual(rep_hex.verified_coronas, 1)

        # JSON round-trip via CLI heesch-verify.
        with tempfile.TemporaryDirectory() as td:
            wp = pathlib.Path(td) / "hex_witness.json"
            wp.write_text(
                json.dumps(
                    {
                        "tile": parsed.tile.to_dict(),
                        "placements": list(map(lambda p: p.to_dict(), parsed.placements)),
                        "claimed_coronas": 1,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(cli_main(["heesch-verify", str(wp)]), 0)
            self.assertEqual(cli_main(["heesch-foils"]), 0)
            self.assertEqual(cli_main(["paper-gate", "--profile", "heesch", "--template"]), 0)

    def test_dead_end_heesch_taxonomy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat = pathlib.Path(td) / "DE.md"
            led = DeadEndLedger(cat)
            led.append_entry(DeadEndEntry("DE-0001", "Fillable-hole disk-prefix mirage on 9-omino"))
            led.append_entry(DeadEndEntry("DE-0002", "Single-rod Basic-strip polydrafter layer-7 CEGIS"))
            md = led.format_taxonomy_markdown(get_family_rules("heesch"))
            self.assertIn("Fillable-Hole & Disk-Prefix Mirages | 1", md)
            self.assertIn("Basic-Strip & Polydrafter Deadlocks | 1", md)


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_heesch_domain.py | Approved | 2026-12-31
