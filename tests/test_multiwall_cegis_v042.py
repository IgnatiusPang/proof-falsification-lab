"""Tests for `proof-falsification-lab` 3-Wall multi-scale Collatz CEGIS upgrades."""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import unittest

from proof_lab import (
    build_calibration_theorem_cards,
    build_wall1c_multiscale_twin_sandbox,
    build_wall2_micro_context,
    cli,
    exact_syracuse_cycle_rational,
    get_bridge_ladder,
    run_multiwall_twin_calibration,
    test_card_against_regime,
)


class TestMultiWallCollatzCegis(unittest.TestCase):
    """Verify multi-scale Wall 1C, Wall 2, Wall 3 Twin-World sandboxes, ladders, and cards."""

    def test_exact_high_scale_3xp5_cycles_187_and_347(self) -> None:
        val_187 = (1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 2, 3, 2, 1, 1, 1, 5)
        val_347 = (1, 1, 1, 1, 3, 1, 1, 1, 1, 2, 2, 4, 1, 2, 1, 2, 2)
        self.assertEqual(exact_syracuse_cycle_rational(5, val_187)[2], Fraction(187, 1))
        self.assertEqual(exact_syracuse_cycle_rational(5, val_347)[2], Fraction(347, 1))
        self.assertEqual(exact_syracuse_cycle_rational(7, (1, 3))[2], Fraction(5, 1))
        sb = build_wall1c_multiscale_twin_sandbox()
        self.assertGreaterEqual(len(sb.instances), 20)

    def test_all_three_collatz_wall_sandboxes_kill_doomed_candidates(self) -> None:
        r1 = run_multiwall_twin_calibration("collatz_wall1c_multiscale")
        r2 = run_multiwall_twin_calibration("collatz_wall2")
        r3 = run_multiwall_twin_calibration("collatz_wall3")
        self.assertEqual((r1.total_screened, r1.survived_count, r1.killed_count), (6, 0, 6))
        self.assertEqual((r2.total_screened, r2.survived_count, r2.killed_count), (2, 0, 2))
        self.assertEqual((r3.total_screened, r3.survived_count, r3.killed_count), (2, 0, 2))

    def test_p3_subcrit_has_dedicated_bridge_ladder_and_new_cards(self) -> None:
        lad_p3s = get_bridge_ladder("p3_subcrit")
        lad_p5 = get_bridge_ladder("p5_twin")
        self.assertEqual(lad_p3s.target_id, "LADDER_WALL3_P3_SUBCRIT")
        self.assertEqual(lad_p3s.next_rung_id, "W3-P3S-R1")
        self.assertNotEqual(lad_p3s.target_id, lad_p5.target_id)

        cards = build_calibration_theorem_cards()
        eng_w2e, reg_w2e, h_w2e = build_wall2_micro_context("wall2_micro_eff")
        self.assertTrue(any(map(lambda h: h.handle_id == "H_W2_BOUNDED_RAY_SATURATION", h_w2e)))
        audit_448 = test_card_against_regime(cards["collatz_448_four_piece_card"], eng_w2e, reg_w2e, h_w2e)
        self.assertTrue(audit_448.precond_passed)
        self.assertTrue(audit_448.turned_unsat_to_sat)

    def test_new_cli_domains_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            codes = (
                cli.main(["twin-sieve", "--domain", "collatz_wall1c_multiscale"]),
                cli.main(["twin-sieve", "--domain", "collatz_wall2"]),
                cli.main(["twin-sieve", "--domain", "collatz_wall3"]),
                cli.main(["auto-handle", "--domain", "collatz_wall2"]),
                cli.main(["auto-handle", "--domain", "collatz_wall3"]),
                cli.main(["bridge-ladder", "--regime", "p3_subcrit"]),
            )
        self.assertEqual(codes, (0, 0, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_multiwall_cegis_v042.py | Approved | 2027-01-01
