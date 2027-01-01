"""Tests for `proof-falsification-lab v0.5.0` co-evolutionary CEGIS and Mode I sandboxes."""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import unittest

from proof_lab import (
    CandidateInvariant,
    ExprNode,
    audit_ast_stage0,
    build_wall1c_calibration_candidates,
    build_wall1c_multiscale_twin_sandbox,
    build_wall1c_twin_sandbox,
    cli,
    run_mode1_positivity_coevolution,
    run_multiwall_twin_calibration,
)


class TestCegisEvolveV050(unittest.TestCase):
    """Verify positive-SAT gauge repairs, Stage 0 audits, and co-evolutionary CEGIS."""

    def test_wall1c_gauge_collision_repaired_and_positive_oracle_sat(self) -> None:
        sb_small = build_wall1c_twin_sandbox()
        sb_multi = build_wall1c_multiscale_twin_sandbox()

        def _check_distinct(sb) -> None:
            by_id = dict(map(lambda i: (i.instance_id, i), sb.instances))
            self.assertIn("gauge_w3p1_c49_S5", by_id)
            self.assertNotIn("gauge_w3p1_c45_S5", by_id)
            p45 = by_id["gauge_3xp45_at_171"].payload
            p49 = by_id["gauge_w3p1_c49_S5"].payload
            self.assertNotEqual(p45["x0_den"], p49["x0_den"])
            self.assertEqual(p45["is_integer"], True)
            self.assertEqual(p49["is_integer"], False)
            # Positive non-integer-word oracle passes both gauge partners and targets
            pos_oracle = CandidateInvariant(
                invariant_id="pos_word_nonint_oracle",
                title="Exact non-integer word certificate",
                family_tag="positive_oracle",
                handle_tags=(),
                eval_score=lambda inst: 0.0 if bool(inst.payload.get("is_integer")) else 1.0,
                threshold=0.5,
                target_above_threshold=True,
            )
            # Restrict twins to integer positive cycles and champions to confirm SAT semantics
            verdict_small = sb_small.screen_candidate(pos_oracle)
            self.assertFalse(verdict_small.gauge_cheat_detected)
            self.assertEqual(verdict_small.champion_false_kills, 0)
            self.assertEqual(verdict_small.target_scores["target_w3p1_S5"], 1.0)
            self.assertEqual(verdict_small.twin_scores["twin_3xp5_at_19"], 0.0)

        _check_distinct(sb_small)
        _check_distinct(sb_multi)
        bad_small = sb_small.screen_batch(build_wall1c_calibration_candidates())
        bad_multi = sb_multi.screen_batch(build_wall1c_calibration_candidates())
        self.assertEqual((bad_small.survived_count, bad_small.killed_count), (0, 6))
        self.assertEqual((bad_multi.survived_count, bad_multi.killed_count), (0, 6))

    def test_plus1_mode1_calibration_kills_bad_and_promotes_sb596_oracle(self) -> None:
        rep = run_multiwall_twin_calibration("collatz_plus1_mode1")
        self.assertEqual((rep.total_screened, rep.survived_count, rep.killed_count), (2, 1, 1))
        by_id = dict(map(lambda v: (v.invariant_id, v), rep.verdicts))
        self.assertEqual(by_id["bad_even_frac_only"].status, "KILLED_BY_TWIN")
        self.assertEqual(by_id["good_sb596_reciprocal_even_budget"].status, "SURVIVED_PROMOTE_CANDIDATE")
        self.assertGreater(by_id["good_sb596_reciprocal_even_budget"].min_separation_margin, 0.0)

    def test_stage0_ast_audit_blocks_cheats_and_coboundaries(self) -> None:
        c_node = ExprNode(op="FEAT", feat_name="c")
        is_int_node = ExprNode(op="FEAT", feat_name="is_integer")
        den_node = ExprNode(op="FEAT", feat_name="x0_den")
        cb_node = ExprNode(op="COBOUNDARY_DIFF", children=(ExprNode(op="FEAT", feat_name="even_frac"),))
        const_node = ExprNode(op="CONST", const_val=Fraction(1, 1))
        deep_node = ExprNode(
            op="LOG1P",
            children=(
                ExprNode(
                    op="LOG1P",
                    children=(
                        ExprNode(
                            op="LOG1P",
                            children=(ExprNode(op="LOG1P", children=(ExprNode(op="FEAT", feat_name="even_frac"),)),),
                        ),
                    ),
                ),
            ),
        )
        ok_node = ExprNode(
            op="SUB",
            children=(ExprNode(op="FEAT", feat_name="log_L_plus3_div3"), ExprNode(op="FEAT", feat_name="sum_recip_even_s2")),
        )
        self.assertFalse(audit_ast_stage0(c_node).admissible)
        self.assertFalse(audit_ast_stage0(is_int_node).admissible)
        self.assertFalse(audit_ast_stage0(den_node).admissible)
        self.assertFalse(audit_ast_stage0(cb_node).admissible)
        self.assertFalse(audit_ast_stage0(const_node).admissible)
        self.assertFalse(audit_ast_stage0(deep_node, max_depth=4).admissible)
        self.assertTrue(audit_ast_stage0(ok_node).admissible)

    def test_mode1_coevolution_recovers_positive_holdout_survivor(self) -> None:
        rep = run_mode1_positivity_coevolution(generations=12, rounds=3, pop_size=36, seed=20270102)
        self.assertGreater(len(rep.survived_elites), 0)
        self.assertGreater(rep.best_holdout_margin, 0.0)
        self.assertTrue(all(map(lambda e: not e.verdict.gauge_cheat_detected, rep.survived_elites)))
        self.assertTrue(all(map(lambda e: e.verdict.champion_false_kills == 0, rep.survived_elites)))

    def test_v050_cli_commands_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            codes = (
                cli.main(["twin-sieve", "--domain", "collatz_plus1_mode1"]),
                cli.main(["cegis-evolve", "--profile", "mode1_positivity", "--generations", "8", "--rounds", "2"]),
                cli.main(["cegis-evolve", "--profile", "baby_b_halo", "--generations", "4", "--rounds", "1", "--pop-size", "10"]),
            )
        self.assertEqual(codes, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_cegis_evolve_v050.py | Approved | 2027-01-02
