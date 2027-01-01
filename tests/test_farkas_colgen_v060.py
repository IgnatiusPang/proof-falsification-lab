"""Tests for `proof-falsification-lab v0.6.0` Farkas column generation & sequence DSL."""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import unittest

from proof_lab import (
    ExprNode,
    SeqExpr,
    TwinInstance,
    TwinWorldSandbox,
    audit_seq_program_stage0,
    build_collatz_seq_trace,
    check_gauge_invariance,
    cli,
    eliminate_feature_subspace,
    fit_exact_rational_combination,
    run_mode2_seq_colgen_discovery,
    run_planted_seq_colgen_benchmark,
    solve_l1_max_margin_master,
)


class TestFarkasColgenV060(unittest.TestCase):
    """Verify exact L1 LP separation, stdlib Simplex parity, sequence DSL, & CLI."""

    def test_planted_correlated_cancellation_and_stdlib_parity(self) -> None:
        t_rows = tuple(map(lambda u: (u + 0.5, u), (10.0, 20.0, 30.0, 40.0, 50.0)))
        w_rows = tuple(map(lambda u: (u - 0.5, u), (10.0, 20.0, 30.0, 40.0, 50.0)))
        t_ids = tuple(map(lambda i: f"t{i}", range(5)))
        w_ids = tuple(map(lambda i: f"w{i}", range(5)))
        sol_h = solve_l1_max_margin_master(t_ids, w_ids, t_rows, w_rows, force_stdlib=False)
        sol_s = solve_l1_max_margin_master(t_ids, w_ids, t_rows, w_rows, force_stdlib=True)
        self.assertGreater(sol_h.margin, 0.005)
        self.assertLessEqual(abs(sol_h.margin - sol_s.margin), 1e-6)
        self.assertTrue(sol_h.exact_dual_certified)
        self.assertTrue(sol_s.exact_dual_certified)
        self.assertEqual(sol_h.weights_q[0], -sol_h.weights_q[1])

        # Upgraded fit_exact_rational_combination now recovers A - B > 0 cleanly
        insts_t = tuple(
            map(
                lambda pair: TwinInstance(
                    instance_id=f"t{pair[0]}",
                    scale=int(pair[1]),
                    role="target",
                    description="target",
                    payload={"A": pair[1] + 0.5, "B": pair[1]},
                ),
                enumerate((10.0, 20.0, 30.0, 40.0, 50.0)),
            )
        )
        insts_w = tuple(
            map(
                lambda pair: TwinInstance(
                    instance_id=f"w{pair[0]}",
                    scale=int(pair[1]),
                    role="adversarial_twin",
                    description="twin",
                    payload={"A": pair[1] - 0.5, "B": pair[1]},
                ),
                enumerate((10.0, 20.0, 30.0, 40.0, 50.0)),
            )
        )
        sb = TwinWorldSandbox("cancel", "A - B > 0", insts_t + insts_w)
        weights_q, _thr_q, margin = fit_exact_rational_combination(
            (ExprNode(op="FEAT", feat_name="A"), ExprNode(op="FEAT", feat_name="B")),
            sb,
            quant_denom=48,
        )
        self.assertGreater(margin, 0.0)
        self.assertEqual(weights_q[0] + weights_q[1], Fraction(0, 1))

    def test_planted_3term_cancellation_exact_recovery(self) -> None:
        pairs = ((10.0, 3.0), (20.0, 17.0), (30.0, 5.0), (40.0, 29.0), (50.0, 11.0), (60.0, 41.0))
        t_rows = tuple(map(lambda p: (p[1][0] + 0.5, p[1][1] + 0.5, 0.5 * (p[1][0] + p[1][1]), p[1][0] - p[1][1], float(p[0])), enumerate(pairs)))
        w_rows = tuple(map(lambda p: (p[1][0] - 0.5, p[1][1] - 0.5, 0.5 * (p[1][0] + p[1][1]), p[1][0] - p[1][1], float(p[0])), enumerate(pairs)))
        t_ids = tuple(map(lambda i: f"t{i}", range(6)))
        w_ids = tuple(map(lambda i: f"w{i}", range(6)))
        sol = solve_l1_max_margin_master(t_ids, w_ids, t_rows, w_rows, force_stdlib=True)
        self.assertGreater(sol.margin, 0.005)
        self.assertTrue(sol.exact_dual_certified)
        self.assertAlmostEqual(sol.weights[0], sol.weights[1], places=6)
        self.assertAlmostEqual(sol.weights[2], -2.0 * sol.weights[0], places=6)
        self.assertAlmostEqual(sol.weights[3], 0.0, places=6)
        self.assertAlmostEqual(sol.weights[4], 0.0, places=6)
        self.assertEqual(
            sol.weights_q,
            (Fraction(1, 2), Fraction(1, 2), Fraction(-1, 1), Fraction(0, 1), Fraction(0, 1)),
        )
        self.assertEqual(sol.threshold_q, Fraction(0, 1))

    def test_exact_farkas_subspace_elimination_on_symmetry_twins(self) -> None:
        insts = (
            TwinInstance(instance_id="t1", scale=10, role="target", description="t1", payload={"f1": 1.0, "f2": 2.0}),
            TwinInstance(instance_id="w1", scale=10, role="adversarial_twin", description="w1", payload={"f1": 1.0, "f2": 2.0}),
            TwinInstance(instance_id="t2", scale=20, role="target", description="t2", payload={"f1": 3.0, "f2": 4.0}),
            TwinInstance(instance_id="w2", scale=20, role="adversarial_twin", description="w2", payload={"f1": 3.0, "f2": 4.0}),
        )
        sb = TwinWorldSandbox("sym", "Identical payloads", insts)
        rep1 = eliminate_feature_subspace(sb, ("f1", "f2"), degree=1)
        rep2 = eliminate_feature_subspace(sb, ("f1", "f2"), degree=2)
        self.assertTrue(rep1.infeasible and rep1.exact_dual_certified)
        self.assertTrue(rep2.infeasible and rep2.exact_dual_certified)
        self.assertEqual(rep1.dual_upper_bound_q, "0")
        self.assertEqual(rep2.dual_upper_bound_q, "0")

    def test_seq_dsl_stage0_anticheat_and_gauge_invariance(self) -> None:
        bad_chan = SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="c"),))
        cobound = SeqExpr(
            op="SCALAR_SUB",
            kind="scalar",
            children=(
                SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="LAG", kind="seq", param=1.0, children=(SeqExpr(op="CHAN", kind="seq", chan_name="v2_step"),)),)),
                SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="v2_step"),)),
            ),
        )
        good_prog = SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="carry_run_lsb"),))
        self.assertFalse(audit_seq_program_stage0(bad_chan).admissible)
        self.assertFalse(audit_seq_program_stage0(cobound).admissible)
        self.assertTrue(audit_seq_program_stage0(good_prog).admissible)
        g1 = build_collatz_seq_trace("g1", "adversarial_twin", 3, 5, 19, 3, is_cycle=True)
        g49 = build_collatz_seq_trace("g49", "adversarial_twin", 3, 49 * 5, 49 * 19, 3, is_cycle=True)
        self.assertTrue(check_gauge_invariance(good_prog, ((g1, g49),)))

    def test_planted_seq_colgen_warmer_curve_and_holdout(self) -> None:
        rep = run_planted_seq_colgen_benchmark(rounds=4, evals_per_round=240, seed=20270102)
        self.assertLessEqual(rep.initial_margin, 1e-7)
        self.assertGreater(rep.final_margin, 0.25)
        self.assertGreater(rep.best_holdout_margin, 0.0)
        self.assertTrue(rep.exact_dual_certified)
        self.assertGreater(len(rep.selected_columns), 0)

    def test_mode2_seq_colgen_builtin_and_cli_exit_zero(self) -> None:
        rep = run_mode2_seq_colgen_discovery(cycles_receipt_path="", rounds=2, evals_per_round=60, seed=20270102)
        self.assertTrue(rep.exact_dual_certified)
        buf = io.StringIO()
        with redirect_stdout(buf):
            c1 = cli.main(["farkas-elim", "--domain", "collatz_wall2", "--degree", "1"])
            c2 = cli.main(["colgen-discover", "--profile", "planted_seq", "--rounds", "2", "--evals", "120"])
        self.assertEqual((c1, c2), (0, 0))
        self.assertIn('"infeasible": true', buf.getvalue())
        self.assertIn('"exact_dual_certified": true', buf.getvalue())
        _ = json.loads(buf.getvalue().split("}\n{")[0] + "}")


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_farkas_colgen_v060.py | Approved | 2027-01-02
