"""Exhaustive edge-case & stress tests for `proof-falsification-lab v0.6.0`.

Hardens four pre-rollout groups before remote deployment:
- Group A: Simplex degeneracy, extreme feature scaling (`1e-5` vs `1e+5`), boundary
  shapes, and bare-stdlib (`HAS_SCIPY = False`) parity across all 4 sandboxes.
- Group B: Every `seq_dsl` operator on short/constant/negative/zero-denom/extreme
  traces, empty `COND_MASK`, Stage-0 cheat/coboundary blocking, and gauge tests.
- Group C: Column-generation monotonicity, collinearity pruning, multi-seed
  determinism, wall-clock bounds, and `cegis_evolve` regression parity.
- Group D: Full CLI JSON schema validation across all `v0.6.0` flags and profiles.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import functools
import io
import json
import math
import time
import unittest

import proof_lab.farkas_lp as flp
from proof_lab.seq_dsl import (
    SCALAR_BINARY_SEQ_OPS,
    SCALAR_PAIR_OPS,
    SCALAR_UNARY_OPS,
    SEQ_BINARY_OPS,
    SEQ_UNARY_OPS,
)
from proof_lab import (
    DEFAULT_FORBIDDEN_CHANNELS,
    ExprNode,
    PricingCandidate,
    SeqExpr,
    SeqTrace,
    TwinInstance,
    TwinWorldSandbox,
    audit_seq_program_stage0,
    build_collatz_seq_trace,
    check_gauge_invariance,
    cli,
    eval_seq_expr,
    fit_exact_rational_combination,
    run_farkas_column_generation,
    run_mode2_seq_colgen_discovery,
    run_multiwall_farkas_subspace_audit,
    run_planted_seq_colgen_benchmark,
    solve_l1_max_margin_master,
)


def _is_finite(val: float) -> bool:
    return (not math.isnan(val)) and (not math.isinf(val))


class TestFarkasColgenEdgeCasesV060(unittest.TestCase):
    """Hardened pre-rollout stress tests for `farkas_lp`, `farkas_colgen`, and `seq_dsl`."""

    def test_simplex_degeneracy_scaling_and_boundaries(self) -> None:
        # Degenerate duplicate rows, constant column, and collinear columns
        dup_t = ((1.0, 5.0, 2.0), (1.0, 5.0, 2.0), (2.0, 5.0, 4.0))
        dup_w = ((1.0, 5.0, 2.0), (0.0, 5.0, 0.0), (0.5, 5.0, 1.0))
        t_ids = ("t0", "t1", "t2")
        w_ids = ("w0", "w1", "w2")
        s_h = solve_l1_max_margin_master(t_ids, w_ids, dup_t, dup_w, force_stdlib=False)
        s_s = solve_l1_max_margin_master(t_ids, w_ids, dup_t, dup_w, force_stdlib=True)
        self.assertTrue(_is_finite(s_h.margin) and _is_finite(s_s.margin))
        self.assertLessEqual(abs(s_h.margin - s_s.margin), 1e-6)
        self.assertTrue(s_h.exact_dual_certified and s_s.exact_dual_certified)

        # Extreme feature scaling (1e-5 vs 1e+5) preserves exact L_inf rational weights
        sc_t = tuple(map(lambda u: ((u + 0.5) * 1e-5, u * 1e5), (10.0, 20.0, 30.0, 40.0)))
        sc_w = tuple(map(lambda u: ((u - 0.5) * 1e-5, u * 1e5), (10.0, 20.0, 30.0, 40.0)))
        s_sc = solve_l1_max_margin_master(("a", "b", "c", "d"), ("e", "f", "g", "h"), sc_t, sc_w, scale_norm=True)
        self.assertGreater(s_sc.margin, 0.005)
        self.assertTrue(s_sc.exact_dual_certified)
        self.assertTrue(s_sc.weights[0] > 0.0 and s_sc.weights[1] < 0.0)
        # Unit L_inf check on extreme scaling (note: 1e-5 column dominates w_unscaled scale)
        self.assertEqual(s_sc.weights_q[0], Fraction(1, 1))

        # Balanced medium-scale check for exact (1, -1)
        bal_t = tuple(map(lambda u: (u + 0.5, u), (10.0, 20.0, 30.0, 40.0)))
        bal_w = tuple(map(lambda u: (u - 0.5, u), (10.0, 20.0, 30.0, 40.0)))
        s_bal = solve_l1_max_margin_master(("a", "b", "c", "d"), ("e", "f", "g", "h"), bal_t, bal_w, scale_norm=True)
        self.assertEqual(s_bal.weights_q, (Fraction(1, 1), Fraction(-1, 1)))
        self.assertEqual(s_bal.threshold_q, Fraction(0, 1))

        # Boundary shapes: empty, single target+twin, single column
        s_empty = solve_l1_max_margin_master((), (), (), ())
        self.assertEqual(s_empty.solver_backend, "empty")
        s_one = solve_l1_max_margin_master(("t0",), ("w0",), ((2.0,),), ((1.0,),))
        self.assertGreater(s_one.margin, 0.4)
        self.assertTrue(s_one.exact_dual_certified)

    def test_stdlib_highs_parity_all_collatz_sandboxes(self) -> None:
        reps_h = run_multiwall_farkas_subspace_audit(degree=1, force_stdlib=False)
        reps_s = run_multiwall_farkas_subspace_audit(degree=1, force_stdlib=True)
        self.assertEqual(len(reps_h), 4)
        self.assertEqual(len(reps_s), 4)

        def _check_pair(pair) -> bool:
            rh, rs = pair
            self.assertEqual(rh.domain, rs.domain)
            self.assertTrue(rh.exact_dual_certified and rs.exact_dual_certified)
            self.assertLessEqual(abs(rh.margin - rs.margin), 1e-6)
            return True

        self.assertTrue(all(map(_check_pair, zip(reps_h, reps_s))))

        # Explicit mocked HAS_SCIPY = False fallback check (restored cleanly)
        orig = flp.HAS_SCIPY
        try:
            flp.HAS_SCIPY = False
            reps_mock = run_multiwall_farkas_subspace_audit(degree=1, force_stdlib=False)
            self.assertTrue(all(map(lambda r: r.solver_backend == "stdlib_simplex" and r.exact_dual_certified, reps_mock)))
        finally:
            flp.HAS_SCIPY = orig

    def test_seq_dsl_all_operators_edge_inputs(self) -> None:
        traces = (
            SeqTrace("len1", "target", 1, {"a": (0.0,), "b": (0.0,)}),
            SeqTrace("len2", "target", 2, {"a": (-3.0, 5.0), "b": (0.0, 0.0)}),
            SeqTrace("const", "target", 4, {"a": (2.0, 2.0, 2.0, 2.0), "b": (-1.0, -1.0, -1.0, -1.0)}),
            SeqTrace("extreme", "target", 4, {"a": (1e9, -1e9, 1e9, 0.0), "b": (1e-12, 0.0, -1e-12, 0.0)}),
        )
        ch_a = SeqExpr(op="CHAN", kind="seq", chan_name="a")
        ch_b = SeqExpr(op="CHAN", kind="seq", chan_name="b")
        seq_exprs = (
            ch_a,
            SeqExpr(op="LAG", kind="seq", param=1.0, children=(ch_a,)),
            SeqExpr(op="WIN_SUM", kind="seq", param=3.0, children=(ch_a,)),
            SeqExpr(op="WIN_MAX", kind="seq", param=3.0, children=(ch_a,)),
            SeqExpr(op="IND_EQ", kind="seq", param=2.0, children=(ch_a,)),
            SeqExpr(op="IND_GT", kind="seq", param=0.5, children=(ch_a,)),
            SeqExpr(op="SCAN_EWMA", kind="seq", param=0.5, children=(ch_a,)),
            SeqExpr(op="PROD", kind="seq", children=(ch_a, ch_b)),
            SeqExpr(op="DIFF_ABS", kind="seq", children=(ch_a, ch_b)),
            SeqExpr(op="COND_MASK", kind="seq", children=(ch_a, SeqExpr(op="IND_GT", kind="seq", param=1e10, children=(ch_b,)))),
        )
        self.assertEqual(set(map(lambda e: e.op, seq_exprs[1:])), set(SEQ_UNARY_OPS) | set(SEQ_BINARY_OPS))

        # Build scalar root covering every unary, binary-seq, and pair reducer
        s_unary = tuple(
            map(
                lambda op: SeqExpr(op=op, kind="scalar", param=4.0 if op in ("COS_PHASE", "SIN_PHASE") else 0.0, children=(ch_a,)),
                SCALAR_UNARY_OPS,
            )
        )
        s_bin = (SeqExpr(op="RATIO_OF_MEANS", kind="scalar", children=(ch_a, ch_b)),)
        s_pair = tuple(
            map(
                lambda op: SeqExpr(op=op, kind="scalar", children=(s_unary[0], s_unary[1])),
                SCALAR_PAIR_OPS,
            )
        )
        self.assertEqual(set(map(lambda e: e.op, s_bin)), set(SCALAR_BINARY_SEQ_OPS))
        all_evals = tuple(
            map(
                lambda pair: eval_seq_expr(pair[0], pair[1]),
                functools.reduce(
                    lambda acc, e: acc + tuple(map(lambda tr: (e, tr), traces)),
                    seq_exprs + s_unary + s_bin + s_pair,
                    (),
                ),
            )
        )
        self.assertTrue(all(map(_is_finite, all_evals)))
        # Empty COND_MASK yields 0.0 cleanly
        empty_mask = SeqExpr(
            op="MEAN",
            kind="scalar",
            children=(SeqExpr(op="COND_MASK", kind="seq", children=(ch_a, SeqExpr(op="IND_GT", kind="seq", param=999.0, children=(ch_b,)))),),
        )
        self.assertEqual(eval_seq_expr(empty_mask, traces[2]), 0.0)

    def test_seq_dsl_stage0_and_gauge_torture(self) -> None:
        # Block every single channel in DEFAULT_FORBIDDEN_CHANNELS
        bad_chans = tuple(
            map(
                lambda ch: SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name=ch),)),
                DEFAULT_FORBIDDEN_CHANNELS,
            )
        )
        self.assertTrue(all(map(lambda e: not audit_seq_program_stage0(e).admissible, bad_chans)))

        # Both cyclic coboundary directions
        ch_v = SeqExpr(op="CHAN", kind="seq", chan_name="v2_step")
        m_v = SeqExpr(op="MEAN", kind="scalar", children=(ch_v,))
        m_lag = SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="LAG", kind="seq", param=1.0, children=(ch_v,)),))
        cb_fwd = SeqExpr(op="SCALAR_SUB", kind="scalar", children=(m_lag, m_v))
        cb_rev = SeqExpr(op="SCALAR_SUB", kind="scalar", children=(m_v, m_lag))
        self.assertFalse(audit_seq_program_stage0(cb_fwd).admissible)
        self.assertFalse(audit_seq_program_stage0(cb_rev).admissible)

        # Depth, node count, and non-scalar root caps
        self.assertFalse(audit_seq_program_stage0(ch_v).admissible)
        deep = functools.reduce(lambda acc, _k: SeqExpr(op="LAG", kind="seq", param=1.0, children=(acc,)), range(6), ch_v)
        self.assertFalse(audit_seq_program_stage0(SeqExpr(op="MEAN", kind="scalar", children=(deep,)), max_depth=5).admissible)
        self.assertFalse(audit_seq_program_stage0(SeqExpr(op="MEAN", kind="scalar", children=(deep,)), max_nodes=4).admissible)

        # Synthetic height-cheat rejected by check_gauge_invariance; gcd-primitive 9x/49x pass
        tr_base = SeqTrace("b", "target", 3, {"val_log": (2.0, 3.0, 4.0)})
        tr_shift = SeqTrace("s", "target", 3, {"val_log": (2.0 + math.log2(49.0), 3.0 + math.log2(49.0), 4.0 + math.log2(49.0))})
        vl_prog = SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="val_log"),))
        self.assertFalse(check_gauge_invariance(vl_prog, ((tr_base, tr_shift),)))
        g1 = build_collatz_seq_trace("g1", "adversarial_twin", 3, 5, 19, 3, is_cycle=True)
        g9 = build_collatz_seq_trace("g9", "adversarial_twin", 3, 9 * 5, 9 * 19, 3, is_cycle=True)
        g49 = build_collatz_seq_trace("g49", "adversarial_twin", 3, 49 * 5, 49 * 19, 3, is_cycle=True)
        self.assertTrue(check_gauge_invariance(vl_prog, ((g1, g9), (g1, g49))))

    def test_colgen_monotonicity_collinearity_and_determinism(self) -> None:
        # Monotonicity and collinearity pruning on constant Round 0 column
        def _pricing(_sol, _r, _existing):
            return (
                PricingCandidate("collin_const", (10.0, 10.0), (10.0, 10.0), 0.9, 1, "const"),
                PricingCandidate("collin_dup", (1.0, 2.0), (0.0, 0.0), 0.8, 1, "dup"),
                PricingCandidate("orth_good", (2.0, 2.0), (0.0, 0.0), 1.0, 1, "good"),
            )

        cg_rep = run_farkas_column_generation(
            profile="collin_test",
            domain="synthetic",
            target_ids=("t0", "t1"),
            twin_ids=("w0", "w1"),
            target_scales=(10, 20),
            initial_col_names=("const_col",),
            initial_cols_t=((5.0, 5.0),),
            initial_cols_w=((5.0, 5.0),),
            pricing_fn=_pricing,
            max_rounds=2,
        )
        self.assertEqual(cg_rep.initial_margin, 0.0)
        self.assertGreater(cg_rep.final_margin, 0.4)
        self.assertIn("orth_good", cg_rep.selected_columns)
        self.assertNotIn("collin_const", cg_rep.selected_columns)

        # Collinearity with non-constant existing column (2 * phi + 5) is rejected
        def _pricing_dup(_sol, _r, _existing):
            return (PricingCandidate("scaled_copy", (7.0, 9.0), (5.0, 5.0), 0.95, 1, "dup"),)

        cg_dup = run_farkas_column_generation(
            profile="dup_test",
            domain="synthetic",
            target_ids=("t0", "t1"),
            twin_ids=("w0", "w1"),
            target_scales=(10, 20),
            initial_col_names=("base",),
            initial_cols_t=((1.0, 2.0),),
            initial_cols_w=((0.0, 0.0),),
            pricing_fn=_pricing_dup,
            max_rounds=1,
        )
        self.assertEqual(cg_dup.selected_columns, ())

        # Multi-seed determinism and runtime budget (< 2.0 s) on planted_seq and mode2_seq
        def _check_seed(seed_val: int) -> bool:
            t0 = time.perf_counter()
            r1 = run_planted_seq_colgen_benchmark(rounds=3, evals_per_round=140, seed=seed_val)
            r2 = run_planted_seq_colgen_benchmark(rounds=3, evals_per_round=140, seed=seed_val)
            dt = time.perf_counter() - t0
            self.assertEqual(r1.to_dict(), r2.to_dict())
            self.assertLess(dt, 2.0)
            hist = r1.margin_history
            self.assertTrue(all(map(lambda i: hist[i + 1] + 1e-9 >= hist[i], range(len(hist) - 1))))
            return True

        self.assertTrue(all(map(_check_seed, (1, 42, 20270102))))
        t0 = time.perf_counter()
        m2 = run_mode2_seq_colgen_discovery(cycles_receipt_path="", rounds=3, evals_per_round=80, seed=20270102)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertTrue(all(map(lambda i: m2.margin_history[i + 1] + 1e-9 >= m2.margin_history[i], range(len(m2.margin_history) - 1))))

        # cegis_evolve regression check for correlated cancellation
        insts = (
            TwinInstance(instance_id="t0", scale=10, role="target", description="t0", payload={"A": 10.5, "B": 10.0}),
            TwinInstance(instance_id="t1", scale=20, role="target", description="t1", payload={"A": 20.5, "B": 20.0}),
            TwinInstance(instance_id="w0", scale=10, role="adversarial_twin", description="w0", payload={"A": 9.5, "B": 10.0}),
            TwinInstance(instance_id="w1", scale=20, role="adversarial_twin", description="w1", payload={"A": 19.5, "B": 20.0}),
        )
        w_q, _thr, margin = fit_exact_rational_combination((ExprNode("FEAT", "A"), ExprNode("FEAT", "B")), TwinWorldSandbox("reg", "reg", insts))
        self.assertEqual(w_q, (Fraction(1, 1), Fraction(-1, 1)))
        self.assertGreater(margin, 0.0)

    def test_cli_v060_all_profiles_and_stdlib_flag(self) -> None:
        cmds = (
            ["farkas-elim", "--domain", "all", "--degree", "1"],
            ["farkas-elim", "--domain", "all", "--degree", "2", "--stdlib-only"],
            ["colgen-discover", "--profile", "planted_seq", "--rounds", "2", "--evals", "100", "--stdlib-only"],
            ["colgen-discover", "--profile", "mode2_seq", "--rounds", "2", "--evals", "60"],
            ["colgen-discover", "--profile", "multiwall_audit"],
        )

        def _run_one(argv) -> bool:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(argv)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            if argv[0] == "colgen-discover":
                self.assertIs(payload["collatz_conjecture_closed"], False)
            if "reports" in payload:
                self.assertTrue(all(map(lambda r: r["exact_dual_certified"], payload["reports"])))
            if "exact_dual_certified" in payload:
                self.assertTrue(payload["exact_dual_certified"])
            return True

        self.assertTrue(all(map(_run_one, cmds)))


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_farkas_colgen_edge_cases_v060.py | Approved | 2027-01-02
