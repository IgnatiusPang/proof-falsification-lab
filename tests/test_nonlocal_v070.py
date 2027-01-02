"""Dual-interpreter tests and planted rediscovery benchmarks for `proof_lab v0.7.0`.

Verifies all 3 non-local mathematical lenses, the pure-stdlib exact `Fraction`
Lovasz LLL integer-relation miner, the adaptive `CertTree` Bellman verifier,
strict `9x`/`49x` gauge invariance, CLI JSON schemas, and all 3 mandatory
planted non-local rediscovery benchmarks. Zero imperative loops (`AST = 0/0`).
"""

from __future__ import annotations

from fractions import Fraction
import io
import json
import contextlib
import unittest

import proof_lab
from proof_lab.cli import main as cli_main
from proof_lab.exact_lll_miner import lll_reduce_basis, mine_exact_integer_relations, rref_nullspace_q
from proof_lab.farkas_colgen import eliminate_feature_subspace
from proof_lab.neuro_symbolic_loop import (
    run_lll_planted_benchmarks,
    run_nonlocal_farkas_audit,
    run_nonlocal_map_elites_evolution,
)
from proof_lab.nonlocal_additive_mellin import (
    LENS3_MELLIN_FEATURE_NAMES,
    LENS3_SP_FEATURE_NAMES,
    extract_signed_mellin_features,
    extract_sum_product_features,
)
from proof_lab.nonlocal_diophantine import (
    LENS1_FEATURE_NAMES,
    build_lens1_diophantine_benchmark,
    exact_prime_factors,
    extract_diophantine_lens_features,
)
from proof_lab.nonlocal_spectral import (
    LENS2_FEATURE_NAMES,
    exact_fixed_total_shell_counts,
    extract_spectral_mahler_features,
    mahler_coefficients_q,
    run_adaptive_certtree_bellman,
)


class TestNonLocalV070(unittest.TestCase):
    """Unit tests and planted non-local rediscovery benchmarks for `v0.7.0`."""

    def test_version_bump(self) -> None:
        self.assertEqual(proof_lab.__version__, "0.7.0")

    def test_exact_lll_and_rref_nullspace(self) -> None:
        rows = (
            (Fraction(1, 1), Fraction(2, 1), Fraction(5, 1)),
            (Fraction(3, 1), Fraction(-1, 1), Fraction(1, 1)),
            (Fraction(2, 1), Fraction(1, 1), Fraction(4, 1)),
        )
        ns = rref_nullspace_q(rows)
        self.assertEqual(len(ns), 1)
        v = ns[0]
        self.assertEqual(sum(map(lambda ab: ab[0] * ab[1], zip(rows[0], v))), Fraction(0, 1))
        red, steps = lll_reduce_basis(((1, 1, 1), (-1, 0, 2), (3, 5, 6)))
        self.assertEqual(len(red), 3)
        self.assertGreaterEqual(steps, 1)
        self.assertLessEqual(
            sum(map(lambda x: x * x, red[0])),
            sum(map(lambda x: x * x, (3, 5, 6))),
        )

    def test_planted_benchmark_1_lll_ramanujan_and_theorem_a(self) -> None:
        res = run_lll_planted_benchmarks()
        self.assertTrue(res["all_passed"])
        ta_rels = res["benchmark_theorem_a"]["verified_relations"]
        ram_rels = res["benchmark_ramanujan"]["verified_relations"]
        self.assertGreaterEqual(len(ta_rels), 1)
        self.assertGreaterEqual(len(ram_rels), 1)
        self.assertTrue(ta_rels[0]["holdout_passed"])
        self.assertEqual(ta_rels[0]["holdout_max_abs_err"], 0.0)
        self.assertTrue(ram_rels[0]["holdout_passed"])
        self.assertEqual(ram_rels[0]["holdout_max_abs_err"], 0.0)

    def test_lens1_factorisation_and_no_cheat_keys(self) -> None:
        self.assertEqual(exact_prime_factors(2 ** 8 - 3 ** 5), ((13, 1),))
        self.assertEqual(exact_prime_factors(2 ** 19 - 3 ** 12), ((23, 1), (311, 1)))
        feats = extract_diophantine_lens_features((1, 2, 1, 2, 2))
        self.assertEqual(tuple(sorted(feats.keys())), tuple(sorted(LENS1_FEATURE_NAMES)))
        forbidden = frozenset(("c", "D", "C_num", "x0_num", "x0_den", "d_over_gcd"))
        self.assertFalse(bool(forbidden & frozenset(feats.keys())))

    def test_planted_benchmark_2_lens1_diophantine_separation(self) -> None:
        sb = build_lens1_diophantine_benchmark()
        t_tr = tuple(filter(lambda x: x.role == "target", sb.instances))
        w_tr = tuple(filter(lambda x: x.role == "adversarial_twin", sb.instances))
        t_ho = tuple(filter(lambda x: x.role == "holdout_target", sb.instances))
        w_ho = tuple(filter(lambda x: x.role == "holdout_twin", sb.instances))
        from proof_lab.twin_world_cegis import TwinWorldSandbox
        sb_tr = TwinWorldSandbox("planted_lens1", "planted_lens1", t_tr + w_tr)
        rep = eliminate_feature_subspace(sb_tr, LENS1_FEATURE_NAMES, degree=1)
        self.assertFalse(rep.infeasible)
        self.assertGreater(rep.margin, 0.05)
        self.assertTrue(len(t_ho) >= 1 and len(w_ho) >= 1)

    def test_lens2_shell_counts_mahler_and_features(self) -> None:
        cnts = exact_fixed_total_shell_counts(3, 1, 2, 4)
        # Compositions of 4 into 2 parts: (1,3), (2,2), (3,1) -> total 3
        self.assertEqual(sum(cnts), 3)
        self.assertEqual(sum(map(lambda i: cnts[i], filter(lambda r: r % 3 == 0, range(len(cnts))))), 0)
        vals = (Fraction(1, 1), Fraction(3, 1), Fraction(6, 1), Fraction(10, 1))
        mc = mahler_coefficients_q(vals, max_k=3)
        self.assertEqual(mc, (Fraction(1, 1), Fraction(2, 1), Fraction(1, 1), Fraction(0, 1)))
        f_p3 = extract_spectral_mahler_features(3, 1, 1.0, n=3)
        f_p5 = extract_spectral_mahler_features(5, 1, 0.6509186417, n=2)
        self.assertEqual(tuple(sorted(f_p3.keys())), tuple(sorted(LENS2_FEATURE_NAMES)))
        self.assertGreater(f_p3["transfer_sv_ratio"], 0.0)
        self.assertGreater(f_p5["transfer_sv_ratio"], 0.0)

    def test_planted_benchmark_3_adaptive_certtree_exact_sound(self) -> None:
        rep4 = run_adaptive_certtree_bellman(p=5, c=1, target_level_b=4, max_iters=32, exact_verify=True)
        rep5 = run_adaptive_certtree_bellman(p=5, c=1, target_level_b=5, max_iters=40, exact_verify=True)
        self.assertTrue(rep4.cert_verified_exact)
        self.assertEqual(rep4.total_hit_classes_checked, 100)
        self.assertTrue(rep5.cert_verified_exact)
        self.assertEqual(rep5.total_hit_classes_checked, 500)
        self.assertGreater(rep5.certified_rho_float, 0.53)
        self.assertTrue(rep5.frozen_p3_a2_ok)
        self.assertTrue(rep5.frozen_p5_a1_ok)
        self.assertGreaterEqual(rep5.float_estimate_rho, rep5.uniform_baseline_rho - 1e-6)

    def test_lens1_val_div_ratio_non_degenerate(self) -> None:
        from proof_lab.nonlocal_diophantine import build_lens1_wall1c_dataset
        _t1, _w1, xt1, _xw1, _t1h, _w1h, _xt1h, _xw1h = build_lens1_wall1c_dataset()
        idx_mean = LENS1_FEATURE_NAMES.index("val_div_ratio_mean")
        self.assertTrue(any(map(lambda row: abs(row[idx_mean]) > 1e-9, xt1)))

    def test_lens3_sum_product_gauge_invariance_and_mellin(self) -> None:
        xs = (5, 7, 11, 13, 19, 23, 29)
        f1 = extract_sum_product_features(xs)
        f9 = extract_sum_product_features(tuple(map(lambda x: 9 * x, xs)))
        f49 = extract_sum_product_features(tuple(map(lambda x: 49 * x, xs)))
        err9 = max(map(lambda k: abs(f1[k] - f9[k]), LENS3_SP_FEATURE_NAMES))
        err49 = max(map(lambda k: abs(f1[k] - f49[k]), LENS3_SP_FEATURE_NAMES))
        self.assertEqual(err9, 0.0)
        self.assertEqual(err49, 0.0)
        fm = extract_signed_mellin_features(3, 1, t_len=8)
        self.assertEqual(tuple(sorted(fm.keys())), tuple(sorted(LENS3_MELLIN_FEATURE_NAMES)))
        self.assertGreaterEqual(fm["signed_mellin_cancel_t1"], 0.0)
        self.assertLessEqual(fm["signed_mellin_cancel_t1"], 1.0 + 1e-9)

    def test_cli_nonlocal_subcommands_schema(self) -> None:
        def _run_cli(argv: tuple) -> dict:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            return json.loads(buf.getvalue())

        nf = _run_cli(("nonlocal-farkas", "--wall", "wall2", "--certtree-level-b", "2"))
        self.assertFalse(nf["collatz_conjecture_closed"])
        self.assertEqual(len(nf["outcomes"]), 1)
        lm = _run_cli(("lll-mine", "--mode", "benchmarks"))
        self.assertTrue(lm["planted_benchmarks"]["all_passed"])
        ev = _run_cli(("evolve-nonlocal", "--wall", "wall3", "--rounds", "2", "--evals", "20", "--seed", "7"))
        self.assertFalse(ev["collatz_conjecture_closed"])
        self.assertEqual(ev["total_evaluated"], 40)


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_nonlocal_v070.py | Approved | 2027-01-02
