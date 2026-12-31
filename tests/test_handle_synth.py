"""Unit tests for `handle_corpus`, `handle_synth`, `handle_benchmarks`, and CLI."""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest

from proof_lab import (
    AsymptoticRate,
    HandleSynthesisEngine,
    audit_python_ast,
    build_measure_floor_morphisms,
    build_wall3_handles,
    build_wall3_regimes,
    cli,
    get_benchmark_context,
    parse_dead_end_catalogue,
    parse_wall3_family_ledger,
    run_benchmark_suite,
    run_single_benchmark,
)


class TestAsymptoticRateAlgebra(unittest.TestCase):
    """Verify exact asymptotic rate composition and summability rules."""

    def test_superpoly_beats_sqrt_d(self) -> None:
        r_mix = AsymptoticRate(poly_deg=-10.0, label="d^(-10)")
        r_pack = AsymptoticRate(poly_deg=0.5, label="sqrt(d)")
        prod = r_mix.compose(r_pack)
        self.assertTrue(prod.is_summable())
        self.assertAlmostEqual(prod.poly_deg, -9.5)

    def test_exp_kl_beats_subexp_sb729(self) -> None:
        r_sb729 = AsymptoticRate(subexp_coeff=-0.12, subexp_power=5.0 / 3.0, label="SB729")
        r_kl = AsymptoticRate(exp_rate=math.log(1.11017), poly_deg=0.5, label="p5_kl")
        prod = r_sb729.compose(r_kl)
        self.assertFalse(prod.is_summable())
        self.assertFalse(prod.is_bounded_or_decaying())
        self.assertIn("exp(+0.10451*d)", prod.dominant_summary())

    def test_subexp_sb729_beats_poly_sqrt_d(self) -> None:
        r_sb729 = AsymptoticRate(subexp_coeff=-0.12, subexp_power=5.0 / 3.0, label="SB729")
        r_shell = AsymptoticRate(poly_deg=0.5, label="sqrt(d)")
        prod = r_sb729.compose(r_shell)
        self.assertTrue(prod.is_summable())

    def test_constant_cap_never_summable(self) -> None:
        r_cap = AsymptoticRate(constant_cap=0.8071, label="rho_B")
        self.assertFalse(r_cap.is_summable())


class TestWall3BackTestAndGeneralisation(unittest.TestCase):
    """Verify leak-free Wall 3 recovery, ablation, MUS, and cross-domain portability."""

    def test_p3_a1_recovers_both_2026_closing_architectures_only(self) -> None:
        rep = run_single_benchmark("p3_a1")
        self.assertEqual(rep.status, "SAT")
        self.assertEqual(len(rep.sat_pipelines), 2)
        paths = frozenset(map(lambda p: p.morphism_ids, rep.sat_pipelines))
        self.assertIn(
            (
                "fourier_decay_to_l1_mixing",
                "injective_multipath_l1_to_linf_kernel",
                "multiscale_summable_telescoping",
            ),
            paths,
        )
        self.assertIn(
            (
                "central_shell_local_clt_mixing",
                "fixed_total_conditioned_l1_to_linf_kernel",
                "multiscale_summable_telescoping",
            ),
            paths,
        )
        # Every one of the 5 handles must carry positive marginal bits over type-valid space.
        zero_bit_handles = tuple(
            filter(lambda a: a.marginal_bits_type <= 0.0, rep.ablation)
        )
        self.assertEqual(len(zero_bit_handles), 0)

    def test_f2a_p3_subcrit_unsat_and_identifies_two_corridors(self) -> None:
        rep = run_single_benchmark("p3_subcrit")
        self.assertEqual(rep.status, "UNSAT")
        self.assertTrue(len(rep.minimal_unsat_core) >= 1)
        miss_ids = frozenset(map(lambda m: m.morphism_id, rep.missing_primitives))
        self.assertIn("l2_arithmetic_covering_smoothing_ABSTRACT", miss_ids)
        self.assertIn("offcentral_shell_mixing_ABSTRACT", miss_ids)

    def test_f2b_p5_twin_unsat_and_eliminates_l2_corridor(self) -> None:
        rep = run_single_benchmark("p5_twin")
        self.assertEqual(rep.status, "UNSAT")
        miss_ids = frozenset(map(lambda m: m.morphism_id, rep.missing_primitives))
        self.assertNotIn("l2_arithmetic_covering_smoothing_ABSTRACT", miss_ids)
        self.assertEqual(miss_ids, frozenset(("offcentral_shell_mixing_ABSTRACT",)))

    def test_wall2_separates_prose_effective_and_lundberg_one(self) -> None:
        ineff = run_single_benchmark("wall2_beyond_cramer_ineff")
        eff = run_single_benchmark("wall2_beyond_cramer_eff")
        lund = run_single_benchmark("wall2_beyond_lundberg_one")
        self.assertEqual(ineff.status, "SAT")
        self.assertEqual(eff.status, "UNSAT")
        self.assertEqual(lund.status, "UNSAT")
        self.assertEqual(
            frozenset(map(lambda m: m.morphism_id, eff.missing_primitives)),
            frozenset(("effective_multiwindow_carry_cancel_ABSTRACT",)),
        )
        self.assertEqual(
            frozenset(map(lambda m: m.morphism_id, lund.missing_primitives)),
            frozenset(("plus1_asymmetric_orbit_closure_ABSTRACT",)),
        )

    def test_wall1c_unsat_with_exact_missing_primitive(self) -> None:
        rep = run_single_benchmark("wall1c_positive_cycles")
        self.assertEqual(rep.status, "UNSAT")
        self.assertEqual(len(rep.sat_pipelines), 0)
        self.assertEqual(
            frozenset(map(lambda m: m.morphism_id, rep.missing_primitives)),
            frozenset(("non_modular_positivity_carry_coupling_ABSTRACT",)),
        )

    def test_erdos470_portability_recovers_tier1_architectures(self) -> None:
        odd_w = run_single_benchmark("erdos470_odd_weird")
        prim_w = run_single_benchmark("erdos470_prim_weird")
        self.assertEqual(odd_w.status, "SAT")
        self.assertEqual(prim_w.status, "SAT")
        self.assertEqual(
            odd_w.sat_pipelines[0].morphism_ids,
            ("euler_product_support_pruning", "subset_sum_pseudoperfect_cert"),
        )
        self.assertEqual(
            prim_w.sat_pipelines[0].morphism_ids,
            ("prime_gap_semi_primitive_2kpq",),
        )


class TestCorpusParserRedundancyAndHygiene(unittest.TestCase):
    """Verify corpus splitting, `0`-bit alarm, CLI entrypoints, and zero-loop AST."""

    def test_synthetic_ledger_split_and_redundancy_alarm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "ledger.json"
            payload = {
                "families": {
                    "W3-FamA-Bellman": {
                        "status": "RETIRED",
                        "de_ids": ["DE-0386"],
                        "kill_summary": "Fixed-horizon Bellman Sinkhorn saturation.",
                    },
                    "W3-FamB-Martingale": {
                        "status": "RETIRED",
                        "de_ids": ["DE-0412"],
                        "kill_summary": "Ultrametric Muckenhoupt SB #677 martingale blindness.",
                    },
                    "W3-FamC-MartingaleRepeat": {
                        "status": "ACTIVE",
                        "de_ids": ["DE-0460"],
                        "kill_summary": "Ultrametric VMO martingale repeat.",
                    },
                    "W3-FamD-PostCutoff": {
                        "status": "RETIRED",
                        "de_ids": ["DE-0680"],
                        "kill_summary": "Eberhard-Varju prime-power Fourier barrier.",
                    },
                    "W3-FamE-ActiveUnkilled": {
                        "status": "ACTIVE",
                        "de_ids": [],
                        "kill_summary": "Off-central fixed-total shell.",
                    },
                }
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            split = parse_wall3_family_ledger(p, cutoff_de=623)
            self.assertEqual(split.total_records, 5)
            self.assertEqual(split.pre_cutoff_killed, 3)
            self.assertEqual(split.post_cutoff_killed, 1)
            self.assertEqual(split.active_unkilled, 1)
            self.assertEqual(split.unmatched_count, 0)

            eng = HandleSynthesisEngine(build_measure_floor_morphisms())
            pre = tuple(filter(lambda r: r.epoch == "pre_cutoff", split.records))
            curve = eng.chronological_information_curve(
                build_wall3_regimes()["p3_a1"],
                pre,
                build_wall3_handles(),
            )
            self.assertEqual(curve["informative_family_count"], 2)
            self.assertEqual(curve["zero_bit_redundant_count"], 1)

            alarm = eng.check_redundancy_alarm(
                build_wall3_regimes()["p3_a1"],
                candidate_handle_ids=("H1_ABSTRACT_MARTINGALE_L2_BMO",),
                existing_handle_ids=("H1_ABSTRACT_MARTINGALE_L2_BMO",),
                handles=build_wall3_handles(),
            )
            self.assertTrue(alarm["alarm_triggered"])

    def test_catalogue_parser_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat = pathlib.Path(tmp) / "DE.md"
            cat.write_text(
                "### `DE-0400`: W3-Q1 Kakutani Pole\n### `DE-0670`: Fallback 2A Cramer\n### `DE-0682`: Wall 1C Positivity\n",
                encoding="utf-8",
            )
            res = parse_dead_end_catalogue(cat, cutoff_de=623)
            self.assertEqual(res["total_headings"], 3)
            self.assertEqual(res["max_de_num"], 682)

        self.assertEqual(cli.main(["handle-synth", "--regime", "p3_a1"]), 0)
        self.assertEqual(cli.main(["handle-ablation", "--regime", "p3_a1"]), 0)
        self.assertEqual(
            cli.main(
                [
                    "handle-redundancy",
                    "--regime",
                    "p3_a1",
                    "--candidate",
                    "H1_ABSTRACT_MARTINGALE_L2_BMO",
                    "--existing",
                    "H1_ABSTRACT_MARTINGALE_L2_BMO",
                ]
            ),
            1,
        )
        # Non-Collatz regime (Erdos #470) novelty vs. 0-bit redundancy alarm
        self.assertEqual(
            cli.main(
                [
                    "handle-redundancy",
                    "--regime",
                    "erdos470_odd_weird",
                    "--candidate",
                    "H_E470_ABUNDANT_PSEUDOPERFECT_FOIL",
                    "--existing",
                    "",
                ]
            ),
            0,
        )
        self.assertEqual(
            cli.main(
                [
                    "handle-redundancy",
                    "--regime",
                    "erdos470_odd_weird",
                    "--candidate",
                    "H_E470_ABUNDANT_PSEUDOPERFECT_FOIL",
                    "--existing",
                    "H_E470_ABUNDANT_PSEUDOPERFECT_FOIL",
                ]
            ),
            1,
        )
        eng_w1, reg_w1, h_w1 = get_benchmark_context("wall1c_positive_cycles")
        self.assertEqual(reg_w1.domain, "wall1c_cycles")
        self.assertGreaterEqual(len(h_w1), 6)
        self.assertEqual(eng_w1.synthesise(reg_w1, h_w1).status, "UNSAT")
        with tempfile.TemporaryDirectory() as tmp2:
            lp = pathlib.Path(tmp2) / "w3_ledger.json"
            lp.write_text(
                json.dumps(
                    {
                        "families": {
                            "W3-Seed": {
                                "status": "RETIRED",
                                "de_ids": ["DE-0412"],
                                "kill_summary": "SB #677 Muckenhoupt martingale.",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                cli.main(
                    [
                        "handle-redundancy",
                        "--regime",
                        "p5_twin",
                        "--candidate",
                        "H1_ABSTRACT_MARTINGALE_L2_BMO",
                        "--ledger",
                        str(lp),
                    ]
                ),
                1,
            )

    def test_new_modules_pass_zero_loop_ast_audit(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        targets = (
            root / "src" / "proof_lab" / "handle_corpus.py",
            root / "src" / "proof_lab" / "handle_types.py",
            root / "src" / "proof_lab" / "handle_synth.py",
            root / "src" / "proof_lab" / "domains" / "handle_wall3.py",
            root / "src" / "proof_lab" / "domains" / "handle_benchmarks.py",
            root / "src" / "proof_lab" / "cli.py",
            pathlib.Path(__file__).resolve(),
        )
        errs = audit_python_ast(targets, max_lines=500, forbid_em_dash=True, watermark_token="APAF Bioinformatics")
        self.assertEqual(errs, ())


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_handle_synth.py | Approved | 2027-01-01
