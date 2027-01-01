"""End-to-end verification tests for `proof-falsification-lab` `v0.4.0` open-shelf engine."""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import pathlib
import unittest

from proof_lab import (
    CandidateInvariant,
    HandleSynthesisEngine,
    PaperGateAuditor,
    audit_python_ast,
    build_bridge_ladders,
    build_calibration_theorem_cards,
    build_erdos470_calibration_candidates,
    build_erdos470_twin_sandbox,
    build_wall1c_calibration_candidates,
    build_wall1c_micro_context,
    build_wall1c_twin_sandbox,
    build_wall2_micro_context,
    cli,
    distil_from_report_dict,
    distil_from_twin_verdict,
    emit_literature_query_plans,
    exact_is_pseudoperfect,
    exact_syracuse_cycle_rational,
    get_benchmark_context,
    get_bridge_ladder,
    run_twin_calibration,
    synthesise_hybrid_bridges,
    test_card_against_regime,
)


class TestPhase1MicroMorphismHybrids(unittest.TestCase):
    """Gate G-P1: verify fine-grained Wall 1C & Wall 2 micro-synthesis and Wall 3 parity."""

    def test_wall3_p3_a1_preserves_exact_sat_parity(self) -> None:
        eng, reg, handles = get_benchmark_context("p3_a1")
        rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=4)
        self.assertEqual(rep.base_report.status, "SAT")
        self.assertEqual(len(rep.base_report.sat_pipelines), 2)

    def test_wall1c_micro_unsat_and_surfaces_clean_1_bridge_seams(self) -> None:
        eng, reg, handles = build_wall1c_micro_context()
        rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=6)
        self.assertEqual(rep.base_report.status, "UNSAT")
        self.assertEqual(len(rep.base_report.sat_pipelines), 0)
        self.assertGreaterEqual(len(rep.near_sat_bridges), 3)
        seams = frozenset(map(lambda b: (b.from_state, b.to_state), rep.near_sat_bridges))
        self.assertIn(("DIVISIBILITY_COUPLED_CORE", "UNIVERSAL_NO_CYCLES"), seams)
        self.assertIn(("HALO_RESIDUAL_3P63PCT", "UNIVERSAL_NO_CYCLES"), seams)
        self.assertIn(("APERIODIC_HMIN2_CORE", "UNIVERSAL_NO_CYCLES"), seams)
        # Verify the positivity prefix already discharged Wall I sign symmetry
        div_bridge = next(
            filter(lambda b: b.from_state == "DIVISIBILITY_COUPLED_CORE", rep.near_sat_bridges)
        )
        self.assertNotIn("H_W1C_SIGN_SYMMETRY", div_bridge.handles_discharged_by_bridge)
        self.assertIn("H_W1C_REGIMEB_HMIN2", div_bridge.handles_discharged_by_bridge)

    def test_wall2_micro_separates_effective_prose_and_full_pincer(self) -> None:
        eng_e, reg_e, h_e = build_wall2_micro_context("wall2_micro_eff")
        rep_e = synthesise_hybrid_bridges(eng_e, reg_e, h_e, max_len=6)
        self.assertEqual(rep_e.base_report.status, "UNSAT")
        seams_e = frozenset(map(lambda b: (b.from_state, b.to_state), rep_e.near_sat_bridges))
        self.assertIn(("DECOUPLED_SCALE_CHUNKS", "BEYOND_CRAMER_00529"), seams_e)

        eng_p, reg_p, h_p = build_wall2_micro_context("wall2_micro_prose_0070")
        rep_p = synthesise_hybrid_bridges(eng_p, reg_p, h_p, max_len=7)
        self.assertEqual(rep_p.base_report.status, "SAT")
        self.assertEqual(len(rep_p.base_report.sat_pipelines), 1)

        eng_f, reg_f, h_f = build_wall2_micro_context("wall2_micro_full")
        rep_f = synthesise_hybrid_bridges(eng_f, reg_f, h_f, max_len=8, max_prefix_len=6, max_suffix_len=2)
        self.assertEqual(rep_f.base_report.status, "UNSAT")
        seams_f = frozenset(map(lambda b: (b.from_state, b.to_state), rep_f.near_sat_bridges))
        self.assertIn(("BEYOND_CRAMER_00701", "BEYOND_LUNDBERG_ONE"), seams_f)
        pincer_b = next(
            filter(lambda b: b.from_state == "BEYOND_CRAMER_00701" and b.to_state == "BEYOND_LUNDBERG_ONE", rep_f.near_sat_bridges)
        )
        self.assertEqual(pincer_b.suffix_ids, ("eljaouhari_mazur_pincer_closure",))


class TestPhase2BridgeLaddersAndPhase3LitCompiler(unittest.TestCase):
    """Gates G-P2 & G-P3: verify bridge ladders and caveat-aware external theorem cards."""

    def test_all_bridge_ladders_emit_valid_paper_gate_and_triage(self) -> None:
        auditor = PaperGateAuditor()
        ladders = build_bridge_ladders()
        self.assertGreaterEqual(len(ladders), 4)

        def _check(regime_id: str) -> bool:
            spec = get_bridge_ladder(regime_id)
            rep_block = auditor.audit(spec.to_paper_gate_submission(draft_passed=False))
            rep_pass = auditor.audit(spec.to_paper_gate_submission(draft_passed=True))
            cfg = spec.to_triage_config()
            return (
                (rep_block.verdict.value == "BLOCKED_PAPER_GATE")
                and (rep_pass.verdict.value == "PASSED")
                and (len(cfg.scales) >= 4)
            )

        self.assertTrue(all(map(_check, ("wall2_micro_eff", "wall1c_micro", "p5_twin", "erdos470_odd_weird"))))

    def test_negative_wall12_control_cards_auto_block(self) -> None:
        cards = build_calibration_theorem_cards()
        eng_p5, reg_p5, h_p5 = get_benchmark_context("p5_twin")
        for_p5 = ("eberhard_varju_2021", "breuillard_varju_2019", "bgk_dibenedetto_2020")
        audits_p5 = tuple(map(lambda cid: test_card_against_regime(cards[cid], eng_p5, reg_p5, h_p5), for_p5))
        self.assertTrue(all(map(lambda a: (not a.precond_passed) and (not a.turned_unsat_to_sat), audits_p5)))

        eng_w2e, reg_w2e, h_w2e = build_wall2_micro_context("wall2_micro_eff")
        maynard_audit = test_card_against_regime(cards["maynard_2019_riesz"], eng_w2e, reg_w2e, h_w2e)
        self.assertFalse(maynard_audit.precond_passed)
        self.assertFalse(maynard_audit.turned_unsat_to_sat)
        subspace_on_eff = test_card_against_regime(cards["rstation_102_subspace_card"], eng_w2e, reg_w2e, h_w2e)
        self.assertFalse(subspace_on_eff.precond_passed)
        self.assertFalse(subspace_on_eff.turned_unsat_to_sat)

    def test_positive_control_cards_flip_unsat_to_sat(self) -> None:
        cards = build_calibration_theorem_cards()
        eng_p3, reg_p3, h_p3 = get_benchmark_context("p3_a1")
        stripped = HandleSynthesisEngine(
            tuple(
                filter(
                    lambda m: m.morphism_id
                    not in ("injective_multipath_l1_to_linf_kernel", "fixed_total_conditioned_l1_to_linf_kernel"),
                    eng_p3.morphisms,
                )
            )
        )
        ej_audit = test_card_against_regime(cards["eljaouhari_2026_packing_card"], stripped, reg_p3, h_p3)
        self.assertEqual(ej_audit.baseline_status, "UNSAT")
        self.assertEqual(ej_audit.augmented_status, "SAT")
        self.assertTrue(ej_audit.turned_unsat_to_sat)

        # Literature query plan generation on UNSAT p5_twin
        eng_p5, reg_p5, h_p5 = get_benchmark_context("p5_twin")
        plans = emit_literature_query_plans(eng_p5.synthesise(reg_p5, h_p5), reg_p5)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].gap_morphism_id, "offcentral_shell_mixing_ABSTRACT")


class TestPhase4TwinWorldAndPhase5AutoHandle(unittest.TestCase):
    """Gates G-P4 & G-P5: exact twin-world CEGIS, auto-handle distillation, CLI, and AST."""

    def test_exact_cycle_and_pseudoperfect_arithmetic(self) -> None:
        self.assertEqual(exact_syracuse_cycle_rational(-1, (1, 2))[2], Fraction(5, 1))
        self.assertEqual(exact_syracuse_cycle_rational(-1, (1, 1, 1, 2, 1, 1, 4))[2], Fraction(17, 1))
        self.assertEqual(exact_syracuse_cycle_rational(5, (1, 1, 3))[2], Fraction(19, 1))
        self.assertEqual(exact_syracuse_cycle_rational(5, (1, 2, 2))[2], Fraction(23, 1))
        self.assertEqual(exact_syracuse_cycle_rational(1, (1, 2, 2))[2], Fraction(23, 5))
        self.assertFalse(exact_is_pseudoperfect(70))
        self.assertFalse(exact_is_pseudoperfect(836))
        self.assertTrue(exact_is_pseudoperfect(945))
        self.assertTrue(exact_is_pseudoperfect(12))

    def test_wall1c_6_bad_invariants_killed_and_erdos470_positive_promoted(self) -> None:
        w1_rep = run_twin_calibration("collatz_wall1c")
        self.assertEqual(w1_rep.total_screened, 6)
        self.assertEqual(w1_rep.survived_count, 0)
        self.assertEqual(w1_rep.killed_count, 6)

        e4_rep = run_twin_calibration("erdos470")
        self.assertEqual(e4_rep.total_screened, 2)
        self.assertEqual(e4_rep.survived_count, 1)
        self.assertEqual(e4_rep.killed_count, 1)
        surv = tuple(filter(lambda v: v.promoted_morphism_ready, e4_rep.verdicts))
        self.assertEqual(surv[0].invariant_id, "good_abundant_non_pseudoperfect_cert")

    def test_unflagged_c_eq_1_and_cutoff_cheats_caught_at_runtime(self) -> None:
        sandbox = build_wall1c_twin_sandbox()
        unflagged_c1 = CandidateInvariant(
            invariant_id="unflagged_raw_c_eq_1",
            title="Unflagged c == 1 Constant Anchor Cheat",
            family_tag="gauge_cheat",
            handle_tags=("H_W1C_SIGN_SYMMETRY",),
            eval_score=lambda inst: 1.0 if int(inst.payload.get("c", 0)) == 1 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
            uses_raw_constant_cheat=False,
        )
        unflagged_cutoff = CandidateInvariant(
            invariant_id="unflagged_xmin_cutoff",
            title="Unflagged x_0 < 100 Cutoff Cheat",
            family_tag="finite_cutoff_cheat",
            handle_tags=("H_W1C_DIRICHLET_ENTROPY",),
            eval_score=lambda inst: 1.0 if float(inst.payload.get("x0_float", 0.0)) < 100.0 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
            uses_height_cutoff_cheat=False,
        )
        rep = sandbox.screen_batch((unflagged_c1, unflagged_cutoff))
        self.assertEqual(rep.killed_count, 2)
        self.assertTrue(all(map(lambda v: v.status == "KILLED_GAUGE_CHEAT" and v.gauge_cheat_detected, rep.verdicts)))

    def test_auto_handle_distillation_promotes_novel_and_skips_redundant(self) -> None:
        w1_rep = build_wall1c_twin_sandbox().screen_batch(build_wall1c_calibration_candidates())
        eng, reg, handles = build_wall1c_micro_context()
        first_kill = w1_rep.verdicts[0]
        novel = distil_from_twin_verdict(first_kill, eng, reg, handles, existing_handle_ids=())
        self.assertEqual(novel.decision, "PROMOTE_NEW_HANDLE")
        self.assertGreater(novel.marginal_bits, 0.0)
        self.assertIn("### `DE-NEXT`:", novel.dead_end_markdown)

        red = distil_from_twin_verdict(first_kill, eng, reg, handles, existing_handle_ids=first_kill.handle_tags)
        self.assertEqual(red.decision, "REDUNDANT_SKIP")
        self.assertTrue(red.is_redundant)
        self.assertEqual(red.dead_end_markdown, "")

        e4_rep = build_erdos470_twin_sandbox().screen_batch(build_erdos470_calibration_candidates())
        eng_e, reg_e, h_e = get_benchmark_context("erdos470_odd_weird")
        gen = distil_from_report_dict(
            {"hypothesis_name": "foil_demo", "verdict": "FALSIFIED", "killed_by": ["n_945"]},
            inferred_handle_ids=("H_E470_ABUNDANT_PSEUDOPERFECT_FOIL",),
            engine=eng_e,
            regime=reg_e,
            handles=h_e,
            existing_handle_ids=(),
        )
        self.assertEqual(gen.decision, "PROMOTE_NEW_HANDLE")
        surv_dec = distil_from_twin_verdict(e4_rep.verdicts[1], eng_e, reg_e, h_e, existing_handle_ids=())
        self.assertEqual(surv_dec.decision, "SURVIVED_PROMOTE_MORPHISM")

    def test_v040_cli_commands_and_zero_loop_ast_budget(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            codes = (
                cli.main(["micro-synth", "--regime", "wall1c_micro"]),
                cli.main(["bridge-ladder", "--regime", "wall2_micro_eff"]),
                cli.main(["lit-spec", "--regime", "p5_twin"]),
                cli.main(["lit-spec", "--regime", "p5_twin", "--card", "eberhard_varju_2021"]),
                cli.main(["twin-sieve", "--domain", "collatz_wall1c"]),
                cli.main(["auto-handle", "--domain", "erdos470"]),
            )
        self.assertEqual(codes, (0, 0, 0, 0, 0, 0))
        root = pathlib.Path(__file__).resolve().parents[1]
        errs = audit_python_ast(
            (root / "src", root / "tests", root / "examples"),
            max_lines=500,
            forbid_em_dash=True,
            watermark_token="# APAF Bioinformatics |",
        )
        self.assertEqual(errs, (), f"AST/line violations: {errs}")


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_open_shelf_v040.py | Approved | 2027-01-01
