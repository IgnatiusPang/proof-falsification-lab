"""Unit tests for post-`SB #765` Wall 3 `F2-A` / `F2-B` micro-morphism seams (`v0.4.3`)."""

from __future__ import annotations

import unittest

from proof_lab.cli_handle import list_micro_regime_ids
from proof_lab.domains.handle_benchmarks import run_single_benchmark
from proof_lab.domains.wall3_micro import build_wall3_micro_context
from proof_lab.micro_morphisms import synthesise_hybrid_bridges


class TestWall3MicroSB763To765(unittest.TestCase):
    """Verify `SB #763`--`#765` feedback loop yields exact `1-Bridge-Away` seams."""

    def test_pre_wave50_p3_a1_backtest_unchanged(self) -> None:
        rep = run_single_benchmark("p3_a1", max_len=4)
        self.assertEqual(rep.status, "SAT")
        self.assertEqual(len(rep.sat_pipelines), 2)
        self.assertEqual(rep.total_type_valid_proved, 25)

    def test_wall3_micro_regimes_registered_in_cli(self) -> None:
        regimes = list_micro_regime_ids()
        self.assertIn("wall3_f2a_micro", regimes)
        self.assertIn("wall3_f2a_deep_micro", regimes)
        self.assertIn("wall3_f2b_micro", regimes)

    def test_f2a_micro_drops_to_zero_handle_five_step_near_sat_seam(self) -> None:
        eng, reg, handles = build_wall3_micro_context("wall3_f2a_micro")
        rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=6)
        self.assertEqual(rep.base_report.status, "UNSAT")
        self.assertGreater(rep.poisoned_pair_count, 0)
        self.assertGreaterEqual(len(rep.near_sat_bridges), 2)
        top_two = rep.near_sat_bridges[:2]
        top_ids = frozenset(map(lambda b: b.bridge_id, top_two))
        self.assertEqual(
            top_ids,
            frozenset(
                (
                    "BRIDGE::COARSE_FIBRE_HIGH_CONDUCTOR_TAIL->L1_CLOSE_FIXED_TOTAL",
                    "BRIDGE::COARSE_FIBRE_HIGH_CONDUCTOR_TAIL->SUMMABLE_WORST_FIBRE_DEFECTS",
                )
            ),
        )
        telescoping = tuple(
            filter(
                lambda b: b.bridge_id == "BRIDGE::COARSE_FIBRE_HIGH_CONDUCTOR_TAIL->SUMMABLE_WORST_FIBRE_DEFECTS",
                top_two,
            )
        )[0]
        self.assertEqual(telescoping.handles_discharged_by_bridge, ())
        self.assertEqual(telescoping.total_proved_steps, 5)
        self.assertEqual(
            telescoping.prefix_ids,
            (
                "sb763_zero_jacobian_shell_disintegration",
                "sb763_coset_orthog_and_n2_anticlustering",
                "sb764_same_coset_cross_and_projected_parseval",
                "sb765_coarse_fibre_weighted_parseval",
            ),
        )
        self.assertEqual(telescoping.suffix_ids, ("sb765_all_depth_coarse_fibre_telescoping",))

    def test_f2a_deep_micro_exposes_postnikov_two_step_and_telescoping_seams(self) -> None:
        eng, reg, handles = build_wall3_micro_context("wall3_f2a_deep_micro")
        rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=6)
        self.assertEqual(rep.base_report.status, "UNSAT")
        ids = tuple(map(lambda b: b.bridge_id, rep.near_sat_bridges))
        self.assertIn("BRIDGE::COARSE_FIBRE_HIGH_CONDUCTOR_TAIL->SUMMABLE_WORST_FIBRE_DEFECTS", ids)
        self.assertIn("BRIDGE::POSTNIKOV_HADAMARD_PRIMITIVE_ATLAS->SUMMABLE_WORST_FIBRE_DEFECTS", ids)
        self.assertIn("BRIDGE::PROJECTED_CONDUCTOR_STRATIFIED_SHELL->L1_CLOSE_FIXED_TOTAL", ids)

    def test_f2b_p5_twin_isolates_offcentral_same_coset_l1_mixing_seam(self) -> None:
        eng, reg, handles = build_wall3_micro_context("wall3_f2b_micro")
        rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=6)
        self.assertEqual(rep.base_report.status, "UNSAT")
        top = rep.near_sat_bridges[0]
        self.assertEqual(top.bridge_id, "BRIDGE::PROJECTED_CONDUCTOR_STRATIFIED_SHELL->L1_CLOSE_FIXED_TOTAL")
        self.assertEqual(top.handles_discharged_by_bridge, ())
        self.assertEqual(top.total_proved_steps, 4)
        ids = tuple(map(lambda b: b.bridge_id, rep.near_sat_bridges))
        self.assertNotIn("BRIDGE::COARSE_FIBRE_HIGH_CONDUCTOR_TAIL->SUMMABLE_WORST_FIBRE_DEFECTS", ids)


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_wall3_micro_v043.py | Approved | 2027-01-01
