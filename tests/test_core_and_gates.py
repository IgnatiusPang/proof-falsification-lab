"""Unit tests for `core`, `paper_gate`, `foil_gate`, `rapid_triage`, and `dead_end_ledger`."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from proof_lab import (
    DEFAULT_PAPER_GATES,
    DeadEndEntry,
    DeadEndLedger,
    ExperimentRecord,
    ExperimentRegistry,
    FoilCase,
    FoilGate,
    GateAnswer,
    Hypothesis,
    PaperGateAuditor,
    PaperGateSubmission,
    ProbeResult,
    RapidTriageConfig,
    RapidTriageRunner,
    TriageHypothesisSpec,
    TriageMetric,
    TriageVerdict,
    Verdict,
    init_empty_catalogue,
    mean_float,
    sample_seeded,
)


class _SignHyp(Hypothesis[int]):
    @property
    def name(self) -> str:
        return "forbid_negative"

    def forbids(self, item: int) -> bool:
        return item < 0


class _AlwaysFalseHyp(Hypothesis[int]):
    @property
    def name(self) -> str:
        return "blind"

    def forbids(self, item: int) -> bool:
        return False


class TestCoreAndGates(unittest.TestCase):
    def test_core_registry_and_helpers(self) -> None:
        r1 = ExperimentRecord("E1", "batch1", "mod1", "Analyzer1", symbolic_mode="m1", symbolic_engine_cls="Eng1")
        r2 = ExperimentRecord("E2", "batch2", "mod2", "Analyzer2")
        reg = ExperimentRegistry().register(r1).register(r2)
        self.assertEqual(reg.batch_names(), ("batch1", "batch2"))
        self.assertEqual(reg.symbolic_modes(), ("m1",))
        self.assertEqual(reg.by_batch("batch1"), r1)
        self.assertEqual(reg.by_symbolic_mode("m1"), r1)
        self.assertIsNone(reg.by_batch("missing"))
        with self.assertRaises(ValueError):
            reg.register(r1)

        pr = ProbeResult("demo", Verdict.FALSIFIED, "exact", 42, {"k": 1}, ({"x": 2},))
        parsed = json.loads(pr.to_json())
        self.assertEqual(parsed["verdict"], "FALSIFIED")
        self.assertIn("DE-0001", pr.to_dead_end_skeleton("DE-0001"))

        self.assertEqual(mean_float(()), 0.0)
        self.assertAlmostEqual(mean_float((1.0, 2.0, 3.0)), 2.0)
        self.assertEqual(sample_seeded((1, 2, 3), 5), (1, 2, 3))
        sub = sample_seeded(tuple(range(20)), 5, seed=7, preserve_order=True)
        self.assertEqual(len(sub), 5)
        self.assertEqual(list(sub), sorted(sub))

    def test_paper_gate_pass_block_and_missing_rationale(self) -> None:
        aud = PaperGateAuditor()
        ws = aud.render_worksheet_markdown("2026-12-21")
        self.assertIn("G1_foil_asymmetry", ws)
        self.assertIn("APAF Bioinformatics", ws)

        good_answers = tuple(map(lambda q: GateAnswer(q.gate_id, True, f"Verified {q.gate_id}"), DEFAULT_PAPER_GATES))
        rep_ok = aud.audit(PaperGateSubmission("C1", "Good", "math", "claim", good_answers))
        self.assertEqual(rep_ok.verdict, Verdict.PASSED)
        self.assertEqual(rep_ok.blocked_gates, ())

        missing_rat = (GateAnswer(DEFAULT_PAPER_GATES[0].gate_id, True, "   "),) + good_answers[1:]
        rep_nr = aud.audit(PaperGateSubmission("C2", "NoRat", "math", "claim", missing_rat))
        self.assertEqual(rep_nr.verdict, Verdict.BLOCKED_PAPER_GATE)
        self.assertEqual(rep_nr.missing_rationale_gates, ("G1_foil_asymmetry",))

        rep_blk = aud.audit(PaperGateSubmission("C3", "Blocked", "math", "claim", ()))
        self.assertEqual(rep_blk.verdict, Verdict.BLOCKED_PAPER_GATE)
        self.assertEqual(len(rep_blk.blocked_gates), 6)

    def test_foil_gate_primitive_and_scaled(self) -> None:
        cases = (
            FoilCase("pos", "target", 5, expected_forbid=False, is_primitive=True),
            FoilCase("neg_prim", "sign", -1, expected_forbid=True, is_primitive=True),
            FoilCase("neg_scaled", "scaled", -9, expected_forbid=True, is_primitive=False),
        )
        gate = FoilGate(cases)
        rep_ok = gate.screen(_SignHyp())
        self.assertEqual(rep_ok.verdict, Verdict.PASSED)
        self.assertEqual(rep_ok.primitive_summary, {"total": 2, "passed": 2, "failed": 0})
        self.assertEqual(rep_ok.scaled_summary, {"total": 1, "passed": 1, "failed": 0})

        rep_bad = gate.screen(_AlwaysFalseHyp())
        self.assertEqual(rep_bad.verdict, Verdict.FALSIFIED)
        self.assertEqual(rep_bad.killed_by, ("neg_prim", "neg_scaled"))

    def test_rapid_triage_all_kill_modes(self) -> None:
        specs = (
            TriageHypothesisSpec(
                "H_COLLAPSE", "A", "norm collapsed", False, "greater",
                lambda s: TriageMetric(s, 1.0, 0.0, 0.0, 1.0, {}),
            ),
            TriageHypothesisSpec(
                "H_FOIL_TIE", "A", "foil equals target", True, "greater",
                lambda s: TriageMetric(s, 0.5, 0.5, 0.1, 0.5, {}),
            ),
            TriageHypothesisSpec(
                "H_FOIL_REV", "B", "foil exceeds target at largest scale", True, "greater",
                lambda s: TriageMetric(s, 0.5, 0.2 if s < 10 else 0.9, 0.1, 0.5, {}),
            ),
            TriageHypothesisSpec(
                "H_NULL", "B", "does not beat null", True, "greater",
                lambda s: TriageMetric(s, 0.2, 0.0, 0.3, 0.2, {}),
            ),
            TriageHypothesisSpec(
                "H_SLOPE", "C", "closing null margin", True, "greater",
                lambda s: TriageMetric(s, 1.0 - 0.05 * s, 0.0, 0.1, 0.5, {}),
            ),
            TriageHypothesisSpec(
                "H_CTRL", "C", "kills positive control", True, "greater",
                lambda s: TriageMetric(s, 1.0 + 0.1 * s, 0.0, 0.2, 0.5, {}),
                positive_control_fn=lambda: 1,
            ),
            TriageHypothesisSpec(
                "H_SURV", "C", "genuine widening invariant", True, "greater",
                lambda s: TriageMetric(s, 1.0 + 0.1 * s, 0.1, 0.2, 0.5, {"exact_viols": 0}),
            ),
            TriageHypothesisSpec(
                "H_DIAG", "A", "diagnostic metric", True, "diagnostic",
                lambda s: TriageMetric(s, float(s), 0.0, 0.0, 0.0, {}),
            ),
        )
        rep = RapidTriageRunner(RapidTriageConfig(scales=(6, 8, 10, 12))).run(specs)
        by_id = dict(map(lambda r: (r.hypothesis_id, r), rep.scoreboard))
        self.assertEqual(by_id["H_COLLAPSE"].verdict, TriageVerdict.KILLED_NORM_COLLAPSE)
        self.assertEqual(by_id["H_FOIL_TIE"].verdict, TriageVerdict.KILLED_FOIL)
        self.assertEqual(by_id["H_FOIL_REV"].verdict, TriageVerdict.KILLED_FOIL)
        self.assertLess(by_id["H_FOIL_REV"].foil_margin_last, 0.0)
        self.assertEqual(by_id["H_NULL"].verdict, TriageVerdict.KILLED_NULL)
        self.assertEqual(by_id["H_SLOPE"].verdict, TriageVerdict.KILLED_SLOPE)
        self.assertEqual(by_id["H_CTRL"].verdict, TriageVerdict.KILLED_FOIL)
        self.assertEqual(by_id["H_SURV"].verdict, TriageVerdict.SURVIVED)
        self.assertEqual(by_id["H_DIAG"].verdict, TriageVerdict.DIAGNOSTIC_ONLY)
        self.assertEqual(rep.survived_count, 1)
        self.assertEqual(rep.exact_viols, 0)

    def test_dead_end_ledger_append_sync_and_taxonomy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p_main = root / "DEAD_ENDS_CATALOGUE.md"
            p_mir = root / "mirror" / "DEAD_ENDS_CATALOGUE.md"
            init_empty_catalogue(p_main, "demo-proj")
            ledger = DeadEndLedger(p_main)
            self.assertEqual(ledger.next_id(), "DE-0001")

            e1 = DeadEndEntry("DE-0001", "Fourier Parseval floor", idea="abs bound", kill_mechanism="0.5 floor")
            e2 = DeadEndEntry("DE-0002", "Floating LP phantom", idea="tube LP", kill_mechanism="Farkas failed")
            ledger.append_entry(e1, mirror_paths=(p_mir,))
            ledger.append_entry(e2, mirror_paths=(p_mir,))
            self.assertEqual(ledger.next_id(), "DE-0003")
            self.assertEqual(ledger.duplicate_headings(), ())
            self.assertTrue(bool(ledger.check_mirror_sync(p_mir)["in_sync"]))
            with self.assertRaises(ValueError):
                ledger.append_entry(e1)

            counts = dict(ledger.taxonomy_counts())
            self.assertEqual(counts["Spectral & Fourier"], 1)
            self.assertEqual(counts["Convex LP/SDP & Duals"], 1)
            self.assertIn("**Total** | **2**", ledger.format_taxonomy_markdown())


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_core_and_gates.py | Approved | 2026-12-21
