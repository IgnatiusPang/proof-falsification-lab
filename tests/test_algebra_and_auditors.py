"""Unit tests for `exact_algebra`, `lean_auditor`, `manuscript_auditor`, `zenodo_release`, `cli`, examples, and self-AST."""

from __future__ import annotations

from fractions import Fraction
import io
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from proof_lab import (
    HAS_SCIPY,
    HAS_SYMPY,
    LeanAuditConfig,
    LeanIdentityEmitter,
    LeanKernelAuditor,
    ManuscriptAuditConfig,
    ManuscriptAuditor,
    TransferMatrixResolvent,
    VersionBumper,
    ZenodoConfig,
    audit_python_ast,
    exact_det,
    log2_rational_bounds,
    parse_axiom_log,
    png_dpi,
    rref_rank,
    solve_and_certify_lp,
    verify_exact_rat_lp_dual,
)
from proof_lab.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make_fake_png_with_dpi(dpi: int) -> bytes:
    ppm = int(round(dpi / 0.0254))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 9) + b"pHYs" + struct.pack(">IIB", ppm, ppm, 1) + b"\x00\x00\x00\x00"


class TestAlgebraAndAuditors(unittest.TestCase):
    def test_exact_linear_algebra_and_log2_bounds(self) -> None:
        rk_q, piv_q = rref_rank(((1, 2, 3), (2, 4, 6), (0, 1, 1)), 3)
        self.assertEqual(rk_q, 2)
        self.assertEqual(piv_q, (0, 1))
        rk_f5, _piv = rref_rank(((1, 2), (3, 1)), 2, mod_p=5)
        self.assertEqual(rk_f5, 1)

        self.assertEqual(exact_det(((3, 1), (2, 4))), Fraction(10, 1))
        self.assertEqual(exact_det(((1, 2, 3), (4, 5, 6), (7, 8, 9))), Fraction(0, 1))

        lo, hi = log2_rational_bounds(3, 1, prec_bits=12)
        self.assertLess(float(lo), 1.5849625007)
        self.assertGreater(float(hi), 1.5849625007)

    def test_exact_rat_farkas_dual_and_optional_scipy(self) -> None:
        cert_ok = verify_exact_rat_lp_dual((3, 2), ((1, 1), (1, 0)), (4, 2), (2, 1))
        self.assertTrue(cert_ok.certified)
        self.assertEqual(cert_ok.dual_bound, Fraction(10, 1))
        stub = LeanIdentityEmitter.emit_dual_stub("toy_lp", cert_ok)
        self.assertIn("dual_toy_lp_num : Int := 10", stub)

        cert_neg = verify_exact_rat_lp_dual((3, 2), ((1, 1), (1, 0)), (4, 2), (-1, 1))
        self.assertFalse(cert_neg.certified)
        cert_viol = verify_exact_rat_lp_dual((3, 2), ((1, 1), (1, 0)), (4, 2), (0, 0))
        self.assertFalse(cert_viol.certified)
        with self.assertRaises(ValueError):
            LeanIdentityEmitter.emit_dual_stub("bad", cert_viol)

        lp_res = solve_and_certify_lp((3, 2), ((1, 1), (1, 0)), (4, 2))
        if HAS_SCIPY:
            self.assertTrue(bool(lp_res["certified"]))
            self.assertAlmostEqual(float(lp_res["primal_float"]), 10.0, places=6)
        else:
            self.assertFalse(bool(lp_res["has_scipy"]))

    def test_transfer_matrix_resolvent(self) -> None:
        res = TransferMatrixResolvent.analyse(((1, 1), (1, 0)), label="no00", n_terms=6)
        self.assertEqual(res.exact_viols, 0)
        self.assertEqual(res.series_counts, (1, 2, 3, 5, 8, 13, 21))
        self.assertEqual(res.has_sympy, HAS_SYMPY)
        if HAS_SYMPY:
            self.assertAlmostEqual(float(res.dominant_eigenvalue or 0.0), 1.61803399, places=6)
        stub = LeanIdentityEmitter.emit_transfer_stub(res)
        self.assertIn("transfer_no00_counts", stub)

    def test_lean_kernel_auditor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "Base.lean").write_text("theorem t_base : True := trivial\n", encoding="utf-8")
            (root / "Top.lean").write_text(
                "import Base\n-- sorry in comment ignored\ntheorem t_top : True := t_base\n#print axioms t_top\n",
                encoding="utf-8",
            )
            ax_log = root / "AXIOM_AUDIT_LOG.txt"
            ax_log.write_text("'t_top' depends on axioms: [propext, Classical.choice, Quot.sound]\n", encoding="utf-8")
            aud = LeanKernelAuditor(LeanAuditConfig(root, axiom_log_path=ax_log))
            rep = aud.audit()
            self.assertTrue(rep.passed)
            self.assertEqual(rep.file_count, 2)
            self.assertEqual(rep.audited_decls, 1)
            self.assertEqual(aud.cone_stats("Top.lean")[0], 2)

            n_d, bad = parse_axiom_log("'foo' depends on axioms: [propext, sorryAx]\n")
            self.assertEqual(n_d, 1)
            self.assertEqual(len(bad), 1)

            (root / "Bad.lean").write_text("theorem bad : False := by sorry\n", encoding="utf-8")
            rep_bad = aud.audit()
            self.assertFalse(rep_bad.passed)
            self.assertTrue(any(map(lambda s: "sorry" in s, rep_bad.forbidden_token_hits)))

    def test_manuscript_auditor_and_png_dpi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            lean_dir = root / "lean4"
            lean_dir.mkdir()
            (lean_dir / "Demo.lean").write_text("line1\ntheorem ok_thm : True := trivial\n", encoding="utf-8")
            fig = root / "fig.png"
            fig.write_bytes(_make_fake_png_with_dpi(300))
            self.assertGreaterEqual(png_dpi(fig)[0], 299.0)

            cat = root / "DE.md"
            cat.write_text("### `DE-0001`: demo\n", encoding="utf-8")
            tex = root / "paper.tex"
            tex.write_text(
                "\\includegraphics{fig.png}\n"
                "See \\leandeclline{Demo.lean}{2}{ok_thm} and DE-0001.\n"
                "Formalisation uses British spelling.\n",
                encoding="utf-8",
            )
            cfg = ManuscriptAuditConfig(
                audited_files=(tex,),
                decl_macro_specs=((r"\\leandeclline\{([^}]+)\}\{(\d+)\}\{([^}]+)\}", lean_dir),),
                dead_end_catalogue=cat,
            )
            self.assertTrue(ManuscriptAuditor(cfg).audit().passed)

            tex_bad = root / "bad.tex"
            tex_bad.write_text("Bad formalization --- and DE-9999.\n", encoding="utf-8")
            rep_bad = ManuscriptAuditor(ManuscriptAuditConfig((tex_bad,), dead_end_catalogue=cat)).audit()
            self.assertFalse(rep_bad.passed)
            self.assertGreaterEqual(len(rep_bad.errors), 3)

    def test_zenodo_bumper_and_cli_smoke(self) -> None:
        self.assertEqual(VersionBumper.bump_semver("1.34.2", "patch"), "1.34.3")
        self.assertEqual(VersionBumper.bump_semver("1.34.2", "minor"), "1.35.0")
        self.assertEqual(VersionBumper.bump_semver("1.34.2", "major"), "2.0.0")
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "CITATION.cff").write_text('version: "0.1.0"\ndate-released: "2026-01-01"\n', encoding="utf-8")
            (root / ".zenodo.json").write_text('{"version": "v0.1.0"}\n', encoding="utf-8")
            bumper = VersionBumper(ZenodoConfig(root_dir=root, repo_slug="demo"))
            self.assertEqual(bumper.bump_files("minor", release_date="2026-12-21"), "v0.2.0")
            self.assertEqual(json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))["version"], "v0.2.0")

            proj = root / "new_study"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_init = cli_main(["init-project", str(proj), "--name", "My Study"])
                rc_sym = cli_main(["symbolic-matrix", "--rows", "1,1;1,0", "--label", "fib", "--terms", "4"])
                rc_tpl = cli_main(["paper-gate", "--template"])
            self.assertEqual((rc_init, rc_sym, rc_tpl), (0, 0, 0))
            self.assertTrue((proj / "DEAD_ENDS_CATALOGUE.md").exists())
            self.assertTrue((proj / "PAPER_GATE_WORKSHEET.md").exists())

    def test_examples_run_cleanly(self) -> None:
        env_cmd = (
            str(REPO_ROOT / "examples" / "number_theory_demo.py"),
            str(REPO_ROOT / "examples" / "graph_motif_demo.py"),
        )
        def _run_one(script: str) -> int:
            proc = subprocess.run(
                [sys.executable, script],
                env={"PYTHONPATH": str(REPO_ROOT / "src")},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            json.loads(proc.stdout)
            return proc.returncode
        self.assertEqual(tuple(map(_run_one, env_cmd)), (0, 0))

    def test_self_ast_zero_loops_and_line_budget(self) -> None:
        errs = audit_python_ast(
            (REPO_ROOT / "src", REPO_ROOT / "examples", REPO_ROOT / "tests"),
            max_lines=500,
            forbid_em_dash=True,
            watermark_token="# APAF Bioinformatics |",
        )
        self.assertEqual(errs, (), f"AST/hygiene violations: {errs}")


if __name__ == "__main__":
    unittest.main()

# APAF Bioinformatics | test_algebra_and_auditors.py | Approved | 2026-12-21
