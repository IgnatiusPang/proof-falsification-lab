"""Bidirectional manuscript-to-Lean, `DE-XXXX`, 300 DPI figure, style, and Python AST auditor."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import pathlib
import re
import struct
from typing import Dict, Optional, Sequence, Set, Tuple

DEFAULT_US_SPELLING_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bformalization\b", "formalisation"),
    (r"\bnormalization\b", "normalisation"),
    (r"\borganization\b", "organisation"),
    (r"\bsynchronization\b", "synchronisation"),
    (r"\blocalization\b", "localisation"),
    (r"\brenormalization\b", "renormalisation"),
    (r"\bsummarize\b", "summarise"),
    (r"\banalyze\b", "analyse"),
    (r"\boptimize\b", "optimise"),
    (r"\bbehavior\b", "behaviour"),
    (r"\bmodeling\b", "modelling"),
    (r"\bartifact\b", "artefact"),
    (r"\bcataloged\b", "catalogued"),
)


def png_dpi(path: pathlib.Path) -> Tuple[float, float]:
    """Read `(dpi_x, dpi_y)` directly from a PNG `pHYs` chunk without external dependencies."""
    data = path.read_bytes()
    idx = data.find(b"pHYs")
    if idx < 0 or idx + 13 > len(data):
        return (0.0, 0.0)
    ppux, ppuy, unit = struct.unpack(">IIB", data[idx + 4 : idx + 13])
    if unit != 1:
        return (0.0, 0.0)
    return (round(ppux * 0.0254, 1), round(ppuy * 0.0254, 1))


def _strip_code_and_urls(text: str) -> str:
    no_fences = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    no_inline = re.sub(r"`[^`]+`", " ", no_fences)
    no_urls = re.sub(r"https?://\S+", " ", no_inline)
    return re.sub(
        r"\\(?:texttt|nolinkurl|url|href|leanfile|leandeclline|ptdeclline|cite|ref|label)\{[^{}]*\}",
        " ",
        no_urls,
    )


def audit_python_ast(
    paths: Sequence[pathlib.Path],
    max_lines: Optional[int] = 800,
    forbid_em_dash: bool = True,
    watermark_token: Optional[str] = None,
) -> Tuple[str, ...]:
    """Audit Python files for zero imperative loops, zero multi/filtered comprehensions, and hygiene."""
    def _expand(p: pathlib.Path) -> Tuple[pathlib.Path, ...]:
        pp = pathlib.Path(p)
        if pp.is_dir():
            return tuple(sorted(filter(lambda f: "__pycache__" not in f.parts, pp.rglob("*.py"))))
        return (pp,) if pp.exists() else ()

    py_files = sum(map(_expand, paths), ())

    def _check_one(path: pathlib.Path) -> Tuple[str, ...]:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        nodes = tuple(ast.walk(tree))
        loops = len(tuple(filter(lambda n: isinstance(n, (ast.For, ast.AsyncFor, ast.While)), nodes)))
        bad_comps = len(
            tuple(
                filter(
                    lambda n: isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
                    and (len(n.generators) > 1 or any(map(lambda g: bool(g.ifs), n.generators))),
                    nodes,
                )
            )
        )
        n_lines = len(src.splitlines())
        errs: Tuple[str, ...] = ()
        if loops > 0:
            errs = errs + (f"{path.name}: AST contains {loops} imperative loop(s)",)
        if bad_comps > 0:
            errs = errs + (f"{path.name}: AST contains {bad_comps} multi/filtered comprehension(s)",)
        if max_lines is not None and n_lines > max_lines:
            errs = errs + (f"{path.name}: {n_lines} lines exceeds cap {max_lines}",)
        if forbid_em_dash and "\u2014" in src:
            errs = errs + (f"{path.name}: contains forbidden Unicode em dash U+2014",)
        if watermark_token is not None and watermark_token not in src:
            errs = errs + (f"{path.name}: missing watermark '{watermark_token}'",)
        return errs

    return sum(map(_check_one, py_files), ())


@dataclass(frozen=True)
class ManuscriptAuditConfig:
    """Configuration for `ManuscriptAuditor`."""

    audited_files: Tuple[pathlib.Path, ...]
    python_files: Tuple[pathlib.Path, ...] = ()
    decl_macro_specs: Tuple[Tuple[str, pathlib.Path], ...] = ()
    dead_end_catalogue: Optional[pathlib.Path] = None
    min_dpi: float = 300.0
    require_british_spelling: bool = True
    forbid_em_dash: bool = True
    watermark_token: Optional[str] = None
    max_python_lines: Optional[int] = 800


@dataclass(frozen=True)
class ManuscriptAuditReport:
    """Structured audit summary returned by `ManuscriptAuditor.audit`."""

    doc_count: int
    python_count: int
    errors: Tuple[str, ...]
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise audit report into a JSON-compatible dictionary."""
        return {
            "doc_count": self.doc_count,
            "python_count": self.python_count,
            "errors": list(self.errors),
            "passed": self.passed,
        }


class ManuscriptAuditor:
    """Verifies documentation claims against Lean files, `DE-XXXX` catalogues, PNG DPI, and style."""

    def __init__(self, config: ManuscriptAuditConfig) -> None:
        self._cfg = config

    def _audit_decl_macros(self, path: pathlib.Path, text: str) -> Tuple[str, ...]:
        def _check_spec(spec: Tuple[str, pathlib.Path]) -> Tuple[str, ...]:
            pat, root = spec
            matches = tuple(re.findall(pat, text))

            def _check_one(m: Tuple[str, str, str]) -> Tuple[str, ...]:
                rel, line_s, decl = m
                fpath = pathlib.Path(root) / rel
                if not fpath.exists():
                    return (f"{path.name}: missing Lean file {rel}",)
                lines = fpath.read_text(encoding="utf-8").splitlines()
                ln = int(line_s)
                if ln < 1 or ln > len(lines):
                    return (f"{path.name}: out-of-range line {rel}:{ln} for {decl}",)
                clean_decl = decl.replace(r"\_", "_").split(".")[-1]
                if clean_decl not in lines[ln - 1]:
                    return (f"{path.name}: decl mismatch at {rel}:{ln} (expected {clean_decl})",)
                return ()

            return sum(map(_check_one, matches), ())

        return sum(map(_check_spec, self._cfg.decl_macro_specs), ())

    def _audit_graphics(self, path: pathlib.Path, text: str) -> Tuple[str, ...]:
        if path.suffix != ".tex":
            return ()
        figs = tuple(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text))

        def _check_fig(rel: str) -> Tuple[str, ...]:
            fpath = path.parent / rel
            if not fpath.exists():
                return (f"{path.name}: missing figure {rel}",)
            if fpath.suffix.lower() == ".png":
                dx, dy = png_dpi(fpath)
                if dx < (self._cfg.min_dpi - 1.0) or dy < (self._cfg.min_dpi - 1.0):
                    return (f"{path.name}: figure {rel} DPI is ({dx}, {dy}), expected >= {self._cfg.min_dpi}",)
            return ()

        return sum(map(_check_fig, figs), ())

    def _audit_style(self, path: pathlib.Path, text: str) -> Tuple[str, ...]:
        errs: Tuple[str, ...] = ()
        if self._cfg.forbid_em_dash and "\u2014" in text:
            errs = errs + (f"{path.name}: contains forbidden Unicode em dash U+2014",)
        if self._cfg.forbid_em_dash and path.suffix == ".tex":
            prose_lines = tuple(filter(lambda ln: not ln.lstrip().startswith("%"), text.splitlines()))
            if any(map(lambda ln: "---" in ln and "-->" not in ln and "<!--" not in ln, prose_lines)):
                errs = errs + (f"{path.name}: contains LaTeX '---' em-dash punctuation",)
        if self._cfg.watermark_token is not None and path.suffix == ".md" and self._cfg.watermark_token not in text:
            errs = errs + (f"{path.name}: missing watermark '{self._cfg.watermark_token}'",)
        if self._cfg.require_british_spelling:
            prose = _strip_code_and_urls(text)
            us_hits = tuple(
                filter(
                    None,
                    map(
                        lambda pair: (
                            f"{path.name}: US spelling '{re.search(pair[0], prose, re.I).group(0)}' (use '{pair[1]}')"  # type: ignore[union-attr]
                            if re.search(pair[0], prose, re.I)
                            else ""
                        ),
                        DEFAULT_US_SPELLING_PATTERNS,
                    ),
                )
            )
            errs = errs + us_hits
        return errs

    def audit(self) -> ManuscriptAuditReport:
        """Execute all configured document, cross-reference, figure, and Python AST audits."""
        valid_de: Set[str] = set()
        if self._cfg.dead_end_catalogue is not None and pathlib.Path(self._cfg.dead_end_catalogue).exists():
            raw_cat = pathlib.Path(self._cfg.dead_end_catalogue).read_text(encoding="utf-8")
            valid_de = set(re.findall(r"\bDE-\d{4}\b", raw_cat))

        def _audit_doc(p: pathlib.Path) -> Tuple[str, ...]:
            pp = pathlib.Path(p)
            if not pp.exists():
                return (f"Missing audited file: {pp}",)
            txt = pp.read_text(encoding="utf-8")
            de_errs: Tuple[str, ...] = ()
            if valid_de:
                refs = sorted(set(re.findall(r"\bDE-\d{4}\b", txt)))
                de_errs = tuple(map(lambda d: f"{pp.name}: unknown DE id {d}", filter(lambda d: d not in valid_de, refs)))
            return self._audit_decl_macros(pp, txt) + de_errs + self._audit_graphics(pp, txt) + self._audit_style(pp, txt)

        doc_errs = sum(map(_audit_doc, self._cfg.audited_files), ())
        py_errs = (
            audit_python_ast(
                self._cfg.python_files,
                max_lines=self._cfg.max_python_lines,
                forbid_em_dash=self._cfg.forbid_em_dash,
                watermark_token=self._cfg.watermark_token,
            )
            if self._cfg.python_files
            else ()
        )
        all_errs = doc_errs + py_errs
        return ManuscriptAuditReport(
            doc_count=len(self._cfg.audited_files),
            python_count=len(self._cfg.python_files),
            errors=all_errs,
            passed=(len(all_errs) == 0),
        )


__all__ = [
    "DEFAULT_US_SPELLING_PATTERNS",
    "ManuscriptAuditConfig",
    "ManuscriptAuditReport",
    "ManuscriptAuditor",
    "audit_python_ast",
    "png_dpi",
]

# APAF Bioinformatics | manuscript_auditor.py | Approved | 2026-12-21
