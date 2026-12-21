"""Generic Lean 4 kernel axiom footprint, forbidden-tactic, cone, and modularity auditor."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
import pathlib
import re
from typing import Dict, FrozenSet, Optional, Sequence, Tuple

DEFAULT_ALLOWED_AXIOMS: FrozenSet[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
_SORRY_RE = re.compile(r"\b(?:sorry|admit)\b")
_NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")
_IMPORT_RE = re.compile(r"^import\s+([A-Za-z0-9_.]+)", re.MULTILINE)
_PRINT_AXIOMS_RE = re.compile(r"^#print axioms\s+", re.MULTILINE)
_DEPENDS_RE = re.compile(r"^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", re.MULTILINE)
_NO_AXIOMS_RE = re.compile(r"^'([^']+)'\s+does not depend on any axioms", re.MULTILINE)


@dataclass(frozen=True)
class LeanAuditConfig:
    """Configuration for `LeanKernelAuditor`."""

    lean_dir: pathlib.Path
    allowed_axioms: FrozenSet[str] = DEFAULT_ALLOWED_AXIOMS
    max_file_lines: int = 1000
    warn_file_lines: int = 800
    axiom_log_path: Optional[pathlib.Path] = None


@dataclass(frozen=True)
class LeanAuditReport:
    """Structured audit report produced by `LeanKernelAuditor.audit`."""

    lean_dir: str
    file_count: int
    total_lines: int
    print_axiom_count: int
    audited_decls: int
    disallowed_axioms: Tuple[str, ...]
    forbidden_token_hits: Tuple[str, ...]
    oversized_files: Tuple[str, ...]
    warning_files: Tuple[str, ...]
    passed: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise audit report into a JSON-compatible dictionary."""
        return {
            "lean_dir": self.lean_dir,
            "file_count": self.file_count,
            "total_lines": self.total_lines,
            "print_axiom_count": self.print_axiom_count,
            "audited_decls": self.audited_decls,
            "disallowed_axioms": list(self.disallowed_axioms),
            "forbidden_token_hits": list(self.forbidden_token_hits),
            "oversized_files": list(self.oversized_files),
            "warning_files": list(self.warning_files),
            "passed": self.passed,
        }


def _strip_lean_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", " ", text, flags=re.DOTALL)
    return "\n".join(map(lambda ln: ln.split("--", 1)[0], no_block.splitlines()))


def parse_axiom_log(log_text: str, allowed_axioms: FrozenSet[str] = DEFAULT_ALLOWED_AXIOMS) -> Tuple[int, Tuple[str, ...]]:
    """Parse Lean `#print axioms` output and return `(decl_count, disallowed_hits)`."""
    dep_matches = tuple(_DEPENDS_RE.finditer(log_text))
    no_ax_matches = tuple(_NO_AXIOMS_RE.finditer(log_text))

    def _bad_for_match(m: re.Match) -> Tuple[str, ...]:
        decl = m.group(1)
        ax_list = tuple(filter(None, map(str.strip, m.group(2).split(","))))
        bad = tuple(filter(lambda ax: ax not in allowed_axioms, ax_list))
        return tuple(map(lambda ax: f"{decl}: disallowed axiom '{ax}'", bad))

    bad_hits = sum(map(_bad_for_match, dep_matches), ())
    return (len(dep_matches) + len(no_ax_matches), bad_hits)


class LeanKernelAuditor:
    """Audits Lean 4 source trees for axiom hygiene, forbidden tactics, file size, and cones."""

    def __init__(self, config: LeanAuditConfig) -> None:
        self._cfg = config

    def _lean_files(self) -> Tuple[pathlib.Path, ...]:
        root = pathlib.Path(self._cfg.lean_dir)
        return tuple(
            sorted(filter(lambda p: ".lake" not in p.parts, root.rglob("*.lean")))
        )

    def cone_stats(self, target_rel: str) -> Tuple[int, int]:
        """Compute transitive local-import cone `(file_count, total_lines)` for `target_rel`."""
        root = pathlib.Path(self._cfg.lean_dir)
        start = root / target_rel
        if not start.exists():
            raise FileNotFoundError(f"Lean target not found: {start}")

        def _expand(state: Tuple[FrozenSet[pathlib.Path], Tuple[pathlib.Path, ...]]) -> Tuple[FrozenSet[pathlib.Path], Tuple[pathlib.Path, ...]]:
            seen, frontier = state
            if not frontier:
                return state
            cur = frontier[0]
            rest = frontier[1:]
            if cur in seen or not cur.exists():
                return _expand((seen, rest))
            txt = cur.read_text(encoding="utf-8")
            imports = tuple(
                filter(
                    lambda cand: cand.exists() and cand not in seen,
                    map(lambda m: root / (m.replace(".", "/") + ".lean"), _IMPORT_RE.findall(txt)),
                )
            )
            return _expand((seen | frozenset((cur,)), rest + imports))

        seen_all, _empty = _expand((frozenset(), (start,)))
        total_lines = sum(map(lambda p: len(p.read_text(encoding="utf-8").splitlines()), seen_all))
        return (len(seen_all), total_lines)

    def audit(self) -> LeanAuditReport:
        """Run full static + optional axiom-log audit over `config.lean_dir`."""
        root = pathlib.Path(self._cfg.lean_dir)
        files = self._lean_files()

        def _inspect(p: pathlib.Path) -> Tuple[int, int, Tuple[str, ...], bool, bool]:
            raw = p.read_text(encoding="utf-8")
            n_lines = len(raw.splitlines())
            n_pa = len(_PRINT_AXIOMS_RE.findall(raw))
            clean = _strip_lean_comments(raw)
            rel = str(p.relative_to(root))
            hits: Tuple[str, ...] = ()
            if _SORRY_RE.search(clean):
                hits = hits + (f"{rel}: contains sorry/admit",)
            if _NATIVE_DECIDE_RE.search(clean):
                hits = hits + (f"{rel}: contains native_decide",)
            return (n_lines, n_pa, hits, n_lines > self._cfg.max_file_lines, n_lines >= self._cfg.warn_file_lines)

        inspected = tuple(map(_inspect, files))
        total_lines = sum(map(lambda t: t[0], inspected))
        pa_count = sum(map(lambda t: t[1], inspected))
        token_hits = sum(map(lambda t: t[2], inspected), ())
        oversized = tuple(
            map(
                lambda pair: f"{pair[0].relative_to(root)} ({pair[1][0]} lines)",
                filter(lambda pair: pair[1][3], zip(files, inspected)),
            )
        )
        warnings = tuple(
            map(
                lambda pair: f"{pair[0].relative_to(root)} ({pair[1][0]} lines)",
                filter(lambda pair: pair[1][4] and not pair[1][3], zip(files, inspected)),
            )
        )
        if self._cfg.axiom_log_path is not None and pathlib.Path(self._cfg.axiom_log_path).exists():
            log_txt = pathlib.Path(self._cfg.axiom_log_path).read_text(encoding="utf-8")
            audited_decls, bad_axioms = parse_axiom_log(log_txt, self._cfg.allowed_axioms)
        else:
            audited_decls, bad_axioms = (0, ())

        passed = not token_hits and not bad_axioms and not oversized
        return LeanAuditReport(
            lean_dir=str(root),
            file_count=len(files),
            total_lines=total_lines,
            print_axiom_count=pa_count,
            audited_decls=audited_decls,
            disallowed_axioms=bad_axioms,
            forbidden_token_hits=token_hits,
            oversized_files=oversized,
            warning_files=warnings,
            passed=passed,
        )


__all__ = [
    "DEFAULT_ALLOWED_AXIOMS",
    "LeanAuditConfig",
    "LeanAuditReport",
    "LeanKernelAuditor",
    "parse_axiom_log",
]

# APAF Bioinformatics | lean_auditor.py | Approved | 2026-12-21
