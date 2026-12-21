"""Permanent `DE-XXXX` dead-end catalogue parser, allocator, sync check, and taxonomy builder."""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import re
from typing import Dict, Optional, Sequence, Tuple

_HEADING_RE = re.compile(r"^### `?(DE-\d{4})`?:\s*(.+)$", re.MULTILINE)
_DE_ID_RE = re.compile(r"\bDE-(\d{4})\b")

DEFAULT_FAMILY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Spectral & Fourier", ("fourier", "mellin", "spectral", "parseval", "phase", "frequency")),
    ("Convex LP/SDP & Duals", ("lp", "sdp", "farkas", "convex", "dual", "phantom", "moment")),
    ("Lattices & Symbolic Algebra", ("lll", "lattice", "groebner", "resultant", "mahler", "pade", "snf")),
    ("Randomness & Nulls", ("null", "poisson", "entropy", "random", "noise", "mirage")),
    ("Combinatorics & Automata", ("word", "subshift", "automaton", "mealy", "graph", "motif", "transfer")),
    ("Scaling & Local Congruences", ("scaling", "covariance", "mod", "crt", "local", "valuation")),
)


@dataclass(frozen=True)
class DeadEndEntry:
    """Structured record representing one catalogued falsified hypothesis (`DE-XXXX`)."""

    de_id: str
    title: str
    date_str: str = "2026-12-21"
    probe: str = "manual"
    idea: str = ""
    kill_mechanism: str = ""
    hard_rule: str = "Do not re-probe without a new structural mechanism breaking the recorded counterexample."

    def to_markdown(self) -> str:
        """Render this entry in canonical catalogue Markdown format."""
        return (
            f"### `{self.de_id}`: {self.title}\n"
            f"- **Date & Probe:** `{self.date_str}` | `{self.probe}`\n"
            f"- **Tempting Idea:** {self.idea}\n"
            f"- **Exact Counterexample / Kill Mechanism:** {self.kill_mechanism}\n"
            f"- **Hard Rule:** {self.hard_rule}\n"
        )


def _classify(text: str, rules: Sequence[Tuple[str, Tuple[str, ...]]]) -> str:
    low = text.lower()
    hit = next(
        filter(lambda pair: any(map(lambda kw: kw in low, pair[1])), rules),
        None,
    )
    return hit[0] if hit is not None else "Other / Meta"


class DeadEndLedger:
    """Manages a Markdown `DE-XXXX` dead-end catalogue and optional mirror copies."""

    def __init__(self, path: pathlib.Path) -> None:
        self._path = pathlib.Path(path)

    @property
    def path(self) -> pathlib.Path:
        """Return catalogue file path."""
        return self._path

    def read_text(self) -> str:
        """Read catalogue contents (returns empty string if missing)."""
        return self._path.read_text(encoding="utf-8") if self._path.exists() else ""

    def list_headings(self) -> Tuple[Tuple[str, str], ...]:
        """Return all `(DE-XXXX, title)` heading pairs in file order."""
        return tuple(map(lambda m: (m.group(1), m.group(2).strip()), _HEADING_RE.finditer(self.read_text())))

    def all_ids(self) -> Tuple[str, ...]:
        """Return sorted unique `DE-XXXX` IDs referenced anywhere in the catalogue."""
        raw = self.read_text()
        nums = sorted(set(map(int, _DE_ID_RE.findall(raw))))
        return tuple(map(lambda n: f"DE-{n:04d}", nums))

    def duplicate_headings(self) -> Tuple[str, ...]:
        """Return any `DE-XXXX` IDs appearing in more than one heading."""
        ids = tuple(map(lambda pair: pair[0], self.list_headings()))
        return tuple(sorted(set(filter(lambda i: ids.count(i) > 1, ids))))

    def next_id(self) -> str:
        """Return the next sequential `DE-XXXX` identifier."""
        nums = tuple(map(int, _DE_ID_RE.findall(self.read_text())))
        nxt = (max(nums) + 1) if nums else 1
        return f"DE-{nxt:04d}"

    def append_entry(self, entry: DeadEndEntry, mirror_paths: Sequence[pathlib.Path] = ()) -> str:
        """Append `entry` to the catalogue (and optional mirrors), rejecting duplicate IDs."""
        existing = frozenset(map(lambda pair: pair[0], self.list_headings()))
        if entry.de_id in existing:
            raise ValueError(f"Dead-end heading already exists: {entry.de_id}")
        cur = self.read_text()
        sep = "\n" if (cur and not cur.endswith("\n")) else ""
        blank = "\n" if cur else ""
        updated = f"{cur}{sep}{blank}{entry.to_markdown()}"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(updated, encoding="utf-8")

        def _sync_one(mp: pathlib.Path) -> str:
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(updated, encoding="utf-8")
            return str(mp)

        tuple(map(_sync_one, mirror_paths))
        return entry.de_id

    def check_mirror_sync(self, mirror_path: pathlib.Path) -> Dict[str, object]:
        """Check byte-level equality between the primary catalogue and `mirror_path`."""
        mp = pathlib.Path(mirror_path)
        if not self._path.exists() or not mp.exists():
            return {"in_sync": False, "reason": "missing_file", "primary": str(self._path), "mirror": str(mp)}
        b_main = self._path.read_bytes()
        b_mir = mp.read_bytes()
        return {
            "in_sync": (b_main == b_mir),
            "primary_bytes": len(b_main),
            "mirror_bytes": len(b_mir),
            "primary_entries": len(self.list_headings()),
            "mirror_entries": len(DeadEndLedger(mp).list_headings()),
        }

    def taxonomy_counts(
        self,
        family_rules: Sequence[Tuple[str, Tuple[str, ...]]] = DEFAULT_FAMILY_RULES,
    ) -> Tuple[Tuple[str, int], ...]:
        """Count catalogued heading entries across configurable keyword families."""
        headings = self.list_headings()
        labels = tuple(map(lambda pair: _classify(f"{pair[0]} {pair[1]}", family_rules), headings))
        order = tuple(map(lambda pair: pair[0], family_rules)) + ("Other / Meta",)
        return tuple(map(lambda cat: (cat, labels.count(cat)), order))

    def format_taxonomy_markdown(
        self,
        family_rules: Sequence[Tuple[str, Tuple[str, ...]]] = DEFAULT_FAMILY_RULES,
    ) -> str:
        """Render a Markdown summary table of dead-end counts by family."""
        counts = self.taxonomy_counts(family_rules)
        total = sum(map(lambda pair: pair[1], counts))
        rows = "\n".join(map(lambda pair: f"| {pair[0]} | {pair[1]} |", counts))
        return (
            "| Barrier Family | Count |\n"
            "| :--- | ---: |\n"
            f"{rows}\n"
            f"| **Total** | **{total}** |\n"
        )


def init_empty_catalogue(path: pathlib.Path, project_name: str, date_str: str = "2026-12-21") -> pathlib.Path:
    """Create a clean starter `DEAD_ENDS_CATALOGUE.md` file if it does not yet exist."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"# Dead-End & Treadmill Catalogue: `{project_name}`\n\n"
            f"Permanent log of falsified hypotheses (`DE-XXXX`) so future rounds never repeat killed turns.\n\n"
            f"## Entries\n\n"
            f"<!-- Append new entries using `prooflab dead-end` or `DeadEndLedger.append_entry`. -->\n\n"
            f"<!-- APAF Bioinformatics | {path.name} | Approved | {date_str} -->\n",
            encoding="utf-8",
        )
    return path


__all__ = [
    "DEFAULT_FAMILY_RULES",
    "DeadEndEntry",
    "DeadEndLedger",
    "init_empty_catalogue",
]

# APAF Bioinformatics | dead_end_ledger.py | Approved | 2026-12-21
