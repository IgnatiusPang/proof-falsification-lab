"""Leak-free dead-end corpus parser and Wall 3 handle extractor.

Parses Markdown `DE-XXXX` dead-end catalogues and JSON ansatz-family ledgers
(such as `wall3_q1_family_ledger.json`) using strictly loop-free functional
combinators, enforcing clean temporal train/test cutoffs for anti-hindsight
validation.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import pathlib
import re
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

_DE_HEADING_RE = re.compile(r"^###\s+`?(DE-\d{4})`?[:\s]+(.+)$", re.MULTILINE)
_DE_NUM_RE = re.compile(r"\bDE-(\d{4})\b")


@dataclass(frozen=True)
class HandleRuleSpec:
    """Declarative deterministic tagging rule mapping dead ends to one handle."""

    handle_id: str
    title: str
    domain: str
    witness_foil: str
    keywords: Tuple[str, ...]
    required_escape_summary: str


WALL3_HANDLE_RULES: Tuple[HandleRuleSpec, ...] = (
    HandleRuleSpec(
        handle_id="H1_ABSTRACT_MARTINGALE_L2_BMO",
        title="Scalar Total-Mass vs. Negative-Leaf-Moment Cascade Separation (SB #677)",
        domain="wall3_q1",
        witness_foil="SB677_MandelbrotCascade",
        keywords=(
            "sb #677", "mandelbrot", "muckenhoupt", "bmo", "vmo", "martingale",
            "negmoment", "negative-moment", "coifman", "reverse-holder",
            "reverse_holder", "frostman", "riesz", "garnett", "hochman",
            "garsia", "freedman", "gibbs", "chi2", "l2", "renyi", "holder",
            "jensen", "orlicz", "negmom", "negative", "moment", "multifractal",
            "parisi", "assouad", "bakry", "fkg", "chaos", "wasserstein",
            "talagrand", "subadditive", "open-strip", "openstrip",
            "positivemoment", "logconcavity", "brw", "aidekon", "ipr",
        ),
        required_escape_summary=(
            "Abandon pure measure-theoretic / martingale-norm routes and inject "
            "exact arithmetic Syracuse word coupling across residue classes."
        ),
    ),
    HandleRuleSpec(
        handle_id="H2_POLE_GLOBAL_LINF_HIJACK",
        title="Hot Kakutani Poles & Global L^infty Hijack",
        domain="wall3_q1",
        witness_foil="KakutaniPole_Minus1_And_OneEighth",
        keywords=(
            "pole", "linf", "l^inf", "l^infty", "kakutani", "hot-pole",
            "backmix", "coldest", "coldray", "coldrun", "cold-basin",
            "coldbasin", "coldball", "coldcone", "coldfibre", "coldsublevel",
            "coldset", "argmin", "worstchild", "worstparent", "worst-parent",
            "c050", "goodset", "escape", "hittingtime", "fixedpoint", "excis",
            "topdigit", "parentratio", "sibling", "sublevel", "carry",
            "scenery", "branching", "lineage", "antipersistence", "badset",
            "smallball",
        ),
        required_escape_summary=(
            "Avoid full-support upper-and-lower L^infty bounds; restrict to a "
            "selected typical word subset yielding a one-sided pointwise lower kernel."
        ),
    ),
    HandleRuleSpec(
        handle_id="H3_SINGLE_WORD_TRUNC_K_COVERING",
        title="Single-Word 1.262 Cap & Truncated-K Fixed-Point Traps",
        domain="wall3_q1",
        witness_foil="TruncatedK_FixedPoint_OneThirteenth",
        keywords=(
            "trunc", "ifs", "feng", "periodic", "pade", "rational",
            "covering", "kneser", "pigeonhole", "k12", "k4", "k5", "smin",
            "multiplicity", "swap", "diophantine", "convergent",
            "typicalslice", "monotoneslice", "righttailcramer",
            "unfoldedpath", "macrostep", "mod27", "hhr", "box-packing",
            "fixed-total", "offcentral",
        ),
        required_escape_summary=(
            "Replace single-word paths and hard a <= K step truncations with "
            "injective multi-path summation on untruncated fixed-total shells."
        ),
    ),
    HandleRuleSpec(
        handle_id="H4_FOURIER_L1_RAYLEIGH_AMENABLE",
        title="Fourier l^1 Rayleigh Blow-Up & Amenable Aff(Z_p) Norm-1 Wall",
        domain="wall3_q1",
        witness_foil="RayleighSqrtPiOver2_And_AmenableAff",
        keywords=(
            "fourier", "wiener", "fejer", "dirichlet", "ramanujan",
            "parseval", "mahler", "vanderput", "conductor", "iwasawa",
            "rayleigh", "hadamard", "postnikov", "mellin", "circlemethod",
            "spectral", "sb729", "tao", "subgap", "aff", "amenable",
            "solomyak", "vladimirov", "pearson", "voiculescu", "igusa",
            "shmerkin", "bhz", "wavelet", "sdpi", "ollivier",
        ),
        required_escape_summary=(
            "Never invert Fourier transforms pointwise in l^1 or rely on 1-step "
            "spectral gaps; use Fourier decay strictly for L^1/TV mixing feeding "
            "an arithmetic L^1 -> L^infty smoothing kernel."
        ),
    ),
    HandleRuleSpec(
        handle_id="H5_FIXED_HORIZON_BELLMAN_MARKOV",
        title="Fixed-Horizon Bellman Saturation & Local 7 mod 9 Dips",
        domain="wall3_q1",
        witness_foil="FixedDepthBellman_And_7Mod9_Dip",
        keywords=(
            "sinkhorn", "bellman", "karp", "tropical", "donsker", "dv",
            "policy", "collatz-wielandt", "collatzwielandt", "cw", "hellmann",
            "susceptibility", "green-kubo", "percolation", "feynman", "ruelle",
            "cheeger", "doeblin", "reversible", "fredholm", "lasota", "besov",
            "semigroup", "schur", "entryband", "halvingchain", "doob",
            "furstenberg", "oseledets", "keller", "martin", "poisson",
            "birkhoff", "kantorovich", "statephi", "greenkac", "milnor",
            "gartner", "sanov", "bulksaddle", "delayedcontrol", "localpolicy",
            "preimagetree", "subshift", "reverseminkowski", "asymptoticrm",
            "blockrm", "fixedk-reverse",
        ),
        required_escape_summary=(
            "Replace fixed-depth B contraction with a self-reproducing multi-scale "
            "minimum recurrence whose summable relative errors yield prod(1 - eps_k) > 0."
        ),
    ),
)


@dataclass(frozen=True)
class ParsedDeadEndRecord:
    """Structured record extracted from one dead-end family or `DE-XXXX` entry."""

    record_id: str
    title: str
    domain: str
    min_de_num: int
    max_de_num: int
    de_ids: Tuple[str, ...]
    status: str
    is_killed: bool
    epoch: str
    primary_handle: str
    matched_handles: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise record into a JSON-compatible mapping."""
        return {
            "record_id": self.record_id,
            "title": self.title,
            "domain": self.domain,
            "min_de_num": self.min_de_num,
            "max_de_num": self.max_de_num,
            "de_ids": list(self.de_ids),
            "status": self.status,
            "is_killed": self.is_killed,
            "epoch": self.epoch,
            "primary_handle": self.primary_handle,
            "matched_handles": list(self.matched_handles),
        }


@dataclass(frozen=True)
class CorpusSplitReport:
    """Temporal train/test split and handle-coverage summary for a ledger."""

    source_path: str
    cutoff_de: int
    total_records: int
    killed_records: int
    pre_cutoff_killed: int
    post_cutoff_killed: int
    active_unkilled: int
    unmatched_count: int
    handle_counts_pre: Dict[str, int]
    handle_counts_post: Dict[str, int]
    primary_handle_counts_pre: Dict[str, int]
    records: Tuple[ParsedDeadEndRecord, ...]

    def to_dict(self, include_records: bool = False) -> Dict[str, object]:
        """Serialise summary (and optionally full record list) to JSON mapping."""
        base: Dict[str, object] = {
            "source_path": self.source_path,
            "cutoff_de": self.cutoff_de,
            "total_records": self.total_records,
            "killed_records": self.killed_records,
            "pre_cutoff_killed": self.pre_cutoff_killed,
            "post_cutoff_killed": self.post_cutoff_killed,
            "active_unkilled": self.active_unkilled,
            "unmatched_count": self.unmatched_count,
            "handle_counts_pre": dict(self.handle_counts_pre),
            "handle_counts_post": dict(self.handle_counts_post),
            "primary_handle_counts_pre": dict(self.primary_handle_counts_pre),
        }
        if include_records:
            base["records"] = list(map(lambda r: r.to_dict(), self.records))
        return base


def _score_rule(blob: str, rule: HandleRuleSpec) -> Tuple[int, str]:
    hits = len(tuple(filter(lambda kw: kw in blob, rule.keywords)))
    return (hits, rule.handle_id)


def match_handles(
    text: str,
    rules: Sequence[HandleRuleSpec] = WALL3_HANDLE_RULES,
) -> Tuple[str, Tuple[str, ...]]:
    """Return `(primary_handle, all_matched_handles)` deterministically for `text`."""
    low = text.lower()
    scored = tuple(map(lambda r: _score_rule(low, r), rules))
    positive = tuple(filter(lambda pair: pair[0] > 0, scored))
    if not positive:
        return ("UNMATCHED", ())
    matched = tuple(map(lambda pair: pair[1], positive))
    best = max(positive, key=lambda pair: (pair[0], -rules.index(next(filter(lambda r: r.handle_id == pair[1], rules)))))
    return (best[1], matched)


def _extract_de_nums(de_ids: Sequence[str], fallback_text: str) -> Tuple[int, ...]:
    direct = tuple(
        map(
            lambda m: int(m.group(1)),
            filter(None, map(lambda d: _DE_NUM_RE.search(str(d)), de_ids)),
        )
    )
    if direct:
        return direct
    return tuple(map(int, _DE_NUM_RE.findall(fallback_text)))


def _count_handles(
    recs: Sequence[ParsedDeadEndRecord],
    rule_ids: Sequence[str],
    primary_only: bool = False,
) -> Dict[str, int]:
    def _one(hid: str) -> Tuple[str, int]:
        if primary_only:
            cnt = len(tuple(filter(lambda r: r.primary_handle == hid, recs)))
        else:
            cnt = len(tuple(filter(lambda r: hid in r.matched_handles, recs)))
        return (hid, cnt)

    return dict(map(_one, rule_ids))


def parse_wall3_family_ledger(
    ledger_path: pathlib.Path,
    cutoff_de: int = 623,
    rules: Sequence[HandleRuleSpec] = WALL3_HANDLE_RULES,
) -> CorpusSplitReport:
    """Parse `wall3_q1_family_ledger.json` into leak-free pre/post cutoff handle records."""
    path = pathlib.Path(ledger_path)
    raw: Mapping[str, object] = json.loads(path.read_text(encoding="utf-8"))
    families_raw = raw.get("families", {})
    items = tuple(families_raw.items()) if isinstance(families_raw, Mapping) else ()

    def _parse_item(item: Tuple[str, object]) -> ParsedDeadEndRecord:
        fname, info = item
        mapping = info if isinstance(info, Mapping) else {}
        status = str(mapping.get("status", "UNKNOWN"))
        raw_des = mapping.get("de_ids", ())
        de_ids = tuple(map(str, raw_des)) if isinstance(raw_des, (list, tuple)) else ()
        summary = str(mapping.get("kill_summary", ""))
        nums = _extract_de_nums(de_ids, summary)
        min_de = min(nums) if nums else 9999
        max_de = max(nums) if nums else 0
        is_killed = (len(de_ids) > 0) or (status.upper() == "RETIRED")
        if not is_killed:
            epoch = "active_unkilled"
        elif min_de <= cutoff_de:
            epoch = "pre_cutoff"
        else:
            epoch = "post_cutoff"
        primary, matched = match_handles(f"{fname} {summary}", rules)
        return ParsedDeadEndRecord(
            record_id=fname,
            title=fname,
            domain="wall3_q1",
            min_de_num=min_de,
            max_de_num=max_de,
            de_ids=de_ids,
            status=status,
            is_killed=is_killed,
            epoch=epoch,
            primary_handle=primary,
            matched_handles=matched,
        )

    records = tuple(sorted(map(_parse_item, items), key=lambda r: (r.min_de_num, r.record_id)))
    killed = tuple(filter(lambda r: r.is_killed, records))
    pre_killed = tuple(filter(lambda r: r.epoch == "pre_cutoff", killed))
    post_killed = tuple(filter(lambda r: r.epoch == "post_cutoff", killed))
    active_unkilled = tuple(filter(lambda r: not r.is_killed, records))
    unmatched = tuple(filter(lambda r: r.primary_handle == "UNMATCHED", records))
    rule_ids = tuple(map(lambda r: r.handle_id, rules))
    return CorpusSplitReport(
        source_path=str(path),
        cutoff_de=cutoff_de,
        total_records=len(records),
        killed_records=len(killed),
        pre_cutoff_killed=len(pre_killed),
        post_cutoff_killed=len(post_killed),
        active_unkilled=len(active_unkilled),
        unmatched_count=len(unmatched),
        handle_counts_pre=_count_handles(pre_killed, rule_ids, primary_only=False),
        handle_counts_post=_count_handles(post_killed, rule_ids, primary_only=False),
        primary_handle_counts_pre=_count_handles(pre_killed, rule_ids, primary_only=True),
        records=records,
    )


def _classify_catalogue_wall(title: str) -> str:
    low = title.lower()
    if any(
        map(
            lambda k: k in low,
            (
                "w3-", "wall 3", "q1", "p3_a1", "p5_twin", "krasikov", "bellman",
                "odometer", "syracuse density", "h_m", "atom floor", "fekete",
                "p-adic", "3-adic", "5-adic", "kirchhoff", "coifman",
                "mandelbrot", "doob", "sinkhorn", "renyi", "eberhard",
                "subcritical", "flagship 2", "e1-a", "e1-b", "t0-raw",
            ),
        )
    ):
        return "wall3_q1"
    if any(
        map(
            lambda k: k in low,
            (
                "wall 2", "w2-", "fixed-barrier", "cramer", "beyond_cramer",
                "fallback_2a", "gowers", "stopping time", "natural density",
                "m1-b", "flagship 1", "pt #33", "2-window", "coset-parseval",
            ),
        )
    ):
        return "wall2_fixed_barrier"
    if any(
        map(
            lambda k: k in low,
            (
                "wall 1", "w1c", "cycle", "baker", "wu", "christoffel",
                "mellin", "parseval", "regime-b", "h_min", "flagship 3",
                "baby", "s-unit", "carry", "positivity",
            ),
        )
    ):
        return "wall1c_cycles"
    return "cross_wall_or_foundation"


def parse_dead_end_catalogue(
    catalogue_path: pathlib.Path,
    cutoff_de: int = 623,
) -> Dict[str, object]:
    """Parse Markdown `### DE-XXXX` headings into temporal and wall-level counts."""
    path = pathlib.Path(catalogue_path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    matches = tuple(_DE_HEADING_RE.finditer(text))

    def _to_row(m: re.Match) -> Tuple[int, str, str, str]:  # type: ignore[type-arg]
        de_id = m.group(1)
        num = int(de_id.split("-")[1])
        title = m.group(2).strip()
        wall = _classify_catalogue_wall(title)
        return (num, de_id, wall, title)

    rows = tuple(map(_to_row, matches))
    walls = ("wall3_q1", "wall2_fixed_barrier", "wall1c_cycles", "cross_wall_or_foundation")

    def _wall_summary(w: str) -> Tuple[str, Dict[str, int]]:
        sub = tuple(filter(lambda r: r[2] == w, rows))
        pre = len(tuple(filter(lambda r: r[0] <= cutoff_de, sub)))
        post = len(tuple(filter(lambda r: r[0] > cutoff_de, sub)))
        return (w, {"total": len(sub), "pre_cutoff": pre, "post_cutoff": post})

    all_nums = tuple(map(lambda r: r[0], rows))
    max_de = functools.reduce(max, all_nums, 0)
    min_de = functools.reduce(min, all_nums, 0) if all_nums else 0
    return {
        "source_path": str(path),
        "cutoff_de": cutoff_de,
        "total_headings": len(rows),
        "min_de_num": min_de,
        "max_de_num": max_de,
        "by_wall": dict(map(_wall_summary, walls)),
    }


__all__ = [
    "CorpusSplitReport",
    "HandleRuleSpec",
    "ParsedDeadEndRecord",
    "WALL3_HANDLE_RULES",
    "match_handles",
    "parse_dead_end_catalogue",
    "parse_wall3_family_ledger",
]

# APAF Bioinformatics | handle_corpus.py | Approved | 2027-01-01
