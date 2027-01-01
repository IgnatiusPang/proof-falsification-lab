"""Domain-agnostic compositional sequence and arithmetic operator DSL (`seq_dsl`).

Moves discovery beyond fixed summary tables by evolving typed programs directly
over raw multi-channel sequences (`SeqTrace`):
- Sequence combinators: `CHAN`, `LAG`, `WIN_SUM`, `WIN_MAX`, `PROD`, `DIFF_ABS`,
  `IND_EQ`, `IND_GT`, `SCAN_EWMA`, and conditional masking `COND_MASK`.
- Scale-invariant scalar reducers: `MEAN`, `VAR`, `Q90`, `Q10`, `AUTOCORR_1`,
  `COS_PHASE`, `SIN_PHASE`, `RATIO_OF_MEANS`, `TAIL_VS_HEAD_RATIO`, `SCALAR_SUB`,
  and `SCALAR_ADD`.
- Stage 0 cheat/coboundary auditing (`DE-0028` / `DE-0049`), gauge invariance
  checking, and behavioural foil-mask MAP-Elites pricing search driven by
  `farkas_reduced_cost`.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import itertools
import math
import random
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from .farkas_colgen import PricingCandidate, farkas_reduced_cost

DEFAULT_FORBIDDEN_CHANNELS: FrozenSet[str] = frozenset(
    ("c", "x0", "L", "x0_den", "x0_num", "is_integer", "raw_state", "D", "C_num")
)
SEQ_UNARY_OPS: Tuple[str, ...] = ("LAG", "WIN_SUM", "WIN_MAX", "IND_EQ", "IND_GT", "SCAN_EWMA")
SEQ_BINARY_OPS: Tuple[str, ...] = ("PROD", "DIFF_ABS", "COND_MASK")
SCALAR_UNARY_OPS: Tuple[str, ...] = ("MEAN", "VAR", "Q90", "Q10", "AUTOCORR_1", "COS_PHASE", "SIN_PHASE", "TAIL_VS_HEAD_RATIO")
SCALAR_BINARY_SEQ_OPS: Tuple[str, ...] = ("RATIO_OF_MEANS",)
SCALAR_PAIR_OPS: Tuple[str, ...] = ("SCALAR_SUB", "SCALAR_ADD")
LAG_CHOICES: Tuple[int, ...] = (1, 2, 3)
WIN_CHOICES: Tuple[int, ...] = (2, 3, 4)
MOD_CHOICES: Tuple[int, ...] = (3, 4, 8, 9)
EWMA_CHOICES: Tuple[float, ...] = (0.25, 0.5, 0.75)
EQ_CHOICES: Tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
GT_CHOICES: Tuple[float, ...] = (0.5, 1.5, 2.5)


def _clamp_f(val: float, cap: float = 1e6) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return cap if val > cap else (-cap if val < -cap else val)


@dataclass(frozen=True)
class SeqTrace:
    """Raw multi-channel sequence trace for one target or adversarial twin instance."""

    trace_id: str
    role: str
    scale: int
    channels: Mapping[str, Tuple[float, ...]]
    metadata: Mapping[str, object] = ()  # type: ignore[assignment]


@dataclass(frozen=True)
class SeqExpr:
    """Immutable typed AST over raw per-step sequences (`kind in {'seq', 'scalar'}`)."""

    op: str
    kind: str
    chan_name: str = ""
    param: float = 0.0
    children: Tuple[SeqExpr, ...] = ()

    def node_count(self) -> int:
        """Return total number of AST nodes."""
        return 1 + sum(map(lambda ch: ch.node_count(), self.children))

    def depth(self) -> int:
        """Return AST depth (leaves have depth 1)."""
        return 1 if not self.children else (1 + max(map(lambda ch: ch.depth(), self.children)))

    def used_channels(self) -> FrozenSet[str]:
        """Return set of channel names referenced in this program."""
        own = frozenset((self.chan_name,)) if self.op == "CHAN" else frozenset()
        return functools.reduce(lambda acc, ch: acc | ch.used_channels(), self.children, own)

    def to_formula(self) -> str:
        """Render typed sequence program into a concise formula string."""
        if self.op == "CHAN":
            return self.chan_name
        if self.op in ("LAG", "WIN_SUM", "WIN_MAX", "COS_PHASE", "SIN_PHASE"):
            return f"{self.op}_{int(self.param)}({self.children[0].to_formula()})"
        if self.op in ("IND_EQ", "IND_GT", "SCAN_EWMA"):
            return f"{self.op}_{self.param:g}({self.children[0].to_formula()})"
        if self.op == "PROD":
            return f"({self.children[0].to_formula()} * {self.children[1].to_formula()})"
        if self.op == "DIFF_ABS":
            return f"|{self.children[0].to_formula()} - {self.children[1].to_formula()}|"
        if self.op == "COND_MASK":
            return f"MASK({self.children[0].to_formula()} | {self.children[1].to_formula()})"
        if self.op == "RATIO_OF_MEANS":
            return f"MEAN({self.children[0].to_formula()})/MEAN({self.children[1].to_formula()})"
        if self.op == "SCALAR_SUB":
            return f"({self.children[0].to_formula()} - {self.children[1].to_formula()})"
        if self.op == "SCALAR_ADD":
            return f"({self.children[0].to_formula()} + {self.children[1].to_formula()})"
        return f"{self.op}({self.children[0].to_formula()})"


def _eval_seq(expr: SeqExpr, trace: SeqTrace) -> Tuple[float, ...]:
    if expr.op == "CHAN":
        return trace.channels.get(expr.chan_name, (0.0,))
    if expr.op == "LAG":
        s = _eval_seq(expr.children[0], trace)
        k = max(1, int(expr.param)) % max(1, len(s))
        return s[k:] + s[:k]
    if expr.op == "WIN_SUM":
        s = _eval_seq(expr.children[0], trace)
        w = max(2, min(int(expr.param), len(s)))
        return tuple(map(lambda i: sum(s[i : i + w]), range(len(s) - w + 1))) if len(s) >= w else (sum(s),)
    if expr.op == "WIN_MAX":
        s = _eval_seq(expr.children[0], trace)
        w = max(2, min(int(expr.param), len(s)))
        return tuple(map(lambda i: max(s[i : i + w]), range(len(s) - w + 1))) if len(s) >= w else (max(s),)
    if expr.op == "IND_EQ":
        s = _eval_seq(expr.children[0], trace)
        tgt = expr.param
        return tuple(map(lambda v: 1.0 if abs(v - tgt) < 1e-6 else 0.0, s))
    if expr.op == "IND_GT":
        s = _eval_seq(expr.children[0], trace)
        thr = expr.param
        return tuple(map(lambda v: 1.0 if v > thr else 0.0, s))
    if expr.op == "SCAN_EWMA":
        s = _eval_seq(expr.children[0], trace)
        alpha = max(0.05, min(0.95, expr.param))
        return tuple(itertools.accumulate(s, lambda acc, x: alpha * x + (1.0 - alpha) * acc))
    if expr.op == "PROD":
        a, b = _eval_seq(expr.children[0], trace), _eval_seq(expr.children[1], trace)
        n = min(len(a), len(b))
        return tuple(map(lambda i: _clamp_f(a[i] * b[i]), range(n))) if n > 0 else (0.0,)
    if expr.op == "DIFF_ABS":
        a, b = _eval_seq(expr.children[0], trace), _eval_seq(expr.children[1], trace)
        n = min(len(a), len(b))
        return tuple(map(lambda i: _clamp_f(abs(a[i] - b[i])), range(n))) if n > 0 else (0.0,)
    if expr.op == "COND_MASK":
        vals, cond = _eval_seq(expr.children[0], trace), _eval_seq(expr.children[1], trace)
        n = min(len(vals), len(cond))
        kept = tuple(map(lambda p: p[0], filter(lambda p: p[1] > 0.5, zip(vals[:n], cond[:n]))))
        return kept if kept else (0.0,)
    return (0.0,)


def _quantile(seq: Tuple[float, ...], q: float) -> float:
    if not seq:
        return 0.0
    ordered = tuple(sorted(seq))
    idx = min(len(ordered) - 1, max(0, int(round(q * float(len(ordered) - 1)))))
    return ordered[idx]


def eval_seq_expr(expr: SeqExpr, trace: SeqTrace) -> float:
    """Evaluate a scalar-rooted `SeqExpr` program cleanly against one `SeqTrace`."""
    if expr.kind == "seq":
        s = _eval_seq(expr, trace)
        return _clamp_f(sum(s) / float(len(s))) if s else 0.0
    if expr.op == "SCALAR_SUB":
        return _clamp_f(eval_seq_expr(expr.children[0], trace) - eval_seq_expr(expr.children[1], trace))
    if expr.op == "SCALAR_ADD":
        return _clamp_f(eval_seq_expr(expr.children[0], trace) + eval_seq_expr(expr.children[1], trace))
    if expr.op == "RATIO_OF_MEANS":
        a, b = _eval_seq(expr.children[0], trace), _eval_seq(expr.children[1], trace)
        ma = sum(a) / float(len(a)) if a else 0.0
        mb = sum(b) / float(len(b)) if b else 0.0
        return 0.0 if abs(mb) < 1e-6 else _clamp_f(ma / mb)
    s = _eval_seq(expr.children[0], trace)
    if not s:
        return 0.0
    if expr.op == "MEAN":
        return _clamp_f(sum(s) / float(len(s)))
    if expr.op == "VAR":
        m = sum(s) / float(len(s))
        return _clamp_f(sum(map(lambda v: (v - m) ** 2, s)) / float(len(s)))
    if expr.op == "Q90":
        return _clamp_f(_quantile(s, 0.9))
    if expr.op == "Q10":
        return _clamp_f(_quantile(s, 0.1))
    if expr.op == "AUTOCORR_1":
        if len(s) < 2:
            return 0.0
        m = sum(s) / float(len(s))
        v = sum(map(lambda x: (x - m) ** 2, s))
        if v <= 1e-12:
            return 0.0
        cov = sum(map(lambda i: (s[i] - m) * (s[i + 1] - m), range(len(s) - 1)))
        return _clamp_f(cov / v)
    if expr.op == "COS_PHASE":
        mod_m = max(2.0, expr.param)
        fac = 2.0 * math.pi / mod_m
        return _clamp_f(sum(map(lambda x: math.cos(fac * x), s)) / float(len(s)))
    if expr.op == "SIN_PHASE":
        mod_m = max(2.0, expr.param)
        fac = 2.0 * math.pi / mod_m
        return _clamp_f(sum(map(lambda x: math.sin(fac * x), s)) / float(len(s)))
    if expr.op == "TAIL_VS_HEAD_RATIO":
        half = max(1, len(s) // 2)
        mh = sum(s[:half]) / float(half)
        mt = sum(s[-half:]) / float(half)
        return 0.0 if abs(mh) < 1e-6 else _clamp_f(mt / mh)
    return 0.0


@dataclass(frozen=True)
class Stage0SeqAudit:
    """Result of Stage 0 syntactic anti-cheat and coboundary audit for `SeqExpr`."""

    admissible: bool
    reason: str


def _is_telescoping_coboundary(expr: SeqExpr) -> bool:
    if expr.op != "SCALAR_SUB" or len(expr.children) != 2:
        return False
    a, b = expr.children
    if a.op == "MEAN" and b.op == "MEAN":
        sa, sb = a.children[0], b.children[0]
        if sa.op == "LAG" and sa.children[0] == sb:
            return True
        if sb.op == "LAG" and sb.children[0] == sa:
            return True
    return False


def audit_seq_program_stage0(
    expr: SeqExpr,
    forbidden_channels: FrozenSet[str] = DEFAULT_FORBIDDEN_CHANNELS,
    max_depth: int = 5,
    max_nodes: int = 16,
) -> Stage0SeqAudit:
    """Block leaked gauge channels, cyclic coboundaries, and oversized sequence ASTs."""
    if expr.kind != "scalar":
        return Stage0SeqAudit(False, "non_scalar_root")
    bad = tuple(sorted(expr.used_channels() & forbidden_channels))
    if bad:
        return Stage0SeqAudit(False, f"forbidden_channel:{','.join(bad)}")
    if len(expr.used_channels()) == 0:
        return Stage0SeqAudit(False, "empty_channels")
    if _is_telescoping_coboundary(expr):
        return Stage0SeqAudit(False, "cyclic_coboundary_DE0028_DE0049")
    if expr.depth() > max_depth:
        return Stage0SeqAudit(False, f"depth_exceeded:{expr.depth()}>{max_depth}")
    if expr.node_count() > max_nodes:
        return Stage0SeqAudit(False, f"nodes_exceeded:{expr.node_count()}>{max_nodes}")
    return Stage0SeqAudit(True, "ok")


def check_gauge_invariance(
    expr: SeqExpr,
    gauge_pairs: Sequence[Tuple[SeqTrace, SeqTrace]],
    tol: float = 1e-6,
) -> bool:
    """Verify `expr` evaluates identically across original and `9x`/`49x` rescaled gauge copies."""
    return all(map(lambda pair: abs(eval_seq_expr(expr, pair[0]) - eval_seq_expr(expr, pair[1])) <= tol, gauge_pairs))


def _random_seq_node(rng: random.Random, channels: Tuple[str, ...], max_depth: int) -> SeqExpr:
    if max_depth <= 1 or rng.random() < 0.42:
        return SeqExpr(op="CHAN", kind="seq", chan_name=rng.choice(channels))
    if rng.random() < 0.58:
        op = rng.choice(SEQ_UNARY_OPS)
        ch = _random_seq_node(rng, channels, max_depth - 1)
        param = (
            float(rng.choice(LAG_CHOICES))
            if op == "LAG"
            else (
                float(rng.choice(WIN_CHOICES))
                if op in ("WIN_SUM", "WIN_MAX")
                else (
                    rng.choice(EQ_CHOICES)
                    if op == "IND_EQ"
                    else (rng.choice(GT_CHOICES) if op == "IND_GT" else rng.choice(EWMA_CHOICES))
                )
            )
        )
        return SeqExpr(op=op, kind="seq", param=param, children=(ch,))
    op = rng.choice(SEQ_BINARY_OPS)
    if op == "COND_MASK":
        val_ch = _random_seq_node(rng, channels, max_depth - 1)
        cond_leaf = SeqExpr(op="CHAN", kind="seq", chan_name=rng.choice(channels))
        c_op = rng.choice(("IND_EQ", "IND_GT"))
        c_param = rng.choice(EQ_CHOICES) if c_op == "IND_EQ" else rng.choice(GT_CHOICES)
        cond_node = SeqExpr(op=c_op, kind="seq", param=c_param, children=(cond_leaf,))
        return SeqExpr(op="COND_MASK", kind="seq", children=(val_ch, cond_node))
    return SeqExpr(
        op=op,
        kind="seq",
        children=(_random_seq_node(rng, channels, max_depth - 1), _random_seq_node(rng, channels, max_depth - 1)),
    )


def _random_reducer(rng: random.Random, channels: Tuple[str, ...], seq_depth: int) -> SeqExpr:
    roll = rng.random()
    if roll < 0.18:
        return SeqExpr(
            op="RATIO_OF_MEANS",
            kind="scalar",
            children=(_random_seq_node(rng, channels, seq_depth), _random_seq_node(rng, channels, seq_depth)),
        )
    op = rng.choice(SCALAR_UNARY_OPS)
    param = float(rng.choice(MOD_CHOICES)) if op in ("COS_PHASE", "SIN_PHASE") else 0.0
    return SeqExpr(op=op, kind="scalar", param=param, children=(_random_seq_node(rng, channels, seq_depth),))


def random_seq_program(rng: random.Random, channels: Sequence[str], max_depth: int = 3) -> SeqExpr:
    """Sample a random scalar-rooted compositional sequence program."""
    ch_t = tuple(channels)
    seq_d = max(1, min(2, max_depth))
    if rng.random() < 0.35:
        op = rng.choice(SCALAR_PAIR_OPS)
        return SeqExpr(op=op, kind="scalar", children=(_random_reducer(rng, ch_t, seq_d), _random_reducer(rng, ch_t, seq_d)))
    return _random_reducer(rng, ch_t, seq_d)


def mutate_seq_program(expr: SeqExpr, rng: random.Random, channels: Sequence[str], max_depth: int = 3) -> SeqExpr:
    """Apply a single typed subtree or operator mutation to a `SeqExpr`."""
    ch_t = tuple(channels)
    if rng.random() < 0.30:
        return random_seq_program(rng, ch_t, max_depth)
    if expr.kind == "scalar" and expr.op in SCALAR_PAIR_OPS:
        idx = rng.randrange(2)
        new_sub = _random_reducer(rng, ch_t, max(1, min(2, max_depth)))
        new_ch = (new_sub, expr.children[1]) if idx == 0 else (expr.children[0], new_sub)
        return SeqExpr(op=rng.choice(SCALAR_PAIR_OPS), kind="scalar", children=new_ch)
    if expr.kind == "scalar" and len(expr.children) == 1:
        new_op = rng.choice(SCALAR_UNARY_OPS) if rng.random() < 0.50 else expr.op
        new_param = float(rng.choice(MOD_CHOICES)) if new_op in ("COS_PHASE", "SIN_PHASE") else 0.0
        new_child = _random_seq_node(rng, ch_t, max(1, min(2, max_depth)))
        return SeqExpr(op=new_op, kind="scalar", param=new_param, children=(new_child,))
    return random_seq_program(rng, ch_t, max_depth)


def _foil_mask(vals_t: Tuple[float, ...], vals_w: Tuple[float, ...]) -> str:
    t_med = _quantile(vals_t, 0.5)
    t_hi = sum(vals_t) >= sum(vals_w) * (float(len(vals_t)) / float(max(1, len(vals_w))))
    bits = tuple(map(lambda v: "1" if ((v < t_med) if t_hi else (v > t_med)) else "0", vals_w[:16]))
    return "".join(bits)


def evolve_pricing_candidates(
    traces_t: Sequence[SeqTrace],
    traces_w: Sequence[SeqTrace],
    lambda_t: Sequence[float],
    lambda_w: Sequence[float],
    channels: Sequence[str],
    rng: random.Random,
    n_evals: int = 160,
    top_k: int = 8,
    seed_programs: Sequence[SeqExpr] = (),
    gauge_pairs: Sequence[Tuple[SeqTrace, SeqTrace]] = (),
    forbidden_channels: FrozenSet[str] = DEFAULT_FORBIDDEN_CHANNELS,
    expr_registry: Optional[Dict[str, SeqExpr]] = None,
) -> Tuple[PricingCandidate, ...]:
    """Run behavioural foil-mask MAP-Elites pricing search against the active Farkas dual."""
    tt, tw = tuple(traces_t), tuple(traces_w)
    lt, lw = tuple(lambda_t), tuple(lambda_w)
    ch_t = tuple(channels)

    def _score_prog(prog: SeqExpr) -> Optional[PricingCandidate]:
        if not audit_seq_program_stage0(prog, forbidden_channels=forbidden_channels).admissible:
            return None
        if gauge_pairs and not check_gauge_invariance(prog, gauge_pairs):
            return None
        vt = tuple(map(lambda tr: eval_seq_expr(prog, tr), tt))
        vw = tuple(map(lambda tr: eval_seq_expr(prog, tr), tw))
        rc = farkas_reduced_cost(vt, vw, lt, lw)
        name = prog.to_formula()
        if expr_registry is not None and rc > 1e-9:
            expr_registry[name] = prog
        return PricingCandidate(
            name=name,
            values_t=vt,
            values_w=vw,
            reduced_cost=rc,
            complexity=prog.node_count(),
            descriptor=f"mask={_foil_mask(vt, vw)}",
        )

    def _insert(
        archive: Dict[str, Tuple[SeqExpr, PricingCandidate]],
        prog: SeqExpr,
    ) -> Dict[str, Tuple[SeqExpr, PricingCandidate]]:
        cand = _score_prog(prog)
        if cand is None or cand.reduced_cost <= 1e-9:
            return archive
        key = cand.descriptor
        prev = archive.get(key)
        if prev is None or cand.reduced_cost > prev[1].reduced_cost:
            nxt = dict(archive)
            nxt[key] = (prog, cand)
            return nxt
        return archive

    seeded_arch: Dict[str, Tuple[SeqExpr, PricingCandidate]] = functools.reduce(_insert, seed_programs, {})

    def _step(
        archive: Dict[str, Tuple[SeqExpr, PricingCandidate]],
        _k: int,
    ) -> Dict[str, Tuple[SeqExpr, PricingCandidate]]:
        prog = (
            mutate_seq_program(rng.choice(tuple(archive.values()))[0], rng, ch_t, max_depth=3)
            if (archive and rng.random() < 0.65)
            else random_seq_program(rng, ch_t, max_depth=3)
        )
        return _insert(archive, prog)

    final_arch = functools.reduce(_step, range(n_evals), seeded_arch)
    ranked = tuple(sorted(map(lambda item: item[1], final_arch.values()), key=lambda c: (c.reduced_cost, -0.005 * float(c.complexity)), reverse=True))
    return ranked[:top_k]


__all__ = [
    "DEFAULT_FORBIDDEN_CHANNELS",
    "SCALAR_PAIR_OPS",
    "SCALAR_UNARY_OPS",
    "SEQ_BINARY_OPS",
    "SEQ_UNARY_OPS",
    "SeqExpr",
    "SeqTrace",
    "Stage0SeqAudit",
    "audit_seq_program_stage0",
    "check_gauge_invariance",
    "eval_seq_expr",
    "evolve_pricing_candidates",
    "mutate_seq_program",
    "random_seq_program",
]

# APAF Bioinformatics | seq_dsl.py | Approved | 2027-01-02
