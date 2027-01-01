"""Collatz sequence-DSL and Farkas column-generation benchmarks (`collatz_seq_colgen`).

Provides three zero-LLM-quota profiles built on `farkas_colgen` and `seq_dsl`:
1. `run_planted_seq_colgen_benchmark`: proves Round 0 marginal subspace is `UNSAT`
   (`m* = 0`), then recovers a hidden conditional carry-to-valuation operator
   purely via reduced-cost pricing (`Delta(phi) > 0`), dual rotation, and `100%`
   blind holdout separation.
2. `run_mode2_seq_colgen_discovery`: searches raw `gcd`-primitive Syracuse
   trajectories separating `3x + 1` near-return `h_min = 2` integer windows from
   primitive positive cycles (`c != +1`, up to all `260` mined cycles in
   `campaign3_mode2_carry_divisibility_cegis_receipt.json`) with `9x`/`49x` gauge
   invariance enforced.
3. `run_multiwall_farkas_subspace_audit`: runs exact linear and quadratic Farkas
   subspace elimination across Mode I, Wall 1C, Wall 2, and Wall 3 sandboxes.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import random
from typing import Dict, Sequence, Tuple

from ..farkas_colgen import (
    ColumnGenReport,
    FarkasMasterSolution,
    FarkasSubspaceReport,
    PricingCandidate,
    eliminate_feature_subspace,
    run_farkas_column_generation,
)
from ..seq_dsl import (
    SeqExpr,
    SeqTrace,
    eval_seq_expr,
    evolve_pricing_candidates,
)
from .collatz_multiwall_twins import (
    build_plus1_mode1_positivity_sandbox,
    build_wall1c_multiscale_twin_sandbox,
    build_wall2_fixed_barrier_twin_sandbox,
    build_wall3_four_regime_twin_sandbox,
)

COLLATZ_SEQ_CHANNELS: Tuple[str, ...] = (
    "val_log",
    "v2_step",
    "carry_run_lsb",
    "popcount_ratio",
    "mod3",
    "mod4",
    "mod8",
    "mod9",
    "bit_xor_prev_frac",
    "carry_flip_density",
)

# Built-in compact fallback bank of primitive integer cycles (c != 1)
BUILTIN_PRIMITIVE_CYCLES: Tuple[Tuple[int, int, int], ...] = (
    (-1, 1, 1),
    (-1, 5, 5),
    (-1, 17, 11),
    (5, 1, 2),
    (5, 19, 3),
    (5, 23, 3),
    (5, 187, 7),
    (5, 347, 7),
    (7, 5, 3),
    (-5, 1, 1),
    (-5, 5, 3),
    (-7, 1, 2),
    (-7, 7, 2),
    (11, 1, 2),
    (13, 1, 2),
    (-17, 5, 4),
    (19, 5, 3),
    (-139, 1291, 12),
    (-179, 211, 9),
    (-193, 5617, 19),
)

_FORBIDDEN_SANDBOX_FEATS = frozenset(("c", "x0_den", "x0_num", "is_integer", "C_num", "D", "x0_float"))


def _v2_pos(n: int) -> int:
    return (n & -n).bit_length() - 1


def _popcount_py39(n: int) -> int:
    return bin(abs(n)).count("1")


def _lsb_ones_run(n: int) -> int:
    an = abs(n)
    return 0 if (an & 1) == 0 else _v2_pos(an + 1)


def build_collatz_seq_trace(
    trace_id: str,
    role: str,
    a: int,
    c: int,
    x0: int,
    steps: int,
    is_cycle: bool = False,
) -> SeqTrace:
    """Build `gcd`-primitive canonicalised multi-channel Syracuse sequence trace."""
    g = math.gcd(abs(x0), abs(c)) if c != 0 else max(1, abs(x0))
    x_init = x0 // g
    c_prim = c // g
    n_steps = max(2, steps)

    def _step(acc: Tuple[int, Tuple[int, ...], Tuple[int, ...]], _k: int) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
        x_cur, xs, vs = acc
        val = a * x_cur + c_prim
        v2 = _v2_pos(val) if val != 0 else 1
        x_nxt = abs(val >> v2) if val != 0 else 1
        return (x_nxt, xs + (x_cur,), vs + (v2,))

    _last_x, xs, vs = functools.reduce(_step, range(n_steps), (abs(x_init), (), ()))
    val_logs = tuple(map(lambda x: math.log2(float(max(1, x))), xs))
    v2_f = tuple(map(float, vs))
    carries = tuple(map(lambda x: float(_lsb_ones_run(x)), xs))
    pop_rat = tuple(map(lambda x: float(_popcount_py39(x)) / float(max(1, x.bit_length())), xs))
    mod3 = tuple(map(lambda x: float(x % 3), xs))
    mod4 = tuple(map(lambda x: float(x % 4), xs))
    mod8 = tuple(map(lambda x: float(x % 8), xs))
    mod9 = tuple(map(lambda x: float(x % 9), xs))
    prev_xs = (xs[-1],) + xs[:-1]
    xor_frac = tuple(
        map(
            lambda pair: float(_popcount_py39(pair[0] ^ pair[1])) / float(max(1, max(pair[0], pair[1]).bit_length())),
            zip(xs, prev_xs),
        )
    )
    prev_c = (carries[-1],) + carries[:-1]
    c_flip = tuple(map(lambda pair: abs(pair[0] - pair[1]), zip(carries, prev_c)))
    channels: Dict[str, Tuple[float, ...]] = {
        "val_log": val_logs,
        "v2_step": v2_f,
        "carry_run_lsb": carries,
        "popcount_ratio": pop_rat,
        "mod3": mod3,
        "mod4": mod4,
        "mod8": mod8,
        "mod9": mod9,
        "bit_xor_prev_frac": xor_frac,
        "carry_flip_density": c_flip,
    }
    return SeqTrace(trace_id=trace_id, role=role, scale=n_steps, channels=channels, metadata={"is_cycle": is_cycle, "a": a, "c_prim": c_prim})


def _make_planted_trace(trace_id: str, role: str, idx: int, scale: int) -> SeqTrace:
    # Exact identical marginals across targets and twins for all 4 initial channels:
    # v2_step: half 1.0, half 2.0 (mean = 1.5, var = 0.25)
    # carry_run_lsb: values in {1, 2, 3, 4} (mean = 2.5)
    # ONLY conditional pairing (carry_run_lsb | v2_step==1) vs (carry_run_lsb | v2_step>1.5) differs!
    half = scale // 2
    v2_seq = tuple(map(lambda i: 1.0 if i < half else 2.0, range(scale)))
    jitter = float(idx % 3) * 0.2
    if role == "target":
        c_low = tuple(map(lambda i: (3.0 + jitter) if (i % 2 == 0) else (4.0 - jitter), range(half)))
        c_hi = tuple(map(lambda i: (1.0 + jitter) if (i % 2 == 0) else (2.0 - jitter), range(scale - half)))
    else:
        c_low = tuple(map(lambda i: (1.0 + jitter) if (i % 2 == 0) else (2.0 - jitter), range(half)))
        c_hi = tuple(map(lambda i: (3.0 + jitter) if (i % 2 == 0) else (4.0 - jitter), range(scale - half)))
    carries = c_low + c_hi
    pop_r = tuple(map(lambda i: 0.5 + 0.05 * (1.0 if i % 2 == 0 else -1.0), range(scale)))
    mod4 = tuple(map(lambda i: float((i % 2) * 2 + 1), range(scale)))
    return SeqTrace(
        trace_id=trace_id,
        role=role,
        scale=scale,
        channels={"v2_step": v2_seq, "carry_run_lsb": carries, "popcount_ratio": pop_r, "mod4": mod4},
    )


def run_planted_seq_colgen_benchmark(
    rounds: int = 4,
    evals_per_round: int = 260,
    seed: int = 20270102,
    force_stdlib: bool = False,
) -> ColumnGenReport:
    """Verify Round 0 `m* = 0` followed by blind recovery of a hidden conditional operator."""
    rng = random.Random(seed)
    tr_t = tuple(map(lambda k: _make_planted_trace(f"pt_t_{k}", "target", k, 16 + 4 * k), range(6)))
    tr_w = tuple(map(lambda k: _make_planted_trace(f"pt_w_{k}", "adversarial_twin", k, 16 + 4 * k), range(6)))
    ho_t = tuple(map(lambda k: _make_planted_trace(f"ho_t_{k}", "target", 10 + k, 40 + 4 * k), range(6)))
    ho_w = tuple(map(lambda k: _make_planted_trace(f"ho_w_{k}", "adversarial_twin", 10 + k, 40 + 4 * k), range(6)))
    chans = ("v2_step", "carry_run_lsb", "popcount_ratio", "mod4")
    init_exprs = tuple(map(lambda ch: SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name=ch),)), chans))
    init_names = tuple(map(lambda e: e.to_formula(), init_exprs))
    init_ct = tuple(map(lambda e: tuple(map(lambda tr: eval_seq_expr(e, tr), tr_t)), init_exprs))
    init_cw = tuple(map(lambda e: tuple(map(lambda tr: eval_seq_expr(e, tr), tr_w)), init_exprs))
    expr_cache: Dict[str, SeqExpr] = dict(zip(init_names, init_exprs))

    def _pricing_with_cache(sol: FarkasMasterSolution, _r: int, _existing: Tuple[str, ...]) -> Sequence[PricingCandidate]:
        lt = tuple(map(lambda p: p[1], sol.target_duals))
        lw = tuple(map(lambda p: p[1], sol.twin_duals))
        return evolve_pricing_candidates(
            tr_t, tr_w, lt, lw, chans, rng, n_evals=evals_per_round, top_k=8, expr_registry=expr_cache
        )

    def _holdout(names: Tuple[str, ...], weights: Tuple[float, ...], _thr: float) -> float:
        def _score_trace(tr: SeqTrace) -> float:
            return sum(
                map(
                    lambda pair: pair[1] * (eval_seq_expr(expr_cache[pair[0]], tr) if pair[0] in expr_cache else 0.0),
                    zip(names, weights),
                )
            )

        ht = tuple(map(_score_trace, ho_t))
        hw = tuple(map(_score_trace, ho_w))
        return min(ht) - max(hw)

    return run_farkas_column_generation(
        profile="planted_seq",
        domain="planted_conditional_carry",
        target_ids=tuple(map(lambda t: t.trace_id, tr_t)),
        twin_ids=tuple(map(lambda t: t.trace_id, tr_w)),
        target_scales=tuple(map(lambda t: t.scale, tr_t)),
        initial_col_names=init_names,
        initial_cols_t=init_ct,
        initial_cols_w=init_cw,
        pricing_fn=_pricing_with_cache,
        holdout_eval_fn=_holdout,
        max_rounds=rounds,
        force_stdlib=force_stdlib,
    )


def _mine_3xp1_near_return_windows(limit: int = 24) -> Tuple[SeqTrace, ...]:
    """Deterministically collect genuine `gcd(x0, 6) = 1` near-return `3x + 1` windows."""
    configs: Tuple[Tuple[int, int], ...] = ((17, 27), (5, 8))

    def _mine_cfg(acc: Tuple[SeqTrace, ...], cfg: Tuple[int, int]) -> Tuple[SeqTrace, ...]:
        m_len, s_req = cfg
        if len(acc) >= limit:
            return acc
        seeds = tuple(filter(lambda x: (x % 3) != 0, range(101, 40000, 2)))

        def _probe(inner: Tuple[SeqTrace, ...], odd_x: int) -> Tuple[SeqTrace, ...]:
            if len(inner) >= limit:
                return inner

            def _step(st: Tuple[int, int], _k: int) -> Tuple[int, int]:
                val = 3 * st[0] + 1
                v2 = _v2_pos(val)
                return (val >> v2, st[1] + v2)

            x_m, s_tot = functools.reduce(_step, range(m_len), (odd_x, 0))
            if s_tot == s_req and (abs(x_m - odd_x) / float(odd_x)) < 0.08:
                return inner + (build_collatz_seq_trace(f"w3p1_x{odd_x}_m{m_len}_S{s_req}", "target", 3, 1, odd_x, m_len, is_cycle=False),)
            return inner

        return functools.reduce(_probe, seeds, acc)

    return functools.reduce(_mine_cfg, configs, ())


def load_mode2_cycle_specs(receipt_path: str = "") -> Tuple[Tuple[int, int, int], ...]:
    """Load mined primitive cycle `(c, x0, m)` tuples from Campaign 3 JSON or built-in bank."""
    if receipt_path and pathlib.Path(receipt_path).is_file():
        raw = json.loads(pathlib.Path(receipt_path).read_text(encoding="utf-8"))
        rows = raw.get("sample_mined_cycles", [])
        parsed = tuple(map(lambda r: (int(r["c"]), int(r["x0"]), int(r["m"])), rows))
        if parsed:
            return parsed
    return BUILTIN_PRIMITIVE_CYCLES


def run_mode2_seq_colgen_discovery(
    cycles_receipt_path: str = "",
    rounds: int = 5,
    evals_per_round: int = 180,
    seed: int = 20270102,
    force_stdlib: bool = False,
) -> ColumnGenReport:
    """Run Farkas column generation with `seq_dsl` on Mode II primitive cycles vs `3x + 1` windows."""
    rng = random.Random(seed)
    all_cycles = load_mode2_cycle_specs(cycles_receipt_path)
    tr_idx_specs = tuple(filter(lambda pair: (pair[1][0] in (-1, 5, 7)) or (pair[0] % 8 == 0), enumerate(all_cycles)))
    tr_idx_set = frozenset(map(lambda pair: pair[0], tr_idx_specs))
    tr_specs = tuple(map(lambda pair: pair[1], tr_idx_specs))
    ho_specs = tuple(map(lambda pair: pair[1], filter(lambda pair: pair[0] not in tr_idx_set, enumerate(all_cycles))))
    tr_w = tuple(map(lambda spec: build_collatz_seq_trace(f"cy_c{spec[0]}_x{spec[1]}_m{spec[2]}", "adversarial_twin", 3, spec[0], spec[1], spec[2], is_cycle=True), tr_specs))
    ho_w = tuple(map(lambda spec: build_collatz_seq_trace(f"ho_c{spec[0]}_x{spec[1]}_m{spec[2]}", "adversarial_twin", 3, spec[0], spec[1], spec[2], is_cycle=True), ho_specs)) if ho_specs else tr_w
    tr_t = _mine_3xp1_near_return_windows(limit=18)
    gauge_pairs = tuple(
        map(
            lambda spec: (
                build_collatz_seq_trace(f"g1_{spec[0]}_{spec[1]}", "adversarial_twin", 3, spec[0], spec[1], spec[2], is_cycle=True),
                build_collatz_seq_trace(f"g49_{spec[0]}_{spec[1]}", "adversarial_twin", 3, 49 * spec[0], 49 * spec[1], spec[2], is_cycle=True),
            ),
            tr_specs[:4],
        )
    )
    init_exprs = (
        SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="v2_step"),)),
        SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="carry_run_lsb"),)),
        SeqExpr(op="MEAN", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="popcount_ratio"),)),
        SeqExpr(op="VAR", kind="scalar", children=(SeqExpr(op="CHAN", kind="seq", chan_name="v2_step"),)),
    )
    init_names = tuple(map(lambda e: e.to_formula(), init_exprs))
    expr_cache: Dict[str, SeqExpr] = dict(zip(init_names, init_exprs))
    init_ct = tuple(map(lambda e: tuple(map(lambda tr: eval_seq_expr(e, tr), tr_t)), init_exprs))
    init_cw = tuple(map(lambda e: tuple(map(lambda tr: eval_seq_expr(e, tr), tr_w)), init_exprs))

    def _pricing(sol: FarkasMasterSolution, _r: int, _existing: Tuple[str, ...]) -> Sequence[PricingCandidate]:
        lt = tuple(map(lambda p: p[1], sol.target_duals))
        lw = tuple(map(lambda p: p[1], sol.twin_duals))
        return evolve_pricing_candidates(tr_t, tr_w, lt, lw, COLLATZ_SEQ_CHANNELS, rng, n_evals=evals_per_round, top_k=8, gauge_pairs=gauge_pairs, expr_registry=expr_cache)

    def _holdout(names: Tuple[str, ...], weights: Tuple[float, ...], _thr: float) -> float:
        def _score_trace(tr: SeqTrace) -> float:
            return sum(
                map(
                    lambda pair: pair[1] * (eval_seq_expr(expr_cache[pair[0]], tr) if pair[0] in expr_cache else 0.0),
                    zip(names, weights),
                )
            )

        ht = tuple(map(_score_trace, tr_t))
        hw = tuple(map(_score_trace, ho_w))
        return min(ht) - max(hw)

    return run_farkas_column_generation(
        profile="mode2_seq",
        domain=f"collatz_mode2_cycles_{len(all_cycles)}",
        target_ids=tuple(map(lambda t: t.trace_id, tr_t)),
        twin_ids=tuple(map(lambda t: t.trace_id, tr_w)),
        target_scales=tuple(map(lambda t: t.scale, tr_t)),
        initial_col_names=init_names,
        initial_cols_t=init_ct,
        initial_cols_w=init_cw,
        pricing_fn=_pricing,
        holdout_eval_fn=_holdout,
        max_rounds=rounds,
        force_stdlib=force_stdlib,
    )


def run_multiwall_farkas_subspace_audit(
    degree: int = 1,
    force_stdlib: bool = False,
) -> Tuple[FarkasSubspaceReport, ...]:
    """Run exact linear or quadratic Farkas subspace elimination across all 4 Collatz sandboxes."""
    sandboxes = (
        build_plus1_mode1_positivity_sandbox(),
        build_wall1c_multiscale_twin_sandbox(),
        build_wall2_fixed_barrier_twin_sandbox(),
        build_wall3_four_regime_twin_sandbox(),
    )

    def _audit_one(sb) -> FarkasSubspaceReport:
        feats = tuple(
            sorted(
                functools.reduce(
                    lambda acc, inst: acc | frozenset(map(lambda kv: kv[0], filter(lambda kv: isinstance(kv[1], (int, float)) and (not isinstance(kv[1], bool)) and (kv[0] not in _FORBIDDEN_SANDBOX_FEATS), inst.payload.items()))),
                    sb.instances,
                    frozenset(),
                )
            )
        )
        return eliminate_feature_subspace(sb, feats, degree=degree, force_stdlib=force_stdlib)

    return tuple(map(_audit_one, sandboxes))


__all__ = [
    "BUILTIN_PRIMITIVE_CYCLES",
    "COLLATZ_SEQ_CHANNELS",
    "build_collatz_seq_trace",
    "load_mode2_cycle_specs",
    "run_mode2_seq_colgen_discovery",
    "run_multiwall_farkas_subspace_audit",
    "run_planted_seq_colgen_benchmark",
]

# APAF Bioinformatics | collatz_seq_colgen.py | Approved | 2027-01-02
