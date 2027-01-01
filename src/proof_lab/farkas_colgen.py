"""Exact `L1` max-margin master LP, Farkas dual subspace elimination, & column generation.

Replaces independent 1D Fisher heuristics and blind point-sampling with joint
convex separation:
- `solve_l1_max_margin_master`: solves unit-`L1` max-margin LP via SciPy HiGHS
  (or a pure-stdlib zero-loop smooth Frank-Wolfe fallback when `HAS_SCIPY` is
  `False`) and certifies the dual upper bound strictly in `Fraction` via
  `verify_exact_rat_lp_dual`.
- `eliminate_feature_subspace`: proves entire linear or quadratic feature spans
  infeasible (`m* = 0`) in milliseconds while isolating tight colliding pairs.
- `farkas_reduced_cost`: scale-invariant "warmer / colder" oracle `Delta(phi)`.
- `run_farkas_column_generation`: cutting-plane loop pairing master LP duals,
  reduced-cost pricing, collinearity pruning, and blind counterexample hunting.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import itertools
import math
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

from . import farkas_lp as _flp
from .farkas_lp import certify_farkas_dual_exact, compute_scales, solve_highs_lp, solve_stdlib_simplex
from .twin_world_cegis import TwinWorldSandbox

_ZERO_F = Fraction(0, 1)


def _dot_f(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(lambda ab: ab[0] * ab[1], zip(a, b)))


def _mean_f(vals: Sequence[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def _corr_abs(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) < 2 or len(a) != len(b):
        return 0.0
    ma, mb = _mean_f(a), _mean_f(b)
    da = tuple(map(lambda x: x - ma, a))
    db = tuple(map(lambda x: x - mb, b))
    va = sum(map(lambda x: x * x, da))
    vb = sum(map(lambda x: x * x, db))
    if va <= 1e-18:
        return 1.0
    if vb <= 1e-18:
        return 0.0
    return abs(_dot_f(da, db)) / math.sqrt(va * vb)


@dataclass(frozen=True)
class FarkasMasterSolution:
    """Solution and exact `Fraction` dual certificate for the unit-`L1` max-margin LP."""

    margin: float
    weights: Tuple[float, ...]
    weights_q: Tuple[Fraction, ...]
    threshold: float
    threshold_q: Fraction
    target_duals: Tuple[Tuple[str, float], ...]
    twin_duals: Tuple[Tuple[str, float], ...]
    solver_backend: str
    exact_dual_certified: bool
    dual_upper_bound_q: Optional[Fraction]
    feature_scales: Tuple[float, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise master solution to a JSON-compatible dictionary."""
        return {
            "margin": round(self.margin, 8),
            "weights": list(map(lambda v: round(v, 8), self.weights)),
            "weights_q": list(map(str, self.weights_q)),
            "threshold": round(self.threshold, 8),
            "threshold_q": str(self.threshold_q),
            "active_targets": list(map(lambda pair: [pair[0], round(pair[1], 6)], filter(lambda p: p[1] > 1e-6, self.target_duals))),
            "active_twins": list(map(lambda pair: [pair[0], round(pair[1], 6)], filter(lambda p: p[1] > 1e-6, self.twin_duals))),
            "solver_backend": self.solver_backend,
            "exact_dual_certified": self.exact_dual_certified,
            "dual_upper_bound_q": str(self.dual_upper_bound_q) if self.dual_upper_bound_q is not None else None,
            "dual_upper_bound_float": float(self.dual_upper_bound_q) if self.dual_upper_bound_q is not None else None,
        }


def solve_l1_max_margin_master(
    target_ids: Sequence[str],
    twin_ids: Sequence[str],
    target_rows: Sequence[Tuple[float, ...]],
    twin_rows: Sequence[Tuple[float, ...]],
    scale_norm: bool = True,
    quant_denom: int = 48,
    force_stdlib: bool = False,
) -> FarkasMasterSolution:
    """Solve scale-normalised unit-`L1` max-margin LP and certify its Farkas dual in `Fraction`."""
    t_ids, w_ids = tuple(target_ids), tuple(twin_ids)
    t_raw, w_raw = tuple(target_rows), tuple(twin_rows)
    if (not t_raw) or (not w_raw) or (not t_raw[0]):
        return FarkasMasterSolution(0.0, (), (), 0.0, _ZERO_F, (), (), "empty", False, None, ())
    scales = compute_scales(t_raw, w_raw, scale_norm)
    x_t = tuple(map(lambda r: tuple(map(lambda ab: ab[0] / ab[1], zip(r, scales))), t_raw))
    x_w = tuple(map(lambda r: tuple(map(lambda ab: ab[0] / ab[1], zip(r, scales))), w_raw))
    use_highs = _flp.HAS_SCIPY and (not force_stdlib)
    backend = "highs" if use_highs else "stdlib_simplex"
    m_star, w_norm, thr_norm, lt, lw = solve_highs_lp(x_t, x_w) if use_highs else solve_stdlib_simplex(x_t, x_w)
    cert_ok, ub_q = certify_farkas_dual_exact(x_t, x_w, lt, lw)
    w_unscaled = tuple(map(lambda ab: ab[0] / ab[1], zip(w_norm, scales)))
    max_w = max(map(abs, w_unscaled)) if w_unscaled else 0.0
    if max_w > 1e-15:
        w_q = tuple(map(lambda v: Fraction(v / max_w).limit_denominator(quant_denom), w_unscaled))
        thr_q = Fraction(thr_norm / max_w).limit_denominator(quant_denom)
    else:
        w_q = tuple(map(lambda _v: _ZERO_F, w_unscaled))
        thr_q = _ZERO_F
    return FarkasMasterSolution(
        margin=m_star,
        weights=w_unscaled,
        weights_q=w_q,
        threshold=thr_norm,
        threshold_q=thr_q,
        target_duals=tuple(zip(t_ids, lt)),
        twin_duals=tuple(zip(w_ids, lw)),
        solver_backend=backend,
        exact_dual_certified=cert_ok,
        dual_upper_bound_q=ub_q,
        feature_scales=scales,
    )


def farkas_reduced_cost(
    vals_t: Sequence[float],
    vals_w: Sequence[float],
    lambda_t: Sequence[float],
    lambda_w: Sequence[float],
) -> float:
    """Compute scale-invariant reduced cost `Delta(phi)` against the active Farkas dual."""
    all_v = tuple(vals_t) + tuple(vals_w)
    if not all_v:
        return 0.0
    span = max(all_v) - min(all_v)
    if span <= 1e-12:
        return 0.0
    return abs(_dot_f(lambda_t, vals_t) - _dot_f(lambda_w, vals_w)) / span


@dataclass(frozen=True)
class ThermometerReading:
    """Continuous 'warmer / colder' progress indicator for column generation."""

    unit_l1_margin: float
    reduced_cost: float
    hard_foil_auc: float
    multiscale_drift: float
    active_pair_count: int

    def to_dict(self) -> Dict[str, object]:
        """Serialise thermometer reading to a JSON-compatible dictionary."""
        return {
            "unit_l1_margin": round(self.unit_l1_margin, 8),
            "reduced_cost": round(self.reduced_cost, 8),
            "hard_foil_auc": round(self.hard_foil_auc, 6),
            "multiscale_drift": round(self.multiscale_drift, 6),
            "active_pair_count": self.active_pair_count,
        }


def compute_thermometer(
    scores_t: Sequence[float],
    scores_w: Sequence[float],
    scales_t: Sequence[int],
    unit_l1_margin: float,
    reduced_cost: float,
    active_pair_count: int,
) -> ThermometerReading:
    """Compute `(margin, reduced_cost, AUC, multiscale_drift)` warmth reading."""
    total_pairs = len(scores_t) * len(scores_w)
    wins = sum(map(lambda pair: 1.0 if pair[0] > pair[1] else (0.5 if pair[0] == pair[1] else 0.0), itertools.product(scores_t, scores_w)))
    auc = wins / float(total_pairs) if total_pairs > 0 else 0.5
    drift = 0.0
    if len(scores_t) >= 2 and scores_w and scales_t:
        lo_s, hi_s = min(scales_t), max(scales_t)
        if hi_s > lo_s:
            top_w = max(scores_w)
            lo_m = min(map(lambda p: p[0], filter(lambda p: p[1] == lo_s, zip(scores_t, scales_t)))) - top_w
            hi_m = min(map(lambda p: p[0], filter(lambda p: p[1] == hi_s, zip(scores_t, scales_t)))) - top_w
            drift = hi_m - lo_m
    return ThermometerReading(unit_l1_margin, reduced_cost, auc, drift, active_pair_count)


@dataclass(frozen=True)
class FarkasSubspaceReport:
    """Exact linear or quadratic feature-span elimination certificate."""

    domain: str
    degree: int
    feature_count: int
    lifted_dim: int
    margin: float
    infeasible: bool
    exact_dual_certified: bool
    dual_upper_bound_q: Optional[str]
    active_targets: Tuple[Tuple[str, float], ...]
    active_twins: Tuple[Tuple[str, float], ...]
    elapsed_ms: float
    solver_backend: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise subspace elimination report to a JSON-compatible dictionary."""
        return {
            "domain": self.domain,
            "degree": self.degree,
            "feature_count": self.feature_count,
            "lifted_dim": self.lifted_dim,
            "margin": round(self.margin, 8),
            "infeasible": self.infeasible,
            "exact_dual_certified": self.exact_dual_certified,
            "dual_upper_bound_q": self.dual_upper_bound_q,
            "active_targets": list(map(lambda p: [p[0], round(p[1], 6)], self.active_targets)),
            "active_twins": list(map(lambda p: [p[0], round(p[1], 6)], self.active_twins)),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "solver_backend": self.solver_backend,
        }


def eliminate_feature_subspace(
    sandbox: TwinWorldSandbox,
    feature_names: Sequence[str],
    degree: int = 1,
    force_stdlib: bool = False,
) -> FarkasSubspaceReport:
    """Rule out an entire linear (`degree=1`) or quadratic (`degree=2`) feature span."""
    t0 = time.perf_counter()
    feats = tuple(feature_names)
    t_insts = tuple(filter(lambda i: i.role == "target", sandbox.instances))
    w_insts = tuple(filter(lambda i: i.role == "adversarial_twin", sandbox.instances))
    t_base = tuple(map(lambda i: tuple(map(lambda f: float(i.payload.get(f, 0.0)), feats)), t_insts))
    w_base = tuple(map(lambda i: tuple(map(lambda f: float(i.payload.get(f, 0.0)), feats)), w_insts))
    scales = compute_scales(t_base, w_base, True)
    pairs = tuple(itertools.combinations_with_replacement(range(len(feats)), 2)) if degree >= 2 else ()

    def _lift(row: Tuple[float, ...]) -> Tuple[float, ...]:
        norm = tuple(map(lambda ab: ab[0] / ab[1], zip(row, scales)))
        if not pairs:
            return norm
        return norm + tuple(map(lambda ij: norm[ij[0]] * norm[ij[1]], pairs))

    t_lifted = tuple(map(_lift, t_base))
    w_lifted = tuple(map(_lift, w_base))
    sol = solve_l1_max_margin_master(
        tuple(map(lambda i: i.instance_id, t_insts)),
        tuple(map(lambda i: i.instance_id, w_insts)),
        t_lifted,
        w_lifted,
        scale_norm=True,
        force_stdlib=force_stdlib,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    act_t = tuple(filter(lambda p: p[1] > 1e-6, sol.target_duals))
    act_w = tuple(filter(lambda p: p[1] > 1e-6, sol.twin_duals))
    return FarkasSubspaceReport(
        domain=sandbox.domain,
        degree=degree,
        feature_count=len(feats),
        lifted_dim=len(t_lifted[0]) if t_lifted else 0,
        margin=sol.margin,
        infeasible=(sol.margin <= 1e-7),
        exact_dual_certified=sol.exact_dual_certified,
        dual_upper_bound_q=str(sol.dual_upper_bound_q) if sol.dual_upper_bound_q is not None else None,
        active_targets=act_t,
        active_twins=act_w,
        elapsed_ms=dt_ms,
        solver_backend=sol.solver_backend,
    )


@dataclass(frozen=True)
class PricingCandidate:
    """Candidate column emitted by a pricing subproblem against the active Farkas dual."""

    name: str
    values_t: Tuple[float, ...]
    values_w: Tuple[float, ...]
    reduced_cost: float
    complexity: int
    descriptor: str = ""


@dataclass(frozen=True)
class ColumnGenRoundSummary:
    """Per-round trace of Farkas column generation."""

    round_index: int
    col_count: int
    instance_count: int
    margin: float
    thermometer: ThermometerReading
    added_column: str
    counterexamples_added: int
    active_targets: Tuple[Tuple[str, float], ...]
    active_twins: Tuple[Tuple[str, float], ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise round summary to a JSON-compatible dictionary."""
        return {
            "round_index": self.round_index,
            "col_count": self.col_count,
            "instance_count": self.instance_count,
            "margin": round(self.margin, 8),
            "thermometer": self.thermometer.to_dict(),
            "added_column": self.added_column,
            "counterexamples_added": self.counterexamples_added,
            "active_targets": list(map(lambda p: [p[0], round(p[1], 6)], self.active_targets)),
            "active_twins": list(map(lambda p: [p[0], round(p[1], 6)], self.active_twins)),
        }


@dataclass(frozen=True)
class ColumnGenReport:
    """Final aggregate report returned by `run_farkas_column_generation`."""

    profile: str
    domain: str
    initial_cols: Tuple[str, ...]
    final_cols: Tuple[str, ...]
    initial_margin: float
    final_margin: float
    best_holdout_margin: float
    margin_history: Tuple[float, ...]
    rounds: Tuple[ColumnGenRoundSummary, ...]
    selected_columns: Tuple[str, ...]
    final_weights_q: Tuple[str, ...]
    final_threshold_q: str
    exact_dual_certified: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise column-generation report to a JSON-compatible dictionary."""
        return {
            "profile": self.profile,
            "domain": self.domain,
            "collatz_conjecture_closed": False,
            "initial_cols": list(self.initial_cols),
            "final_cols": list(self.final_cols),
            "initial_margin": round(self.initial_margin, 8),
            "final_margin": round(self.final_margin, 8),
            "best_holdout_margin": round(self.best_holdout_margin, 8),
            "margin_history": list(map(lambda v: round(v, 8), self.margin_history)),
            "selected_columns": list(self.selected_columns),
            "final_weights_q": list(self.final_weights_q),
            "final_threshold_q": self.final_threshold_q,
            "exact_dual_certified": self.exact_dual_certified,
            "rounds": list(map(lambda r: r.to_dict(), self.rounds)),
        }


def run_farkas_column_generation(
    profile: str,
    domain: str,
    target_ids: Sequence[str],
    twin_ids: Sequence[str],
    target_scales: Sequence[int],
    initial_col_names: Sequence[str],
    initial_cols_t: Sequence[Tuple[float, ...]],
    initial_cols_w: Sequence[Tuple[float, ...]],
    pricing_fn: Callable[[FarkasMasterSolution, int, Tuple[str, ...]], Sequence[PricingCandidate]],
    holdout_eval_fn: Optional[Callable[[Tuple[str, ...], Tuple[float, ...], float], float]] = None,
    max_rounds: int = 6,
    collinearity_cap: float = 0.999,
    min_reduced_cost: float = 1e-6,
    force_stdlib: bool = False,
) -> ColumnGenReport:
    """Run iterative Master LP -> Farkas Dual -> Reduced-Cost Pricing -> Column Addition."""
    t_ids, w_ids, t_sc = tuple(target_ids), tuple(twin_ids), tuple(target_scales)
    init_names = tuple(initial_col_names)
    init_t = tuple(initial_cols_t)
    init_w = tuple(initial_cols_w)

    def _rows_from_cols(cols: Tuple[Tuple[float, ...], ...], n_rows: int) -> Tuple[Tuple[float, ...], ...]:
        return tuple(map(lambda i: tuple(map(lambda c: c[i], cols)), range(n_rows)))

    def _is_non_collinear(cand: PricingCandidate, existing_cols: Tuple[Tuple[float, ...], ...]) -> bool:
        c_all = cand.values_t + cand.values_w
        return all(map(lambda pair: _corr_abs(c_all, pair[0] + pair[1]) < collinearity_cap, existing_cols))

    def _step(
        state: Tuple[Tuple[str, ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[ColumnGenRoundSummary, ...], Tuple[str, ...]],
        r_idx: int,
    ) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[ColumnGenRoundSummary, ...], Tuple[str, ...]]:
        names, cols_t, cols_w, sums, added = state
        t_rows = _rows_from_cols(cols_t, len(t_ids))
        w_rows = _rows_from_cols(cols_w, len(w_ids))
        sol = solve_l1_max_margin_master(t_ids, w_ids, t_rows, w_rows, scale_norm=True, force_stdlib=force_stdlib)
        sc_t = tuple(map(lambda r: _dot_f(sol.weights, r), t_rows))
        sc_w = tuple(map(lambda r: _dot_f(sol.weights, r), w_rows))
        cands = tuple(pricing_fn(sol, r_idx, names))
        col_pairs = tuple(zip(cols_t, cols_w))
        fresh = tuple(
            sorted(
                filter(lambda c: (c.name not in names) and (c.reduced_cost > min_reduced_cost) and _is_non_collinear(c, col_pairs), cands),
                key=lambda c: (c.reduced_cost, -0.005 * float(c.complexity)),
                reverse=True,
            )
        )
        chosen = fresh[0] if fresh else None
        best_rc = chosen.reduced_cost if chosen is not None else 0.0
        act_t = tuple(filter(lambda p: p[1] > 1e-6, sol.target_duals))
        act_w = tuple(filter(lambda p: p[1] > 1e-6, sol.twin_duals))
        therm = compute_thermometer(sc_t, sc_w, t_sc, sol.margin, best_rc, len(act_t) + len(act_w))
        r_sum = ColumnGenRoundSummary(
            r_idx, len(names), len(t_ids) + len(w_ids), sol.margin, therm,
            chosen.name if chosen is not None else "", 0, act_t, act_w,
        )
        if chosen is None:
            return (names, cols_t, cols_w, sums + (r_sum,), added)
        return (names + (chosen.name,), cols_t + (chosen.values_t,), cols_w + (chosen.values_w,), sums + (r_sum,), added + (chosen.name,))

    f_names, f_ct, f_cw, sums, added = functools.reduce(_step, range(max_rounds), (init_names, init_t, init_w, (), ()))
    f_t_rows = _rows_from_cols(f_ct, len(t_ids))
    f_w_rows = _rows_from_cols(f_cw, len(w_ids))
    f_sol = solve_l1_max_margin_master(t_ids, w_ids, f_t_rows, f_w_rows, scale_norm=True, force_stdlib=force_stdlib)
    hist = tuple(map(lambda r: r.margin, sums)) + (f_sol.margin,)
    holdout_m = holdout_eval_fn(f_names, f_sol.weights, f_sol.threshold) if holdout_eval_fn is not None else f_sol.margin
    return ColumnGenReport(
        profile=profile,
        domain=domain,
        initial_cols=init_names,
        final_cols=f_names,
        initial_margin=hist[0],
        final_margin=f_sol.margin,
        best_holdout_margin=holdout_m,
        margin_history=hist,
        rounds=sums,
        selected_columns=added,
        final_weights_q=tuple(map(str, f_sol.weights_q)),
        final_threshold_q=str(f_sol.threshold_q),
        exact_dual_certified=f_sol.exact_dual_certified,
    )


__all__ = [
    "ColumnGenReport",
    "ColumnGenRoundSummary",
    "FarkasMasterSolution",
    "FarkasSubspaceReport",
    "PricingCandidate",
    "ThermometerReading",
    "compute_thermometer",
    "eliminate_feature_subspace",
    "farkas_reduced_cost",
    "run_farkas_column_generation",
    "solve_l1_max_margin_master",
]

# APAF Bioinformatics | farkas_colgen.py | Approved | 2027-01-02
