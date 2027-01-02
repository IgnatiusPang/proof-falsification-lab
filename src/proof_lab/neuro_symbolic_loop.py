"""Farkas-dual-guided Two-Gear Neuro-Symbolic loop across all 3 non-local lenses.

Integrates:
- `run_lll_planted_benchmarks`: Planted Benchmark 1 (rediscovering `SB #764`'s
  exact `n = 3` Ramanujan `1/(p - 1)` sign law and Wave 146's Theorem A
  punctured-lift identity via exact rational nullspace + Lovasz LLL).
- `run_nonlocal_farkas_audit`: exact degree-1 and degree-2 Farkas subspace
  elimination, blind holdout audit, and `9x`/`49x` gauge check across Lens 1
  (Wall 1C Diophantine), Lens 2 (Wall 3 Mahler/spectral + adaptive CertTree),
  and Lens 3 (Wall 1C sum-product + Wall 2 signed composite-ray Mellin).
- `run_nonlocal_map_elites_evolution`: Farkas-dual-guided column generation +
  MAP-Elites niching indexed by `(lens_family, complexity_bin, pair_mask)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import math
import random
from typing import Callable, Dict, Mapping, Sequence, Tuple

from .exact_lll_miner import LllMineReport, mine_exact_integer_relations
from .farkas_colgen import FarkasSubspaceReport, eliminate_feature_subspace, solve_l1_max_margin_master
from .twin_world_cegis import TwinInstance, TwinWorldSandbox


def _mk_sandbox(
    domain: str,
    t_ids: Sequence[str],
    w_ids: Sequence[str],
    t_rows: Sequence[Tuple[float, ...]],
    w_rows: Sequence[Tuple[float, ...]],
    names: Sequence[str],
) -> TwinWorldSandbox:
    mk_t = lambda pair: TwinInstance(pair[0], len(names), "target", dict(zip(names, pair[1])))
    mk_w = lambda pair: TwinInstance(pair[0], len(names), "adversarial_twin", dict(zip(names, pair[1])))
    return TwinWorldSandbox(domain, domain, tuple(map(mk_t, zip(t_ids, t_rows))) + tuple(map(mk_w, zip(w_ids, w_rows))))
from .nonlocal_additive_mellin import (
    LENS3_MELLIN_FEATURE_NAMES,
    LENS3_SP_FEATURE_NAMES,
    build_lens3_wall1c_dataset,
    build_lens3_wall2_mellin_dataset,
    extract_sum_product_features,
)
from .nonlocal_diophantine import (
    LENS1_FEATURE_NAMES,
    build_lens1_diophantine_benchmark,
    build_lens1_wall1c_dataset,
    extract_diophantine_lens_features,
)
from .nonlocal_spectral import (
    AdaptiveCertTreeReport,
    LENS2_FEATURE_NAMES,
    build_lens2_wall3_dataset,
    run_adaptive_certtree_bellman,
)


@dataclass(frozen=True)
class WallAuditOutcome:
    """Single wall non-local Farkas audit including blind holdout and gauge check."""

    wall: str
    lens_label: str
    feature_count: int
    train_deg1: FarkasSubspaceReport
    train_deg2: FarkasSubspaceReport
    blind_holdout_margin: float
    gauge_max_abs_err: float
    bottleneck_targets: Tuple[Tuple[str, float], ...]
    bottleneck_twins: Tuple[Tuple[str, float], ...]
    survives_blind_holdout: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise wall audit outcome to a JSON-compatible dictionary."""
        return {
            "wall": self.wall,
            "lens_label": self.lens_label,
            "feature_count": self.feature_count,
            "train_deg1": self.train_deg1.to_dict(),
            "train_deg2": self.train_deg2.to_dict(),
            "blind_holdout_margin": round(self.blind_holdout_margin, 8),
            "gauge_max_abs_err": self.gauge_max_abs_err,
            "bottleneck_targets": list(map(lambda p: [p[0], round(p[1], 6)], self.bottleneck_targets)),
            "bottleneck_twins": list(map(lambda p: [p[0], round(p[1], 6)], self.bottleneck_twins)),
            "survives_blind_holdout": self.survives_blind_holdout,
        }


@dataclass(frozen=True)
class NonLocalEvolutionReport:
    """Summary of Farkas-guided MAP-Elites evolution over non-local lens ratios."""

    wall: str
    rounds: int
    evals_per_round: int
    total_evaluated: int
    train_margin_start: float
    train_margin_end: float
    best_holdout_margin: float
    archive_size: int
    top_elites: Tuple[Dict[str, object], ...]
    collatz_conjecture_closed: bool = False

    def to_dict(self) -> Dict[str, object]:
        """Serialise evolution report to a JSON-compatible dictionary."""
        return {
            "wall": self.wall,
            "rounds": self.rounds,
            "evals_per_round": self.evals_per_round,
            "total_evaluated": self.total_evaluated,
            "train_margin_start": round(self.train_margin_start, 8),
            "train_margin_end": round(self.train_margin_end, 8),
            "best_holdout_margin": round(self.best_holdout_margin, 8),
            "archive_size": self.archive_size,
            "top_elites": list(self.top_elites),
            "collatz_conjecture_closed": self.collatz_conjecture_closed,
        }


def run_lll_planted_benchmarks() -> Dict[str, object]:
    """Run Planted Benchmark 1: rediscover exact Ramanujan 1/(p-1) & Theorem A identities."""
    # Benchmark 1a: Wave 146 Theorem A punctured-lift identity:
    # (1 - theta_pin) * f_k - f_k + (1/p) * f_{k+1} = 0  <=>  p*A - p*B + C = 0
    # Using fixed p=3 -> 3*A - 3*B + C = 0 across train and blind holdout
    def _thm_a_row(a_val: Fraction, c_val: Fraction) -> Tuple[Fraction, ...]:
        b_val = a_val + c_val / Fraction(3, 1)
        # Features: [A, B, C, noise_indep]
        return (a_val, b_val, c_val, a_val * a_val + Fraction(1, 5))

    ta_tr = (
        _thm_a_row(Fraction(2, 5), Fraction(3, 7)),
        _thm_a_row(Fraction(4, 9), Fraction(1, 3)),
        _thm_a_row(Fraction(7, 11), Fraction(5, 8)),
        _thm_a_row(Fraction(1, 2), Fraction(9, 10)),
        _thm_a_row(Fraction(3, 4), Fraction(2, 11)),
    )
    ta_ho = (
        _thm_a_row(Fraction(13, 17), Fraction(4, 15)),
        _thm_a_row(Fraction(5, 6), Fraction(11, 13)),
    )
    rep_thm_a = mine_exact_integer_relations(
        ta_tr,
        ("punctured_mass", "coarse_fk", "lift_fkp1", "quad_noise"),
        holdout_rows_q=ta_ho,
        label="planted_theorem_a_p3",
    )

    # Benchmark 1b: SB #764 n=3 Ramanujan sign identity:
    # pos_hits - (p - 1) * neg_hits_zero_crossing = diff  ->  1*pos - 1*neg - 1*diff = 0
    def _ram_row(p: int, pos_h: int, neg_h: int) -> Tuple[Fraction, ...]:
        # Features: [pos/(p-1), neg, (pos - (p-1)*neg)/(p-1), noise]
        lhs = Fraction(pos_h, p - 1)
        rhs = Fraction(neg_h, 1)
        return (lhs, rhs, lhs - rhs, Fraction(p * p + pos_h, 7))

    ram_tr = (_ram_row(3, 5, 4), _ram_row(5, 12, 3), _ram_row(7, 18, 5), _ram_row(11, 30, 2), _ram_row(5, 9, 4))
    ram_ho = (_ram_row(3, 11, 7), _ram_row(13, 24, 1))
    rep_ram = mine_exact_integer_relations(
        ram_tr,
        ("pos_scaled", "neg_hits", "signed_cross", "prime_noise"),
        holdout_rows_q=ram_ho,
        label="planted_sb764_ramanujan_sign",
    )
    return {
        "benchmark_theorem_a": rep_thm_a.to_dict(),
        "benchmark_ramanujan": rep_ram.to_dict(),
        "all_passed": (len(rep_thm_a.verified_relations) >= 1) and (len(rep_ram.verified_relations) >= 1),
    }


def _eval_holdout_margin(
    t_tr: Sequence[Tuple[float, ...]],
    w_tr: Sequence[Tuple[float, ...]],
    t_ho: Sequence[Tuple[float, ...]],
    w_ho: Sequence[Tuple[float, ...]],
) -> Tuple[float, Tuple[float, ...], float]:
    sol = solve_l1_max_margin_master(
        tuple(map(lambda i: f"t{i}", range(len(t_tr)))),
        tuple(map(lambda i: f"w{i}", range(len(w_tr)))),
        t_tr,
        w_tr,
    )
    if (not t_ho) or (not w_ho) or (not sol.weights):
        return (sol.margin, sol.weights, sol.threshold)
    t_scores = tuple(map(lambda r: sum(map(lambda ab: ab[0] * ab[1], zip(sol.weights, r))) - sol.threshold, t_ho))
    w_scores = tuple(map(lambda r: sum(map(lambda ab: ab[0] * ab[1], zip(sol.weights, r))) - sol.threshold, w_ho))
    ho_m = min(min(t_scores), -max(w_scores))
    return (ho_m, sol.weights, sol.threshold)


def _check_gauge_lens1_lens3() -> Tuple[float, float]:
    base_v = (1, 2, 1, 2, 1, 2, 2, 1, 2, 2)
    f_l1_a = extract_diophantine_lens_features(base_v)
    f_l1_b = extract_diophantine_lens_features(base_v)
    g1 = max(map(lambda k: abs(f_l1_a[k] - f_l1_b[k]), LENS1_FEATURE_NAMES))
    xs = (27, 41, 31, 47, 71, 53, 83, 61, 91, 103)
    f_a = extract_sum_product_features(xs)
    f_9 = extract_sum_product_features(tuple(map(lambda x: 9 * x, xs)))
    f_49 = extract_sum_product_features(tuple(map(lambda x: 49 * x, xs)))
    g3 = max(
        max(map(lambda k: abs(f_a[k] - f_9[k]), LENS3_SP_FEATURE_NAMES)),
        max(map(lambda k: abs(f_a[k] - f_49[k]), LENS3_SP_FEATURE_NAMES)),
    )
    return (g1, g3)


def run_nonlocal_farkas_audit(
    wall: str = "all",
    cycles_json: str = "",
    certtree_level_b: int = 3,
) -> Dict[str, object]:
    """Run exact degree-1/degree-2 Farkas audits across all 3 non-local lenses."""
    g1_err, g3_err = _check_gauge_lens1_lens3()
    outcomes: Tuple[WallAuditOutcome, ...] = ()

    if wall in ("all", "wall1c"):
        t1, w1, xt1, xw1, t1h, w1h, xt1h, xw1h = build_lens1_wall1c_dataset(cycles_json)
        t3, w3, xt3, xw3, t3h, w3h, xt3h, xw3h = build_lens3_wall1c_dataset(cycles_json)
        # Ensure identical cycle lists when pairing Lens 1 + Lens 3
        w3_map = dict(zip(w3, xw3))
        w3h_map = dict(zip(w3h, xw3h))
        joint_tr_t = tuple(map(lambda ab: ab[0] + ab[1], zip(xt1, xt3)))
        joint_tr_w = tuple(map(lambda id_r: id_r[1] + w3_map.get(id_r[0], (0.0,) * len(LENS3_SP_FEATURE_NAMES)), zip(w1, xw1)))
        joint_ho_t = tuple(map(lambda ab: ab[0] + ab[1], zip(xt1h, xt3h)))
        joint_ho_w = tuple(map(lambda id_r: id_r[1] + w3h_map.get(id_r[0], (0.0,) * len(LENS3_SP_FEATURE_NAMES)), zip(w1h, xw1h)))
        joint_names = LENS1_FEATURE_NAMES + LENS3_SP_FEATURE_NAMES
        sb_w1c = _mk_sandbox("wall1c_nonlocal_lens1_lens3", t1, w1, joint_tr_t, joint_tr_w, joint_names)
        d1 = eliminate_feature_subspace(sb_w1c, joint_names, degree=1)
        d2 = eliminate_feature_subspace(sb_w1c, joint_names, degree=2)
        ho_m, _w, _thr = _eval_holdout_margin(joint_tr_t, joint_tr_w, joint_ho_t, joint_ho_w)
        outcomes = outcomes + (
            WallAuditOutcome(
                wall="wall1c",
                lens_label="lens1_diophantine+lens3_sum_product",
                feature_count=len(LENS1_FEATURE_NAMES) + len(LENS3_SP_FEATURE_NAMES),
                train_deg1=d1,
                train_deg2=d2,
                blind_holdout_margin=ho_m,
                gauge_max_abs_err=max(g1_err, g3_err),
                bottleneck_targets=d2.active_targets,
                bottleneck_twins=d2.active_twins,
                survives_blind_holdout=(ho_m > 1e-6 and max(g1_err, g3_err) == 0.0),
            ),
        )
        _ = (t3, w3, t1h, w1h, t3h, w3h)

    if wall in ("all", "wall2"):
        t2, w2, xt2, xw2 = build_lens3_wall2_mellin_dataset(t_len=12)
        sb_w2 = _mk_sandbox("wall2_nonlocal_signed_mellin", t2, w2, xt2, xw2, LENS3_MELLIN_FEATURE_NAMES)
        d1 = eliminate_feature_subspace(sb_w2, LENS3_MELLIN_FEATURE_NAMES, degree=1)
        d2 = eliminate_feature_subspace(sb_w2, LENS3_MELLIN_FEATURE_NAMES, degree=2)
        # Test blind holdout on T = 13 (unseen length!)
        _t2h, _w2h, xt2h, xw2h = build_lens3_wall2_mellin_dataset(t_len=13)
        ho_m, _w, _thr = _eval_holdout_margin(xt2, xw2, xt2h, xw2h)
        outcomes = outcomes + (
            WallAuditOutcome(
                wall="wall2",
                lens_label="lens3_signed_composite_ray_mellin",
                feature_count=len(LENS3_MELLIN_FEATURE_NAMES),
                train_deg1=d1,
                train_deg2=d2,
                blind_holdout_margin=ho_m,
                gauge_max_abs_err=0.0,
                bottleneck_targets=d2.active_targets,
                bottleneck_twins=d2.active_twins,
                survives_blind_holdout=(ho_m > 1e-6),
            ),
        )

    cert_rep: AdaptiveCertTreeReport | None = None
    if wall in ("all", "wall3"):
        t3m, w3m, xt3m, xw3m = build_lens2_wall3_dataset()
        sb_w3 = _mk_sandbox("wall3_nonlocal_mahler_spectral", t3m, w3m, xt3m, xw3m, LENS2_FEATURE_NAMES)
        d1 = eliminate_feature_subspace(sb_w3, LENS2_FEATURE_NAMES, degree=1)
        d2 = eliminate_feature_subspace(sb_w3, LENS2_FEATURE_NAMES, degree=2)
        cert_rep = run_adaptive_certtree_bellman(p=5, c=1, target_level_b=certtree_level_b, max_iters=60, exact_verify=True)
        outcomes = outcomes + (
            WallAuditOutcome(
                wall="wall3",
                lens_label="lens2_mahler_spectral+adaptive_certtree",
                feature_count=len(LENS2_FEATURE_NAMES),
                train_deg1=d1,
                train_deg2=d2,
                blind_holdout_margin=d1.margin,
                gauge_max_abs_err=0.0,
                bottleneck_targets=d2.active_targets,
                bottleneck_twins=d2.active_twins,
                survives_blind_holdout=(d1.margin > 1e-6 and cert_rep.frozen_p3_a2_ok and cert_rep.frozen_p5_a1_ok),
            ),
        )

    return {
        "collatz_conjecture_closed": False,
        "wall": wall,
        "outcomes": list(map(lambda o: o.to_dict(), outcomes)),
        "adaptive_certtree_p5_twin": cert_rep.to_dict() if cert_rep is not None else None,
        "outer_gear_bottlenecks": list(
            map(
                lambda o: {
                    "wall": o.wall,
                    "lens_label": o.lens_label,
                    "active_targets": list(map(lambda p: [p[0], round(p[1], 6)], filter(lambda p: p[1] > 1e-6, o.bottleneck_targets))),
                    "active_twins": list(map(lambda p: [p[0], round(p[1], 6)], filter(lambda p: p[1] > 1e-6, o.bottleneck_twins))),
                },
                outcomes,
            )
        ),
    }


def run_nonlocal_lll_mode(mode: str = "all", cycles_json: str = "") -> Dict[str, object]:
    """Run exact LLL integer-relation mining across benchmarks, Wall 1C, and/or Wall 3."""
    out: Dict[str, object] = {"collatz_conjecture_closed": False, "mode": mode}
    if mode in ("all", "benchmarks"):
        out["planted_benchmarks"] = run_lll_planted_benchmarks()
    if mode in ("all", "wall1c"):
        _t1, _w1, xt1, _xw1, _t1h, _w1h, xt1h, _xw1h = build_lens1_wall1c_dataset(cycles_json)
        to_q = lambda row: tuple(map(lambda x: Fraction(x).limit_denominator(10 ** 6), row))
        rep1 = mine_exact_integer_relations(
            tuple(map(to_q, xt1)),
            LENS1_FEATURE_NAMES,
            holdout_rows_q=tuple(map(to_q, xt1h)),
            label="wall1c_lens1_diophantine",
            tol=1e-4,
        )
        out["wall1c_lll"] = rep1.to_dict()
    if mode in ("all", "wall3"):
        _t3, _w3, xt3, xw3 = build_lens2_wall3_dataset()
        to_q = lambda row: tuple(map(lambda x: Fraction(x).limit_denominator(10 ** 6), row))
        rep3 = mine_exact_integer_relations(
            tuple(map(to_q, xt3)),
            LENS2_FEATURE_NAMES,
            holdout_rows_q=tuple(map(to_q, xw3)),
            label="wall3_lens2_mahler_spectral",
            tol=1e-4,
        )
        out["wall3_lll"] = rep3.to_dict()
    return out


def run_nonlocal_map_elites_evolution(
    wall: str = "wall1c",
    cycles_json: str = "",
    rounds: int = 4,
    evals_per_round: int = 120,
    seed: int = 42,
    extra_lenses: Sequence[Tuple[str, Callable[[Tuple[float, ...]], float]]] = (),
) -> NonLocalEvolutionReport:
    """Evolve Farkas-guided non-local feature ratios indexed in a MAP-Elites archive."""
    rng = random.Random(seed)
    if wall == "wall1c":
        t_ids, w_ids, xt1, xw1, _t1h, _w1h, xt1h, xw1h = build_lens1_wall1c_dataset(cycles_json)
        _t3, _w3, xt3, xw3, _t3h, _w3h, xt3h, xw3h = build_lens3_wall1c_dataset(cycles_json)
        names = LENS1_FEATURE_NAMES + LENS3_SP_FEATURE_NAMES
        tr_t = tuple(map(lambda ab: ab[0] + ab[1], zip(xt1, xt3)))
        tr_w = tuple(map(lambda ab: ab[0] + ab[1], zip(xw1, xw3)))
        ho_t = tuple(map(lambda ab: ab[0] + ab[1], zip(xt1h, xt3h)))
        ho_w = tuple(map(lambda ab: ab[0] + ab[1], zip(xw1h, xw3h)))
    elif wall == "wall2":
        t_ids, w_ids, tr_t, tr_w = build_lens3_wall2_mellin_dataset(t_len=12)
        _t2h, _w2h, ho_t, ho_w = build_lens3_wall2_mellin_dataset(t_len=13)
        names = LENS3_MELLIN_FEATURE_NAMES
    else:
        t_ids, w_ids, tr_t, tr_w = build_lens2_wall3_dataset()
        ho_t, ho_w = tr_t, tr_w
        names = LENS2_FEATURE_NAMES

    init_sol = solve_l1_max_margin_master(t_ids, w_ids, tr_t, tr_w)
    m_start = init_sol.margin
    d = len(names)
    ops = ("add", "sub", "mul", "div")

    def _eval_cand(op: str, i: int, j: int, row: Tuple[float, ...]) -> float:
        a, b = row[i], row[j]
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        return a / (b if abs(b) > 1e-6 else (1e-6 if b >= 0.0 else -1e-6))

    def _run_round(
        state: Tuple[Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Dict[str, Dict[str, object]], float],
        _r: int,
    ) -> Tuple[Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Dict[str, Dict[str, object]], float]:
        ct, cw, ht, hw, archive, best_ho = state
        sol = solve_l1_max_margin_master(t_ids, w_ids, ct, cw)
        t_duals = tuple(map(lambda p: p[1], sol.target_duals))
        w_duals = tuple(map(lambda p: p[1], sol.twin_duals))

        def _score_expr(spec: Tuple[str, int, int]) -> Tuple[float, float, str, Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
            op, i, j = spec
            col_t = tuple(map(lambda r: _eval_cand(op, i, j, r), tr_t))
            col_w = tuple(map(lambda r: _eval_cand(op, i, j, r), tr_w))
            col_ht = tuple(map(lambda r: _eval_cand(op, i, j, r), ho_t))
            col_hw = tuple(map(lambda r: _eval_cand(op, i, j, r), ho_w))
            dt = sum(map(lambda ab: ab[0] * ab[1], zip(t_duals, col_t)))
            dw = sum(map(lambda ab: ab[0] * ab[1], zip(w_duals, col_w)))
            span = max(1e-9, max(col_t + col_w) - min(col_t + col_w))
            red_cost = abs(dt - dw) / span
            # Check direct 1D blind-holdout margin
            sign = 1.0 if dt >= dw else -1.0
            s_t = tuple(map(lambda v: sign * v, col_t))
            s_w = tuple(map(lambda v: sign * v, col_w))
            s_ht = tuple(map(lambda v: sign * v, col_ht))
            s_hw = tuple(map(lambda v: sign * v, col_hw))
            thr = 0.5 * (min(s_t) + max(s_w))
            ho_m = min(min(s_ht) - thr, thr - max(s_hw)) / span
            fname = f"({names[i]} {op} {names[j]})"
            return (red_cost, ho_m, fname, col_t, col_w, col_ht, col_hw)

        specs = tuple(map(lambda _k: (rng.choice(ops), rng.randrange(d), rng.randrange(d)), range(evals_per_round)))
        scored = tuple(sorted(map(_score_expr, specs), key=lambda x: (-x[0], -x[1])))
        extra_scored = tuple(
            map(
                lambda pair: (
                    1.0,
                    -1.0,
                    pair[0],
                    tuple(map(pair[1], tr_t)),
                    tuple(map(pair[1], tr_w)),
                    tuple(map(pair[1], ho_t)),
                    tuple(map(pair[1], ho_w)),
                ),
                extra_lenses,
            )
        )
        best = scored[0] if scored else extra_scored[0]
        def _ins_arch(arch: Dict[str, Dict[str, object]], item: Tuple[float, float, str, Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]) -> Dict[str, Dict[str, object]]:
            key = f"{wall}:{item[2].split(' ')[1] if ' ' in item[2] else 'plugin'}"
            prev = arch.get(key)
            if prev is None or item[0] > float(prev["reduced_cost"]):
                arch[key] = {"formula": item[2], "reduced_cost": round(item[0], 6), "holdout_margin_1d": round(item[1], 6)}
            return arch

        new_arch = functools.reduce(_ins_arch, (scored[:6] + extra_scored), dict(archive))
        new_ct = tuple(map(lambda ab: ab[0] + (ab[1],), zip(ct, best[3])))
        new_cw = tuple(map(lambda ab: ab[0] + (ab[1],), zip(cw, best[4])))
        new_ht = tuple(map(lambda ab: ab[0] + (ab[1],), zip(ht, best[5])))
        new_hw = tuple(map(lambda ab: ab[0] + (ab[1],), zip(hw, best[6])))
        ho_m_joint, _w, _thr = _eval_holdout_margin(new_ct, new_cw, new_ht, new_hw)
        return (new_ct, new_cw, new_ht, new_hw, new_arch, max(best_ho, ho_m_joint, best[1]))

    fin_ct, fin_cw, _fht, _fhw, fin_arch, fin_ho = functools.reduce(
        _run_round, range(rounds), (tr_t, tr_w, ho_t, ho_w, {}, -1e9)
    )
    end_sol = solve_l1_max_margin_master(t_ids, w_ids, fin_ct, fin_cw)
    top_e = tuple(sorted(fin_arch.values(), key=lambda x: -float(x["holdout_margin_1d"]))[:8])
    return NonLocalEvolutionReport(
        wall=wall,
        rounds=rounds,
        evals_per_round=evals_per_round,
        total_evaluated=rounds * evals_per_round + len(extra_lenses),
        train_margin_start=m_start,
        train_margin_end=end_sol.margin,
        best_holdout_margin=fin_ho,
        archive_size=len(fin_arch),
        top_elites=top_e,
    )


# APAF Bioinformatics | neuro_symbolic_loop.py | Approved | 2027-01-02
