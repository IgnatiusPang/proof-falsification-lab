"""Adaptive exact-rational `CertTree` Bellman verifier for `p = 5` `p5_twin` (Lens 2).

Matches `P5TwinHitChainBellmanFeketeCore.lean` (`SB #762`) literally:
- `oddChildModP p c k r0` satisfies `2 * w = p * r0 + c (mod p^k)`, so
  `r0 = ((2 * w - c) // p) % p^{k-1}` whenever `(2 * w - c) % p == 0` and `r0 % p != 0`.
- For `p = 5, c = 1`, hit residues mod `25` are `{3, 8, 18, 23}` with hit-chain
  lengths `L(3) = 4`, `L(23) = 4`, `L(18) = 8`, `L(8) = 4`.
- Supports uniform levels `B in {2..7}` (`4 * 5^{B-2}` hit classes) and true
  adaptive non-uniform `CertTree` partitions (`d(u) in {5, 6, 7}`, `<= max_leaves`
  active leaves), with 100% exact arbitrary-precision integer verification
  over every hit class at level `B` (zero float fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import math
from typing import Dict, List, Optional, Sequence, Tuple

_ZERO = Fraction(0, 1)
P5_TWIN_ALPHA = 0.6509186416686557
P5_Z_LO_Q = Fraction(6368, 10000)
P5_FAC_LO_Q = Fraction(18150, 10000)
_P5_HITS_25 = (3, 8, 18, 23)
_P5_HIT_SET = frozenset(_P5_HITS_25)
_P5_SLOT = {3: 0, 8: 1, 18: 2, 23: 3}
_P5_HIT_LEN: Dict[int, int] = dict(
    map(
        lambda h: (h, min(filter(lambda t: ((1 << t) * h) % 25 in _P5_HIT_SET, range(1, 21)))),
        _P5_HITS_25,
    )
)
_P5_CHAIN_STEP: Dict[int, int] = dict(
    map(
        lambda r: (r, min(filter(lambda t: ((1 << t) * r) % 25 in _P5_HIT_SET, range(0, 21)))),
        filter(lambda r: r % 5 != 0, range(1, 25)),
    )
)


@dataclass(frozen=True)
class AdaptiveCertTreeReport:
    """Certified exact-integer adaptive Bellman sub-eigenvector result."""

    p: int
    c: int
    alpha: float
    level_b: int
    active_leaves: int
    effective_depth_max: int
    certified_rho_q: Fraction
    certified_rho_float: float
    float_estimate_rho: float
    uniform_baseline_rho: float
    leaves_saved_vs_uniform: int
    cert_verified_exact: bool
    frozen_p3_a2_ok: bool
    frozen_p5_a1_ok: bool
    depth_histogram: Tuple[Tuple[int, int], ...] = ()
    d_cyl_upper: float = 0.0
    z_lo_q: str = ""
    fac_lo_q: str = ""
    total_hit_classes_checked: int = 0
    adaptive_mode: bool = False

    def to_dict(self) -> Dict[str, object]:
        """Serialise CertTree report to a JSON-compatible dictionary."""
        return {
            "p": self.p,
            "c": self.c,
            "alpha": round(self.alpha, 10),
            "level_b": self.level_b,
            "active_leaves": self.active_leaves,
            "effective_depth_max": self.effective_depth_max,
            "certified_rho_q": str(self.certified_rho_q),
            "certified_rho_float": round(self.certified_rho_float, 8),
            "float_estimate_rho": round(self.float_estimate_rho, 8),
            "uniform_baseline_rho": round(self.uniform_baseline_rho, 8),
            "leaves_saved_vs_uniform": self.leaves_saved_vs_uniform,
            "cert_verified_exact": self.cert_verified_exact,
            "frozen_p3_a2_ok": self.frozen_p3_a2_ok,
            "frozen_p5_a1_ok": self.frozen_p5_a1_ok,
            "depth_histogram": dict(self.depth_histogram),
            "d_cyl_upper": round(self.d_cyl_upper, 8),
            "z_lo_q": self.z_lo_q,
            "fac_lo_q": self.fac_lo_q,
            "total_hit_classes_checked": self.total_hit_classes_checked,
            "adaptive_mode": self.adaptive_mode,
        }


def _p5_hit_idx(u: int) -> int:
    return 4 * (u // 25) + _P5_SLOT[u % 25]


def _p5_res_of_idx(idx: int) -> int:
    return 25 * (idx // 4) + _P5_HITS_25[idx % 4]


def _kl_cycle_eval_float(
    p: int, c: int, k: int, z: float, fac: float, v_prev: Sequence[float]
) -> Tuple[float, ...]:
    """Exact `klCycleSum` matching Lean `oddChildModP`: `2 * w = p * r0 + c (mod p^k)`."""
    mod_k = p ** k
    mod_prev = p ** (k - 1)
    phi_k = (p - 1) * mod_prev
    inv_den = 1.0 / max(1e-15, 1.0 - (z ** phi_k))

    def _dual(s: int) -> float:
        if s % p == 0 or (2 * s - c) % p != 0:
            return 0.0
        r0 = ((2 * s - c) // p) % mod_prev
        return v_prev[r0] if r0 % p != 0 else 0.0

    def _one_r(r: int) -> float:
        if r % p == 0:
            return 0.0
        return functools.reduce(
            lambda acc, _j: (acc[0] + acc[1] * fac * _dual(acc[2]), acc[1] * z, (2 * acc[2]) % mod_k),
            range(phi_k),
            (0.0, 1.0, r),
        )[0] * inv_den

    return tuple(map(_one_r, range(mod_k)))


def _is_frozen_regime_blocked(p: int, c: int, alpha: float) -> bool:
    """Verify frozen regimes `(3, 2)` and `(5, 1)` show severe min-density decay at `k = 2`."""
    units_2 = tuple(filter(lambda r: r % p != 0, range(1, p * p)))
    v0 = tuple(map(lambda r: 1.0 if r % p != 0 else 0.0, range(p)))
    l1 = _kl_cycle_eval_float(p, c, 2, 2.0 ** (-alpha), (float(p) / 2.0) ** alpha, v0)
    lam = (float(p) ** (alpha - 1.0)) / (2.0 ** alpha - 1.0)
    min_u = min(map(lambda r: l1[r], units_2)) / max(1e-12, lam)
    max_u = max(map(lambda r: l1[r], units_2)) / max(1e-12, lam)
    return min_u < 0.15 and max_u > 2.0


def _build_p5_hit_graph(b_lvl: int) -> Tuple[
    Tuple[int, ...],
    Tuple[int, ...],
    Tuple[Tuple[int, int, int, int, int], ...],
    Tuple[Tuple[int, int, int, int, int], ...],
]:
    """Precompute exact mod-`5^B` hit-chain transitions over all `4 * 5^{B-2}` hit classes."""
    mod_b = 5 ** b_lvl
    mod_prev = 5 ** (b_lvl - 1)
    n_hits = 4 * (5 ** (b_lvl - 2))

    def _node(idx: int) -> Tuple[int, int, Tuple[int, int, int, int, int], Tuple[int, int, int, int, int]]:
        u = _p5_res_of_idx(idx)
        h_len = _P5_HIT_LEN[u % 25]
        nxt_idx = _p5_hit_idx(((1 << h_len) * u) % mod_b)
        r0_base = ((2 * u - 1) // 5) % mod_prev

        def _child(j: int) -> Tuple[int, int]:
            rj = r0_base + j * mod_prev
            tj = _P5_CHAIN_STEP[rj % 25]
            return (_p5_hit_idx(((1 << tj) * rj) % mod_b), tj)

        cs = (_child(0), _child(1), _child(2), _child(3), _child(4))
        return (
            h_len,
            nxt_idx,
            (cs[0][0], cs[1][0], cs[2][0], cs[3][0], cs[4][0]),
            (cs[0][1], cs[1][1], cs[2][1], cs[3][1], cs[4][1]),
        )

    rows = tuple(map(_node, range(n_hits)))
    return (
        tuple(map(lambda r: r[0], rows)),
        tuple(map(lambda r: r[1], rows)),
        tuple(map(lambda r: r[2], rows)),
        tuple(map(lambda r: r[3], rows)),
    )


def _solve_hit_cycle_eval_float(
    w_vec: Tuple[float, ...],
    h_len: Tuple[int, ...],
    nxt_idx: Tuple[int, ...],
    c_idxs: Tuple[Tuple[int, int, int, int, int], ...],
    c_steps: Tuple[Tuple[int, int, int, int, int], ...],
    z_pow: Tuple[float, ...],
    fac: float,
    sweeps: int = 10,
) -> Tuple[float, ...]:
    """Solve `L[i] = z^{h_len[i]} * L[nxt[i]] + fac * min_j(z^{t_j} * w[c_j])`."""
    n = len(w_vec)
    d_rhs = tuple(
        map(
            lambda i: fac * min(
                z_pow[c_steps[i][0]] * w_vec[c_idxs[i][0]],
                z_pow[c_steps[i][1]] * w_vec[c_idxs[i][1]],
                z_pow[c_steps[i][2]] * w_vec[c_idxs[i][2]],
                z_pow[c_steps[i][3]] * w_vec[c_idxs[i][3]],
                z_pow[c_steps[i][4]] * w_vec[c_idxs[i][4]],
            ),
            range(n),
        )
    )
    z_l = tuple(map(lambda l: z_pow[l], h_len))
    return functools.reduce(
        lambda cur, _s: tuple(map(lambda i: d_rhs[i] + z_l[i] * cur[nxt_idx[i]], range(n))),
        range(sweeps),
        d_rhs,
    )


def _optimise_uniform_p5(
    h_len: Tuple[int, ...],
    nxt_idx: Tuple[int, ...],
    c_idxs: Tuple[Tuple[int, int, int, int, int], ...],
    c_steps: Tuple[Tuple[int, int, int, int, int], ...],
    z_f: float,
    fac_f: float,
    max_iters: int,
) -> Tuple[Tuple[float, ...], float, float]:
    n = len(h_len)
    z_pow = tuple(map(lambda t: z_f ** t, range(9)))
    w0 = tuple(map(lambda _i: 1.0, range(n)))
    unif_rho = min(_solve_hit_cycle_eval_float(w0, h_len, nxt_idx, c_idxs, c_steps, z_pow, fac_f, sweeps=10))

    def _it(state: Tuple[Tuple[float, ...], float], _k: int) -> Tuple[Tuple[float, ...], float]:
        w_cur, _r = state
        lv = _solve_hit_cycle_eval_float(w_cur, h_len, nxt_idx, c_idxs, c_steps, z_pow, fac_f, sweeps=10)
        mean_l = sum(lv) / float(n)
        return (
            tuple(map(lambda x: x / max(1e-18, mean_l), lv)),
            min(map(lambda i: lv[i] / max(1e-18, w_cur[i]), range(n))),
        )

    w_opt, _rho = functools.reduce(_it, range(max_iters), (w0, unif_rho))
    lv_fin = _solve_hit_cycle_eval_float(w_opt, h_len, nxt_idx, c_idxs, c_steps, z_pow, fac_f, sweeps=12)
    rho_fin = min(map(lambda i: lv_fin[i] / max(1e-18, w_opt[i]), range(n)))
    return (w_opt, rho_fin, unif_rho)


def _group_min_project(
    w_vec: Tuple[float, ...], leaf_of: Tuple[int, ...], num_leaves: int
) -> Tuple[float, ...]:
    """Project `w_vec` onto piecewise-constant `CertTree` leaves by per-leaf minimum."""
    mins: List[float] = [1e30] * num_leaves

    def _acc(_u: None, i: int) -> None:
        lid = leaf_of[i]
        if w_vec[i] < mins[lid]:
            mins[lid] = w_vec[i]
        return None

    _ = functools.reduce(_acc, range(len(w_vec)), None)
    return tuple(map(lambda i: mins[leaf_of[i]], range(len(w_vec))))


def _build_adaptive_b7_partition(
    w7: Tuple[float, ...], max_leaves: int = 2500
) -> Tuple[Tuple[int, ...], int, Tuple[Tuple[int, int], ...]]:
    """Build a non-uniform depth `{5, 6, 7}` `CertTree` partition with `<= max_leaves` leaves."""
    def _spread(base: int, stride: int, cnt: int) -> float:
        vals = tuple(map(lambda m: w7[base + m * stride], range(cnt)))
        mn = min(vals)
        return (max(vals) - mn) / max(1e-12, mn)

    g5_scores = tuple(sorted(map(lambda i5: (_spread(i5, 500, 25), i5), range(500))))
    collapse5 = frozenset(map(lambda p: p[1], g5_scores[:150]))
    cand6 = tuple(filter(lambda i6: (i6 % 500) not in collapse5, range(2500)))
    g6_scores = tuple(sorted(map(lambda i6: (_spread(i6, 2500, 5), i6), cand6), reverse=True))
    n_split7 = max(0, min(len(g6_scores), (max_leaves - 1900) // 4))
    split7 = frozenset(map(lambda p: p[1], g6_scores[:n_split7]))

    def _kd(i7: int) -> Tuple[Tuple[int, int], int]:
        i5, i6 = i7 % 500, i7 % 2500
        if i5 in collapse5:
            return ((5, i5), 5)
        return ((7, i7), 7) if i6 in split7 else ((6, i6), 6)

    kd = tuple(map(_kd, range(len(w7))))
    uniq = tuple(sorted(frozenset(map(lambda x: x[0], kd))))
    key_to_id = dict(map(lambda kv: (kv[1], kv[0]), enumerate(uniq)))
    leaf_of = tuple(map(lambda x: key_to_id[x[0]], kd))
    hist = tuple(
        filter(
            lambda kv: kv[1] > 0,
            tuple(map(lambda d: (d, sum(map(lambda k: 1 if k[0] == d else 0, uniq))), (5, 6, 7))),
        )
    )
    return (leaf_of, len(uniq), hist)


def verify_exact_p5_subeig_int(
    b_lvl: int,
    w_int: Tuple[int, ...],
    rho_q: Fraction,
    z_lo: Fraction,
    fac_lo: Fraction,
    h_len: Tuple[int, ...],
    nxt_idx: Tuple[int, ...],
    c_idxs: Tuple[Tuple[int, int, int, int, int], ...],
    c_steps: Tuple[Tuple[int, int, int, int, int], ...],
    q_scale: int = 1000000,
) -> Tuple[bool, int]:
    """100% exact arbitrary-precision integer proof over ALL `4 * 5^{B-2}` hit classes."""
    n = len(w_int)
    if n != 4 * (5 ** (b_lvl - 2)) or any(map(lambda x: x <= 0, w_int)):
        return (False, 0)
    z_num, z_den = z_lo.numerator, z_lo.denominator
    fac_num, fac_den = fac_lo.numerator, fac_lo.denominator
    rho_num, rho_den = rho_q.numerator, rho_q.denominator
    qpow_lo = tuple(map(lambda t: ((z_num ** t) * q_scale) // (z_den ** t), range(9)))
    lhs_mul = rho_num * q_scale * fac_den
    rhs_stay_mul = rho_num * fac_den
    rhs_ch_mul = rho_den * fac_num

    def _ok(i: int) -> bool:
        ci, cs = c_idxs[i], c_steps[i]
        min_ch = min(
            qpow_lo[cs[0]] * w_int[ci[0]],
            qpow_lo[cs[1]] * w_int[ci[1]],
            qpow_lo[cs[2]] * w_int[ci[2]],
            qpow_lo[cs[3]] * w_int[ci[3]],
            qpow_lo[cs[4]] * w_int[ci[4]],
        )
        return lhs_mul * w_int[i] <= rhs_stay_mul * qpow_lo[h_len[i]] * w_int[nxt_idx[i]] + rhs_ch_mul * min_ch

    return (all(map(_ok, range(n))), n)


def _find_max_verified_rho_q(
    b_lvl: int,
    w_int: Tuple[int, ...],
    rho_est: float,
    z_lo: Fraction,
    fac_lo: Fraction,
    h_len: Tuple[int, ...],
    nxt_idx: Tuple[int, ...],
    c_idxs: Tuple[Tuple[int, int, int, int, int], ...],
    c_steps: Tuple[Tuple[int, int, int, int, int], ...],
    denom: int = 1000,
    q_scale: int = 1000000,
) -> Tuple[Fraction, bool, int]:
    """Binary-search sharpest `num / denom` passing 100% exact integer verification."""
    hi = max(1, int(math.ceil(rho_est * float(denom))))

    def _step(bounds: Tuple[int, int], _k: int) -> Tuple[int, int]:
        a, b = bounds
        if b - a <= 1:
            return bounds
        mid = (a + b) // 2
        ok, _n = verify_exact_p5_subeig_int(
            b_lvl, w_int, Fraction(mid, denom), z_lo, fac_lo, h_len, nxt_idx, c_idxs, c_steps, q_scale=q_scale
        )
        return (mid, b) if ok else (a, mid)

    best_num, _hi = functools.reduce(_step, range(20), (0, hi + 1))
    ok_fin, n_chk = verify_exact_p5_subeig_int(
        b_lvl, w_int, Fraction(best_num, denom), z_lo, fac_lo, h_len, nxt_idx, c_idxs, c_steps, q_scale=q_scale
    )
    return (Fraction(best_num, denom), ok_fin, n_chk)


def _adapt_b7_weights(
    w0: Tuple[float, ...], h_len: Tuple[int, ...], nxt_idx: Tuple[int, ...],
    c_idxs: Tuple[Tuple[int, int, int, int, int], ...],
    c_steps: Tuple[Tuple[int, int, int, int, int], ...],
    leaf_of: Tuple[int, ...], active_leaves: int, z_f: float, fac_f: float, rho0: float,
) -> Tuple[Tuple[float, ...], float]:
    """Optimise piecewise-constant leaf weights directly for the 1-step maximum principle."""
    z_pow = tuple(map(lambda t: z_f ** t, range(9)))
    z_l = tuple(map(lambda l: z_pow[l], h_len))

    def _mc(wc: Tuple[float, ...], i: int) -> float:
        ci, cs = c_idxs[i], c_steps[i]
        return min(map(lambda j: z_pow[cs[j]] * wc[ci[j]], range(5)))

    def _ratio(wc: Tuple[float, ...]) -> float:
        return min(map(
            lambda i: (fac_f * _mc(wc, i)) / (wc[i] - z_l[i] * wc[nxt_idx[i]]) if wc[i] - z_l[i] * wc[nxt_idx[i]] > 1e-12 else 1e9,
            range(len(wc)),
        ))

    def _ad_it(state: Tuple[Tuple[float, ...], float], _k: int) -> Tuple[Tuple[float, ...], float]:
        wc, _rc = state
        inv_r = fac_f / max(0.05, _ratio(wc))
        rhs = tuple(map(lambda i: z_l[i] * wc[nxt_idx[i]] + inv_r * _mc(wc, i), range(len(wc))))
        proj = _group_min_project(rhs, leaf_of, active_leaves)
        mn = sum(proj) / float(len(proj))
        return (tuple(map(lambda x: x / max(1e-18, mn), proj)), inv_r)

    w_opt, _r = functools.reduce(_ad_it, range(40), (_group_min_project(w0, leaf_of, active_leaves), rho0))
    return (w_opt, min(_ratio(w_opt), 0.99))


def _run_certtree_core(
    alpha: float, b_lvl: int, max_iters: int, exact_verify: bool, adaptive: bool,
    max_leaves: int, z_lo_q: Optional[Fraction], fac_lo_q: Optional[Fraction],
    rho_denom: int, w_scale: int,
) -> Tuple[int, int, Tuple[Tuple[int, int], ...], Fraction, float, float, float, bool, int, int, Fraction, Fraction, Tuple[int, ...]]:
    z_lo = z_lo_q if z_lo_q is not None else P5_Z_LO_Q
    fac_lo = fac_lo_q if fac_lo_q is not None else P5_FAC_LO_Q
    q_scale = 10000 if (z_lo == P5_Z_LO_Q and w_scale <= 100000) else 1000000
    h_len, nxt_idx, c_idxs, c_steps = _build_p5_hit_graph(b_lvl)
    z_f, fac_f = 2.0 ** (-alpha), (5.0 / 2.0) ** alpha
    w_opt, rho_est, unif_rho = _optimise_uniform_p5(h_len, nxt_idx, c_idxs, c_steps, z_f, fac_f, max_iters)
    hist: Tuple[Tuple[int, int], ...] = ((b_lvl, len(h_len)),)
    active_leaves = len(h_len)
    if adaptive and b_lvl == 7:
        leaf_of, active_leaves, hist = _build_adaptive_b7_partition(w_opt, max_leaves=max_leaves)
        w_opt, rho_est = _adapt_b7_weights(w_opt, h_len, nxt_idx, c_idxs, c_steps, leaf_of, active_leaves, z_f, fac_f, rho_est)
    w_int = tuple(map(lambda x: max(1, int(round(x * float(w_scale)))), w_opt))
    rho_q, ok, n_chk = (
        _find_max_verified_rho_q(
            b_lvl, w_int, rho_est, z_lo, fac_lo, h_len, nxt_idx, c_idxs, c_steps, denom=rho_denom, q_scale=q_scale
        )
        if exact_verify
        else (_ZERO, False, 0)
    )
    rho_f = float(rho_q) if ok else 0.0
    return (active_leaves, len(h_len), hist, rho_q, rho_f, rho_est, unif_rho, ok, n_chk, q_scale, z_lo, fac_lo, w_int)


def run_adaptive_certtree_bellman(
    p: int = 5,
    c: int = 1,
    alpha: float = P5_TWIN_ALPHA,
    target_level_b: int = 5,
    max_iters: int = 40,
    exact_verify: bool = True,
    adaptive: bool = False,
    max_leaves: int = 2500,
    z_lo_q: Optional[Fraction] = None,
    fac_lo_q: Optional[Fraction] = None,
    rho_denom: int = 1000,
    w_scale: int = 1000000,
) -> AdaptiveCertTreeReport:
    """Optimise and exact-integer-certify uniform or adaptive `CertTree` Bellman weights."""
    b_lvl = min(max(2, target_level_b), 7) if (p == 5 and c == 1) else 2
    act, n_tot, hist, rho_q, rho_f, rho_est, unif_rho, ok, n_chk, _qs, z_lo, fac_lo, _wi = _run_certtree_core(
        alpha, b_lvl, max_iters, exact_verify, adaptive, max_leaves, z_lo_q, fac_lo_q, rho_denom, w_scale
    )
    d_cyl = (1.0 - math.log(rho_f) / math.log(5.0)) if rho_f > 0.0 else 9.0
    return AdaptiveCertTreeReport(
        p=p, c=c, alpha=alpha, level_b=b_lvl, active_leaves=act, effective_depth_max=b_lvl,
        certified_rho_q=rho_q if ok else _ZERO, certified_rho_float=rho_f, float_estimate_rho=rho_est,
        uniform_baseline_rho=unif_rho, leaves_saved_vs_uniform=max(0, n_tot - act),
        cert_verified_exact=ok, frozen_p3_a2_ok=_is_frozen_regime_blocked(3, 1, 2.0),
        frozen_p5_a1_ok=_is_frozen_regime_blocked(5, 1, 1.0), depth_histogram=hist,
        d_cyl_upper=d_cyl, z_lo_q=str(z_lo), fac_lo_q=str(fac_lo),
        total_hit_classes_checked=n_chk, adaptive_mode=adaptive,
    )


def build_p5_certtree_weights_export(
    target_level_b: int = 6,
    adaptive: bool = False,
    max_leaves: int = 2500,
    max_iters: int = 60,
    z_lo_q: Optional[Fraction] = None,
    fac_lo_q: Optional[Fraction] = None,
    rho_denom: int = 1000,
    w_scale: int = 1000000,
) -> Dict[str, object]:
    """Build exact-integer-certified `p5_twin` weights payload for independent oracle replay."""
    b_lvl = min(max(2, target_level_b), 7)
    act, _nt, hist, rho_q, rho_f, rho_est, unif_rho, ok, n_chk, q_scale, z_lo, fac_lo, w_int = _run_certtree_core(
        P5_TWIN_ALPHA, b_lvl, max_iters, True, adaptive, max_leaves, z_lo_q, fac_lo_q, rho_denom, w_scale
    )
    d_cyl = (1.0 - math.log(rho_f) / math.log(5.0)) if rho_f > 0.0 else 9.0
    return {
        "p": 5, "c": 1, "level_b": b_lvl, "adaptive_mode": adaptive, "active_leaves": act,
        "depth_histogram": dict(hist), "n_hit_classes": n_chk, "w_scale": w_scale,
        "q_scale": q_scale, "z_lo_q": str(z_lo), "fac_lo_q": str(fac_lo),
        "certified_rho_q": str(rho_q) if ok else "0", "certified_rho_float": round(rho_f, 8),
        "float_estimate_rho": round(rho_est, 8), "uniform_baseline_rho": round(unif_rho, 8),
        "d_cyl_upper": round(d_cyl, 8), "cert_verified_exact": ok, "weights_int": list(w_int),
    }


__all__ = [
    "AdaptiveCertTreeReport", "P5_FAC_LO_Q", "P5_TWIN_ALPHA", "P5_Z_LO_Q",
    "build_p5_certtree_weights_export", "run_adaptive_certtree_bellman", "verify_exact_p5_subeig_int",
]

# APAF Bioinformatics | nonlocal_certtree.py | Approved | 2027-01-02
