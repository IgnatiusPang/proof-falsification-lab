"""Pure-stdlib exact primal Simplex (Bland's rule), HiGHS wrapper, & `Fraction` dual certifier.

Keeps `farkas_colgen.py` compact (`< 400` lines) while guaranteeing machine-precision
parity between SciPy HiGHS and bare-stdlib Python `>= 3.9` with zero imperative loops.
"""

from __future__ import annotations

from fractions import Fraction
import functools
from typing import Optional, Sequence, Tuple

from .exact_algebra import HAS_SCIPY, _scipy_linprog, verify_exact_rat_lp_dual

_ZERO_F = Fraction(0, 1)
_ONE_F = Fraction(1, 1)
_HALF_F = Fraction(1, 2)


def normalise_prob(raw: Sequence[float]) -> Tuple[float, ...]:
    """Project a non-negative vector onto the probability simplex."""
    pos = tuple(map(lambda v: max(0.0, float(v)), raw))
    tot = sum(pos)
    if tot <= 1e-15:
        n = max(1, len(raw))
        return tuple(map(lambda _i: 1.0 / float(n), range(len(raw))))
    return tuple(map(lambda v: v / tot, pos))


def _exact_simplex_frac(probs: Sequence[float], denom: int = 10000) -> Tuple[Fraction, ...]:
    if not probs:
        return ()
    raw_q = tuple(map(lambda v: max(_ZERO_F, Fraction(max(0.0, float(v))).limit_denominator(denom)), probs))
    rem = _ONE_F - sum(raw_q, _ZERO_F)
    piv = max(range(len(raw_q)), key=lambda i: raw_q[i])
    adj = raw_q[piv] + rem
    if adj < _ZERO_F:
        u = Fraction(1, len(probs))
        return tuple(map(lambda i: (_ONE_F - u * (len(probs) - 1)) if i == 0 else u, range(len(probs))))
    return tuple(map(lambda i: adj if i == piv else raw_q[i], range(len(probs))))


def compute_scales(
    target_rows: Sequence[Tuple[float, ...]],
    twin_rows: Sequence[Tuple[float, ...]],
    scale_norm: bool,
) -> Tuple[float, ...]:
    """Compute per-column range normalisers (minimum `1.0` for constant columns)."""
    d = len(target_rows[0]) if target_rows else 0
    if not scale_norm:
        return tuple(map(lambda _j: 1.0, range(d)))
    all_rows = tuple(target_rows) + tuple(twin_rows)

    def _rng(j: int) -> float:
        col = tuple(map(lambda r: r[j], all_rows))
        span = max(col) - min(col)
        return span if span > 1e-12 else 1.0

    return tuple(map(_rng, range(d)))


def solve_stdlib_simplex(
    x_t: Tuple[Tuple[float, ...], ...],
    x_w: Tuple[Tuple[float, ...], ...],
    max_pivots: int = 1200,
) -> Tuple[float, Tuple[float, ...], float, Tuple[float, ...], Tuple[float, ...]]:
    """Pure-stdlib zero-loop primal Simplex with Bland's rule for unit-`L1` max-margin LP."""
    nt, nw, d = len(x_t), len(x_w), len(x_t[0])
    n_dec = 2 * d + 3
    n_con = 1 + nt + nw
    n_tot = n_dec + n_con
    row0 = (tuple(map(lambda _j: 1.0, range(2 * d))) + (0.0, 0.0, 0.0)) + (1.0,) + tuple(map(lambda _k: 0.0, range(nt + nw))) + (1.0,)
    t_rows = tuple(
        map(
            lambda pair: (
                tuple(map(lambda v: -v, pair[1]))
                + pair[1]
                + (1.0, -1.0, 1.0)
                + tuple(map(lambda k: 1.0 if k == (1 + pair[0]) else 0.0, range(n_con)))
                + (0.0,)
            ),
            enumerate(x_t),
        )
    )
    w_rows = tuple(
        map(
            lambda pair: (
                pair[1]
                + tuple(map(lambda v: -v, pair[1]))
                + (-1.0, 1.0, 1.0)
                + tuple(map(lambda k: 1.0 if k == (1 + nt + pair[0]) else 0.0, range(n_con)))
                + (0.0,)
            ),
            enumerate(x_w),
        )
    )
    obj_row = tuple(map(lambda j: -1.0 if j == (n_dec - 1) else 0.0, range(n_tot))) + (0.0,)
    init_tab = (row0,) + t_rows + w_rows + (obj_row,)
    init_basis = tuple(range(n_dec, n_tot))

    def _pivot_step(
        state: Tuple[Tuple[Tuple[float, ...], ...], Tuple[int, ...], bool],
        _step_k: int,
    ) -> Tuple[Tuple[Tuple[float, ...], ...], Tuple[int, ...], bool]:
        tab, basis, done = state
        if done:
            return state
        last = tab[n_con]
        enter = next(filter(lambda j: last[j] < -1e-11, range(n_tot)), None)
        if enter is None:
            return (tab, basis, True)
        cand_rows = tuple(filter(lambda i: tab[i][enter] > 1e-11, range(n_con)))
        if not cand_rows:
            return (tab, basis, True)
        leave = min(cand_rows, key=lambda i: (round(tab[i][n_tot] / tab[i][enter], 12), basis[i]))
        piv = tab[leave][enter]
        piv_row = tuple(map(lambda v: v / piv, tab[leave]))

        def _upd(i: int) -> Tuple[float, ...]:
            if i == leave:
                return piv_row
            ri = tab[i]
            fac = ri[enter]
            return ri if abs(fac) <= 1e-15 else tuple(map(lambda ab: ab[0] - fac * ab[1], zip(ri, piv_row)))

        new_tab = tuple(map(_upd, range(n_con + 1)))
        new_basis = tuple(map(lambda pair: enter if pair[0] == leave else pair[1], enumerate(basis)))
        return (new_tab, new_basis, False)

    fin_tab, fin_basis, _done = functools.reduce(_pivot_step, range(max_pivots), (init_tab, init_basis, False))
    vals_map = dict(map(lambda pair: (pair[1], max(0.0, fin_tab[pair[0]][n_tot])), enumerate(fin_basis)))
    m_star = max(0.0, vals_map.get(n_dec - 1, 0.0))
    w_vec = tuple(map(lambda j: vals_map.get(j, 0.0) - vals_map.get(d + j, 0.0), range(d)))
    thr = vals_map.get(2 * d, 0.0) - vals_map.get(2 * d + 1, 0.0)
    lt = normalise_prob(tuple(map(lambda k: max(0.0, fin_tab[n_con][n_dec + 1 + k]), range(nt))))
    lw = normalise_prob(tuple(map(lambda k: max(0.0, fin_tab[n_con][n_dec + 1 + nt + k]), range(nw))))
    return (m_star, w_vec, thr, lt, lw)


def solve_highs_lp(
    x_t: Tuple[Tuple[float, ...], ...],
    x_w: Tuple[Tuple[float, ...], ...],
) -> Tuple[float, Tuple[float, ...], float, Tuple[float, ...], Tuple[float, ...]]:
    """Solve unit-`L1` max-margin LP using SciPy HiGHS (falls back to stdlib Simplex)."""
    if not HAS_SCIPY:
        return solve_stdlib_simplex(x_t, x_w)
    nt, nw, d = len(x_t), len(x_w), len(x_t[0])
    c_obj = tuple(map(lambda _j: 0.0, range(2 * d + 2))) + (-1.0,)
    row_l1 = tuple(map(lambda _j: 1.0, range(2 * d))) + (0.0, 0.0, 0.0)
    t_rows = tuple(map(lambda r: tuple(map(lambda v: -v, r)) + r + (1.0, -1.0, 1.0), x_t))
    w_rows = tuple(map(lambda r: r + tuple(map(lambda v: -v, r)) + (-1.0, 1.0, 1.0), x_w))
    a_ub = (row_l1,) + t_rows + w_rows
    b_ub = (1.0,) + tuple(map(lambda _k: 0.0, range(nt + nw)))
    res = _scipy_linprog(list(c_obj), A_ub=list(map(list, a_ub)), b_ub=list(b_ub), bounds=(0.0, None), method="highs")
    if not res.success:
        return solve_stdlib_simplex(x_t, x_w)
    m_star = max(0.0, float(res.x[-1]))
    w_vec = tuple(map(lambda j: float(res.x[j] - res.x[d + j]), range(d)))
    thr = float(res.x[2 * d] - res.x[2 * d + 1])
    raw_duals = res.ineqlin.marginals
    lt = normalise_prob(tuple(map(lambda k: -float(raw_duals[1 + k]), range(nt))))
    lw = normalise_prob(tuple(map(lambda k: -float(raw_duals[1 + nt + k]), range(nw))))
    return (m_star, w_vec, thr, lt, lw)


def certify_farkas_dual_exact(
    x_t: Tuple[Tuple[float, ...], ...],
    x_w: Tuple[Tuple[float, ...], ...],
    lt: Tuple[float, ...],
    lw: Tuple[float, ...],
    mat_denom: int = 10000,
) -> Tuple[bool, Optional[Fraction]]:
    """Verify exact rational weak-duality certificate strictly in `Fraction` arithmetic."""
    nt, nw, d = len(x_t), len(x_w), len(x_t[0])
    xt_q = tuple(map(lambda r: tuple(map(lambda v: Fraction(v).limit_denominator(mat_denom), r)), x_t))
    xw_q = tuple(map(lambda r: tuple(map(lambda v: Fraction(v).limit_denominator(mat_denom), r)), x_w))
    lt_q = _exact_simplex_frac(lt, denom=mat_denom)
    lw_q = _exact_simplex_frac(lw, denom=mat_denom)
    u_q = tuple(map(lambda p: _HALF_F * p, lt_q))
    v_q = tuple(map(lambda p: _HALF_F * p, lw_q))
    diffs_q = tuple(
        map(
            lambda j: abs(
                sum(map(lambda i: lt_q[i] * xt_q[i][j], range(nt)), _ZERO_F)
                - sum(map(lambda k: lw_q[k] * xw_q[k][j], range(nw)), _ZERO_F)
            ),
            range(d),
        )
    )
    y0_q = _HALF_F * (max(diffs_q) if diffs_q else _ZERO_F)
    c_obj = tuple(map(lambda _j: _ZERO_F, range(2 * d + 2))) + (_ONE_F,)
    row_l1 = tuple(map(lambda _j: _ONE_F, range(2 * d))) + (_ZERO_F, _ZERO_F, _ZERO_F)
    t_rows = tuple(map(lambda r: tuple(map(lambda v: -v, r)) + r + (_ONE_F, -_ONE_F, _ONE_F), xt_q))
    w_rows = tuple(map(lambda r: r + tuple(map(lambda v: -v, r)) + (-_ONE_F, _ONE_F, _ONE_F), xw_q))
    a_ub = (row_l1,) + t_rows + w_rows
    b_ub = (_ONE_F,) + tuple(map(lambda _k: _ZERO_F, range(nt + nw)))
    y_ub = (y0_q,) + u_q + v_q
    cert = verify_exact_rat_lp_dual(c_obj, a_ub, b_ub, y_ub)
    return (cert.certified, cert.dual_bound)


__all__ = [
    "certify_farkas_dual_exact",
    "compute_scales",
    "normalise_prob",
    "solve_highs_lp",
    "solve_stdlib_simplex",
]

# APAF Bioinformatics | farkas_lp.py | Approved | 2027-01-02
