"""Pure-stdlib exact rational nullspace and Lovasz LLL integer-relation miner.

Discovers exact small-integer algebraic identities across non-local observables
without relying on evolutionary guessing:
- `rref_nullspace_q`: exact basis of the rational nullspace over Q via RREF.
- `lll_reduce_basis`: exact `Fraction` Gram-Schmidt Lovasz LLL lattice reduction
  with bounded iterative folding (`functools.reduce`, zero loops, zero recursion
  overflow).
- `mine_exact_integer_relations`: combines exact nullspace mining (for exact
  `Fraction` rows) with LLL integer-relation reduction (for scaled decimal or
  rational vectors) and verifies every candidate on blind holdout rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import math
from typing import Dict, Sequence, Tuple

_ZERO = Fraction(0, 1)
_ONE = Fraction(1, 1)


@dataclass(frozen=True)
class ExactRelationCandidate:
    """Candidate integer linear identity sum_j coeffs[j] * x_j == 0."""

    coeffs: Tuple[int, ...]
    formula: str
    method: str
    l2_norm: float
    train_max_abs_err: float
    holdout_max_abs_err: float
    holdout_passed: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialise relation candidate to a JSON-compatible dictionary."""
        return {
            "coeffs": list(self.coeffs),
            "formula": self.formula,
            "method": self.method,
            "l2_norm": round(self.l2_norm, 6),
            "train_max_abs_err": self.train_max_abs_err,
            "holdout_max_abs_err": self.holdout_max_abs_err,
            "holdout_passed": self.holdout_passed,
        }


@dataclass(frozen=True)
class LllMineReport:
    """Summary of exact nullspace and LLL integer-relation mining."""

    label: str
    feature_names: Tuple[str, ...]
    train_count: int
    holdout_count: int
    nullspace_dim: int
    candidates: Tuple[ExactRelationCandidate, ...]
    verified_relations: Tuple[ExactRelationCandidate, ...]
    lll_steps_used: int

    def to_dict(self) -> Dict[str, object]:
        """Serialise mining report to a JSON-compatible dictionary."""
        return {
            "label": self.label,
            "feature_names": list(self.feature_names),
            "train_count": self.train_count,
            "holdout_count": self.holdout_count,
            "nullspace_dim": self.nullspace_dim,
            "verified_count": len(self.verified_relations),
            "candidates": list(map(lambda c: c.to_dict(), self.candidates)),
            "verified_relations": list(map(lambda c: c.to_dict(), self.verified_relations)),
            "lll_steps_used": self.lll_steps_used,
        }


def _dot_q(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return functools.reduce(lambda acc, ab: acc + ab[0] * ab[1], zip(u, v), _ZERO)


def _norm_sq_q(u: Sequence[Fraction]) -> Fraction:
    return _dot_q(u, u)


def _vec_sub_scaled_q(u: Sequence[Fraction], v: Sequence[Fraction], s: Fraction) -> Tuple[Fraction, ...]:
    return tuple(map(lambda ab: ab[0] - s * ab[1], zip(u, v)))


def _round_q_to_int(q: Fraction) -> int:
    if q >= _ZERO:
        return (2 * q.numerator + q.denominator) // (2 * q.denominator)
    return -((2 * (-q.numerator) + q.denominator) // (2 * q.denominator))


def _canonical_int_vec(vec: Sequence[int]) -> Tuple[int, ...]:
    non_zero = tuple(filter(lambda x: x != 0, vec))
    if not non_zero:
        return tuple(vec)
    g = functools.reduce(math.gcd, map(abs, non_zero), 0)
    sign = -1 if non_zero[0] < 0 else 1
    return tuple(map(lambda x: (sign * x) // g, vec))


def _vec_to_int_from_q(vec_q: Sequence[Fraction]) -> Tuple[int, ...]:
    denoms = tuple(map(lambda q: q.denominator, vec_q))
    lcm_d = functools.reduce(lambda a, b: (a * b) // math.gcd(a, b), denoms, 1)
    raw = tuple(map(lambda q: int(q * lcm_d), vec_q))
    return _canonical_int_vec(raw)


def format_relation_formula(coeffs: Sequence[int], names: Sequence[str]) -> str:
    """Format an exact integer linear relation as a readable equation string."""
    terms = tuple(filter(lambda pair: pair[0] != 0, zip(coeffs, names)))
    if not terms:
        return "0 = 0"

    def _fmt_term(idx_pair: Tuple[int, Tuple[int, str]]) -> str:
        idx, (c_val, name) = idx_pair
        if idx == 0:
            if c_val == 1:
                return name
            if c_val == -1:
                return f"-{name}"
            return f"{c_val}*{name}"
        sign = "+" if c_val > 0 else "-"
        ac = abs(c_val)
        return f" {sign} {name}" if ac == 1 else f" {sign} {ac}*{name}"

    return "".join(map(_fmt_term, enumerate(terms))) + " = 0"


def _eliminate_pivot_col(
    state: Tuple[Tuple[Tuple[Fraction, ...], ...], int, Tuple[int, ...]],
    col: int,
) -> Tuple[Tuple[Tuple[Fraction, ...], ...], int, Tuple[int, ...]]:
    rows, piv_row, piv_cols = state
    n_rows = len(rows)
    if piv_row >= n_rows:
        return state
    candidates = tuple(filter(lambda r: rows[r][col] != _ZERO, range(piv_row, n_rows)))
    if not candidates:
        return state
    swap_r = candidates[0]
    swapped = (
        rows[:piv_row]
        + (rows[swap_r],)
        + rows[piv_row + 1 : swap_r]
        + (rows[piv_row],)
        + rows[swap_r + 1 :]
        if swap_r != piv_row
        else rows
    )
    piv_val = swapped[piv_row][col]
    piv_norm = tuple(map(lambda v: v / piv_val, swapped[piv_row]))

    def _reduce_row(idx_row: Tuple[int, Tuple[Fraction, ...]]) -> Tuple[Fraction, ...]:
        idx, row = idx_row
        if idx == piv_row:
            return piv_norm
        factor = row[col]
        return row if factor == _ZERO else _vec_sub_scaled_q(row, piv_norm, factor)

    reduced = tuple(map(_reduce_row, enumerate(swapped)))
    return (reduced, piv_row + 1, piv_cols + (col,))


def rref_nullspace_q(rows_q: Sequence[Sequence[Fraction]]) -> Tuple[Tuple[Fraction, ...], ...]:
    """Compute exact rational basis of the right nullspace {v in Q^d : A v = 0}."""
    if not rows_q or not rows_q[0]:
        return ()
    n_cols = len(rows_q[0])
    init_rows = tuple(map(lambda r: tuple(map(Fraction, r)), rows_q))
    rref_rows, _rank, piv_cols = functools.reduce(
        _eliminate_pivot_col, range(n_cols), (init_rows, 0, ())
    )
    piv_set = frozenset(piv_cols)
    free_cols = tuple(filter(lambda c: c not in piv_set, range(n_cols)))

    def _build_null_vec(free_col: int) -> Tuple[Fraction, ...]:
        piv_lookup = dict(
            map(
                lambda r_c: (r_c[1], -rref_rows[r_c[0]][free_col]),
                enumerate(piv_cols),
            )
        )
        return tuple(
            map(
                lambda c: _ONE if c == free_col else piv_lookup.get(c, _ZERO),
                range(n_cols),
            )
        )

    return tuple(map(_build_null_vec, free_cols))


def _gram_schmidt_q(
    basis_q: Tuple[Tuple[Fraction, ...], ...]
) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...]]:
    def _add_vec(
        acc: Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...]],
        b_i: Tuple[Fraction, ...],
    ) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...]]:
        orths, mus, nsqs = acc
        mu_row = tuple(
            map(
                lambda j: (_dot_q(b_i, orths[j]) / nsqs[j]) if nsqs[j] != _ZERO else _ZERO,
                range(len(orths)),
            )
        )
        proj_sub = functools.reduce(
            lambda cur, j: cur if mu_row[j] == _ZERO else _vec_sub_scaled_q(cur, orths[j], mu_row[j]),
            range(len(orths)),
            b_i,
        )
        return (orths + (proj_sub,), mus + (mu_row,), nsqs + (_norm_sq_q(proj_sub),))

    return functools.reduce(_add_vec, basis_q, ((), (), ()))


def _size_reduce_row(
    basis_q: Tuple[Tuple[Fraction, ...], ...],
    k: int,
    j: int,
) -> Tuple[Tuple[Fraction, ...], ...]:
    _orths, mus, _nsqs = _gram_schmidt_q(basis_q[: k + 1])
    mu_kj = mus[k][j]
    q_int = _round_q_to_int(mu_kj)
    if q_int == 0:
        return basis_q
    new_bk = _vec_sub_scaled_q(basis_q[k], basis_q[j], Fraction(q_int, 1))
    return basis_q[:k] + (new_bk,) + basis_q[k + 1 :]


def lll_reduce_basis(
    basis_z: Sequence[Sequence[int]],
    delta: Fraction = Fraction(3, 4),
    max_steps: int = 600,
) -> Tuple[Tuple[Tuple[int, ...], ...], int]:
    """Perform exact `Fraction` Lovasz LLL lattice basis reduction."""
    n = len(basis_z)
    if n <= 1:
        return (tuple(map(lambda r: tuple(map(int, r)), basis_z)), 0)
    init_q = tuple(map(lambda r: tuple(map(lambda x: Fraction(int(x), 1), r)), basis_z))

    def _step(
        state: Tuple[Tuple[Tuple[Fraction, ...], ...], int, int, bool],
        _iter: int,
    ) -> Tuple[Tuple[Tuple[Fraction, ...], ...], int, int, bool]:
        b_cur, k, steps, done = state
        if done or k >= n:
            return (b_cur, k, steps, True)
        b_red = functools.reduce(
            lambda cur, j: _size_reduce_row(cur, k, j),
            range(k - 1, -1, -1),
            b_cur,
        )
        _orths, mus, nsqs = _gram_schmidt_q(b_red[: k + 1])
        lhs = nsqs[k]
        mu_prev = mus[k][k - 1]
        rhs = (delta - mu_prev * mu_prev) * nsqs[k - 1]
        if lhs >= rhs or nsqs[k - 1] == _ZERO:
            return (b_red, k + 1, steps + 1, (k + 1) >= n)
        swapped = b_red[: k - 1] + (b_red[k], b_red[k - 1]) + b_red[k + 1 :]
        return (swapped, max(k - 1, 1), steps + 1, False)

    final_b, _k_end, steps_used, _done = functools.reduce(
        _step, range(max_steps), (init_q, 1, 0, False)
    )
    return (tuple(map(lambda r: tuple(map(int, r)), final_b)), steps_used)


def _eval_err(coeffs: Sequence[int], rows_q: Sequence[Sequence[Fraction]]) -> float:
    if not rows_q:
        return 0.0
    return max(map(lambda row: float(abs(_dot_q(tuple(map(Fraction, coeffs)), row))), rows_q))


def _make_candidate(
    coeffs: Tuple[int, ...],
    names: Tuple[str, ...],
    method: str,
    train_q: Tuple[Tuple[Fraction, ...], ...],
    holdout_q: Tuple[Tuple[Fraction, ...], ...],
    tol: float,
) -> ExactRelationCandidate:
    norm_val = math.sqrt(float(sum(map(lambda x: x * x, coeffs))))
    tr_err = _eval_err(coeffs, train_q)
    ho_err = _eval_err(coeffs, holdout_q)
    passed = (tr_err <= tol) and (ho_err <= tol) and any(map(lambda x: x != 0, coeffs))
    return ExactRelationCandidate(
        coeffs=coeffs,
        formula=format_relation_formula(coeffs, names),
        method=method,
        l2_norm=norm_val,
        train_max_abs_err=tr_err,
        holdout_max_abs_err=ho_err,
        holdout_passed=passed,
    )


def mine_exact_integer_relations(
    train_rows_q: Sequence[Sequence[Fraction]],
    feature_names: Sequence[str],
    holdout_rows_q: Sequence[Sequence[Fraction]] = (),
    label: str = "lll_relation_mine",
    max_l2_norm: float = 80.0,
    scale_int: int = 10 ** 9,
    tol: float = 1e-8,
    max_lll_steps: int = 800,
) -> LllMineReport:
    """Mine exact rational nullspace and LLL small-integer relations with holdout audit."""
    names = tuple(feature_names)
    d = len(names)
    tr_q = tuple(map(lambda r: tuple(map(Fraction, r)), train_rows_q))
    ho_q = tuple(map(lambda r: tuple(map(Fraction, r)), holdout_rows_q))
    if d == 0 or not tr_q:
        return LllMineReport(label, names, len(tr_q), len(ho_q), 0, (), (), 0)
    ns_basis = rref_nullspace_q(tr_q)
    ns_vecs = tuple(map(_vec_to_int_from_q, ns_basis))

    # Build LLL matrix [I_d | round(scale_int * X^T)] on up to min(d+2, len(tr_q)) rows
    sel_rows = tr_q[: min(len(tr_q), d + 2)]
    lat_rows = tuple(
        map(
            lambda j: (
                tuple(map(lambda i: 1 if i == j else 0, range(d)))
                + tuple(map(lambda r: _round_q_to_int(r[j] * scale_int), sel_rows))
            ),
            range(d),
        )
    )
    red_rows, steps_used = lll_reduce_basis(lat_rows, max_steps=max_lll_steps)
    lll_raw = tuple(map(lambda r: _canonical_int_vec(r[:d]), red_rows))
    lll_filt = tuple(
        filter(
            lambda v: any(map(lambda x: x != 0, v))
            and math.sqrt(float(sum(map(lambda x: x * x, v)))) <= max_l2_norm,
            lll_raw,
        )
    )
    seen_ns = set(ns_vecs)
    unique_lll = tuple(filter(lambda v: v not in seen_ns, dict.fromkeys(lll_filt)))
    ns_cands = tuple(map(lambda v: _make_candidate(v, names, "rref_nullspace", tr_q, ho_q, tol), ns_vecs))
    lll_cands = tuple(map(lambda v: _make_candidate(v, names, "lll_lattice", tr_q, ho_q, tol), unique_lll))
    all_cands = tuple(sorted(ns_cands + lll_cands, key=lambda c: (not c.holdout_passed, c.l2_norm, c.formula)))
    verified = tuple(filter(lambda c: c.holdout_passed and c.l2_norm <= max_l2_norm, all_cands))
    return LllMineReport(
        label=label,
        feature_names=names,
        train_count=len(tr_q),
        holdout_count=len(ho_q),
        nullspace_dim=len(ns_basis),
        candidates=all_cands,
        verified_relations=verified,
        lll_steps_used=steps_used,
    )


# APAF Bioinformatics | exact_lll_miner.py | Approved | 2027-01-02
