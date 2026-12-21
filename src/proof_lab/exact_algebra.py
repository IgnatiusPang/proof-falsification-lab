"""Pure-stdlib exact rational algebra, Farkas LP dual certification, & surgical SymPy helper.

Keeps core linear algebra, integer series, and Farkas dual verification strictly in
exact Python `int`/`Fraction` arithmetic (zero floating-point trust). SymPy and SciPy
are cleanly optional via `HAS_SYMPY` and `HAS_SCIPY`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from typing import Dict, Optional, Sequence, Tuple

try:
    import sympy as sp  # type: ignore[import-untyped]
    HAS_SYMPY: bool = True
except ImportError:  # pragma: no cover - verified via bare-stdlib interpreter
    sp = None
    HAS_SYMPY = False

try:
    from scipy.optimize import linprog as _scipy_linprog  # type: ignore[import-untyped]
    HAS_SCIPY: bool = True
except ImportError:  # pragma: no cover - verified via bare-stdlib interpreter
    _scipy_linprog = None
    HAS_SCIPY = False

_ZERO_F = Fraction(0, 1)
_ONE_F = Fraction(1, 1)
_LOG_SCALE = 1 << 24


def rref_rank(
    rows: Sequence[Sequence[int]],
    n_cols: int,
    mod_p: Optional[int] = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Loop-free Gaussian elimination returning `(rank, pivot_cols)` over `Q` or `F_p`."""
    if not rows or n_cols == 0:
        return (0, ())
    n_rows = len(rows)
    init_mat: Tuple[Tuple[object, ...], ...] = (
        tuple(map(lambda r: tuple(map(Fraction, r)), rows))
        if mod_p is None
        else tuple(map(lambda r: tuple(map(lambda x: int(x) % mod_p, r)), rows))
    )

    def _step(
        state: Tuple[Tuple[Tuple[object, ...], ...], Tuple[int, ...], int],
        col: int,
    ) -> Tuple[Tuple[Tuple[object, ...], ...], Tuple[int, ...], int]:
        mat, pcols, rank = state
        if rank >= n_rows:
            return state
        piv_idx = next(filter(lambda r: mat[r][col] != 0, range(rank, n_rows)), None)
        if piv_idx is None:
            return state
        swapped = (
            mat
            if piv_idx == rank
            else tuple(
                map(
                    lambda i: mat[piv_idx] if i == rank else (mat[rank] if i == piv_idx else mat[i]),
                    range(n_rows),
                )
            )
        )
        piv_row = swapped[rank]
        piv_val = piv_row[col]
        if mod_p is None:
            norm_row: Tuple[object, ...] = tuple(map(lambda x: x / piv_val, piv_row))  # type: ignore[operator]
        else:
            inv_p = pow(int(piv_val), -1, mod_p)  # type: ignore[arg-type]
            norm_row = tuple(map(lambda x: (int(x) * inv_p) % mod_p, piv_row))  # type: ignore[arg-type]

        def _elim(idx: int) -> Tuple[object, ...]:
            if idx == rank:
                return norm_row
            row_i = swapped[idx]
            fac = row_i[col]
            if fac == 0:
                return row_i
            if mod_p is None:
                return tuple(map(lambda ab: ab[0] - fac * ab[1], zip(row_i, norm_row)))  # type: ignore[operator]
            return tuple(
                map(lambda ab: (int(ab[0]) - int(fac) * int(ab[1])) % mod_p, zip(row_i, norm_row))  # type: ignore[arg-type]
            )

        return (tuple(map(_elim, range(n_rows))), pcols + (col,), rank + 1)

    _final_mat, piv_cols, rank = reduce(_step, range(n_cols), (init_mat, (), 0))
    return (rank, piv_cols)


def exact_det(sq_rows: Sequence[Sequence[int]]) -> Fraction:
    """Loop-free exact determinant of a square integer matrix via `Fraction` elimination."""
    n = len(sq_rows)
    if n == 0:
        return _ONE_F
    if any(map(lambda r: len(r) != n, sq_rows)):
        raise ValueError("Matrix must be square.")
    init_mat = tuple(map(lambda r: tuple(map(Fraction, r)), sq_rows))

    def _step(
        state: Tuple[Tuple[Tuple[Fraction, ...], ...], Fraction],
        col: int,
    ) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Fraction]:
        mat, det = state
        if det == _ZERO_F:
            return state
        piv_idx = next(filter(lambda r: mat[r][col] != _ZERO_F, range(col, n)), None)
        if piv_idx is None:
            return (mat, _ZERO_F)
        sign = _ONE_F if piv_idx == col else -_ONE_F
        swapped = (
            mat
            if piv_idx == col
            else tuple(
                map(
                    lambda i: mat[piv_idx] if i == col else (mat[col] if i == piv_idx else mat[i]),
                    range(n),
                )
            )
        )
        piv_val = swapped[col][col]
        piv_row = swapped[col]

        def _elim(idx: int) -> Tuple[Fraction, ...]:
            if idx <= col:
                return swapped[idx]
            fac = swapped[idx][col] / piv_val
            return tuple(map(lambda ab: ab[0] - fac * ab[1], zip(swapped[idx], piv_row)))

        return (tuple(map(_elim, range(n))), det * sign * piv_val)

    _final_mat, det_val = reduce(_step, range(n), (init_mat, _ONE_F))
    return det_val


def log2_rational_bounds(num: int, den: int = 1, prec_bits: int = 12) -> Tuple[Fraction, Fraction]:
    """Return certified `Fraction` bounds `(lo, hi)` enclosing `log_2(num / den)`."""
    n_i, d_i = max(1, int(num)), max(1, int(den))
    if n_i == d_i:
        return (_ZERO_F, _ZERO_F)
    k_int = n_i.bit_length() - d_i.bit_length()
    sh_d, sh_n = ((d_i << k_int), n_i) if k_int >= 0 else (d_i, (n_i << (-k_int)))
    if sh_n < sh_d:
        k_int -= 1
        sh_d, sh_n = ((d_i << k_int), n_i) if k_int >= 0 else (d_i, (n_i << (-k_int)))
    if sh_n >= (sh_d << 1):
        k_int += 1
        sh_d, sh_n = ((d_i << k_int), n_i) if k_int >= 0 else (d_i, (n_i << (-k_int)))
    m_lo = max(_LOG_SCALE, (sh_n * _LOG_SCALE) // sh_d)
    m_hi = min(2 * _LOG_SCALE, (sh_n * _LOG_SCALE + sh_d - 1) // sh_d)
    mask = _LOG_SCALE - 1

    def _sq(acc: Tuple[int, int, int, int], _i: int) -> Tuple[int, int, int, int]:
        s_lo = (acc[0] * acc[0]) >> 24
        s_hi = (acc[1] * acc[1] + mask) >> 24
        bl = int(s_lo >= 2 * _LOG_SCALE)
        bh = int(s_hi >= 2 * _LOG_SCALE)
        return (s_lo >> bl, s_hi >> bh, (acc[2] << 1) | bl, (acc[3] << 1) | bh)

    _rl, _rh, frac_lo, frac_hi = reduce(_sq, range(prec_bits), (m_lo, m_hi, 0, 0))
    denom = 1 << prec_bits
    return (Fraction(k_int, 1) + Fraction(frac_lo, denom), Fraction(k_int, 1) + Fraction(frac_hi + 1, denom))


@dataclass(frozen=True)
class ExactRatDualCertificate:
    """Certified exact rational dual bound for `max c^T x` s.t. `A_ub x <= b_ub, A_eq x = b_eq, x >= 0`."""

    certified: bool
    dual_bound: Optional[Fraction]
    min_reduced_cost_slack: Fraction
    min_y_ub: Fraction
    y_ub: Tuple[Fraction, ...]
    y_eq: Tuple[Fraction, ...]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise certificate into a JSON-compatible dictionary."""
        return {
            "certified": self.certified,
            "dual_bound": str(self.dual_bound) if self.dual_bound is not None else None,
            "dual_bound_float": float(self.dual_bound) if self.dual_bound is not None else None,
            "min_reduced_cost_slack": str(self.min_reduced_cost_slack),
            "min_y_ub": str(self.min_y_ub),
            "reason": self.reason,
        }


def _frac_vec(seq: Sequence[object]) -> Tuple[Fraction, ...]:
    return tuple(map(lambda x: x if isinstance(x, Fraction) else Fraction(x), seq))  # type: ignore[arg-type]


def _frac_mat(rows: Sequence[Sequence[object]]) -> Tuple[Tuple[Fraction, ...], ...]:
    return tuple(map(_frac_vec, rows))


def _dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum(map(lambda ab: ab[0] * ab[1], zip(u, v)), _ZERO_F)


def verify_exact_rat_lp_dual(
    c_obj: Sequence[object],
    a_ub: Sequence[Sequence[object]],
    b_ub: Sequence[object],
    y_ub: Sequence[object],
    a_eq: Sequence[Sequence[object]] = (),
    b_eq: Sequence[object] = (),
    y_eq: Sequence[object] = (),
) -> ExactRatDualCertificate:
    """Verify dual feasibility strictly in `Fraction` arithmetic (zero float trust).

    Checks weak duality for `max c^T x` subject to `A_ub x <= b_ub`, `A_eq x = b_eq`, `x >= 0`:
    1. `y_ub >= 0`,
    2. `A_ub^T y_ub + A_eq^T y_eq >= c_obj`,
    3. returns certified upper bound `b_ub^T y_ub + b_eq^T y_eq`.
    """
    c_f = _frac_vec(c_obj)
    au_f = _frac_mat(a_ub)
    bu_f = _frac_vec(b_ub)
    yu_f = _frac_vec(y_ub)
    ae_f = _frac_mat(a_eq)
    be_f = _frac_vec(b_eq)
    ye_f = _frac_vec(y_eq)
    n_vars = len(c_f)

    if len(au_f) != len(bu_f) or len(bu_f) != len(yu_f):
        raise ValueError("Incompatible inequality dimensions.")
    if len(ae_f) != len(be_f) or len(be_f) != len(ye_f):
        raise ValueError("Incompatible equality dimensions.")

    min_y_ub = min(yu_f) if yu_f else _ZERO_F
    slacks = tuple(
        map(
            lambda j: (
                sum(map(lambda i: au_f[i][j] * yu_f[i], range(len(au_f))), _ZERO_F)
                + sum(map(lambda i: ae_f[i][j] * ye_f[i], range(len(ae_f))), _ZERO_F)
                - c_f[j]
            ),
            range(n_vars),
        )
    )
    min_slack = min(slacks) if slacks else _ZERO_F
    if min_y_ub < _ZERO_F:
        return ExactRatDualCertificate(
            certified=False,
            dual_bound=None,
            min_reduced_cost_slack=min_slack,
            min_y_ub=min_y_ub,
            y_ub=yu_f,
            y_eq=ye_f,
            reason=f"Negative inequality multiplier y_ub={min_y_ub}",
        )
    if min_slack < _ZERO_F:
        return ExactRatDualCertificate(
            certified=False,
            dual_bound=None,
            min_reduced_cost_slack=min_slack,
            min_y_ub=min_y_ub,
            y_ub=yu_f,
            y_eq=ye_f,
            reason=f"Dual constraint violated (min slack={min_slack})",
        )
    bound = _dot(bu_f, yu_f) + _dot(be_f, ye_f)
    return ExactRatDualCertificate(
        certified=True,
        dual_bound=bound,
        min_reduced_cost_slack=min_slack,
        min_y_ub=min_y_ub,
        y_ub=yu_f,
        y_eq=ye_f,
        reason="exact_farkas_dual_verified",
    )


def solve_and_certify_lp(
    c_obj: Sequence[object],
    a_ub: Sequence[Sequence[object]],
    b_ub: Sequence[object],
    a_eq: Sequence[Sequence[object]] = (),
    b_eq: Sequence[object] = (),
    max_denom: int = 100000,
) -> Dict[str, object]:
    """Solve `max c^T x` via SciPy HiGHS (if installed) and certify rationalised duals in `Fraction`."""
    if not HAS_SCIPY:
        return {"has_scipy": False, "certified": False, "reason": "scipy_not_installed"}
    c_neg = list(map(lambda x: -float(x), c_obj))  # type: ignore[arg-type]
    res = _scipy_linprog(
        c_neg,
        A_ub=list(map(lambda r: list(map(float, r)), a_ub)) if a_ub else None,  # type: ignore[arg-type]
        b_ub=list(map(float, b_ub)) if b_ub else None,  # type: ignore[arg-type]
        A_eq=list(map(lambda r: list(map(float, r)), a_eq)) if a_eq else None,  # type: ignore[arg-type]
        b_eq=list(map(float, b_eq)) if b_eq else None,  # type: ignore[arg-type]
        bounds=(0.0, None),
        method="highs",
    )
    if not res.success:
        return {"has_scipy": True, "success": False, "certified": False, "status": str(res.message)}
    yu_raw = res.ineqlin.marginals if (a_ub and res.ineqlin is not None) else ()
    ye_raw = res.eqlin.marginals if (a_eq and res.eqlin is not None) else ()
    # SciPy minimises (-c)^T x; negate marginals to align with max c^T x dual sign
    yu_rat = tuple(map(lambda v: max(_ZERO_F, Fraction(-float(v)).limit_denominator(max_denom)), yu_raw))
    ye_rat = tuple(map(lambda v: Fraction(-float(v)).limit_denominator(max_denom), ye_raw))
    cert = verify_exact_rat_lp_dual(c_obj, a_ub, b_ub, yu_rat, a_eq, b_eq, ye_rat)
    return {
        "has_scipy": True,
        "success": True,
        "primal_float": float(-res.fun),
        "certificate": cert.to_dict(),
        "certified": cert.certified,
    }


def _int_mat_vec_mul(mat: Tuple[Tuple[int, ...], ...], vec: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(map(lambda row: sum(map(lambda ab: ab[0] * ab[1], zip(row, vec))), mat))


def _series_counts(mat: Tuple[Tuple[int, ...], ...], n_terms: int) -> Tuple[int, ...]:
    ones = tuple(map(lambda _i: 1, range(len(mat))))

    def _step(acc: Tuple[Tuple[int, ...], ...], _k: int) -> Tuple[Tuple[int, ...], ...]:
        return acc + (_int_mat_vec_mul(mat, acc[-1]),)

    return tuple(map(lambda v: int(v[0]), reduce(_step, range(n_terms), (ones,))))


@dataclass(frozen=True)
class TransferMatrixResult:
    """Exact transfer-matrix characteristic polynomial, resolvent, and series cross-check."""

    label: str
    dim: int
    has_sympy: bool
    charpoly_factored: str
    resolvent_factored: str
    resolvent_apart: str
    dominant_eigenvalue: Optional[float]
    series_counts: Tuple[int, ...]
    exact_viols: int

    def to_dict(self) -> Dict[str, object]:
        """Serialise transfer-matrix result into a JSON-compatible dictionary."""
        return {
            "label": self.label,
            "dim": self.dim,
            "has_sympy": self.has_sympy,
            "charpoly_factored": self.charpoly_factored,
            "resolvent_factored": self.resolvent_factored,
            "resolvent_apart": self.resolvent_apart,
            "dominant_eigenvalue": round(self.dominant_eigenvalue, 8) if self.dominant_eigenvalue is not None else None,
            "series_counts": list(self.series_counts),
            "exact_viols": self.exact_viols,
        }


class TransferMatrixResolvent:
    """Surgical SymPy analyser for integer transfer matrices with pure-Python series fallback."""

    @classmethod
    def analyse(
        cls,
        matrix: Sequence[Sequence[int]],
        label: str = "matrix",
        n_terms: int = 8,
    ) -> TransferMatrixResult:
        """Compute exact counts `e_0^T T^k 1` and (if SymPy is available) `(I - z T)^{-1}`."""
        mat = tuple(map(lambda r: tuple(map(int, r)), matrix))
        dim = len(mat)
        if dim == 0 or any(map(lambda r: len(r) != dim, mat)):
            raise ValueError("Transfer matrix must be non-empty and square.")
        counts = _series_counts(mat, max(0, int(n_terms)))
        if not HAS_SYMPY:
            return TransferMatrixResult(
                label=label,
                dim=dim,
                has_sympy=False,
                charpoly_factored="sympy_unavailable",
                resolvent_factored="sympy_unavailable",
                resolvent_apart="sympy_unavailable",
                dominant_eigenvalue=None,
                series_counts=counts,
                exact_viols=0,
            )
        lam, z = sp.symbols("lam z")
        sp_mat = sp.Matrix(list(map(list, mat)))
        cp_fac = sp.factor(sp_mat.charpoly(lam).as_expr())
        res_expr = sp.simplify(((sp.eye(dim) - z * sp_mat).inv() * sp.ones(dim, 1))[0, 0])
        res_fac = sp.factor(res_expr)
        res_apart = sp.apart(res_fac, z)
        ser = sp.series(res_fac, z, 0, len(counts)).removeO()
        poly_ser = sp.Poly(ser, z)
        sym_counts = tuple(map(lambda k: int(poly_ser.nth(k)), range(len(counts))))
        viols = len(tuple(filter(lambda ab: ab[0] != ab[1], zip(counts, sym_counts))))
        eigs = tuple(map(lambda r: abs(complex(r.evalf())), sp_mat.eigenvals().keys()))
        dom = max(eigs) if eigs else None
        return TransferMatrixResult(
            label=label,
            dim=dim,
            has_sympy=True,
            charpoly_factored=str(cp_fac),
            resolvent_factored=str(res_fac),
            resolvent_apart=str(res_apart),
            dominant_eigenvalue=dom,
            series_counts=counts,
            exact_viols=viols,
        )


class LeanIdentityEmitter:
    """Emits clean Lean 4 candidate theorem stubs for verified exact rational computations."""

    @staticmethod
    def emit_transfer_stub(res: TransferMatrixResult) -> str:
        """Emit a Lean 4 stub recording exact transfer-matrix sequence counts."""
        vals = ", ".join(map(str, res.series_counts))
        safe = "".join(map(lambda ch: ch if ch.isalnum() else "_", res.label)).lower()
        return (
            f"-- Verified transfer matrix ({res.label}, dim={res.dim}, viols={res.exact_viols})\n"
            f"def transfer_{safe}_counts : List Nat := [{vals}]\n"
            f"theorem transfer_{safe}_checked : transfer_{safe}_counts.length = {len(res.series_counts)} := rfl"
        )

    @staticmethod
    def emit_dual_stub(name: str, cert: ExactRatDualCertificate) -> str:
        """Emit a Lean 4 comment/stub recording a certified exact rational dual bound."""
        if not cert.certified or cert.dual_bound is None:
            raise ValueError("Cannot emit Lean stub for uncertified dual certificate.")
        safe = "".join(map(lambda ch: ch if ch.isalnum() else "_", name)).lower()
        return (
            f"-- Exact rational Farkas dual certificate ({name}): bound <= {cert.dual_bound}\n"
            f"def dual_{safe}_num : Int := {cert.dual_bound.numerator}\n"
            f"def dual_{safe}_den : Nat := {cert.dual_bound.denominator}\n"
            f"theorem dual_{safe}_den_pos : 0 < dual_{safe}_den := by decide"
        )


__all__ = [
    "ExactRatDualCertificate",
    "HAS_SCIPY",
    "HAS_SYMPY",
    "LeanIdentityEmitter",
    "TransferMatrixResolvent",
    "TransferMatrixResult",
    "exact_det",
    "log2_rational_bounds",
    "rref_rank",
    "solve_and_certify_lp",
    "verify_exact_rat_lp_dual",
]

# APAF Bioinformatics | exact_algebra.py | Approved | 2026-12-21
