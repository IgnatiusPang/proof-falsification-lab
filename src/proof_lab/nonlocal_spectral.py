"""Lens 2: p-adic Mahler basis, transfer-operator spectra, and adaptive CertTree Bellman.

Provides non-Fourier spectral and Banach-space invariants over exact fixed-total
Syracuse shells and p-adic cylinder trees (Walls 2 and 3):
- `exact_fixed_total_shell_counts`: exact integer DP over unit residues `U_n`.
- `mahler_coefficients_q`: exact `Fraction` binomial forward differences (Mahler
  basis `C(x, k)`), Amice p-adic valuation decay slope, and Haar wavelet decay.
- `extract_spectral_mahler_features`: non-Fourier Mahler/Haar/transfer-operator
  singular-value ratio features separating unfrozen vs. frozen Wall 3 regimes
  using symmetric Gram deflation `G = M^T M` on the true mean-centred operator.
- Re-exports `AdaptiveCertTreeReport`, `run_adaptive_certtree_bellman`, and
  `build_p5_certtree_weights_export` from `nonlocal_certtree.py`.
"""

from __future__ import annotations

from fractions import Fraction
import functools
import math
from typing import Dict, Sequence, Tuple

from .nonlocal_certtree import (
    AdaptiveCertTreeReport,
    P5_FAC_LO_Q,
    P5_TWIN_ALPHA,
    P5_Z_LO_Q,
    build_p5_certtree_weights_export,
    run_adaptive_certtree_bellman,
    verify_exact_p5_subeig_int,
)

_ZERO = Fraction(0, 1)
LENS2_FEATURE_NAMES: Tuple[str, ...] = (
    "mahler_l1_tail_ratio",
    "mahler_log_decay_slope",
    "mahler_padic_val_slope",
    "haar_wavelet_decay",
    "transfer_sv_ratio",
    "transfer_trace_norm",
    "entropy_gap_over_logp",
)


def _vp(n: int, p: int) -> int:
    def _step(acc: Tuple[int, int], _i: int) -> Tuple[int, int]:
        rem, k = acc
        return (rem // p, k + 1) if (rem > 0 and rem % p == 0) else acc

    return functools.reduce(_step, range(128), (abs(n), 0))[1]


def exact_fixed_total_shell_counts(p: int, c: int, n: int, s: int) -> Tuple[int, ...]:
    """Compute exact integer counts over residues mod `p^n` for compositions of `s` into `n` parts."""
    mod_n = p ** n
    if n <= 0 or s < n:
        return tuple(map(lambda _i: 0, range(mod_n)))
    inv2_tbl = tuple(map(lambda a: pow(2, -a, mod_n), range(s + 1)))

    def _step_len(dp: Tuple[Tuple[int, ...], ...], k_idx: int) -> Tuple[Tuple[int, ...], ...]:
        k = k_idx + 1

        def _build_t(t: int) -> Tuple[int, ...]:
            if t < k:
                return tuple(map(lambda _r: 0, range(mod_n)))
            if k == 1:
                r0 = (c * inv2_tbl[t]) % mod_n
                return tuple(map(lambda r: 1 if r == r0 else 0, range(mod_n)))
            prev_ts = range(k - 1, t)

            def _accum(vec: Tuple[int, ...], t_prev: int) -> Tuple[int, ...]:
                a = t - t_prev
                src = dp[t_prev]
                if not any(src):
                    return vec
                mult = inv2_tbl[a]
                updates = map(
                    lambda r: (((p * r + c) * mult) % mod_n, src[r]),
                    filter(lambda r: src[r] > 0, range(mod_n)),
                )
                buf = dict(enumerate(vec))

                def _upd(d: Dict[int, int], kv: Tuple[int, int]) -> Dict[int, int]:
                    d[kv[0]] = d.get(kv[0], 0) + kv[1]
                    return d

                merged = functools.reduce(_upd, updates, buf)
                return tuple(map(lambda r: merged.get(r, 0), range(mod_n)))

            zero_vec = tuple(map(lambda _r: 0, range(mod_n)))
            return functools.reduce(_accum, prev_ts, zero_vec)

        return tuple(map(_build_t, range(s + 1)))

    init_dp = tuple(map(lambda _t: tuple(map(lambda _r: 0, range(mod_n))), range(s + 1)))
    final_dp = functools.reduce(_step_len, range(n), init_dp)
    return final_dp[s]


def mahler_coefficients_q(vals_q: Sequence[Fraction], max_k: int = 16) -> Tuple[Fraction, ...]:
    """Compute exact `Fraction` Mahler binomial forward-difference coefficients `a_k`."""
    arr = tuple(map(Fraction, vals_q))
    if not arr:
        return ()
    lim = min(len(arr), max(1, max_k + 1))

    def _one_k(k: int) -> Fraction:
        return functools.reduce(
            lambda acc, j: acc + ((-1 if ((k - j) % 2 == 1) else 1) * math.comb(k, j) * arr[j]),
            range(k + 1),
            _ZERO,
        )

    return tuple(map(_one_k, range(lim)))


def _slope_lin(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum(map(lambda xy: (xy[0] - mx) * (xy[1] - my), zip(xs, ys)))
    den = sum(map(lambda x: (x - mx) ** 2, xs))
    return (num / den) if den > 1e-18 else 0.0


def _sym_power_top_eig(gram: Tuple[Tuple[float, ...], ...], iters: int = 60) -> Tuple[float, Tuple[float, ...]]:
    """Compute largest eigenvalue and unit eigenvector of symmetric PSD matrix `gram`."""
    n = len(gram)
    if n == 0:
        return (0.0, ())
    # Slightly asymmetric deterministic seed avoids orthogonality to odd modes
    raw0 = tuple(map(lambda i: 1.0 + 0.13 * math.sin(float(i + 1) * 1.7), range(n)))
    n0 = math.sqrt(sum(map(lambda x: x * x, raw0)))
    v0 = tuple(map(lambda x: x / max(1e-18, n0), raw0))

    def _step(v: Tuple[float, ...], _k: int) -> Tuple[float, ...]:
        gv = tuple(map(lambda row: sum(map(lambda ab: ab[0] * ab[1], zip(row, v))), gram))
        norm = math.sqrt(sum(map(lambda x: x * x, gv)))
        return v if norm <= 1e-18 else tuple(map(lambda x: x / norm, gv))

    ve = functools.reduce(_step, range(iters), v0)
    gve = tuple(map(lambda row: sum(map(lambda ab: ab[0] * ab[1], zip(row, ve))), gram))
    lam = max(0.0, sum(map(lambda ab: ab[0] * ab[1], zip(ve, gve))))
    return (lam, ve)


def _transfer_operator_sv_ratio(p: int, c: int, alpha: float, k_level: int = 0) -> Tuple[float, float]:
    """Compute top-2 singular-value ratio `sigma_2 / sigma_1` via Gram `G = M^T M` deflation."""
    lvl = k_level if k_level >= 2 else (3 if p == 3 else 2)
    mod_k = p ** lvl
    units = tuple(filter(lambda r: r % p != 0, range(1, mod_k)))
    n = len(units)
    unif = 1.0 / float(max(1, n))
    z = 2.0 ** (-alpha)

    def _row_for(u: int) -> Tuple[float, ...]:
        acc: Dict[int, float] = functools.reduce(
            lambda d, s: dict(
                list(d.items())
                + [(
                    ((p * u + c) * pow(2, -s, mod_k)) % mod_k,
                    d.get(((p * u + c) * pow(2, -s, mod_k)) % mod_k, 0.0) + (1.0 - z) * (z ** (s - 1)),
                )]
            ),
            range(1, 32),
            {},
        )
        return tuple(map(lambda v: acc.get(v, 0.0) - unif, units))

    mat = tuple(map(_row_for, units))
    # Form symmetric PSD Gram matrix G = M^T M
    gram = tuple(
        map(
            lambda i: tuple(
                map(lambda j: sum(map(lambda k: mat[k][i] * mat[k][j], range(n))), range(n))
            ),
            range(n),
        )
    )
    lam1, v1 = _sym_power_top_eig(gram)
    gram2 = tuple(
        map(
            lambda i: tuple(map(lambda j: gram[i][j] - lam1 * v1[i] * v1[j], range(n))),
            range(n),
        )
    )
    lam2, _v2 = _sym_power_top_eig(gram2)
    sig1 = math.sqrt(lam1)
    sig2 = math.sqrt(lam2)
    tr_norm = sum(map(lambda i: abs(mat[i][i]), range(n))) / float(max(1, n))
    return (sig2 / max(1e-12, sig1) if sig1 > 1e-12 else 0.0, tr_norm)


def extract_spectral_mahler_features(p: int, c: int, alpha: float, n: int = 3) -> Dict[str, float]:
    """Extract non-Fourier p-adic Mahler, Haar, and transfer-operator spectral features."""
    n_cap = min(max(2, n), 3)
    sigma = 1.0 / (1.0 - 2.0 ** (-alpha))
    s_typ = max(n_cap + 1, int(round(sigma * float(n_cap))))
    counts = exact_fixed_total_shell_counts(p, c, n_cap, s_typ)
    units = tuple(filter(lambda r: r % p != 0, range(1, p ** n_cap)))
    u_counts = tuple(map(lambda r: counts[r], units))
    tot = max(1, sum(u_counts))
    u_q = tuple(map(lambda cnt: Fraction(cnt, tot), u_counts))
    u_int_q = tuple(map(lambda cnt: Fraction(cnt, 1), u_counts))
    m_coeffs = mahler_coefficients_q(u_q, max_k=min(12, len(u_q) - 1))
    m_int = mahler_coefficients_q(u_int_q, max_k=min(12, len(u_int_q) - 1))
    m_abs = tuple(map(lambda q: float(abs(q)), m_coeffs))
    l1_all = sum(m_abs)
    tail_l1 = sum(m_abs[len(m_abs) // 2 :])
    ks_nz = tuple(filter(lambda k: k >= 1 and m_abs[k] > 1e-18, range(len(m_abs))))
    log_slope = _slope_lin(
        tuple(map(float, ks_nz)),
        tuple(map(lambda k: math.log(m_abs[k]), ks_nz)),
    )
    vp_vals = tuple(
        map(
            lambda k: float(_vp(m_int[k].numerator, p)) / float(k),
            filter(lambda k: k >= 1 and m_int[k].numerator != 0, range(len(m_int))),
        )
    )
    vp_slope = (sum(vp_vals) / float(len(vp_vals))) if vp_vals else 0.0
    half = len(u_q) // 2
    diffs = tuple(map(lambda i: float(abs(u_q[2 * i] - u_q[2 * i + 1])), range(half)))
    haar_dec = sum(diffs) / max(1e-12, float(sum(map(abs, u_q))))
    sv_ratio, tr_norm = _transfer_operator_sv_ratio(p, c, alpha, k_level=0)
    q_s = 1.0 / sigma
    h_comp = sigma * (-q_s * math.log(q_s, 2.0) - (1.0 - q_s) * math.log(1.0 - q_s, 2.0))
    ent_gap = (h_comp - math.log(float(p), 2.0)) / math.log(float(p), 2.0)
    return {
        "mahler_l1_tail_ratio": (tail_l1 / l1_all) if l1_all > 1e-18 else 0.0,
        "mahler_log_decay_slope": log_slope,
        "mahler_padic_val_slope": vp_slope,
        "haar_wavelet_decay": haar_dec,
        "transfer_sv_ratio": sv_ratio,
        "transfer_trace_norm": tr_norm,
        "entropy_gap_over_logp": ent_gap,
    }


def build_lens2_wall3_dataset() -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
]:
    """Build exact Wall 3 four-regime Lens 2 Mahler/spectral feature matrix."""
    def _row(p: int, c: int, alpha: float, n: int) -> Tuple[float, ...]:
        f = extract_spectral_mahler_features(p, c, alpha, n=n)
        return tuple(map(lambda k: f[k], LENS2_FEATURE_NAMES))

    t_ids = ("w3_p3_subcrit_050", "w3_p3_a1", "w3_p5_twin")
    t_rows = (_row(3, 1, 0.50, 3), _row(3, 1, 1.00, 3), _row(5, 1, P5_TWIN_ALPHA, 2))
    w_ids = ("w3_p3_a2_frozen", "w3_p5_a1_frozen", "w3_p7_dead_coset")
    w_rows = (_row(3, 1, 2.00, 3), _row(5, 1, 1.00, 2), _row(7, 1, 1.00, 2))
    return (t_ids, w_ids, t_rows, w_rows)


__all__ = [
    "AdaptiveCertTreeReport",
    "LENS2_FEATURE_NAMES",
    "P5_FAC_LO_Q",
    "P5_TWIN_ALPHA",
    "P5_Z_LO_Q",
    "build_lens2_wall3_dataset",
    "build_p5_certtree_weights_export",
    "exact_fixed_total_shell_counts",
    "extract_spectral_mahler_features",
    "mahler_coefficients_q",
    "run_adaptive_certtree_bellman",
    "verify_exact_p5_subeig_int",
]

# APAF Bioinformatics | nonlocal_spectral.py | Approved | 2027-01-02
