"""Lens 3: Additive-combinatorial sum-product energy and signed composite-ray Mellin lens.

Replaces single-point trajectory averages with multi-point 4-tuple and signed
complex-phase global invariants:
- Part A (Wall 1C): Scale-invariant (`9x`/`49x`) integer support doubling ratios
  and normalised additive vs. multiplicative energies `E_+(A)/|A|^3`, `E_x(A)/|A|^3`.
- Part B (Wall 2 / `#595` halo): Exact Archimedean strict-ballot `C_T` signed
  complex Mellin cancellation across composite rays `a * 3^v` at frequencies
  `t in {1, 2, 3, 5, 7}` plus Archimedean Gowers-style 3-step additive cumulant.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
from typing import Dict, Mapping, Sequence, Tuple

LENS3_SP_FEATURE_NAMES: Tuple[str, ...] = (
    "add_doubling",
    "diff_doubling",
    "mult_doubling",
    "add_energy_norm",
    "mult_energy_norm",
    "sum_product_log_ratio",
    "mult_minus_add_energy",
)
LENS3_MELLIN_FEATURE_NAMES: Tuple[str, ...] = (
    "signed_mellin_cancel_t1",
    "signed_mellin_cancel_t2",
    "signed_mellin_cancel_t3",
    "signed_mellin_cancel_t5",
    "signed_mellin_cancel_t7",
    "signed_ray_coherence",
    "signed_mellin_real_asym",
    "archimedean_u3_cumulant",
)


def _count_freqs(vals: Sequence[int]) -> Dict[int, int]:
    return functools.reduce(
        lambda d, v: dict(list(d.items()) + [(v, d.get(v, 0) + 1)]),
        vals,
        {},
    )


def extract_sum_product_features(states: Sequence[int]) -> Dict[str, float]:
    """Extract exact `gcd`-canonicalised, scale-invariant sum-product features of A."""
    pos = tuple(sorted(frozenset(filter(lambda x: x > 0, map(int, states)))))
    if len(pos) < 2:
        return dict(map(lambda k: (k, 0.0), LENS3_SP_FEATURE_NAMES))
    g = functools.reduce(math.gcd, pos, 0)
    canon = tuple(map(lambda x: x // g, pos))
    n = len(canon)
    # Pairwise sums, differences, products (n <= 40 keeps pairs <= 1,600)
    cap = canon[:32]
    nc = len(cap)
    pairs = tuple(
        functools.reduce(
            lambda acc, i: acc + tuple(map(lambda j: (cap[i], cap[j]), range(nc))),
            range(nc),
            (),
        )
    )
    sums = tuple(map(lambda ab: ab[0] + ab[1], pairs))
    diffs = tuple(map(lambda ab: ab[0] - ab[1], pairs))
    prods = tuple(map(lambda ab: ab[0] * ab[1], pairs))
    sum_freq = _count_freqs(sums)
    prod_freq = _count_freqs(prods)
    diff_set = frozenset(diffs)
    e_plus = sum(map(lambda c: c * c, sum_freq.values()))
    e_mult = sum(map(lambda c: c * c, prod_freq.values()))
    denom3 = float(nc * nc * nc)
    ep_n = float(e_plus) / denom3
    em_n = float(e_mult) / denom3
    add_d = float(len(sum_freq)) / float(nc)
    diff_d = float(len(diff_set)) / float(nc)
    mult_d = float(len(prod_freq)) / float(nc)
    _ = n
    return {
        "add_doubling": add_d,
        "diff_doubling": diff_d,
        "mult_doubling": mult_d,
        "add_energy_norm": ep_n,
        "mult_energy_norm": em_n,
        "sum_product_log_ratio": math.log(max(1e-12, mult_d / max(1e-12, add_d))),
        "mult_minus_add_energy": em_n - ep_n,
    }


def _enumerate_strict_ballot_ct(t_len: int, a: int = 3) -> Tuple[Tuple[int, int, int], ...]:
    """Enumerate strict-ballot binary words `w` of length `T` returning `(ones, shift_num, final_v)`."""
    log2_a = math.log(float(a)) / math.log(2.0)

    def _extend(
        acc: Tuple[Tuple[int, int, int], ...],
        step: int,
    ) -> Tuple[Tuple[int, int, int], ...]:
        rem = step + 1
        out_0 = tuple(
            filter(
                lambda st: st[0] * log2_a < float(rem) - 1e-12,
                map(lambda st: (st[0], st[1], st[2]), acc),
            )
        )
        # Note: odd step multiplies prior shift by a and adds 2^step
        out_1 = tuple(
            filter(
                lambda st: st[0] * log2_a < float(rem) - 1e-12,
                map(lambda st: (st[0] + 1, a * st[1] + (1 << step), st[0] + 1), acc),
            )
        )
        return out_0 + out_1

    return functools.reduce(_extend, range(t_len), ((0, 0, 0),))


def _mellin_cancel_at_t(
    points: Tuple[Tuple[float, int], ...],
    t_freq: float,
) -> Tuple[float, float]:
    """Compute signed complex Mellin cancellation `|sum z| / sum |z|` and real asymmetry."""
    if not points:
        return (0.0, 0.0)
    cs = tuple(
        map(
            lambda pt: (
                math.cos(t_freq * math.log(pt[0])),
                math.sin(t_freq * math.log(pt[0])),
            ),
            points,
        )
    )
    re_sum = sum(map(lambda z: z[0], cs))
    im_sum = sum(map(lambda z: z[1], cs))
    mag = math.hypot(re_sum, im_sum)
    n_f = float(len(points))
    return (mag / n_f, re_sum / n_f)


def extract_signed_mellin_features(a: int, c: int, t_len: int = 12) -> Dict[str, float]:
    """Extract signed composite-ray Mellin phase-cancellation features on strict-ballot `C_T`."""
    t_cap = min(max(4, t_len), 14)
    words = _enumerate_strict_ballot_ct(t_cap, a=a)
    if not words:
        return dict(map(lambda k: (k, 0.0), LENS3_MELLIN_FEATURE_NAMES))
    scale_2t = float(1 << t_cap)
    # Exact Archimedean shift z_T(w) / 2^T = c * shift_num / 2^T (positive magnitude for Mellin)
    signed_pts = tuple(
        map(
            lambda st: (max(1e-12, abs(float(c) * float(st[1]) / scale_2t + 1.0 / scale_2t)), st[2]),
            filter(lambda st: st[1] > 0, words),
        )
    )
    m1, r1 = _mellin_cancel_at_t(signed_pts, 1.0)
    m2, _r2 = _mellin_cancel_at_t(signed_pts, 2.0)
    m3, _r3 = _mellin_cancel_at_t(signed_pts, 3.0)
    m5, _r5 = _mellin_cancel_at_t(signed_pts, 5.0)
    m7, _r7 = _mellin_cancel_at_t(signed_pts, 7.0)
    # Group by composite ray index v = ones count
    ray_groups: Dict[int, Tuple[Tuple[float, int], ...]] = functools.reduce(
        lambda d, pt: dict(list(d.items()) + [(pt[1], d.get(pt[1], ()) + (pt,))]),
        signed_pts,
        {},
    )
    ray_vals = tuple(
        map(
            lambda grp: _mellin_cancel_at_t(grp, 1.0)[0],
            filter(lambda grp: len(grp) >= 2, ray_groups.values()),
        )
    )
    ray_coh = (sum(ray_vals) / float(len(ray_vals))) if ray_vals else 0.0
    # Signed real asymmetry between c > 0 and c < 0 lifts on fractional part
    u3_pts = tuple(map(lambda st: (math.cos(2.0 * math.pi * (float(c) * float(st[1]) / scale_2t)),), words))
    u3_mean = sum(map(lambda x: x[0], u3_pts)) / float(len(u3_pts))
    u3_cum = sum(map(lambda x: (x[0] - u3_mean) ** 3, u3_pts)) / float(len(u3_pts))
    return {
        "signed_mellin_cancel_t1": m1,
        "signed_mellin_cancel_t2": m2,
        "signed_mellin_cancel_t3": m3,
        "signed_mellin_cancel_t5": m5,
        "signed_mellin_cancel_t7": m7,
        "signed_ray_coherence": ray_coh,
        "signed_mellin_real_asym": r1,
        "archimedean_u3_cumulant": u3_cum,
    }


def _orbit_states(a: int, c: int, x0: int, m: int) -> Tuple[int, ...]:
    def _v2(n: int) -> int:
        return (abs(n) & -abs(n)).bit_length() - 1

    def _step(acc: Tuple[int, Tuple[int, ...]], _k: int) -> Tuple[int, Tuple[int, ...]]:
        x_cur, xs = acc
        val = a * x_cur + c
        v2 = _v2(val) if val != 0 else 1
        return (abs(val >> v2) if val != 0 else 1, xs + (x_cur,))

    return functools.reduce(_step, range(m), (x0, ()))[1]


def _cycle_total_s(a: int, c: int, x0: int, m: int) -> int:
    def _v2(n: int) -> int:
        return (abs(n) & -abs(n)).bit_length() - 1

    def _step(acc: Tuple[int, int], _k: int) -> Tuple[int, int]:
        x_cur, s_tot = acc
        val = a * x_cur + c
        v2 = _v2(val) if val != 0 else 1
        return (abs(val >> v2) if val != 0 else 1, s_tot + v2)

    return functools.reduce(_step, range(m), (x0, 0))[1]


def build_lens3_wall1c_dataset(cycles_json: str = "") -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
]:
    """Build train/blind-holdout Lens 3 sum-product matrices for Wall 1C."""
    target_seeds = (
        (27, 17), (703, 19), (9663, 21), (10087, 17), (35655, 21), (270271, 23),
        (235, 17), (257, 17), (265, 17), (323, 17), (335, 17), (391, 17),
        (485, 17), (595, 17), (731, 19), (919, 19), (1223, 19), (1543, 19),
    )
    t_specs = tuple(map(lambda p: (f"w3p1_x{p[0]}_m{p[1]}", _orbit_states(3, 1, p[0], p[1])), target_seeds))
    t_tr, t_ho = t_specs[:12], t_specs[12:]
    builtin: Tuple[Tuple[int, int, int], ...] = (
        (-1, 1, 1), (-1, 5, 5), (-1, 17, 11), (5, 1, 2), (5, 19, 3), (5, 23, 3),
        (5, 187, 7), (5, 347, 7), (7, 5, 3), (-5, 1, 1), (-5, 5, 3), (-7, 1, 2),
        (-7, 7, 2), (11, 1, 2), (13, 1, 2), (-17, 5, 4), (19, 5, 3),
        (-139, 1291, 12), (-179, 211, 9), (-193, 5617, 19),
    )
    loaded = builtin
    if cycles_json:
        p = pathlib.Path(cycles_json)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw.get("sample_mined_cycles") or raw.get("all_cycles") or raw.get("mined_cycles") or raw.get("cycles") or ()
            parsed = tuple(
                map(
                    lambda d: (int(d["c"]), int(d["x0"]), int(d["m"])),
                    filter(lambda d: isinstance(d, Mapping) and int(d.get("c", 1)) != 1 and int(d.get("m", 0)) >= 2, items),
                )
            )
            if parsed:
                loaded = parsed
    # Identical filter to `build_lens1_wall1c_dataset` for exact 1-to-1 pairing across 120 cycles
    dedup = tuple(
        sorted(
            frozenset(filter(lambda r: r[2] <= 24 and _cycle_total_s(3, r[0], r[1], r[2]) <= 52, loaded)),
            key=lambda r: (abs(r[0]), r[2], r[1]),
        )
    )
    w_specs = tuple(map(lambda r: (f"cy_c{r[0]}_x{r[1]}_m{r[2]}", _orbit_states(3, r[0], r[1], r[2])), dedup[:120]))
    mid_w = max(1, len(w_specs) // 2)
    w_tr, w_ho = w_specs[:mid_w], w_specs[mid_w:]

    def _to_row(xs: Tuple[int, ...]) -> Tuple[float, ...]:
        f = extract_sum_product_features(xs)
        return tuple(map(lambda k: f[k], LENS3_SP_FEATURE_NAMES))

    return (
        tuple(map(lambda p: p[0], t_tr)),
        tuple(map(lambda p: p[0], w_tr)),
        tuple(map(lambda p: _to_row(p[1]), t_tr)),
        tuple(map(lambda p: _to_row(p[1]), w_tr)),
        tuple(map(lambda p: p[0], t_ho)),
        tuple(map(lambda p: p[0], w_ho)),
        tuple(map(lambda p: _to_row(p[1]), t_ho)),
        tuple(map(lambda p: _to_row(p[1]), w_ho)),
    )


def build_lens3_wall2_mellin_dataset(t_len: int = 12) -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
]:
    """Build exact Wall 2 signed composite-ray Mellin matrix (`3x+1` vs `3x-1`/`3x+5`/`5x+1`)."""
    def _row(a: int, c: int, t_val: int) -> Tuple[float, ...]:
        f = extract_signed_mellin_features(a, c, t_val)
        return tuple(map(lambda k: f[k], LENS3_MELLIN_FEATURE_NAMES))

    t_ids = (f"w2_3xp1_T{t_len - 2}", f"w2_3xp1_T{t_len}")
    t_rows = (_row(3, 1, t_len - 2), _row(3, 1, t_len))
    w_ids = (f"w2_3xm1_T{t_len}", f"w2_3xp5_T{t_len}", f"w2_5xp1_T{t_len}")
    w_rows = (_row(3, -1, t_len), _row(3, 5, t_len), _row(5, 1, t_len))
    return (t_ids, w_ids, t_rows, w_rows)


# APAF Bioinformatics | nonlocal_additive_mellin.py | Approved | 2027-01-02
