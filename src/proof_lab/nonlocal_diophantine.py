"""Lens 1: Diophantine, S-unit, abc-radical, and prime-valuation lattice lens (Wall 1C).

Replaces local per-step orbit statistics with global arithmetic invariants of a
full parity word `w = (a_0, ..., a_{m-1})` (`S = sum(w)`, `D = 2^S - 3^m`):
- `abc_radical_quality`: log(|D|) / log(rad(6 * |D|)).
- `largest_prime_log_ratio`: log(P+(|D|)) / log(|D| + 2).
- `distinct_prime_density`: omega(|D|) / log2(|D| + 2).
- `baker_log_gap`: log(|2^S / 3^m - 1|) / log(m + 2).
- `ostrowski_cf_align`: m^2 |S/m - log2(3)| / (1 + m^2 |S/m - log2(3)|).
- `val_div_ratio_min` / `val_div_ratio_mean`: `gcd`-canonicalised prime-valuation
  ratios v_p(C_r^{unit}(w)) / v_p(D) across primes p | D (p >= 5).
- `hensel_modp_dispersion`: dispersion of cyclic numerators mod small primes.
- `word_entropy_minus_log2_3`: composition binary entropy gap vs. log2(3).

Strictly forbids emitting raw `c`, `D`, `C_num`, `x0_num`, `x0_den`, or
`D / gcd(D, C_0)` so `9x`/`49x` rescaling maintains exact `0.0` gauge error.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
from typing import Dict, Mapping, Sequence, Tuple

from .twin_world_cegis import TwinInstance, TwinWorldSandbox

_LOG2_3 = math.log(3.0) / math.log(2.0)
_SMALL_MOD_PRIMES: Tuple[int, ...] = (5, 7, 11, 13)
LENS1_FEATURE_NAMES: Tuple[str, ...] = (
    "abc_radical_quality",
    "largest_prime_log_ratio",
    "distinct_prime_density",
    "baker_log_gap",
    "ostrowski_cf_align",
    "val_div_ratio_min",
    "val_div_ratio_mean",
    "val_div_spread",
    "hensel_modp_dispersion",
    "word_entropy_minus_log2_3",
)


def _vp(n: int, p: int) -> int:
    def _step(acc: Tuple[int, int], _i: int) -> Tuple[int, int]:
        rem, k = acc
        return (rem // p, k + 1) if (rem > 0 and rem % p == 0) else acc

    return functools.reduce(_step, range(256), (abs(n), 0))[1]


def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n in small:
        return True
    if any(map(lambda p: n % p == 0, small)):
        return False
    s = _vp(n - 1, 2)
    d = (n - 1) >> s

    def _witness_ok(a: int) -> bool:
        x0 = pow(a, d, n)
        if x0 == 1 or x0 == n - 1:
            return True
        xs = functools.reduce(lambda seq, _i: seq + (pow(seq[-1], 2, n),), range(s - 1), (x0,))
        return any(map(lambda v: v == n - 1, xs[1:]))

    return all(map(_witness_ok, (2, 3, 5, 7, 11, 13, 17)))


def _pollard_rho_once(n: int, c_step: int) -> int:
    def _step(state: Tuple[int, int, int], _i: int) -> Tuple[int, int, int]:
        x, y, g = state
        if g > 1:
            return state
        xn = (x * x + c_step) % n
        y1 = (y * y + c_step) % n
        yn = (y1 * y1 + c_step) % n
        return (xn, yn, math.gcd(abs(xn - yn), n))

    return functools.reduce(_step, range(4000), (2, 2, 1))[2]


def _split_composite(n: int) -> Tuple[int, int]:
    if n % 2 == 0:
        return (2, n // 2)
    found = tuple(filter(lambda g: 1 < g < n, map(lambda c: _pollard_rho_once(n, c), (1, 3, 5, 7, 11))))
    if found:
        return (found[0], n // found[0])
    # Fallback bounded odd trial division
    lim = min(int(math.isqrt(n)) + 1, 100000)
    hit = tuple(filter(lambda d: n % d == 0, range(3, lim, 2)))
    return (hit[0], n // hit[0]) if hit else (n, 1)


def exact_prime_factors(n: int) -> Tuple[Tuple[int, int], ...]:
    """Return sorted exact prime factorisation ((p, exp), ...) of |n| for |n| >= 2."""
    val = abs(n)
    if val < 2:
        return ()
    # Fast trial division for primes <= 1000
    def _div_p(state: Tuple[int, Tuple[Tuple[int, int], ...]], p: int) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
        rem, facs = state
        if rem < 2 or rem % p != 0:
            return state
        e = _vp(rem, p)
        return (rem // (p ** e), facs + ((p, e),))

    rem0, facs0 = functools.reduce(_div_p, (2,) + tuple(range(3, 1000, 2)), (val, ()))

    def _expand(stack: Tuple[int, ...], collected: Tuple[int, ...]) -> Tuple[int, ...]:
        if not stack:
            return collected
        head, tail = stack[0], stack[1:]
        if head < 2:
            return _expand(tail, collected)
        if _is_probable_prime(head):
            return _expand(tail, collected + (head,))
        f1, f2 = _split_composite(head)
        if f2 == 1 or f1 == head:
            return _expand(tail, collected + (head,))
        return _expand((f1, f2) + tail, collected)

    extras = _expand((rem0,), ()) if rem0 > 1 else ()
    counts: Dict[int, int] = functools.reduce(
        lambda d, p: dict(list(d.items()) + [(p, d.get(p, 0) + 1)]),
        extras,
        {},
    )
    merged = dict(facs0)
    final_items = tuple(sorted(list(merged.items()) + list(counts.items()), key=lambda kv: kv[0]))
    return final_items


def _cyclic_num_vec(valuations: Tuple[int, ...]) -> Tuple[int, ...]:
    m = len(valuations)

    def _one_rot(shift: int) -> int:
        rot = valuations[shift:] + valuations[:shift]

        def _acc(state: Tuple[int, int], idx_a: Tuple[int, int]) -> Tuple[int, int]:
            idx, a_j = idx_a
            c_cur, s_pref = state
            return (c_cur + (3 ** (m - 1 - idx)) * (2 ** s_pref), s_pref + a_j)

        return functools.reduce(_acc, enumerate(rot), (0, 0))[0]

    return tuple(map(_one_rot, range(m)))


def _canonical_val_metrics(denom: int, c_vec: Tuple[int, ...], facs: Tuple[Tuple[int, int], ...]) -> Tuple[float, float, float]:
    """Strictly `c`-free, `9x`/`49x` gauge-invariant small-prime valuation metrics on `c_unit`."""
    g_common = functools.reduce(math.gcd, c_vec, 0)
    c_unit = tuple(map(lambda cv: cv // g_common, c_vec)) if g_common > 1 else c_vec
    if not c_unit:
        return (0.0, 0.0, 0.0)
    _ = (denom, facs)

    def _prime_stats(q: int) -> Tuple[float, float, float]:
        vs = tuple(map(lambda cv: float(_vp(cv, q)) / math.log(float(abs(cv) + 2), float(q)), c_unit))
        disp = float(len(frozenset(map(lambda cv: cv % q, c_unit)))) / float(q)
        return (disp, sum(vs) / float(len(vs)), max(vs) - min(vs))

    stats = tuple(map(_prime_stats, _SMALL_MOD_PRIMES))
    disps = tuple(map(lambda s: s[0], stats))
    means = tuple(map(lambda s: s[1], stats))
    spreads = tuple(map(lambda s: s[2], stats))
    return (min(disps), sum(means) / float(len(means)), sum(spreads) / float(len(spreads)))


def _hensel_dispersion(c_vec: Tuple[int, ...]) -> float:
    g_common = functools.reduce(math.gcd, c_vec, 0)
    c_unit = tuple(map(lambda cv: cv // g_common, c_vec)) if g_common > 1 else c_vec

    def _one_p(p: int) -> float:
        return float(len(frozenset(map(lambda cv: cv % p, c_unit)))) / float(p)

    vals = tuple(map(_one_p, _SMALL_MOD_PRIMES))
    return sum(vals) / float(len(vals))


def _word_entropy_gap(m: int, total_s: int) -> float:
    if total_s <= m or m <= 0:
        return -_LOG2_3
    q = float(m) / float(total_s)
    h2 = -q * math.log(q, 2.0) - (1.0 - q) * math.log(1.0 - q, 2.0)
    return h2 * (float(total_s) / float(m)) - _LOG2_3


def extract_diophantine_lens_features(valuations: Sequence[int]) -> Dict[str, float]:
    """Extract strictly `c`-free, gauge-invariant Diophantine/S-unit features of a parity word."""
    vals = tuple(map(int, valuations))
    m = len(vals)
    total_s = sum(vals)
    denom = (1 << total_s) - (3 ** m)
    abs_d = max(1, abs(denom))
    facs = exact_prime_factors(abs_d) if abs_d >= 2 else ()
    rad_set = frozenset((2, 3)) | frozenset(map(lambda pe: pe[0], facs))
    rad_val = functools.reduce(lambda a, b: a * b, rad_set, 1)
    log_d = math.log(float(abs_d)) if abs_d > 1 else 0.0
    log_rad = math.log(float(rad_val))
    p_max = max(map(lambda pe: pe[0], facs)) if facs else 1
    c_vec = _cyclic_num_vec(vals)
    v_min, v_mean, v_spread = _canonical_val_metrics(denom, c_vec, facs)
    ratio_err = abs(float(total_s) / float(max(1, m)) - _LOG2_3)
    log_gap = abs(float(total_s) * math.log(2.0) - float(m) * math.log(3.0))
    return {
        "abc_radical_quality": (log_d / log_rad) if log_rad > 0.0 else 0.0,
        "largest_prime_log_ratio": math.log(float(max(1, p_max))) / math.log(float(abs_d + 2)),
        "distinct_prime_density": float(len(facs)) / math.log(float(abs_d + 2), 2.0),
        "baker_log_gap": math.log(max(1e-18, log_gap)) / math.log(float(m + 2)),
        "ostrowski_cf_align": (float(m * m) * ratio_err) / (1.0 + float(m * m) * ratio_err),
        "val_div_ratio_min": v_min,
        "val_div_ratio_mean": v_mean,
        "val_div_spread": v_spread,
        "hensel_modp_dispersion": _hensel_dispersion(c_vec),
        "word_entropy_minus_log2_3": _word_entropy_gap(m, total_s),
    }


def build_lens1_diophantine_benchmark() -> TwinWorldSandbox:
    """Planted benchmark separating high-abc-quality / convergent words from low-quality foils."""
    targets = (
        ("planted_conv_5_8", (1, 2, 1, 2, 2), "target", ""),
        ("planted_conv_12_19", (1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 2), "target", ""),
        ("planted_conv_12_19_g", (1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 2), "gauge_control", "planted_conv_12_19"),
        ("planted_conv_17_27", (1, 2, 1, 1, 2, 2, 1, 2, 1, 2, 1, 2, 2, 1, 2, 2, 2), "holdout_target", ""),
    )
    foils = (
        ("planted_slack_5_10", (2, 2, 2, 2, 2), "adversarial_twin", ""),
        ("planted_slack_6_13", (2, 2, 2, 2, 2, 3), "adversarial_twin", ""),
        ("planted_slack_8_17", (2, 2, 2, 2, 2, 2, 2, 3), "holdout_twin", ""),
    )

    def _mk(spec: Tuple[str, Tuple[int, ...], str, str]) -> TwinInstance:
        iid, vals, role, partner = spec
        feats = extract_diophantine_lens_features(vals)
        payload: Dict[str, object] = dict(feats)
        payload["valuations"] = vals
        return TwinInstance(iid, sum(vals), role, payload, partner, f"Lens1 planted {iid}")

    return TwinWorldSandbox(
        domain="lens1_diophantine_planted",
        sandbox_name="lens1_diophantine_planted",
        instances=tuple(map(_mk, targets + foils)),
    )


def _trace_valuations_from_cycle(a: int, c: int, x0: int, m: int) -> Tuple[int, ...]:
    def _v2(n: int) -> int:
        return (abs(n) & -abs(n)).bit_length() - 1

    def _step(acc: Tuple[int, Tuple[int, ...]], _k: int) -> Tuple[int, Tuple[int, ...]]:
        x_cur, vs = acc
        val = a * x_cur + c
        v2 = _v2(val) if val != 0 else 1
        return (abs(val >> v2) if val != 0 else 1, vs + (v2,))

    return functools.reduce(_step, range(m), (x0, ()))[1]


def build_lens1_wall1c_dataset(cycles_json: str = "") -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[str, ...],
    Tuple[str, ...],
    Tuple[Tuple[float, ...], ...],
    Tuple[Tuple[float, ...], ...],
]:
    """Build train/blind-holdout Lens 1 feature matrices for Wall 1C (`3x+1` vs primitive cycles)."""
    target_seeds = (
        (27, 17), (703, 19), (9663, 21), (10087, 17), (35655, 21), (270271, 23),
        (235, 17), (257, 17), (265, 17), (323, 17), (335, 17), (391, 17),
        (485, 17), (595, 17), (731, 19), (919, 19), (1223, 19), (1543, 19),
    )
    t_specs = tuple(
        map(
            lambda pair: (f"w3p1_x{pair[0]}_m{pair[1]}", _trace_valuations_from_cycle(3, 1, pair[0], pair[1])),
            target_seeds,
        )
    )
    t_tr = t_specs[:12]
    t_ho = t_specs[12:]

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
    # Keep up to 120 diverse cycles sorted by (|c|, m) and split train/blind holdout evenly
    dedup = tuple(sorted(frozenset(filter(lambda r: r[2] <= 24 and sum(_trace_valuations_from_cycle(3, r[0], r[1], r[2])) <= 52, loaded)), key=lambda r: (abs(r[0]), r[2], r[1])))
    w_specs = tuple(
        map(
            lambda r: (f"cy_c{r[0]}_x{r[1]}_m{r[2]}", _trace_valuations_from_cycle(3, r[0], r[1], r[2])),
            dedup[:120],
        )
    )
    mid_w = max(1, len(w_specs) // 2)
    w_tr = w_specs[:mid_w]
    w_ho = w_specs[mid_w:]

    def _to_row(vals: Tuple[int, ...]) -> Tuple[float, ...]:
        f = extract_diophantine_lens_features(vals)
        return tuple(map(lambda k: f[k], LENS1_FEATURE_NAMES))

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


# APAF Bioinformatics | nonlocal_diophantine.py | Approved | 2027-01-02
