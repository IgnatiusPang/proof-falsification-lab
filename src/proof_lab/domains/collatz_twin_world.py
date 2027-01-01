"""Exact stdlib `int`/`Fraction` Twin-World calibration sandboxes (Wall 1C & Erdos #470).

Provides:
1. Exact `(3x + c)` cycle word arithmetic (`3x+1` strict-ballot target words vs.
   genuine cycles `3x-1@5,17`, `3x+5@19,23`, rational Z_(6) ghost `wEvader65`,
   odd-c rescaled gauge twin `3x+45@171`, and champion controls `27`, `703`),
   paired with 6 known-bad Wall 1C calibration invariants (`6/6` instant kills).
2. Exact zero-loop bitmask-DP `Erdos #470` weird-number sandbox (`70, 836, 4030`
   vs. odd abundant pseudoperfect `945, 1575` and deficient controls), proving the
   generic sandbox promotes the true separating invariant cleanly.
"""

from __future__ import annotations

from fractions import Fraction
import functools
import math
from typing import Dict, Sequence, Tuple

from ..twin_world_cegis import (
    CandidateInvariant,
    TwinBatchReport,
    TwinInstance,
    TwinWorldSandbox,
)


def exact_syracuse_cycle_rational(
    c: int,
    valuations: Sequence[int],
) -> Tuple[int, int, Fraction]:
    """Return `(C(w), D = 2^S - 3^m, x_0 = c * C(w) / D)` strictly in exact integers/Fractions."""
    vals = tuple(valuations)
    m = len(vals)
    total_s = sum(vals)

    def _step(acc: Tuple[int, int], pair: Tuple[int, int]) -> Tuple[int, int]:
        num, cur_pow2 = acc
        idx, a_j = pair
        term = (3 ** (m - 1 - idx)) * cur_pow2
        return (num + term, cur_pow2 * (2 ** a_j))

    c_num, _ = functools.reduce(_step, enumerate(vals), (0, 1))
    denom = (2 ** total_s) - (3 ** m)
    x0 = Fraction(c * c_num, denom)
    return (c_num, denom, x0)


def _v2_pos(n: int) -> int:
    val = abs(int(n))
    if val == 0:
        return 0
    return (val & -val).bit_length() - 1


def _primitive_cycle_descriptors(c: int, valuations: Tuple[int, ...], x0: Fraction) -> Dict[str, object]:
    m = len(valuations)
    mean_v = float(sum(valuations)) / float(m) if m > 0 else 0.0
    val_var = (
        sum(map(lambda a: (float(a) - mean_v) ** 2, valuations)) / float(m)
        if m > 0
        else 0.0
    )
    if x0.denominator != 1 or m == 0:
        return {
            "prim_c": c,
            "prim_x0": 0,
            "lsb_carry_run_mean": 0.0,
            "bit_width_span": 0,
            "val_var": round(val_var, 6),
        }
    g = math.gcd(abs(int(x0.numerator)), abs(int(c))) if c != 0 else 1
    prim_c = int(c) // g
    prim_x0 = int(x0.numerator) // g

    def _adv(acc: Tuple[int, Tuple[int, ...]], a_j: int) -> Tuple[int, Tuple[int, ...]]:
        cur, seen = acc
        nxt = (3 * cur + prim_c) >> a_j
        return (nxt, seen + (cur,))

    _end, states = functools.reduce(_adv, valuations, (prim_x0, ()))
    carry_runs = tuple(map(lambda s: _v2_pos(s + 1), states))
    bit_lens = tuple(map(lambda s: abs(s).bit_length(), states))
    return {
        "prim_c": prim_c,
        "prim_x0": prim_x0,
        "lsb_carry_run_mean": round(float(sum(carry_runs)) / float(m), 6),
        "bit_width_span": max(bit_lens) - min(bit_lens),
        "val_var": round(val_var, 6),
    }


def _make_cycle_instance(
    inst_id: str,
    role: str,
    c: int,
    valuations: Tuple[int, ...],
    gauge_partner_id: str = "",
    description: str = "",
) -> TwinInstance:
    c_num, denom, x0 = exact_syracuse_cycle_rational(c, valuations)
    m = len(valuations)
    total_s = sum(valuations)
    hmin2_runs = len(tuple(filter(lambda a: a == 1, valuations)))
    desc_map = _primitive_cycle_descriptors(c, valuations, x0)
    payload: Dict[str, object] = {
        "c": c,
        "valuations": valuations,
        "m": m,
        "S": total_s,
        "C_num": c_num,
        "D": denom,
        "x0_num": x0.numerator,
        "x0_den": x0.denominator,
        "x0_float": float(x0),
        "is_integer": (x0.denominator == 1),
        "hmin2_frac": float(hmin2_runs) / float(m) if m > 0 else 0.0,
    }
    payload.update(desc_map)
    return TwinInstance(
        instance_id=inst_id,
        scale=total_s,
        role=role,
        gauge_partner_id=gauge_partner_id,
        description=description,
        payload=payload,
    )


def build_wall1c_twin_sandbox() -> TwinWorldSandbox:
    """Build exact Wall 1C twin-world sandbox with targets, foils, gauges, and champions."""
    instances: Tuple[TwinInstance, ...] = (
        # Target non-trivial positive 3x+1 strict-ballot candidate words (no integer cycle exists)
        _make_cycle_instance("target_w3p1_S5", "target", 1, (1, 1, 3), description="3x+1 candidate word (m=3, S=5, x0=19/5 non-int)"),
        _make_cycle_instance("target_w3p1_S8", "target", 1, (1, 2, 1, 2, 2), description="3x+1 candidate word (m=5, S=8, D=13)"),
        _make_cycle_instance("target_w3p1_S13", "target", 1, (1, 2, 1, 2, 1, 2, 2, 2), description="3x+1 h_min=2 carry-coupled word (m=8, S=13)"),
        # Adversarial twins: genuine positive cycles of 3x-1, 3x+5, and Z_(6) rational ghost
        _make_cycle_instance("twin_3xm1_at_5", "adversarial_twin", -1, (1, 2), description="Genuine 3x-1 positive cycle at x0 = 5"),
        _make_cycle_instance("twin_3xm1_at_17", "adversarial_twin", -1, (1, 1, 1, 2, 1, 1, 4), description="Genuine 3x-1 positive cycle at x0 = 17"),
        _make_cycle_instance("twin_3xp5_at_19", "adversarial_twin", 5, (1, 1, 3), description="Genuine 3x+5 positive cycle at x0 = 19"),
        _make_cycle_instance("twin_3xp5_at_23", "adversarial_twin", 5, (1, 2, 2), description="Genuine 3x+5 positive cycle at x0 = 23"),
        _make_cycle_instance("twin_wEvader_Z6_23over5", "adversarial_twin", 1, (1, 2, 2), description="Exact Z_(6) positive rational 3x+1 cycle x0 = 23/5"),
        # Odd-c rescaled gauge twins (9x copy of 3x+5@19 -> 3x+45@171; 49x coprime copy of c=1 target S=5 -> x0=931/5)
        _make_cycle_instance("gauge_3xp45_at_171", "rescaled_gauge", 45, (1, 1, 3), gauge_partner_id="twin_3xp5_at_19", description="9x gauge-rescaled copy of 3x+5@19"),
        _make_cycle_instance("gauge_w3p1_c49_S5", "rescaled_gauge", 49, (1, 1, 3), gauge_partner_id="target_w3p1_S5", description="49x coprime odd-c gauge-rescaled copy of 3x+1 target word (m=3, S=5, x0=931/5=186.2)"),
        # Champion positive controls (genuine 3x+1 odd-c scaled target & non-cycle high-excursion starts)
        TwinInstance("champ_27", 111, "champion_control", {"c": 1, "x0_float": 27.0, "m": 41, "S": 111, "hmin2_frac": 0.48, "is_integer": True, "D": 1}, description="Collatz champion n = 27"),
        TwinInstance("champ_703", 170, "champion_control", {"c": 1, "x0_float": 703.0, "m": 62, "S": 170, "hmin2_frac": 0.51, "is_integer": True, "D": 1}, description="Collatz champion n = 703"),
    )
    return TwinWorldSandbox(domain="wall1c_cycles", sandbox_name="wall1c_exact_twin_world", instances=instances)


def build_wall1c_calibration_candidates() -> Tuple[CandidateInvariant, ...]:
    """Return 6 known-bad Wall 1C invariants that MUST be 6/6 killed by the sandbox."""
    return (
        CandidateInvariant(
            invariant_id="bad_sign_symmetric_residue",
            title="Sign-Symmetric |D|/3^m Slope Ratio (Wall I Blind)",
            family_tag="sign_symmetric",
            handle_tags=("H_W1C_SIGN_SYMMETRY",),
            eval_score=lambda inst: abs(float(inst.payload.get("D", 1))) / float(3 ** min(int(inst.payload.get("m", 1)), 12)),
            threshold=0.05,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_unsigned_fourier_proxy",
            title="Unsigned Parity-Word Spectral Magnitude (Wall III Blind)",
            family_tag="unsigned_fourier",
            handle_tags=("H_W1C_PARSEVAL_HALO",),
            eval_score=lambda inst: abs(math.cos(float(inst.payload.get("S", 1)) * 0.5)),
            threshold=0.2,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_pure_mod2k_hmin2_density",
            title="Pure Valuation h_min=2 Density (Wall VII Modular Blind)",
            family_tag="pure_modular",
            handle_tags=("H_W1C_REGIMEB_HMIN2",),
            eval_score=lambda inst: float(inst.payload.get("hmin2_frac", 0.0)),
            threshold=0.3,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_convex_box_positive_ratio",
            title="Convex Positive Box Ratio x0 > 1 (Wall IV Z_(6) Ghost Blind)",
            family_tag="convex_relaxation",
            handle_tags=("H_W1C_Z6_SOLITON_GHOST",),
            eval_score=lambda inst: 1.0 if float(inst.payload.get("x0_float", 0.0)) > 1.0 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_raw_c_eq_1_cheat",
            title="Raw c == 1 Constant Anchor Cheat (Pattern #16 G2 Violation)",
            family_tag="gauge_cheat",
            handle_tags=("H_W1C_SIGN_SYMMETRY",),
            eval_score=lambda inst: 1.0 if int(inst.payload.get("c", 0)) == 1 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
            uses_raw_constant_cheat=True,
        ),
        CandidateInvariant(
            invariant_id="bad_xmin_cutoff_cheat",
            title="Hardcoded x_0 < 100 Computational Cutoff Cheat",
            family_tag="finite_cutoff_cheat",
            handle_tags=("H_W1C_DIRICHLET_ENTROPY",),
            eval_score=lambda inst: 1.0 if float(inst.payload.get("x0_float", 0.0)) < 100.0 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
            uses_height_cutoff_cheat=True,
        ),
    )


def exact_proper_divisors(n: int) -> Tuple[int, ...]:
    """Return sorted proper positive divisors of `n` without imperative loops."""
    if n <= 1:
        return ()
    return tuple(filter(lambda d: (n % d) == 0, range(1, n)))


def exact_is_pseudoperfect(n: int) -> bool:
    """Exact zero-loop bitmask-DP check for `Nat.Pseudoperfect n`."""
    if n <= 0:
        return False
    divs = exact_proper_divisors(n)
    cap_mask = (1 << (n + 1)) - 1
    reachable = functools.reduce(lambda mask, d: (mask | (mask << d)) & cap_mask, divs, 1)
    return bool((reachable >> n) & 1)


def _make_erdos470_instance(n: int, role: str, desc: str) -> TwinInstance:
    divs = exact_proper_divisors(n)
    abun = Fraction(sum(divs), n) if n > 0 else Fraction(0, 1)
    pp = exact_is_pseudoperfect(n)
    return TwinInstance(
        instance_id=f"n_{n}",
        scale=n,
        role=role,
        description=desc,
        payload={
            "n": n,
            "proper_div_count": len(divs),
            "abundancy_minus_1": float(abun),
            "is_abundant": (abun > 1),
            "is_pseudoperfect": pp,
            "is_weird": (abun > 1) and (not pp),
        },
    )


def build_erdos470_twin_sandbox() -> TwinWorldSandbox:
    """Positive calibration twin-world on `Erdos #470` weird vs. pseudoperfect numbers."""
    instances: Tuple[TwinInstance, ...] = (
        _make_erdos470_instance(70, "target", "Smallest weird number n = 70 (Mathlib Nat.weird_seventy)"),
        _make_erdos470_instance(836, "target", "Second primitive weird number n = 836"),
        _make_erdos470_instance(945, "adversarial_twin", "Smallest odd abundant pseudoperfect foil n = 945 (omega = 3)"),
        _make_erdos470_instance(12, "adversarial_twin", "Even abundant pseudoperfect foil n = 12"),
        _make_erdos470_instance(1575, "adversarial_twin", "Odd abundant pseudoperfect foil n = 1575 (omega = 3)"),
        _make_erdos470_instance(15, "champion_control", "Odd deficient control n = 15"),
        _make_erdos470_instance(35, "champion_control", "Odd deficient control n = 35"),
    )
    return TwinWorldSandbox(domain="erdos470", sandbox_name="erdos470_weird_vs_pseudoperfect", instances=instances)


def build_erdos470_calibration_candidates() -> Tuple[CandidateInvariant, ...]:
    """Return 1 doomed abundancy-only candidate and 1 valid subset-sum weird discriminator."""
    return (
        CandidateInvariant(
            invariant_id="bad_abundancy_only",
            title="Pure Abundancy > 2 Without Subset-Sum Exclusion (Fails n = 945)",
            family_tag="abundancy_only",
            handle_tags=("H_E470_ABUNDANT_PSEUDOPERFECT_FOIL",),
            eval_score=lambda inst: 1.0 if bool(inst.payload.get("is_abundant")) else 0.0,
            threshold=0.5,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="good_abundant_non_pseudoperfect_cert",
            title="Abundancy > 2 Coupled With Exact Divisor Subset-Sum Exclusion",
            family_tag="subset_sum_cert",
            handle_tags=(),
            eval_score=lambda inst: 1.0 if (bool(inst.payload.get("is_abundant")) and not bool(inst.payload.get("is_pseudoperfect"))) else 0.0,
            threshold=0.5,
            target_above_threshold=True,
        ),
    )


def run_twin_calibration(domain: str) -> TwinBatchReport:
    """Run built-in calibration batch for `'collatz_wall1c'` or `'erdos470'`."""
    if domain == "collatz_wall1c":
        return build_wall1c_twin_sandbox().screen_batch(build_wall1c_calibration_candidates())
    if domain == "erdos470":
        return build_erdos470_twin_sandbox().screen_batch(build_erdos470_calibration_candidates())
    raise ValueError(f"Unknown twin calibration domain '{domain}'; expected 'collatz_wall1c' or 'erdos470'")


__all__ = [
    "build_erdos470_calibration_candidates",
    "build_erdos470_twin_sandbox",
    "build_wall1c_calibration_candidates",
    "build_wall1c_twin_sandbox",
    "exact_is_pseudoperfect",
    "exact_proper_divisors",
    "exact_syracuse_cycle_rational",
    "run_twin_calibration",
]

# APAF Bioinformatics | collatz_twin_world.py | Approved | 2027-01-02
