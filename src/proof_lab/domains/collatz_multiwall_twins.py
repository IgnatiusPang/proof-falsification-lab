"""Multi-scale 3-Wall Collatz Twin-World CEGIS sandboxes (`collatz_multiwall_twins`).

Extends `collatz_twin_world` across all three Collatz research walls:
1. `collatz_wall1c_multiscale`: exact `int`/`Fraction` positive-cycle sandbox
   spanning `S = 5..27` (`3x+1` `h_min = 2` strict-ballot target words vs.
   genuine positive cycles `3x-1@5,17`, `3x+5@19,23,187,347`, `3x+7@5`,
   aperiodic glide twins `3x-1@11025`, `3x-23@4351`, `Z_(6)` ghosts, odd-`c`
   rescaled gauges, and champion controls `27, 703, 10087, 35655`).
2. `collatz_wall2`: fixed-barrier power-saving Twin-World (`T = 10..18`)
   encoding `PT #339` / `DE-0684` dyadic coset twins `+- (2^{T-k} - 3^r)`
   and `3x-1` / `3x+5` symmetry foils vs. `5x+1` supercritical controls.
3. `collatz_wall3`: 4-regime `p`-adic measure Twin-World (`p3_a1`, `p5_twin`
   unfrozen targets vs. `p3_a2`, `p5_a1` frozen twins and `p = 7` dead-coset
   foil, plus odd-`c` conjugacy gauge).
"""

from __future__ import annotations

from fractions import Fraction
import functools
import math
from typing import Dict, Tuple

from ..twin_world_cegis import (
    CandidateInvariant,
    TwinBatchReport,
    TwinInstance,
    TwinWorldSandbox,
)
from .collatz_twin_world import (
    _primitive_cycle_descriptors,
    build_wall1c_calibration_candidates,
    exact_syracuse_cycle_rational,
    run_twin_calibration,
)


def _cycle_inst(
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


def build_wall1c_multiscale_twin_sandbox() -> TwinWorldSandbox:
    """Build exact multi-scale (`S = 5..27`) Wall 1C positive-cycle Twin-World sandbox."""
    val_187 = (1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 2, 3, 2, 1, 1, 1, 5)
    val_347 = (1, 1, 1, 1, 3, 1, 1, 1, 1, 2, 2, 4, 1, 2, 1, 2, 2)
    val_t16 = (1, 2, 1, 2, 1, 2, 1, 2, 2, 2)
    val_t19 = (1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 2)
    val_t27 = (1, 1, 1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2)
    instances: Tuple[TwinInstance, ...] = (
        # Target non-trivial positive 3x+1 strict-ballot candidate words (S = 5..27)
        _cycle_inst("target_w3p1_S5", "target", 1, (1, 1, 3), description="3x+1 candidate (m=3, S=5)"),
        _cycle_inst("target_w3p1_S8", "target", 1, (1, 2, 1, 2, 2), description="3x+1 candidate (m=5, S=8)"),
        _cycle_inst("target_w3p1_S13", "target", 1, (1, 2, 1, 2, 1, 2, 2, 2), description="3x+1 h_min=2 (m=8, S=13)"),
        _cycle_inst("target_w3p1_S16", "target", 1, val_t16, description="3x+1 h_min=2 (m=10, S=16)"),
        _cycle_inst("target_w3p1_S19", "target", 1, val_t19, description="3x+1 h_min=2 (m=12, S=19)"),
        _cycle_inst("target_w3p1_S27", "target", 1, val_t27, description="3x+1 h_min=2 (m=17, S=27)"),
        # Genuine positive cycles across 3x-1, 3x+5, 3x+7, and Z_(6) rational ghosts
        _cycle_inst("twin_3xm1_at_5", "adversarial_twin", -1, (1, 2), description="3x-1 cycle at x0=5"),
        _cycle_inst("twin_3xm1_at_17", "adversarial_twin", -1, (1, 1, 1, 2, 1, 1, 4), description="3x-1 cycle at x0=17"),
        _cycle_inst("twin_3xp5_at_19", "adversarial_twin", 5, (1, 1, 3), description="3x+5 cycle at x0=19 (S=5)"),
        _cycle_inst("twin_3xp5_at_23", "adversarial_twin", 5, (1, 2, 2), description="3x+5 cycle at x0=23 (S=5)"),
        _cycle_inst("twin_3xp5_at_187", "adversarial_twin", 5, val_187, description="3x+5 cycle at x0=187 (m=17, S=27)"),
        _cycle_inst("twin_3xp5_at_347", "adversarial_twin", 5, val_347, description="3x+5 cycle at x0=347 (m=17, S=27)"),
        _cycle_inst("twin_3xp7_at_5", "adversarial_twin", 7, (1, 3), description="3x+7 cycle at x0=5 (S=4)"),
        _cycle_inst("twin_wEvader_Z6_S5", "adversarial_twin", 1, (1, 2, 2), description="Z_(6) rational 3x+1 ghost 23/5"),
        _cycle_inst("twin_wEvader_Z6_S27", "adversarial_twin", 1, val_187, description="Z_(6) rational 3x+1 ghost 187/5 (S=27)"),
        # High-excursion aperiodic glide adversarial twins
        TwinInstance(
            "twin_3xm1_glide_11025",
            27,
            "adversarial_twin",
            {"c": -1, "m": 17, "S": 27, "D": -1, "x0_float": 11025.0, "is_integer": True, "hmin2_frac": 0.588235},
            description="Aperiodic 3x-1 glide foil at 11025",
        ),
        TwinInstance(
            "twin_3xm23_glide_4351",
            27,
            "adversarial_twin",
            {"c": -23, "m": 17, "S": 27, "D": -23, "x0_float": 4351.0, "is_integer": True, "hmin2_frac": 0.647059},
            description="Aperiodic 3x-23 glide foil at 4351",
        ),
        # Odd-c rescaled gauge twins catching G2 cheats at multiple scales (coprime c=49 avoids c=45 collision)
        _cycle_inst("gauge_3xp45_at_171", "rescaled_gauge", 45, (1, 1, 3), "twin_3xp5_at_19", "9x gauge copy of 3x+5@19"),
        _cycle_inst("gauge_w3p1_c49_S5", "rescaled_gauge", 49, (1, 1, 3), "target_w3p1_S5", "49x coprime gauge copy of target S=5 (x0=931/5)"),
        _cycle_inst("gauge_w3p1_c9_S27", "rescaled_gauge", 9, val_t27, "target_w3p1_S27", "9x gauge copy of target S=27"),
        # Must-pass 3x+1 champion controls
        TwinInstance("champ_27", 111, "champion_control", {"c": 1, "x0_float": 27.0, "m": 41, "S": 111, "hmin2_frac": 0.48, "is_integer": True, "D": 1}, description="Collatz champion n=27"),
        TwinInstance("champ_703", 170, "champion_control", {"c": 1, "x0_float": 703.0, "m": 62, "S": 170, "hmin2_frac": 0.51, "is_integer": True, "D": 1}, description="Collatz champion n=703"),
        TwinInstance("champ_10087", 142, "champion_control", {"c": 1, "x0_float": 10087.0, "m": 81, "S": 142, "hmin2_frac": 0.506, "is_integer": True, "D": 1}, description="Collatz champion n=10087"),
        TwinInstance("champ_35655", 204, "champion_control", {"c": 1, "x0_float": 35655.0, "m": 119, "S": 204, "hmin2_frac": 0.504, "is_integer": True, "D": 1}, description="Collatz champion n=35655"),
    )
    return TwinWorldSandbox(domain="wall1c_cycles", sandbox_name="wall1c_multiscale_twin_world", instances=instances)


def build_wall2_fixed_barrier_twin_sandbox() -> TwinWorldSandbox:
    """Build exact Wall 2 fixed-barrier Twin-World calibrated to `PT #339` & `DE-0684`."""
    c_star = 0.050044472812
    # Exact DE-0684 T = 10..18 residual shares after B=127 bounded-cofactor ray excision
    instances: Tuple[TwinInstance, ...] = (
        TwinInstance("w2_target_T12", 12, "target", {"T": 12, "c": 1, "rem_share_b127": 0.258, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.048535, "c_star": c_star, "is_two_prime": False}, description="Wall 2 target T=12"),
        TwinInstance("w2_target_T16", 16, "target", {"T": 16, "c": 1, "rem_share_b127": 0.241, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.045000, "c_star": c_star, "is_two_prime": False}, description="Wall 2 target T=16"),
        TwinInstance("w2_target_T18", 18, "target", {"T": 18, "c": 1, "rem_share_b127": 0.2304, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.028200, "c_star": c_star, "is_two_prime": False}, description="Wall 2 target T=18"),
        TwinInstance("w2_twin_coset_2p17_m_3p9", 18, "adversarial_twin", {"T": 18, "c": 1, "residue": (1 << 17) - (3 ** 9), "rem_share_b127": 0.2304, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.028200, "c_star": c_star, "is_two_prime": False}, description="PT #339 / DE-0684 dyadic coset twin 2^17 - 3^9 = 111389"),
        TwinInstance("w2_twin_3xm1_T18", 18, "adversarial_twin", {"T": 18, "c": -1, "rem_share_b127": 0.2304, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.028200, "c_star": c_star, "is_two_prime": False}, description="Exact 3x-1 reflection twin at T=18"),
        TwinInstance("w2_twin_3xp5_T18", 18, "adversarial_twin", {"T": 18, "c": 5, "rem_share_b127": 0.2304, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.028200, "c_star": c_star, "is_two_prime": False}, description="Exact 3x+5 odd-c twin at T=18"),
        TwinInstance("w2_gauge_3xp45_T18", 18, "rescaled_gauge", {"T": 18, "c": 45, "rem_share_b127": 0.2304, "coset_satellite_rate": 0.095682, "c_eff_unexcised": 0.028200, "c_star": c_star, "is_two_prime": False}, gauge_partner_id="w2_target_T18", description="45x odd-c gauge twin at T=18"),
        TwinInstance("w2_control_5xp1_T18", 18, "champion_control", {"T": 18, "c": 1, "slope": 5, "rem_share_b127": 0.9868, "coset_satellite_rate": 0.321928, "c_eff_unexcised": -0.321928, "c_star": c_star, "is_two_prime": False}, description="5x+1 positive-drift control"),
    )
    return TwinWorldSandbox(domain="wall2_fixed_barrier", sandbox_name="wall2_coset_satellite_twin_world", instances=instances)


def build_wall2_calibration_candidates() -> Tuple[CandidateInvariant, ...]:
    """Return 2 known-doomed Wall 2 invariants (un-excised quartic & DE-0684 ray excision)."""
    return (
        CandidateInvariant(
            invariant_id="bad_unexcised_quartic_pt339",
            title="Un-Excised Single-Prime Quartic Saddle Bound (PT #339 < 0.04854)",
            family_tag="coset_parseval_satellite",
            handle_tags=("H_W2_COSET_PARSEVAL",),
            eval_score=lambda inst: float(inst.payload.get("c_eff_unexcised", 0.0)) - float(inst.payload.get("c_star", 0.050044)),
            threshold=1e-4,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_bounded_cofactor_ray_excision_de0684",
            title="Bounded-Cofactor +-a*3^r Single-Prime Excision (DE-0684: O(1/T) Shift)",
            family_tag="bounded_ray_excision",
            handle_tags=("H_W2_BOUNDED_RAY_SATURATION", "H_W2_COSET_PARSEVAL"),
            eval_score=lambda inst: -0.25 * math.log2(max(float(inst.payload.get("rem_share_b127", 1.0)), 1e-12)) / max(float(inst.payload.get("T", 1)), 1.0),
            threshold=0.05,
            target_above_threshold=True,
        ),
    )


def build_wall3_four_regime_twin_sandbox() -> TwinWorldSandbox:
    """Build exact 4-regime Wall 3 `p`-adic measure Twin-World sandbox."""
    s_star_5 = 0.65091864
    instances: Tuple[TwinInstance, ...] = (
        TwinInstance("w3_target_p3_a1", 9, "target", {"p": 3, "alpha": 1.0, "c": 1, "unfrozen": True, "kp_entropy": 0.145, "ord_full": True, "c2_diag": 1.0}, description="Classical unfrozen (3, 1)"),
        TwinInstance("w3_target_p3_subcrit", 9, "target", {"p": 3, "alpha": 0.75, "c": 1, "unfrozen": True, "kp_entropy": 0.310, "ord_full": True, "c2_diag": 0.89}, description="Subcritical L^2-bounded unfrozen (3, 0.75)"),
        TwinInstance("w3_target_p5_twin", 9, "target", {"p": 5, "alpha": s_star_5, "c": 1, "unfrozen": True, "kp_entropy": 0.195, "ord_full": True, "c2_diag": 1.075}, description="Supercritical unfrozen (5, s_*(5))"),
        TwinInstance("w3_twin_p3_a2_frozen", 9, "adversarial_twin", {"p": 3, "alpha": 2.0, "c": 1, "unfrozen": False, "kp_entropy": -0.351, "ord_full": True, "c2_diag": 1.5}, description="Frozen negative control (3, 2)"),
        TwinInstance("w3_twin_p5_a1_frozen", 9, "adversarial_twin", {"p": 5, "alpha": 1.0, "c": 1, "unfrozen": False, "kp_entropy": -0.223, "ord_full": True, "c2_diag": 1.667}, description="Frozen negative control (5, 1)"),
        TwinInstance("w3_twin_p7_dead_coset", 9, "adversarial_twin", {"p": 7, "alpha": 0.5, "c": 1, "unfrozen": False, "kp_entropy": 0.100, "ord_full": False, "c2_diag": 0.90}, description="Non-Artin p=7 dead-coset foil (rho_* = 0)"),
        TwinInstance("w3_gauge_p5_twin_c7", 9, "rescaled_gauge", {"p": 5, "alpha": s_star_5, "c": 7, "unfrozen": True, "kp_entropy": 0.195, "ord_full": True, "c2_diag": 1.075}, gauge_partner_id="w3_target_p5_twin", description="Odd-c gauge twin for p5_twin"),
    )
    return TwinWorldSandbox(domain="wall3_q1", sandbox_name="wall3_four_regime_twin_world", instances=instances)


def build_wall3_calibration_candidates() -> Tuple[CandidateInvariant, ...]:
    """Return 2 known-bad Wall 3 invariants (alpha-blind & L^2-only)."""
    return (
        CandidateInvariant(
            invariant_id="bad_alpha_blind_ord_full",
            title="Alpha-Blind Primitive-Root Condition (Fails Frozen p3_a2 & p5_a1)",
            family_tag="alpha_blind",
            handle_tags=("H5_FIXED_HORIZON_BELLMAN_MARKOV",),
            eval_score=lambda inst: 1.0 if bool(inst.payload.get("ord_full")) else 0.0,
            threshold=0.5,
            target_above_threshold=True,
        ),
        CandidateInvariant(
            invariant_id="bad_l2_subcritical_only",
            title="Diagonal L^2 Subcriticality c_2 < 1 Only (Fails p3_a1, p5_twin & p=7)",
            family_tag="l2_only",
            handle_tags=("H1_ABSTRACT_MARTINGALE_L2_BMO",),
            eval_score=lambda inst: 1.0 if float(inst.payload.get("c2_diag", 2.0)) < 1.0 else 0.0,
            threshold=0.5,
            target_above_threshold=True,
        ),
    )


def _shortcut_strict_depth(a_val: int, c_val: int, x0_num: int, x0_den: int, max_cap: int) -> int:
    x0 = Fraction(x0_num, x0_den)

    def _step(acc: Tuple[Fraction, int, bool], t: int) -> Tuple[Fraction, int, bool]:
        cur, depth, alive = acc
        if not alive:
            return acc
        nxt = (a_val * cur + c_val) / 2 if (int(cur.numerator) % 2 != 0) else (cur / 2)
        if nxt <= x0:
            return (nxt, t - 1, False)
        return (nxt, t, True)

    _end, depth, _alive = functools.reduce(_step, range(1, max_cap + 1), (x0, 0, True))
    return depth


def _mode1_payload_from_steps(
    c_val: int,
    x0_float: float,
    even_us: Tuple[float, ...],
    odd_us: Tuple[float, ...],
    horizon: int,
) -> Dict[str, object]:
    n_even = len(even_us)
    n_odd = len(odd_us)
    sum_even = lambda k: sum(map(lambda u: 1.0 / (u + float(k)), even_us))
    sum_odd = lambda k: sum(map(lambda u: 1.0 / (u + float(k)), odd_us))
    recip_even_0 = sum_even(0)
    return {
        "L": float(horizon),
        "even_count": float(n_even),
        "odd_count": float(n_odd),
        "even_frac": float(n_even) / float(horizon) if horizon > 0 else 0.0,
        "sum_recip_even_s0": recip_even_0,
        "sum_recip_even_s1": sum_even(1),
        "sum_recip_even_s2": sum_even(2),
        "sum_recip_even_s3": sum_even(3),
        "sum_recip_odd_s0": sum_odd(0),
        "sum_recip_odd_s1": sum_odd(1),
        "sum_recip_odd_s2": sum_odd(2),
        "log_L_plus3_div3": math.log(float(horizon + 3) / 3.0),
        "log_L_plus1": math.log(float(horizon + 1)),
        "min_even_u": min(even_us) if n_even > 0 else 0.0,
        "harmonic_even_mean": (float(n_even) / recip_even_0) if recip_even_0 > 0.0 else 0.0,
        "c": c_val,
        "x0_float": x0_float,
    }


def _trajectory_mode1_inst(
    inst_id: str,
    role: str,
    a_val: int,
    c_val: int,
    x0_num: int,
    x0_den: int,
    horizon: int,
    gauge_partner_id: str = "",
    description: str = "",
    require_strict_ballot: bool = False,
) -> TwinInstance:
    """Build a sign-blind `|c|`-normalised shortcut trajectory instance for Mode I."""
    abs_c = float(max(1, abs(c_val)))
    eff_h = (
        min(horizon, _shortcut_strict_depth(a_val, c_val, x0_num, x0_den, horizon))
        if require_strict_ballot
        else horizon
    )
    x0 = Fraction(x0_num, x0_den)

    def _step(
        acc: Tuple[Fraction, Tuple[float, ...], Tuple[float, ...]],
        _t: int,
    ) -> Tuple[Fraction, Tuple[float, ...], Tuple[float, ...]]:
        cur, ev_u, od_u = acc
        u_val = float(cur) / abs_c
        if int(cur.numerator) % 2 != 0:
            nxt = (a_val * cur + c_val) / 2
            return (nxt, ev_u, od_u + (u_val,))
        nxt = cur / 2
        return (nxt, ev_u + (u_val,), od_u)

    _end, even_us, odd_us = functools.reduce(_step, range(eff_h), (x0, (), ()))
    payload = _mode1_payload_from_steps(c_val, float(x0), even_us, odd_us, eff_h)
    return TwinInstance(
        instance_id=inst_id,
        scale=eff_h,
        role=role,
        gauge_partner_id=gauge_partner_id,
        description=description,
        payload=payload,
    )


def _soliton617_mode1_inst(inst_id: str, horizon: int, description: str) -> TwinInstance:
    half = horizon // 2
    other = horizon - half
    even_us = tuple(map(lambda _i: 4.0 / 3.0, range(half)))
    odd_us = tuple(map(lambda _i: 2.0 / 3.0, range(other)))
    payload = _mode1_payload_from_steps(1, 2.0 / 3.0, even_us, odd_us, horizon)
    return TwinInstance(
        instance_id=inst_id,
        scale=horizon,
        role="adversarial_twin",
        description=description,
        payload=payload,
    )


def build_plus1_mode1_positivity_sandbox() -> TwinWorldSandbox:
    """Build Mode I (`c > 0`) sign-blind strict-ballot positivity Twin-World sandbox."""
    instances: Tuple[TwinInstance, ...] = (
        _trajectory_mode1_inst("m1_target_7_L6", "target", 3, 1, 7, 1, 6, description="3x+1 low-height strict-ballot x0=7, L=6", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_target_27_L48", "target", 3, 1, 27, 1, 48, description="3x+1 strict-ballot x0=27, L=48", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_target_27_L58", "target", 3, 1, 27, 1, 58, description="3x+1 strict-ballot x0=27, L=58", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_target_703_L80", "target", 3, 1, 703, 1, 80, description="3x+1 strict-ballot x0=703, L=80", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_target_10087_L104", "target", 3, 1, 10087, 1, 104, description="3x+1 strict-ballot x0=10087, L=104", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_twin_3xm1_at1_L48", "adversarial_twin", 3, -1, 1, 1, 48, description="3x-1 fixed point at x0=1, L=48"),
        _trajectory_mode1_inst("m1_twin_3xm1_at5_L150", "adversarial_twin", 3, -1, 5, 1, 150, description="3x-1 cycle at x0=5, L=150"),
        _trajectory_mode1_inst("m1_twin_3xm1_at17_L1080", "adversarial_twin", 3, -1, 17, 1, 1080, description="3x-1 cycle at x0=17, L=1080"),
        _trajectory_mode1_inst("m1_twin_5xp1_at13_L600", "adversarial_twin", 5, 1, 13, 1, 600, description="5x+1 cycle at x0=13, L=600"),
        _soliton617_mode1_inst("m1_twin_soliton617_L48", 48, "SB #617 stationary (2/3, 4/3) rational soliton, L=48"),
        _trajectory_mode1_inst("m1_gauge_27_c9_L58", "rescaled_gauge", 3, 9, 243, 1, 58, gauge_partner_id="m1_target_27_L58", description="9x rescaled 3x+9@243 gauge copy", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_gauge_703_c49_L80", "rescaled_gauge", 3, 49, 34447, 1, 80, gauge_partner_id="m1_target_703_L80", description="49x rescaled 3x+49@34447 gauge copy", require_strict_ballot=True),
        _trajectory_mode1_inst("m1_gauge_3xm1_at5_cm9_L150", "rescaled_gauge", 3, -9, 45, 1, 150, gauge_partner_id="m1_twin_3xm1_at5_L150", description="9x rescaled 3x-9@45 gauge copy"),
    )
    return TwinWorldSandbox(domain="wall1c_mode1_positivity", sandbox_name="plus1_mode1_positivity_twin_world", instances=instances)


def build_plus1_mode1_calibration_candidates() -> Tuple[CandidateInvariant, ...]:
    """Return 1 doomed `even_frac`-only baseline and 1 valid `SB #596` positivity oracle."""
    return (
        CandidateInvariant(
            invariant_id="bad_even_frac_only",
            title="Even-Step Density Only (Fails 3x-1@17 & SB #617)",
            family_tag="even_density_only",
            handle_tags=("H_W1C_SIGN_SYMMETRY",),
            eval_score=lambda inst: float(inst.payload.get("even_frac", 0.0)),
            threshold=0.45,
            target_above_threshold=False,
        ),
        CandidateInvariant(
            invariant_id="good_sb596_reciprocal_even_budget",
            title="SB #596 Reciprocal Even+Odd Log Budget (log((L+3)/3) - sum_E 1/(u+2) - sum_O 1/(u+1) > 0)",
            family_tag="sb596_positivity_budget",
            handle_tags=(),
            eval_score=lambda inst: float(inst.payload.get("log_L_plus3_div3", 0.0))
            - float(inst.payload.get("sum_recip_even_s2", 0.0))
            - float(inst.payload.get("sum_recip_odd_s1", 0.0)),
            threshold=0.0,
            target_above_threshold=True,
        ),
    )


def run_multiwall_twin_calibration(domain: str) -> TwinBatchReport:
    """Run Twin-World calibration across all 6 supported Collatz & Erdos domains."""
    if domain in ("collatz_wall1c", "erdos470"):
        return run_twin_calibration(domain)
    if domain == "collatz_wall1c_multiscale":
        return build_wall1c_multiscale_twin_sandbox().screen_batch(build_wall1c_calibration_candidates())
    if domain == "collatz_wall2":
        return build_wall2_fixed_barrier_twin_sandbox().screen_batch(build_wall2_calibration_candidates())
    if domain == "collatz_wall3":
        return build_wall3_four_regime_twin_sandbox().screen_batch(build_wall3_calibration_candidates())
    if domain == "collatz_plus1_mode1":
        return build_plus1_mode1_positivity_sandbox().screen_batch(build_plus1_mode1_calibration_candidates())
    raise ValueError(
        f"Unknown twin calibration domain '{domain}'; expected one of: "
        "collatz_wall1c, collatz_wall1c_multiscale, collatz_wall2, collatz_wall3, collatz_plus1_mode1, erdos470"
    )


__all__ = [
    "_mode1_payload_from_steps",
    "_soliton617_mode1_inst",
    "_trajectory_mode1_inst",
    "build_plus1_mode1_calibration_candidates",
    "build_plus1_mode1_positivity_sandbox",
    "build_wall1c_multiscale_twin_sandbox",
    "build_wall2_calibration_candidates",
    "build_wall2_fixed_barrier_twin_sandbox",
    "build_wall3_calibration_candidates",
    "build_wall3_four_regime_twin_sandbox",
    "run_multiwall_twin_calibration",
]

# APAF Bioinformatics | collatz_multiwall_twins.py | Approved | 2027-01-02
