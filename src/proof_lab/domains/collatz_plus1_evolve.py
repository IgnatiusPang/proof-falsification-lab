"""Collatz `+1`-asymmetric co-evolutionary CEGIS profiles (`collatz_plus1_evolve`).

Provides two zero-LLM-quota profiles built on `proof_lab.cegis_evolve`:
1. `run_mode1_positivity_coevolution`: blind discovery of `c > 0` strict-ballot
   positivity invariants (`SB #596` recovery benchmark) challenged by an unseen
   Player-2 bank of deeper `3x-1`, `3x-7`, `5x+1`, `#617` rational mixtures, and
   `3x+1`/`3x+5` champion controls.
2. `run_baby_b_asymmetric_majorant_coevolution`: exact mod-`2^B` tilted residue
   DP (`B in (8, 10, 12)` train, `B = 14` holdout) evolving certified exact
   rational non-negative window majorants `P_B(r) >= 1_{W_{B,k}}(r)`.
"""

from __future__ import annotations

from fractions import Fraction
import functools
import math
import random
from typing import Dict, Tuple

from ..cegis_evolve import CegisEvolutionReport, DEFAULT_FORBIDDEN_FEATURES, run_coevolutionary_cegis
from ..twin_world_cegis import CandidateInvariant, TwinInstance
from .collatz_multiwall_twins import (
    _mode1_payload_from_steps,
    _soliton617_mode1_inst,
    _trajectory_mode1_inst,
    build_plus1_mode1_positivity_sandbox,
)

MODE1_ALLOWED_FEATURES: Tuple[str, ...] = (
    "log_L_plus3_div3",
    "log_L_plus1",
    "sum_recip_even_s0",
    "sum_recip_even_s1",
    "sum_recip_even_s2",
    "sum_recip_even_s3",
    "sum_recip_odd_s0",
    "sum_recip_odd_s1",
    "sum_recip_odd_s2",
    "even_frac",
)


def _high_bit_soliton_mixture(inst_id: str, horizon: int, pad_k: int) -> TwinInstance:
    """High-bit-padded `#617` soliton mixture foil matching `W1C-M1`."""
    half = horizon // 2
    other = horizon - half
    pad = float(1 << pad_k)
    even_us = tuple(map(lambda i: (4.0 / 3.0) if (i % 3 != 0) else (pad + 4.0 / 3.0), range(half)))
    odd_us = tuple(map(lambda i: (2.0 / 3.0) if (i % 3 != 0) else (pad + 2.0 / 3.0), range(other)))
    payload = _mode1_payload_from_steps(1, 2.0 / 3.0, even_us, odd_us, horizon)
    return TwinInstance(
        instance_id=inst_id,
        scale=horizon,
        role="adversarial_twin",
        description=f"High-bit-padded #617 mixture (L={horizon}, k={pad_k})",
        payload=payload,
    )


def _build_mode1_player2_bank() -> Tuple[TwinInstance, ...]:
    """Unseen blind adversarial twins and strict-ballot champion controls for Player 2."""
    return (
        _trajectory_mode1_inst("p2_champ_3_L3", "champion_control", 3, 1, 3, 1, 3, description="Low-height 3x+1 x0=3, L=3", require_strict_ballot=True),
        _trajectory_mode1_inst("p2_champ_15_L10", "champion_control", 3, 1, 15, 1, 10, description="Low-height 3x+1 x0=15, L=10", require_strict_ballot=True),
        _trajectory_mode1_inst("p2_champ_35655_L134", "champion_control", 3, 1, 35655, 1, 134, description="Unseen champion 35655", require_strict_ballot=True),
        _trajectory_mode1_inst("p2_champ_270271_L163", "champion_control", 3, 1, 270271, 1, 163, description="Unseen champion 270271", require_strict_ballot=True),
        _trajectory_mode1_inst("p2_champ_3xp5_123_L120", "champion_control", 3, 5, 123, 1, 120, description="Unseen 3x+5@123 strict-ballot positive control", require_strict_ballot=True),
        _trajectory_mode1_inst("p2_twin_3xm1_at1_L180", "adversarial_twin", 3, -1, 1, 1, 180, description="Deeper 3x-1@1 L=180"),
        _trajectory_mode1_inst("p2_twin_3xm1_at5_L300", "adversarial_twin", 3, -1, 5, 1, 300, description="Deeper 3x-1@5 L=300"),
        _trajectory_mode1_inst("p2_twin_3xm1_at17_L1600", "adversarial_twin", 3, -1, 17, 1, 1600, description="Deeper 3x-1@17 L=1600"),
        _trajectory_mode1_inst("p2_twin_3xm1_17_high_L1200", "adversarial_twin", 3, -1, 17, 1, 1200, description="3x-1@17 L=1200"),
        _trajectory_mode1_inst("p2_twin_3xm7_at5_L120", "adversarial_twin", 3, -7, 5, 1, 120, description="Unseen 3x-7@5 L=120"),
        _trajectory_mode1_inst("p2_twin_5xp1_at17_L900", "adversarial_twin", 5, 1, 17, 1, 900, description="Unseen 5x+1@17 L=900"),
        _soliton617_mode1_inst("p2_twin_sol617_L120", 120, "Deeper #617 soliton L=120"),
        _high_bit_soliton_mixture("p2_twin_sol617_pad_L90", 90, 6),
    )


def run_mode1_positivity_coevolution(
    generations: int = 25,
    rounds: int = 3,
    pop_size: int = 48,
    seed: int = 20270102,
) -> CegisEvolutionReport:
    """Run zero-quota blind co-evolution on the Mode I `SB #596` positivity benchmark."""
    sandbox = build_plus1_mode1_positivity_sandbox()
    p2_bank = _build_mode1_player2_bank()
    p2_champs = tuple(filter(lambda i: i.role == "champion_control", p2_bank))
    p2_twins = tuple(filter(lambda i: i.role == "adversarial_twin", p2_bank))

    def _hunter(cand: CandidateInvariant, _round_idx: int) -> Tuple[TwinInstance, ...]:
        # In Mode I, adversarial twins must score < threshold and positive controls >= threshold
        bad_twins = tuple(filter(lambda t: cand.eval_score(t) >= cand.threshold, p2_twins))
        bad_champs = tuple(filter(lambda c: cand.eval_score(c) < cand.threshold, p2_champs))
        if bad_twins:
            return bad_twins[:2]
        if bad_champs:
            return tuple(
                map(
                    lambda c: TwinInstance(
                        instance_id=f"{c.instance_id}_guard",
                        scale=c.scale,
                        role="target",
                        description=c.description,
                        payload=c.payload,
                    ),
                    bad_champs[:1],
                )
            )
        return ()

    def _holdout_margin(cand: CandidateInvariant) -> float:
        t_vals = tuple(map(cand.eval_score, p2_champs))
        w_vals = tuple(map(cand.eval_score, p2_twins))
        return min(t_vals) - max(w_vals)

    return run_coevolutionary_cegis(
        profile="mode1_positivity",
        sandbox=sandbox,
        allowed_features=MODE1_ALLOWED_FEATURES,
        adversarial_hunter_fn=_hunter,
        holdout_margin_fn=_holdout_margin,
        forbidden_features=DEFAULT_FORBIDDEN_FEATURES | frozenset(("harmonic_even_mean", "min_even_u")),
        generations_per_round=generations,
        n_rounds=rounds,
        pop_size=pop_size,
        max_basis=3,
        max_depth=2,
        max_nodes=7,
        quant_denom=24,
        seed=seed,
    )


def exact_tilted_mu_mod_2b(b_len: int, c_val: int, p_val: float, excise_all_ones: bool = False) -> Tuple[float, ...]:
    """Compute exact tilted mod-`2^B` odd-residue distribution of `c * wordC(w)` (fixing `w_0 = 1`)."""
    mask = (1 << b_len) - 1
    q_val = 1.0 - p_val
    n_odd = 1 << (b_len - 1)
    r0 = c_val & mask
    idx0 = r0 >> 1
    init = tuple(map(lambda i: 1.0 if i == idx0 else 0.0, range(n_odd)))

    def _layer(prev: Tuple[float, ...], k_pos: int) -> Tuple[float, ...]:
        nxt = [0.0] * n_odd
        pow2 = 1 << k_pos
        c_shift = (c_val * pow2) & mask

        def _apply(idx: int) -> int:
            m_val = prev[idx]
            if m_val == 0.0:
                return 0
            r_odd = (idx << 1) | 1
            nxt[idx] += m_val * q_val
            r1 = (3 * r_odd + c_shift) & mask
            nxt[r1 >> 1] += m_val * p_val
            return 1

        tuple(map(_apply, range(n_odd)))
        return tuple(nxt)

    full = functools.reduce(_layer, range(1, b_len), init)
    if excise_all_ones:
        all_ones_w = p_val ** (b_len - 1)
        r_1b = (c_val * ((3 ** b_len) - (1 << b_len))) & mask
        idx_1b = r_1b >> 1
        rem_tot = max(1e-15, 1.0 - all_ones_w)
        return tuple(
            map(
                lambda i: max(0.0, full[i] - (all_ones_w if i == idx_1b else 0.0)) / rem_tot,
                range(n_odd),
            )
        )
    return full


def _basis_feature_matrix(b_len: int) -> Tuple[Tuple[str, ...], Tuple[Tuple[float, ...], ...]]:
    """Build gauge-canonical spectral/MSB basis matrix on odd residues mod `2^B`."""
    n_odd = 1 << (b_len - 1)
    two_pi = 2.0 * math.pi / float(1 << b_len)
    odd_rs = tuple(map(lambda i: (i << 1) | 1, range(n_odd)))

    names: Tuple[str, ...] = (
        "msb_z1",
        "msb_z2",
        "msb_z3",
        "cos_h1",
        "sin_h1",
        "cos_h2",
        "sin_h2",
        "cos_h3",
        "sin_h3",
    )
    rows: Tuple[Tuple[float, ...], ...] = (
        tuple(map(lambda r: 1.0 if ((r >> (b_len - 1)) & 1) == 0 else 0.0, odd_rs)),
        tuple(map(lambda r: 1.0 if ((r >> (b_len - 2)) & 1) == 0 else 0.0, odd_rs)),
        tuple(map(lambda r: 1.0 if ((r >> (b_len - 3)) & 1) == 0 else 0.0, odd_rs)),
        tuple(map(lambda r: math.cos(two_pi * float(r)), odd_rs)),
        tuple(map(lambda r: math.sin(two_pi * float(r)), odd_rs)),
        tuple(map(lambda r: math.cos(2.0 * two_pi * float(r)), odd_rs)),
        tuple(map(lambda r: math.sin(2.0 * two_pi * float(r)), odd_rs)),
        tuple(map(lambda r: math.cos(3.0 * two_pi * float(r)), odd_rs)),
        tuple(map(lambda r: math.sin(3.0 * two_pi * float(r)), odd_rs)),
    )
    return (names, rows)


def _certify_majorant(
    coeffs: Tuple[Fraction, ...],
    rows: Tuple[Tuple[float, ...], ...],
    b_len: int,
    k_win: int,
) -> Tuple[Tuple[float, ...], Fraction, Fraction]:
    """Project linear combination to certified `P >= 0` everywhere and `P >= 1` on `W_{B,k}`."""
    n_odd = 1 << (b_len - 1)
    n_win = 1 << (k_win - 1)
    c_f = tuple(map(float, coeffs))
    raw = tuple(
        map(
            lambda i: sum(map(lambda j: c_f[j] * rows[j][i], range(len(c_f)))),
            range(n_odd),
        )
    )
    min_all = min(raw)
    shift_val = max(0.0, -min_all)
    min_win = min(raw[:n_win]) + shift_val
    scale_val = (1.0 / min_win) if min_win > 1e-9 else 1.0
    if min_win <= 1e-9:
        return (tuple(map(lambda _i: 1.0, range(n_odd))), Fraction(1, 1), Fraction(1, 1))
    # Exact ceiling rational rounding guarantees P_B(r) >= 0 everywhere and P_B(r) >= 1 on W_{B,k}
    shift_q = Fraction(math.ceil(max(0.0, shift_val) * 1000.0 + 1e-9), 1000) if shift_val > 0.0 else Fraction(0, 1)
    sf = float(shift_q)
    min_win_shifted = min(raw[:n_win]) + sf
    if min_win_shifted <= 1e-9:
        return (tuple(map(lambda _i: 1.0, range(n_odd))), Fraction(1, 1), Fraction(1, 1))
    scale_q = Fraction(math.ceil((1.0 / min_win_shifted) * 1000.0), 1000)
    kf = float(scale_q)
    cert = tuple(map(lambda v: kf * (v + sf), raw))
    return (cert, shift_q, scale_q)


def _eval_majorant_on_scale(
    coeffs: Tuple[Fraction, ...],
    b_len: int,
    delta: float,
    mu_pos: Tuple[float, ...],
    mu_neg: Tuple[float, ...],
    basis_rows: Tuple[Tuple[float, ...], ...],
) -> Dict[str, object]:
    k_win = max(2, int(math.floor(delta * float(b_len))))
    n_win = 1 << (k_win - 1)
    cert_p, shift_q, scale_q = _certify_majorant(coeffs, basis_rows, b_len, k_win)
    ip_pos = sum(map(lambda pair: pair[0] * pair[1], zip(cert_p, mu_pos)))
    ip_neg = sum(map(lambda pair: pair[0] * pair[1], zip(cert_p, mu_neg)))
    w_pos = sum(mu_pos[:n_win])
    w_neg = sum(mu_neg[:n_win])
    rate_pos = -math.log2(max(ip_pos, 1e-18)) / float(b_len)
    rate_neg = -math.log2(max(ip_neg, 1e-18)) / float(b_len)
    phys_rate_pos = -math.log2(max(w_pos, 1e-18)) / float(b_len)
    phys_rate_neg = -math.log2(max(w_neg, 1e-18)) / float(b_len)
    return {
        "B": b_len,
        "k": k_win,
        "shift_q": str(shift_q),
        "scale_q": str(scale_q),
        "maj_ip_pos": round(ip_pos, 8),
        "maj_ip_neg": round(ip_neg, 8),
        "phys_mass_pos": round(w_pos, 8),
        "phys_mass_neg": round(w_neg, 8),
        "maj_rate_pos": round(rate_pos, 6),
        "maj_rate_neg": round(rate_neg, 6),
        "phys_rate_pos": round(phys_rate_pos, 6),
        "phys_rate_neg": round(phys_rate_neg, 6),
        "rate_asym_pos_minus_neg": round(rate_pos - rate_neg, 6),
        "tightness_pos": round(w_pos / max(ip_pos, 1e-18), 6),
    }


def run_baby_b_asymmetric_majorant_coevolution(
    generations: int = 25,
    rounds: int = 3,
    pop_size: int = 40,
    delta: float = 0.25,
    seed: int = 20270102,
) -> Dict[str, object]:
    """Evolve certified non-negative rational window majorants across `B = 8, 10, 12` vs holdout `B = 14`."""
    p0 = math.log(2.0) / math.log(3.0)
    rng = random.Random(seed)
    train_bs: Tuple[int, ...] = (8, 10, 12)
    holdout_b = 14
    all_bs = train_bs + (holdout_b,)
    mus_pos = dict(map(lambda b: (b, exact_tilted_mu_mod_2b(b, 1, p0, excise_all_ones=True)), all_bs))
    mus_neg = dict(map(lambda b: (b, exact_tilted_mu_mod_2b(b, -1, p0, excise_all_ones=True)), all_bs))
    bases = dict(map(lambda b: (b, _basis_feature_matrix(b)), all_bs))
    feat_names = bases[8][0]
    n_f = len(feat_names)

    def _rand_coeffs() -> Tuple[Fraction, ...]:
        return tuple(map(lambda _j: Fraction(rng.randint(-4, 4), 4), range(n_f)))

    def _mutate_coeffs(c: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
        idx = rng.randrange(n_f)
        step = Fraction(rng.choice((-2, -1, 1, 2)), 4)
        return tuple(map(lambda pair: (pair[1] + step) if pair[0] == idx else pair[1], enumerate(c)))

    def _fitness(c: Tuple[Fraction, ...]) -> float:
        # Maximise certified decay rate on 3x+1 across train scales plus asymmetry over 3x-1
        scores = tuple(
            map(
                lambda b: _eval_majorant_on_scale(c, b, delta, mus_pos[b], mus_neg[b], bases[b][1]),
                train_bs,
            )
        )
        avg_rate = sum(map(lambda s: float(s["maj_rate_pos"]), scores)) / float(len(scores))
        min_asym = min(map(lambda s: float(s["rate_asym_pos_minus_neg"]), scores))
        return avg_rate + 0.5 * min_asym

    init_pop = tuple(map(lambda _k: _rand_coeffs(), range(pop_size)))

    def _evolve_gen(
        state: Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...], float],
        _g: int,
    ) -> Tuple[Tuple[Tuple[Fraction, ...], ...], Tuple[Fraction, ...], float]:
        pop, best_c, best_f = state
        scored = tuple(sorted(map(lambda c: (c, _fitness(c)), pop), key=lambda p: p[1], reverse=True))
        top_half = tuple(map(lambda p: p[0], scored[: max(4, pop_size // 2)]))
        cur_best_c, cur_best_f = scored[0]
        nxt_best_c, nxt_best_f = (cur_best_c, cur_best_f) if cur_best_f >= best_f else (best_c, best_f)
        children = tuple(map(lambda _k: _mutate_coeffs(rng.choice(top_half)), range(pop_size - len(top_half))))
        return (top_half + children, nxt_best_c, nxt_best_f)

    total_gens = max(1, generations * rounds)
    _fpop, best_c, best_f = functools.reduce(_evolve_gen, range(total_gens), (init_pop, init_pop[0], _fitness(init_pop[0])))
    scale_rows = tuple(
        map(
            lambda b: _eval_majorant_on_scale(best_c, b, delta, mus_pos[b], mus_neg[b], bases[b][1]),
            all_bs,
        )
    )
    return {
        "profile": "baby_b_halo",
        "collatz_conjecture_closed": False,
        "delta": delta,
        "p0": round(p0, 10),
        "total_generations": total_gens,
        "pop_size": pop_size,
        "seed": seed,
        "basis_names": list(feat_names),
        "best_coeffs": list(map(str, best_c)),
        "best_train_fitness": round(best_f, 6),
        "scale_audit": list(scale_rows),
        "holdout_B14": scale_rows[-1],
    }


__all__ = [
    "MODE1_ALLOWED_FEATURES",
    "exact_tilted_mu_mod_2b",
    "run_baby_b_asymmetric_majorant_coevolution",
    "run_mode1_positivity_coevolution",
]

# APAF Bioinformatics | collatz_plus1_evolve.py | Approved | 2027-01-02
