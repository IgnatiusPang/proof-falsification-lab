"""Pluggable domain-pack registry for `proof_lab`.

Keeps `proof_lab` core 100% domain-agnostic while allowing specialised research
domains (such as Heesch number plane tilings) to supply paper-gate profiles,
dead-end family taxonomies, adversarial foil suites, and witness verifiers.
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..dead_end_ledger import DEFAULT_FAMILY_RULES
from ..paper_gate import DEFAULT_PAPER_GATES, PaperGateQuestion
from .collatz_multiwall_twins import (
    build_plus1_mode1_calibration_candidates,
    build_plus1_mode1_positivity_sandbox,
    build_wall1c_multiscale_twin_sandbox,
    build_wall2_calibration_candidates,
    build_wall2_fixed_barrier_twin_sandbox,
    build_wall3_calibration_candidates,
    build_wall3_four_regime_twin_sandbox,
    run_multiwall_twin_calibration,
)
from .collatz_plus1_evolve import (
    MODE1_ALLOWED_FEATURES,
    exact_tilted_mu_mod_2b,
    run_baby_b_asymmetric_majorant_coevolution,
    run_mode1_positivity_coevolution,
)
from .collatz_seq_colgen import (
    BUILTIN_PRIMITIVE_CYCLES,
    COLLATZ_SEQ_CHANNELS,
    build_collatz_seq_trace,
    load_mode2_cycle_specs,
    run_mode2_seq_colgen_discovery,
    run_multiwall_farkas_subspace_audit,
    run_planted_seq_colgen_benchmark,
)
from .collatz_twin_world import (
    build_erdos470_calibration_candidates,
    build_erdos470_twin_sandbox,
    build_wall1c_calibration_candidates,
    build_wall1c_twin_sandbox,
    exact_is_pseudoperfect,
    exact_proper_divisors,
    exact_syracuse_cycle_rational,
    run_twin_calibration,
)
from .handle_benchmarks import (
    build_erdos470_handles,
    build_erdos470_morphisms,
    build_erdos470_regimes,
    build_measure_floor_morphisms,
    build_wall1c_handles,
    build_wall1c_morphisms,
    build_wall1c_regime,
    build_wall2_handles,
    build_wall2_morphisms,
    build_wall2_regimes,
    build_wall3_handles,
    build_wall3_regimes,
    get_benchmark_context,
    list_benchmark_regime_ids,
    run_benchmark_suite,
    run_single_benchmark,
)
from .heesch import (
    DEFAULT_HEESCH_FOILS,
    HEESCH_FAMILY_RULES,
    HEESCH_PAPER_GATES,
    HeeschPatchWitness,
    HeeschPlacement,
    HeeschTileSpec,
    build_heesch_foil_gate,
)
from .heesch_verifier import (
    HeeschVerificationReport,
    check_epoch_ai_bounds,
    check_polyform_topology,
    parse_heesch_sat_text,
    verify_heesch_witness,
)
from .wall1c_micro import (
    build_wall1c_micro_context,
    build_wall1c_micro_morphisms,
)
from .wall2_micro import (
    build_wall2_micro_context,
    build_wall2_micro_handles,
    build_wall2_micro_morphisms,
    build_wall2_micro_regimes,
)
from .wall3_micro import (
    build_wall3_micro_context,
    build_wall3_micro_handles,
    build_wall3_micro_morphisms,
    build_wall3_micro_regimes,
)

PAPER_GATE_PROFILES: Dict[str, Tuple[PaperGateQuestion, ...]] = {
    "default": DEFAULT_PAPER_GATES,
    "heesch": HEESCH_PAPER_GATES,
}

FAMILY_RULE_PROFILES: Dict[str, Tuple[Tuple[str, Tuple[str, ...]], ...]] = {
    "default": DEFAULT_FAMILY_RULES,
    "heesch": HEESCH_FAMILY_RULES,
}


def get_paper_gates(profile: str = "default") -> Tuple[PaperGateQuestion, ...]:
    """Return the `PaperGateQuestion` tuple for `profile` (`default` or `heesch`)."""
    if profile not in PAPER_GATE_PROFILES:
        valid = ", ".join(sorted(PAPER_GATE_PROFILES))
        raise ValueError(f"Unknown paper-gate profile '{profile}'; expected one of: {valid}")
    return PAPER_GATE_PROFILES[profile]


def get_family_rules(profile: str = "default") -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """Return the `DeadEndLedger` taxonomy rules for `profile` (`default` or `heesch`)."""
    if profile not in FAMILY_RULE_PROFILES:
        valid = ", ".join(sorted(FAMILY_RULE_PROFILES))
        raise ValueError(f"Unknown family-rule profile '{profile}'; expected one of: {valid}")
    return FAMILY_RULE_PROFILES[profile]


__all__ = [
    "BUILTIN_PRIMITIVE_CYCLES",
    "COLLATZ_SEQ_CHANNELS",
    "DEFAULT_HEESCH_FOILS",
    "FAMILY_RULE_PROFILES",
    "HEESCH_FAMILY_RULES",
    "HEESCH_PAPER_GATES",
    "MODE1_ALLOWED_FEATURES",
    "HeeschPatchWitness",
    "HeeschPlacement",
    "HeeschTileSpec",
    "HeeschVerificationReport",
    "PAPER_GATE_PROFILES",
    "build_collatz_seq_trace",
    "build_erdos470_calibration_candidates",
    "build_erdos470_handles",
    "build_erdos470_morphisms",
    "build_erdos470_regimes",
    "build_erdos470_twin_sandbox",
    "build_heesch_foil_gate",
    "build_measure_floor_morphisms",
    "build_plus1_mode1_calibration_candidates",
    "build_plus1_mode1_positivity_sandbox",
    "build_wall1c_calibration_candidates",
    "build_wall1c_handles",
    "build_wall1c_micro_context",
    "build_wall1c_micro_morphisms",
    "build_wall1c_morphisms",
    "build_wall1c_multiscale_twin_sandbox",
    "build_wall1c_regime",
    "build_wall1c_twin_sandbox",
    "build_wall2_calibration_candidates",
    "build_wall2_fixed_barrier_twin_sandbox",
    "build_wall2_handles",
    "build_wall2_micro_context",
    "build_wall2_micro_handles",
    "build_wall2_micro_morphisms",
    "build_wall2_micro_regimes",
    "build_wall3_micro_context",
    "build_wall3_micro_handles",
    "build_wall3_micro_morphisms",
    "build_wall3_micro_regimes",
    "build_wall2_morphisms",
    "build_wall2_regimes",
    "build_wall3_calibration_candidates",
    "build_wall3_four_regime_twin_sandbox",
    "build_wall3_handles",
    "build_wall3_regimes",
    "check_epoch_ai_bounds",
    "check_polyform_topology",
    "exact_is_pseudoperfect",
    "exact_proper_divisors",
    "exact_syracuse_cycle_rational",
    "exact_tilted_mu_mod_2b",
    "get_benchmark_context",
    "get_family_rules",
    "get_paper_gates",
    "list_benchmark_regime_ids",
    "load_mode2_cycle_specs",
    "parse_heesch_sat_text",
    "run_baby_b_asymmetric_majorant_coevolution",
    "run_benchmark_suite",
    "run_mode1_positivity_coevolution",
    "run_mode2_seq_colgen_discovery",
    "run_multiwall_farkas_subspace_audit",
    "run_multiwall_twin_calibration",
    "run_planted_seq_colgen_benchmark",
    "run_single_benchmark",
    "run_twin_calibration",
    "verify_heesch_witness",
]

# APAF Bioinformatics | domains/__init__.py | Approved | 2027-01-02
