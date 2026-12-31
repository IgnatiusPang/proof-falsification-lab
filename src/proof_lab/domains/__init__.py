"""Pluggable domain-pack registry for `proof_lab`.

Keeps `proof_lab` core 100% domain-agnostic while allowing specialised research
domains (such as Heesch number plane tilings) to supply paper-gate profiles,
dead-end family taxonomies, adversarial foil suites, and witness verifiers.
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..dead_end_ledger import DEFAULT_FAMILY_RULES
from ..paper_gate import DEFAULT_PAPER_GATES, PaperGateQuestion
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
    "DEFAULT_HEESCH_FOILS",
    "FAMILY_RULE_PROFILES",
    "HEESCH_FAMILY_RULES",
    "HEESCH_PAPER_GATES",
    "HeeschPatchWitness",
    "HeeschPlacement",
    "HeeschTileSpec",
    "HeeschVerificationReport",
    "PAPER_GATE_PROFILES",
    "build_heesch_foil_gate",
    "check_epoch_ai_bounds",
    "check_polyform_topology",
    "get_family_rules",
    "get_paper_gates",
    "parse_heesch_sat_text",
    "verify_heesch_witness",
]

# APAF Bioinformatics | domains/__init__.py | Approved | 2026-12-31
