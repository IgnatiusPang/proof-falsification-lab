"""Fine-grained micro-morphism hybrid search and `1-Bridge-Away` (`NEAR_SAT`) engine.

Extends `HandleSynthesisEngine` so that when a regime is `UNSAT` over proved
morphisms, the engine searches all clean proved `(prefix, suffix)` pairs across
paradigm boundaries and pinpoints minimal single-bridge seams (`NearSatBridge`)
together with the exact escape tags each missing bridge must supply.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
from typing import Dict, FrozenSet, Sequence, Tuple

from .handle_synth import HandleSynthesisEngine
from .handle_types import (
    AsymptoticRate,
    HandlePredicate,
    ProofMorphism,
    RegimeSpec,
    SynthesisReport,
    pipeline_tags,
)


@dataclass(frozen=True)
class NearSatBridge:
    """One `1-Bridge-Away` cross-paradigm seam connecting a clean prefix and suffix."""

    bridge_id: str
    prefix_ids: Tuple[str, ...]
    suffix_ids: Tuple[str, ...]
    from_state: str
    to_state: str
    combined_proved_tags: Tuple[str, ...]
    prefix_rate: Dict[str, object]
    suffix_rate: Dict[str, object]
    handles_discharged_by_bridge: Tuple[str, ...]
    required_escape_notes: Tuple[str, ...]
    total_proved_steps: int

    def to_dict(self) -> Dict[str, object]:
        """Serialise `NearSatBridge` into a JSON-compatible dictionary."""
        return {
            "bridge_id": self.bridge_id,
            "prefix_ids": list(self.prefix_ids),
            "suffix_ids": list(self.suffix_ids),
            "from_state": self.from_state,
            "to_state": self.to_state,
            "combined_proved_tags": list(self.combined_proved_tags),
            "prefix_rate": dict(self.prefix_rate),
            "suffix_rate": dict(self.suffix_rate),
            "handles_discharged_by_bridge": list(self.handles_discharged_by_bridge),
            "required_escape_notes": list(self.required_escape_notes),
            "total_proved_steps": self.total_proved_steps,
        }


@dataclass(frozen=True)
class HybridSynthesisReport:
    """Combined `SAT`/`UNSAT` synthesis report plus ranked `1-Bridge-Away` seams."""

    regime_id: str
    domain: str
    base_report: SynthesisReport
    clean_prefix_count: int
    clean_suffix_count: int
    poisoned_pair_count: int
    near_sat_bridges: Tuple[NearSatBridge, ...]

    def to_dict(self) -> Dict[str, object]:
        """Serialise hybrid synthesis report into a JSON-compatible mapping."""
        return {
            "regime_id": self.regime_id,
            "domain": self.domain,
            "status": self.base_report.status,
            "collatz_conjecture_closed": False,
            "base_report": self.base_report.to_dict(),
            "clean_prefix_count": self.clean_prefix_count,
            "clean_suffix_count": self.clean_suffix_count,
            "poisoned_pair_count": self.poisoned_pair_count,
            "near_sat_count": len(self.near_sat_bridges),
            "near_sat_bridges": list(map(lambda b: b.to_dict(), self.near_sat_bridges)),
        }

    def to_json(self, indent: int = 2) -> str:
        """Render hybrid synthesis report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _compose_rates(path: Sequence[ProofMorphism], regime: RegimeSpec) -> AsymptoticRate:
    return functools.reduce(
        lambda acc, m: acc.compose(m.cost_fn(regime)),
        path,
        AsymptoticRate(),
    )


def _path_preconds_ok(path: Sequence[ProofMorphism], regime: RegimeSpec) -> bool:
    return all(map(lambda m: m.precondition_fn(regime)[0], path))


def _enumerate_prefixes(
    pool: Tuple[ProofMorphism, ...],
    regime: RegimeSpec,
    max_len: int,
) -> Tuple[Tuple[ProofMorphism, ...], ...]:
    """Enumerate acyclic proved prefixes starting at `regime.start_state`."""

    def _expand(
        cur_state: str,
        visited: FrozenSet[str],
        path: Tuple[ProofMorphism, ...],
    ) -> Tuple[Tuple[ProofMorphism, ...], ...]:
        emitted: Tuple[Tuple[ProofMorphism, ...], ...] = (
            (path,) if (len(path) > 0 and cur_state != regime.goal_state) else ()
        )
        if len(path) >= max_len or cur_state == regime.goal_state:
            return emitted
        outgoing = tuple(
            filter(
                lambda m: (m.input_state == cur_state)
                and (m.output_state not in visited)
                and (m.output_state != regime.goal_state)
                and m.precondition_fn(regime)[0],
                pool,
            )
        )
        deeper = map(
            lambda m: _expand(
                m.output_state,
                visited | frozenset((m.output_state,)),
                path + (m,),
            ),
            outgoing,
        )
        return functools.reduce(lambda a, b: a + b, deeper, emitted)

    return _expand(regime.start_state, frozenset((regime.start_state,)), ())


def _enumerate_suffixes(
    pool: Tuple[ProofMorphism, ...],
    regime: RegimeSpec,
    max_len: int,
) -> Tuple[Tuple[str, Tuple[ProofMorphism, ...]], ...]:
    """Enumerate proved suffixes ending at `regime.goal_state` (including empty suffix)."""

    def _expand_back(
        target_state: str,
        visited: FrozenSet[str],
        suffix: Tuple[ProofMorphism, ...],
    ) -> Tuple[Tuple[str, Tuple[ProofMorphism, ...]], ...]:
        emitted: Tuple[Tuple[str, Tuple[ProofMorphism, ...]], ...] = ((target_state, suffix),)
        if len(suffix) >= max_len or target_state == regime.start_state:
            return emitted
        incoming = tuple(
            filter(
                lambda m: (m.output_state == target_state)
                and (m.input_state not in visited)
                and (m.input_state != regime.start_state)
                and m.precondition_fn(regime)[0],
                pool,
            )
        )
        deeper = map(
            lambda m: _expand_back(
                m.input_state,
                visited | frozenset((m.input_state,)),
                (m,) + suffix,
            ),
            incoming,
        )
        return functools.reduce(lambda a, b: a + b, deeper, emitted)

    return _expand_back(regime.goal_state, frozenset((regime.goal_state,)), ())


def _collect_positive_probe_tags(morphisms: Sequence[ProofMorphism]) -> FrozenSet[str]:
    """Collect non-poison escape tags available across abstract and proved morphisms."""
    abstract = tuple(filter(lambda m: not m.is_proved, morphisms))
    src = abstract if abstract else tuple(morphisms)
    return functools.reduce(lambda acc, m: acc | m.tags, src, frozenset()) | frozenset(
        (
            "arithmetic_word",
            "subset_lower_kernel",
            "untruncated_multipath",
            "multiscale_telescoping",
            "sign_asymmetric_plus1",
            "global_integrality",
            "handles_hmin2",
            "kills_z6_ghosts",
            "positivity_carry_lock",
            "effective",
            "excised_power_of_3",
            "subset_sum_cert",
        )
    )


def _make_ideal_probe(from_state: str, to_state: str, positive_tags: FrozenSet[str]) -> ProofMorphism:
    return ProofMorphism(
        morphism_id=f"IDEAL_BRIDGE__{from_state}__TO__{to_state}",
        title=f"Ideal bridge {from_state} -> {to_state}",
        input_state=from_state,
        output_state=to_state,
        tags=positive_tags,
        cost_fn=lambda _r: AsymptoticRate(poly_deg=-10.0, label="ideal_decay"),
        precondition_fn=lambda _r: (True, "ok"),
        is_proved=False,
    )


def synthesise_hybrid_bridges(
    engine: HandleSynthesisEngine,
    regime: RegimeSpec,
    handles: Sequence[HandlePredicate],
    max_len: int = 6,
    max_prefix_len: int = 4,
    max_suffix_len: int = 2,
    max_bridges: int = 12,
) -> HybridSynthesisReport:
    """Run standard synthesis plus `1-Bridge-Away` (`NEAR_SAT`) cross-paradigm discovery."""
    base = engine.synthesise(regime, handles, max_len=max_len)
    proved_pool = tuple(filter(lambda m: m.is_proved, engine.morphisms))
    raw_prefixes = _enumerate_prefixes(proved_pool, regime, max_len=max_prefix_len)
    raw_suffixes = _enumerate_suffixes(proved_pool, regime, max_len=max_suffix_len)

    clean_prefixes = tuple(
        filter(
            lambda p: _path_preconds_ok(p, regime) and _compose_rates(p, regime).is_bounded_or_decaying(),
            raw_prefixes,
        )
    )
    clean_suffixes = tuple(
        filter(
            lambda pair: _path_preconds_ok(pair[1], regime)
            and _compose_rates(pair[1], regime).is_bounded_or_decaying(),
            raw_suffixes,
        )
    )
    pos_tags = _collect_positive_probe_tags(engine.morphisms)

    def _pair_states_disjoint(
        pref: Tuple[ProofMorphism, ...],
        suf_start: str,
        suf: Tuple[ProofMorphism, ...],
    ) -> bool:
        p_states = frozenset((regime.start_state,)) | frozenset(map(lambda m: m.output_state, pref))
        s_states = frozenset((suf_start,)) | frozenset(map(lambda m: m.output_state, suf))
        return len(p_states & s_states) == 0

    def _eval_pair(
        pref: Tuple[ProofMorphism, ...],
        suf_pair: Tuple[str, Tuple[ProofMorphism, ...]],
    ) -> Tuple[str, NearSatBridge]:
        suf_start, suf = suf_pair
        from_state = pref[-1].output_state
        to_state = suf_start
        already_closed_directly = any(
            map(
                lambda m: (m.input_state == from_state)
                and (m.output_state == to_state)
                and engine.evaluate_path(pref + (m,) + suf, regime, handles).is_sat,
                proved_pool,
            )
        )
        if from_state == to_state or already_closed_directly:
            return ("SKIP", None)  # type: ignore[return-value]
        if not _pair_states_disjoint(pref, to_state, suf):
            return ("SKIP", None)  # type: ignore[return-value]
        probe = _make_ideal_probe(from_state, to_state, pos_tags)
        with_ideal = pref + (probe,) + suf
        poisoned = tuple(
            filter(lambda h: h.blocks_pipeline(with_ideal, regime)[0], handles)
        )
        if poisoned:
            return ("POISONED", None)  # type: ignore[return-value]
        bare_combo = pref + suf
        needed_handles = tuple(
            filter(lambda h: h.blocks_pipeline(bare_combo, regime)[0], handles)
        )
        p_rate = _compose_rates(pref, regime)
        s_rate = _compose_rates(suf, regime)
        bridge = NearSatBridge(
            bridge_id=f"BRIDGE::{from_state}->{to_state}",
            prefix_ids=tuple(map(lambda m: m.morphism_id, pref)),
            suffix_ids=tuple(map(lambda m: m.morphism_id, suf)),
            from_state=from_state,
            to_state=to_state,
            combined_proved_tags=tuple(sorted(pipeline_tags(bare_combo))),
            prefix_rate=p_rate.to_dict(),
            suffix_rate=s_rate.to_dict(),
            handles_discharged_by_bridge=tuple(map(lambda h: h.handle_id, needed_handles)),
            required_escape_notes=tuple(map(lambda h: h.escape_requirement, needed_handles)),
            total_proved_steps=len(pref) + len(suf),
        )
        return ("CLEAN", bridge)

    all_pairs = tuple(
        functools.reduce(
            lambda acc, pref: acc + tuple(map(lambda sp: (pref, sp), clean_suffixes)),
            clean_prefixes,
            (),
        )
    )
    outcomes = tuple(map(lambda pr: _eval_pair(pr[0], pr[1]), all_pairs))
    poisoned_cnt = len(tuple(filter(lambda o: o[0] == "POISONED", outcomes)))
    clean_raw = tuple(map(lambda o: o[1], filter(lambda o: o[0] == "CLEAN", outcomes)))

    ranked = tuple(
        sorted(
            clean_raw,
            key=lambda b: (
                len(b.handles_discharged_by_bridge),
                -b.total_proved_steps,
                b.from_state,
                b.to_state,
                b.prefix_ids,
                b.suffix_ids,
            ),
        )
    )

    def _dedup_by_seam(
        acc: Tuple[NearSatBridge, ...],
        item: NearSatBridge,
    ) -> Tuple[NearSatBridge, ...]:
        seen = frozenset(map(lambda b: (b.from_state, b.to_state), acc))
        return acc if (item.from_state, item.to_state) in seen else (acc + (item,))

    deduped = functools.reduce(_dedup_by_seam, ranked, ())[:max_bridges]
    return HybridSynthesisReport(
        regime_id=regime.regime_id,
        domain=regime.domain,
        base_report=base,
        clean_prefix_count=len(clean_prefixes),
        clean_suffix_count=len(clean_suffixes),
        poisoned_pair_count=poisoned_cnt,
        near_sat_bridges=deduped,
    )


__all__ = [
    "HybridSynthesisReport",
    "NearSatBridge",
    "synthesise_hybrid_bridges",
]

# APAF Bioinformatics | micro_morphisms.py | Approved | 2027-01-01
