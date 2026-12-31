"""Inverse-Obstruction Proof-Architecture Synthesis Engine (`handle_synth`).

Enumerates type-valid compositions of mathematical morphisms, evaluates
preconditions, symbolic asymptotic rate closure, and dual dead-end handle
constraints, runs drop-one-handle ablation and chronological `0`-bit redundancy
curves, and computes Minimal Unsatisfiable Cores (MUS) plus minimal-gap
`MissingPrimitiveSpec` targets on `UNSAT` regimes.
"""

from __future__ import annotations

import functools
import itertools
from typing import Dict, FrozenSet, Optional, Sequence, Tuple

from .handle_corpus import ParsedDeadEndRecord
from .handle_types import (
    AsymptoticRate,
    ChronologicalStep,
    HandleAblationRow,
    HandlePredicate,
    MissingPrimitiveSpec,
    PipelineEvaluation,
    ProofMorphism,
    RegimeSpec,
    SynthesisReport,
    pipeline_tags,
    safe_bits,
)


class HandleSynthesisEngine:
    """Typed morphism composition and inverse-obstruction synthesis engine."""

    def __init__(self, morphisms: Sequence[ProofMorphism]) -> None:
        self._morphisms: Tuple[ProofMorphism, ...] = tuple(morphisms)

    @property
    def morphisms(self) -> Tuple[ProofMorphism, ...]:
        """Return configured morphism library."""
        return self._morphisms

    def enumerate_raw_paths(
        self,
        regime: RegimeSpec,
        max_len: int = 4,
        include_abstract: bool = False,
    ) -> Tuple[Tuple[ProofMorphism, ...], ...]:
        """Enumerate all acyclic type-valid paths from `start_state` to `goal_state`."""
        pool = (
            self._morphisms
            if include_abstract
            else tuple(filter(lambda m: m.is_proved, self._morphisms))
        )

        def _expand(
            cur_state: str,
            visited_states: FrozenSet[str],
            path: Tuple[ProofMorphism, ...],
        ) -> Tuple[Tuple[ProofMorphism, ...], ...]:
            if cur_state == regime.goal_state and len(path) > 0:
                return (path,)
            if len(path) >= max_len:
                return ()
            outgoing = tuple(
                filter(
                    lambda m: (m.input_state == cur_state) and (m.output_state not in visited_states),
                    pool,
                )
            )
            branches = map(
                lambda m: _expand(
                    m.output_state,
                    visited_states | frozenset((m.output_state,)),
                    path + (m,),
                ),
                outgoing,
            )
            return functools.reduce(lambda a, b: a + b, branches, ())

        return _expand(regime.start_state, frozenset((regime.start_state,)), ())

    def evaluate_path(
        self,
        path: Tuple[ProofMorphism, ...],
        regime: RegimeSpec,
        handles: Sequence[HandlePredicate],
    ) -> PipelineEvaluation:
        """Evaluate preconditions, asymptotic rate closure, and handles for one path."""
        pre_checks = tuple(map(lambda m: (m.morphism_id, m.precondition_fn(regime)), path))
        pre_fails = tuple(
            map(
                lambda row: f"{row[0]}: {row[1][1]}",
                filter(lambda row: not row[1][0], pre_checks),
            )
        )
        rates = tuple(map(lambda m: m.cost_fn(regime), path))
        net_rate = functools.reduce(lambda a, b: a.compose(b), rates, AsymptoticRate())
        budget_ok = (
            net_rate.is_summable()
            if regime.require_summable_budget
            else net_rate.is_bounded_or_decaying()
        )
        h_checks = tuple(map(lambda h: (h.handle_id, h.blocks_pipeline(path, regime)), handles))
        violated = tuple(map(lambda row: row[0], filter(lambda row: row[1][0], h_checks)))
        h_reasons = tuple(
            map(
                lambda row: f"{row[0]}: {row[1][1]}",
                filter(lambda row: row[1][0], h_checks),
            )
        )
        abstract_ids = tuple(map(lambda m: m.morphism_id, filter(lambda m: not m.is_proved, path)))
        states = (regime.start_state,) + tuple(map(lambda m: m.output_state, path))
        pre_ok = len(pre_fails) == 0
        is_sat = pre_ok and budget_ok and (len(violated) == 0)
        return PipelineEvaluation(
            morphism_ids=tuple(map(lambda m: m.morphism_id, path)),
            states=states,
            uses_abstract=(len(abstract_ids) > 0),
            abstract_ids=abstract_ids,
            preconditions_ok=pre_ok,
            precondition_failures=pre_fails,
            net_rate=net_rate,
            budget_ok=budget_ok,
            violated_handles=violated,
            handle_reasons=h_reasons,
            is_sat=is_sat,
        )

    def _compute_ablation(
        self,
        evals: Tuple[PipelineEvaluation, ...],
        handles: Sequence[HandlePredicate],
    ) -> Tuple[HandleAblationRow, ...]:
        all_type = len(tuple(filter(lambda e: len(e.violated_handles) == 0, evals)))
        all_full = len(tuple(filter(lambda e: e.is_sat, evals)))

        def _row_for(h: HandlePredicate) -> HandleAblationRow:
            without_type = len(
                tuple(
                    filter(
                        lambda e: len(tuple(filter(lambda hid: hid != h.handle_id, e.violated_handles))) == 0,
                        evals,
                    )
                )
            )
            without_full = len(
                tuple(
                    filter(
                        lambda e: e.preconditions_ok
                        and e.budget_ok
                        and len(tuple(filter(lambda hid: hid != h.handle_id, e.violated_handles))) == 0,
                        evals,
                    )
                )
            )
            return HandleAblationRow(
                handle_id=h.handle_id,
                title=h.title,
                surviving_with_all_type=all_type,
                surviving_without_handle_type=without_type,
                uniquely_blocked_type=max(0, without_type - all_type),
                marginal_bits_type=safe_bits(without_type, all_type),
                surviving_with_all_full=all_full,
                surviving_without_handle_full=without_full,
                uniquely_blocked_full=max(0, without_full - all_full),
                marginal_bits_full=safe_bits(without_full, all_full),
            )

        return tuple(map(_row_for, handles))

    def _compute_mus(
        self,
        evals: Tuple[PipelineEvaluation, ...],
        handles: Sequence[HandlePredicate],
    ) -> Tuple[str, ...]:
        """Compute smallest subset of `(PRECONDITIONS, BUDGET, H_i...)` yielding zero survivors."""
        if not evals:
            return ("NO_TYPE_VALID_PATH",)
        constraint_ids = ("PRECONDITIONS", "ASYMPTOTIC_BUDGET") + tuple(map(lambda h: h.handle_id, handles))

        def _passes_subset(ev: PipelineEvaluation, subset: FrozenSet[str]) -> bool:
            if "PRECONDITIONS" in subset and not ev.preconditions_ok:
                return False
            if "ASYMPTOTIC_BUDGET" in subset and not ev.budget_ok:
                return False
            return not any(map(lambda hid: hid in subset, ev.violated_handles))

        def _find_at_size(k: int) -> Optional[Tuple[str, ...]]:
            combos = itertools.combinations(constraint_ids, k)
            hit = next(
                filter(
                    lambda comb: not any(map(lambda ev: _passes_subset(ev, frozenset(comb)), evals)),
                    combos,
                ),
                None,
            )
            return tuple(hit) if hit is not None else None

        sizes = tuple(range(1, min(len(constraint_ids), 6) + 1))
        found = next(filter(lambda res: res is not None, map(_find_at_size, sizes)), None)
        return found if found is not None else constraint_ids

    def _discover_missing_primitives(
        self,
        regime: RegimeSpec,
        handles: Sequence[HandlePredicate],
        max_len: int,
    ) -> Tuple[MissingPrimitiveSpec, ...]:
        paths = self.enumerate_raw_paths(regime, max_len=max_len, include_abstract=True)
        evals = tuple(map(lambda p: self.evaluate_path(p, regime, handles), paths))
        closing_all = tuple(filter(lambda e: e.is_sat and e.uses_abstract, evals))
        if not closing_all:
            return ()
        min_abs = min(map(lambda e: len(e.abstract_ids), closing_all))
        closing = tuple(
            sorted(
                filter(lambda e: len(e.abstract_ids) == min_abs, closing_all),
                key=lambda e: (len(e.morphism_ids), e.net_rate.score_tuple(), e.morphism_ids),
            )
        )
        by_id: Dict[str, ProofMorphism] = dict(map(lambda m: (m.morphism_id, m), self._morphisms))

        def _to_specs(ev: PipelineEvaluation) -> Tuple[MissingPrimitiveSpec, ...]:
            return tuple(
                map(
                    lambda aid: MissingPrimitiveSpec(
                        morphism_id=aid,
                        title=by_id[aid].title,
                        input_state=by_id[aid].input_state,
                        output_state=by_id[aid].output_state,
                        required_spec=by_id[aid].abstract_spec or by_id[aid].title,
                        closing_pipeline=ev.morphism_ids,
                        resulting_rate=ev.net_rate.to_dict(),
                    ),
                    ev.abstract_ids,
                )
            )

        raw_specs = functools.reduce(lambda a, b: a + b, map(_to_specs, closing), ())

        def _dedup(
            acc: Tuple[MissingPrimitiveSpec, ...],
            item: MissingPrimitiveSpec,
        ) -> Tuple[MissingPrimitiveSpec, ...]:
            seen = frozenset(map(lambda s: s.morphism_id, acc))
            return acc if item.morphism_id in seen else (acc + (item,))

        return functools.reduce(_dedup, raw_specs, ())

    def synthesise(
        self,
        regime: RegimeSpec,
        handles: Sequence[HandlePredicate],
        max_len: int = 4,
    ) -> SynthesisReport:
        """Run full proof-architecture synthesis, ablation, MUS, and gap analysis."""
        paths = self.enumerate_raw_paths(regime, max_len=max_len, include_abstract=False)
        evals = tuple(map(lambda p: self.evaluate_path(p, regime, handles), paths))
        sat = tuple(
            sorted(
                filter(lambda e: e.is_sat, evals),
                key=lambda e: (len(e.morphism_ids), e.net_rate.score_tuple(), e.morphism_ids),
            )
        )
        handle_only = len(tuple(filter(lambda e: len(e.violated_handles) == 0, evals)))
        pre_budget = len(tuple(filter(lambda e: e.preconditions_ok and e.budget_ok, evals)))
        ablation = self._compute_ablation(evals, handles)
        mus: Tuple[str, ...] = () if sat else self._compute_mus(evals, handles)
        missing: Tuple[MissingPrimitiveSpec, ...] = (
            () if sat else self._discover_missing_primitives(regime, handles, max_len=max_len)
        )
        return SynthesisReport(
            regime_id=regime.regime_id,
            domain=regime.domain,
            status="SAT" if sat else "UNSAT",
            closure_note=regime.closure_note,
            total_type_valid_proved=len(evals),
            handle_only_survivors_proved=handle_only,
            precond_and_budget_survivors_proved=pre_budget,
            sat_pipelines=sat,
            rejected_count=len(evals) - len(sat),
            ablation=ablation,
            minimal_unsat_core=mus,
            missing_primitives=missing,
        )

    def chronological_information_curve(
        self,
        regime: RegimeSpec,
        records: Sequence[ParsedDeadEndRecord],
        handles: Sequence[HandlePredicate],
        max_len: int = 4,
        use_primary_handle_only: bool = True,
    ) -> Dict[str, object]:
        """Replay killed families in chronological DE order to quantify bits gained vs. redundancy."""
        paths = self.enumerate_raw_paths(regime, max_len=max_len, include_abstract=False)
        evals = tuple(map(lambda p: self.evaluate_path(p, regime, handles), paths))
        valid_hids = frozenset(map(lambda h: h.handle_id, handles))
        killed_ordered = tuple(
            sorted(filter(lambda r: r.is_killed, records), key=lambda r: (r.min_de_num, r.record_id))
        )

        def _surviving_count(active_hids: FrozenSet[str]) -> int:
            return len(
                tuple(
                    filter(
                        lambda ev: not any(map(lambda h: h in active_hids, ev.violated_handles)),
                        evals,
                    )
                )
            )

        init_count = len(evals)
        init_state: Tuple[FrozenSet[str], int, Tuple[ChronologicalStep, ...]] = (frozenset(), init_count, ())

        def _step(
            state: Tuple[FrozenSet[str], int, Tuple[ChronologicalStep, ...]],
            indexed: Tuple[int, ParsedDeadEndRecord],
        ) -> Tuple[FrozenSet[str], int, Tuple[ChronologicalStep, ...]]:
            idx, rec = indexed
            active, prev_cnt, steps = state
            cand = (
                frozenset((rec.primary_handle,))
                if use_primary_handle_only
                else frozenset(rec.matched_handles)
            ) & valid_hids
            newly = tuple(sorted(cand - active))
            next_active = active | cand
            next_cnt = _surviving_count(next_active) if newly else prev_cnt
            bits = safe_bits(prev_cnt, next_cnt)
            row = ChronologicalStep(
                step_index=idx + 1,
                min_de_num=rec.min_de_num,
                record_id=rec.record_id,
                primary_handle=rec.primary_handle,
                newly_activated_handles=newly,
                surviving_before=prev_cnt,
                surviving_after=next_cnt,
                bits_gained=bits,
                is_zero_bit_redundant=(bits <= 1e-12),
            )
            return (next_active, next_cnt, steps + (row,))

        final_active, final_cnt, steps = functools.reduce(_step, enumerate(killed_ordered), init_state)
        informative = tuple(filter(lambda s: not s.is_zero_bit_redundant, steps))
        redundant = tuple(filter(lambda s: s.is_zero_bit_redundant, steps))
        return {
            "regime_id": regime.regime_id,
            "total_killed_families": len(steps),
            "initial_type_valid_pipelines": init_count,
            "final_handle_survivors": final_cnt,
            "total_bits_gained": round(safe_bits(init_count, final_cnt), 4),
            "informative_family_count": len(informative),
            "zero_bit_redundant_count": len(redundant),
            "redundancy_rate": round(float(len(redundant)) / float(len(steps)), 4) if steps else 0.0,
            "activated_handles": sorted(final_active),
            "informative_milestones": list(map(lambda s: s.to_dict(), informative)),
            "steps": list(map(lambda s: s.to_dict(), steps)),
        }

    def check_redundancy_alarm(
        self,
        regime: RegimeSpec,
        candidate_handle_ids: Sequence[str],
        existing_handle_ids: Sequence[str],
        handles: Sequence[HandlePredicate],
        max_len: int = 4,
    ) -> Dict[str, object]:
        """Early-warning `0`-bit redundancy check for a newly proposed probe or dead end."""
        paths = self.enumerate_raw_paths(regime, max_len=max_len, include_abstract=False)
        evals = tuple(map(lambda p: self.evaluate_path(p, regime, handles), paths))
        existing = frozenset(existing_handle_ids)
        combined = existing | frozenset(candidate_handle_ids)
        before = len(tuple(filter(lambda ev: not any(map(lambda h: h in existing, ev.violated_handles)), evals)))
        after = len(tuple(filter(lambda ev: not any(map(lambda h: h in combined, ev.violated_handles)), evals)))
        bits = safe_bits(before, after)
        return {
            "regime_id": regime.regime_id,
            "existing_handles": sorted(existing),
            "candidate_handles": sorted(frozenset(candidate_handle_ids)),
            "novel_handles": sorted(frozenset(candidate_handle_ids) - existing),
            "surviving_before": before,
            "surviving_after": after,
            "marginal_bits": round(bits, 4),
            "alarm_triggered": (bits <= 1e-12),
            "verdict": "ZERO_BIT_REDUNDANT_ALARM" if bits <= 1e-12 else "NEW_CONSTRAINT_INFORMATION",
        }


__all__ = [
    "AsymptoticRate",
    "ChronologicalStep",
    "HandleAblationRow",
    "HandlePredicate",
    "HandleSynthesisEngine",
    "MissingPrimitiveSpec",
    "PipelineEvaluation",
    "ProofMorphism",
    "RegimeSpec",
    "SynthesisReport",
    "pipeline_tags",
]

# APAF Bioinformatics | handle_synth.py | Approved | 2027-01-01
