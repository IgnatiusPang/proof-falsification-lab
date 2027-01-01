"""Zero-quota co-evolutionary CEGIS symbolic discovery engine (`cegis_evolve`).

Implements Player 1 (typed-AST MAP-Elites quality-diversity evolution with exact
`Fraction` inner-loop weight fitting) coupled against Player 2 (blind out-of-
distribution adversarial counterexample hunter) over `TwinWorldSandbox`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import json
import random
from typing import Callable, Dict, FrozenSet, Optional, Sequence, Tuple

from .cegis_expr import (
    DEFAULT_FORBIDDEN_FEATURES,
    ExprNode,
    Stage0AstAudit,
    audit_ast_stage0,
    mutate_expr,
    random_expr,
)
from .farkas_colgen import solve_l1_max_margin_master
from .twin_world_cegis import CandidateInvariant, TwinInstance, TwinScreeningVerdict, TwinWorldSandbox


def fit_exact_rational_combination(
    basis_nodes: Sequence[ExprNode],
    sandbox: TwinWorldSandbox,
    quant_denom: int = 24,
) -> Tuple[Tuple[Fraction, ...], Fraction, float]:
    """Fit exact `Fraction` weights and threshold via joint unit-`L1` max-margin LP."""
    nodes = tuple(basis_nodes)
    targets = tuple(filter(lambda i: i.role == "target", sandbox.instances))
    twins = tuple(filter(lambda i: i.role == "adversarial_twin", sandbox.instances))
    if (not nodes) or (not targets) or (not twins):
        return (tuple(map(lambda _n: Fraction(1, 1), nodes)), Fraction(0, 1), 0.0)
    t_rows = tuple(map(lambda i: tuple(map(lambda n: n.eval_payload(i.payload), nodes)), targets))
    w_rows = tuple(map(lambda i: tuple(map(lambda n: n.eval_payload(i.payload), nodes)), twins))
    sol = solve_l1_max_margin_master(
        tuple(map(lambda i: i.instance_id, targets)),
        tuple(map(lambda i: i.instance_id, twins)),
        t_rows,
        w_rows,
        scale_norm=True,
        quant_denom=quant_denom,
    )
    weights = sol.weights_q
    if all(map(lambda w: w == 0, weights)):
        weights = (Fraction(1, 1),) + tuple(map(lambda _n: Fraction(0, 1), nodes[1:]))

    def _score_inst(inst: TwinInstance) -> float:
        return sum(map(lambda pair: float(pair[0]) * pair[1].eval_payload(inst.payload), zip(weights, nodes)))

    t_scores = tuple(map(_score_inst, targets))
    w_scores = tuple(map(_score_inst, twins))
    mid = 0.5 * (min(t_scores) + max(w_scores))
    thr = Fraction(mid).limit_denominator(quant_denom)
    return (weights, thr, min(t_scores) - max(w_scores))


def _format_linear_formula(nodes: Sequence[ExprNode], weights: Sequence[Fraction], thr: Fraction) -> str:
    nz = tuple(filter(lambda pair: pair[1] != 0, zip(nodes, weights)))
    if not nz:
        return f"0 >= {thr}"
    return " + ".join(map(lambda pair: f"({pair[1]})*{pair[0].to_formula()}", nz)) + f" >= {thr}"


def _build_candidate(
    cand_id: str,
    nodes: Tuple[ExprNode, ...],
    weights: Tuple[Fraction, ...],
    thr: Fraction,
    family_tag: str,
) -> CandidateInvariant:
    def _eval(inst: TwinInstance) -> float:
        return sum(map(lambda pair: float(pair[0]) * pair[1].eval_payload(inst.payload), zip(weights, nodes)))

    return CandidateInvariant(
        invariant_id=cand_id,
        title=_format_linear_formula(nodes, weights, thr),
        family_tag=family_tag,
        handle_tags=(),
        eval_score=_eval,
        threshold=float(thr),
        target_above_threshold=True,
    )


def _niche_key(nodes: Tuple[ExprNode, ...], verdict: TwinScreeningVerdict, threshold: float) -> Tuple[str, int]:
    """Behavioural foil-separation bitmask niche paired with complexity bucket."""
    bits = tuple(
        map(
            lambda pair: "1" if pair[1] < threshold else "0",
            sorted(verdict.twin_scores.items()),
        )
    )
    mask = "".join(bits[:16]) if bits else "NONE"
    total_nodes = sum(map(lambda n: n.node_count(), nodes))
    return (mask, 1 if total_nodes <= 3 else (2 if total_nodes <= 6 else 3))


def _multiscale_slope_bonus(cand: CandidateInvariant, sandbox: TwinWorldSandbox) -> float:
    targets = tuple(filter(lambda i: i.role == "target", sandbox.instances))
    twins = tuple(filter(lambda i: i.role == "adversarial_twin", sandbox.instances))
    if len(targets) < 2 or not twins:
        return 0.0
    min_scale = min(map(lambda i: i.scale, targets))
    max_scale = max(map(lambda i: i.scale, targets))
    small_t = tuple(map(cand.eval_score, filter(lambda i: i.scale == min_scale, targets)))
    large_t = tuple(map(cand.eval_score, filter(lambda i: i.scale == max_scale, targets)))
    twin_top = max(map(cand.eval_score, twins))
    slope = (min(large_t) - twin_top) - (min(small_t) - twin_top)
    return max(-2.0, min(2.0, 0.25 * slope))


@dataclass(frozen=True)
class MapElitesCell:
    """One elite invariant occupying a MAP-Elites `(primary_feature, complexity)` niche."""

    niche_key: Tuple[str, int]
    basis_nodes: Tuple[ExprNode, ...]
    weights: Tuple[Fraction, ...]
    threshold: Fraction
    formula: str
    fitness: float
    verdict: TwinScreeningVerdict

    def to_candidate(self, cand_id: str, family_tag: str = "cegis_evolved") -> CandidateInvariant:
        """Reconstruct a callable `CandidateInvariant` for Player-2 adversarial testing."""
        return _build_candidate(cand_id, self.basis_nodes, self.weights, self.threshold, family_tag)

    def to_dict(self) -> Dict[str, object]:
        """Serialise elite cell to a JSON-compatible dictionary."""
        return {
            "niche": [self.niche_key[0], self.niche_key[1]],
            "formula": self.formula,
            "weights": list(map(str, self.weights)),
            "threshold": str(self.threshold),
            "fitness": round(self.fitness, 6),
            "status": self.verdict.status,
            "min_separation_margin": round(self.verdict.min_separation_margin, 6),
            "largest_scale_margin": round(self.verdict.largest_scale_margin, 6),
            "champion_false_kills": self.verdict.champion_false_kills,
            "gauge_cheat_detected": self.verdict.gauge_cheat_detected,
        }


@dataclass(frozen=True)
class CegisRoundSummary:
    """Per-round telemetry for Player-1 evolution and Player-2 adversarial hunting."""

    round_index: int
    twin_count_start: int
    evaluated: int
    stage0_rejected: int
    surviving_elites: int
    counterexamples_added: int
    best_fitness: float
    best_formula: str

    def to_dict(self) -> Dict[str, object]:
        """Serialise round summary into a JSON-compatible dictionary."""
        return {
            "round_index": self.round_index,
            "twin_count_start": self.twin_count_start,
            "evaluated": self.evaluated,
            "stage0_rejected": self.stage0_rejected,
            "surviving_elites": self.surviving_elites,
            "counterexamples_added": self.counterexamples_added,
            "best_fitness": round(self.best_fitness, 6),
            "best_formula": self.best_formula,
        }


@dataclass(frozen=True)
class CegisEvolutionReport:
    """Aggregate report returned by `run_coevolutionary_cegis`."""

    profile: str
    domain: str
    initial_twin_count: int
    final_twin_count: int
    added_counterexample_ids: Tuple[str, ...]
    total_evaluated: int
    stage0_rejected: int
    rounds: Tuple[CegisRoundSummary, ...]
    survived_elites: Tuple[MapElitesCell, ...]
    best_holdout_margin: float

    def to_dict(self) -> Dict[str, object]:
        """Serialise full co-evolution report into a JSON-compatible dictionary."""
        return {
            "profile": self.profile,
            "domain": self.domain,
            "collatz_conjecture_closed": False,
            "initial_twin_count": self.initial_twin_count,
            "final_twin_count": self.final_twin_count,
            "added_counterexample_ids": list(self.added_counterexample_ids),
            "total_evaluated": self.total_evaluated,
            "stage0_rejected": self.stage0_rejected,
            "survived_count": len(self.survived_elites),
            "best_holdout_margin": round(self.best_holdout_margin, 6),
            "rounds": list(map(lambda r: r.to_dict(), self.rounds)),
            "survived_elites": list(map(lambda e: e.to_dict(), self.survived_elites)),
        }

    def to_json(self, indent: int = 2) -> str:
        """Render co-evolution report as indented JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _evaluate_basis(
    idx: int,
    nodes: Tuple[ExprNode, ...],
    sandbox: TwinWorldSandbox,
    forbidden: FrozenSet[str],
    max_depth: int,
    max_nodes: int,
    quant_denom: int,
) -> Optional[MapElitesCell]:
    if not all(map(lambda n: audit_ast_stage0(n, forbidden, max_depth, max_nodes).admissible, nodes)):
        return None
    weights, thr, _train_m = fit_exact_rational_combination(nodes, sandbox, quant_denom=quant_denom)
    cand = _build_candidate(f"cegis_{idx}", nodes, weights, thr, "cegis_evolved")
    verdict = sandbox.screen_candidate(cand)
    complexity = sum(map(lambda n: n.node_count(), nodes))
    all_scores = tuple(verdict.target_scores.values()) + tuple(verdict.twin_scores.values())
    span = (max(all_scores) - min(all_scores)) if all_scores else 1.0
    norm_margin = verdict.min_separation_margin / (span if span > 1e-9 else 1.0)
    slope_norm = _multiscale_slope_bonus(cand, sandbox) / (span if span > 1e-9 else 1.0)
    base_fit = norm_margin + 0.1 * slope_norm - 0.02 * float(complexity)
    fit = (base_fit + 10.0) if verdict.promoted_morphism_ready else (base_fit - 5.0 if verdict.gauge_cheat_detected else base_fit)
    return MapElitesCell(_niche_key(nodes, verdict, cand.threshold), nodes, weights, thr, cand.title, fit, verdict)


def _update_archive(
    archive: Dict[Tuple[str, int], MapElitesCell],
    cell: MapElitesCell,
) -> Dict[Tuple[str, int], MapElitesCell]:
    prev = archive.get(cell.niche_key)
    if prev is None or cell.fitness > prev.fitness:
        nxt = dict(archive)
        nxt[cell.niche_key] = cell
        return nxt
    return archive


def _propose_basis(
    rng: random.Random,
    archive: Dict[Tuple[str, int], MapElitesCell],
    allowed_features: Tuple[str, ...],
    max_basis: int,
    max_depth: int,
) -> Tuple[ExprNode, ...]:
    if (not archive) or (rng.random() < 0.35):
        n_terms = rng.randint(1, max_basis)
        return tuple(map(lambda _k: random_expr(rng, allowed_features, max_depth), range(n_terms)))
    parent = rng.choice(tuple(archive.values()))
    mutated = tuple(map(lambda n: mutate_expr(n, rng, allowed_features, max_depth), parent.basis_nodes))
    if rng.random() < 0.25 and len(mutated) < max_basis:
        return mutated + (random_expr(rng, allowed_features, max(1, max_depth - 1)),)
    if rng.random() < 0.20 and len(mutated) > 1:
        return mutated[:-1]
    return mutated


def run_coevolutionary_cegis(
    profile: str,
    sandbox: TwinWorldSandbox,
    allowed_features: Sequence[str],
    adversarial_hunter_fn: Optional[Callable[[CandidateInvariant, int], Tuple[TwinInstance, ...]]] = None,
    holdout_margin_fn: Optional[Callable[[CandidateInvariant], float]] = None,
    forbidden_features: FrozenSet[str] = DEFAULT_FORBIDDEN_FEATURES,
    generations_per_round: int = 20,
    n_rounds: int = 3,
    pop_size: int = 32,
    max_basis: int = 3,
    max_depth: int = 2,
    max_nodes: int = 9,
    quant_denom: int = 24,
    seed: int = 20270102,
) -> CegisEvolutionReport:
    """Run zero-quota MAP-Elites + exact `Fraction` CEGIS against an active adversary."""
    rng = random.Random(seed)
    feats = tuple(allowed_features)
    init_count = len(sandbox.instances)

    def _run_round(
        state: Tuple[TwinWorldSandbox, Dict[Tuple[str, int], MapElitesCell], Tuple[str, ...], int, int, Tuple[CegisRoundSummary, ...]],
        r_idx: int,
    ) -> Tuple[TwinWorldSandbox, Dict[Tuple[str, int], MapElitesCell], Tuple[str, ...], int, int, Tuple[CegisRoundSummary, ...]]:
        cur_sb, cur_arch, added_ids, tot_ev, tot_rej, summaries = state
        rescreened = tuple(
            filter(
                None,
                map(
                    lambda pair: _evaluate_basis(pair[0], pair[1].basis_nodes, cur_sb, forbidden_features, max_depth, max_nodes, quant_denom),
                    enumerate(cur_arch.values()),
                ),
            )
        )
        start_arch: Dict[Tuple[str, int], MapElitesCell] = functools.reduce(_update_archive, rescreened, {})

        def _gen_step(
            g_state: Tuple[Dict[Tuple[str, int], MapElitesCell], int, int],
            g_idx: int,
        ) -> Tuple[Dict[Tuple[str, int], MapElitesCell], int, int]:
            g_arch, g_ev, g_rej = g_state
            proposals = tuple(map(lambda _k: _propose_basis(rng, g_arch, feats, max_basis, max_depth), range(pop_size)))
            evals = tuple(
                map(
                    lambda pair: _evaluate_basis(
                        r_idx * 100000 + g_idx * 1000 + pair[0],
                        pair[1],
                        cur_sb,
                        forbidden_features,
                        max_depth,
                        max_nodes,
                        quant_denom,
                    ),
                    enumerate(proposals),
                )
            )
            rej_cnt = len(tuple(filter(lambda x: x is None, evals)))
            valid = tuple(filter(lambda x: x is not None, evals))
            return (functools.reduce(_update_archive, valid, g_arch), g_ev + len(proposals), g_rej + rej_cnt)  # type: ignore[arg-type]

        end_arch, r_ev, r_rej = functools.reduce(_gen_step, range(generations_per_round), (start_arch, 0, 0))
        survivors = tuple(
            sorted(filter(lambda c: c.verdict.promoted_morphism_ready, end_arch.values()), key=lambda c: c.fitness, reverse=True)
        )
        known_ids = frozenset(map(lambda i: i.instance_id, cur_sb.instances))
        new_ces = (
            functools.reduce(lambda acc, c: acc + adversarial_hunter_fn(c.to_candidate(f"r{r_idx}"), r_idx), survivors[:6], ())
            if (adversarial_hunter_fn is not None and survivors)
            else ()
        )
        new_tuple = tuple(
            dict(map(lambda inst: (inst.instance_id, inst), filter(lambda inst: inst.instance_id not in known_ids, new_ces))).values()
        )
        nxt_sb = TwinWorldSandbox(cur_sb.domain, f"{cur_sb.domain}_r{r_idx + 1}", cur_sb.instances + new_tuple) if new_tuple else cur_sb
        best_cell = max(end_arch.values(), key=lambda c: c.fitness) if end_arch else None
        r_sum = CegisRoundSummary(
            r_idx, len(cur_sb.instances), r_ev, r_rej, len(survivors), len(new_tuple),
            best_cell.fitness if best_cell is not None else 0.0,
            best_cell.formula if best_cell is not None else "",
        )
        return (nxt_sb, end_arch, added_ids + tuple(map(lambda i: i.instance_id, new_tuple)), tot_ev + r_ev, tot_rej + r_rej, summaries + (r_sum,))

    final_sb, final_arch, added_ids, tot_ev, tot_rej, summaries = functools.reduce(
        _run_round, range(n_rounds), (sandbox, {}, (), 0, 0, ())
    )
    final_survivors = tuple(
        sorted(
            filter(lambda c: final_sb.screen_candidate(c.to_candidate("final")).promoted_morphism_ready, final_arch.values()),
            key=lambda c: (c.verdict.largest_scale_margin, c.fitness),
            reverse=True,
        )
    )
    best_holdout = (
        max(map(lambda c: holdout_margin_fn(c.to_candidate("holdout")), final_survivors))
        if (holdout_margin_fn is not None and final_survivors)
        else (final_survivors[0].verdict.min_separation_margin if final_survivors else 0.0)
    )
    return CegisEvolutionReport(
        profile, sandbox.domain, init_count, len(final_sb.instances), added_ids,
        tot_ev, tot_rej, summaries, final_survivors[:12], best_holdout,
    )


__all__ = [
    "CegisEvolutionReport",
    "CegisRoundSummary",
    "DEFAULT_FORBIDDEN_FEATURES",
    "ExprNode",
    "MapElitesCell",
    "Stage0AstAudit",
    "audit_ast_stage0",
    "fit_exact_rational_combination",
    "run_coevolutionary_cegis",
]

# APAF Bioinformatics | cegis_evolve.py | Approved | 2027-01-02
