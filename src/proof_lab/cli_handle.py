"""CLI subcommand handlers for handle synthesis and `v0.4.0` open-shelf discovery.

Keeps `cli.py` modular (`< 350` lines) by housing `handle-synth`, `handle-ablation`,
`handle-redundancy`, `micro-synth`, `bridge-ladder`, `lit-spec`, `twin-sieve`,
and `auto-handle`.
"""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
from typing import Dict, Tuple

from .auto_handle import distil_from_twin_verdict
from .bridge_interp import build_bridge_ladders, get_bridge_ladder
from .domains.collatz_multiwall_twins import (
    build_plus1_mode1_positivity_sandbox,
    build_wall1c_multiscale_twin_sandbox,
    build_wall2_fixed_barrier_twin_sandbox,
    build_wall3_four_regime_twin_sandbox,
    run_multiwall_twin_calibration,
)
from .domains.collatz_seq_colgen import (
    run_mode2_seq_colgen_discovery,
    run_multiwall_farkas_subspace_audit,
    run_planted_seq_colgen_benchmark,
)
from .farkas_colgen import eliminate_feature_subspace
from .domains.collatz_plus1_evolve import (
    run_baby_b_asymmetric_majorant_coevolution,
    run_mode1_positivity_coevolution,
)
from .domains.collatz_twin_world import run_twin_calibration
from .domains.handle_benchmarks import (
    get_benchmark_context,
    list_benchmark_regime_ids,
    run_benchmark_suite,
    run_single_benchmark,
)
from .domains.handle_wall3 import build_measure_floor_morphisms, build_wall3_handles, build_wall3_regimes
from .domains.wall1c_micro import build_wall1c_micro_context
from .domains.wall2_micro import build_wall2_micro_context, build_wall2_micro_regimes
from .domains.wall3_micro import build_wall3_micro_context, build_wall3_micro_regimes
from .handle_corpus import parse_dead_end_catalogue, parse_wall3_family_ledger
from .handle_synth import HandleSynthesisEngine
from .handle_types import HandlePredicate, RegimeSpec
from .lit_compiler import (
    ExternalTheoremCard,
    build_calibration_theorem_cards,
    emit_literature_query_plans,
    test_card_against_regime,
)
from .micro_morphisms import synthesise_hybrid_bridges


def _resolve_micro_context(
    regime_id: str,
) -> Tuple[HandleSynthesisEngine, RegimeSpec, Tuple[HandlePredicate, ...]]:
    if regime_id == "wall1c_micro":
        return build_wall1c_micro_context()
    if regime_id in build_wall2_micro_regimes():
        return build_wall2_micro_context(regime_id)
    if regime_id in build_wall3_micro_regimes():
        return build_wall3_micro_context(regime_id)
    return get_benchmark_context(regime_id)


def list_micro_regime_ids() -> Tuple[str, ...]:
    """Return sorted tuple of all regimes supported by `micro-synth` and `lit-spec`."""
    return tuple(
        sorted(
            set(list_benchmark_regime_ids())
            | {"wall1c_micro"}
            | set(build_wall2_micro_regimes().keys())
            | set(build_wall3_micro_regimes().keys())
        )
    )


def _cmd_handle_synth(args: argparse.Namespace) -> int:
    if args.regime == "all":
        suite = run_benchmark_suite(max_len=args.max_len)
        payload = {
            "collatz_conjecture_closed": False,
            "wall3_q1_closed_ours": False,
            "regime_count": len(suite),
            "regimes": dict(map(lambda kv: (kv[0], kv[1].to_dict()), suite.items())),
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(run_single_benchmark(args.regime, max_len=args.max_len).to_json())
    return 0


def _cmd_handle_ablation(args: argparse.Namespace) -> int:
    report = run_single_benchmark(args.regime, max_len=args.max_len)
    payload: Dict[str, object] = {
        "regime_id": report.regime_id,
        "status": report.status,
        "total_type_valid_proved": report.total_type_valid_proved,
        "handle_only_survivors_proved": report.handle_only_survivors_proved,
        "sat_count": len(report.sat_pipelines),
        "ablation": list(map(lambda a: a.to_dict(), report.ablation)),
    }
    if args.ledger:
        split = parse_wall3_family_ledger(pathlib.Path(args.ledger), cutoff_de=args.cutoff_de)
        eng = HandleSynthesisEngine(build_measure_floor_morphisms())
        pre_recs = tuple(filter(lambda r: r.epoch == "pre_cutoff", split.records))
        curve = eng.chronological_information_curve(
            build_wall3_regimes()["p3_a1"],
            pre_recs,
            build_wall3_handles(),
            max_len=args.max_len,
            use_primary_handle_only=True,
        )
        payload["corpus_split"] = split.to_dict(include_records=False)
        payload["chronological_curve_summary"] = dict(filter(lambda kv: kv[0] != "steps", curve.items()))
    if args.catalogue:
        payload["catalogue_summary"] = parse_dead_end_catalogue(pathlib.Path(args.catalogue), cutoff_de=args.cutoff_de)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_handle_redundancy(args: argparse.Namespace) -> int:
    cand = tuple(filter(None, map(str.strip, args.candidate.split(","))))
    exist_arg = tuple(filter(None, map(str.strip, args.existing.split(","))))
    exist_ledger: Tuple[str, ...] = ()
    if args.ledger:
        split = parse_wall3_family_ledger(pathlib.Path(args.ledger), cutoff_de=args.cutoff_de)
        killed = tuple(filter(lambda r: r.is_killed, split.records))
        exist_ledger = tuple(
            sorted(
                frozenset(
                    sum(
                        map(lambda r: (r.primary_handle,) if args.primary_only else r.matched_handles, killed),
                        (),
                    )
                )
            )
        )
    eng, reg, handles = get_benchmark_context(args.regime)
    res = eng.check_redundancy_alarm(
        reg,
        candidate_handle_ids=cand,
        existing_handle_ids=exist_arg + exist_ledger,
        handles=handles,
        max_len=args.max_len,
    )
    print(json.dumps(res, indent=2))
    return 1 if bool(res["alarm_triggered"]) else 0


def _cmd_micro_synth(args: argparse.Namespace) -> int:
    eng, reg, handles = _resolve_micro_context(args.regime)
    rep = synthesise_hybrid_bridges(eng, reg, handles, max_len=args.max_len)
    print(rep.to_json())
    return 0


def _cmd_bridge_ladder(args: argparse.Namespace) -> int:
    print(get_bridge_ladder(args.regime).to_json())
    return 0


def _cmd_lit_spec(args: argparse.Namespace) -> int:
    eng, reg, handles = _resolve_micro_context(args.regime)
    if args.card:
        cards = build_calibration_theorem_cards()
        card = (
            cards[args.card]
            if args.card in cards
            else ExternalTheoremCard.from_dict(json.loads(pathlib.Path(args.card).read_text(encoding="utf-8")))
        )
        audit = test_card_against_regime(card, eng, reg, handles, max_len=args.max_len)
        print(json.dumps(audit.to_dict(), indent=2))
        return 0
    rep = eng.synthesise(reg, handles, max_len=args.max_len)
    plans = emit_literature_query_plans(rep, reg)
    payload = {
        "regime_id": reg.regime_id,
        "status": rep.status,
        "query_plan_count": len(plans),
        "query_plans": list(map(lambda p: p.to_dict(), plans)),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_twin_sieve(args: argparse.Namespace) -> int:
    print(run_multiwall_twin_calibration(args.domain).to_json())
    return 0


def _cmd_farkas_elim(args: argparse.Namespace) -> int:
    sb_map = {
        "collatz_plus1_mode1": build_plus1_mode1_positivity_sandbox,
        "collatz_wall1c_multiscale": build_wall1c_multiscale_twin_sandbox,
        "collatz_wall2": build_wall2_fixed_barrier_twin_sandbox,
        "collatz_wall3": build_wall3_four_regime_twin_sandbox,
    }
    if args.domain == "all":
        reps = run_multiwall_farkas_subspace_audit(degree=args.degree, force_stdlib=args.stdlib_only)
        print(json.dumps({"degree": args.degree, "reports": list(map(lambda r: r.to_dict(), reps))}, indent=2))
        return 0
    sb = sb_map[args.domain]()
    forb = frozenset(("c", "x0_den", "x0_num", "is_integer", "C_num", "D", "x0_float"))
    feats = tuple(
        sorted(
            functools.reduce(
                lambda acc, inst: acc
                | frozenset(
                    map(
                        lambda kv: kv[0],
                        filter(
                            lambda kv: isinstance(kv[1], (int, float))
                            and (not isinstance(kv[1], bool))
                            and (kv[0] not in forb),
                            inst.payload.items(),
                        ),
                    )
                ),
                sb.instances,
                frozenset(),
            )
        )
    )
    rep = eliminate_feature_subspace(sb, feats, degree=args.degree, force_stdlib=args.stdlib_only)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0


def _cmd_colgen_discover(args: argparse.Namespace) -> int:
    if args.profile == "planted_seq":
        rep = run_planted_seq_colgen_benchmark(
            rounds=args.rounds, evals_per_round=args.evals, seed=args.seed, force_stdlib=args.stdlib_only
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0
    if args.profile == "mode2_seq":
        rep = run_mode2_seq_colgen_discovery(
            cycles_receipt_path=args.cycles_json,
            rounds=args.rounds,
            evals_per_round=args.evals,
            seed=args.seed,
            force_stdlib=args.stdlib_only,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0
    reps_d1 = run_multiwall_farkas_subspace_audit(degree=1, force_stdlib=args.stdlib_only)
    reps_d2 = run_multiwall_farkas_subspace_audit(degree=2, force_stdlib=args.stdlib_only)
    payload = {
        "profile": "multiwall_audit",
        "collatz_conjecture_closed": False,
        "degree_1": list(map(lambda r: r.to_dict(), reps_d1)),
        "degree_2": list(map(lambda r: r.to_dict(), reps_d2)),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_cegis_evolve(args: argparse.Namespace) -> int:
    if args.profile == "mode1_positivity":
        rep = run_mode1_positivity_coevolution(
            generations=args.generations,
            rounds=args.rounds,
            pop_size=args.pop_size,
            seed=args.seed,
        )
        print(rep.to_json())
        return 0
    res = run_baby_b_asymmetric_majorant_coevolution(
        generations=args.generations,
        rounds=args.rounds,
        pop_size=args.pop_size,
        delta=args.delta,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_auto_handle(args: argparse.Namespace) -> int:
    batch = run_multiwall_twin_calibration(args.domain)
    reg_map = {
        "collatz_wall1c": "wall1c_micro",
        "collatz_wall1c_multiscale": "wall1c_micro",
        "collatz_wall2": "wall2_micro_eff",
        "collatz_wall3": "p5_twin",
        "collatz_plus1_mode1": "wall1c_micro",
        "erdos470": "erdos470_odd_weird",
    }
    reg_id = reg_map[args.domain]
    eng, reg, handles = _resolve_micro_context(reg_id)
    existing = tuple(filter(None, map(str.strip, args.existing.split(","))))
    decisions = tuple(
        map(
            lambda v: distil_from_twin_verdict(v, eng, reg, handles, existing).to_dict(),
            batch.verdicts,
        )
    )
    payload = {
        "domain": args.domain,
        "regime_id": reg_id,
        "existing_handles": list(existing),
        "decision_count": len(decisions),
        "decisions": list(decisions),
    }
    print(json.dumps(payload, indent=2))
    return 0


def register_handle_subcommands(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register all handle synthesis and `v0.4.0` open-shelf subcommands onto `sub`."""
    p_hs = sub.add_parser("handle-synth", help="Run inverse-obstruction proof-architecture synthesis")
    p_hs.add_argument("--regime", default="all", choices=("all",) + list_benchmark_regime_ids())
    p_hs.add_argument("--max-len", type=int, default=4)
    p_hs.set_defaults(func=_cmd_handle_synth)

    p_ha = sub.add_parser("handle-ablation", help="Run drop-one-handle ablation and optional corpus replay")
    p_ha.add_argument("--regime", default="p3_a1", choices=list_benchmark_regime_ids())
    p_ha.add_argument("--max-len", type=int, default=4)
    p_ha.add_argument("--ledger", default="")
    p_ha.add_argument("--catalogue", default="")
    p_ha.add_argument("--cutoff-de", type=int, default=623)
    p_ha.set_defaults(func=_cmd_handle_ablation)

    p_hr = sub.add_parser("handle-redundancy", help="Run 0-bit handle redundancy alarm on candidate handles")
    p_hr.add_argument("--regime", default="p3_a1", choices=list_benchmark_regime_ids())
    p_hr.add_argument("--candidate", required=True)
    p_hr.add_argument("--existing", default="")
    p_hr.add_argument("--ledger", default="")
    p_hr.add_argument("--cutoff-de", type=int, default=999999)
    p_hr.add_argument("--primary-only", action="store_true")
    p_hr.add_argument("--max-len", type=int, default=4)
    p_hr.set_defaults(func=_cmd_handle_redundancy)

    p_ms = sub.add_parser("micro-synth", help="Run fine-grained micro-morphism & 1-Bridge-Away hybrid synthesis")
    p_ms.add_argument("--regime", default="wall1c_micro", choices=list_micro_regime_ids())
    p_ms.add_argument("--max-len", type=int, default=6)
    p_ms.set_defaults(func=_cmd_micro_synth)

    p_bl = sub.add_parser("bridge-ladder", help="Emit quantitative stepping-stone ladder with PaperGate/Triage schemas")
    p_bl.add_argument("--regime", default="wall2_micro_eff", choices=tuple(sorted(build_bridge_ladders().keys())))
    p_bl.set_defaults(func=_cmd_bridge_ladder)

    p_ls = sub.add_parser("lit-spec", help="Emit literature query briefs or audit a caveat-aware theorem card")
    p_ls.add_argument("--regime", default="p5_twin", choices=list_micro_regime_ids())
    p_ls.add_argument("--card", default="", help="Calibration card ID or path to ExternalTheoremCard JSON")
    p_ls.add_argument("--max-len", type=int, default=6)
    p_ls.set_defaults(func=_cmd_lit_spec)

    twin_choices = (
        "collatz_wall1c",
        "collatz_wall1c_multiscale",
        "collatz_wall2",
        "collatz_wall3",
        "collatz_plus1_mode1",
        "erdos470",
    )
    p_ts = sub.add_parser("twin-sieve", help="Run exact Twin-World CEGIS calibration sandbox")
    p_ts.add_argument("--domain", default="collatz_wall1c", choices=twin_choices)

    p_ce = sub.add_parser("cegis-evolve", help="Run zero-quota co-evolutionary CEGIS discovery")
    p_ce.add_argument("--profile", default="mode1_positivity", choices=("mode1_positivity", "baby_b_halo"))
    p_ce.add_argument("--generations", type=int, default=25)
    p_ce.add_argument("--rounds", type=int, default=3)
    p_ce.add_argument("--pop-size", type=int, default=48)
    p_ce.add_argument("--delta", type=float, default=0.25)
    p_ce.add_argument("--seed", type=int, default=20270102)
    p_ce.set_defaults(func=_cmd_cegis_evolve)
    p_ts.set_defaults(func=_cmd_twin_sieve)

    p_fe = sub.add_parser("farkas-elim", help="Eliminate an entire linear or quadratic feature span via Farkas LP")
    p_fe.add_argument(
        "--domain",
        default="all",
        choices=("all", "collatz_plus1_mode1", "collatz_wall1c_multiscale", "collatz_wall2", "collatz_wall3"),
    )
    p_fe.add_argument("--degree", type=int, default=1, choices=(1, 2))
    p_fe.add_argument("--stdlib-only", action="store_true")
    p_fe.set_defaults(func=_cmd_farkas_elim)

    p_cg = sub.add_parser("colgen-discover", help="Run Farkas dual-guided column generation with sequence DSL")
    p_cg.add_argument("--profile", default="planted_seq", choices=("planted_seq", "mode2_seq", "multiwall_audit"))
    p_cg.add_argument("--rounds", type=int, default=4)
    p_cg.add_argument("--evals", type=int, default=180)
    p_cg.add_argument("--cycles-json", default="")
    p_cg.add_argument("--seed", type=int, default=20270102)
    p_cg.add_argument("--stdlib-only", action="store_true")
    p_cg.set_defaults(func=_cmd_colgen_discover)

    p_ah = sub.add_parser("auto-handle", help="Distil twin-world kills into 0-bit-gated HandleDecisions & DE skeletons")
    p_ah.add_argument("--domain", default="collatz_wall1c", choices=twin_choices)
    p_ah.add_argument("--existing", default="", help="Comma-separated already-active handle IDs")
    p_ah.set_defaults(func=_cmd_auto_handle)


__all__ = ["list_micro_regime_ids", "register_handle_subcommands"]

# APAF Bioinformatics | cli_handle.py | Approved | 2027-01-01
