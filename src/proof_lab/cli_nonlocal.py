"""CLI subcommands for `proof-falsification-lab v0.7.0` non-local math lenses.

Exposes:
- `prooflab nonlocal-farkas --wall {all,wall1c,wall2,wall3} [--cycles-json ...] [--certtree-level-b 3]`
- `prooflab lll-mine --mode {all,benchmarks,wall1c,wall3} [--cycles-json ...]`
- `prooflab evolve-nonlocal --wall {wall1c,wall2,wall3} [--rounds 4] [--evals 120] [--seed 42]`
"""

from __future__ import annotations

import argparse
import json

from .neuro_symbolic_loop import (
    run_nonlocal_farkas_audit,
    run_nonlocal_lll_mode,
    run_nonlocal_map_elites_evolution,
)


def _cmd_nonlocal_farkas(args: argparse.Namespace) -> int:
    payload = run_nonlocal_farkas_audit(
        wall=args.wall,
        cycles_json=args.cycles_json,
        certtree_level_b=args.certtree_level_b,
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_lll_mine(args: argparse.Namespace) -> int:
    payload = run_nonlocal_lll_mode(mode=args.mode, cycles_json=args.cycles_json)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_evolve_nonlocal(args: argparse.Namespace) -> int:
    rep = run_nonlocal_map_elites_evolution(
        wall=args.wall,
        cycles_json=args.cycles_json,
        rounds=args.rounds,
        evals_per_round=args.evals,
        seed=args.seed,
    )
    print(json.dumps(rep.to_dict(), indent=2))
    return 0


def register_nonlocal_subcommands(sub: argparse._SubParsersAction) -> None:
    """Attach v0.7.0 non-local discovery subcommands to the `prooflab` parser."""
    p_nf = sub.add_parser("nonlocal-farkas", help="Run Farkas audits across all 3 non-local math lenses")
    p_nf.add_argument("--wall", choices=("all", "wall1c", "wall2", "wall3"), default="all")
    p_nf.add_argument("--cycles-json", default="")
    p_nf.add_argument("--certtree-level-b", type=int, default=3)
    p_nf.set_defaults(func=_cmd_nonlocal_farkas)

    p_lll = sub.add_parser("lll-mine", help="Mine exact rational nullspace and LLL integer relations")
    p_lll.add_argument("--mode", choices=("all", "benchmarks", "wall1c", "wall3"), default="all")
    p_lll.add_argument("--cycles-json", default="")
    p_lll.set_defaults(func=_cmd_lll_mine)

    p_ev = sub.add_parser("evolve-nonlocal", help="Run Farkas-guided MAP-Elites over non-local lens features")
    p_ev.add_argument("--wall", choices=("wall1c", "wall2", "wall3"), default="wall1c")
    p_ev.add_argument("--cycles-json", default="")
    p_ev.add_argument("--rounds", type=int, default=4)
    p_ev.add_argument("--evals", type=int, default=120)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.set_defaults(func=_cmd_evolve_nonlocal)


# APAF Bioinformatics | cli_nonlocal.py | Approved | 2027-01-02
