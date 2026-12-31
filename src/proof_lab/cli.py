"""Unified `prooflab` command-line interface."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, Optional, Sequence, Tuple

from .dead_end_ledger import DeadEndLedger, init_empty_catalogue
from .domains import (
    PAPER_GATE_PROFILES,
    build_heesch_foil_gate,
    build_measure_floor_morphisms,
    build_wall3_handles,
    build_wall3_regimes,
    get_benchmark_context,
    get_family_rules,
    get_paper_gates,
    list_benchmark_regime_ids,
    parse_heesch_sat_text,
    run_benchmark_suite,
    run_single_benchmark,
    verify_heesch_witness,
)
from .exact_algebra import TransferMatrixResolvent
from .handle_corpus import parse_dead_end_catalogue, parse_wall3_family_ledger
from .handle_synth import HandleSynthesisEngine
from .lean_auditor import LeanAuditConfig, LeanKernelAuditor
from .manuscript_auditor import ManuscriptAuditConfig, ManuscriptAuditor, audit_python_ast
from .paper_gate import PaperGateAuditor, PaperGateSubmission
from .zenodo_release import GitArchivePackager, VersionBumper, ZenodoConfig


def _parse_matrix(rows_spec: str) -> Tuple[Tuple[int, ...], ...]:
    row_strs = tuple(filter(None, map(str.strip, rows_spec.split(";"))))
    return tuple(map(lambda r: tuple(map(int, filter(None, map(str.strip, r.split(","))))), row_strs))


def _cmd_init_project(args: argparse.Namespace) -> int:
    target = pathlib.Path(args.dir).resolve()
    name = args.name if args.name else target.name
    (target / "probes").mkdir(parents=True, exist_ok=True)
    (target / "tests").mkdir(parents=True, exist_ok=True)
    init_empty_catalogue(target / "DEAD_ENDS_CATALOGUE.md", name)
    ws_path = target / "PAPER_GATE_WORKSHEET.md"
    if not ws_path.exists():
        gates = get_paper_gates(getattr(args, "profile", "default"))
        ws_path.write_text(PaperGateAuditor(gates).render_worksheet_markdown(), encoding="utf-8")
    rm_path = target / "README.md"
    if not rm_path.exists():
        rm_path.write_text(
            f"# {name}\n\n"
            f"Scaffolded with `proof-falsification-lab` (`prooflab init-project`).\n\n"
            f"## Workflow\n\n"
            f"1. Complete `PAPER_GATE_WORKSHEET.md` before writing any probe or proof code.\n"
            f"2. Implement falsification probes in `probes/` using `FoilGate` and `RapidTriageRunner`.\n"
            f"3. Record every falsified hypothesis permanently in `DEAD_ENDS_CATALOGUE.md`.\n"
            f"4. Audit Python code (`prooflab audit-ast probes tests`) and any Lean 4 tree (`prooflab audit-lean lean4`).\n\n"
            f"<!-- APAF Bioinformatics | README.md | Approved | 2026-12-21 -->\n",
            encoding="utf-8",
        )
    print(f"Initialised project scaffold at {target}")
    return 0


def _cmd_paper_gate(args: argparse.Namespace) -> int:
    auditor = PaperGateAuditor(get_paper_gates(getattr(args, "profile", "default")))
    if args.template:
        print(auditor.render_worksheet_markdown())
        return 0
    if not args.spec:
        print("Error: pass --template or --spec <submission.json>", file=sys.stderr)
        return 2
    data = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
    report = auditor.audit(PaperGateSubmission.from_dict(data))
    print(report.to_json())
    return 0 if report.verdict.value == "PASSED" else 1


def _cmd_dead_end(args: argparse.Namespace) -> int:
    ledger = DeadEndLedger(pathlib.Path(args.catalogue))
    if args.action == "next":
        print(ledger.next_id())
        return 0
    if args.action == "stats":
        rules = get_family_rules(getattr(args, "profile", "default"))
        print(ledger.format_taxonomy_markdown(rules))
        return 0
    if args.action == "sync":
        if not args.mirror:
            print("Error: --mirror PATH is required for 'sync'", file=sys.stderr)
            return 2
        res = ledger.check_mirror_sync(pathlib.Path(args.mirror))
        print(json.dumps(res, indent=2))
        return 0 if bool(res["in_sync"]) else 1
    return 2


def _cmd_heesch_verify(args: argparse.Namespace) -> int:
    raw = pathlib.Path(args.witness).read_text(encoding="utf-8")
    report = verify_heesch_witness(parse_heesch_sat_text(raw))
    print(report.to_json())
    return 0 if report.passed else 1


def _cmd_heesch_foils(args: argparse.Namespace) -> int:
    gate = build_heesch_foil_gate()
    payload = {
        "total_cases": len(gate.cases),
        "cases": list(
            map(
                lambda c: {
                    "name": c.name,
                    "family": c.family,
                    "expected_forbid": c.expected_forbid,
                    "is_primitive": c.is_primitive,
                    "tile": c.item.to_dict(),
                },
                gate.cases,
            )
        ),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_audit_ast(args: argparse.Namespace) -> int:
    paths = tuple(map(pathlib.Path, args.paths))
    errs = audit_python_ast(
        paths,
        max_lines=args.max_lines,
        forbid_em_dash=not args.allow_em_dash,
        watermark_token=args.watermark,
    )
    if errs:
        print(f"AST AUDIT FAILED ({len(errs)} issue(s)):")
        tuple(map(lambda e: print(f"  - {e}"), errs))
        return 1
    print(f"AST AUDIT PASSED: 0 issues across {len(args.paths)} path(s).")
    return 0


def _cmd_audit_lean(args: argparse.Namespace) -> int:
    cfg = LeanAuditConfig(
        lean_dir=pathlib.Path(args.lean_dir),
        max_file_lines=args.max_lines,
        warn_file_lines=args.warn_lines,
        axiom_log_path=pathlib.Path(args.axiom_log) if args.axiom_log else None,
    )
    auditor = LeanKernelAuditor(cfg)
    report = auditor.audit()
    payload: Dict[str, object] = report.to_dict()
    if args.cone:
        f_cnt, l_cnt = auditor.cone_stats(args.cone)
        payload["cone"] = {"target": args.cone, "files": f_cnt, "lines": l_cnt}
    print(json.dumps(payload, indent=2))
    return 0 if report.passed else 1


def _cmd_audit_manuscript(args: argparse.Namespace) -> int:
    cfg = ManuscriptAuditConfig(
        audited_files=tuple(map(pathlib.Path, args.files)),
        python_files=tuple(map(pathlib.Path, args.python_files)),
        dead_end_catalogue=pathlib.Path(args.catalogue) if args.catalogue else None,
        min_dpi=args.min_dpi,
        require_british_spelling=not args.allow_us_spelling,
        forbid_em_dash=not args.allow_em_dash,
        watermark_token=args.watermark,
        max_python_lines=args.max_py_lines,
    )
    report = ManuscriptAuditor(cfg).audit()
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


def _cmd_symbolic_matrix(args: argparse.Namespace) -> int:
    mat = _parse_matrix(args.rows)
    res = TransferMatrixResolvent.analyse(mat, label=args.label, n_terms=args.terms)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.exact_viols == 0 else 1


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
    report = run_single_benchmark(args.regime, max_len=args.max_len)
    print(report.to_json())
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
        payload["chronological_curve_summary"] = dict(
            filter(lambda kv: kv[0] != "steps", curve.items())
        )
    if args.catalogue:
        payload["catalogue_summary"] = parse_dead_end_catalogue(
            pathlib.Path(args.catalogue),
            cutoff_de=args.cutoff_de,
        )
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
                        map(
                            lambda r: (r.primary_handle,) if args.primary_only else r.matched_handles,
                            killed,
                        ),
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


def _cmd_zenodo(args: argparse.Namespace) -> int:
    cfg = ZenodoConfig(
        root_dir=pathlib.Path(args.root).resolve(),
        repo_slug=args.slug,
        concept_recid=args.concept_recid,
        concept_doi=args.concept_doi,
        use_sandbox=args.sandbox,
    )
    if args.bump:
        new_tag = VersionBumper(cfg).bump_files(args.bump)
        print(f"Bumped version to {new_tag}")
        return 0
    if args.package_only:
        zip_p, count = GitArchivePackager(cfg).package(git_ref=args.git_ref, version_tag=args.version)
        print(f"Packaged {count} committed files into {zip_p}")
        return 0
    print("Pass --bump <major|minor|patch> or --package-only.", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build top-level `argparse` parser for `prooflab`."""
    parser = argparse.ArgumentParser(
        prog="prooflab",
        description="Domain-agnostic falsification funnel, exact algebra, Lean 4 & manuscript audit engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    profiles = tuple(sorted(PAPER_GATE_PROFILES))

    p_init = sub.add_parser("init-project", help="Scaffold a new problem-agnostic falsification workspace")
    p_init.add_argument("dir", help="Target directory path")
    p_init.add_argument("--name", default="", help="Optional project name")
    p_init.add_argument("--profile", choices=profiles, default="default", help="Paper-gate profile")
    p_init.set_defaults(func=_cmd_init_project)

    p_gate = sub.add_parser("paper-gate", help="Audit a JSON submission or emit a blank 6-gate worksheet")
    p_gate.add_argument("--template", action="store_true", help="Print blank Markdown intake worksheet")
    p_gate.add_argument("--spec", default="", help="Path to JSON PaperGateSubmission file")
    p_gate.add_argument("--profile", choices=profiles, default="default", help="Gate profile (default or heesch)")
    p_gate.set_defaults(func=_cmd_paper_gate)

    p_de = sub.add_parser("dead-end", help="Manage a permanent DE-XXXX Markdown dead-end catalogue")
    p_de.add_argument("action", choices=("next", "stats", "sync"))
    p_de.add_argument("--catalogue", required=True, help="Path to primary DEAD_ENDS_CATALOGUE.md")
    p_de.add_argument("--mirror", default="", help="Path to mirror catalogue (for 'sync')")
    p_de.add_argument("--profile", choices=profiles, default="default", help="Taxonomy profile (default or heesch)")
    p_de.set_defaults(func=_cmd_dead_end)

    p_hv = sub.add_parser("heesch-verify", help="Verify a Heesch polyform and corona witness file (JSON or heesch-sat)")
    p_hv.add_argument("witness", help="Path to JSON or plain-text heesch-sat witness file")
    p_hv.set_defaults(func=_cmd_heesch_verify)

    p_hf = sub.add_parser("heesch-foils", help="Print canonical Heesch adversarial foils (H1..H5) and controls")
    p_hf.set_defaults(func=_cmd_heesch_foils)

    p_ast = sub.add_parser("audit-ast", help="Audit Python files for zero loops and hygiene")
    p_ast.add_argument("paths", nargs="+", help="Python files or directories")
    p_ast.add_argument("--max-lines", type=int, default=800, help="Per-file line ceiling")
    p_ast.add_argument("--allow-em-dash", action="store_true")
    p_ast.add_argument("--watermark", default=None)
    p_ast.set_defaults(func=_cmd_audit_ast)

    p_lean = sub.add_parser("audit-lean", help="Audit a Lean 4 source tree and optional axiom log")
    p_lean.add_argument("lean_dir", help="Path to Lean 4 project root")
    p_lean.add_argument("--axiom-log", default="", help="Path to #print axioms output log")
    p_lean.add_argument("--cone", default="", help="Optional relative .lean file for import-cone stats")
    p_lean.add_argument("--max-lines", type=int, default=1000)
    p_lean.add_argument("--warn-lines", type=int, default=800)
    p_lean.set_defaults(func=_cmd_audit_lean)

    p_ms = sub.add_parser("audit-manuscript", help="Audit Markdown/LaTeX files, figures, and Python scripts")
    p_ms.add_argument("--files", nargs="+", required=True)
    p_ms.add_argument("--python-files", nargs="*", default=())
    p_ms.add_argument("--catalogue", default="")
    p_ms.add_argument("--min-dpi", type=float, default=300.0)
    p_ms.add_argument("--allow-us-spelling", action="store_true")
    p_ms.add_argument("--allow-em-dash", action="store_true")
    p_ms.add_argument("--watermark", default=None)
    p_ms.add_argument("--max-py-lines", type=int, default=800)
    p_ms.set_defaults(func=_cmd_audit_manuscript)

    p_sym = sub.add_parser("symbolic-matrix", help="Analyse an integer transfer matrix via SymPy/exact series")
    p_sym.add_argument("--rows", required=True, help="Semicolon-separated rows, e.g. '1,1;1,0'")
    p_sym.add_argument("--label", default="matrix")
    p_sym.add_argument("--terms", type=int, default=8)
    p_sym.set_defaults(func=_cmd_symbolic_matrix)

    p_hs = sub.add_parser("handle-synth", help="Run inverse-obstruction proof-architecture synthesis")
    p_hs.add_argument(
        "--regime",
        default="all",
        choices=("all",) + list_benchmark_regime_ids(),
        help="Target regime identifier or 'all'",
    )
    p_hs.add_argument("--max-len", type=int, default=4, help="Maximum morphism pipeline length")
    p_hs.set_defaults(func=_cmd_handle_synth)

    p_ha = sub.add_parser("handle-ablation", help="Run drop-one-handle ablation and optional corpus replay")
    p_ha.add_argument("--regime", default="p3_a1", choices=list_benchmark_regime_ids())
    p_ha.add_argument("--max-len", type=int, default=4)
    p_ha.add_argument("--ledger", default="", help="Optional path to wall3_q1_family_ledger.json")
    p_ha.add_argument("--catalogue", default="", help="Optional path to DEAD_ENDS_AND_TREADMILL_CATALOGUE.md")
    p_ha.add_argument("--cutoff-de", type=int, default=623, help="Temporal train/test DE cutoff")
    p_ha.set_defaults(func=_cmd_handle_ablation)

    p_hr = sub.add_parser("handle-redundancy", help="Run 0-bit handle redundancy alarm on candidate handles")
    p_hr.add_argument("--regime", default="p3_a1", choices=list_benchmark_regime_ids())
    p_hr.add_argument("--candidate", required=True, help="Comma-separated candidate handle IDs")
    p_hr.add_argument("--existing", default="", help="Comma-separated already-active handle IDs")
    p_hr.add_argument("--ledger", default="", help="Optional wall3_q1_family_ledger.json to hydrate active handles")
    p_hr.add_argument("--cutoff-de", type=int, default=999999, help="DE cutoff when hydrating --ledger")
    p_hr.add_argument("--primary-only", action="store_true", help="Hydrate only primary handle per killed family")
    p_hr.add_argument("--max-len", type=int, default=4)
    p_hr.set_defaults(func=_cmd_handle_redundancy)

    p_zen = sub.add_parser("zenodo", help="Bump semver metadata or package committed Git archives")
    p_zen.add_argument("--root", default=".")
    p_zen.add_argument("--slug", default="research-project")
    p_zen.add_argument("--concept-recid", default="")
    p_zen.add_argument("--concept-doi", default="")
    p_zen.add_argument("--bump", choices=("major", "minor", "patch"), default="")
    p_zen.add_argument("--package-only", action="store_true")
    p_zen.add_argument("--git-ref", default="HEAD")
    p_zen.add_argument("--version", default=None)
    p_zen.add_argument("--sandbox", action="store_true")
    p_zen.set_defaults(func=_cmd_zenodo)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entrypoint for `prooflab` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


__all__ = ["build_parser", "main"]

# APAF Bioinformatics | cli.py | Approved | 2026-12-21
