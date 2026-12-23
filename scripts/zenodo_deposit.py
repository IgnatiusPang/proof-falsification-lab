#!/usr/bin/env python3
# Copyright (c) 2026 Ignatius Pang.
# SPDX-License-Identifier: Apache-2.0
"""Turnkey Zenodo Concept-DOI packaging, deposition, and git-push sync script.

Strictly loop-free (`map`/`filter` only; zero `for`/`while` loops or
comprehensions). Packages strictly committed Git revisions via `git archive`
under Concept RecID `25548622` (`10.5281/zenodo.25548622`).
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from proof_lab.zenodo_release import (  # noqa: E402
    GitArchivePackager,
    VersionBumper,
    ZenodoConfig,
    ZenodoPublisher,
)

REPO_SLUG = "proof-falsification-lab"
CONCEPT_RECID = "25548622"
CONCEPT_DOI = "10.5281/zenodo.25548622"
STRIP_META_KEYS = frozenset({"doi", "conceptdoi", "prereserve_doi"})


def make_config(sandbox: bool = False) -> ZenodoConfig:
    """Construct repository `ZenodoConfig`."""
    return ZenodoConfig(
        root_dir=ROOT_DIR,
        repo_slug=REPO_SLUG,
        concept_recid=CONCEPT_RECID,
        concept_doi=CONCEPT_DOI,
        use_sandbox=sandbox,
    )


def run_git(args: List[str], capture: bool = True) -> subprocess.CompletedProcess:
    """Run git in `ROOT_DIR` and abort on non-zero exit."""
    res = subprocess.run(
        ["git", "-C", str(ROOT_DIR), *args],
        capture_output=capture,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        print(f"Git error ({' '.join(args)}): {err}", file=sys.stderr)
        sys.exit(res.returncode or 1)
    return res


def load_metadata(cfg: ZenodoConfig, version_tag: str) -> Dict[str, object]:
    """Load `.zenodo.json`, strip reserved DOI keys, and attach version and date."""
    zj_path = cfg.eff_zenodo_json_path
    if not zj_path.exists():
        print(f"ERROR: Missing metadata file {zj_path}", file=sys.stderr)
        sys.exit(1)
    raw = json.loads(zj_path.read_text(encoding="utf-8"))
    meta: Dict[str, object] = dict(filter(lambda kv: kv[0] not in STRIP_META_KEYS, raw.items()))
    meta["version"] = VersionBumper.normalize_v_tag(version_tag)
    meta["publication_date"] = date.today().isoformat()
    return meta


def list_concept_depositions(cfg: ZenodoConfig, token: str) -> Tuple[Dict[str, object], ...]:
    """List existing depositions matching `cfg.concept_recid`."""
    url = f"https://{cfg.host}/api/deposit/depositions?size=100"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            items = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        print(f"Zenodo HTTP {exc.code} on GET {url}: {body}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(items, list):
        return ()
    return tuple(filter(lambda d: str(d.get("conceptrecid", "")) == cfg.concept_recid, items))


def resolve_token(sandbox: bool) -> str:
    """Read Zenodo Personal Access Token strictly from environment variables."""
    env_key = "ZENODO_SANDBOX_TOKEN" if sandbox else "ZENODO_TOKEN"
    token = os.environ.get(env_key, "")
    if not token:
        print(f"ERROR: Missing required environment variable {env_key}.", file=sys.stderr)
        sys.exit(1)
    return token


def run_deposition(args: argparse.Namespace) -> None:
    """Package committed `git_ref`, upload to Zenodo, and optionally publish."""
    cfg = make_config(sandbox=args.sandbox)
    bumper = VersionBumper(cfg)
    packager = GitArchivePackager(cfg)
    token = resolve_token(args.sandbox)
    publisher = ZenodoPublisher(cfg, token=token)
    v_tag = bumper.normalize_v_tag(args.version or bumper.current_version())

    deposition_id = str(args.deposition_id) if args.deposition_id else None
    if deposition_id is None:
        matching = list_concept_depositions(cfg, token)
        published = tuple(filter(lambda d: bool(d.get("submitted")), matching))
        drafts = tuple(filter(lambda d: not bool(d.get("submitted")), matching))
        if published:
            latest_pub = max(published, key=lambda d: int(d["id"]))
            pub_ver = str((latest_pub.get("metadata") or {}).get("version", ""))
            if bumper.strip_v(pub_ver) == bumper.strip_v(v_tag):
                print(
                    f"ZENODO_ALREADY_AT_VERSION: {v_tag} "
                    f"(concept_doi={cfg.concept_doi}, version_doi={latest_pub.get('doi')}, "
                    f"record_id={latest_pub.get('id')})"
                )
                return
        if drafts:
            deposition_id = str(max(drafts, key=lambda d: int(d["id"]))["id"])
        elif not published and not (args.initial_create or args.sandbox):
            print(
                f"ERROR: No existing deposition found for Concept RecID {cfg.concept_recid}. "
                "Refusing to create a stray Concept DOI without --initial-create.",
                file=sys.stderr,
            )
            sys.exit(1)
        elif not published:
            cfg = ZenodoConfig(
                root_dir=cfg.root_dir,
                repo_slug=cfg.repo_slug,
                concept_recid="",
                concept_doi=cfg.concept_doi,
                use_sandbox=cfg.use_sandbox,
            )
            publisher = ZenodoPublisher(cfg, token=token)

    archive_path, file_count = packager.package(git_ref=args.git_ref, version_tag=v_tag)
    size_kb = archive_path.stat().st_size / 1024.0
    print(f"Packaged {file_count} committed files from {args.git_ref} into {archive_path} ({size_kb:.1f} KiB)")

    metadata = load_metadata(cfg, v_tag)
    result = publisher.upload_and_publish(
        archive_path=archive_path,
        metadata=metadata,
        deposition_id=deposition_id,
        publish=bool(args.publish),
    )
    if args.publish:
        print(
            f"ZENODO_PUBLISHED: concept_recid={result.get('conceptrecid', cfg.concept_recid)} "
            f"concept_doi={result.get('conceptdoi', cfg.concept_doi)} "
            f"version_doi={result.get('doi', '')} "
            f"version={v_tag} record_id={result.get('id', '')} "
            f"submitted={result.get('submitted', '')}"
        )
    else:
        print(f"ZENODO_DRAFT_UPDATED: id={result.get('id', '')} version={v_tag}")


def run_sync_push(args: argparse.Namespace) -> None:
    """Tag HEAD if needed, push branch and tag to remote, and publish to Zenodo."""
    cfg = make_config(sandbox=args.sandbox)
    bumper = VersionBumper(cfg)
    v_tag = bumper.normalize_v_tag(args.version or bumper.current_version())
    head_sha = run_git(["rev-parse", "HEAD"]).stdout.strip()
    tag_check = subprocess.run(
        ["git", "-C", str(ROOT_DIR), "rev-parse", "-q", "--verify", f"refs/tags/{v_tag}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_check.returncode == 0:
        tag_sha = tag_check.stdout.strip()
        if tag_sha != head_sha:
            print(
                f"ERROR: Existing tag {v_tag} points to {tag_sha[:7]}, not HEAD {head_sha[:7]}.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        run_git(["tag", "-a", v_tag, "-m", f"Release {v_tag}"])
        print(f"Created annotated git tag {v_tag} on {head_sha[:7]}.")
    run_git(["push", args.remote, args.branch, v_tag], capture=False)
    sync_args = argparse.Namespace(
        version=v_tag,
        git_ref=v_tag,
        deposition_id=args.deposition_id,
        sandbox=args.sandbox,
        publish=True,
        initial_create=args.initial_create,
    )
    run_deposition(sync_args)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=f"Package, sync, and deposit {REPO_SLUG} on Zenodo.")
    parser.add_argument("--version", default=None, help="Target version label (defaults to CITATION.cff version).")
    parser.add_argument("--git-ref", default="HEAD", help="Committed Git ref to archive (default: HEAD).")
    parser.add_argument("--bump", choices=("patch", "minor", "major"), default=None, help="Bump version metadata and exit.")
    parser.add_argument("--package", action="store_true", help="Build archive under dist/ from --git-ref only.")
    parser.add_argument("--deposition-id", type=int, default=None, help="Explicit draft deposition ID to update.")
    parser.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org instead of production.")
    parser.add_argument("--publish", action="store_true", help="Publish deposition and mint permanent Version DOI.")
    parser.add_argument("--initial-create", action="store_true", help="Allow initial Concept DOI creation if absent.")
    parser.add_argument("--sync-push", action="store_true", help="Tag HEAD, push branch + tag, and publish to Zenodo.")
    parser.add_argument("--remote", default="origin", help="Git remote for --sync-push (default: origin).")
    parser.add_argument("--branch", default="main", help="Git branch for --sync-push (default: main).")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    cfg = make_config(sandbox=args.sandbox)
    if args.bump:
        new_tag = VersionBumper(cfg).bump_files(args.bump)
        print(f"Bumped version to {new_tag} (Concept DOI {cfg.concept_doi})")
        return
    if args.package:
        v_tag = VersionBumper.normalize_v_tag(args.version or VersionBumper(cfg).current_version())
        archive_path, file_count = GitArchivePackager(cfg).package(git_ref=args.git_ref, version_tag=v_tag)
        print(f"Packaged {file_count} committed files into {archive_path}")
        return
    if args.sync_push:
        run_sync_push(args)
        return
    run_deposition(args)


if __name__ == "__main__":
    main()

# APAF Bioinformatics | zenodo_deposit.py | Approved | 2026-12-23
