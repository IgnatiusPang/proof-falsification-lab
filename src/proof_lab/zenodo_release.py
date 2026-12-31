"""Config-driven Git-archive packager, semver bumper, and Zenodo Concept-DOI publisher.

Packages strictly committed Git tree revisions via `git archive` (never dirty
working-tree files) and reads `ZENODO_TOKEN` / `ZENODO_SANDBOX_TOKEN` exclusively
from environment variables without ever printing or logging credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Dict, Optional, Tuple
import urllib.error
import urllib.request

EXCLUDE_DIRS = frozenset({".git", ".lake", ".worktrees", "__pycache__", "dist", "target"})
EXCLUDE_EXTS = frozenset({".DS_Store", ".c", ".dll", ".dylib", ".ilean", ".llbc", ".o", ".olean", ".pyc", ".so"})
EXCLUDE_NAMES = frozenset({".DS_Store", ".env"})


@dataclass(frozen=True)
class ZenodoConfig:
    """Immutable configuration holding repository paths and Zenodo Concept DOI details."""

    root_dir: Path
    repo_slug: str
    concept_recid: str = ""
    concept_doi: str = ""
    citations_path: Optional[Path] = None
    zenodo_json_path: Optional[Path] = None
    dist_dir: Optional[Path] = None
    use_sandbox: bool = False

    @property
    def host(self) -> str:
        """Return target Zenodo API host."""
        return "sandbox.zenodo.org" if self.use_sandbox else "zenodo.org"

    @property
    def eff_citations_path(self) -> Path:
        """Return resolved `CITATION.cff` path."""
        return self.citations_path if self.citations_path is not None else (self.root_dir / "CITATION.cff")

    @property
    def eff_zenodo_json_path(self) -> Path:
        """Return resolved `.zenodo.json` path."""
        return self.zenodo_json_path if self.zenodo_json_path is not None else (self.root_dir / ".zenodo.json")

    @property
    def eff_dist_dir(self) -> Path:
        """Return resolved `dist/` directory path."""
        return self.dist_dir if self.dist_dir is not None else (self.root_dir / "dist")


class VersionBumper:
    """Semantic version parsing, normalisation, and `CITATION.cff` / `.zenodo.json` bumper."""

    def __init__(self, config: ZenodoConfig) -> None:
        self._cfg = config

    @staticmethod
    def normalize_v_tag(version: str) -> str:
        """Return canonical `vX.Y.Z` label."""
        return f"v{version.strip().lstrip('v')}"

    @staticmethod
    def strip_v(version: str) -> str:
        """Return bare `X.Y.Z` semantic version string."""
        return version.strip().lstrip("v")

    @classmethod
    def bump_semver(cls, version: str, part: str) -> str:
        """Increment `major`, `minor`, or `patch` component of `X.Y.Z`."""
        parts = cls.strip_v(version).split(".")
        if len(parts) != 3 or not all(map(str.isdigit, parts)):
            raise ValueError(f"Expected semantic version X.Y.Z, got '{version}'")
        maj, mn, pt = int(parts[0]), int(parts[1]), int(parts[2])
        if part == "major":
            return f"{maj + 1}.0.0"
        if part == "minor":
            return f"{maj}.{mn + 1}.0"
        if part == "patch":
            return f"{maj}.{mn}.{pt + 1}"
        raise ValueError(f"Unknown bump part '{part}' (expected major|minor|patch)")

    def current_version(self) -> str:
        """Read current semantic version from `CITATION.cff`."""
        txt = self._cfg.eff_citations_path.read_text(encoding="utf-8")
        m = re.search(r'^version:\s*"?([^"\n]+)"?', txt, re.MULTILINE)
        if m is None:
            raise ValueError(f"Could not locate version field in {self._cfg.eff_citations_path}")
        return self.strip_v(m.group(1))

    def bump_files(self, part: str, release_date: Optional[str] = None) -> str:
        """Bump `CITATION.cff` and `.zenodo.json` (if present) and return the new `vX.Y.Z` tag."""
        new_ver = self.bump_semver(self.current_version(), part)
        v_tag = self.normalize_v_tag(new_ver)
        rel_date = release_date if release_date is not None else date.today().isoformat()

        cit_p = self._cfg.eff_citations_path
        cit_txt = cit_p.read_text(encoding="utf-8")
        cit_txt = re.sub(r'^version:\s*"?[^"\n]+"?', f'version: "{new_ver}"', cit_txt, count=1, flags=re.MULTILINE)
        cit_txt = re.sub(r'^date-released:\s*"?[^"\n]+"?', f'date-released: "{rel_date}"', cit_txt, count=1, flags=re.MULTILINE)
        if self._cfg.concept_doi:
            cit_txt = re.sub(
                r'^doi:\s*"?[^"\n]+"?',
                f'doi: "{self._cfg.concept_doi}"',
                cit_txt,
                count=1,
                flags=re.MULTILINE,
            )
        cit_p.write_text(cit_txt, encoding="utf-8")

        zj_p = self._cfg.eff_zenodo_json_path
        if zj_p.exists():
            data = json.loads(zj_p.read_text(encoding="utf-8"))
            data["version"] = v_tag
            zj_p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return v_tag


class GitArchivePackager:
    """Packages strictly committed Git refs into reproducible ZIP archives via `git archive`."""

    def __init__(self, config: ZenodoConfig) -> None:
        self._cfg = config

    def package(self, git_ref: str = "HEAD", version_tag: Optional[str] = None) -> Tuple[Path, int]:
        """Build ZIP archive from `git_ref` and return `(archive_path, file_count)`."""
        tag = version_tag if version_tag is not None else git_ref
        dist_dir = self._cfg.eff_dist_dir
        dist_dir.mkdir(parents=True, exist_ok=True)
        out_zip = dist_dir / f"{self._cfg.repo_slug}-{tag}.zip"
        ls_out = subprocess.check_output(
            ["git", "-C", str(self._cfg.root_dir), "ls-tree", "-r", "--name-only", git_ref],
            text=True,
        )
        kept = tuple(
            filter(
                lambda rel: (
                    rel
                    and not any(map(lambda part: part in EXCLUDE_DIRS, Path(rel).parts))
                    and Path(rel).name not in EXCLUDE_NAMES
                    and Path(rel).suffix not in EXCLUDE_EXTS
                ),
                ls_out.splitlines(),
            )
        )
        cmd = [
            "git",
            "-C",
            str(self._cfg.root_dir),
            "archive",
            "--format=zip",
            f"--prefix={self._cfg.repo_slug}-{tag}/",
            f"--output={out_zip}",
            git_ref,
            "--",
            *kept,
        ]
        subprocess.check_call(cmd)
        return (out_zip, len(kept))


class ZenodoPublisher:
    """Minimal stdlib REST API client for Zenodo Concept-DOI versioned depositions."""

    def __init__(self, config: ZenodoConfig, token: Optional[str] = None) -> None:
        self._cfg = config
        env_key = "ZENODO_SANDBOX_TOKEN" if config.use_sandbox else "ZENODO_TOKEN"
        self._token = token if token is not None else os.environ.get(env_key, "")

    def _headers(self, content_type: str = "application/json") -> Dict[str, str]:
        if not self._token:
            env_key = "ZENODO_SANDBOX_TOKEN" if self._cfg.use_sandbox else "ZENODO_TOKEN"
            raise RuntimeError(f"Missing Zenodo API token in environment variable {env_key}.")
        return {"Authorization": f"Bearer {self._token}", "Content-Type": content_type}

    def _request_json(self, method: str, url: str, payload: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Zenodo HTTP {exc.code} on {method} {url}: {err_body[:400]}") from exc

    def create_or_resume_draft(self, deposition_id: Optional[str] = None) -> Dict[str, object]:
        """Resume an existing draft by ID or create a new version draft under `concept_recid`."""
        base = f"https://{self._cfg.host}/api/deposit/depositions"
        if deposition_id:
            return self._request_json("GET", f"{base}/{deposition_id}")
        if self._cfg.concept_recid:
            items = self._request_json("GET", f"{base}?size=100")
            matching = tuple(
                filter(
                    lambda d: isinstance(d, dict) and str(d.get("conceptrecid", "")) == self._cfg.concept_recid,
                    items if isinstance(items, list) else (),
                )
            )
            published = tuple(filter(lambda d: bool(d.get("submitted")), matching))
            parent_id = (
                str(max(published, key=lambda d: int(d["id"]))["id"])
                if published
                else self._cfg.concept_recid
            )
            resp = self._request_json("POST", f"{base}/{parent_id}/actions/newversion")
            draft_url = str(resp["links"]["latest_draft"])  # type: ignore[index]
            return self._request_json("GET", draft_url)
        return self._request_json("POST", base, {})

    def delete_draft_files(self, draft_id: str, draft: Dict[str, object]) -> int:
        """Delete inherited files from a draft deposition before uploading a replacement archive."""
        raw_files = draft.get("files", ())
        files = tuple(raw_files) if isinstance(raw_files, (list, tuple)) else ()
        if not files:
            return 0
        base = f"https://{self._cfg.host}/api/deposit/depositions/{draft_id}"

        def _delete_one(fobj: object) -> None:
            if not isinstance(fobj, dict):
                return
            fid = fobj.get("id")
            links = fobj.get("links")
            self_url = links.get("self") if isinstance(links, dict) else None
            target = str(self_url) if self_url else f"{base}/files/{fid}"
            del_req = urllib.request.Request(target, headers=self._headers(), method="DELETE")
            with urllib.request.urlopen(del_req) as resp:
                _ = resp.read()

        _ = tuple(map(_delete_one, files))
        return len(files)

    def upload_and_publish(self, archive_path: Path, metadata: Dict[str, object], deposition_id: Optional[str] = None, publish: bool = False) -> Dict[str, object]:
        """Upload `archive_path`, update metadata, and optionally publish."""
        draft = self.create_or_resume_draft(deposition_id)
        draft_id = str(draft["id"])
        removed = self.delete_draft_files(draft_id, draft)
        base = f"https://{self._cfg.host}/api/deposit/depositions/{draft_id}"
        if removed:
            draft = self._request_json("GET", base)
        bucket_url = str(draft["links"]["bucket"])  # type: ignore[index]
        put_url = f"{bucket_url}/{archive_path.name}"
        put_req = urllib.request.Request(
            put_url,
            data=archive_path.read_bytes(),
            headers=self._headers("application/octet-stream"),
            method="PUT",
        )
        with urllib.request.urlopen(put_req) as resp:
            _ = resp.read()
        updated = self._request_json("PUT", base, {"metadata": metadata})
        if publish:
            return self._request_json("POST", f"{base}/actions/publish")
        return updated


__all__ = [
    "GitArchivePackager",
    "VersionBumper",
    "ZenodoConfig",
    "ZenodoPublisher",
]

# APAF Bioinformatics | zenodo_release.py | Approved | 2026-12-23
