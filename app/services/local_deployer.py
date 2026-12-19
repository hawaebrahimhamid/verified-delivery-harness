"""Minimal local deployment adapter for Week 2 Final 1 (non-OCI) releases."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)
from app.policies.release import ReleaseValidationError, validate_commit_sha
from app.services.repo_manager import RepoGitError, RepoPathError, RepositoryManager

DEFAULT_INITIAL_VERSION = "1.0.0"

_SEMVER_RE = re.compile(r"^(v?)(\d+)\.(\d+)\.(\d+)$")
_TWO_PART_RE = re.compile(r"^(v?)(\d+)\.(\d+)$")

VersionBumper = Callable[[str, Mapping[str, Any]], str]


class LocalDeployerError(RuntimeError):
    """Raised when LocalDeployer cannot build a valid, truthful release payload."""


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LocalDeployerError(f"{field_name} must be a non-empty string.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise LocalDeployerError(f"{field_name} contains control characters.")
    if value != value.strip():
        raise LocalDeployerError(
            f"{field_name} must not contain leading or trailing whitespace."
        )
    return value


def _bump_version_string(parent_version: str) -> str:
    """Internal default change-version incrementer (not a contract mandate)."""

    clean_parent = _require_non_empty_string(parent_version, "parent_live_version")
    match3 = _SEMVER_RE.match(clean_parent)
    if match3:
        prefix, major, minor, patch = match3.groups()
        return f"{prefix}{int(major)}.{int(minor)}.{int(patch) + 1}"

    match2 = _TWO_PART_RE.match(clean_parent)
    if match2:
        prefix, major, minor = match2.groups()
        return f"{prefix}{int(major)}.{int(minor)}.1"

    return f"{clean_parent}.1"


def _sanitize_optional_endpoints(endpoints: Any) -> dict[str, Any] | list[Any] | None:
    if endpoints is None:
        return None
    if not isinstance(endpoints, (Mapping, Sequence)) or isinstance(
        endpoints, (str, bytes, bytearray)
    ):
        raise LocalDeployerError("endpoints must be a mapping or sequence.")
    try:
        _ensure_no_forbidden_keys(endpoints, "endpoints")
        normalized = json.loads(json.dumps(endpoints, allow_nan=False))
    except (MoldValidationError, TypeError, ValueError) as exc:
        raise LocalDeployerError(
            f"endpoints must be JSON-serializable without secrets: {exc}"
        ) from exc
    if not isinstance(normalized, (dict, list)):
        raise LocalDeployerError("endpoints must normalize to a JSON object or list.")
    return normalized


class LocalDeployer:
    """Minimal synchronous local Deployer for ReleaseManager / OrderOrchestrator.

    Produces truthful Final 1 release metadata without inventing OCI image
    digests, remote repository URLs, webhook URLs, or commit SHAs.
    """

    def __init__(
        self,
        *,
        repo_manager: RepositoryManager | None = None,
        default_initial_version: str = DEFAULT_INITIAL_VERSION,
        version_bumper: VersionBumper | None = None,
        endpoints: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> None:
        if repo_manager is not None and not isinstance(repo_manager, RepositoryManager):
            raise LocalDeployerError(
                "repo_manager must be a RepositoryManager instance or None."
            )
        if version_bumper is not None and not callable(version_bumper):
            raise LocalDeployerError("version_bumper must be callable or None.")

        self.repo_manager = repo_manager
        self.default_initial_version = _require_non_empty_string(
            default_initial_version,
            "default_initial_version",
        )
        self.version_bumper = version_bumper
        self.endpoints = _sanitize_optional_endpoints(endpoints)

    def __call__(self, context: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(context, Mapping):
            raise LocalDeployerError("Deployment context must be a mapping.")

        product_id = _require_non_empty_string(
            context.get("product_id"),
            "context.product_id",
        )
        kind = context.get("kind")
        if kind not in {"new_product", "change"}:
            raise LocalDeployerError(
                f"Unsupported deployment order kind: {kind!r}."
            )

        if kind == "new_product":
            version = self.default_initial_version
        else:
            parent_live = context.get("parent_live_release")
            if not isinstance(parent_live, Mapping):
                raise LocalDeployerError(
                    "Change deployment requires parent_live_release."
                )
            parent_version = _require_non_empty_string(
                parent_live.get("version"),
                "context.parent_live_release.version",
            )
            if self.version_bumper is not None:
                candidate_version = self.version_bumper(parent_version, context)
                version = _require_non_empty_string(
                    candidate_version,
                    "bumped release version",
                )
            else:
                version = _bump_version_string(parent_version)

            if version == parent_version:
                raise LocalDeployerError(
                    f"Change release version ({version!r}) must differ from "
                    f"parent_live_version ({parent_version!r})."
                )

        release: dict[str, Any] = {
            "product_id": product_id,
            "version": version,
        }

        eval_record = context.get("evaluate_record")
        if eval_record is not None:
            if not isinstance(eval_record, Mapping):
                raise LocalDeployerError(
                    "context.evaluate_record must be a mapping when provided."
                )
            raw_commit = eval_record.get("commit")
            if raw_commit is not None:
                try:
                    verified_sha = validate_commit_sha(
                        raw_commit,
                        "evaluate_record.commit",
                    )
                except ReleaseValidationError as exc:
                    raise LocalDeployerError(str(exc)) from exc

                if self.repo_manager is not None:
                    try:
                        verified_sha = self.repo_manager.verify_commit_exists(
                            product_id,
                            verified_sha,
                        )
                    except (RepoPathError, RepoGitError) as exc:
                        raise LocalDeployerError(
                            f"Cannot verify evaluated commit in product repository: {exc}"
                        ) from exc

                release["commit_sha"] = verified_sha

        if self.endpoints is not None:
            release["endpoints"] = json.loads(json.dumps(self.endpoints))

        return release
