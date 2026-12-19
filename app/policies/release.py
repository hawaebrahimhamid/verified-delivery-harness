"""Pure release-payload validation and publication-state policy helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)

REQUIRED_RELEASE_KEYS = frozenset(
    {
        "product_id",
        "version",
        "repo_url",
        "commit_sha",
        "image_digest",
    }
)
OPTIONAL_RELEASE_KEYS = frozenset({"webhook_url", "endpoints", "notes"})
ALLOWED_RELEASE_KEYS = REQUIRED_RELEASE_KEYS | OPTIONAL_RELEASE_KEYS

REQUIRED_MARK_BUILD_COMPLETE_KEYS = frozenset({"version"})
OPTIONAL_MARK_BUILD_COMPLETE_KEYS = frozenset(
    {
        "product_id",
        "repo_url",
        "commit_sha",
        "image_digest",
        "webhook_url",
        "endpoints",
        "notes",
    }
)
ALLOWED_MARK_BUILD_COMPLETE_KEYS = (
    REQUIRED_MARK_BUILD_COMPLETE_KEYS | OPTIONAL_MARK_BUILD_COMPLETE_KEYS
)

REQUIRED_INTERNAL_RELEASE_KEYS = frozenset({"product_id", "version"})
OPTIONAL_INTERNAL_RELEASE_KEYS = frozenset(
    {
        "repo_url",
        "commit_sha",
        "image_digest",
        "webhook_url",
        "endpoints",
        "notes",
    }
)
ALLOWED_INTERNAL_RELEASE_KEYS = (
    REQUIRED_INTERNAL_RELEASE_KEYS | OPTIONAL_INTERNAL_RELEASE_KEYS
)

REQUIRED_CHANGE_RELEASE_KEYS = frozenset(
    {
        "product_id",
        "version",
    }
)
OPTIONAL_CHANGE_RELEASE_KEYS = frozenset(
    {
        "commit_sha",
        "repo_url",
        "image_digest",
        "webhook_url",
        "endpoints",
        "notes",
    }
)
ALLOWED_CHANGE_RELEASE_KEYS = (
    REQUIRED_CHANGE_RELEASE_KEYS | OPTIONAL_CHANGE_RELEASE_KEYS
)

PUBLICATION_PENDING = "publication_pending"
PUBLICATION_UNCERTAIN = "publication_uncertain"
PUBLICATION_PUBLISHED = "published"
PUBLICATION_FAILED = "failed"

PUBLICATION_STATUSES = frozenset(
    {
        PUBLICATION_PENDING,
        PUBLICATION_UNCERTAIN,
        PUBLICATION_PUBLISHED,
        PUBLICATION_FAILED,
    }
)
RECORDABLE_OUTCOME_STATUSES = frozenset(
    {
        PUBLICATION_UNCERTAIN,
        PUBLICATION_FAILED,
    }
)

_COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,64}$")
_IMAGE_DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-fA-F]{64}$")


class ReleaseValidationError(ValueError):
    """Raised when a release record or factory acceptance response is invalid."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise ReleaseValidationError(f"{field_name} must be a non-empty string.")
    return value


def _reject_control_or_padding(value: str, field_name: str) -> str:
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise ReleaseValidationError(
            f"{field_name} contains invalid control characters."
        )
    return value


def validate_commit_sha(commit_sha: Any, field_name: str = "commit_sha") -> str:
    """Validate a Git commit SHA of 7 to 64 hexadecimal characters."""

    if (
        not isinstance(commit_sha, str)
        or not _COMMIT_SHA_PATTERN.fullmatch(commit_sha)
    ):
        raise ReleaseValidationError(
            f"{field_name} must be a hexadecimal Git SHA of 7 to 64 characters."
        )
    return commit_sha


def validate_image_digest(
    image_digest: Any,
    field_name: str = "image_digest",
) -> str:
    """Validate an OCI/Docker image digest formatted as sha256:<64 hex chars>."""

    if (
        not isinstance(image_digest, str)
        or not _IMAGE_DIGEST_PATTERN.fullmatch(image_digest)
    ):
        raise ReleaseValidationError(
            f"{field_name} must match 'sha256:<64 hex chars>'."
        )
    return image_digest


def validate_http_url(url: Any, field_name: str) -> str:
    """Validate an HTTP or HTTPS URL with a valid hostname and no credentials."""

    _require_non_empty_string(url, field_name)
    _reject_control_or_padding(url, field_name)
    if url != url.strip():
        raise ReleaseValidationError(
            f"{field_name} must not have leading or trailing whitespace."
        )

    parsed = urlparse(url)
    hostname = parsed.hostname
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not hostname
        or any(ch.isspace() for ch in hostname)
    ):
        raise ReleaseValidationError(
            f"{field_name} must be a valid HTTP(S) URL with a hostname."
        )
    if parsed.username or parsed.password:
        raise ReleaseValidationError(
            f"{field_name} must not embed credentials."
        )
    return url


def _ensure_json_safe(value: Any, field_name: str) -> Any:
    try:
        serialized = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReleaseValidationError(
            f"{field_name} must be strictly JSON-serializable: {exc}"
        ) from exc
    return json.loads(serialized)


def _ensure_safe_structure(value: Any, field_name: str) -> None:
    try:
        _ensure_no_forbidden_keys(value, field_name)
    except MoldValidationError as exc:
        raise ReleaseValidationError(str(exc)) from exc


def validate_order_product_consistency(
    order_id: Any,
    release: Mapping[str, Any],
    order: Mapping[str, Any] | None = None,
    *,
    expected_product_id: str | None = None,
) -> tuple[str, str]:
    """Ensure order_id, optional order record, and release.product_id agree."""

    clean_order_id = _require_non_empty_string(order_id, "order_id")
    if not isinstance(release, Mapping):
        raise ReleaseValidationError("release must be a mapping.")

    release_product_id = _require_non_empty_string(
        release.get("product_id"),
        "release.product_id",
    )

    if expected_product_id is not None:
        clean_expected_product = _require_non_empty_string(
            expected_product_id,
            "expected_product_id",
        )
        if release_product_id != clean_expected_product:
            raise ReleaseValidationError(
                f"release.product_id ({release_product_id!r}) does not match "
                f"expected product_id ({clean_expected_product!r})."
            )

    if order is not None:
        if not isinstance(order, Mapping):
            raise ReleaseValidationError("order must be a mapping.")
        if "order_id" in order:
            record_order_id = _require_non_empty_string(
                order.get("order_id"),
                "order.order_id",
            )
            if record_order_id != clean_order_id:
                raise ReleaseValidationError(
                    f"order.order_id ({record_order_id!r}) does not match "
                    f"order_id ({clean_order_id!r})."
                )
        order_product_id = _require_non_empty_string(
            order.get("product_id"),
            "order.product_id",
        )
        if release_product_id != order_product_id:
            raise ReleaseValidationError(
                f"release.product_id ({release_product_id!r}) does not match "
                f"order.product_id ({order_product_id!r})."
            )

    return clean_order_id, release_product_id


def _validate_release_payload_with_keys(
    release: Any,
    *,
    required_keys: frozenset[str],
    allowed_keys: frozenset[str],
    require_deploy_artifacts: bool,
    require_product_id: bool = True,
    require_commit_sha: bool = True,
    expected_product_id: str | None = None,
    order_id: str | None = None,
    order: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(release, Mapping):
        raise ReleaseValidationError("release must be a mapping.")

    _ensure_safe_structure(release, "release")

    unknown_keys = sorted(set(release.keys()) - allowed_keys)
    if unknown_keys:
        raise ReleaseValidationError(
            f"release contains unexpected keys: {unknown_keys}."
        )

    missing_keys = sorted(required_keys - set(release.keys()))
    if missing_keys:
        raise ReleaseValidationError(
            f"release is missing required keys: {missing_keys}."
        )

    cleaned: dict[str, Any] = {
        "version": _require_non_empty_string(
            release.get("version"),
            "release.version",
        ),
    }

    has_product_id = "product_id" in release and release["product_id"] is not None
    if require_product_id or has_product_id:
        product_id = _require_non_empty_string(
            release.get("product_id"),
            "release.product_id",
        )
        if (
            order_id is not None
            or expected_product_id is not None
            or order is not None
        ):
            if order is not None and not isinstance(order, Mapping):
                raise ReleaseValidationError("order must be a mapping.")
            effective_order_id = (
                order_id
                if order_id is not None
                else (
                    order.get("order_id")
                    if order is not None and "order_id" in order
                    else "__order__"
                )
            )
            validate_order_product_consistency(
                effective_order_id,
                release,
                order=order,
                expected_product_id=expected_product_id,
            )
        cleaned["product_id"] = product_id

    if require_commit_sha or ("commit_sha" in release and release["commit_sha"] is not None):
        cleaned["commit_sha"] = validate_commit_sha(
            release.get("commit_sha"),
            "release.commit_sha",
        )

    if require_deploy_artifacts:
        cleaned["repo_url"] = validate_http_url(
            release.get("repo_url"),
            "release.repo_url",
        )
        cleaned["image_digest"] = validate_image_digest(
            release.get("image_digest"),
            "release.image_digest",
        )
    else:
        if "repo_url" in release and release["repo_url"] is not None:
            cleaned["repo_url"] = validate_http_url(
                release["repo_url"],
                "release.repo_url",
            )
        if "image_digest" in release and release["image_digest"] is not None:
            cleaned["image_digest"] = validate_image_digest(
                release["image_digest"],
                "release.image_digest",
            )

    if "webhook_url" in release:
        webhook_url = release["webhook_url"]
        if webhook_url is not None:
            cleaned["webhook_url"] = validate_http_url(
                webhook_url,
                "release.webhook_url",
            )

    if "endpoints" in release:
        endpoints = release["endpoints"]
        if endpoints is not None:
            if not isinstance(endpoints, (Mapping, list)):
                raise ReleaseValidationError(
                    "release.endpoints must be a mapping or list."
                )
            cleaned["endpoints"] = _ensure_json_safe(
                dict(endpoints) if isinstance(endpoints, Mapping) else endpoints,
                "release.endpoints",
            )

    if "notes" in release:
        notes = release["notes"]
        if notes is not None:
            if not isinstance(notes, str):
                raise ReleaseValidationError("release.notes must be a string.")
            cleaned["notes"] = notes

    return _ensure_json_safe(cleaned, "release")


def validate_release_payload(
    release: Any,
    *,
    expected_product_id: str | None = None,
    order_id: str | None = None,
    order: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a full artifact release record with product/repo/SHA/digest required."""

    return _validate_release_payload_with_keys(
        release,
        required_keys=REQUIRED_RELEASE_KEYS,
        allowed_keys=ALLOWED_RELEASE_KEYS,
        require_deploy_artifacts=True,
        expected_product_id=expected_product_id,
        order_id=order_id,
        order=order,
    )


def validate_internal_release_payload(
    release: Any,
    *,
    expected_product_id: str | None = None,
    order_id: str | None = None,
    order: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate internal persisted release metadata (product_id and version required)."""

    return _validate_release_payload_with_keys(
        release,
        required_keys=REQUIRED_INTERNAL_RELEASE_KEYS,
        allowed_keys=ALLOWED_INTERNAL_RELEASE_KEYS,
        require_deploy_artifacts=False,
        require_product_id=True,
        require_commit_sha=False,
        expected_product_id=expected_product_id,
        order_id=order_id,
        order=order,
    )


def validate_mark_build_complete_payload(
    release: Any,
    *,
    expected_product_id: str | None = None,
    order_id: str | None = None,
    order: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate outbound mark_build_complete payload per Week 2 Factory Contract."""

    return _validate_release_payload_with_keys(
        release,
        required_keys=REQUIRED_MARK_BUILD_COMPLETE_KEYS,
        allowed_keys=ALLOWED_MARK_BUILD_COMPLETE_KEYS,
        require_deploy_artifacts=False,
        require_product_id=False,
        require_commit_sha=False,
        expected_product_id=expected_product_id,
        order_id=order_id,
        order=order,
    )


def validate_change_release_payload(
    release: Any,
    *,
    expected_product_id: str | None = None,
    order_id: str | None = None,
    order: Mapping[str, Any] | None = None,
    parent_live_version: str | None = None,
    require_product_id: bool = True,
) -> dict[str, Any]:
    """Validate and return a clean, detached JSON-safe change-order release."""

    required_keys = (
        REQUIRED_CHANGE_RELEASE_KEYS
        if require_product_id
        else REQUIRED_MARK_BUILD_COMPLETE_KEYS
    )
    cleaned = _validate_release_payload_with_keys(
        release,
        required_keys=required_keys,
        allowed_keys=ALLOWED_CHANGE_RELEASE_KEYS,
        require_deploy_artifacts=False,
        require_product_id=require_product_id,
        require_commit_sha=False,
        expected_product_id=expected_product_id,
        order_id=order_id,
        order=order,
    )
    if parent_live_version is not None:
        clean_parent = _require_non_empty_string(
            parent_live_version,
            "parent_live_version",
        )
        if cleaned["version"] == clean_parent:
            raise ReleaseValidationError(
                f"release.version ({cleaned['version']!r}) must differ from "
                f"current live version ({clean_parent!r})."
            )
    return cleaned


def _reject_explicit_failure_indicators(detached: Mapping[str, Any]) -> None:
    if "ok" in detached and detached["ok"] is not True:
        raise ReleaseValidationError(
            "factory_response indicates failure via ok field."
        )
    if "accepted" in detached and detached["accepted"] is not True:
        raise ReleaseValidationError(
            "factory_response indicates failure via accepted field."
        )
    if "error" in detached and detached["error"] not in (None, "", False):
        raise ReleaseValidationError(
            "factory_response indicates failure via error field."
        )
    status = detached.get("status")
    if isinstance(status, str) and status.strip().lower() in {
        "failed",
        "rejected",
        "error",
        "denied",
    }:
        raise ReleaseValidationError(
            f"factory_response indicates failure via status={status!r}."
        )


def validate_factory_release_response(
    response: Any,
    *,
    expected_order_id: str,
    expected_product_id: str,
    expected_version: str,
) -> dict[str, Any]:
    """Validate the official mark_build_complete acceptance response."""

    clean_order_id = _require_non_empty_string(
        expected_order_id,
        "expected_order_id",
    )
    clean_product_id = _require_non_empty_string(
        expected_product_id,
        "expected_product_id",
    )
    clean_version = _require_non_empty_string(
        expected_version,
        "expected_version",
    )

    if not isinstance(response, Mapping):
        raise ReleaseValidationError("factory_response must be a mapping.")

    _ensure_safe_structure(response, "factory_response")
    detached = _ensure_json_safe(dict(response), "factory_response")

    for field_name, expected in (
        ("order_id", clean_order_id),
        ("product_id", clean_product_id),
        ("version", clean_version),
    ):
        actual = detached.get(field_name)
        if not _is_non_empty_string(actual):
            raise ReleaseValidationError(
                f"factory_response.{field_name} must be a non-empty string."
            )
        if actual != expected:
            raise ReleaseValidationError(
                f"factory_response.{field_name} ({actual!r}) does not match "
                f"expected ({expected!r})."
            )

    seq = detached.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise ReleaseValidationError(
            "factory_response.seq must be an integer."
        )

    repeat = detached.get("repeat")
    if not isinstance(repeat, bool):
        raise ReleaseValidationError(
            "factory_response.repeat must be a boolean."
        )

    return detached


def validate_change_factory_response(
    response: Any,
    *,
    expected_order_id: str,
    expected_version: str,
    expected_product_id: str | None = None,
) -> dict[str, Any]:
    """Validate the official report_change_live acceptance response."""

    clean_order_id = _require_non_empty_string(
        expected_order_id,
        "expected_order_id",
    )
    clean_version = _require_non_empty_string(
        expected_version,
        "expected_version",
    )
    clean_product_id = (
        _require_non_empty_string(expected_product_id, "expected_product_id")
        if expected_product_id is not None
        else None
    )

    if not isinstance(response, Mapping):
        raise ReleaseValidationError("factory_response must be a mapping.")

    _ensure_safe_structure(response, "factory_response")
    detached = _ensure_json_safe(dict(response), "factory_response")
    _reject_explicit_failure_indicators(detached)

    for field_name, expected in (
        ("order_id", clean_order_id),
        ("version", clean_version),
    ):
        actual = detached.get(field_name)
        if not _is_non_empty_string(actual):
            raise ReleaseValidationError(
                f"factory_response.{field_name} must be a non-empty string."
            )
        if actual != expected:
            raise ReleaseValidationError(
                f"factory_response.{field_name} ({actual!r}) does not match "
                f"expected ({expected!r})."
            )

    if clean_product_id is not None and "product_id" in detached:
        actual_product_id = detached.get("product_id")
        if not _is_non_empty_string(actual_product_id):
            raise ReleaseValidationError(
                "factory_response.product_id must be a non-empty string."
            )
        if actual_product_id != clean_product_id:
            raise ReleaseValidationError(
                f"factory_response.product_id ({actual_product_id!r}) does not "
                f"match expected ({clean_product_id!r})."
            )

    seq = detached.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise ReleaseValidationError(
            "factory_response.seq must be an integer."
        )

    if "repeat" in detached and not isinstance(detached["repeat"], bool):
        raise ReleaseValidationError(
            "factory_response.repeat must be a boolean."
        )

    return detached
