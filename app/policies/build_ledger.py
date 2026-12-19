import json
import math
import re
from collections.abc import Mapping
from typing import Any

from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    _is_non_empty_string,
    _is_strict_int,
)

KNOWN_BUILD_STAGES = ("analyse", "plan", "implement", "evaluate")
MAX_SUMMARY_LENGTH = 2000

REQUIRED_BUILD_FIELDS = {
    "product",
    "order_id",
    "stage",
    "harness",
    "model",
    "tokens",
    "cost",
    "time",
    "outcome",
    "commit",
}

REQUIRED_NON_EMPTY_STRING_FIELDS = (
    "product",
    "order_id",
    "stage",
    "harness",
    "model",
    "time",
    "outcome",
)

_COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,40}$")


class BuildLedgerValidationError(ValueError):
    """Raised when a build-ledger record fails schema or safety validation."""


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise BuildLedgerValidationError(
            f"{field_name} must be a non-empty string."
        )
    return value


def _validate_tokens(value: Any) -> int:
    if not _is_strict_int(value) or value < 0:
        raise BuildLedgerValidationError(
            "tokens must be a non-negative integer (booleans are not allowed)."
        )
    return value


def _validate_cost(value: Any) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise BuildLedgerValidationError(
            "cost must be a finite, non-negative number "
            "(booleans, NaN, and infinity are not allowed)."
        )
    return value


def _validate_commit(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _COMMIT_SHA_PATTERN.fullmatch(value):
        raise BuildLedgerValidationError(
            "commit must be None or a hexadecimal Git SHA of 7 to 40 characters."
        )
    return value


def _validate_mold_version(value: Any) -> int | None:
    if value is None:
        return None
    if not _is_strict_int(value) or value < 1:
        raise BuildLedgerValidationError(
            "mold_version must be an integer >= 1 "
            "(booleans are not allowed)."
        )
    return value


def validate_build_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a build-ledger record and return a detached JSON-safe copy."""

    if not isinstance(record, Mapping):
        raise BuildLedgerValidationError("Build record must be a mapping.")

    try:
        _ensure_no_forbidden_keys(record)
    except MoldValidationError as exc:
        raise BuildLedgerValidationError(str(exc)) from exc

    missing = sorted(REQUIRED_BUILD_FIELDS - set(record.keys()))
    if missing:
        raise BuildLedgerValidationError(
            f"Build record is missing required fields: {missing}."
        )

    for field_name in REQUIRED_NON_EMPTY_STRING_FIELDS:
        _require_non_empty_string(record.get(field_name), field_name)

    tokens = _validate_tokens(record.get("tokens"))
    cost = _validate_cost(record.get("cost"))
    commit = _validate_commit(record.get("commit"))

    normalized = dict(record)
    normalized["tokens"] = tokens
    normalized["cost"] = cost
    normalized["commit"] = commit

    if "mold_version" in normalized:
        normalized["mold_version"] = _validate_mold_version(
            normalized["mold_version"]
        )

    if "summary" in normalized and normalized["summary"] is not None:
        summary = normalized["summary"]
        if not isinstance(summary, str):
            raise BuildLedgerValidationError(
                "summary must be a string when provided."
            )
        if len(summary) > MAX_SUMMARY_LENGTH:
            raise BuildLedgerValidationError(
                f"summary must not exceed {MAX_SUMMARY_LENGTH} characters."
            )

    try:
        serialized = json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise BuildLedgerValidationError(
            f"Build record must be strictly JSON serializable: {exc}"
        ) from exc

    return json.loads(serialized)


def create_build_record(
    *,
    product: str,
    order_id: str,
    stage: str,
    harness: str,
    model: str,
    tokens: int,
    cost: int | float,
    virtual_now: str,
    outcome: str,
    commit: str | None = None,
    mold_version: int | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    """Create and validate a build-ledger record using caller virtual_now."""

    record: dict[str, Any] = {
        "product": product,
        "order_id": order_id,
        "stage": stage,
        "harness": harness,
        "model": model,
        "tokens": tokens,
        "cost": cost,
        "time": virtual_now,
        "outcome": outcome,
        "commit": commit,
    }
    if mold_version is not None:
        record["mold_version"] = mold_version
    if summary is not None:
        record["summary"] = summary

    return validate_build_record(record)
