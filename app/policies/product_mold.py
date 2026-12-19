import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

VALID_ORDER_KINDS = {"new_product", "change"}
VALID_PROVENANCE = {"user_provided", "inferred_default"}
VALID_COMPLETENESS_STATUSES = {"incomplete", "ready_for_build"}
VALID_QUESTION_STATUSES = {"open", "answered"}
VALID_EVIDENCE_SOURCES = {
    "order_brief",
    "view_snapshot",
    "stakeholder_reply",
}
UNTRUSTED_EVIDENCE_SOURCES = {"order_brief", "stakeholder_reply"}

FORBIDDEN_SECRET_KEYS = {
    "model_gateway",
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "passphrase",
    "authorization",
    "relay_key",
    "credentials",
    "credential",
    "pat",
}

FORBIDDEN_CREDENTIAL_SUFFIXES = {
    "secret",
    "token",
    "password",
    "passwd",
    "passphrase",
    "pat",
    "credentials",
    "credential",
    "apikey",
    "apikeys",
}

FORBIDDEN_COMPOUND_SUFFIXES = {
    ("api", "key"),
    ("api", "keys"),
    ("access", "key"),
    ("secret", "key"),
    ("private", "key"),
    ("signing", "key"),
    ("encryption", "key"),
    ("relay", "key"),
    ("master", "key"),
    ("auth", "header"),
    ("authorization", "header"),
    ("model", "gateway"),
}

IMMUTABLE_CHANGE_DERIVATION_FIELDS = {
    "product_id",
    "version",
    "parent_version",
    "order_id",
    "order_kind",
    "created_at_virtual",
    "updated_at_virtual",
}

REQUIRED_MOLD_FIELDS = {
    "product_id",
    "version",
    "order_id",
    "order_kind",
    "parent_version",
    "created_at_virtual",
    "updated_at_virtual",
    "purpose",
    "scope_in",
    "scope_out",
    "capabilities",
    "workflows",
    "business_rules",
    "constraints",
    "services",
    "decisions",
    "success_measures",
    "acceptance_criteria",
    "evidence",
    "unresolved_questions",
    "completeness_status",
}


class MoldValidationError(ValueError):
    """Raised when a Product Mold fails schema, provenance, or safety validation."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise MoldValidationError(
            f"{field_name} must be a non-empty string."
        )
    return value


def _tokenize_key(key: str) -> list[str]:
    snake_cased = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip())
    return re.findall(r"[a-z0-9]+", snake_cased.lower())


def _is_forbidden_secret_key(key: str) -> bool:
    normalized = key.strip().lower()
    if normalized in FORBIDDEN_SECRET_KEYS:
        return True

    tokens = _tokenize_key(key)
    if not tokens:
        return False

    if tokens[-1] in FORBIDDEN_CREDENTIAL_SUFFIXES:
        return True

    if len(tokens) >= 2 and (tokens[-2], tokens[-1]) in FORBIDDEN_COMPOUND_SUFFIXES:
        return True

    return False


def _ensure_no_forbidden_keys(value: Any, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise MoldValidationError(
                    f"Mold mapping keys must be strings (at {path or 'root'})."
                )
            location = f"{path}.{key}" if path else key
            if _is_forbidden_secret_key(key):
                raise MoldValidationError(
                    f"Forbidden secret/runtime key {key!r} at {location}."
                )
            _ensure_no_forbidden_keys(item, location)
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _ensure_no_forbidden_keys(item, f"{path}[{idx}]")


def _validate_provenance_list(
    items: Any,
    *,
    field_name: str,
    required_str_keys: tuple[str, ...],
    required_str_list_keys: tuple[str, ...] = (),
    optional_bool_keys: tuple[str, ...] = (),
    optional_str_keys: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise MoldValidationError(f"{field_name} must be a list of objects.")

    validated: list[dict[str, Any]] = []
    for index, raw_item in enumerate(items):
        item_label = f"{field_name}[{index}]"
        if not isinstance(raw_item, Mapping):
            raise MoldValidationError(f"{item_label} must be a mapping.")

        provenance = raw_item.get("provenance")
        if provenance not in VALID_PROVENANCE:
            raise MoldValidationError(
                f"{item_label}.provenance must be one of "
                f"{sorted(VALID_PROVENANCE)}."
            )

        for key in required_str_keys:
            _require_non_empty_string(raw_item.get(key), f"{item_label}.{key}")

        for key in optional_str_keys:
            if key in raw_item and raw_item[key] is not None:
                _require_non_empty_string(raw_item[key], f"{item_label}.{key}")

        for key in required_str_list_keys:
            seq = raw_item.get(key)
            if not isinstance(seq, list) or any(
                not _is_non_empty_string(entry) for entry in seq
            ):
                raise MoldValidationError(
                    f"{item_label}.{key} must be a list of non-empty strings."
                )

        for key in optional_bool_keys:
            if key in raw_item and not isinstance(raw_item[key], bool):
                raise MoldValidationError(
                    f"{item_label}.{key} must be a boolean."
                )

        validated.append(dict(raw_item))

    return validated


def _validate_services(services: Any) -> list[dict[str, Any]]:
    if not isinstance(services, Sequence) or isinstance(services, (str, bytes)):
        raise MoldValidationError("services must be a list of objects.")

    validated: list[dict[str, Any]] = []
    for index, raw_service in enumerate(services):
        label = f"services[{index}]"
        if not isinstance(raw_service, Mapping):
            raise MoldValidationError(f"{label} must be a mapping.")
        _require_non_empty_string(
            raw_service.get("service_name"),
            f"{label}.service_name",
        )
        _require_non_empty_string(raw_service.get("role"), f"{label}.role")
        if "required" in raw_service and not isinstance(
            raw_service["required"], bool
        ):
            raise MoldValidationError(f"{label}.required must be a boolean.")
        validated.append(dict(raw_service))

    return validated


def _validate_evidence(evidence: Any) -> list[dict[str, Any]]:
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        raise MoldValidationError("evidence must be a list of objects.")

    validated: list[dict[str, Any]] = []
    for index, raw_entry in enumerate(evidence):
        label = f"evidence[{index}]"
        if not isinstance(raw_entry, Mapping):
            raise MoldValidationError(f"{label} must be a mapping.")

        source_type = raw_entry.get("source_type")
        if source_type not in VALID_EVIDENCE_SOURCES:
            raise MoldValidationError(
                f"{label}.source_type must be one of "
                f"{sorted(VALID_EVIDENCE_SOURCES)}."
            )

        if not isinstance(raw_entry.get("content"), str):
            raise MoldValidationError(f"{label}.content must be a string.")

        _require_non_empty_string(
            raw_entry.get("captured_at_virtual"),
            f"{label}.captured_at_virtual",
        )

        entry = dict(raw_entry)
        if "trusted" not in entry:
            entry["trusted"] = False
        elif not isinstance(entry["trusted"], bool):
            raise MoldValidationError(f"{label}.trusted must be a boolean.")

        if source_type in UNTRUSTED_EVIDENCE_SOURCES and entry["trusted"]:
            raise MoldValidationError(
                f"{label}.trusted must be False for untrusted source "
                f"{source_type!r}."
            )

        validated.append(entry)

    return validated


def _validate_unresolved_questions(questions: Any) -> list[dict[str, Any]]:
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise MoldValidationError(
            "unresolved_questions must be a list of objects."
        )

    validated: list[dict[str, Any]] = []
    for index, raw_q in enumerate(questions):
        label = f"unresolved_questions[{index}]"
        if not isinstance(raw_q, Mapping):
            raise MoldValidationError(f"{label} must be a mapping.")

        _require_non_empty_string(raw_q.get("question"), f"{label}.question")
        _require_non_empty_string(
            raw_q.get("raised_at_virtual"),
            f"{label}.raised_at_virtual",
        )

        if not isinstance(raw_q.get("blocking"), bool):
            raise MoldValidationError(f"{label}.blocking must be a boolean.")

        status = raw_q.get("status")
        if status not in VALID_QUESTION_STATUSES:
            raise MoldValidationError(
                f"{label}.status must be one of "
                f"{sorted(VALID_QUESTION_STATUSES)}."
            )

        validated.append(dict(raw_q))

    return validated


def validate_product_mold(mold: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a Product Mold and return a detached JSON-serializable copy."""

    if not isinstance(mold, Mapping):
        raise MoldValidationError("Product mold must be a mapping.")

    _ensure_no_forbidden_keys(mold)

    missing_fields = sorted(REQUIRED_MOLD_FIELDS - set(mold.keys()))
    if missing_fields:
        raise MoldValidationError(
            f"Product mold is missing required fields: {missing_fields}."
        )

    _require_non_empty_string(mold.get("product_id"), "product_id")
    _require_non_empty_string(mold.get("order_id"), "order_id")
    _require_non_empty_string(mold.get("purpose"), "purpose")
    _require_non_empty_string(
        mold.get("created_at_virtual"),
        "created_at_virtual",
    )
    _require_non_empty_string(
        mold.get("updated_at_virtual"),
        "updated_at_virtual",
    )

    order_kind = mold.get("order_kind")
    if order_kind not in VALID_ORDER_KINDS:
        raise MoldValidationError(
            f"order_kind must be one of {sorted(VALID_ORDER_KINDS)}."
        )

    version = mold.get("version")
    if not _is_strict_int(version) or version < 1:
        raise MoldValidationError(
            "version must be an integer >= 1 (booleans are not allowed)."
        )

    parent_version = mold.get("parent_version")
    if parent_version is not None:
        if (
            not _is_strict_int(parent_version)
            or parent_version < 1
            or parent_version >= version
        ):
            raise MoldValidationError(
                "parent_version must be an integer >= 1 and < version."
            )

    if order_kind == "change" and parent_version is None:
        raise MoldValidationError(
            "A change-order mold must specify parent_version."
        )

    if version == 1 and parent_version is not None:
        raise MoldValidationError(
            "Initial mold (version 1) cannot have a parent_version."
        )

    if version > 1 and parent_version is None:
        raise MoldValidationError(
            "Every mold version greater than 1 must specify parent_version."
        )

    completeness_status = mold.get("completeness_status")
    if completeness_status not in VALID_COMPLETENESS_STATUSES:
        raise MoldValidationError(
            "completeness_status must be one of "
            f"{sorted(VALID_COMPLETENESS_STATUSES)}."
        )

    validated_questions = _validate_unresolved_questions(
        mold.get("unresolved_questions")
    )
    has_open_blocking = any(
        q["blocking"] and q["status"] == "open" for q in validated_questions
    )
    if completeness_status == "ready_for_build" and has_open_blocking:
        raise MoldValidationError(
            "completeness_status cannot be 'ready_for_build' while blocking "
            "unresolved questions remain open."
        )

    normalized = dict(mold)
    normalized["scope_in"] = _validate_provenance_list(
        mold.get("scope_in"),
        field_name="scope_in",
        required_str_keys=("item",),
    )
    normalized["scope_out"] = _validate_provenance_list(
        mold.get("scope_out"),
        field_name="scope_out",
        required_str_keys=("item",),
    )
    normalized["capabilities"] = _validate_provenance_list(
        mold.get("capabilities"),
        field_name="capabilities",
        required_str_keys=("name", "description"),
        optional_str_keys=("id",),
    )
    normalized["workflows"] = _validate_provenance_list(
        mold.get("workflows"),
        field_name="workflows",
        required_str_keys=("name",),
        required_str_list_keys=("steps",),
        optional_str_keys=("trigger",),
    )
    normalized["business_rules"] = _validate_provenance_list(
        mold.get("business_rules"),
        field_name="business_rules",
        required_str_keys=("description",),
        optional_str_keys=("rule_id",),
        optional_bool_keys=("confirmed",),
    )
    normalized["constraints"] = _validate_provenance_list(
        mold.get("constraints"),
        field_name="constraints",
        required_str_keys=("description",),
    )
    normalized["services"] = _validate_services(mold.get("services"))
    normalized["decisions"] = _validate_provenance_list(
        mold.get("decisions"),
        field_name="decisions",
        required_str_keys=("topic", "choice", "reason"),
        optional_str_keys=("decision_id", "recorded_at_virtual"),
    )
    normalized["success_measures"] = _validate_provenance_list(
        mold.get("success_measures"),
        field_name="success_measures",
        required_str_keys=("measure",),
    )
    normalized["acceptance_criteria"] = _validate_provenance_list(
        mold.get("acceptance_criteria"),
        field_name="acceptance_criteria",
        required_str_keys=("description",),
        optional_str_keys=("criterion_id", "verification_method"),
    )
    normalized["evidence"] = _validate_evidence(mold.get("evidence"))
    normalized["unresolved_questions"] = validated_questions

    try:
        serialized = json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise MoldValidationError(
            f"Product mold must be strictly JSON serializable: {exc}"
        ) from exc

    return json.loads(serialized)


def create_product_mold(
    *,
    product_id: str,
    order_id: str,
    purpose: str,
    virtual_now: str,
    version: int = 1,
    order_kind: str = "new_product",
    parent_version: int | None = None,
    scope_in: Sequence[Mapping[str, Any]] = (),
    scope_out: Sequence[Mapping[str, Any]] = (),
    capabilities: Sequence[Mapping[str, Any]] = (),
    workflows: Sequence[Mapping[str, Any]] = (),
    business_rules: Sequence[Mapping[str, Any]] = (),
    constraints: Sequence[Mapping[str, Any]] = (),
    services: Sequence[Mapping[str, Any]] = (),
    decisions: Sequence[Mapping[str, Any]] = (),
    success_measures: Sequence[Mapping[str, Any]] = (),
    acceptance_criteria: Sequence[Mapping[str, Any]] = (),
    evidence: Sequence[Mapping[str, Any]] = (),
    unresolved_questions: Sequence[Mapping[str, Any]] = (),
    completeness_status: str = "incomplete",
) -> dict[str, Any]:
    """Create and validate a new Product Mold without side effects."""

    mold = {
        "product_id": product_id,
        "version": version,
        "order_id": order_id,
        "order_kind": order_kind,
        "parent_version": parent_version,
        "created_at_virtual": virtual_now,
        "updated_at_virtual": virtual_now,
        "purpose": purpose,
        "scope_in": list(scope_in),
        "scope_out": list(scope_out),
        "capabilities": list(capabilities),
        "workflows": list(workflows),
        "business_rules": list(business_rules),
        "constraints": list(constraints),
        "services": list(services),
        "decisions": list(decisions),
        "success_measures": list(success_measures),
        "acceptance_criteria": list(acceptance_criteria),
        "evidence": list(evidence),
        "unresolved_questions": list(unresolved_questions),
        "completeness_status": completeness_status,
    }
    return validate_product_mold(mold)


def derive_change_order_mold(
    base_mold: Mapping[str, Any],
    *,
    order_id: str,
    virtual_now: str,
    updates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive a new change-order mold version without mutating base_mold."""

    validated_base = validate_product_mold(base_mold)
    _require_non_empty_string(order_id, "order_id")
    _require_non_empty_string(virtual_now, "virtual_now")

    if order_id == validated_base["order_id"]:
        raise MoldValidationError(
            "A change-order mold must record a new order_id."
        )

    derived = json.loads(json.dumps(validated_base, allow_nan=False))

    if updates is not None:
        if not isinstance(updates, Mapping):
            raise MoldValidationError("updates must be a mapping.")
        _ensure_no_forbidden_keys(updates, "updates")

        disallowed = set(updates.keys()) & IMMUTABLE_CHANGE_DERIVATION_FIELDS
        if disallowed:
            raise MoldValidationError(
                "updates cannot override lineage/timestamp fields: "
                f"{sorted(disallowed)}."
            )

        unknown_fields = set(updates.keys()) - REQUIRED_MOLD_FIELDS
        if unknown_fields:
            raise MoldValidationError(
                f"updates contains unknown mold fields: {sorted(unknown_fields)}."
            )

        derived.update(updates)

    derived["version"] = validated_base["version"] + 1
    derived["parent_version"] = validated_base["version"]
    derived["order_id"] = order_id
    derived["order_kind"] = "change"
    derived["created_at_virtual"] = validated_base["created_at_virtual"]
    derived["updated_at_virtual"] = virtual_now

    return validate_product_mold(derived)
