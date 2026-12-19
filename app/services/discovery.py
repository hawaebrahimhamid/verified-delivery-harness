import json
from collections.abc import Callable, Mapping
from typing import Any

from app.order_store import OrderStore, orders
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    _validate_evidence,
)

MAX_QUESTION_LENGTH = 500
MAX_QUESTIONS_PER_ORDER = 60


class DiscoveryNotConfiguredError(Exception):
    """Raised when a discovery dispatcher is not configured."""


class DiscoveryValidationError(ValueError):
    """Raised when discovery inputs fail contract validation."""


class DiscoveryBudgetExceededError(ValueError):
    """Raised when an order exceeds the maximum discovery question budget."""


ViewDispatcher = Callable[[], Mapping[str, Any]]
AskPersonDispatcher = Callable[[str, str], str | Mapping[str, Any]]


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def unconfigured_view_dispatcher() -> Mapping[str, Any]:
    """Fail clearly when no discovery view dispatcher is configured."""

    raise DiscoveryNotConfiguredError(
        "No discovery view dispatcher is configured."
    )


def unconfigured_ask_person_dispatcher(
    persona_id: str,
    question: str,
) -> str | Mapping[str, Any]:
    """Fail clearly when no discovery ask_person dispatcher is configured."""

    raise DiscoveryNotConfiguredError(
        "No discovery ask_person dispatcher is configured."
    )


default_view_dispatcher: ViewDispatcher = unconfigured_view_dispatcher
default_ask_person_dispatcher: AskPersonDispatcher = (
    unconfigured_ask_person_dispatcher
)


def view(dispatcher: ViewDispatcher | None = None) -> Mapping[str, Any]:
    """Inspect the current run brief, people, virtual time, and phase."""

    active_dispatcher = (
        dispatcher if dispatcher is not None else default_view_dispatcher
    )
    return active_dispatcher()


def ask_person(
    persona_id: str,
    question: str,
    dispatcher: AskPersonDispatcher | None = None,
) -> str | Mapping[str, Any]:
    """Ask a stakeholder persona a bounded discovery question."""

    if not _is_non_empty_string(persona_id):
        raise DiscoveryValidationError(
            "persona_id must be a non-empty string."
        )

    if not _is_non_empty_string(question):
        raise DiscoveryValidationError(
            "question must be a non-empty string."
        )

    if len(question) > MAX_QUESTION_LENGTH:
        raise DiscoveryValidationError(
            f"question must not exceed {MAX_QUESTION_LENGTH} characters."
        )

    active_dispatcher = (
        dispatcher if dispatcher is not None else default_ask_person_dispatcher
    )
    return active_dispatcher(persona_id, question)


def ask_person_for_order(
    order_id: str,
    persona_id: str,
    question: str,
    *,
    store: OrderStore | None = None,
    dispatcher: AskPersonDispatcher | None = None,
    max_questions: int = MAX_QUESTIONS_PER_ORDER,
) -> str | Mapping[str, Any]:
    """Ask a stakeholder persona while atomically enforcing the per-order budget."""

    if not _is_non_empty_string(order_id):
        raise DiscoveryValidationError(
            "order_id must be a non-empty string."
        )
    if not _is_non_empty_string(persona_id):
        raise DiscoveryValidationError(
            "persona_id must be a non-empty string."
        )
    if not _is_non_empty_string(question):
        raise DiscoveryValidationError(
            "question must be a non-empty string."
        )
    if len(question) > MAX_QUESTION_LENGTH:
        raise DiscoveryValidationError(
            f"question must not exceed {MAX_QUESTION_LENGTH} characters."
        )

    active_dispatcher = (
        dispatcher if dispatcher is not None else default_ask_person_dispatcher
    )
    if active_dispatcher is unconfigured_ask_person_dispatcher:
        return active_dispatcher(persona_id, question)

    active_store = store if store is not None else orders
    try:
        active_store.reserve_discovery_question(
            order_id,
            max_questions=max_questions,
        )
    except ValueError as exc:
        raise DiscoveryBudgetExceededError(str(exc)) from exc

    return active_dispatcher(persona_id, question)


def _validate_evidence_entry(entry: dict[str, Any]) -> dict[str, Any]:
    try:
        _ensure_no_forbidden_keys(entry)
        validated = _validate_evidence([entry])
        serialized = json.dumps(validated[0], allow_nan=False)
    except (MoldValidationError, TypeError, ValueError) as exc:
        raise DiscoveryValidationError(
            f"Invalid discovery evidence: {exc}"
        ) from exc

    return json.loads(serialized)


def view_result_to_evidence(
    view_result: Mapping[str, Any],
    *,
    virtual_now: str,
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Convert a view() snapshot into an untrusted Product Mold evidence entry."""

    if not isinstance(view_result, Mapping):
        raise DiscoveryValidationError("view_result must be a mapping.")
    if not _is_non_empty_string(virtual_now):
        raise DiscoveryValidationError(
            "virtual_now must be a non-empty string."
        )

    try:
        _ensure_no_forbidden_keys(view_result)
        content = json.dumps(
            dict(view_result),
            sort_keys=True,
            allow_nan=False,
        )
    except (MoldValidationError, TypeError, ValueError) as exc:
        raise DiscoveryValidationError(
            f"view_result cannot be serialized safely: {exc}"
        ) from exc

    entry: dict[str, Any] = {
        "source_type": "view_snapshot",
        "persona_id": None,
        "question": None,
        "content": content,
        "captured_at_virtual": virtual_now,
        "trusted": False,
    }
    if evidence_id is not None:
        if not _is_non_empty_string(evidence_id):
            raise DiscoveryValidationError(
                "evidence_id must be a non-empty string."
            )
        entry["evidence_id"] = evidence_id

    return _validate_evidence_entry(entry)


def ask_person_reply_to_evidence(
    persona_id: str,
    question: str,
    reply: str | Mapping[str, Any],
    *,
    virtual_now: str,
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Convert an ask_person() reply into an untrusted Product Mold evidence entry."""

    if not _is_non_empty_string(persona_id):
        raise DiscoveryValidationError(
            "persona_id must be a non-empty string."
        )
    if not _is_non_empty_string(question):
        raise DiscoveryValidationError(
            "question must be a non-empty string."
        )
    if len(question) > MAX_QUESTION_LENGTH:
        raise DiscoveryValidationError(
            f"question must not exceed {MAX_QUESTION_LENGTH} characters."
        )
    if not _is_non_empty_string(virtual_now):
        raise DiscoveryValidationError(
            "virtual_now must be a non-empty string."
        )

    if isinstance(reply, str):
        content = reply
    elif isinstance(reply, Mapping):
        try:
            _ensure_no_forbidden_keys(reply)
            content = json.dumps(dict(reply), sort_keys=True, allow_nan=False)
        except (MoldValidationError, TypeError, ValueError) as exc:
            raise DiscoveryValidationError(
                f"reply cannot be serialized safely: {exc}"
            ) from exc
    else:
        raise DiscoveryValidationError(
            "reply must be a string or mapping."
        )

    entry: dict[str, Any] = {
        "source_type": "stakeholder_reply",
        "persona_id": persona_id,
        "question": question,
        "content": content,
        "captured_at_virtual": virtual_now,
        "trusted": False,
    }
    if evidence_id is not None:
        if not _is_non_empty_string(evidence_id):
            raise DiscoveryValidationError(
                "evidence_id must be a non-empty string."
            )
        entry["evidence_id"] = evidence_id

    return _validate_evidence_entry(entry)
