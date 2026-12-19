import json
import logging
import os
import threading
from collections.abc import Callable, Mapping
from typing import Any

from app.config import ENV_MODEL_API_KEY, redact_secret
from app.contract import CONTRACT_VERSION
from app.order_store import orders
from app.policies.product_mold import _is_forbidden_secret_key
from app.services.delivery_channel import (
    DeliveryChannelNotConfiguredError,
    DeliveryDispatcher,
    DeliveryTransportError,
    dispatch_delivery,
)
from app.services.runtime_state import runtime_state

MAX_SUMMARY_LENGTH = 2000
VALID_DELIVERY_STATUSES = {"handled", "deferred", "rejected"}

OrderQueuedHook = Callable[[str], Any]

logger = logging.getLogger(__name__)
delivery_dispatcher: DeliveryDispatcher | None = None
order_queued_hook: OrderQueuedHook | None = None

_delivery_locks_guard = threading.Lock()
_delivery_locks: dict[tuple[str, str], threading.Lock] = {}


def describe() -> dict:
    """Return the Factory contract identity of this harness."""

    return {
        "contract_version": CONTRACT_VERSION,
        "name": "verified-delivery-harness",
        "version": "0.1.0",
    }


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_json_safe(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def _sanitize_world_for_persistence(world: Mapping[str, Any]) -> dict[str, Any]:
    """Strip secrets, tokens, and non-JSON runtime objects from world metadata."""

    sanitized: dict[str, Any] = {}
    for key, value in world.items():
        if not isinstance(key, str) or _is_forbidden_secret_key(key):
            continue
        if isinstance(value, Mapping):
            sanitized[key] = _sanitize_world_for_persistence(value)
        elif isinstance(value, list):
            cleaned_items = []
            for item in value:
                if isinstance(item, Mapping):
                    cleaned_items.append(
                        _sanitize_world_for_persistence(item)
                    )
                elif _is_json_safe(item):
                    cleaned_items.append(
                        json.loads(json.dumps(item, allow_nan=False))
                    )
            sanitized[key] = cleaned_items
        elif _is_json_safe(value):
            sanitized[key] = json.loads(json.dumps(value, allow_nan=False))
    return sanitized


def _extract_world_runtime_secret(
    world: Mapping[str, Any],
    key: str,
) -> str | None:
    value = world.get(key)
    if (
        isinstance(value, str)
        and bool(value.strip())
        and not any(ch in value for ch in ("\r", "\n", "\x00"))
    ):
        return value
    return None


def _matches_existing_order(
    existing_order: dict[str, Any],
    *,
    run_id: str,
    kind: str,
    client_name: str,
    request_text: str,
    world: dict[str, Any],
    virtual_now: str,
    product_id: str,
) -> bool:
    return (
        existing_order.get("run_id") == run_id
        and existing_order.get("kind") == kind
        and existing_order.get("client_name") == client_name
        and existing_order.get("request_text") == request_text
        and existing_order.get("world") == world
        and existing_order.get("virtual_now") == virtual_now
        and existing_order.get("product_id") == product_id
    )


def submit_order(
    order_id: str,
    run_id: str,
    kind: str,
    client_name: str,
    request_text: str,
    world: dict[str, Any],
    virtual_now: str,
    product_id: str | None = None,
    model_gateway: Any = None,
) -> dict:
    """Accept a Factory order without processing it twice."""

    required_values = {
        "order_id": order_id,
        "run_id": run_id,
        "client_name": client_name,
        "request_text": request_text,
        "virtual_now": virtual_now,
    }

    if any(not _is_non_empty_string(value) for value in required_values.values()):
        return {
            "accepted": False,
            "message": "One or more required fields are missing.",
        }

    if not isinstance(kind, str) or kind not in {"new_product", "change"}:
        return {
            "accepted": False,
            "message": "Unsupported order kind.",
        }

    if not isinstance(world, dict) or not world:
        return {
            "accepted": False,
            "message": "World information is missing.",
        }

    if kind == "change" and not _is_non_empty_string(product_id):
        return {
            "accepted": False,
            "message": "A product_id is required for a change order.",
        }

    resolved_product_id = (
        product_id if _is_non_empty_string(product_id) else order_id
    )
    persisted_world = _sanitize_world_for_persistence(world)

    result = {
        "accepted": True,
        "product_id": resolved_product_id,
        "message": "Order accepted for processing.",
    }

    order_record = {
        "order_id": order_id,
        "run_id": run_id,
        "kind": kind,
        "client_name": client_name,
        "request_text": request_text,
        "world": persisted_world,
        "virtual_now": virtual_now,
        "product_id": resolved_product_id,
        "state": "queued",
        "stage": "Order accepted",
        "release": None,
        "submit_result": result,
    }

    created, stored_order = orders.create_if_absent(order_id, order_record)
    if not created:
        if _matches_existing_order(
            stored_order,
            run_id=run_id,
            kind=kind,
            client_name=client_name,
            request_text=request_text,
            world=persisted_world,
            virtual_now=virtual_now,
            product_id=resolved_product_id,
        ):
            if (
                stored_order.get("state") in {"queued", "building"}
                and runtime_state.get(order_id) is None
            ):
                store_key = str(getattr(orders, "db_path", ""))
                runtime_state.register(
                    order_id,
                    factory_token=_extract_world_runtime_secret(
                        world, "factory_token"
                    ),
                    app_token=_extract_world_runtime_secret(world, "app_token"),
                    webhook_secret=_extract_world_runtime_secret(
                        world, "webhook_secret"
                    ),
                    model_gateway=model_gateway,
                    store_key=store_key,
                    replace_on_store_mismatch=True,
                )
                if (
                    stored_order.get("state") == "queued"
                    and order_queued_hook is not None
                ):
                    try:
                        order_queued_hook(order_id)
                    except Exception as exc:
                        ctx = runtime_state.get(order_id)
                        secrets = ctx.secret_values() if ctx is not None else ()
                        logger.warning(
                            "order_queued_hook failed for order_id=%s: %s",
                            order_id,
                            redact_secret(str(exc), secrets),
                        )
            return stored_order["submit_result"]

        return {
            "accepted": False,
            "message": "Order ID already exists with conflicting order details.",
        }

    store_key = str(getattr(orders, "db_path", ""))
    runtime_state.register(
        order_id,
        factory_token=_extract_world_runtime_secret(world, "factory_token"),
        app_token=_extract_world_runtime_secret(world, "app_token"),
        webhook_secret=_extract_world_runtime_secret(world, "webhook_secret"),
        model_gateway=model_gateway,
        store_key=store_key,
        replace_on_store_mismatch=True,
    )

    if order_queued_hook is not None:
        try:
            order_queued_hook(order_id)
        except Exception as exc:
            ctx = runtime_state.get(order_id)
            secrets = ctx.secret_values() if ctx is not None else ()
            logger.warning(
                "order_queued_hook failed for order_id=%s: %s",
                order_id,
                redact_secret(str(exc), secrets),
            )

    return result

def order_status(order_id: str) -> dict:
    """Return the current status of a submitted order."""

    order = orders.get(order_id)

    if order is None:
        return {
            "order_id": order_id,
            "state": "failed",
            "note": "Order not found.",
        }

    result = {
        "order_id": order_id,
        "state": order.get("state", "failed"),
    }

    stage = order.get("stage")
    if stage is not None:
        result["stage"] = stage

    release = order.get("release")
    if release is not None:
        result["release"] = str(release)

    note = order.get("note")
    if note is not None:
        result["note"] = note

    return result


def _get_delivery_lock(request_id: str) -> threading.Lock:
    db_key = str(getattr(orders, "db_path", ""))
    lock_key = (db_key, request_id)
    with _delivery_locks_guard:
        lock = _delivery_locks.get(lock_key)
        if lock is None:
            lock = threading.Lock()
            _delivery_locks[lock_key] = lock
        return lock


def _collect_delivery_secrets(
    product_id: str,
    live_release: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    secrets: list[str] = []
    candidate_order_ids: list[str] = []

    if isinstance(live_release, Mapping):
        rel_order_id = live_release.get("order_id")
        if _is_non_empty_string(rel_order_id):
            candidate_order_ids.append(rel_order_id)

    if _is_non_empty_string(product_id):
        candidate_order_ids.append(product_id)
        list_releases = getattr(orders, "list_release_records_by_product", None)
        if callable(list_releases):
            try:
                for record in list_releases(product_id):
                    if isinstance(record, Mapping):
                        rec_order_id = record.get("order_id")
                        if _is_non_empty_string(rec_order_id):
                            candidate_order_ids.append(rec_order_id)
            except Exception:
                pass

    for oid in dict.fromkeys(candidate_order_ids):
        ctx = runtime_state.get(oid)
        if ctx is not None:
            secrets.extend(ctx.secret_values())

    env_model_key = os.environ.get(ENV_MODEL_API_KEY)
    if isinstance(env_model_key, str) and env_model_key.strip():
        secrets.append(env_model_key)

    return tuple(dict.fromkeys(s for s in secrets if s))


def _invalid_delivery_response(
    request_id: Any,
    summary: str,
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "status": "rejected",
        "summary": summary[:MAX_SUMMARY_LENGTH],
    }
    if _is_non_empty_string(request_id):
        response["request_id"] = request_id
    return response


def _extract_live_version(live_release: Mapping[str, Any]) -> str | None:
    for key in ("version", "release", "served_by_version"):
        value = live_release.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def deliver(
    product_id: str,
    request_id: str,
    kind: str,
    virtual_now: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Route a Factory delivery request to a product's live release."""

    required_strings = (product_id, request_id, kind, virtual_now)
    if any(not _is_non_empty_string(value) for value in required_strings):
        return _invalid_delivery_response(
            request_id,
            "One or more required delivery fields are missing or invalid.",
        )

    if not isinstance(payload, dict):
        return _invalid_delivery_response(
            request_id,
            "Delivery payload must be a dictionary.",
        )

    try:
        json.dumps(payload)
    except (TypeError, ValueError):
        return _invalid_delivery_response(
            request_id,
            "Delivery payload must be JSON serializable.",
        )

    fingerprint = {
        "product_id": product_id,
        "kind": kind,
        "virtual_now": virtual_now,
        "payload": payload,
    }

    outcome, record = orders.claim_delivery(request_id, fingerprint)

    if outcome == "conflict":
        return {
            "request_id": request_id,
            "status": "rejected",
            "summary": "Request ID already exists with conflicting delivery details.",
        }

    if outcome == "existing" and record["status"] == "finalized":
        return record["response"]

    with _get_delivery_lock(request_id):
        current = orders.get_delivery(request_id)
        if current is not None and current["status"] == "finalized":
            return current["response"]

        live_release = orders.get_live_release(product_id)
        if live_release is None:
            response = {
                "request_id": request_id,
                "status": "rejected",
                "summary": "Product has no live release.",
            }
            orders.finalize_delivery(request_id, response)
            return response

        try:
            channel_result = dispatch_delivery(
                live_release,
                request_id,
                kind,
                virtual_now,
                payload,
                dispatcher=delivery_dispatcher,
            )
        except (DeliveryTransportError, TimeoutError) as exc:
            secrets = _collect_delivery_secrets(product_id, live_release)
            raw_detail = str(exc).strip() or "Delivery transport failed."
            safe_detail = (
                redact_secret(raw_detail, secrets).strip()
                or "Delivery transport failed."
            )
            return {
                "request_id": request_id,
                "status": "rejected",
                "summary": f"Transport failure: {safe_detail}"[:MAX_SUMMARY_LENGTH],
            }
        except DeliveryChannelNotConfiguredError as exc:
            return {
                "request_id": request_id,
                "status": "rejected",
                "summary": str(exc)[:MAX_SUMMARY_LENGTH],
            }

        if not isinstance(channel_result, Mapping):
            response = {
                "request_id": request_id,
                "status": "rejected",
                "summary": "Invalid response returned by live product channel.",
            }
            orders.finalize_delivery(request_id, response)
            return response

        business_status = channel_result.get("status")
        if (
            not isinstance(business_status, str)
            or business_status not in VALID_DELIVERY_STATUSES
        ):
            response = {
                "request_id": request_id,
                "status": "rejected",
                "summary": "Unsupported delivery status returned by live product.",
            }
            orders.finalize_delivery(request_id, response)
            return response

        response: dict[str, Any] = {
            "request_id": request_id,
            "status": business_status,
        }

        live_version = _extract_live_version(live_release)
        if live_version is not None:
            response["served_by_version"] = live_version

        if "summary" in channel_result:
            summary = channel_result["summary"]
            if not isinstance(summary, str):
                rejected_response = {
                    "request_id": request_id,
                    "status": "rejected",
                    "summary": (
                        "Delivery summary returned by live product "
                        "must be a string."
                    ),
                }
                orders.finalize_delivery(request_id, rejected_response)
                return rejected_response
            response["summary"] = summary[:MAX_SUMMARY_LENGTH]

        orders.finalize_delivery(request_id, response)
        return response
