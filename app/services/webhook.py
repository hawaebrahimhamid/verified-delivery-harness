"""Inbound webhook verification, deduplication, and safe event persistence."""

from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from app.order_store import OrderStore
from app.policies.webhook import (
    WEBHOOK_TOLERANCE_SECONDS,
    WebhookSignatureError,
    WebhookValidationError,
    extract_webhook_headers,
    verify_and_parse_webhook,
)

SUPPORTED_WEBHOOK_EVENT_TYPES = frozenset(
    {
        "approval.decided",
        "refund.settled",
    }
)

WebhookSecretResolver = Callable[
    [dict[str, Any]],
    str | Sequence[str] | None | Awaitable[str | Sequence[str] | None],
]
WebhookPostVerifyCallback = Callable[
    [dict[str, Any]],
    Any | Awaitable[Any],
]

_webhook_locks_guard = threading.Lock()
_webhook_locks: dict[tuple[str, str], threading.Lock] = {}


class WebhookNotConfiguredError(Exception):
    """Raised when no webhook secret resolver is configured."""


class WebhookCredentialError(WebhookSignatureError):
    """Raised when per-order webhook credentials are missing or unusable."""


class UnsupportedWebhookEventError(WebhookValidationError):
    """Raised when an incoming verified webhook uses an unsupported event type."""


class WebhookConflictError(ValueError):
    """Raised when an existing webhook_id is reused with a different payload."""


class WebhookStorageError(Exception):
    """Raised when persisting or finalizing a webhook event fails."""


class WebhookCallbackError(WebhookStorageError):
    """Raised when a post-verification webhook callback fails safely."""


def unconfigured_webhook_callback(event: dict[str, Any]) -> None:
    """Fail closed when post-verification callback enforcement is required."""

    raise WebhookNotConfiguredError(
        "No runtime webhook post-verification callback is configured."
    )


def unconfigured_webhook_secret_resolver(lookup: dict[str, Any]) -> None:
    """Fail closed when no runtime webhook secret resolver is configured."""

    raise WebhookNotConfiguredError(
        "No runtime webhook secret resolver is configured."
    )


def _get_webhook_lock(store: OrderStore, webhook_id: str) -> threading.Lock:
    lock_key = (str(getattr(store, "db_path", "")), webhook_id)
    with _webhook_locks_guard:
        lock = _webhook_locks.get(lock_key)
        if lock is None:
            lock = threading.Lock()
            _webhook_locks[lock_key] = lock
        return lock


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normalize_secrets(resolved: Any) -> list[str]:
    if resolved is None:
        return []
    if isinstance(resolved, str):
        return [resolved] if resolved.strip() else []
    if isinstance(resolved, Sequence) and not isinstance(
        resolved, (bytes, bytearray, str)
    ):
        secrets = [
            item for item in resolved if isinstance(item, str) and item.strip()
        ]
        if len(secrets) != len(resolved):
            raise WebhookCredentialError(
                "Resolved webhook credentials contain invalid entries."
            )
        return secrets
    raise WebhookCredentialError(
        "Resolved webhook credential must be a string or sequence of strings."
    )


def _scrub_secret_values(text: str, secrets: Sequence[str]) -> str:
    cleaned = text
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _extract_payload_order_id(payload: Mapping[str, Any]) -> str | None:
    top_clean: str | None = None
    if "order_id" in payload and payload["order_id"] is not None:
        raw_top = payload["order_id"]
        if not _is_non_empty_string(raw_top):
            raise WebhookValidationError(
                "Webhook payload 'order_id' must be a non-empty string."
            )
        top_clean = raw_top.strip()

    data_clean: str | None = None
    data = payload.get("data")
    if isinstance(data, Mapping) and "order_id" in data and data["order_id"] is not None:
        raw_data = data["order_id"]
        if not _is_non_empty_string(raw_data):
            raise WebhookValidationError(
                "Webhook payload 'data.order_id' must be a non-empty string."
            )
        data_clean = raw_data.strip()

    if top_clean is not None and data_clean is not None and top_clean != data_clean:
        raise WebhookValidationError(
            "Webhook payload top-level 'order_id' disagrees with 'data.order_id'."
        )

    return top_clean if top_clean is not None else data_clean


class WebhookService:
    """Verify, validate, deduplicate, and persist inbound Halden Trail webhooks."""

    def __init__(
        self,
        store: OrderStore,
        secret_resolver: WebhookSecretResolver | None = None,
        *,
        tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
        post_verify_callback: WebhookPostVerifyCallback | None = None,
        require_post_verify_callback: bool = False,
    ) -> None:
        if post_verify_callback is not None and not callable(post_verify_callback):
            raise ValueError("post_verify_callback must be callable or None.")
        self.store = store
        self.secret_resolver = (
            secret_resolver
            if secret_resolver is not None
            else unconfigured_webhook_secret_resolver
        )
        self.tolerance_seconds = tolerance_seconds
        self.post_verify_callback = post_verify_callback
        self.require_post_verify_callback = bool(require_post_verify_callback)

    async def handle_webhook(
        self,
        *,
        raw_body: bytes,
        headers: Mapping[str, Any],
        now_epoch: int | float,
        order_id: str | None = None,
        virtual_now: str | None = None,
    ) -> dict[str, Any]:
        """Verify raw webhook request and persist supported Factory Contract events."""

        if not isinstance(raw_body, bytes):
            raise WebhookValidationError("raw_body must be bytes.")

        if order_id is not None and not _is_non_empty_string(order_id):
            raise WebhookValidationError("order_id must be a non-empty string.")
        clean_route_order_id = (
            order_id.strip() if isinstance(order_id, str) else None
        )

        if virtual_now is not None and not _is_non_empty_string(virtual_now):
            raise WebhookValidationError(
                "virtual_now must be a non-empty string."
            )

        if self.secret_resolver is unconfigured_webhook_secret_resolver:
            unconfigured_webhook_secret_resolver({})
        if self.require_post_verify_callback and self.post_verify_callback is None:
            unconfigured_webhook_callback({})

        extracted_headers = extract_webhook_headers(headers)

        lookup_context = {
            "order_id": clean_route_order_id,
            "webhook_id": extracted_headers["webhook-id"],
            "webhook_timestamp": extracted_headers["webhook-timestamp"],
        }

        try:
            resolved_secret = self.secret_resolver(lookup_context)
            if inspect.isawaitable(resolved_secret):
                resolved_secret = await resolved_secret
        except WebhookNotConfiguredError:
            raise
        except WebhookCredentialError:
            raise
        except Exception:
            raise WebhookCredentialError(
                "Failed to resolve runtime webhook secret."
            ) from None

        secrets = _normalize_secrets(resolved_secret)
        if not secrets:
            raise WebhookCredentialError(
                "No runtime webhook secret available for this request."
            )

        verified_event: dict[str, Any] | None = None
        last_signature_error: WebhookSignatureError | None = None
        for candidate_secret in secrets:
            try:
                verified_event = verify_and_parse_webhook(
                    raw_body=raw_body,
                    headers=headers,
                    secret=candidate_secret,
                    now_epoch=now_epoch,
                    tolerance_seconds=self.tolerance_seconds,
                )
                break
            except WebhookSignatureError as exc:
                last_signature_error = exc
                continue

        if verified_event is None:
            assert last_signature_error is not None
            raise WebhookSignatureError(
                _scrub_secret_values(str(last_signature_error), secrets)
            ) from None

        event_type = verified_event["event_type"]
        if event_type not in SUPPORTED_WEBHOOK_EVENT_TYPES:
            raise UnsupportedWebhookEventError(
                f"Unsupported webhook event type {event_type!r}."
            )

        payload = verified_event["payload"]
        payload_order_id = _extract_payload_order_id(payload)
        if (
            clean_route_order_id is not None
            and payload_order_id is not None
            and payload_order_id != clean_route_order_id
        ):
            raise WebhookValidationError(
                "Webhook payload order_id does not match requested order_id."
            )

        effective_order_id = (
            clean_route_order_id
            if clean_route_order_id is not None
            else payload_order_id
        )
        webhook_id = verified_event["webhook_id"]
        result: dict[str, Any] = {
            "accepted": True,
            "webhook_id": webhook_id,
            "event_type": event_type,
            "order_id": effective_order_id,
            "status": "recorded",
            "trusted": False,
        }

        with _get_webhook_lock(self.store, webhook_id):
            try:
                outcome, record = self.store.record_webhook_event(
                    webhook_id,
                    event_type=event_type,
                    payload=payload,
                    result=result,
                    order_id=effective_order_id,
                    received_at_virtual=virtual_now,
                    status="recorded",
                )
            except Exception as exc:
                safe_msg = _scrub_secret_values(str(exc), secrets)
                raise WebhookStorageError(
                    f"Failed to record webhook event: {safe_msg}"
                ) from None

            if outcome == "conflict":
                raise WebhookConflictError(
                    f"Webhook ID {webhook_id!r} already exists with a "
                    "different payload."
                )

            if outcome == "existing":
                if record["status"] == "in_flight" or record["result"] is None:
                    raise WebhookStorageError(
                        f"Webhook ID {webhook_id!r} is incomplete in storage."
                    )
                return json.loads(json.dumps(record["result"], allow_nan=False))

            if self.post_verify_callback is not None:
                callback_context = {
                    "webhook_id": webhook_id,
                    "event_type": event_type,
                    "order_id": effective_order_id,
                    "received_at_virtual": virtual_now,
                    "payload": json.loads(json.dumps(payload, allow_nan=False)),
                    "trusted": False,
                }
                try:
                    cb_out = self.post_verify_callback(callback_context)
                    if inspect.isawaitable(cb_out):
                        await cb_out
                except WebhookNotConfiguredError:
                    raise
                except Exception as exc:
                    safe_msg = _scrub_secret_values(str(exc), secrets)
                    raise WebhookCallbackError(
                        f"Webhook post-verification callback failed: {safe_msg}"
                    ) from None

            return json.loads(json.dumps(record["result"], allow_nan=False))
