"""Pure Standard Webhooks signature verification and event-envelope policy."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from typing import Any

WEBHOOK_SECRET_PREFIX = "whsec_"
WEBHOOK_TOLERANCE_SECONDS = 300
REQUIRED_WEBHOOK_HEADERS = (
    "webhook-id",
    "webhook-timestamp",
    "webhook-signature",
)

_INTEGER_PATTERN = re.compile(r"^[0-9]+$")


class WebhookValidationError(ValueError):
    """Raised when webhook headers, raw body, or event envelope are invalid."""


class WebhookSignatureError(WebhookValidationError):
    """Raised when webhook signature, secret, or timestamp verification fails."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_non_empty_header_value(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise WebhookValidationError(
            f"Missing or invalid webhook header {field_name!r}."
        )
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise WebhookValidationError(
            f"Webhook header {field_name!r} contains invalid control characters."
        )
    return value.strip()


def extract_webhook_headers(headers: Mapping[str, Any]) -> dict[str, str]:
    """Extract and validate required Standard Webhooks headers case-insensitively."""

    if not isinstance(headers, Mapping):
        raise WebhookValidationError("headers must be a mapping.")

    normalized: dict[str, str] = {}
    for raw_key, raw_value in headers.items():
        if not isinstance(raw_key, str):
            raise WebhookValidationError("Header names must be strings.")
        key_lower = raw_key.strip().lower()
        if key_lower in REQUIRED_WEBHOOK_HEADERS:
            cleaned_value = _require_non_empty_header_value(
                raw_value,
                key_lower,
            )
            if (
                key_lower in normalized
                and normalized[key_lower] != cleaned_value
            ):
                raise WebhookValidationError(
                    f"Conflicting duplicate header {key_lower!r}."
                )
            normalized[key_lower] = cleaned_value

    missing = [
        name for name in REQUIRED_WEBHOOK_HEADERS if name not in normalized
    ]
    if missing:
        raise WebhookValidationError(
            f"Missing required webhook headers: {missing}."
        )

    return normalized


def decode_webhook_secret(secret: Any) -> bytes:
    """Decode a Standard Webhooks `whsec_` base64 secret without exposing it."""

    if not isinstance(secret, str) or not secret.strip():
        raise WebhookSignatureError("Webhook secret must be a non-empty string.")
    if secret != secret.strip() or any(ch.isspace() for ch in secret):
        raise WebhookSignatureError(
            "Webhook secret must not contain whitespace."
        )
    if not secret.startswith(WEBHOOK_SECRET_PREFIX):
        raise WebhookSignatureError(
            "Webhook secret must use the 'whsec_' prefix."
        )

    encoded_part = secret[len(WEBHOOK_SECRET_PREFIX) :]
    if not encoded_part:
        raise WebhookSignatureError("Webhook secret payload is empty.")

    try:
        decoded = base64.b64decode(encoded_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WebhookSignatureError(
            "Webhook secret is not valid base64."
        ) from exc

    if not decoded:
        raise WebhookSignatureError("Decoded webhook secret cannot be empty.")

    return decoded


def validate_webhook_timestamp(
    raw_timestamp: Any,
    *,
    now_epoch: int | float,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> int:
    """Validate a Unix timestamp header against caller-supplied current epoch."""

    if (
        isinstance(now_epoch, bool)
        or not isinstance(now_epoch, (int, float))
        or not math.isfinite(now_epoch)
    ):
        raise WebhookValidationError(
            "now_epoch must be a finite numeric Unix timestamp."
        )

    if (
        isinstance(tolerance_seconds, bool)
        or not isinstance(tolerance_seconds, int)
        or tolerance_seconds < 0
    ):
        raise WebhookValidationError(
            "tolerance_seconds must be a non-negative integer."
        )

    ts_str = _require_non_empty_header_value(raw_timestamp, "webhook-timestamp")
    if not _INTEGER_PATTERN.fullmatch(ts_str):
        raise WebhookSignatureError(
            "webhook-timestamp must be a base-10 Unix epoch integer."
        )

    timestamp = int(ts_str)
    if abs(now_epoch - timestamp) > tolerance_seconds:
        raise WebhookSignatureError(
            "Webhook timestamp is outside the allowed 300-second tolerance window."
        )

    return timestamp


def _parse_v1_signatures(signature_header: str) -> list[str]:
    tokens = signature_header.split()
    if not tokens:
        raise WebhookSignatureError("webhook-signature header is empty.")

    v1_signatures: list[str] = []
    for token in tokens:
        if "," not in token:
            raise WebhookSignatureError(
                "Malformed token in webhook-signature header."
            )
        version, _, sig_value = token.partition(",")
        if not version or not sig_value or "," in sig_value:
            raise WebhookSignatureError(
                "Malformed version/signature pair in webhook-signature header."
            )
        if version == "v1":
            v1_signatures.append(sig_value)

    if not v1_signatures:
        raise WebhookSignatureError(
            "webhook-signature header contains no v1 signatures."
        )

    return v1_signatures


def compute_webhook_signature(
    *,
    webhook_id: str,
    webhook_timestamp: str,
    raw_body: bytes,
    secret_bytes: bytes,
) -> str:
    """Compute the Standard Webhooks base64-encoded HMAC-SHA256 signature."""

    if not isinstance(raw_body, bytes):
        raise WebhookValidationError("raw_body must be bytes.")
    if not isinstance(secret_bytes, bytes) or not secret_bytes:
        raise WebhookSignatureError("Decoded secret must be non-empty bytes.")

    signed_payload = (
        f"{webhook_id}.{webhook_timestamp}.".encode("utf-8") + raw_body
    )
    digest = hmac.new(secret_bytes, signed_payload, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def verify_webhook_signature(
    *,
    raw_body: bytes,
    headers: Mapping[str, Any],
    secret: str,
    now_epoch: int | float,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> dict[str, Any]:
    """Verify Standard Webhooks headers, timestamp window, and raw-body HMAC."""

    if not isinstance(raw_body, bytes):
        raise WebhookValidationError("raw_body must be bytes.")

    extracted = extract_webhook_headers(headers)
    secret_bytes = decode_webhook_secret(secret)
    timestamp = validate_webhook_timestamp(
        extracted["webhook-timestamp"],
        now_epoch=now_epoch,
        tolerance_seconds=tolerance_seconds,
    )
    candidate_signatures = _parse_v1_signatures(extracted["webhook-signature"])

    expected_signature = compute_webhook_signature(
        webhook_id=extracted["webhook-id"],
        webhook_timestamp=extracted["webhook-timestamp"],
        raw_body=raw_body,
        secret_bytes=secret_bytes,
    )

    matched = False
    for candidate in candidate_signatures:
        if hmac.compare_digest(candidate, expected_signature):
            matched = True

    if not matched:
        raise WebhookSignatureError("Webhook signature verification failed.")

    return {
        "webhook_id": extracted["webhook-id"],
        "webhook_timestamp": timestamp,
        "verified": True,
    }


def _reject_non_finite_json_constant(token: str) -> Any:
    raise WebhookValidationError(
        f"Webhook payload contains non-standard JSON constant {token!r}."
    )


def parse_webhook_payload(raw_body: bytes) -> dict[str, Any]:
    """Parse verified raw webhook bytes as strict JSON and validate envelope."""

    if not isinstance(raw_body, bytes):
        raise WebhookValidationError("raw_body must be bytes.")

    try:
        decoded_text = raw_body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WebhookValidationError(
            "Webhook raw body is not valid UTF-8."
        ) from exc

    try:
        parsed = json.loads(
            decoded_text,
            parse_constant=_reject_non_finite_json_constant,
        )
    except WebhookValidationError:
        raise
    except ValueError as exc:
        raise WebhookValidationError(
            f"Webhook body is not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict) or not parsed:
        raise WebhookValidationError(
            "Webhook payload must be a non-empty JSON object."
        )

    event_type: Any = None
    if "type" in parsed:
        event_type = parsed["type"]
        if not _is_non_empty_string(event_type):
            raise WebhookValidationError(
                "Webhook event envelope 'type' must be a non-empty string."
            )
    elif "event" in parsed:
        event_type = parsed["event"]
        if not _is_non_empty_string(event_type):
            raise WebhookValidationError(
                "Webhook event envelope 'event' must be a non-empty string."
            )
    else:
        raise WebhookValidationError(
            "Webhook event envelope must include a non-empty 'type' or 'event'."
        )

    if "data" in parsed and not isinstance(parsed["data"], dict):
        raise WebhookValidationError(
            "Webhook event envelope 'data' must be a JSON object."
        )

    if "timestamp" in parsed and not _is_non_empty_string(parsed["timestamp"]):
        raise WebhookValidationError(
            "Webhook event envelope 'timestamp' must be a non-empty string."
        )

    # Return a fresh detached JSON copy; payload remains untrusted data.
    return json.loads(json.dumps(parsed, allow_nan=False))


def verify_and_parse_webhook(
    *,
    raw_body: bytes,
    headers: Mapping[str, Any],
    secret: str,
    now_epoch: int | float,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> dict[str, Any]:
    """Verify raw webhook signature before decoding JSON or reading envelope fields."""

    verified = verify_webhook_signature(
        raw_body=raw_body,
        headers=headers,
        secret=secret,
        now_epoch=now_epoch,
        tolerance_seconds=tolerance_seconds,
    )
    payload = parse_webhook_payload(raw_body)
    event_type = payload["type"] if "type" in payload else payload["event"]

    return {
        "webhook_id": verified["webhook_id"],
        "webhook_timestamp": verified["webhook_timestamp"],
        "verified": True,
        "trusted": False,
        "event_type": event_type,
        "payload": payload,
    }
