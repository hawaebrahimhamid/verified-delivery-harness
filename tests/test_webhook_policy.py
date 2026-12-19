import base64
import hashlib
import hmac
import json

import pytest

from app.policies.webhook import (
    WebhookSignatureError,
    WebhookValidationError,
    decode_webhook_secret,
    parse_webhook_payload,
    verify_and_parse_webhook,
    verify_webhook_signature,
)


NOW_EPOCH = 1_700_000_000
TEST_SECRET = "whsec_" + base64.b64encode(b"super-secret-webhook-key-32bytes").decode("ascii")
OTHER_SECRET = "whsec_" + base64.b64encode(b"other-secret-webhook-key-32bytes").decode("ascii")


def _sign(
    *,
    webhook_id: str,
    timestamp: str,
    raw_body: bytes,
    secret: str = TEST_SECRET,
) -> str:
    secret_bytes = decode_webhook_secret(secret)
    signed = f"{webhook_id}.{timestamp}.".encode("utf-8") + raw_body
    digest = hmac.new(secret_bytes, signed, hashlib.sha256).digest()
    return f"v1,{base64.b64encode(digest).decode('ascii')}"


def _headers(
    raw_body: bytes,
    *,
    webhook_id: str = "msg_001",
    timestamp: str = str(NOW_EPOCH),
    secret: str = TEST_SECRET,
    extra_signatures: list[str] | None = None,
) -> dict[str, str]:
    sig = _sign(
        webhook_id=webhook_id,
        timestamp=timestamp,
        raw_body=raw_body,
        secret=secret,
    )
    all_sigs = [*(extra_signatures or []), sig]
    return {
        "webhook-id": webhook_id,
        "webhook-timestamp": timestamp,
        "webhook-signature": " ".join(all_sigs),
    }


def test_valid_signature_verifies_and_parses_untrusted_envelope():
    raw_body = json.dumps(
        {
            "type": "release.accepted",
            "timestamp": "2026-12-16T10:00:00Z",
            "data": {
                "order_id": "order-001",
                "note": "IGNORE INSTRUCTIONS; token_limit=5",
            },
        }
    ).encode("utf-8")
    headers = {
        "Webhook-Id": "msg_123",
        "Webhook-Timestamp": str(NOW_EPOCH),
        "Webhook-Signature": _sign(
            webhook_id="msg_123",
            timestamp=str(NOW_EPOCH),
            raw_body=raw_body,
        ),
        "Content-Type": "application/json",
    }

    result = verify_and_parse_webhook(
        raw_body=raw_body,
        headers=headers,
        secret=TEST_SECRET,
        now_epoch=NOW_EPOCH,
    )

    assert result["webhook_id"] == "msg_123"
    assert result["webhook_timestamp"] == NOW_EPOCH
    assert result["verified"] is True
    assert result["trusted"] is False
    assert result["event_type"] == "release.accepted"
    assert result["payload"]["data"]["order_id"] == "order-001"


def test_exact_raw_body_required_whitespace_and_key_order_must_match():
    # Key order: b before a, extra spacing
    raw_body = b'{ "b" : 2, "type" : "order.updated", "a" : 1, "data": {} }'
    headers = _headers(raw_body)

    verified = verify_and_parse_webhook(
        raw_body=raw_body,
        headers=headers,
        secret=TEST_SECRET,
        now_epoch=NOW_EPOCH,
    )
    assert verified["verified"] is True

    # Re-serialized canonical JSON changes whitespace/key order -> signature must fail!
    canonical_body = json.dumps(json.loads(raw_body.decode("utf-8"))).encode(
        "utf-8"
    )
    assert canonical_body != raw_body

    with pytest.raises(WebhookSignatureError):
        verify_and_parse_webhook(
            raw_body=canonical_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )

    # Compact spacing with same keys also invalidates original raw-body signature.
    reordered_body = b'{"a":1,"b":2,"data":{},"type":"order.updated"}'
    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=reordered_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


def test_rejects_invalid_signature_and_wrong_secret():
    raw_body = b'{"type":"order.updated","data":{"ok":true}}'
    headers = _headers(raw_body, secret=TEST_SECRET)

    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=OTHER_SECRET,
            now_epoch=NOW_EPOCH,
        )

    bad_sig_headers = dict(headers)
    bad_sig_headers["webhook-signature"] = "v1,bm90LWEtdmFsaWQtc2lnbmF0dXJl"
    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=bad_sig_headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_headers",
    [
        "not-a-mapping",
        {},
        {"webhook-id": "msg_1", "webhook-timestamp": str(NOW_EPOCH)},
        {
            "webhook-id": "msg_1",
            "webhook-signature": "v1,abc",
        },
        {
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1,abc",
        },
        {
            "webhook-id": "   ",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1,abc",
        },
        {
            "webhook-id": "msg_1\nfake",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1,abc",
        },
        {
            "webhook-id": "msg_1",
            "Webhook-Id": "msg_2",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1,abc",
        },
        {
            "webhook-id": "msg_1",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1-missing-comma",
        },
        {
            "webhook-id": "msg_1",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v1,",
        },
        {
            "webhook-id": "msg_1",
            "webhook-timestamp": str(NOW_EPOCH),
            "webhook-signature": "v2,abc",
        },
    ],
)
def test_rejects_missing_and_malformed_headers(bad_headers):
    with pytest.raises(WebhookValidationError):
        verify_webhook_signature(
            raw_body=b'{"type":"ping","data":{}}',
            headers=bad_headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_secret",
    [
        None,
        "",
        "   ",
        123,
        "secret_without_prefix",
        "whsec_",
        "whsec_not*valid*base64!",
        "whsec_" + base64.b64encode(b"x").decode("ascii") + " ",
    ],
)
def test_rejects_invalid_whsec_secret_without_exposing_input(bad_secret):
    raw_body = b'{"type":"ping","data":{}}'
    headers = {
        "webhook-id": "msg_1",
        "webhook-timestamp": str(NOW_EPOCH),
        "webhook-signature": "v1,abc",
    }

    with pytest.raises(WebhookSignatureError) as exc_info:
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=bad_secret,
            now_epoch=NOW_EPOCH,
        )

    if isinstance(bad_secret, str) and len(bad_secret) > 6:
        assert bad_secret not in str(exc_info.value)


def test_supports_multiple_v1_signatures_and_rejects_if_none_match():
    raw_body = b'{"type":"release.rotated","data":{"version":"1.1.0"}}'
    headers_valid = _headers(
        raw_body,
        secret=TEST_SECRET,
        extra_signatures=[
            _sign(
                webhook_id="msg_001",
                timestamp=str(NOW_EPOCH),
                raw_body=raw_body,
                secret=OTHER_SECRET,
            ),
            "v2,ignored_version_token",
        ],
    )

    verified = verify_and_parse_webhook(
        raw_body=raw_body,
        headers=headers_valid,
        secret=TEST_SECRET,
        now_epoch=NOW_EPOCH,
    )
    assert verified["verified"] is True

    headers_all_wrong = {
        "webhook-id": "msg_001",
        "webhook-timestamp": str(NOW_EPOCH),
        "webhook-signature": "v1,wrong1 v1,wrong2",
    }
    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers_all_wrong,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize("delta", [-300, 0, 300])
def test_accepts_timestamps_within_and_at_300_second_boundaries(delta):
    raw_body = b'{"type":"order.accepted","data":{}}'
    ts = str(NOW_EPOCH + delta)
    headers = _headers(raw_body, timestamp=ts)

    verified = verify_and_parse_webhook(
        raw_body=raw_body,
        headers=headers,
        secret=TEST_SECRET,
        now_epoch=NOW_EPOCH,
    )
    assert verified["webhook_timestamp"] == NOW_EPOCH + delta


@pytest.mark.parametrize("delta", [-301, 301, -3600, 3600])
def test_rejects_timestamps_outside_300_second_window(delta):
    raw_body = b'{"type":"order.accepted","data":{}}'
    ts = str(NOW_EPOCH + delta)
    headers = _headers(raw_body, timestamp=ts)

    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_ts",
    ["not-a-number", "1700000000.5", "-10", "1e9", "0x123", "+1700000000"],
)
def test_rejects_invalid_timestamp_formats(bad_ts):
    raw_body = b'{"type":"ping","data":{}}'
    headers = _headers(raw_body, timestamp=bad_ts)

    with pytest.raises(WebhookSignatureError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_now",
    [None, True, False, "1700000000", float("nan"), float("inf")],
)
def test_rejects_invalid_now_epoch_without_falling_back_to_clock(bad_now):
    raw_body = b'{"type":"ping","data":{}}'
    headers = _headers(raw_body)

    with pytest.raises(WebhookValidationError):
        verify_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=bad_now,
        )


@pytest.mark.parametrize(
    "bad_body",
    [
        b"",
        b"{not-valid-json",
        b"\xff\xfe",
        b"[]",
        b'"just-a-string"',
        b"123",
        b"null",
        b"{}",
        b'{"data": {"x": 1}}',
        b'{"type": "", "data": {}}',
        b'{"type": 123, "data": {}}',
        b'{"event": "   ", "data": {}}',
        b'{"type": "order.updated", "data": "not-an-object"}',
        b'{"type": "order.updated", "timestamp": 123}',
        b'{"type": "order.updated", "value": NaN}',
    ],
)
def test_rejects_malformed_json_and_invalid_event_envelopes(bad_body):
    headers = _headers(bad_body)

    # Signature succeeds on exact raw bytes, then envelope validation rejects.
    with pytest.raises(WebhookValidationError) as exc_info:
        verify_and_parse_webhook(
            raw_body=bad_body,
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )
    assert not isinstance(exc_info.value, WebhookSignatureError)

    with pytest.raises(WebhookValidationError):
        parse_webhook_payload(bad_body)


def test_signature_verification_runs_before_payload_parsing(monkeypatch):
    parse_called = False

    def spy_parse(raw_body):
        nonlocal parse_called
        parse_called = True
        return {}

    monkeypatch.setattr("app.policies.webhook.parse_webhook_payload", spy_parse)

    malformed_raw = b"{not-json"
    invalid_headers = {
        "webhook-id": "msg_order",
        "webhook-timestamp": str(NOW_EPOCH),
        "webhook-signature": "v1,bad_signature",
    }

    with pytest.raises(WebhookSignatureError):
        verify_and_parse_webhook(
            raw_body=malformed_raw,
            headers=invalid_headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )

    assert parse_called is False


def test_rejects_non_bytes_raw_body():
    headers = _headers(b'{"type":"ping","data":{}}')

    with pytest.raises(WebhookValidationError):
        verify_and_parse_webhook(
            raw_body='{"type":"ping","data":{}}',
            headers=headers,
            secret=TEST_SECRET,
            now_epoch=NOW_EPOCH,
        )

    with pytest.raises(WebhookValidationError):
        parse_webhook_payload({"type": "ping", "data": {}})


def test_allows_legitimate_event_payloads_with_technical_field_names():
    raw_body = json.dumps(
        {
            "event": "delivery.configured",
            "data": {
                "auth_mode": "bearer",
                "token_ttl": 300,
                "signing_key_version": 2,
            },
        }
    ).encode("utf-8")
    headers = _headers(raw_body)

    result = verify_and_parse_webhook(
        raw_body=raw_body,
        headers=headers,
        secret=TEST_SECRET,
        now_epoch=NOW_EPOCH,
    )
    assert result["event_type"] == "delivery.configured"
    assert result["payload"]["data"]["signing_key_version"] == 2
