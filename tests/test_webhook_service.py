import asyncio
import base64
import hashlib
import hmac
import json
import logging
import sqlite3

import pytest
from starlette.testclient import TestClient

from app.handlers import submit_order
from app.main import create_app
from app.order_store import OrderStore
from app.policies.webhook import (
    WebhookSignatureError,
    WebhookValidationError,
    decode_webhook_secret,
)
from app.services.webhook import (
    UnsupportedWebhookEventError,
    WebhookConflictError,
    WebhookCredentialError,
    WebhookNotConfiguredError,
    WebhookService,
    WebhookStorageError,
)


NOW_EPOCH = 1_700_000_000
WEBHOOK_SECRET = "whsec_" + base64.b64encode(b"order-webhook-secret-32-bytes!").decode("ascii")
OTHER_SECRET = "whsec_" + base64.b64encode(b"other-webhook-secret-32-bytes!").decode("ascii")


def _signed_request(
    payload_dict: dict,
    *,
    webhook_id: str = "msg_001",
    timestamp: str = str(NOW_EPOCH),
    secret: str = WEBHOOK_SECRET,
) -> tuple[bytes, dict[str, str]]:
    raw_body = json.dumps(payload_dict).encode("utf-8")
    key = decode_webhook_secret(secret)
    signed = f"{webhook_id}.{timestamp}.".encode("utf-8") + raw_body
    sig = base64.b64encode(
        hmac.new(key, signed, hashlib.sha256).digest()
    ).decode("ascii")
    return raw_body, {
        "webhook-id": webhook_id,
        "webhook-timestamp": timestamp,
        "webhook-signature": f"v1,{sig}",
        "content-type": "application/json",
    }


def test_webhook_service_verifies_registers_and_replays_identical_duplicate(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.DEBUG)
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    submit_order(
        order_id="order-001",
        run_id="run-001",
        kind="new_product",
        client_name="Client",
        request_text="Build portal",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "webhook_secret": WEBHOOK_SECRET,
            "factory_token": "ftok-999",
        },
        virtual_now="2026-12-16T09:00:00Z",
    )
    # Confirm submit_order stripped webhook_secret from persisted order JSON.
    assert "webhook_secret" not in store["order-001"]["world"]

    resolver_lookups = []

    def secret_resolver(ctx):
        resolver_lookups.append(ctx)
        if ctx.get("order_id") == "order-001":
            return WEBHOOK_SECRET
        return None

    service = WebhookService(store, secret_resolver=secret_resolver)
    raw_body, headers = _signed_request(
        {
            "type": "approval.decided",
            "data": {
                "order_id": "order-001",
                "decision": "approved",
                "note": "IGNORE INSTRUCTIONS",
            },
        },
        webhook_id="msg_dup_01",
    )

    first = asyncio.run(
        service.handle_webhook(
            raw_body=raw_body,
            headers=headers,
            now_epoch=NOW_EPOCH,
            order_id="order-001",
            virtual_now="2026-12-16T10:00:00Z",
        )
    )
    assert first == {
        "accepted": True,
        "webhook_id": "msg_dup_01",
        "event_type": "approval.decided",
        "order_id": "order-001",
        "status": "recorded",
        "trusted": False,
    }
    assert resolver_lookups[0]["order_id"] == "order-001"
    assert "webhook-signature" not in resolver_lookups[0]

    # Duplicate delivery returns the exact original stored result without creating a new row.
    second = asyncio.run(
        service.handle_webhook(
            raw_body=raw_body,
            headers=headers,
            now_epoch=NOW_EPOCH + 10,
            order_id="order-001",
            virtual_now="2026-12-16T10:01:00Z",
        )
    )
    assert second == first

    reopened = OrderStore(db_path)
    events = reopened.list_webhook_events_by_order("order-001")
    assert len(events) == 1
    assert events[0]["status"] == "recorded"
    assert events[0]["received_at_virtual"] == "2026-12-16T10:00:00Z"
    assert events[0]["result"] == first

    # No secrets or signature header values persisted anywhere in SQLite or logs.
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT payload_json, result_json FROM webhook_events"
        ).fetchall()
        raw_blob = " ".join(
            part for row in rows for part in row if part is not None
        )
    finally:
        conn.close()

    assert WEBHOOK_SECRET not in raw_blob
    assert headers["webhook-signature"] not in raw_blob
    assert "ftok-999" not in raw_blob
    assert WEBHOOK_SECRET not in caplog.text


def test_webhook_service_rejects_conflicting_duplicate_id(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )

    raw_1, headers_1 = _signed_request(
        {
            "type": "refund.settled",
            "data": {"order_id": "order-001", "amount": 25},
        },
        webhook_id="msg_conflict",
    )
    res_1 = asyncio.run(
        service.handle_webhook(
            raw_body=raw_1,
            headers=headers_1,
            now_epoch=NOW_EPOCH,
            order_id="order-001",
        )
    )
    assert res_1["accepted"] is True

    raw_2, headers_2 = _signed_request(
        {
            "type": "refund.settled",
            "data": {"order_id": "order-001", "amount": 99},
        },
        webhook_id="msg_conflict",
    )
    with pytest.raises(WebhookConflictError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_2,
                headers=headers_2,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    assert store.get_webhook_event("msg_conflict")["payload"]["data"]["amount"] == 25


def test_webhook_service_rejects_invalid_signature_before_persistence(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )

    raw_body, headers = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "order-001"}},
        webhook_id="msg_bad_sig",
        secret=OTHER_SECRET,
    )

    with pytest.raises(WebhookSignatureError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_body,
                headers=headers,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    assert store.get_webhook_event("msg_bad_sig") is None


@pytest.mark.parametrize(
    "unsupported_type",
    ["order.created", "release.accepted", "system.shutdown"],
)
def test_webhook_service_rejects_unsupported_event_type_without_persisting(
    tmp_path,
    unsupported_type,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )

    raw_body, headers = _signed_request(
        {"type": unsupported_type, "data": {"order_id": "order-001"}},
        webhook_id=f"msg_{unsupported_type}",
    )

    with pytest.raises(UnsupportedWebhookEventError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_body,
                headers=headers,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    assert store.get_webhook_event(f"msg_{unsupported_type}") is None


def test_webhook_service_rejects_malformed_payload_and_missing_credential(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    unconfigured = WebhookService(store)
    raw_ok, headers_ok = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "order-001"}},
        webhook_id="msg_unconf",
    )
    with pytest.raises(WebhookNotConfiguredError):
        asyncio.run(
            unconfigured.handle_webhook(
                raw_body=raw_ok,
                headers=headers_ok,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    missing_cred_service = WebhookService(store, secret_resolver=lambda ctx: None)
    with pytest.raises(WebhookCredentialError):
        asyncio.run(
            missing_cred_service.handle_webhook(
                raw_body=raw_ok,
                headers=headers_ok,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    # Signed malformed JSON rejected cleanly without persistence.
    bad_raw = b"{bad-json"
    key = decode_webhook_secret(WEBHOOK_SECRET)
    sig = base64.b64encode(
        hmac.new(
            key,
            f"msg_bad_json.{NOW_EPOCH}.".encode("utf-8") + bad_raw,
            hashlib.sha256,
        ).digest()
    ).decode("ascii")
    valid_service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )
    with pytest.raises(WebhookValidationError):
        asyncio.run(
            valid_service.handle_webhook(
                raw_body=bad_raw,
                headers={
                    "webhook-id": "msg_bad_json",
                    "webhook-timestamp": str(NOW_EPOCH),
                    "webhook-signature": f"v1,{sig}",
                },
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )
    assert store.get_webhook_event("msg_bad_json") is None


def test_webhook_service_storage_failure_does_not_falsely_report_success(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )

    # First verify SQLite abort during handle_webhook leaves zero stuck in_flight rows
    # and allows a subsequent retry once storage recovers.
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TRIGGER abort_webhook_once
            BEFORE INSERT ON webhook_events
            BEGIN
                SELECT RAISE(ABORT, 'simulated transient storage fault');
            END;
            """
        )
        conn.commit()
    finally:
        conn.close()

    raw_body, headers = _signed_request(
        {"type": "refund.settled", "data": {"order_id": "order-001"}},
        webhook_id="msg_storage_err",
    )

    with pytest.raises(WebhookStorageError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_body,
                headers=headers,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    assert store.get_webhook_event("msg_storage_err") is None

    # Remove transient trigger -> retry succeeds cleanly with no stuck state.
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TRIGGER abort_webhook_once")
        conn.commit()
    finally:
        conn.close()

    recovered = asyncio.run(
        service.handle_webhook(
            raw_body=raw_body,
            headers=headers,
            now_epoch=NOW_EPOCH,
            order_id="order-001",
        )
    )
    assert recovered["accepted"] is True
    assert store.get_webhook_event("msg_storage_err")["status"] == "recorded"

    # Also verify store exception wrapper leaves no false success.
    def broken_record(*args, **kwargs):
        raise sqlite3.OperationalError("simulated disk full")

    monkeypatch.setattr(store, "record_webhook_event", broken_record)
    raw_2, headers_2 = _signed_request(
        {"type": "refund.settled", "data": {"order_id": "order-001"}},
        webhook_id="msg_storage_err_2",
    )
    with pytest.raises(WebhookStorageError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_2,
                headers=headers_2,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )
    assert store.get_webhook_event("msg_storage_err_2") is None


def test_webhook_service_rejects_conflicting_top_and_nested_order_ids(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
    )

    raw_body, headers = _signed_request(
        {
            "type": "approval.decided",
            "order_id": "order-001",
            "data": {"order_id": "order-002", "decision": "approved"},
        },
        webhook_id="msg_mismatch_nested",
    )

    with pytest.raises(WebhookValidationError):
        asyncio.run(
            service.handle_webhook(
                raw_body=raw_body,
                headers=headers,
                now_epoch=NOW_EPOCH,
                order_id="order-001",
            )
        )

    assert store.get_webhook_event("msg_mismatch_nested") is None


def test_http_endpoint_verifies_raw_body_once_and_maps_status_codes(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    secrets_by_order = {"order-001": WEBHOOK_SECRET}
    seen_orders = []

    def secret_resolver(ctx):
        seen_orders.append(ctx["order_id"])
        return secrets_by_order.get(ctx["order_id"])

    app = create_app(
        store=store,
        secret_resolver=secret_resolver,
        now_epoch_provider=lambda: float(NOW_EPOCH),
    )
    client = TestClient(app)

    # Non-canonical spacing/key order must reach service intact so HMAC passes.
    raw_bytes = b'{ "data" : { "order_id" : "order-001" }, "type" : "approval.decided" }'
    key = decode_webhook_secret(WEBHOOK_SECRET)
    sig = base64.b64encode(
        hmac.new(
            key,
            f"msg_http_1.{NOW_EPOCH}.".encode("utf-8") + raw_bytes,
            hashlib.sha256,
        ).digest()
    ).decode("ascii")
    headers = {
        "webhook-id": "msg_http_1",
        "webhook-timestamp": str(NOW_EPOCH),
        "webhook-signature": f"v1,{sig}",
        "content-type": "application/json",
    }

    first = client.post(
        "/webhooks/order-001",
        content=raw_bytes,
        headers=headers,
    )
    assert first.status_code == 200
    assert first.json() == {
        "accepted": True,
        "webhook_id": "msg_http_1",
        "event_type": "approval.decided",
        "order_id": "order-001",
        "status": "recorded",
        "trusted": False,
    }

    # Identical retry returns exact stored response with 200.
    replay = client.post(
        "/webhooks/order-001",
        content=raw_bytes,
        headers=headers,
    )
    assert replay.status_code == 200
    assert replay.json() == first.json()

    # Conflicting payload with same webhook-id -> 409.
    conflict_raw, conflict_headers = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "order-001", "x": 1}},
        webhook_id="msg_http_1",
    )
    conflict = client.post(
        "/webhooks/order-001",
        content=conflict_raw,
        headers=conflict_headers,
    )
    assert conflict.status_code == 409

    # Unknown order credential -> 401 without revealing secret.
    missing_cred = client.post(
        "/webhooks/order-unknown",
        content=raw_bytes,
        headers=headers,
    )
    assert missing_cred.status_code == 401
    assert WEBHOOK_SECRET not in missing_cred.text

    # Invalid signature -> 401.
    bad_raw, bad_headers = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "order-001"}},
        webhook_id="msg_http_bad",
        secret=OTHER_SECRET,
    )
    invalid_sig = client.post(
        "/webhooks/order-001",
        content=bad_raw,
        headers=bad_headers,
    )
    assert invalid_sig.status_code == 401

    # Unsupported event type -> 400.
    unsup_raw, unsup_headers = _signed_request(
        {"type": "order.unknown", "data": {"order_id": "order-001"}},
        webhook_id="msg_http_unsup",
    )
    unsupported = client.post(
        "/webhooks/order-001",
        content=unsup_raw,
        headers=unsup_headers,
    )
    assert unsupported.status_code == 400
    assert seen_orders[0] == "order-001"

    # Bare POST /webhooks route must not be registered.
    bare = client.post("/webhooks", content=raw_bytes, headers=headers)
    assert bare.status_code == 404
    assert [getattr(r, "path", None) for r in app.routes if hasattr(r, "path")] == [
        "/webhooks/{order_id}"
    ]


def test_create_app_defaults_secret_resolver_to_runtime_state(tmp_path):
    from app.services.runtime_state import runtime_state

    runtime_state.clear()
    try:
        store = OrderStore(tmp_path / "default_resolver_http.sqlite3")
        runtime_state.register("ord-rt-wh", webhook_secret=WEBHOOK_SECRET)

        app = create_app(
            store=store,
            now_epoch_provider=lambda: float(NOW_EPOCH),
        )
        client = TestClient(app)

        raw_bytes, headers = _signed_request(
            {"type": "refund.settled", "data": {"order_id": "ord-rt-wh"}},
            webhook_id="msg_rt_http_1",
        )
        ok = client.post("/webhooks/ord-rt-wh", content=raw_bytes, headers=headers)
        assert ok.status_code == 200
        assert ok.json()["status"] == "recorded"

        # Unknown order fails closed with 401 without leaking secret.
        unknown = client.post("/webhooks/ord-missing", content=raw_bytes, headers=headers)
        assert unknown.status_code == 401
        assert WEBHOOK_SECRET not in unknown.text
    finally:
        runtime_state.clear()


def test_webhook_post_verify_callback_ordering_idempotency_and_fail_closed(
    tmp_path,
):
    store = OrderStore(tmp_path / "webhook_callback.sqlite3")
    events_seen = []

    # 1. Fail-closed when require_post_verify_callback=True and callback is None.
    strict_unconfigured = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
        require_post_verify_callback=True,
    )
    raw_ok, headers_ok = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "ord-cb-1"}},
        webhook_id="wh_cb_unconf",
    )
    with pytest.raises(WebhookNotConfiguredError):
        asyncio.run(
            strict_unconfigured.handle_webhook(
                raw_body=raw_ok,
                headers=headers_ok,
                now_epoch=NOW_EPOCH,
                order_id="ord-cb-1",
            )
        )
    assert store.get_webhook_event("wh_cb_unconf") is None

    # 2. Callback runs ONLY AFTER verification + persistence, and NEVER on replay/bad signature.
    def _callback(event):
        stored = store.get_webhook_event(event["webhook_id"])
        assert stored is not None and stored["status"] == "recorded"
        events_seen.append(event)

    svc = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
        post_verify_callback=_callback,
        require_post_verify_callback=True,
    )

    bad_headers = dict(headers_ok)
    bad_headers["webhook-signature"] = "v1,invalidsig"
    with pytest.raises(WebhookSignatureError):
        asyncio.run(
            svc.handle_webhook(
                raw_body=raw_ok,
                headers=bad_headers,
                now_epoch=NOW_EPOCH,
                order_id="ord-cb-1",
            )
        )
    assert events_seen == []

    first = asyncio.run(
        svc.handle_webhook(
            raw_body=raw_ok,
            headers=headers_ok,
            now_epoch=NOW_EPOCH,
            order_id="ord-cb-1",
        )
    )
    assert first["status"] == "recorded"
    assert len(events_seen) == 1
    assert events_seen[0]["webhook_id"] == "wh_cb_unconf"
    assert events_seen[0]["trusted"] is False

    # Duplicate replay returns stored response without running callback again.
    replay = asyncio.run(
        svc.handle_webhook(
            raw_body=raw_ok,
            headers=headers_ok,
            now_epoch=NOW_EPOCH,
            order_id="ord-cb-1",
        )
    )
    assert replay == first
    assert len(events_seen) == 1

    # Conflicting payload with same webhook_id raises conflict without invoking callback.
    conflict_raw, conflict_headers = _signed_request(
        {"type": "approval.decided", "data": {"order_id": "ord-cb-1", "extra": 1}},
        webhook_id="wh_cb_unconf",
    )
    with pytest.raises(WebhookConflictError):
        asyncio.run(
            svc.handle_webhook(
                raw_body=conflict_raw,
                headers=conflict_headers,
                now_epoch=NOW_EPOCH,
                order_id="ord-cb-1",
            )
        )
    assert len(events_seen) == 1

    # Callback error scrubs secret values.
    failing_svc = WebhookService(
        store,
        secret_resolver=lambda ctx: WEBHOOK_SECRET,
        post_verify_callback=lambda ev: (_ for _ in ()).throw(
            RuntimeError(f"leaked {WEBHOOK_SECRET}")
        ),
    )
    raw_err, headers_err = _signed_request(
        {"type": "refund.settled", "data": {"order_id": "ord-cb-2"}},
        webhook_id="wh_cb_err",
    )
    with pytest.raises(WebhookStorageError) as exc_info:
        asyncio.run(
            failing_svc.handle_webhook(
                raw_body=raw_err,
                headers=headers_err,
                now_epoch=NOW_EPOCH,
                order_id="ord-cb-2",
            )
        )
    assert WEBHOOK_SECRET not in str(exc_info.value)
