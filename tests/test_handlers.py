import sqlite3
import threading

import pytest

from app.handlers import submit_order
from app.order_store import OrderStore


@pytest.fixture(autouse=True)
def test_orders(tmp_path, monkeypatch):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    return store


def test_accepts_new_order(test_orders):
    result = submit_order(
        order_id="order-001",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert result["accepted"] is True
    assert result["product_id"] == "order-001"
    assert test_orders["order-001"]["state"] == "queued"


def test_duplicate_order_returns_original_result(test_orders):
    first = submit_order(
        order_id="order-002",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    second = submit_order(
        order_id="order-002",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert first == second
    assert len(test_orders) == 1


def test_rejects_change_without_product_id():
    result = submit_order(
        order_id="change-001",
        run_id="run-001",
        kind="change",
        client_name="Test Client",
        request_text="Update the application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert result["accepted"] is False


def test_rejects_unsupported_order_kind():
    result = submit_order(
        order_id="order-003",
        run_id="run-001",
        kind="unknown",
        client_name="Test Client",
        request_text="Test request",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert result["accepted"] is False


def test_accepts_non_serializable_model_gateway_without_persisting(test_orders):
    class NonSerializableGateway:
        pass

    result = submit_order(
        order_id="order-004",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
        model_gateway=NonSerializableGateway(),
    )

    assert result["accepted"] is True
    assert result["product_id"] == "order-004"
    assert "model_gateway" not in test_orders["order-004"]


def test_excludes_model_gateway_secrets_from_sqlite(test_orders):
    result = submit_order(
        order_id="order-005",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
        model_gateway={
            "url": "https://gateway.example.com",
            "api_key": "super-secret-token",
        },
    )

    assert result["accepted"] is True
    assert "model_gateway" not in test_orders["order-005"]

    connection = sqlite3.connect(test_orders.db_path)
    try:
        rows = connection.execute(
            "SELECT order_id, data_json FROM orders"
        ).fetchall()
    finally:
        connection.close()

    assert len(rows) == 1
    assert "super-secret-token" not in rows[0][1]
    assert "model_gateway" not in rows[0][1]


def test_accepts_valid_change_order(test_orders):
    result = submit_order(
        order_id="change-002",
        run_id="run-001",
        kind="change",
        client_name="Test Client",
        request_text="Add export CSV button",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:30:00Z",
        product_id="prod-001",
    )

    assert result["accepted"] is True
    assert result["product_id"] == "prod-001"
    assert test_orders["change-002"]["kind"] == "change"
    assert test_orders["change-002"]["product_id"] == "prod-001"


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("order_id", "   "),
        ("order_id", 123),
        ("run_id", "\t\n"),
        ("run_id", None),
        ("client_name", " "),
        ("client_name", ["Client"]),
        ("request_text", "   "),
        ("request_text", 42),
        ("virtual_now", "  "),
        ("virtual_now", 20261216),
    ],
)
def test_rejects_whitespace_and_non_string_required_fields(
    test_orders,
    field_name,
    bad_value,
):
    payload = {
        "order_id": "order-006",
        "run_id": "run-001",
        "kind": "new_product",
        "client_name": "Test Client",
        "request_text": "Build an application",
        "world": {"mcp_url": "https://example.com"},
        "virtual_now": "2026-12-16T10:00:00Z",
    }
    payload[field_name] = bad_value

    result = submit_order(**payload)

    assert result["accepted"] is False
    assert len(test_orders) == 0


@pytest.mark.parametrize("bad_product_id", ["", "   ", 123, None])
def test_rejects_change_with_whitespace_or_non_string_product_id(
    test_orders,
    bad_product_id,
):
    result = submit_order(
        order_id="change-003",
        run_id="run-001",
        kind="change",
        client_name="Test Client",
        request_text="Update application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
        product_id=bad_product_id,
    )

    assert result["accepted"] is False
    assert len(test_orders) == 0


@pytest.mark.parametrize(
    "bad_world",
    [{}, None, "https://example.com", ["mcp_url"], 123],
)
def test_rejects_invalid_world_values(test_orders, bad_world):
    result = submit_order(
        order_id="order-007",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world=bad_world,
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert result["accepted"] is False
    assert len(test_orders) == 0


def test_rejects_duplicate_order_with_conflicting_details(test_orders):
    first = submit_order(
        order_id="order-008",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )
    assert first["accepted"] is True

    conflict = submit_order(
        order_id="order-008",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Different request text",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert conflict["accepted"] is False
    assert "conflicting" in conflict["message"].lower()
    assert len(test_orders) == 1
    assert (
        test_orders["order-008"]["request_text"]
        == "Build a returns desk application"
    )


def test_concurrent_conflicting_submissions_do_not_overwrite(test_orders):
    barrier = threading.Barrier(2)
    results: list[dict] = []
    lock = threading.Lock()

    def submit_variant(request_text: str) -> None:
        barrier.wait(timeout=5)
        response = submit_order(
            order_id="order-009",
            run_id="run-001",
            kind="new_product",
            client_name="Test Client",
            request_text=request_text,
            world={"mcp_url": "https://example.com"},
            virtual_now="2026-12-16T10:00:00Z",
        )
        with lock:
            results.append(response)

    t1 = threading.Thread(target=submit_variant, args=("Request A",))
    t2 = threading.Thread(target=submit_variant, args=("Request B",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    accepted_results = [r for r in results if r["accepted"] is True]
    rejected_results = [r for r in results if r["accepted"] is False]

    assert len(accepted_results) == 1
    assert len(rejected_results) == 1
    assert len(test_orders) == 1
    assert test_orders["order-009"]["request_text"] in {"Request A", "Request B"}


def test_submit_order_strips_world_secrets_and_runtime_objects_from_sqlite(
    test_orders,
):
    class FakeMCPSession:
        pass

    runtime_world = {
        "mcp_url": "https://halden.example.com/mcp",
        "factory_token": "ftok-secret-111",
        "app_token": "atok-secret-222",
        "webhook_secret": "whsec-secret-333",
        "inbound_url": "https://inbound.example.com/hook",
        "inbound_secret": "insec-secret-444",
        "expires_at": "2026-12-17T00:00:00Z",
        "nested": {
            "oauth_client_secret": "nested-secret-555",
            "region": "us-east",
        },
        "mcp_session": FakeMCPSession(),
    }

    first = submit_order(
        order_id="order-010",
        run_id="run-010",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world=runtime_world,
        virtual_now="2026-12-16T10:00:00Z",
    )

    assert first["accepted"] is True

    # Caller's in-memory world dict retains runtime credentials for active use.
    assert runtime_world["factory_token"] == "ftok-secret-111"
    assert isinstance(runtime_world["mcp_session"], FakeMCPSession)

    # Stored world keeps non-secret metadata only.
    persisted_world = test_orders["order-010"]["world"]
    assert persisted_world == {
        "mcp_url": "https://halden.example.com/mcp",
        "inbound_url": "https://inbound.example.com/hook",
        "expires_at": "2026-12-17T00:00:00Z",
        "nested": {"region": "us-east"},
    }

    # Confirm no secrets exist anywhere in raw SQLite rows.
    connection = sqlite3.connect(test_orders.db_path)
    try:
        raw_rows = connection.execute("SELECT data_json FROM orders").fetchall()
    finally:
        connection.close()

    raw_blob = " ".join(row[0] for row in raw_rows)
    for secret in (
        "ftok-secret-111",
        "atok-secret-222",
        "whsec-secret-333",
        "insec-secret-444",
        "nested-secret-555",
        "factory_token",
        "app_token",
        "webhook_secret",
        "inbound_secret",
        "mcp_session",
    ):
        assert secret not in raw_blob

    # Identical retry with full runtime world still succeeds idempotently.
    retry = submit_order(
        order_id="order-010",
        run_id="run-010",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world=runtime_world,
        virtual_now="2026-12-16T10:00:00Z",
    )
    assert retry == first

    # Conflicting non-secret world metadata still rejects.
    conflicting_world = dict(runtime_world, mcp_url="https://other.example.com")
    conflict = submit_order(
        order_id="order-010",
        run_id="run-010",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk application",
        world=conflicting_world,
        virtual_now="2026-12-16T10:00:00Z",
    )
    assert conflict["accepted"] is False


def test_submit_order_duplicate_replay_restores_missing_runtime_tokens(tmp_path, monkeypatch):
    from app.services.runtime_state import OrderRuntimeRegistry

    store = OrderStore(tmp_path / "replay_creds.sqlite3")
    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.runtime_state", reg)

    world_payload = {
        "mcp_url": "https://world.example.com/mcp",
        "factory_token": "ftok-replay-111",
        "app_token": "atok-replay-222",
        "webhook_secret": "whsec_dGVzdGtleQ==",
    }
    first = submit_order(
        order_id="ord-replay-1",
        run_id="run-replay",
        kind="new_product",
        client_name="Larkspur",
        request_text="Build it",
        world=world_payload,
        virtual_now="2026-12-19T10:00:00Z",
    )
    assert first["accepted"] is True

    # Simulate process restart losing RAM runtime_state while order remains queued in SQLite.
    reg.clear()
    assert reg.get_factory_token("ord-replay-1") is None

    replay = submit_order(
        order_id="ord-replay-1",
        run_id="run-replay",
        kind="new_product",
        client_name="Larkspur",
        request_text="Build it",
        world=world_payload,
        virtual_now="2026-12-19T10:00:00Z",
    )
    assert replay == first
    assert reg.get_factory_token("ord-replay-1") == "ftok-replay-111"
    assert reg.get_app_token("ord-replay-1") == "atok-replay-222"
    assert reg.get_webhook_secret("ord-replay-1") == "whsec_dGVzdGtleQ=="
