import pytest

from app.handlers import order_status, submit_order
from app.order_store import OrderStore


@pytest.fixture(autouse=True)
def test_orders(tmp_path, monkeypatch):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    return store


def test_order_status_returns_queued_order():
    submit_order(
        order_id="order-101",
        run_id="run-101",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    result = order_status("order-101")

    assert result["order_id"] == "order-101"
    assert result["state"] == "queued"
    assert result["stage"] == "Order accepted"


def test_order_status_handles_unknown_order():
    result = order_status("unknown-order")

    assert result["order_id"] == "unknown-order"
    assert result["state"] == "failed"


def test_order_status_returns_release_as_string(test_orders):
    submit_order(
        order_id="order-102",
        run_id="run-101",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    order = test_orders["order-102"]
    order["state"] = "live"
    order["release"] = "1.0.0"
    test_orders["order-102"] = order

    result = order_status("order-102")

    assert result["state"] == "live"
    assert result["release"] == "1.0.0"
    assert isinstance(result["release"], str)


def test_order_status_omits_missing_or_none_stage(test_orders):
    test_orders["order-103"] = {
        "order_id": "order-103",
        "state": "queued",
    }
    test_orders["order-104"] = {
        "order_id": "order-104",
        "state": "queued",
        "stage": None,
    }

    missing_stage_result = order_status("order-103")
    none_stage_result = order_status("order-104")

    assert "stage" not in missing_stage_result
    assert missing_stage_result["state"] == "queued"
    assert "stage" not in none_stage_result
    assert none_stage_result["state"] == "queued"


def test_order_status_includes_stored_failure_note(test_orders):
    submit_order(
        order_id="order-105",
        run_id="run-101",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    test_orders.update(
        "order-105",
        state="failed",
        stage="Verification",
        note="Service check failed.",
    )

    result = order_status("order-105")

    assert result["order_id"] == "order-105"
    assert result["state"] == "failed"
    assert result["stage"] == "Verification"
    assert result["note"] == "Service check failed."


def test_order_status_coerces_release_to_string(test_orders):
    submit_order(
        order_id="order-106",
        run_id="run-101",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    test_orders.update("order-106", state="live", release=42)

    result = order_status("order-106")

    assert result["release"] == "42"
    assert isinstance(result["release"], str)


def test_order_status_omits_release_when_absent(test_orders):
    submit_order(
        order_id="order-107",
        run_id="run-101",
        kind="new_product",
        client_name="Test Client",
        request_text="Build an application",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T10:00:00Z",
    )

    queued_result = order_status("order-107")
    assert "release" not in queued_result

    test_orders["order-108"] = {
        "order_id": "order-108",
        "state": "running",
        "stage": "Deploying",
    }
    absent_key_result = order_status("order-108")
    assert "release" not in absent_key_result
