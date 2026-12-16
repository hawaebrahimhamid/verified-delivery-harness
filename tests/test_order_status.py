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
