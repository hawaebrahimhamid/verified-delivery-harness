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
        client_name="Different Client",
        request_text="Different request",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T11:00:00Z",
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
