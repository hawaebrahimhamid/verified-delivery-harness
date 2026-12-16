from app.order_store import OrderStore


def test_save_and_retrieve_order(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    order_data = {
        "order_id": "order-001",
        "state": "queued",
        "stage": "Order accepted",
    }

    store["order-001"] = order_data

    assert store["order-001"] == order_data
    assert store.get("order-001") == order_data


def test_checks_whether_order_exists(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    assert "order-001" not in store

    store["order-001"] = {"order_id": "order-001", "state": "queued"}

    assert "order-001" in store


def test_returns_correct_number_of_orders(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    assert len(store) == 0

    store["order-001"] = {"order_id": "order-001", "state": "queued"}
    store["order-002"] = {"order_id": "order-002", "state": "queued"}

    assert len(store) == 2

    store["order-001"] = {"order_id": "order-001", "state": "live"}

    assert len(store) == 2


def test_preserves_order_across_store_instances(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    order_data = {
        "order_id": "order-001",
        "state": "live",
        "release": "1.0.0",
    }

    first_store = OrderStore(db_path)
    first_store["order-001"] = order_data

    second_store = OrderStore(db_path)

    assert "order-001" in second_store
    assert second_store["order-001"] == order_data


def test_returns_default_for_unknown_order(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    assert store.get("unknown-order") is None
    assert store.get("unknown-order", "missing") == "missing"
