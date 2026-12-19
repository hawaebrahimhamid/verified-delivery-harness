import copy
import sqlite3
import threading

import pytest

from app.order_store import OrderStore
from app.policies.build_ledger import (
    BuildLedgerValidationError,
    create_build_record,
)
from app.policies.product_mold import (
    MoldValidationError,
    create_product_mold,
    derive_change_order_mold,
)
from app.policies.release import ReleaseValidationError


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


def test_update_persists_changes(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    store["order-001"] = {
        "order_id": "order-001",
        "client_name": "Test Client",
        "state": "queued",
        "stage": "Order accepted",
    }

    updated = store.update("order-001", state="live", release="1.0.0")

    expected = {
        "order_id": "order-001",
        "client_name": "Test Client",
        "state": "live",
        "stage": "Order accepted",
        "release": "1.0.0",
    }
    assert updated == expected
    assert store["order-001"] == expected

    store.update("order-001", {"stage": "Delivered"})
    assert store["order-001"]["stage"] == "Delivered"


def test_update_persists_across_store_instances(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    first_store = OrderStore(db_path)
    first_store["order-001"] = {
        "order_id": "order-001",
        "state": "queued",
        "stage": "Order accepted",
        "release": None,
    }

    first_store.update("order-001", state="live", release="1.0.0")

    second_store = OrderStore(db_path)

    assert second_store["order-001"]["state"] == "live"
    assert second_store["order-001"]["release"] == "1.0.0"
    assert second_store["order-001"]["stage"] == "Order accepted"


def test_update_unknown_order_raises_key_error(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    with pytest.raises(KeyError):
        store.update("unknown-order", state="live")

    assert "unknown-order" not in store
    assert len(store) == 0


def test_concurrent_updates_preserve_distinct_fields(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    store["order-001"] = {
        "order_id": "order-001",
        "state": "queued",
        "release": None,
    }

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def apply_update(fields: dict[str, str]) -> None:
        worker_store = OrderStore(db_path)
        try:
            barrier.wait(timeout=5)
            worker_store.update("order-001", fields)
        except Exception as exc:
            errors.append(exc)

    thread_one = threading.Thread(
        target=apply_update,
        args=({"state": "live"},),
    )
    thread_two = threading.Thread(
        target=apply_update,
        args=({"release": "1.0.0"},),
    )

    thread_one.start()
    thread_two.start()
    thread_one.join()
    thread_two.join()

    assert errors == []
    assert store["order-001"] == {
        "order_id": "order-001",
        "state": "live",
        "release": "1.0.0",
    }


def test_create_if_absent_inserts_once_and_preserves_existing(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    original = {"order_id": "order-001", "state": "queued"}
    conflicting = {"order_id": "order-001", "state": "failed"}

    created, stored = store.create_if_absent("order-001", original)
    assert created is True
    assert stored == original

    created_again, existing = store.create_if_absent("order-001", conflicting)
    assert created_again is False
    assert existing == original
    assert store["order-001"] == original


def test_product_insertion_and_retrieval(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    assert store.get_live_release("prod-001") is None

    release_data = {
        "product_id": "prod-001",
        "version": "1.0.0",
        "order_id": "order-001",
    }
    saved = store.set_live_release("prod-001", release_data)

    assert saved == release_data
    assert store.get_live_release("prod-001") == release_data


def test_product_persists_across_store_instances(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    release_data = {
        "product_id": "prod-001",
        "version": "1.2.0",
        "endpoint": "https://service.example.com",
    }

    first_store = OrderStore(db_path)
    first_store.set_live_release("prod-001", release_data)

    second_store = OrderStore(db_path)
    assert second_store.get_live_release("prod-001") == release_data


def test_updating_product_does_not_modify_orders(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    original_order = {
        "order_id": "order-001",
        "product_id": "prod-001",
        "kind": "new_product",
        "state": "queued",
        "stage": "Order accepted",
        "release": None,
    }
    store["order-001"] = original_order

    store.set_live_release(
        "prod-001",
        {"version": "1.0.0", "order_id": "order-001"},
    )
    store.set_live_release(
        "prod-001",
        {"version": "2.0.0", "order_id": "order-002"},
    )

    assert store["order-001"] == original_order
    assert store.get_live_release("prod-001")["version"] == "2.0.0"


def test_atomic_delivery_claim_and_retrieval(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    assert store.get_delivery("req-001") is None

    fingerprint = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"sku": "A-1", "qty": 2},
    }

    outcome, record = store.claim_delivery("req-001", fingerprint)

    assert outcome == "created"
    assert record == {
        "request_id": "req-001",
        "fingerprint": fingerprint,
        "status": "in_flight",
        "response": None,
    }
    assert store.get_delivery("req-001") == record


def test_identical_duplicate_delivery_claim(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    fingerprint = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"a": 1, "b": 2},
    }
    store.claim_delivery("req-002", fingerprint)

    reordered_fingerprint = {
        "payload": {"b": 2, "a": 1},
        "virtual_now": "2026-12-16T10:00:00Z",
        "kind": "lookup",
        "product_id": "prod-001",
    }

    outcome, record = store.claim_delivery("req-002", reordered_fingerprint)

    assert outcome == "existing"
    assert record["status"] == "in_flight"
    assert record["fingerprint"] == fingerprint
    assert record["response"] is None


def test_conflicting_delivery_claim_preserves_original_record(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    original_fp = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"sku": "A-1"},
    }
    conflicting_fp = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"sku": "B-2"},
    }

    store.claim_delivery("req-003", original_fp)
    outcome, record = store.claim_delivery("req-003", conflicting_fp)

    assert outcome == "conflict"
    assert record["fingerprint"] == original_fp
    assert record["status"] == "in_flight"

    expected_response = {
        "request_id": "req-003",
        "status": "handled",
        "served_by_version": "1.0.0",
        "summary": "Done",
    }
    store.finalize_delivery("req-003", expected_response)

    outcome_after, record_after = store.claim_delivery("req-003", conflicting_fp)
    assert outcome_after == "conflict"
    assert record_after["status"] == "finalized"
    assert record_after["fingerprint"] == original_fp
    assert record_after["response"] == expected_response


def test_finalized_delivery_response_persists_across_instances(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    fingerprint = {
        "product_id": "prod-001",
        "kind": "submit",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"note": "hello"},
    }
    response = {
        "request_id": "req-004",
        "status": "deferred",
        "served_by_version": "1.0.0",
        "summary": "Awaiting manager approval.",
    }

    first_store = OrderStore(db_path)
    first_store.claim_delivery("req-004", fingerprint)
    finalized = first_store.finalize_delivery("req-004", response)

    assert finalized["status"] == "finalized"
    assert finalized["response"] == response

    second_store = OrderStore(db_path)
    reloaded = second_store.get_delivery("req-004")
    assert reloaded == {
        "request_id": "req-004",
        "fingerprint": fingerprint,
        "status": "finalized",
        "response": response,
    }

    outcome, duplicate_record = second_store.claim_delivery("req-004", fingerprint)
    assert outcome == "existing"
    assert duplicate_record["status"] == "finalized"
    assert duplicate_record["response"] == response


def test_finalize_delivery_requires_existing_in_flight_claim(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    with pytest.raises(KeyError):
        store.finalize_delivery(
            "unknown-req",
            {"request_id": "unknown-req", "status": "handled"},
        )

    assert store.get_delivery("unknown-req") is None

    fingerprint = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {},
    }
    first_response = {
        "request_id": "req-005",
        "status": "handled",
        "served_by_version": "1.0.0",
        "summary": "Original",
    }
    store.claim_delivery("req-005", fingerprint)
    store.finalize_delivery("req-005", first_response)

    with pytest.raises(ValueError):
        store.finalize_delivery(
            "req-005",
            {
                "request_id": "req-005",
                "status": "rejected",
                "summary": "Overwrite attempt",
            },
        )

    assert store.get_delivery("req-005")["response"] == first_response


def test_concurrent_delivery_claims_are_atomic(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    # Initialize schema before launching concurrent workers.
    store = OrderStore(db_path)

    fp_a = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"worker": "A"},
    }
    fp_b = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"worker": "B"},
    }

    barrier = threading.Barrier(2)
    results: list[tuple[str, dict]] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def try_claim(fp: dict) -> None:
        worker_store = OrderStore(db_path)
        try:
            barrier.wait(timeout=5)
            outcome_and_record = worker_store.claim_delivery("req-concurrent", fp)
            with lock:
                results.append(outcome_and_record)
        except Exception as exc:
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=try_claim, args=(fp_a,))
    t2 = threading.Thread(target=try_claim, args=(fp_b,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []
    outcomes = [outcome for outcome, _ in results]
    assert sorted(outcomes) == ["conflict", "created"]

    winner_record = next(rec for outcome, rec in results if outcome == "created")
    assert store.get_delivery("req-concurrent") == winner_record

    # Also verify concurrent identical claims produce one "created" and one "existing".
    barrier_identical = threading.Barrier(2)
    identical_results: list[tuple[str, dict]] = []

    def try_identical_claim() -> None:
        worker_store = OrderStore(db_path)
        try:
            barrier_identical.wait(timeout=5)
            outcome_and_record = worker_store.claim_delivery(
                "req-concurrent-same", fp_a
            )
            with lock:
                identical_results.append(outcome_and_record)
        except Exception as exc:
            with lock:
                errors.append(exc)

    t3 = threading.Thread(target=try_identical_claim)
    t4 = threading.Thread(target=try_identical_claim)
    t3.start()
    t4.start()
    t3.join()
    t4.join()

    assert errors == []
    assert sorted(outcome for outcome, _ in identical_results) == [
        "created",
        "existing",
    ]


def test_claim_delivery_distinguishes_bool_and_int_fingerprints(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    bool_fingerprint = {
        "product_id": "prod-001",
        "kind": "check",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"flag": True},
    }
    int_fingerprint = {
        "product_id": "prod-001",
        "kind": "check",
        "virtual_now": "2026-12-16T10:00:00Z",
        "payload": {"flag": 1},
    }

    created_outcome, created_record = store.claim_delivery(
        "req-bool-vs-int",
        bool_fingerprint,
    )
    conflict_outcome, conflict_record = store.claim_delivery(
        "req-bool-vs-int",
        int_fingerprint,
    )

    assert created_outcome == "created"
    assert conflict_outcome == "conflict"
    assert conflict_record == created_record
    assert type(conflict_record["fingerprint"]["payload"]["flag"]) is bool


def _build_test_mold(
    *,
    product_id: str = "prod-001",
    order_id: str = "order-001",
    version: int = 1,
    order_kind: str = "new_product",
    parent_version: int | None = None,
    purpose: str = "Track customer returns.",
    virtual_now: str = "2026-12-16T09:00:00Z",
) -> dict:
    return create_product_mold(
        product_id=product_id,
        order_id=order_id,
        version=version,
        order_kind=order_kind,
        parent_version=parent_version,
        purpose=purpose,
        virtual_now=virtual_now,
        scope_in=[{"item": "Intake", "provenance": "user_provided"}],
        capabilities=[
            {
                "id": "cap-1",
                "name": "Intake",
                "description": "Accept return requests.",
                "provenance": "user_provided",
            }
        ],
        decisions=[
            {
                "decision_id": "dec-1",
                "topic": "Window",
                "choice": "30 days",
                "provenance": "inferred_default",
                "reason": "Default store return policy.",
            }
        ],
        completeness_status="ready_for_build",
    )


def test_save_and_retrieve_explicit_product_mold_version(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    mold_v1 = _build_test_mold(version=1)

    saved = store.save_product_mold(mold_v1)

    assert saved == mold_v1
    assert store.get_product_mold("prod-001", version=1) == mold_v1


def test_get_product_mold_returns_latest_when_version_omitted(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    mold_v1 = _build_test_mold(version=1, purpose="Initial scope")
    mold_v2 = derive_change_order_mold(
        mold_v1,
        order_id="order-002",
        virtual_now="2026-12-16T10:00:00Z",
        updates={"purpose": "Expanded scope"},
    )

    store.save_product_mold(mold_v1)
    store.save_product_mold(mold_v2)

    assert store.get_product_mold("prod-001") == mold_v2
    assert store.get_product_mold("prod-001", version=1) == mold_v1
    assert store.get_product_mold("prod-001", version=2) == mold_v2


def test_list_product_mold_versions_returns_ascending_history(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    mold_v1 = _build_test_mold(version=1, purpose="V1")
    mold_v2 = derive_change_order_mold(
        mold_v1,
        order_id="order-002",
        virtual_now="2026-12-16T10:00:00Z",
        updates={"purpose": "V2"},
    )
    mold_v3 = derive_change_order_mold(
        mold_v2,
        order_id="order-003",
        virtual_now="2026-12-16T11:00:00Z",
        updates={"purpose": "V3"},
    )

    # Save out of order to prove ORDER BY version ASC.
    store.save_product_mold(mold_v3)
    store.save_product_mold(mold_v1)
    store.save_product_mold(mold_v2)

    history = store.list_product_mold_versions("prod-001")
    assert [m["version"] for m in history] == [1, 2, 3]
    assert [m["purpose"] for m in history] == ["V1", "V2", "V3"]


def test_duplicate_mold_version_is_rejected_without_overwriting(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    original = _build_test_mold(version=1, purpose="Original purpose")
    conflicting = _build_test_mold(version=1, purpose="Overwritten purpose")

    store.save_product_mold(original)

    with pytest.raises(ValueError):
        store.save_product_mold(conflicting)

    assert store.get_product_mold("prod-001", version=1) == original


def test_append_product_mold_version_assigns_sequential_versions(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    draft_v1 = _build_test_mold(
        product_id="other-ignored",
        order_id="order-001",
        version=1,
        purpose="Draft 1",
    )
    draft_v1["version"] = 99
    draft_v1_snapshot = copy.deepcopy(draft_v1)

    saved_v1 = store.append_product_mold_version("prod-001", draft_v1)
    assert draft_v1 == draft_v1_snapshot
    assert saved_v1["product_id"] == "prod-001"
    assert saved_v1["version"] == 1

    draft_v2 = derive_change_order_mold(
        saved_v1,
        order_id="order-002",
        virtual_now="2026-12-16T10:30:00Z",
        updates={"purpose": "Draft 2"},
    )
    saved_v2 = store.append_product_mold_version("prod-001", draft_v2)
    assert saved_v2["version"] == 2
    assert saved_v2["parent_version"] == 1

    # Invalid molds still fail validation without inserting.
    bad_draft = copy.deepcopy(draft_v1)
    bad_draft["purpose"] = "   "
    with pytest.raises(MoldValidationError):
        store.append_product_mold_version("prod-001", bad_draft)

    # Derived version (> 1) without parent_version must be rejected, not invented.
    missing_parent_draft = _build_test_mold(
        product_id="prod-001",
        order_id="order-003",
        version=1,
        order_kind="new_product",
        parent_version=None,
        purpose="Missing parent draft",
    )
    with pytest.raises(MoldValidationError):
        store.append_product_mold_version("prod-001", missing_parent_draft)

    # Derived new_product mold with valid parent_version succeeds at version 3.
    valid_derived_new_product = _build_test_mold(
        product_id="prod-001",
        order_id="order-001",
        version=2,
        order_kind="new_product",
        parent_version=1,
        purpose="Refined new_product mold",
    )
    saved_v3 = store.append_product_mold_version(
        "prod-001",
        valid_derived_new_product,
    )
    assert saved_v3["version"] == 3
    assert saved_v3["parent_version"] == 1

    assert len(store.list_product_mold_versions("prod-001")) == 3


def test_concurrent_append_product_mold_versions_are_atomic(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    # Seed v1 so concurrent derived appends each carry valid parent_version=1.
    v1 = store.append_product_mold_version(
        "prod-concurrent",
        _build_test_mold(
            product_id="prod-concurrent",
            order_id="order-base",
            version=1,
            purpose="Base v1",
        ),
    )

    worker_count = 4
    barrier = threading.Barrier(worker_count)
    appended_versions: list[int] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def append_worker(idx: int) -> None:
        worker_store = OrderStore(db_path)
        draft = derive_change_order_mold(
            v1,
            order_id=f"order-{idx}",
            virtual_now="2026-12-16T10:00:00Z",
            updates={"purpose": f"Concurrent build {idx}"},
        )
        try:
            barrier.wait(timeout=5)
            saved = worker_store.append_product_mold_version(
                "prod-concurrent",
                draft,
            )
            with lock:
                appended_versions.append(saved["version"])
        except Exception as exc:
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=append_worker, args=(i,))
        for i in range(worker_count)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert errors == []
    assert sorted(appended_versions) == [2, 3, 4, 5]

    persisted = store.list_product_mold_versions("prod-concurrent")
    assert [m["version"] for m in persisted] == [1, 2, 3, 4, 5]


def test_concurrent_initial_v1_append_does_not_invent_parent_version(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    barrier = threading.Barrier(2)
    saved_versions: list[int] = []
    validation_errors: list[MoldValidationError] = []
    lock = threading.Lock()

    def append_initial(idx: int) -> None:
        worker_store = OrderStore(db_path)
        draft = _build_test_mold(
            product_id="prod-race-v1",
            order_id=f"order-init-{idx}",
            version=1,
            parent_version=None,
            purpose=f"Initial {idx}",
        )
        try:
            barrier.wait(timeout=5)
            saved = worker_store.append_product_mold_version(
                "prod-race-v1",
                draft,
            )
            with lock:
                saved_versions.append(saved["version"])
        except MoldValidationError as exc:
            with lock:
                validation_errors.append(exc)

    t1 = threading.Thread(target=append_initial, args=(1,))
    t2 = threading.Thread(target=append_initial, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert saved_versions == [1]
    assert len(validation_errors) == 1
    assert len(store.list_product_mold_versions("prod-race-v1")) == 1


def test_get_product_mold_by_order_and_reopen_persistence(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    first_store = OrderStore(db_path)
    mold_v1 = _build_test_mold(order_id="order-100", version=1, purpose="First")
    mold_v2 = _build_test_mold(
        order_id="order-100",
        version=2,
        parent_version=1,
        purpose="Refined for same order",
    )

    first_store.save_product_mold(mold_v1)
    first_store.save_product_mold(mold_v2)

    reopened_store = OrderStore(db_path)
    assert reopened_store.get_product_mold_by_order("order-100") == mold_v2
    assert reopened_store.get_product_mold("prod-001") == mold_v2
    assert reopened_store.get_product_mold("prod-001", version=1) == mold_v1


def test_missing_and_invalid_product_mold_queries(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    store.save_product_mold(_build_test_mold(version=1))

    assert store.get_product_mold("unknown-product") is None
    assert store.get_product_mold("prod-001", version=99) is None
    assert store.list_product_mold_versions("unknown-product") == []
    assert store.get_product_mold_by_order("unknown-order") is None

    for bad_id in ["", "   ", None, 123]:
        with pytest.raises(ValueError):
            store.get_product_mold(bad_id)
        with pytest.raises(ValueError):
            store.list_product_mold_versions(bad_id)
        with pytest.raises(ValueError):
            store.get_product_mold_by_order(bad_id)
        with pytest.raises(ValueError):
            store.append_product_mold_version(bad_id, _build_test_mold())

    for bad_version in [True, False, 0, -1, "1", 1.5]:
        with pytest.raises(ValueError):
            store.get_product_mold("prod-001", version=bad_version)


def test_clear_removes_product_mold_history(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    store["order-001"] = {"order_id": "order-001", "state": "queued"}
    store.set_live_release("prod-001", {"version": "1.0.0"})
    store.claim_delivery(
        "req-001",
        {
            "product_id": "prod-001",
            "kind": "lookup",
            "virtual_now": "2026-12-16T09:00:00Z",
            "payload": {},
        },
    )
    store.save_product_mold(_build_test_mold(version=1))

    store.clear()

    assert len(store) == 0
    assert store.get_live_release("prod-001") is None
    assert store.get_delivery("req-001") is None
    assert store.get_product_mold("prod-001") is None
    assert store.list_product_mold_versions("prod-001") == []


def test_mold_persistence_preserves_orders_deliveries_and_live_releases(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    existing_order = {
        "order_id": "order-001",
        "product_id": "prod-001",
        "kind": "new_product",
        "state": "queued",
        "stage": "Order accepted",
        "release": None,
    }
    store["order-001"] = existing_order

    existing_release = {"version": "1.0.0", "order_id": "order-001"}
    store.set_live_release("prod-001", existing_release)

    delivery_fp = {
        "product_id": "prod-001",
        "kind": "lookup",
        "virtual_now": "2026-12-16T09:00:00Z",
        "payload": {"id": 1},
    }
    delivery_resp = {
        "request_id": "req-001",
        "status": "handled",
        "served_by_version": "1.0.0",
        "summary": "OK",
    }
    store.claim_delivery("req-001", delivery_fp)
    store.finalize_delivery("req-001", delivery_resp)

    # Save and append product molds for the same product.
    mold_v1 = store.append_product_mold_version(
        "prod-001",
        _build_test_mold(version=1, purpose="Initial mold"),
    )
    mold_v2 = store.append_product_mold_version(
        "prod-001",
        derive_change_order_mold(
            mold_v1,
            order_id="order-002",
            virtual_now="2026-12-16T11:00:00Z",
            updates={"purpose": "Change order mold"},
        ),
    )

    assert mold_v2["version"] == 2
    assert store["order-001"] == existing_order
    assert store.get_live_release("prod-001") == existing_release
    assert store.get_delivery("req-001")["response"] == delivery_resp

    # Updating live release still does not alter product_molds.
    updated_release = {"version": "2.0.0", "order_id": "order-002"}
    assert store.set_live_release("prod-001", updated_release) == updated_release
    assert store.get_live_release("prod-001") == updated_release
    assert store.list_product_mold_versions("prod-001") == [mold_v1, mold_v2]


def test_append_and_list_build_records_preserves_insertion_order(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    r1 = create_build_record(
        product="prod-001",
        order_id="order-001",
        stage="analyse",
        harness="planner",
        model="gemini-pro",
        tokens=100,
        cost=0.01,
        virtual_now="2026-12-16T10:00:00Z",
        outcome="passed",
        commit=None,
        mold_version=1,
    )
    r2 = create_build_record(
        product="prod-001",
        order_id="order-001",
        stage="plan",
        harness="planner",
        model="gemini-pro",
        tokens=200,
        cost=0.02,
        virtual_now="2026-12-16T10:00:00Z",
        outcome="passed",
        commit=None,
        mold_version=1,
    )
    r3 = create_build_record(
        product="prod-001",
        order_id="order-002",
        stage="implement",
        harness="codex-cli",
        model="gpt-5",
        tokens=500,
        cost=0.05,
        virtual_now="2026-12-16T10:05:00Z",
        outcome="passed",
        commit="a1b2c3d",
        mold_version=2,
    )
    other_product = create_build_record(
        product="prod-002",
        order_id="order-003",
        stage="evaluate",
        harness="evaluator",
        model="gpt-5",
        tokens=50,
        cost=0.005,
        virtual_now="2026-12-16T10:10:00Z",
        outcome="passed",
        commit=None,
    )

    assert store.append_build_record(r1) == r1
    assert store.append_build_record(r2) == r2
    assert store.append_build_record(r3) == r3
    assert store.append_build_record(other_product) == other_product

    assert store.list_build_records_by_product("prod-001") == [r1, r2, r3]
    assert store.list_build_records_by_product("prod-002") == [other_product]
    assert store.list_build_records_by_product("unknown-prod") == []

    assert store.list_build_records_by_order("order-001") == [r1, r2]
    assert store.list_build_records_by_order("order-002") == [r3]
    assert store.list_build_records_by_order("unknown-order") == []


def test_build_record_validation_failure_does_not_write_and_preserves_input(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    invalid_record = {
        "product": "prod-001",
        "order_id": "order-001",
        "stage": "implement",
        "harness": "codex-cli",
        "model": "gpt-5",
        "tokens": True,
        "cost": 0.01,
        "time": "2026-12-16T10:00:00Z",
        "outcome": "passed",
        "commit": None,
    }
    with pytest.raises(BuildLedgerValidationError):
        store.append_build_record(invalid_record)

    assert store.list_build_records_by_product("prod-001") == []

    valid_input = {
        "product": "prod-001",
        "order_id": "order-001",
        "stage": "implement",
        "harness": "codex-cli",
        "model": "gpt-5",
        "tokens": 120,
        "cost": 0.01,
        "time": "2026-12-16T10:00:00Z",
        "outcome": "passed",
        "commit": "abcdef1",
        "details": {"files": ["app.py"]},
    }
    input_snapshot = copy.deepcopy(valid_input)

    saved = store.append_build_record(valid_input)
    assert valid_input == input_snapshot

    # Mutating returned records must not mutate caller input or persisted data.
    saved["details"]["files"].append("hacked.py")
    saved["outcome"] = "failed"
    assert valid_input == input_snapshot

    listed = store.list_build_records_by_product("prod-001")
    assert listed == [input_snapshot]
    listed[0]["details"]["files"].append("mutated_list.py")
    assert store.list_build_records_by_order("order-001") == [input_snapshot]


def test_register_and_get_product_repo_rules(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    assert store.get_product_repo("prod-001") is None

    created = store.register_product_repo("prod-001", "/repos/prod-001")
    assert created == {
        "product_id": "prod-001",
        "repo_path": "/repos/prod-001",
    }
    assert store.get_product_repo("prod-001") == created

    # Mutating returned dict does not affect stored record.
    created["repo_path"] = "/repos/tampered"
    assert store.get_product_repo("prod-001") == {
        "product_id": "prod-001",
        "repo_path": "/repos/prod-001",
    }

    # Same product + same path is idempotent.
    again = store.register_product_repo("prod-001", "/repos/prod-001")
    assert again == {
        "product_id": "prod-001",
        "repo_path": "/repos/prod-001",
    }

    # Same product + different path is rejected without overwriting.
    with pytest.raises(ValueError):
        store.register_product_repo("prod-001", "/repos/prod-001-alt")
    assert store.get_product_repo("prod-001")["repo_path"] == "/repos/prod-001"

    # Different product + already-registered path is rejected.
    with pytest.raises(ValueError):
        store.register_product_repo("prod-002", "/repos/prod-001")
    assert store.get_product_repo("prod-002") is None

    for bad_arg in ["", "   ", None, 123]:
        with pytest.raises(ValueError):
            store.register_product_repo(bad_arg, "/repos/valid")
        with pytest.raises(ValueError):
            store.register_product_repo("prod-valid", bad_arg)
        with pytest.raises(ValueError):
            store.get_product_repo(bad_arg)
        with pytest.raises(ValueError):
            store.list_build_records_by_product(bad_arg)
        with pytest.raises(ValueError):
            store.list_build_records_by_order(bad_arg)


def test_build_ledger_and_product_repos_persist_and_clear(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    first_store = OrderStore(db_path)

    record = create_build_record(
        product="prod-001",
        order_id="order-001",
        stage="evaluate",
        harness="evaluator",
        model="gpt-5",
        tokens=300,
        cost=0.03,
        virtual_now="2026-12-16T12:00:00Z",
        outcome="passed",
        commit="1234567",
    )
    first_store.append_build_record(record)
    first_store.register_product_repo("prod-001", "/repos/prod-001")

    reopened_store = OrderStore(db_path)
    assert reopened_store.list_build_records_by_product("prod-001") == [record]
    assert reopened_store.list_build_records_by_order("order-001") == [record]
    assert reopened_store.get_product_repo("prod-001") == {
        "product_id": "prod-001",
        "repo_path": "/repos/prod-001",
    }

    reopened_store.clear()
    assert reopened_store.list_build_records_by_product("prod-001") == []
    assert reopened_store.list_build_records_by_order("order-001") == []
    assert reopened_store.get_product_repo("prod-001") is None


def test_existing_database_upgrade_and_backward_compatibility(tmp_path):
    db_path = tmp_path / "legacy_orders.sqlite3"

    # Simulate an existing database created before Step 8.3b tables existed.
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            """
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                data_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE products (
                product_id TEXT PRIMARY KEY,
                data_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO orders (order_id, data_json)
            VALUES ('order-legacy', '{"order_id": "order-legacy", "state": "queued"}')
            """
        )
        connection.execute(
            """
            INSERT INTO products (product_id, data_json)
            VALUES ('prod-legacy', '{"version": "1.0.0"}')
            """
        )
        connection.commit()
    finally:
        connection.close()

    store = OrderStore(db_path)
    assert store["order-legacy"] == {
        "order_id": "order-legacy",
        "state": "queued",
    }
    assert store.get_live_release("prod-legacy") == {"version": "1.0.0"}

    # New operations do not disturb legacy orders or products.
    ledger_entry = create_build_record(
        product="prod-legacy",
        order_id="order-legacy",
        stage="analyse",
        harness="planner",
        model="gpt-5",
        tokens=10,
        cost=0.001,
        virtual_now="2026-12-16T09:00:00Z",
        outcome="passed",
        commit=None,
    )
    store.append_build_record(ledger_entry)
    store.register_product_repo("prod-legacy", "/repos/prod-legacy")

    assert store["order-legacy"] == {
        "order_id": "order-legacy",
        "state": "queued",
    }
    assert store.get_live_release("prod-legacy") == {"version": "1.0.0"}
    assert store.list_build_records_by_product("prod-legacy") == [ledger_entry]
    assert store.get_product_repo("prod-legacy") == {
        "product_id": "prod-legacy",
        "repo_path": "/repos/prod-legacy",
    }


def test_discovery_question_budget_per_order_persistence_and_clear(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    assert store.get_discovery_question_count("order-001") == 0

    for expected in range(1, 61):
        assert store.reserve_discovery_question("order-001") == expected

    assert store.get_discovery_question_count("order-001") == 60

    with pytest.raises(ValueError):
        store.reserve_discovery_question("order-001")

    assert store.get_discovery_question_count("order-001") == 60

    # Independent counter for a change order (even on the same product).
    assert store.get_discovery_question_count("order-002") == 0
    assert store.reserve_discovery_question("order-002") == 1

    # Survives reopening OrderStore.
    reopened = OrderStore(db_path)
    assert reopened.get_discovery_question_count("order-001") == 60
    assert reopened.get_discovery_question_count("order-002") == 1
    with pytest.raises(ValueError):
        reopened.reserve_discovery_question("order-001")

    reopened.clear()
    assert reopened.get_discovery_question_count("order-001") == 0
    assert reopened.get_discovery_question_count("order-002") == 0


def test_concurrent_discovery_question_reservations_enforce_cap(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    total_attempts = 65
    barrier = threading.Barrier(total_attempts)
    reserved_numbers: list[int] = []
    rejected: list[ValueError] = []
    lock = threading.Lock()

    def try_reserve() -> None:
        worker_store = OrderStore(db_path)
        barrier.wait(timeout=5)
        try:
            num = worker_store.reserve_discovery_question(
                "order-concurrent",
                max_questions=60,
            )
            with lock:
                reserved_numbers.append(num)
        except ValueError as exc:
            with lock:
                rejected.append(exc)

    threads = [
        threading.Thread(target=try_reserve) for _ in range(total_attempts)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert sorted(reserved_numbers) == list(range(1, 61))
    assert len(rejected) == 5
    assert store.get_discovery_question_count("order-concurrent") == 60


def _sample_release(
    *,
    product_id="prod-001",
    version="1.0.0",
    commit_sha="a1b2c3d4",
):
    return {
        "product_id": product_id,
        "version": version,
        "repo_url": f"https://git.example.com/org/{product_id}",
        "commit_sha": commit_sha,
        "image_digest": f"sha256:{'a1b2c3d4' * 8}",
        "endpoints": {"api": f"https://{product_id}.example.com"},
    }


def _seed_evaluating_order(store, order_id="order-001", product_id="prod-001"):
    store[order_id] = {
        "order_id": order_id,
        "product_id": product_id,
        "state": "building",
        "stage": "evaluate",
        "release": None,
    }


def test_release_attempts_persist_across_instances_and_support_multiple_attempts(
    tmp_path,
):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    _seed_evaluating_order(store, "order-001", "prod-001")

    first = store.create_release_attempt(
        "order-001",
        _sample_release(product_id="prod-001", version="1.0.0"),
        virtual_now="2026-12-16T10:00:00Z",
        note="Initial attempt",
    )
    assert first["status"] == "publication_pending"
    assert first["created_at_virtual"] == "2026-12-16T10:00:00Z"
    assert first["updated_at_virtual"] == "2026-12-16T10:00:00Z"
    assert first["published_at_virtual"] is None
    assert store.get_live_release("prod-001") is None

    failed = store.record_release_outcome(
        first["attempt_id"],
        "failed",
        virtual_now="2026-12-16T10:05:00Z",
        note="Smoke test failed",
    )
    assert failed["status"] == "failed"
    assert failed["updated_at_virtual"] == "2026-12-16T10:05:00Z"

    second = store.create_release_attempt(
        "order-001",
        _sample_release(product_id="prod-001", version="1.0.1"),
        virtual_now="2026-12-16T10:10:00Z",
    )
    assert second["attempt_id"] > first["attempt_id"]

    reopened = OrderStore(db_path)
    latest = reopened.get_release_by_order("order-001")
    assert latest == second
    assert reopened.get_release_attempt(first["attempt_id"]) == failed
    assert reopened.list_release_records_by_order("order-001") == [
        failed,
        second,
    ]
    assert reopened.list_release_records_by_product("prod-001") == [
        failed,
        second,
    ]


def test_release_attempt_rejects_missing_order_or_product_mismatch(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    with pytest.raises(ValueError):
        store.create_release_attempt(
            "missing-order",
            _sample_release(),
            virtual_now="2026-12-16T10:00:00Z",
        )

    _seed_evaluating_order(store, "order-001", "prod-001")
    with pytest.raises(ReleaseValidationError):
        store.create_release_attempt(
            "order-001",
            _sample_release(product_id="prod-other"),
            virtual_now="2026-12-16T10:00:00Z",
        )
    assert store.get_release_by_order("order-001") is None


def test_release_state_transitions_and_uncertain_reconciliation(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    _seed_evaluating_order(store, "order-001", "prod-001")

    pending = store.create_release_attempt(
        "order-001",
        _sample_release(),
        virtual_now="2026-12-16T10:00:00Z",
    )
    attempt_id = pending["attempt_id"]

    # Cannot create a concurrent pending attempt for the same order.
    with pytest.raises(ValueError):
        store.create_release_attempt(
            "order-001",
            _sample_release(),
            virtual_now="2026-12-16T10:01:00Z",
        )

    # Cannot mark published directly without promote_release + factory response.
    with pytest.raises(ValueError):
        store.record_release_outcome(
            attempt_id,
            "published",
            virtual_now="2026-12-16T10:02:00Z",
        )

    with pytest.raises(ValueError):
        store.record_release_outcome(
            attempt_id,
            "publication_pending",
            virtual_now="2026-12-16T10:02:00Z",
        )

    uncertain = store.record_release_outcome(
        attempt_id,
        "publication_uncertain",
        virtual_now="2026-12-16T10:03:00Z",
        note="MCP call timed out before response.",
    )
    assert uncertain["status"] == "publication_uncertain"

    # Uncertain outcome blocks new attempts and blocks outcome overwrites.
    with pytest.raises(ValueError):
        store.create_release_attempt(
            "order-001",
            _sample_release(),
            virtual_now="2026-12-16T10:04:00Z",
        )
    with pytest.raises(ValueError):
        store.record_release_outcome(
            attempt_id,
            "failed",
            virtual_now="2026-12-16T10:04:00Z",
        )

    # Explicit reconciliation unblocks future attempts.
    reconciled = store.reconcile_release_attempt(
        attempt_id,
        virtual_now="2026-12-16T10:05:00Z",
        note="Confirmed factory never recorded release.",
    )
    assert reconciled["status"] == "failed"
    assert reconciled["updated_at_virtual"] == "2026-12-16T10:05:00Z"

    # Reconciling non-uncertain attempt is rejected.
    with pytest.raises(ValueError):
        store.reconcile_release_attempt(
            attempt_id,
            virtual_now="2026-12-16T10:06:00Z",
            note="Duplicate reconciliation",
        )

    next_attempt = store.create_release_attempt(
        "order-001",
        _sample_release(version="1.0.1"),
        virtual_now="2026-12-16T10:07:00Z",
    )
    assert next_attempt["status"] == "publication_pending"


def test_promote_release_atomically_updates_release_product_and_order(
    tmp_path,
):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    _seed_evaluating_order(store, "order-001", "prod-001")

    pending = store.create_release_attempt(
        "order-001",
        _sample_release(product_id="prod-001", version="1.0.0"),
        virtual_now="2026-12-16T11:00:00Z",
    )
    factory_response = {
        "order_id": "order-001",
        "product_id": "prod-001",
        "version": "1.0.0",
        "seq": 12,
        "repeat": False,
    }

    published = store.promote_release(
        pending["attempt_id"],
        factory_response,
        virtual_now="2026-12-16T11:05:00Z",
        stage="Live",
        note="Accepted by Halden Trail",
    )

    assert published["status"] == "published"
    assert published["factory_response"] == factory_response
    assert published["published_at_virtual"] == "2026-12-16T11:05:00Z"
    assert published["updated_at_virtual"] == "2026-12-16T11:05:00Z"

    reopened = OrderStore(db_path)
    live = reopened.get_live_release("prod-001")
    assert live["version"] == "1.0.0"
    assert live["order_id"] == "order-001"
    assert live["factory_seq"] == 12
    assert live["published_at_virtual"] == "2026-12-16T11:05:00Z"

    order = reopened["order-001"]
    assert order["state"] == "live"
    assert order["stage"] == "Live"
    assert order["release"] == "1.0.0"
    assert order["note"] == "Accepted by Halden Trail"

    # Cannot promote or create another attempt once already published.
    with pytest.raises(ValueError):
        reopened.promote_release(
            pending["attempt_id"],
            factory_response,
            virtual_now="2026-12-16T11:06:00Z",
        )
    with pytest.raises(ValueError):
        reopened.create_release_attempt(
            "order-001",
            _sample_release(product_id="prod-001", version="1.0.1"),
            virtual_now="2026-12-16T11:06:00Z",
        )


def test_promote_release_rejects_invalid_or_mismatched_factory_response(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    _seed_evaluating_order(store, "order-001", "prod-001")
    store.set_live_release("prod-001", {"version": "0.9.0"})

    pending = store.create_release_attempt(
        "order-001",
        _sample_release(product_id="prod-001", version="1.0.0"),
        virtual_now="2026-12-16T11:00:00Z",
    )
    attempt_id = pending["attempt_id"]

    bad_responses = [
        None,
        {},
        {
            "order_id": "order-wrong",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": 1,
            "repeat": False,
        },
        {
            "order_id": "order-001",
            "product_id": "prod-wrong",
            "version": "1.0.0",
            "seq": 1,
            "repeat": False,
        },
        {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "2.0.0",
            "seq": 1,
            "repeat": False,
        },
        {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": True,
            "repeat": False,
        },
        {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": 1,
            "repeat": "false",
        },
    ]

    for bad_response in bad_responses:
        with pytest.raises((ReleaseValidationError, ValueError)):
            store.promote_release(
                attempt_id,
                bad_response,
                virtual_now="2026-12-16T11:05:00Z",
            )

    # Prior live release, pending status, and order state remain untouched.
    assert store.get_live_release("prod-001") == {"version": "0.9.0"}
    assert store.get_release_attempt(attempt_id)["status"] == (
        "publication_pending"
    )
    assert store["order-001"]["state"] == "building"
    assert store["order-001"]["release"] is None


def test_promote_release_rolls_back_all_tables_on_mid_transaction_error(
    tmp_path,
):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    _seed_evaluating_order(store, "order-002", "prod-001")
    store.set_live_release("prod-001", {"version": "1.0.0"})

    pending = store.create_release_attempt(
        "order-002",
        _sample_release(product_id="prod-001", version="2.0.0"),
        virtual_now="2026-12-16T12:00:00Z",
    )

    # Abort on UPDATE orders AFTER UPDATE releases and INSERT INTO products run.
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            """
            CREATE TRIGGER abort_order_update
            BEFORE UPDATE ON orders
            BEGIN
                SELECT RAISE(ABORT, 'simulated order update failure');
            END;
            """
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(sqlite3.DatabaseError):
        store.promote_release(
            pending["attempt_id"],
            {
                "order_id": "order-002",
                "product_id": "prod-001",
                "version": "2.0.0",
                "seq": 2,
                "repeat": False,
            },
            virtual_now="2026-12-16T12:05:00Z",
        )

    assert store.get_release_attempt(pending["attempt_id"])["status"] == (
        "publication_pending"
    )
    assert store.get_live_release("prod-001") == {"version": "1.0.0"}
    assert store["order-002"]["state"] == "building"
    assert store["order-002"]["release"] is None


def test_preserves_existing_live_release_across_failed_or_uncertain_attempts(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    _seed_evaluating_order(store, "order-001", "prod-001")
    _seed_evaluating_order(store, "order-002", "prod-001")

    r1 = store.create_release_attempt(
        "order-001",
        _sample_release(product_id="prod-001", version="1.0.0"),
        virtual_now="2026-12-16T10:00:00Z",
    )
    store.promote_release(
        r1["attempt_id"],
        {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": 1,
            "repeat": False,
        },
        virtual_now="2026-12-16T10:05:00Z",
    )

    r2 = store.create_release_attempt(
        "order-002",
        _sample_release(product_id="prod-001", version="2.0.0"),
        virtual_now="2026-12-16T11:00:00Z",
    )
    store.record_release_outcome(
        r2["attempt_id"],
        "publication_uncertain",
        virtual_now="2026-12-16T11:01:00Z",
        note="Network dropped",
    )

    # Attempting to promote failed/uncertain record must fail cleanly.
    with pytest.raises(ValueError):
        store.promote_release(
            r2["attempt_id"],
            {
                "order_id": "order-002",
                "product_id": "prod-001",
                "version": "2.0.0",
                "seq": 2,
                "repeat": False,
            },
            virtual_now="2026-12-16T11:02:00Z",
        )

    assert store.get_live_release("prod-001")["version"] == "1.0.0"


def test_independent_release_histories_and_clear(tmp_path):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    _seed_evaluating_order(store, "order-a", "prod-a")
    _seed_evaluating_order(store, "order-b", "prod-b")

    a1 = store.create_release_attempt(
        "order-a",
        _sample_release(product_id="prod-a", version="1.0.0"),
        virtual_now="2026-12-16T09:00:00Z",
    )
    b1 = store.create_release_attempt(
        "order-b",
        _sample_release(product_id="prod-b", version="0.1.0"),
        virtual_now="2026-12-16T09:30:00Z",
    )

    assert store.list_release_records_by_product("prod-a") == [a1]
    assert store.list_release_records_by_product("prod-b") == [b1]
    assert store.list_release_records_by_product("prod-none") == []

    for bad_attempt in (True, False, 0, -1, "1", None):
        with pytest.raises(ValueError):
            store.get_release_attempt(bad_attempt)

    store.clear()
    assert store.get_release_by_order("order-a") is None
    assert store.list_release_records_by_product("prod-a") == []
    assert store.list_release_records_by_product("prod-b") == []


def test_webhook_event_persistence_idempotency_conflict_and_clear(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    payload = {
        "type": "approval.decided",
        "data": {"order_id": "order-001", "decision": "approved"},
    }
    outcome, claimed = store.claim_webhook_event(
        "wh_001",
        event_type="approval.decided",
        payload=payload,
        order_id="order-001",
        received_at_virtual="2026-12-16T10:00:00Z",
    )
    assert outcome == "created"
    assert claimed["status"] == "in_flight"
    assert claimed["result"] is None
    assert len(claimed["payload_sha256"]) == 64
    assert claimed["received_at_virtual"] == "2026-12-16T10:00:00Z"

    # Reordered keys produce identical canonical SHA-256 fingerprint -> existing.
    outcome_dup, existing = store.claim_webhook_event(
        "wh_001",
        event_type="approval.decided",
        payload={
            "data": {"decision": "approved", "order_id": "order-001"},
            "type": "approval.decided",
        },
        order_id="order-001",
        received_at_virtual="2026-12-16T10:05:00Z",
    )
    assert outcome_dup == "existing"
    assert existing["status"] == "in_flight"

    stored_result = {
        "accepted": True,
        "webhook_id": "wh_001",
        "event_type": "approval.decided",
        "order_id": "order-001",
        "status": "recorded",
        "trusted": False,
    }
    finalized = store.finalize_webhook_event("wh_001", stored_result)
    assert finalized["status"] == "recorded"
    assert finalized["result"] == stored_result

    # Cannot finalize an already-finalized webhook event.
    with pytest.raises(ValueError):
        store.finalize_webhook_event("wh_001", {"accepted": False})

    # Conflicting payload or bool vs int triggers conflict without overwriting.
    outcome_conflict, preserved = store.claim_webhook_event(
        "wh_001",
        event_type="approval.decided",
        payload={
            "type": "approval.decided",
            "data": {"order_id": "order-001", "decision": "denied"},
        },
        order_id="order-001",
    )
    assert outcome_conflict == "conflict"
    assert preserved["status"] == "recorded"
    assert preserved["result"] == stored_result

    reopened = OrderStore(db_path)
    assert reopened.get_webhook_event("wh_001") == finalized
    assert reopened.list_webhook_events_by_order("order-001") == [finalized]

    # bool vs int fingerprint distinction
    reopened.claim_webhook_event(
        "wh_bool",
        event_type="approval.decided",
        payload={"type": "approval.decided", "data": {"flag": True}},
    )
    bool_conflict, _ = reopened.claim_webhook_event(
        "wh_bool",
        event_type="approval.decided",
        payload={"type": "approval.decided", "data": {"flag": 1}},
    )
    assert bool_conflict == "conflict"

    # Rejects credential keys in payload or result.
    with pytest.raises(ValueError):
        reopened.claim_webhook_event(
            "wh_bad",
            event_type="approval.decided",
            payload={"type": "approval.decided", "webhook_secret": "whsec_x"},
        )

    reopened.clear()
    assert reopened.get_webhook_event("wh_001") is None
    assert reopened.list_webhook_events_by_order("order-001") == []


def test_concurrent_webhook_claims_produce_single_winner(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    OrderStore(db_path)

    worker_count = 6
    barrier = threading.Barrier(worker_count)
    outcomes: list[str] = []
    lock = threading.Lock()
    payload = {
        "type": "refund.settled",
        "data": {"order_id": "order-conc", "refund_id": "ref-1"},
    }

    def worker() -> None:
        worker_store = OrderStore(db_path)
        barrier.wait(timeout=5)
        outcome, _ = worker_store.claim_webhook_event(
            "wh_concurrent",
            event_type="refund.settled",
            payload=payload,
            order_id="order-conc",
        )
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert sorted(outcomes) == ["created"] + ["existing"] * (worker_count - 1)


def test_record_webhook_event_is_atomic_idempotent_and_safe_on_error(tmp_path):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)

    payload = {
        "type": "approval.decided",
        "data": {"order_id": "order-atom", "approved": True},
    }
    stored_result = {
        "accepted": True,
        "webhook_id": "wh_atom_1",
        "event_type": "approval.decided",
        "order_id": "order-atom",
        "status": "recorded",
        "trusted": False,
    }

    outcome, created = store.record_webhook_event(
        "wh_atom_1",
        event_type="approval.decided",
        payload=payload,
        result=stored_result,
        order_id="order-atom",
        received_at_virtual="2026-12-16T10:00:00Z",
    )
    assert outcome == "created"
    assert created["status"] == "recorded"
    assert created["result"] == stored_result

    # Identical retry returns original result without overwriting.
    dup_outcome, existing = store.record_webhook_event(
        "wh_atom_1",
        event_type="approval.decided",
        payload=payload,
        result={"accepted": False},
        order_id="order-atom",
        received_at_virtual="2026-12-16T10:01:00Z",
    )
    assert dup_outcome == "existing"
    assert existing["status"] == "recorded"
    assert existing["result"] == stored_result

    # Conflict preserves first record.
    conflict_outcome, preserved = store.record_webhook_event(
        "wh_atom_1",
        event_type="approval.decided",
        payload={
            "type": "approval.decided",
            "data": {"order_id": "order-atom", "approved": False},
        },
        result=stored_result,
        order_id="order-atom",
    )
    assert conflict_outcome == "conflict"
    assert preserved["result"] == stored_result

    # Simulated DB abort leaves no partial in_flight record.
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TRIGGER abort_webhook_insert
            BEFORE INSERT ON webhook_events
            WHEN NEW.webhook_id = 'wh_fail_atom'
            BEGIN
                SELECT RAISE(ABORT, 'simulated insert failure');
            END;
            """
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(sqlite3.DatabaseError):
        store.record_webhook_event(
            "wh_fail_atom",
            event_type="approval.decided",
            payload=payload,
            result=stored_result,
            order_id="order-atom",
        )

    assert store.get_webhook_event("wh_fail_atom") is None


def test_change_order_mold_db_uniqueness_preserves_new_product_multi_versions(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    # new_product orders can still store multiple mold versions for the same order_id.
    v1 = _build_test_mold(product_id="prod-u", order_id="ord-new", version=1)
    v2 = _build_test_mold(
        product_id="prod-u",
        order_id="ord-new",
        version=2,
        parent_version=1,
        order_kind="new_product",
        purpose="Refined new_product mold",
    )
    store.save_product_mold(v1)
    store.save_product_mold(v2)
    assert len(store.list_product_mold_versions("prod-u")) == 2

    # Change orders are enforced unique per order_id at the SQLite index level.
    chg_v3 = derive_change_order_mold(
        v1,
        order_id="ord-chg",
        virtual_now="2026-12-16T10:00:00Z",
    )
    saved_v3 = store.append_product_mold_version("prod-u", chg_v3)
    assert saved_v3["version"] == 3

    dup_chg = derive_change_order_mold(
        v1,
        order_id="ord-chg",
        virtual_now="2026-12-16T10:05:00Z",
    )
    with pytest.raises(sqlite3.IntegrityError):
        store.append_product_mold_version("prod-u", dup_chg)

    assert len(store.list_product_mold_versions("prod-u")) == 3


def _seed_live_new_product(
    store: OrderStore,
    *,
    order_id: str = "order-new-1",
    product_id: str = "prod-chg-1",
    version: str = "1.0.0",
):
    store[order_id] = {
        "order_id": order_id,
        "kind": "new_product",
        "product_id": product_id,
        "state": "building",
        "stage": "evaluate",
        "mold_version": 1,
        "release": None,
    }
    pending = store.create_release_attempt(
        order_id,
        _sample_release(product_id=product_id, version=version),
        virtual_now="2026-12-16T09:00:00Z",
    )
    store.promote_release(
        pending["attempt_id"],
        {
            "order_id": order_id,
            "product_id": product_id,
            "version": version,
            "seq": 1,
            "repeat": False,
        },
        virtual_now="2026-12-16T09:05:00Z",
    )


def test_change_release_attempt_and_promote_preserves_history_and_mold_provenance(
    tmp_path,
):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    _seed_live_new_product(
        store,
        order_id="order-new-1",
        product_id="prod-chg-1",
        version="1.0.0",
    )

    store["order-chg-1"] = {
        "order_id": "order-chg-1",
        "kind": "change",
        "product_id": "prod-chg-1",
        "state": "building",
        "stage": "evaluate",
        "mold_version": 2,
        "parent_live_version": "1.0.0",
        "release": None,
    }

    attempt = store.create_release_attempt(
        "order-chg-1",
        {
            "product_id": "prod-chg-1",
            "version": "2.0.0",
            "commit_sha": "beef1234",
            "endpoints": {"api": "https://prod-chg-1.example.com/v2"},
        },
        virtual_now="2026-12-16T10:00:00Z",
        release_kind="change",
        expected_parent_live_version="1.0.0",
        note="Awaiting factory report_change_live.",
    )
    assert attempt["release_kind"] == "change"
    assert attempt["parent_live_version"] == "1.0.0"
    assert attempt["status"] == "publication_pending"
    # Existing live release must remain 1.0.0 while pending.
    assert store.get_live_release("prod-chg-1")["version"] == "1.0.0"

    promoted = store.promote_release(
        attempt["attempt_id"],
        {
            "order_id": "order-chg-1",
            "version": "2.0.0",
            "seq": 14,
        },
        virtual_now="2026-12-16T10:05:00Z",
        stage="Live",
        note="Change release live via report_change_live.",
    )
    assert promoted["status"] == "published"
    assert promoted["parent_live_version"] == "1.0.0"

    reopened = OrderStore(db_path)
    live = reopened.get_live_release("prod-chg-1")
    assert live["version"] == "2.0.0"
    assert live["order_id"] == "order-chg-1"
    assert live["parent_live_version"] == "1.0.0"
    assert live["mold_version"] == 2
    assert live["factory_seq"] == 14

    change_order = reopened["order-chg-1"]
    assert change_order["state"] == "live"
    assert change_order["stage"] == "Live"
    assert change_order["release"] == "2.0.0"

    # Original new_product order and product release history remain intact.
    original_order = reopened["order-new-1"]
    assert original_order["state"] == "live"
    assert original_order["release"] == "1.0.0"
    history = reopened.list_release_records_by_product("prod-chg-1")
    assert [r["version"] for r in history] == ["1.0.0", "2.0.0"]


def test_change_release_rejects_missing_live_parent_same_version_or_stale_parent(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    store["order-chg-nolive"] = {
        "order_id": "order-chg-nolive",
        "kind": "change",
        "product_id": "prod-missing",
        "state": "building",
        "stage": "evaluate",
        "mold_version": 2,
        "parent_live_version": "1.0.0",
        "release": None,
    }
    with pytest.raises(ValueError):
        store.create_release_attempt(
            "order-chg-nolive",
            {
                "product_id": "prod-missing",
                "version": "2.0.0",
                "commit_sha": "beef1234",
            },
            virtual_now="2026-12-16T10:00:00Z",
            release_kind="change",
        )

    _seed_live_new_product(
        store,
        order_id="order-new-1",
        product_id="prod-chg-2",
        version="1.0.0",
    )
    store["order-chg-2"] = {
        "order_id": "order-chg-2",
        "kind": "change",
        "product_id": "prod-chg-2",
        "state": "building",
        "stage": "evaluate",
        "mold_version": 2,
        "parent_live_version": "1.0.0",
        "release": None,
    }

    # Cannot reuse current live version.
    with pytest.raises(ReleaseValidationError):
        store.create_release_attempt(
            "order-chg-2",
            {
                "product_id": "prod-chg-2",
                "version": "1.0.0",
                "commit_sha": "beef1234",
            },
            virtual_now="2026-12-16T10:00:00Z",
            release_kind="change",
            expected_parent_live_version="1.0.0",
        )

    attempt = store.create_release_attempt(
        "order-chg-2",
        {
            "product_id": "prod-chg-2",
            "version": "2.0.0",
            "commit_sha": "beef1234",
        },
        virtual_now="2026-12-16T10:00:00Z",
        release_kind="change",
        expected_parent_live_version="1.0.0",
    )

    # Simulate another release advancing the live version before promotion commits.
    advanced_live = {
        **_sample_release(product_id="prod-chg-2", version="1.5.0"),
        "order_id": "order-other-chg",
        "published_at_virtual": "2026-12-16T10:02:00Z",
    }
    store.set_live_release("prod-chg-2", advanced_live)

    with pytest.raises(ValueError, match="Stale parent live release"):
        store.promote_release(
            attempt["attempt_id"],
            {
                "order_id": "order-chg-2",
                "version": "2.0.0",
                "seq": 22,
            },
            virtual_now="2026-12-16T10:05:00Z",
        )

    # Rollback preserved existing 1.5.0 live release, pending attempt, and building order.
    assert store.get_live_release("prod-chg-2")["version"] == "1.5.0"
    assert (
        store.get_release_attempt(attempt["attempt_id"])["status"]
        == "publication_pending"
    )
    assert store["order-chg-2"]["state"] == "building"


def test_list_orders_by_state_and_claim_next_queued_order_fifo(tmp_path):
    store = OrderStore(tmp_path / "test_queue.sqlite3")
    store["ord-q1"] = {
        "order_id": "ord-q1",
        "state": "queued",
        "stage": "Order accepted",
        "client_name": "Client 1",
    }
    store["ord-b1"] = {
        "order_id": "ord-b1",
        "state": "building",
        "stage": "Discovery",
        "client_name": "Client B",
    }
    store["ord-q2"] = {
        "order_id": "ord-q2",
        "state": "queued",
        "stage": "Order accepted",
        "client_name": "Client 2",
    }
    store["ord-l1"] = {
        "order_id": "ord-l1",
        "state": "live",
        "stage": "Live",
        "client_name": "Client L",
    }

    with pytest.raises(ValueError):
        store.list_orders_by_state("   ")
    with pytest.raises(ValueError):
        store.claim_next_queued_order(claimed_stage=" ")

    queued = store.list_orders_by_state("queued")
    assert [o["order_id"] for o in queued] == ["ord-q1", "ord-q2"]

    first = store.claim_next_queued_order()
    assert first is not None
    assert first["order_id"] == "ord-q1"
    assert first["state"] == "building"
    assert first["stage"] == "Queued claim"
    assert first["client_name"] == "Client 1"

    second = store.claim_next_queued_order(claimed_stage="Worker 2")
    assert second is not None
    assert second["order_id"] == "ord-q2"
    assert second["state"] == "building"
    assert second["stage"] == "Worker 2"

    assert store.claim_next_queued_order() is None
    assert store.list_orders_by_state("queued") == []
    # Pre-existing building and live orders were never altered or re-claimed.
    assert store["ord-b1"]["stage"] == "Discovery"
    assert store["ord-l1"]["state"] == "live"


def test_claim_next_queued_order_is_atomic_under_concurrent_threads(tmp_path):
    import threading

    db_path = tmp_path / "test_concurrent_queue.sqlite3"
    store = OrderStore(db_path)
    total_orders = 24
    for idx in range(total_orders):
        store[f"ord-conc-{idx:02d}"] = {
            "order_id": f"ord-conc-{idx:02d}",
            "state": "queued",
            "stage": "Order accepted",
        }

    num_threads = 6
    barrier = threading.Barrier(num_threads, timeout=5.0)
    claimed_ids: list[str] = []
    lock = threading.Lock()

    def _worker() -> None:
        thread_store = OrderStore(db_path)
        barrier.wait()
        while True:
            item = thread_store.claim_next_queued_order()
            if item is None:
                return
            with lock:
                claimed_ids.append(item["order_id"])

    threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert len(claimed_ids) == total_orders
    assert len(set(claimed_ids)) == total_orders
    assert set(claimed_ids) == {f"ord-conc-{idx:02d}" for idx in range(total_orders)}


def test_discovered_tool_catalog_persistence_secret_guard_and_legacy_db_migration(
    tmp_path,
):
    import json

    db_path = tmp_path / "legacy_orders.sqlite3"
    # Simulate an older DB created BEFORE discovered_tool_catalogs table existed.
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE orders (order_id TEXT PRIMARY KEY, data_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO orders (order_id, data_json) VALUES (?, ?)",
            (
                "ord-legacy-1",
                json.dumps(
                    {
                        "order_id": "ord-legacy-1",
                        "product_id": "prod-legacy-1",
                        "state": "live",
                    }
                ),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    reopened = OrderStore(db_path)
    assert reopened["ord-legacy-1"]["product_id"] == "prod-legacy-1"
    assert reopened.get_discovered_tool_catalog("ord-legacy-1") is None

    exact_tools = [
        {
            "name": "helpdesk_list_tickets",
            "description": "List open customer tickets.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["open", "closed"]},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["status"],
                "additionalProperties": False,
            },
            "output_schema": {
                "type": "object",
                "properties": {"tickets": {"type": "array"}},
            },
            "trusted": True,  # Store must force trusted=False!
        },
        {
            "name": "orders_get",
            "description": "Lookup order by ID.",
            "input_schema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    ]
    saved = reopened.save_discovered_tool_catalog(
        "ord-legacy-1",
        exact_tools,
        role="app",
        captured_at_virtual="2026-12-19T09:00:00Z",
    )
    assert saved["order_id"] == "ord-legacy-1"
    assert saved["product_id"] == "prod-legacy-1"
    assert saved["role"] == "app"
    assert len(saved["tools"]) == 2
    assert saved["tools"][0]["trusted"] is False
    assert saved["tools"][0]["input_schema"] == exact_tools[0]["input_schema"]
    assert saved["tools"][0]["output_schema"] == exact_tools[0]["output_schema"]

    by_order = reopened.get_discovered_tool_catalog("ord-legacy-1")
    by_product = reopened.get_discovered_tool_catalog_by_product("prod-legacy-1")
    assert by_order == saved
    assert by_product == saved

    # Forbidden secret keys or bearer tokens must be rejected cleanly.
    with pytest.raises(ValueError):
        reopened.save_discovered_tool_catalog(
            "ord-legacy-1",
            [{"name": "bad_tool", "api_key": "secret-val"}],
        )
    with pytest.raises(ValueError):
        reopened.save_discovered_tool_catalog(
            "ord-legacy-1",
            [{"name": "bad_tok", "description": "Bearer secret", "webhook_secret": "x"}],
        )


def test_discovered_factory_and_app_tool_catalogs_persist_without_overwriting(tmp_path):
    store = OrderStore(tmp_path / "dual_catalogs.sqlite3")
    store["ord-dual-1"] = {
        "order_id": "ord-dual-1",
        "product_id": "prod-dual-1",
        "state": "building",
    }

    factory_tools = [
        {"name": "view", "description": "View brief", "input_schema": {"type": "object"}},
        {"name": "ask_person", "description": "Ask stakeholder", "input_schema": {"type": "object"}},
    ]
    app_tools = [
        {"name": "domain_tool_alpha", "description": "Domain tool", "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}},
    ]

    store.save_discovered_tool_catalog(
        "ord-dual-1",
        factory_tools,
        product_id="prod-dual-1",
        role="factory",
        captured_at_virtual="2026-12-19T10:00:00Z",
    )
    store.save_discovered_tool_catalog(
        "ord-dual-1",
        app_tools,
        product_id="prod-dual-1",
        role="app",
        captured_at_virtual="2026-12-19T10:01:00Z",
    )
    # Re-saving factory does NOT overwrite app!
    store.save_discovered_tool_catalog(
        "ord-dual-1",
        factory_tools,
        product_id="prod-dual-1",
        role="factory",
        captured_at_virtual="2026-12-19T10:02:00Z",
    )

    default_app = store.get_discovered_tool_catalog("ord-dual-1")
    explicit_factory = store.get_discovered_tool_catalog("ord-dual-1", role="factory")
    by_prod_app = store.get_discovered_tool_catalog_by_product("prod-dual-1")
    by_prod_factory = store.get_discovered_tool_catalog_by_product(
        "prod-dual-1", role="factory"
    )

    assert default_app is not None and default_app["role"] == "app"
    assert [t["name"] for t in default_app["tools"]] == ["domain_tool_alpha"]
    assert explicit_factory is not None and explicit_factory["role"] == "factory"
    assert [t["name"] for t in explicit_factory["tools"]] == ["view", "ask_person"]
    assert by_prod_app is not None and by_prod_app["tools"][0]["name"] == "domain_tool_alpha"
    assert by_prod_factory is not None and [t["name"] for t in by_prod_factory["tools"]] == ["view", "ask_person"]
