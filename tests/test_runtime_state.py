import base64
import hashlib
import hmac
import logging
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import mcp.types as types
import pytest
from starlette.testclient import TestClient

import app.handlers as factory_handlers
from app.config import PROJECT_ROOT, load_runtime_config
from app.main import create_app, main as relay_main
from app.order_store import (
    OrderStore,
    configure_default_order_store,
    get_default_order_store,
    orders as proxy_orders,
    reset_default_order_store,
)
from app.policies.webhook import decode_webhook_secret
from app.services.runtime_state import (
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_FAILED,
    BudgetExceededError,
    BudgetReservationError,
    BudgetTracker,
    BudgetValidationError,
    OrderRuntimeRegistry,
    RuntimeStateError,
    runtime_state,
)
from app.services.webhook import WebhookService


@pytest.fixture
def clean_runtime(monkeypatch):
    saved_env = dict(os.environ)
    for var in ("DATABASE_PATH", "SIMHOURS_RELAY_URL", "SIMHOURS_RELAY_KEY"):
        monkeypatch.delenv(var, raising=False)
    reset_default_order_store()
    runtime_state.clear()
    yield
    os.environ.clear()
    os.environ.update(saved_env)
    reset_default_order_store()
    runtime_state.clear()


def _make_idle_session_factory():
    @asynccontextmanager
    async def _factory(_url, _key):
        class _Sess:
            async def call_tool(self, name, arguments=None):
                assert name == "endpoint_inbox_next"
                return types.CallToolResult(
                    structured_content={"item": None},
                    content=[],
                )

        yield _Sess()

    return _factory


def test_dotenv_database_path_honored_by_main_and_shared_store(
    tmp_path,
    monkeypatch,
    clean_runtime,
):
    env_db = tmp_path / "dotenv_data" / "app_orders.sqlite3"
    (tmp_path / ".env").write_text(
        f"DATABASE_PATH={env_db}\n"
        "SIMHOURS_RELAY_URL=https://relay.example.com/api/mcp/relay\n"
        "SIMHOURS_RELAY_KEY=swrelay.v1.dotenv-test-key\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    code = relay_main(
        env=None,
        load_dotenv_file=True,
        max_iterations=1,
        session_factory=_make_idle_session_factory(),
    )
    assert code == 0

    resolved = env_db.resolve(strict=False)
    assert get_default_order_store().db_path == resolved
    assert factory_handlers.orders.db_path == resolved
    assert proxy_orders.db_path == resolved
    assert resolved.exists()

    # Subsequent configuration for the exact same path reuses the same instance.
    before = get_default_order_store()
    after = configure_default_order_store(load_dotenv_file=False)
    assert after is before


def test_fresh_process_import_order_honors_dotenv_without_precreating_default_db(
    tmp_path,
):
    env_db = tmp_path / "subproc_db" / "orders.sqlite3"
    (tmp_path / ".env").write_text(
        f"DATABASE_PATH={env_db}\n",
        encoding="utf-8",
    )

    clean_env = dict(os.environ)
    clean_env.pop("DATABASE_PATH", None)
    clean_env["PYTHONPATH"] = str(PROJECT_ROOT)

    script = (
        "from starlette.testclient import TestClient\n"
        "import app.main as m\n"
        "import app.handlers as h\n"
        "import app.relay as r\n"
        "with TestClient(m.app):\n"
        "    print(h.orders.db_path)\n"
        "    assert str(h.orders.db_path) == str(r.default_orders.db_path)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == str(env_db.resolve(strict=False))
    assert env_db.exists()


def test_create_app_with_load_dotenv_uses_configured_store(
    tmp_path,
    monkeypatch,
    clean_runtime,
):
    env_db = tmp_path / "http_app_db" / "orders.sqlite3"
    (tmp_path / ".env").write_text(
        f"DATABASE_PATH={env_db}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    http_app = create_app(
        secret_resolver=runtime_state.make_secret_resolver(),
        load_dotenv_file=True,
    )
    assert get_default_order_store().db_path == env_db.resolve(strict=False)

    wh_secret = "whsec_" + base64.b64encode(b"wh-test-secret-32-bytes!12345678").decode(
        "ascii"
    )
    runtime_state.register("ord-http-1", webhook_secret=wh_secret)

    raw_body = b'{"type":"approval.decided","data":{"order_id":"ord-http-1"}}'
    ts = str(int(__import__("time").time()))
    sig = base64.b64encode(
        hmac.new(
            decode_webhook_secret(wh_secret),
            f"wh_http_1.{ts}.".encode("utf-8") + raw_body,
            hashlib.sha256,
        ).digest()
    ).decode("ascii")

    client = TestClient(http_app)
    resp = client.post(
        "/webhooks/ord-http-1",
        content=raw_body,
        headers={
            "webhook-id": "wh_http_1",
            "webhook-timestamp": ts,
            "webhook-signature": f"v1,{sig}",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "recorded"

    conn = sqlite3.connect(env_db)
    try:
        rows = conn.execute("SELECT payload_json FROM webhook_events").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    assert wh_secret not in rows[0][0]


def test_submit_order_keeps_runtime_credentials_in_memory_and_out_of_sqlite(
    tmp_path,
    monkeypatch,
    clean_runtime,
    caplog,
):
    store = OrderStore(tmp_path / "handlers_compat.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    factory_tok = "ftok-secret-001"
    app_tok = "atok-secret-002"
    wh_secret = "whsec_" + base64.b64encode(b"submit-wh-secret-32bytes!1234567").decode(
        "ascii"
    )
    gateway = {"base_url": "https://gw.example.com", "api_key": "sk-gw-secret-999"}

    res = factory_handlers.submit_order(
        order_id="ord-rt-1",
        run_id="run-rt-1",
        kind="new_product",
        client_name="Client A",
        request_text="Build portal",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": factory_tok,
            "app_token": app_tok,
            "webhook_secret": wh_secret,
        },
        virtual_now="2026-12-18T09:00:00Z",
        model_gateway=gateway,
    )
    assert res["accepted"] is True

    ctx = runtime_state.get("ord-rt-1")
    assert ctx is not None
    assert ctx.factory_token == factory_tok
    assert ctx.app_token == app_tok
    assert ctx.webhook_secret == wh_secret
    assert ctx.model_gateway is gateway
    assert ctx.lifecycle_state == LIFECYCLE_ACTIVE

    # Nothing sensitive leaks in repr, str, summary, or logs.
    with caplog.at_level(logging.INFO):
        logging.getLogger("test.runtime_state").info("Context: %s", ctx)

    for secret in (factory_tok, app_tok, wh_secret, "sk-gw-secret-999"):
        assert secret not in repr(ctx)
        assert secret not in str(ctx)
        assert secret not in str(ctx.to_safe_summary())
        assert secret not in caplog.text

    # Confirm zero secrets in SQLite raw JSON.
    conn = sqlite3.connect(store.db_path)
    try:
        raw_json = conn.execute(
            "SELECT data_json FROM orders WHERE order_id = ?",
            ("ord-rt-1",),
        ).fetchone()[0]
    finally:
        conn.close()

    for forbidden in (
        factory_tok,
        app_tok,
        wh_secret,
        "sk-gw-secret-999",
        "model_gateway",
        "factory_token",
        "app_token",
        "webhook_secret",
    ):
        assert forbidden not in raw_json


def test_duplicate_and_conflicting_orders_do_not_overwrite_runtime_state(
    tmp_path,
    monkeypatch,
    clean_runtime,
):
    store = OrderStore(tmp_path / "dup_runtime.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    factory_handlers.submit_order(
        order_id="ord-1",
        run_id="run-1",
        kind="new_product",
        client_name="Client 1",
        request_text="Spec 1",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-ord-1",
            "app_token": "atok-ord-1",
            "webhook_secret": "whsec_ord1",
        },
        virtual_now="2026-12-18T09:00:00Z",
        model_gateway={"tag": "gw-1"},
    )
    factory_handlers.submit_order(
        order_id="ord-2",
        run_id="run-2",
        kind="new_product",
        client_name="Client 2",
        request_text="Spec 2",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-ord-2",
        },
        virtual_now="2026-12-18T09:01:00Z",
    )

    # Identical retry of ord-1 with altered secret/gateway must not clobber ord-1 or ord-2.
    retry_res = factory_handlers.submit_order(
        order_id="ord-1",
        run_id="run-1",
        kind="new_product",
        client_name="Client 1",
        request_text="Spec 1",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-RETRY-SHOULD-NOT-OVERWRITE",
        },
        virtual_now="2026-12-18T09:00:00Z",
        model_gateway={"tag": "gw-retry"},
    )
    assert retry_res["accepted"] is True

    # Conflicting ord-1 must reject and preserve existing ord-1 runtime context.
    conflict_res = factory_handlers.submit_order(
        order_id="ord-1",
        run_id="run-1",
        kind="new_product",
        client_name="Client 1",
        request_text="DIFFERENT SPEC",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-CONFLICT",
        },
        virtual_now="2026-12-18T09:00:00Z",
    )
    assert conflict_res["accepted"] is False

    ctx1 = runtime_state.get("ord-1")
    ctx2 = runtime_state.get("ord-2")
    assert ctx1 is not None and ctx1.factory_token == "ftok-ord-1"
    assert ctx1.model_gateway == {"tag": "gw-1"}
    assert ctx2 is not None and ctx2.factory_token == "ftok-ord-2"


def test_runtime_registry_lifecycle_and_webhook_secret_resolver():
    reg = OrderRuntimeRegistry()
    created, _ = reg.register(
        "ord-lc-1",
        factory_token="ftok-1",
        app_token="atok-1",
        webhook_secret="whsec_test_123",
        model_gateway=object(),
    )
    assert created is True
    # Duplicate register does not overwrite.
    created2, ctx2 = reg.register("ord-lc-1", factory_token="ftok-override")
    assert created2 is False
    assert ctx2.factory_token == "ftok-1"

    resolver = reg.make_secret_resolver()
    assert resolver({"order_id": "ord-lc-1"}) == "whsec_test_123"
    assert resolver({"order_id": "unknown"}) is None

    completed = reg.mark_completed("ord-lc-1", retain_live_secrets=True)
    assert completed is not None
    assert completed.lifecycle_state == LIFECYCLE_COMPLETED
    assert completed.factory_token is None
    assert completed.model_gateway is None
    assert completed.app_token == "atok-1"
    assert resolver({"order_id": "ord-lc-1"}) == "whsec_test_123"

    failed = reg.mark_failed("ord-lc-1")
    assert failed is not None
    assert failed.lifecycle_state == LIFECYCLE_FAILED
    assert failed.app_token is None
    assert failed.webhook_secret is None
    assert resolver({"order_id": "ord-lc-1"}) is None

    assert reg.cleanup("ord-lc-1") is True
    assert reg.cleanup("ord-lc-1") is False
    assert len(reg) == 0

    with pytest.raises(RuntimeStateError):
        reg.register("  ", factory_token="x")
    with pytest.raises(RuntimeStateError):
        reg.register("ord-bad", factory_token="tok\n")


def test_budget_tracker_validation_precision_and_exhaustion():
    for bad_budget in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(BudgetValidationError):
            BudgetTracker(bad_budget)

    tracker = BudgetTracker.from_config(
        load_runtime_config({"SIMHOURS_BUDGET_USD": "0.30"})
    )
    assert tracker.budget_usd == 0.30
    assert tracker.remaining_usd == 0.30
    assert tracker.is_exhausted is False

    # Avoid float drift: 0.1 + 0.1 + 0.1 == 0.3 exactly via Decimal internally.
    r1 = tracker.reserve("res-1", 0.10, order_id="ord-a")
    r2 = tracker.reserve("res-2", 0.10, order_id="ord-a")
    r3 = tracker.reserve("res-3", 0.10, order_id="ord-b")
    assert r1.status == "reserved"
    assert r2.status == "reserved"
    assert r3.status == "reserved"
    assert tracker.remaining_usd == 0.0
    assert tracker.is_exhausted is True

    with pytest.raises(BudgetExceededError):
        tracker.reserve("res-4", 0.01, order_id="ord-b")

    # Release frees reserved capacity; commit records spend.
    released = tracker.release("res-3")
    assert released.status == "released"
    assert tracker.remaining_usd == pytest.approx(0.10)

    committed = tracker.commit("res-1", actual_amount_usd=0.05)
    assert committed.status == "committed"
    assert committed.committed_usd == 0.05
    assert tracker.spent_usd == pytest.approx(0.05)
    assert tracker.reserved_usd == pytest.approx(0.10)
    assert tracker.remaining_usd == pytest.approx(0.15)

    snap = tracker.snapshot()
    assert snap["enforced"] is True
    assert snap["per_order_spent_usd"] == {"ord-a": 0.05}

    for bad_amount in (-0.01, float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(BudgetValidationError):
            tracker.reserve("res-bad", bad_amount)


def test_budget_tracker_idempotent_reservations_and_conflicts():
    tracker = BudgetTracker(budget_usd=5.0)

    first = tracker.reserve("call-1", 1.25, order_id="ord-1")
    dup = tracker.reserve("call-1", 1.25, order_id="ord-1")
    assert dup == first
    assert tracker.reserved_usd == 1.25

    with pytest.raises(BudgetReservationError):
        tracker.reserve("call-1", 2.00, order_id="ord-1")

    committed1 = tracker.commit("call-1", actual_amount_usd=1.00)
    committed2 = tracker.commit("call-1", actual_amount_usd=1.00)
    committed3 = tracker.commit("call-1")
    assert committed1 == committed2 == committed3
    assert tracker.spent_usd == 1.00
    assert tracker.reserved_usd == 0.0

    with pytest.raises(BudgetReservationError):
        tracker.commit("call-1", actual_amount_usd=1.25)
    with pytest.raises(BudgetReservationError):
        tracker.release("call-1")
    with pytest.raises(BudgetReservationError):
        tracker.commit("missing-id")
    with pytest.raises(BudgetReservationError):
        tracker.release("missing-id")

    # Unlimited tracker tracks spend without enforcing cap.
    unlimited = BudgetTracker(None)
    unlimited.reserve("u-1", 100.0, order_id="ord-u")
    unlimited.commit("u-1")
    assert unlimited.remaining_usd is None
    assert unlimited.is_exhausted is False
    assert unlimited.spent_usd == 100.0


def test_budget_tracker_concurrent_reservations_never_overspend():
    tracker = BudgetTracker(budget_usd=1.00)
    barrier = threading.Barrier(12)
    successes = []
    exceeded = []
    guard = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        try:
            res = tracker.reserve(f"concurrent-{idx}", 0.20, order_id="ord-conc")
            with guard:
                successes.append(res.reservation_id)
        except BudgetExceededError:
            with guard:
                exceeded.append(idx)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == 5
    assert len(exceeded) == 7
    assert tracker.reserved_usd == pytest.approx(1.00)
    assert tracker.remaining_usd == 0.0
