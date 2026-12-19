import sqlite3

import pytest

from app.handlers import order_status, submit_order
from app.order_store import OrderStore
from app.policies.model_router import ModelRouter
from app.policies.product_mold import create_product_mold, derive_change_order_mold
from app.services.builder import (
    BUILD_STAGES,
    Builder,
    BuilderNotConfiguredError,
    BuildPreflightError,
)
from app.services.repo_manager import RepositoryManager


def _routing_config():
    return {
        "harnesses": {
            "planner-harness": {
                "available": True,
                "models": ["gemini-pro", "claude-sonnet"],
            },
            "coder-harness": {
                "available": True,
                "models": ["gpt-5"],
            },
        },
        "models": {
            "gemini-pro": {"available": True},
            "claude-sonnet": {"available": True},
            "gpt-5": {"available": True},
        },
        "stage_routes": {
            "analyse": {"harness": "planner-harness", "model": "gemini-pro"},
            "plan": {"harness": "planner-harness", "model": "claude-sonnet"},
            "implement": {"harness": "coder-harness", "model": "gpt-5"},
            "evaluate": {"harness": "planner-harness", "model": "claude-sonnet"},
        },
        "default_route": None,
    }


def _create_ready_mold(
    product_id: str = "prod-001",
    order_id: str = "order-001",
    completeness_status: str = "ready_for_build",
):
    return create_product_mold(
        product_id=product_id,
        order_id=order_id,
        purpose="Track customer returns cleanly.",
        virtual_now="2026-12-16T09:00:00Z",
        scope_in=[{"item": "Return intake", "provenance": "user_provided"}],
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
                "reason": "Standard store return window.",
            }
        ],
        completeness_status=completeness_status,
    )


@pytest.fixture
def build_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir()

    repo_manager = RepositoryManager(
        store=store,
        repos_root=repos_root,
        harness_root=harness_root,
    )
    router = ModelRouter(_routing_config())

    submit_order(
        order_id="order-001",
        run_id="run-001",
        kind="new_product",
        client_name="Test Client",
        request_text="Build a returns desk app",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T09:00:00Z",
        product_id="prod-001",
    )
    mold = _create_ready_mold(product_id="prod-001", order_id="order-001")
    store.save_product_mold(mold)
    repo_manager.register_product_repo("prod-001", repos_root / "prod-001")

    return store, router, repo_manager, repos_root


def test_unconfigured_executor_raises_clearly(build_env):
    store, router, repo_manager, _ = build_env
    builder = Builder(store=store, router=router, repo_manager=repo_manager)

    with pytest.raises(BuilderNotConfiguredError):
        builder.run_build("order-001", "2026-12-16T10:00:00Z")

    assert store.list_build_records_by_order("order-001") == []
    assert store["order-001"]["state"] == "queued"


def test_successful_four_stage_build_records_ledger_and_preserves_non_live_state(
    build_env,
):
    store, router, repo_manager, repos_root = build_env
    seen_requests = []
    seen_order_snapshots = []

    class RuntimeGateway:
        token = "secret-in-memory-only"

    gateway = RuntimeGateway()
    telemetry_by_stage = {
        "analyse": {"tokens": 110, "cost": 0.011, "commit": None},
        "plan": {"tokens": 220, "cost": 0.022, "commit": None},
        "implement": {"tokens": 540, "cost": 0.054, "commit": "a1b2c3d"},
        "evaluate": {"tokens": 180, "cost": 0.018, "commit": "a1b2c3d"},
    }

    def fake_executor(req):
        seen_requests.append(req)
        seen_order_snapshots.append(
            (store["order-001"]["state"], store["order-001"]["stage"])
        )
        metrics = telemetry_by_stage[req["stage"]]
        return {
            "outcome": "passed",
            "tokens": metrics["tokens"],
            "cost": metrics["cost"],
            "commit": metrics["commit"],
            "summary": f"{req['stage']} ok",
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=fake_executor,
    )

    result = builder.run_build(
        "order-001",
        "2020-02-29T12:34:56Z",
        model_gateway=gateway,
    )

    assert result["status"] == "evaluated"
    assert result["order_id"] == "order-001"
    assert result["product_id"] == "prod-001"
    assert result["stage"] == "evaluate"
    assert [r["stage"] for r in result["stages"]] == list(BUILD_STAGES)

    # Order moves through building stages and stays building/evaluate (not live).
    assert seen_order_snapshots == [
        ("building", "analyse"),
        ("building", "plan"),
        ("building", "implement"),
        ("building", "evaluate"),
    ]
    status = order_status("order-001")
    assert status["state"] == "building"
    assert status["stage"] == "evaluate"
    assert "release" not in status
    assert store.get_live_release("prod-001") is None

    # Verify routing, arguments, virtual_now, runtime gateway, and prior_results.
    assert [r["harness"] for r in seen_requests] == [
        "planner-harness",
        "planner-harness",
        "coder-harness",
        "planner-harness",
    ]
    assert [r["model"] for r in seen_requests] == [
        "gemini-pro",
        "claude-sonnet",
        "gpt-5",
        "claude-sonnet",
    ]
    expected_repo_path = str(
        repo_manager.validate_repo_path(repos_root / "prod-001")
    )
    for idx, req in enumerate(seen_requests):
        assert req["repo_path"] == expected_repo_path
        assert req["virtual_now"] == "2020-02-29T12:34:56Z"
        assert req["model_gateway"] is gateway
        assert len(req["prior_results"]) == idx
        assert req["mold"]["version"] == 1

    # Verify exact persisted ledger records and virtual_now preservation.
    persisted = store.list_build_records_by_order("order-001")
    assert len(persisted) == 4
    assert [r["tokens"] for r in persisted] == [110, 220, 540, 180]
    assert [r["cost"] for r in persisted] == [0.011, 0.022, 0.054, 0.018]
    assert [r["commit"] for r in persisted] == [
        None,
        None,
        "a1b2c3d",
        "a1b2c3d",
    ]
    assert all(r["time"] == "2020-02-29T12:34:56Z" for r in persisted)
    assert all(r["product"] == "prod-001" for r in persisted)

    # Confirm runtime model_gateway and secrets are never persisted to SQLite.
    connection = sqlite3.connect(store.db_path)
    try:
        dump = " ".join(
            str(row)
            for row in connection.execute(
                "SELECT data_json FROM orders UNION ALL SELECT data_json FROM build_ledger"
            ).fetchall()
        )
    finally:
        connection.close()
    assert "secret-in-memory-only" not in dump
    assert "model_gateway" not in dump


def test_stage_failure_records_real_telemetry_and_stops_later_stages(
    build_env,
):
    store, router, repo_manager, _ = build_env
    executed = []

    def failing_implement_executor(req):
        executed.append(req["stage"])
        if req["stage"] == "implement":
            return {
                "outcome": "failed",
                "tokens": 310,
                "cost": 0.031,
                "commit": None,
                "summary": "Unit tests failed in implement stage.",
            }
        return {
            "outcome": "passed",
            "tokens": 100,
            "cost": 0.01,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=failing_implement_executor,
    )

    result = builder.run_build("order-001", "2026-12-16T11:00:00Z")

    assert executed == ["analyse", "plan", "implement"]
    assert result["status"] == "failed"
    assert result["failed_stage"] == "implement"
    assert "Unit tests failed" in result["note"]
    assert len(result["stages"]) == 3

    ledger = store.list_build_records_by_order("order-001")
    assert [r["stage"] for r in ledger] == ["analyse", "plan", "implement"]
    assert ledger[-1]["outcome"] == "failed"
    assert ledger[-1]["tokens"] == 310
    assert ledger[-1]["cost"] == 0.031

    status = order_status("order-001")
    assert status["state"] == "failed"
    assert status["stage"] == "implement"
    assert "Unit tests failed" in status["note"]


def test_executor_exception_does_not_fabricate_ledger_record(build_env):
    store, router, repo_manager, _ = build_env
    executed = []

    def crashing_executor(req):
        executed.append(req["stage"])
        if req["stage"] == "plan":
            raise RuntimeError("Harness process crashed unexpectedly")
        return {
            "outcome": "passed",
            "tokens": 90,
            "cost": 0.009,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=crashing_executor,
    )

    result = builder.run_build("order-001", "2026-12-16T11:00:00Z")

    assert executed == ["analyse", "plan"]
    assert result["status"] == "failed"
    assert result["failed_stage"] == "plan"

    # Only the completed analyse stage is in build_ledger; no fabricated plan row.
    ledger = store.list_build_records_by_order("order-001")
    assert [r["stage"] for r in ledger] == ["analyse"]

    status = order_status("order-001")
    assert status["state"] == "failed"
    assert status["stage"] == "plan"
    assert "crashed" in status["note"].lower()


@pytest.mark.parametrize(
    "bad_result",
    [
        "not-a-dict",
        {"outcome": "passed", "cost": 0.01},
        {"outcome": "passed", "tokens": 10},
        {"outcome": "passed", "tokens": None, "cost": 0.01},
        {"outcome": "passed", "tokens": True, "cost": 0.01},
        {"outcome": "passed", "tokens": 10, "cost": float("nan")},
        {"outcome": "passed", "tokens": 10, "cost": 0.01, "commit": "bad-sha"},
    ],
)
def test_missing_or_invalid_metrics_do_not_fabricate_ledger_values(
    build_env,
    bad_result,
):
    store, router, repo_manager, _ = build_env
    executed = []

    def bad_telemetry_executor(req):
        executed.append(req["stage"])
        if req["stage"] == "implement":
            return bad_result
        return {
            "outcome": "passed",
            "tokens": 50,
            "cost": 0.005,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=bad_telemetry_executor,
    )

    result = builder.run_build("order-001", "2026-12-16T11:00:00Z")

    assert executed == ["analyse", "plan", "implement"]
    assert result["status"] == "failed"
    assert result["failed_stage"] == "implement"
    assert [r["stage"] for r in store.list_build_records_by_order("order-001")] == [
        "analyse",
        "plan",
    ]
    assert order_status("order-001")["state"] == "failed"


def test_preflight_failures_do_not_route_or_execute(tmp_path, monkeypatch):
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir()
    repo_manager = RepositoryManager(store, repos_root, harness_root)
    router = ModelRouter(_routing_config())

    executor_called = False

    def spy_executor(req):
        nonlocal executor_called
        executor_called = True
        return {"outcome": "passed", "tokens": 1, "cost": 0.0, "commit": None}

    builder = Builder(store, router, repo_manager, stage_executor=spy_executor)

    # Invalid order_id / virtual_now / missing order.
    with pytest.raises(BuildPreflightError):
        builder.run_build("   ", "2026-12-16T10:00:00Z")
    with pytest.raises(BuildPreflightError):
        builder.run_build("order-missing", "   ")
    with pytest.raises(BuildPreflightError):
        builder.run_build("order-missing", "2026-12-16T10:00:00Z")

    # Order exists without a mold.
    submit_order(
        order_id="order-no-mold",
        run_id="run-001",
        kind="new_product",
        client_name="Client",
        request_text="Build app",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T09:00:00Z",
        product_id="prod-no-mold",
    )
    with pytest.raises(BuildPreflightError):
        builder.run_build("order-no-mold", "2026-12-16T10:00:00Z")

    # Incomplete mold is rejected pre-flight.
    store.save_product_mold(
        _create_ready_mold(
            product_id="prod-no-mold",
            order_id="order-no-mold",
            completeness_status="incomplete",
        )
    )
    with pytest.raises(BuildPreflightError):
        builder.run_build("order-no-mold", "2026-12-16T10:00:00Z")

    # Ready mold without registered repo is rejected pre-flight.
    submit_order(
        order_id="order-no-repo",
        run_id="run-001",
        kind="new_product",
        client_name="Client",
        request_text="Build app",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T09:00:00Z",
        product_id="prod-no-repo",
    )
    store.save_product_mold(
        _create_ready_mold(
            product_id="prod-no-repo",
            order_id="order-no-repo",
            completeness_status="ready_for_build",
        )
    )
    with pytest.raises(BuildPreflightError):
        builder.run_build("order-no-repo", "2026-12-16T10:00:00Z")

    assert executor_called is False


def test_routing_failure_stops_build_and_preserves_prior_records(
    build_env,
):
    store, _, repo_manager, _ = build_env
    config = _routing_config()
    config["harnesses"]["coder-harness"]["available"] = False
    router = ModelRouter(config)

    executed = []

    def fake_executor(req):
        executed.append(req["stage"])
        return {
            "outcome": "passed",
            "tokens": 75,
            "cost": 0.0075,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=fake_executor,
    )

    result = builder.run_build("order-001", "2026-12-16T11:00:00Z")

    assert executed == ["analyse", "plan"]
    assert result["status"] == "failed"
    assert result["failed_stage"] == "implement"
    assert "unavailable" in result["note"].lower()
    assert [r["stage"] for r in store.list_build_records_by_order("order-001")] == [
        "analyse",
        "plan",
    ]
    assert order_status("order-001")["state"] == "failed"
    assert order_status("order-001")["stage"] == "implement"


def test_change_order_build_does_not_interrupt_existing_live_release(
    build_env,
):
    store, router, repo_manager, _ = build_env
    live_release = {"version": "1.0.0", "order_id": "order-001"}
    store.set_live_release("prod-001", live_release)
    store.update("order-001", state="live", stage="Live", release="1.0.0")

    submit_order(
        order_id="order-002",
        run_id="run-002",
        kind="change",
        client_name="Test Client",
        request_text="Add partial refund capability",
        world={"mcp_url": "https://example.com"},
        virtual_now="2026-12-16T12:00:00Z",
        product_id="prod-001",
    )
    base_mold = store.get_product_mold("prod-001", version=1)
    change_mold = derive_change_order_mold(
        base_mold,
        order_id="order-002",
        virtual_now="2026-12-16T12:05:00Z",
        updates={"purpose": "Track returns and partial refunds."},
    )
    store.save_product_mold(change_mold)

    seen_mold_versions = []

    def change_executor(req):
        seen_mold_versions.append(req["mold"]["version"])
        return {
            "outcome": "passed",
            "tokens": 200,
            "cost": 0.02,
            "commit": "deadbeef" if req["stage"] == "implement" else None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=change_executor,
    )

    result = builder.run_build("order-002", "2026-12-16T12:10:00Z")

    assert result["status"] == "evaluated"
    assert seen_mold_versions == [2, 2, 2, 2]
    assert store.get_live_release("prod-001") == live_release
    assert order_status("order-001")["state"] == "live"
    assert order_status("order-002")["state"] == "building"
    assert order_status("order-002")["stage"] == "evaluate"
    assert len(store.list_build_records_by_order("order-002")) == 4


def test_builder_initializes_workspace_writes_files_and_captures_real_git_commit(
    build_env,
):
    store, router, repo_manager, repos_root = build_env

    def workspace_executor(req):
        if req["stage"] == "implement":
            return {
                "outcome": "passed",
                "tokens": 300,
                "cost": 0.03,
                "commit": None,
                "files": {
                    "app.py": "def answer():\n    return 42\n",
                    "test_app.py": "from app import answer\n\ndef test_answer():\n    assert answer() == 42\n",
                },
                "summary": "Generated app and tests",
            }
        return {
            "outcome": "passed",
            "tokens": 100,
            "cost": 0.01,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=workspace_executor,
        initialize_workspace=True,
        auto_commit=True,
    )
    result = builder.run_build("order-001", "2026-12-19T00:10:00Z")

    assert result["status"] == "evaluated"
    expected_sha = repo_manager.get_head_commit("prod-001")
    assert expected_sha is not None and len(expected_sha) == 40
    assert repo_manager.verify_commit_exists("prod-001", expected_sha) == expected_sha

    ledger = store.list_build_records_by_order("order-001")
    assert [r["stage"] for r in ledger] == ["analyse", "plan", "implement", "evaluate"]
    assert ledger[0]["commit"] is None
    assert ledger[1]["commit"] is None
    assert ledger[2]["commit"] == expected_sha
    assert ledger[3]["commit"] == expected_sha
    assert (repos_root / "prod-001" / "app.py").is_file()
    assert (repos_root / "prod-001" / "test_app.py").is_file()


def test_builder_blocks_path_traversal_in_generated_files_without_partial_writes(
    build_env,
):
    store, router, repo_manager, repos_root = build_env

    def escaping_executor(req):
        if req["stage"] == "implement":
            return {
                "outcome": "passed",
                "tokens": 150,
                "cost": 0.02,
                "commit": None,
                "files": {
                    "good.py": "OK = True\n",
                    "../../escaped.py": "BAD = True\n",
                },
            }
        return {
            "outcome": "passed",
            "tokens": 50,
            "cost": 0.005,
            "commit": None,
        }

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=escaping_executor,
        initialize_workspace=True,
        auto_commit=True,
    )
    result = builder.run_build("order-001", "2026-12-19T00:15:00Z")

    assert result["status"] == "failed"
    assert result["failed_stage"] == "implement"
    assert "workspace write failed" in result["note"].lower()
    assert not (repos_root / "escaped.py").exists()
    assert not (repos_root.parent / "escaped.py").exists()
    assert not (repos_root / "prod-001" / "good.py").exists()
    assert [r["stage"] for r in store.list_build_records_by_order("order-001")] == [
        "analyse",
        "plan",
    ]


def test_builder_rejects_empty_files_and_passes_real_pytest_and_git_commit(build_env):
    import sys
    from app.services.test_runner import SubprocessTestRunner

    store, router, repo_manager, repos_root = build_env

    # 1. Explicit empty 'files': {} fails immediately.
    builder_empty = Builder(
        store,
        router,
        repo_manager,
        lambda req: {
            "outcome": "passed",
            "tokens": 10,
            "cost": 0.01,
            "files": {} if req["stage"] == "implement" else None,
        },
        initialize_workspace=True,
        auto_commit=True,
    )
    res_empty = builder_empty.run_build("order-001", "2026-12-19T00:15:00Z")
    assert res_empty["status"] == "failed"
    assert res_empty["failed_stage"] == "implement"

    # 2. Reset to queued/building cleanly for new order requiring non-empty committed files.
    order_2 = dict(store["order-001"], order_id="order-002", product_id="prod-002")
    store.create_if_absent("order-002", order_2)
    mold_2 = dict(
        store.get_product_mold("prod-001"),
        order_id="order-002",
        product_id="prod-002",
        mold_id="mold-002",
    )
    store.save_product_mold(mold_2)
    repo_manager.register_product_repo("prod-002", repos_root / "prod-002")

    builder_no_files = Builder(
        store,
        router,
        repo_manager,
        lambda req: {"outcome": "passed", "tokens": 10, "cost": 0.01},
        initialize_workspace=True,
        auto_commit=True,
        require_non_empty_files=True,
    )
    res_no_files = builder_no_files.run_build("order-002", "2026-12-19T00:15:00Z")
    assert res_no_files["status"] == "failed"
    assert "no committed product files" in res_no_files["note"]

    # 3. Real code + pytest tests written, committed to isolated Git repo, and verified by real pytest.
    order_3 = dict(store["order-001"], order_id="order-003", product_id="prod-003")
    store.create_if_absent("order-003", order_3)
    mold_3 = dict(
        store.get_product_mold("prod-001"),
        order_id="order-003",
        product_id="prod-003",
        mold_id="mold-003",
    )
    store.save_product_mold(mold_3)
    repo_manager.register_product_repo("prod-003", repos_root / "prod-003")

    builder_real = Builder(
        store,
        router,
        repo_manager,
        lambda req: {
            "outcome": "passed",
            "tokens": 25,
            "cost": 0.02,
            "files": (
                {
                    "product_app.py": "def compute_total(a: int, b: int) -> int:\n    return a + b\n",
                    "test_product_app.py": "from product_app import compute_total\n\n\ndef test_compute_total():\n    assert compute_total(2, 3) == 5\n",
                }
                if req["stage"] == "implement"
                else None
            ),
        },
        initialize_workspace=True,
        auto_commit=True,
        require_non_empty_files=True,
    )
    res_real = builder_real.run_build("order-003", "2026-12-19T00:15:00Z")
    assert res_real["status"] == "evaluated"
    commit_sha = repo_manager.get_head_commit("prod-003")
    assert commit_sha is not None and len(commit_sha) == 40

    runner = SubprocessTestRunner(
        [sys.executable, "-m", "pytest", "-q"],
        repo_manager=repo_manager,
    )
    test_out = runner(
        {
            "order_id": "order-003",
            "product_id": "prod-003",
            "repo_path": str(repos_root / "prod-003"),
        }
    )
    assert test_out["passed"] is True
    assert test_out["exit_code"] == 0
