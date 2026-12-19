import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager

import mcp.types as types
import pytest

from app.handlers import deliver, order_status, submit_order
from app.order_store import OrderStore
from app.policies.build_ledger import create_build_record
from app.policies.model_router import ModelRouter
from app.policies.product_mold import create_product_mold
from app.services.builder import Builder
from app.services.change_order import ChangeOrderService
from app.services.halden_trail import (
    HaldenTrailClient,
    HaldenTrailResponseError,
    HaldenTrailToolError,
)
from app.services.release_manager import (
    ReleaseManager,
    ReleaseManagerNotConfiguredError,
    ReleasePreflightError,
    ReleaseStateConflictError,
)
from app.services.repo_manager import RepositoryManager


VALID_DIGEST = f"sha256:{'a1b2c3d4' * 8}"
EVAL_COMMIT = "a1b2c3d4"


def _routing_config():
    return {
        "harnesses": {
            "planner-harness": {
                "available": True,
                "models": ["gemini-pro"],
            },
            "coder-harness": {
                "available": True,
                "models": ["gpt-5"],
            },
        },
        "models": {
            "gemini-pro": {"available": True},
            "gpt-5": {"available": True},
        },
        "stage_routes": {
            "analyse": {"harness": "planner-harness", "model": "gemini-pro"},
            "plan": {"harness": "planner-harness", "model": "gemini-pro"},
            "implement": {"harness": "coder-harness", "model": "gpt-5"},
            "evaluate": {"harness": "planner-harness", "model": "gemini-pro"},
        },
        "default_route": None,
    }


def _create_ready_mold(product_id="prod-001", order_id="order-001"):
    return create_product_mold(
        product_id=product_id,
        order_id=order_id,
        purpose="Track returns cleanly.",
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
                "reason": "Standard store policy.",
            }
        ],
        completeness_status="ready_for_build",
    )


def _valid_release(
    *,
    product_id="order-001",
    version="1.0.0",
    commit_sha=EVAL_COMMIT,
):
    return {
        "product_id": product_id,
        "version": version,
        "repo_url": f"https://git.example.com/org/{product_id}",
        "commit_sha": commit_sha,
        "image_digest": VALID_DIGEST,
        "endpoints": {"api": f"https://{product_id}.example.com/api"},
        "notes": "Verified build",
    }


def _make_halden_client(handler, sessions=None, token="ftok-secret-123"):
    class FakeSession:
        def __init__(self):
            self.calls = []

        async def initialize(self):
            return None

        async def call_tool(self, name, arguments=None):
            self.calls.append((name, arguments))
            return await handler(name, arguments)

    @asynccontextmanager
    async def session_factory(mcp_url, factory_token):
        session = FakeSession()
        if sessions is not None:
            sessions.append((mcp_url, factory_token, session))
        yield session

    return HaldenTrailClient(
        "https://halden.example.com/mcp",
        token,
        session_factory=session_factory,
    )


def _seed_evaluated_order(
    tmp_path,
    monkeypatch,
    *,
    order_id="order-001",
    product_id=None,
    eval_commit=EVAL_COMMIT,
    eval_outcome="passed",
):
    resolved_product_id = product_id or order_id
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir(exist_ok=True)
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir(exist_ok=True)

    repo_manager = RepositoryManager(
        store=store,
        repos_root=repos_root,
        harness_root=harness_root,
    )
    submit_order(
        order_id=order_id,
        run_id="run-001",
        kind="new_product",
        client_name="Client",
        request_text="Build returns desk",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-secret-123",
        },
        virtual_now="2026-12-16T09:00:00Z",
    )
    store.save_product_mold(_create_ready_mold(resolved_product_id, order_id))
    repo_manager.register_product_repo(
        resolved_product_id,
        str(repos_root / resolved_product_id),
    )

    if eval_outcome is not None:
        builder = Builder(
            store=store,
            router=ModelRouter(_routing_config()),
            repo_manager=repo_manager,
            stage_executor=lambda req: {
                "outcome": (
                    eval_outcome if req["stage"] == "evaluate" else "passed"
                ),
                "tokens": 100,
                "cost": 0.01,
                "commit": eval_commit,
                "summary": f"{req['stage']} finished",
            },
        )
        builder.run_build(order_id, virtual_now="2026-12-16T09:30:00Z")

    return store, repo_manager, db_path


def test_full_release_pipeline_promotes_atomically_and_serves_deliver(
    tmp_path,
    monkeypatch,
):
    store, repo_manager, db_path = _seed_evaluated_order(tmp_path, monkeypatch)
    seen_contexts = []
    sessions = []

    def test_runner(ctx):
        seen_contexts.append(("test", ctx))
        ctx["order"]["mutated"] = True
        return {"passed": True, "summary": "All checks passed"}

    def deployer(ctx):
        seen_contexts.append(("deploy", ctx))
        return {
            "status": "deployed",
            "release": _valid_release(product_id="order-001", version="1.0.0"),
        }

    async def mcp_handler(name, arguments):
        assert name == "mark_build_complete"
        # Ensure SQLite write lock is NOT held while MCP call executes:
        external = OrderStore(db_path)
        assert external.get_release_by_order("order-001")["status"] == (
            "publication_pending"
        )
        assert external.get_live_release("order-001") is None
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "order-001",
                "version": "1.0.0",
                "seq": 10,
                "repeat": False,
            },
            content=[],
        )

    client = _make_halden_client(mcp_handler, sessions)
    manager = ReleaseManager(
        store=store,
        test_runner=test_runner,
        deployer=deployer,
        halden_client=client,
        repo_manager=repo_manager,
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "published"
    assert result["version"] == "1.0.0"
    assert result["idempotent"] is False
    assert result["factory_response"]["seq"] == 10
    assert len(sessions) == 1

    # Context provided cleanly & isolated between adapters.
    assert [tag for tag, _ in seen_contexts] == ["test", "deploy"]
    deploy_ctx = seen_contexts[1][1]
    assert "mutated" not in deploy_ctx["order"]
    assert deploy_ctx["mold"]["product_id"] == "order-001"
    assert deploy_ctx["repo_path"].endswith("order-001")
    assert deploy_ctx["evaluate_record"]["stage"] == "evaluate"
    assert deploy_ctx["virtual_now"] == "2026-12-16T10:00:00Z"

    # Order status & live release promoted atomically and usable by deliver().
    status = order_status("order-001")
    assert status["state"] == "live"
    assert status["release"] == "1.0.0"
    live = store.get_live_release("order-001")
    assert live["version"] == "1.0.0"
    assert live["published_at_virtual"] == "2026-12-16T10:00:00Z"

    monkeypatch.setattr(
        "app.handlers.delivery_dispatcher",
        lambda live_rel, req_id, kind, vnow, payload: {
            "status": "handled",
            "summary": f"Served by {live_rel['version']}",
        },
    )
    delivery = deliver(
        "order-001",
        "req-001",
        "create_return",
        "2026-12-16T10:05:00Z",
        {"sku": "123"},
    )
    assert delivery["status"] == "handled"
    assert delivery["served_by_version"] == "1.0.0"


def test_unconfigured_adapters_fail_closed_without_mutating_state(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)

    manager = ReleaseManager(store=store)
    with pytest.raises(ReleaseManagerNotConfiguredError):
        asyncio.run(
            manager.publish_release("order-001", "2026-12-16T10:00:00Z")
        )

    assert store["order-001"]["state"] == "building"
    assert store.get_release_by_order("order-001") is None
    assert store.get_live_release("order-001") is None


def test_preflight_rejects_missing_order_unsupported_kind_and_unbuilt_change_orders(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(),
        halden_client=object(),
    )

    with pytest.raises(ReleasePreflightError):
        asyncio.run(
            manager.publish_release("missing-order", "2026-12-16T10:00:00Z")
        )

    store["order-bad-kind"] = {
        "order_id": "order-bad-kind",
        "kind": "unsupported_kind",
        "product_id": "prod-bad",
        "state": "building",
        "stage": "evaluate",
    }
    with pytest.raises(ReleasePreflightError, match="unsupported kind"):
        asyncio.run(
            manager.publish_release("order-bad-kind", "2026-12-16T10:05:00Z")
        )

    submit_order(
        order_id="order-change-001",
        run_id="run-002",
        kind="change",
        client_name="Client",
        request_text="Add feature",
        world={"mcp_url": "https://halden.example.com/mcp"},
        virtual_now="2026-12-16T10:00:00Z",
        product_id="prod-001",
    )
    with pytest.raises(ReleasePreflightError, match="No build ledger"):
        asyncio.run(
            manager.publish_release("order-change-001", "2026-12-16T10:05:00Z")
        )


def test_preflight_rejects_missing_or_failed_evaluate_record(
    tmp_path,
    monkeypatch,
):
    # Case 1: no build ledger records at all
    store, _, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        order_id="order-no-eval",
        eval_outcome=None,
    )
    called = False

    def fail_if_called(ctx):
        nonlocal called
        called = True
        return {"passed": True}

    manager = ReleaseManager(
        store=store,
        test_runner=fail_if_called,
        deployer=fail_if_called,
        halden_client=object(),
    )
    with pytest.raises(ReleasePreflightError):
        asyncio.run(
            manager.publish_release("order-no-eval", "2026-12-16T10:00:00Z")
        )
    assert called is False

    # Case 2: failed evaluate stage
    store2, _, _ = _seed_evaluated_order(
        tmp_path / "failed_eval",
        monkeypatch,
        order_id="order-bad-eval",
        eval_outcome="failed",
    )
    manager2 = ReleaseManager(
        store=store2,
        test_runner=fail_if_called,
        deployer=fail_if_called,
        halden_client=object(),
    )
    with pytest.raises(ReleasePreflightError):
        asyncio.run(
            manager2.publish_release("order-bad-eval", "2026-12-16T10:00:00Z")
        )
    assert called is False

    # Case 3: latest stage is implement, not evaluate
    store.append_build_record(
        create_build_record(
            product="order-no-eval",
            order_id="order-no-eval",
            stage="implement",
            harness="coder-harness",
            model="gpt-5",
            tokens=10,
            cost=0.001,
            virtual_now="2026-12-16T09:15:00Z",
            outcome="passed",
            commit=EVAL_COMMIT,
        )
    )
    with pytest.raises(ReleasePreflightError):
        asyncio.run(
            manager.publish_release("order-no-eval", "2026-12-16T10:00:00Z")
        )


def test_preflight_rejects_inconsistent_evaluation_ledger_product(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        order_id="order-001",
        eval_outcome=None,
    )
    store.append_build_record(
        create_build_record(
            product="prod-other",
            order_id="order-001",
            stage="evaluate",
            harness="planner-harness",
            model="gemini-pro",
            tokens=10,
            cost=0.001,
            virtual_now="2026-12-16T09:30:00Z",
            outcome="passed",
            commit=EVAL_COMMIT,
        )
    )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(),
        halden_client=object(),
    )
    with pytest.raises(ReleasePreflightError):
        asyncio.run(
            manager.publish_release("order-001", "2026-12-16T10:00:00Z")
        )


def test_failed_test_verification_prevents_deployment_and_publication(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    store.set_live_release("order-001", {"version": "0.9.0"})
    deploy_called = False
    factory_called = False

    def failing_tests(ctx):
        return {"passed": False, "summary": "2 integration tests failed"}

    def deployer(ctx):
        nonlocal deploy_called
        deploy_called = True
        return _valid_release()

    async def mcp_handler(name, arguments):
        nonlocal factory_called
        factory_called = True
        return types.CallToolResult(structured_content={}, content=[])

    manager = ReleaseManager(
        store=store,
        test_runner=failing_tests,
        deployer=deployer,
        halden_client=_make_halden_client(mcp_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "failed"
    assert result["phase"] == "verification"
    assert "2 integration tests failed" in result["note"]
    assert deploy_called is False
    assert factory_called is False
    assert store["order-001"]["state"] == "failed"
    assert store.get_release_by_order("order-001") is None
    assert store.get_live_release("order-001") == {"version": "0.9.0"}


def test_failed_deployment_prevents_factory_publication_and_preserves_live(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    store.set_live_release("order-001", {"version": "0.9.0"})
    factory_called = False

    async def mcp_handler(name, arguments):
        nonlocal factory_called
        factory_called = True
        return types.CallToolResult(structured_content={}, content=[])

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {"status": "failed", "summary": "Container push failed"},
        halden_client=_make_halden_client(mcp_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "failed"
    assert result["phase"] == "deployment"
    assert "Container push failed" in result["note"]
    assert factory_called is False
    assert store["order-001"]["state"] == "failed"
    assert store.get_live_release("order-001") == {"version": "0.9.0"}


def test_invalid_release_metadata_prevents_factory_publication(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    factory_called = False

    async def mcp_handler(name, arguments):
        nonlocal factory_called
        factory_called = True
        return types.CallToolResult(structured_content={}, content=[])

    bad_release = _valid_release()
    bad_release["image_digest"] = "sha256:short"

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: bad_release,
        halden_client=_make_halden_client(mcp_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "failed"
    assert result["phase"] == "deployment"
    assert factory_called is False
    assert store["order-001"]["state"] == "failed"
    assert store.get_release_by_order("order-001") is None


def test_build_and_deployment_commit_mismatch_is_rejected(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        eval_commit="1111111",
    )
    factory_called = False

    async def mcp_handler(name, arguments):
        nonlocal factory_called
        factory_called = True
        return types.CallToolResult(structured_content={}, content=[])

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(commit_sha="2222222"),
        halden_client=_make_halden_client(mcp_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "failed"
    assert result["phase"] == "deployment"
    assert "does not match evaluated build commit" in result["note"]
    assert factory_called is False
    assert store["order-001"]["state"] == "failed"


def test_release_succeeds_without_ledger_commit_if_deployer_supplies_authentic_sha(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        eval_commit=None,
    )

    async def mcp_handler(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "order-001",
                "version": "1.0.0",
                "seq": 1,
                "repeat": False,
            },
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(commit_sha="cafe1234"),
        halden_client=_make_halden_client(mcp_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )
    assert result["status"] == "published"
    assert result["release"]["commit_sha"] == "cafe1234"


def test_definitive_factory_rejection_records_failed_and_preserves_live(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    store.set_live_release("order-001", {"version": "0.9.0"})
    calls = 0

    async def mcp_handler(name, arguments):
        nonlocal calls
        calls += 1
        if calls == 1:
            return types.CallToolResult(
                is_error=True,
                content=[
                    types.TextContent(
                        type="text",
                        text="Release rejected: invalid digest",
                    )
                ],
            )
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "order-001",
                "version": "1.0.1",
                "seq": 2,
                "repeat": False,
            },
            content=[],
        )

    version_counter = iter(["1.0.0", "1.0.1"])
    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(version=next(version_counter)),
        halden_client=_make_halden_client(mcp_handler),
    )

    first = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )
    assert first["status"] == "failed"
    assert calls == 1
    assert store.get_live_release("order-001") == {"version": "0.9.0"}
    assert store.get_release_by_order("order-001")["status"] == "failed"

    # Explicit failed release attempt permits a subsequent attempt.
    second = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:05:00Z")
    )
    assert second["status"] == "published"
    assert second["version"] == "1.0.1"
    assert len(store.list_release_records_by_order("order-001")) == 2


def test_uncertain_transport_failure_recorded_without_retry_and_blocks_republish(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    store.set_live_release("order-001", {"version": "0.9.0"})
    calls = 0

    async def crashing_handler(name, arguments):
        nonlocal calls
        calls += 1
        raise TimeoutError("MCP request timed out after dispatch")

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(),
        halden_client=_make_halden_client(crashing_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "publication_uncertain"
    assert calls == 1
    assert store.get_live_release("order-001") == {"version": "0.9.0"}
    assert store["order-001"]["state"] == "building"
    assert store.get_release_by_order("order-001")["status"] == (
        "publication_uncertain"
    )

    # Automatic retry must be blocked until explicit reconciliation.
    with pytest.raises(ReleaseStateConflictError):
        asyncio.run(
            manager.publish_release("order-001", "2026-12-16T10:05:00Z")
        )
    assert calls == 1


@pytest.mark.parametrize(
    "bad_structured",
    [
        {"not_valid": True},
        {
            "order_id": "order-wrong",
            "product_id": "order-001",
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
            "product_id": "order-001",
            "version": "9.9.9",
            "seq": 1,
            "repeat": False,
        },
        {
            "order_id": "order-001",
            "product_id": "order-001",
            "version": "1.0.0",
            "seq": True,
            "repeat": False,
        },
    ],
)
def test_malformed_or_mismatched_factory_response_recorded_as_uncertain(
    tmp_path,
    monkeypatch,
    bad_structured,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    calls = 0

    async def bad_handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(
            structured_content=bad_structured,
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(),
        halden_client=_make_halden_client(bad_handler),
    )

    result = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )

    assert result["status"] == "publication_uncertain"
    assert calls == 1
    assert store.get_live_release("order-001") is None
    assert store["order-001"]["state"] == "building"


def test_existing_pending_attempt_blocks_duplicate_publication(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    store.create_release_attempt(
        "order-001",
        _valid_release(),
        virtual_now="2026-12-16T09:50:00Z",
    )
    called = False

    def fail_if_called(ctx):
        nonlocal called
        called = True
        return {"passed": True}

    manager = ReleaseManager(
        store=store,
        test_runner=fail_if_called,
        deployer=fail_if_called,
        halden_client=object(),
    )

    with pytest.raises(ReleaseStateConflictError):
        asyncio.run(
            manager.publish_release("order-001", "2026-12-16T10:00:00Z")
        )
    assert called is False


def test_existing_published_attempt_is_idempotent_without_recalling_factory(
    tmp_path,
    monkeypatch,
):
    store, _, _ = _seed_evaluated_order(tmp_path, monkeypatch)
    adapter_calls = 0
    factory_calls = 0

    def test_runner(ctx):
        nonlocal adapter_calls
        adapter_calls += 1
        return {"passed": True}

    def deployer(ctx):
        nonlocal adapter_calls
        adapter_calls += 1
        return _valid_release()

    async def mcp_handler(name, arguments):
        nonlocal factory_calls
        factory_calls += 1
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "order-001",
                "version": "1.0.0",
                "seq": 5,
                "repeat": False,
            },
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=test_runner,
        deployer=deployer,
        halden_client=_make_halden_client(mcp_handler),
    )

    first = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )
    second = asyncio.run(
        manager.publish_release("order-001", "2026-12-16T10:15:00Z")
    )

    assert first["idempotent"] is False
    assert second["idempotent"] is True
    assert second["status"] == "published"
    assert second["attempt_id"] == first["attempt_id"]
    assert second["factory_response"] == first["factory_response"]
    assert adapter_calls == 2
    assert factory_calls == 1


def test_atomic_promotion_failure_does_not_report_live_or_retry_factory(
    tmp_path,
    monkeypatch,
):
    store, _, db_path = _seed_evaluated_order(tmp_path, monkeypatch)
    store.set_live_release("order-001", {"version": "0.9.0"})
    factory_calls = 0

    async def mcp_handler(name, arguments):
        nonlocal factory_calls
        factory_calls += 1
        # Simulate SQLite trigger blocking orders promotion during commit.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                """
                CREATE TRIGGER abort_promote_orders
                BEFORE UPDATE ON orders
                BEGIN
                    SELECT RAISE(ABORT, 'simulated promotion failure');
                END;
                """
            )
            conn.commit()
        finally:
            conn.close()

        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "order-001",
                "version": "1.0.0",
                "seq": 8,
                "repeat": False,
            },
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(),
        halden_client=_make_halden_client(mcp_handler),
    )

    with pytest.raises(ReleaseStateConflictError, match="reconciliation"):
        asyncio.run(
            manager.publish_release("order-001", "2026-12-16T10:00:00Z")
        )

    assert factory_calls == 1
    assert store.get_live_release("order-001") == {"version": "0.9.0"}
    assert store["order-001"]["state"] == "building"
    assert store.get_release_by_order("order-001")["status"] == (
        "publication_uncertain"
    )


def test_async_adapters_work_and_secrets_never_persist_in_notes_or_db(
    tmp_path,
    monkeypatch,
):
    secret = "ftok-ultra-secret-999"
    store, _, db_path = _seed_evaluated_order(tmp_path, monkeypatch)

    async def async_test_runner(ctx):
        await asyncio.sleep(0)
        raise RuntimeError(f"Runner boom with {secret}")

    async def async_deployer(ctx):
        await asyncio.sleep(0)
        return _valid_release()

    client = _make_halden_client(
        lambda name, args: _async_ok(),
        token=secret,
    )
    failing_manager = ReleaseManager(
        store=store,
        test_runner=async_test_runner,
        deployer=async_deployer,
        halden_client=client,
    )
    failed = asyncio.run(
        failing_manager.publish_release("order-001", "2026-12-16T10:00:00Z")
    )
    assert failed["status"] == "failed"
    assert secret not in failed["note"]
    assert "[REDACTED]" in failed["note"]

    # Also test async happy path for both async test_runner and async deployer.
    store2, _, db_path2 = _seed_evaluated_order(
        tmp_path / "async_ok",
        monkeypatch,
        order_id="order-async",
    )

    async def async_tests_ok(ctx):
        await asyncio.sleep(0)
        return {"passed": True}

    async def async_deploy_ok(ctx):
        await asyncio.sleep(0)
        return _valid_release(product_id="order-async", version="2.0.0")

    async def mcp_ok(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": "order-async",
                "product_id": "order-async",
                "version": "2.0.0",
                "seq": 3,
                "repeat": False,
            },
            content=[],
        )

    ok_manager = ReleaseManager(
        store=store2,
        test_runner=async_tests_ok,
        deployer=async_deploy_ok,
        halden_client=_make_halden_client(mcp_ok, token=secret),
    )
    ok_res = asyncio.run(
        ok_manager.publish_release("order-async", "2026-12-16T10:00:00Z")
    )
    assert ok_res["status"] == "published"
    assert ok_res["version"] == "2.0.0"

    for check_db in (db_path, db_path2):
        conn = sqlite3.connect(check_db)
        try:
            for table in ("orders", "products", "releases"):
                rows = conn.execute(
                    f"SELECT data_json FROM {table}"
                ).fetchall()
                assert all(secret not in row[0] for row in rows)
        finally:
            conn.close()


async def _async_ok():
    return types.CallToolResult(structured_content={}, content=[])


def test_bearer_auth_headers_and_adapter_credentials_are_redacted_everywhere(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.DEBUG)
    bearer_tok = "tok-ephemeral-bearer-abc123.xyz/=="
    basic_tok = "dXNlcjpzdXBlcnNlY3JldA=="
    adapter_secret = "adp-raw-secret-456"
    kv_secret = "whsec-inline-789"
    url_pass = "urlpass999"

    # Case 1: Authorization / Bearer / Basic / KV / URL creds in verification failure
    store1, _, db1 = _seed_evaluated_order(
        tmp_path / "case1",
        monkeypatch,
        order_id="order-c1",
    )

    def leaky_runner(ctx):
        raise RuntimeError(
            f"HTTP 401 Authorization: Bearer {bearer_tok}; "
            f"Authorization: Basic {basic_tok}; "
            f"webhook_secret={kv_secret}; "
            f"url=https://deployuser:{url_pass}@git.example.com/repo; "
            f"extra={adapter_secret}"
        )

    leaky_runner.api_key = adapter_secret
    manager1 = ReleaseManager(
        store=store1,
        test_runner=leaky_runner,
        deployer=lambda ctx: _valid_release(product_id="order-c1"),
        halden_client=_make_halden_client(lambda n, a: _async_ok()),
    )
    res1 = asyncio.run(
        manager1.publish_release("order-c1", "2026-12-16T10:00:00Z")
    )
    assert res1["status"] == "failed"
    assert "Bearer [REDACTED]" in res1["note"]
    assert "Basic [REDACTED]" in res1["note"]
    assert "webhook_secret=[REDACTED]" in res1["note"]
    assert "https://[REDACTED]@git.example.com/repo" in res1["note"]

    # Case 2: Unsupported deploy_status carrying a Bearer token
    store2, _, db2 = _seed_evaluated_order(
        tmp_path / "case2",
        monkeypatch,
        order_id="order-c2",
    )
    manager2 = ReleaseManager(
        store=store2,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "status": f"bearer {bearer_tok}",
            "release": _valid_release(product_id="order-c2"),
        },
        halden_client=_make_halden_client(lambda n, a: _async_ok()),
    )
    res2 = asyncio.run(
        manager2.publish_release("order-c2", "2026-12-16T10:00:00Z")
    )
    assert res2["status"] == "failed"
    assert "[REDACTED]" in res2["note"]

    # Case 3: Standalone Bearer / Authorization in factory transport failure
    store3, _, db3 = _seed_evaluated_order(
        tmp_path / "case3",
        monkeypatch,
        order_id="order-c3",
    )

    async def leaky_mcp(name, arguments):
        raise RuntimeError(
            f"Upstream rejected Authorization: {bearer_tok} and Bearer {bearer_tok}"
        )

    manager3 = ReleaseManager(
        store=store3,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(product_id="order-c3"),
        halden_client=_make_halden_client(leaky_mcp),
    )
    res3 = asyncio.run(
        manager3.publish_release("order-c3", "2026-12-16T10:00:00Z")
    )
    assert res3["status"] == "publication_uncertain"
    assert "[REDACTED]" in res3["note"]

    # Case 4: Post-acceptance promotion failure message redacts Bearer / tokens
    store4, _, db4 = _seed_evaluated_order(
        tmp_path / "case4",
        monkeypatch,
        order_id="order-c4",
    )

    async def trigger_leaky_promote_error(name, arguments):
        conn = sqlite3.connect(db4)
        try:
            conn.execute(
                f"""
                CREATE TRIGGER abort_promote_with_secret
                BEFORE UPDATE ON orders
                BEGIN
                    SELECT RAISE(ABORT, 'Bearer {bearer_tok} failed commit');
                END;
                """
            )
            conn.commit()
        finally:
            conn.close()
        return types.CallToolResult(
            structured_content={
                "order_id": "order-c4",
                "product_id": "order-c4",
                "version": "1.0.0",
                "seq": 1,
                "repeat": False,
            },
            content=[],
        )

    manager4 = ReleaseManager(
        store=store4,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(product_id="order-c4"),
        halden_client=_make_halden_client(trigger_leaky_promote_error),
    )
    with pytest.raises(ReleaseStateConflictError) as exc_info:
        asyncio.run(
            manager4.publish_release("order-c4", "2026-12-16T10:00:00Z")
        )

    all_secrets = (bearer_tok, basic_tok, adapter_secret, kv_secret, url_pass)
    for sec in all_secrets:
        assert sec not in res1["note"]
        assert sec not in res2["note"]
        assert sec not in res3["note"]
        assert sec not in str(exc_info.value)
        assert sec not in caplog.text

    for db_file in (db1, db2, db3, db4):
        conn = sqlite3.connect(db_file)
        try:
            for table in ("orders", "products", "releases"):
                rows = conn.execute(
                    f"SELECT data_json FROM {table}"
                ).fetchall()
                for row in rows:
                    for sec in all_secrets:
                        assert sec not in row[0]
        finally:
            conn.close()


def _seed_live_new_and_built_change(
    tmp_path,
    monkeypatch,
    *,
    product_id="order-init-1",
    change_order_id="order-chg-1",
    change_commit="c0de5678",
):
    store, repo_mgr, db_path = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        order_id=product_id,
    )

    async def init_handler(name, arguments):
        assert name == "mark_build_complete"
        return types.CallToolResult(
            structured_content={
                "order_id": product_id,
                "product_id": product_id,
                "version": "1.0.0",
                "seq": 1,
                "repeat": False,
            },
            content=[],
        )

    init_mgr = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: _valid_release(product_id=product_id, version="1.0.0"),
        halden_client=_make_halden_client(init_handler),
        repo_manager=repo_mgr,
    )
    init_res = asyncio.run(
        init_mgr.publish_release(product_id, "2026-12-16T09:45:00Z")
    )
    assert init_res["status"] == "published"

    submit_res = submit_order(
        order_id=change_order_id,
        run_id="run-chg",
        kind="change",
        client_name="Client",
        request_text="Add CSV export",
        world={"mcp_url": "https://halden.example.com/mcp"},
        virtual_now="2026-12-16T10:00:00Z",
        product_id=product_id,
    )
    assert submit_res["accepted"] is True

    ChangeOrderService(store).accept_change_order(
        change_order_id,
        virtual_now="2026-12-16T10:05:00Z",
        updates={"purpose": "Track returns with CSV export."},
        completeness_status="ready_for_build",
    )

    def stage_executor(ctx):
        stage = ctx["stage"]
        return {
            "outcome": "passed",
            "tokens": 100,
            "cost": 0.01,
            "commit": change_commit if stage in {"implement", "evaluate"} else None,
            "summary": f"Completed {stage}",
        }

    builder = Builder(
        store=store,
        router=ModelRouter(_routing_config()),
        repo_manager=repo_mgr,
        stage_executor=stage_executor,
    )
    build_res = builder.run_build(change_order_id, virtual_now="2026-12-16T10:10:00Z")
    assert build_res["status"] == "evaluated"
    return store, repo_mgr, db_path


def test_change_order_publish_release_via_report_change_live_and_idempotency(
    tmp_path,
    monkeypatch,
):
    store, repo_mgr, db_path = _seed_live_new_and_built_change(tmp_path, monkeypatch)
    factory_calls = []

    async def change_handler(name, arguments):
        factory_calls.append((name, dict(arguments)))
        return types.CallToolResult(
            structured_content={
                "order_id": "order-chg-1",
                "version": "2.0.0",
                "seq": 19,
            },
            content=[],
        )

    seen_contexts = []

    def verifier(ctx):
        seen_contexts.append(ctx)
        assert ctx["kind"] == "change"
        assert ctx["parent_live_release"]["version"] == "1.0.0"
        return {"passed": True}

    def deployer(ctx):
        assert ctx["kind"] == "change"
        return {
            "product_id": "order-init-1",
            "version": "2.0.0",
            "commit_sha": "c0de5678",
            "endpoints": {"export": "https://prod.example.com/v2/export"},
            "notes": "Deployed CSV export",
        }

    manager = ReleaseManager(
        store=store,
        test_runner=verifier,
        deployer=deployer,
        halden_client=_make_halden_client(change_handler),
        repo_manager=repo_mgr,
    )

    res = asyncio.run(
        manager.publish_release("order-chg-1", "2026-12-16T10:20:00Z")
    )
    assert res["status"] == "published"
    assert res["version"] == "2.0.0"
    assert res["idempotent"] is False
    assert res["factory_response"] == {
        "order_id": "order-chg-1",
        "version": "2.0.0",
        "seq": 19,
    }
    assert factory_calls == [
        (
            "report_change_live",
            {
                "order_id": "order-chg-1",
                "version": "2.0.0",
                "commit_sha": "c0de5678",
                "endpoints": {"export": "https://prod.example.com/v2/export"},
            },
        )
    ]

    reopened = OrderStore(db_path)
    live = reopened.get_live_release("order-init-1")
    assert live["version"] == "2.0.0"
    assert live["order_id"] == "order-chg-1"
    assert live["parent_live_version"] == "1.0.0"
    assert live["mold_version"] == 2
    assert reopened["order-chg-1"]["state"] == "live"
    assert reopened["order-chg-1"]["release"] == "2.0.0"
    # Original order & release history untouched.
    assert reopened["order-init-1"]["state"] == "live"
    assert reopened["order-init-1"]["release"] == "1.0.0"

    # Second call is idempotent and does not call factory again.
    replay = asyncio.run(
        manager.publish_release("order-chg-1", "2026-12-16T10:25:00Z")
    )
    assert replay["idempotent"] is True
    assert replay["version"] == "2.0.0"
    assert replay["attempt_id"] == res["attempt_id"]
    assert len(factory_calls) == 1


def test_change_order_rejects_same_version_or_bad_commit_preserving_live_v1(
    tmp_path,
    monkeypatch,
):
    store1, repo1, _ = _seed_live_new_and_built_change(tmp_path / "samever", monkeypatch)
    factory_called = False

    async def handler(name, arguments):
        nonlocal factory_called
        factory_called = True
        return types.CallToolResult(structured_content={}, content=[])

    mgr1 = ReleaseManager(
        store=store1,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-init-1",
            "version": "1.0.0",  # Same as current live version!
            "commit_sha": "c0de5678",
        },
        halden_client=_make_halden_client(handler),
        repo_manager=repo1,
    )
    fail_same = asyncio.run(
        mgr1.publish_release("order-chg-1", "2026-12-16T10:20:00Z")
    )
    assert fail_same["status"] == "failed"
    assert factory_called is False
    assert store1.get_live_release("order-init-1")["version"] == "1.0.0"

    store2, repo2, _ = _seed_live_new_and_built_change(tmp_path / "badcommit", monkeypatch)
    mgr2 = ReleaseManager(
        store=store2,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-init-1",
            "version": "2.0.0",
            "commit_sha": "deadbeef",  # Mismatches c0de5678
        },
        halden_client=_make_halden_client(handler),
        repo_manager=repo2,
    )
    fail_commit = asyncio.run(
        mgr2.publish_release("order-chg-1", "2026-12-16T10:20:00Z")
    )
    assert fail_commit["status"] == "failed"
    assert factory_called is False
    assert store2.get_live_release("order-init-1")["version"] == "1.0.0"


def test_change_order_uncertain_factory_response_and_stale_live_parent_protection(
    tmp_path,
    monkeypatch,
):
    store1, repo1, _ = _seed_live_new_and_built_change(tmp_path / "unc", monkeypatch)
    calls = 0

    async def timeout_handler(name, arguments):
        nonlocal calls
        calls += 1
        raise TimeoutError("timed out calling report_change_live")

    mgr1 = ReleaseManager(
        store=store1,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-init-1",
            "version": "2.0.0",
            "commit_sha": "c0de5678",
        },
        halden_client=_make_halden_client(timeout_handler),
        repo_manager=repo1,
    )
    uncertain = asyncio.run(
        mgr1.publish_release("order-chg-1", "2026-12-16T10:20:00Z")
    )
    assert uncertain["status"] == "publication_uncertain"
    assert calls == 1
    assert store1.get_live_release("order-init-1")["version"] == "1.0.0"

    # Blocks second factory call while uncertain.
    with pytest.raises(ReleaseStateConflictError):
        asyncio.run(
            mgr1.publish_release("order-chg-1", "2026-12-16T10:25:00Z")
        )
    assert calls == 1

    # Explicit reconciliation unblocks future retry.
    store1.reconcile_release_attempt(
        uncertain["attempt_id"],
        virtual_now="2026-12-16T10:26:00Z",
        note="Factory confirmed change never landed.",
    )

    # Stale parent protection if live release moved concurrently before promotion.
    store2, repo2, _ = _seed_live_new_and_built_change(tmp_path / "stale", monkeypatch)

    async def move_live_during_call(name, arguments):
        store2.set_live_release(
            "order-init-1",
            {
                "product_id": "order-init-1",
                "version": "1.5.0",
                "commit_sha": "f00dbabe",
            },
        )
        return types.CallToolResult(
            structured_content={
                "order_id": "order-chg-1",
                "version": "2.0.0",
                "seq": 21,
            },
            content=[],
        )

    mgr2 = ReleaseManager(
        store=store2,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-init-1",
            "version": "2.0.0",
            "commit_sha": "c0de5678",
        },
        halden_client=_make_halden_client(move_live_during_call),
        repo_manager=repo2,
    )
    with pytest.raises(ReleaseStateConflictError, match="Stale parent"):
        asyncio.run(
            mgr2.publish_release("order-chg-1", "2026-12-16T10:20:00Z")
        )
    assert store2.get_live_release("order-init-1")["version"] == "1.5.0"


def test_version_only_week2_release_omits_optional_artifacts_and_stays_idempotent(
    tmp_path,
    monkeypatch,
):
    store, repo_manager, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        order_id="order-vonly",
        eval_commit=None,
    )
    outbound_calls = []

    async def mcp_handler(name, arguments):
        outbound_calls.append((name, arguments))
        return types.CallToolResult(
            structured_content={
                "order_id": "order-vonly",
                "product_id": "order-vonly",
                "version": "1.0.0",
                "seq": 42,
                "repeat": False,
            },
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True, "summary": "ok"},
        deployer=lambda ctx: {"version": "1.0.0"},
        halden_client=_make_halden_client(mcp_handler),
        repo_manager=repo_manager,
    )

    first = asyncio.run(
        manager.publish_release("order-vonly", "2026-12-19T08:00:00Z")
    )
    assert first["status"] == "published"
    assert first["idempotent"] is False
    # Outbound payload sent strictly {"version": "1.0.0"} without inventing optional fields.
    assert outbound_calls == [
        ("mark_build_complete", {"order_id": "order-vonly", "release": {"version": "1.0.0"}})
    ]
    # Internal stored release tracks product_id + version only without fabricated artifacts.
    assert first["release"] == {"product_id": "order-vonly", "version": "1.0.0"}
    assert store.get_live_release("order-vonly")["version"] == "1.0.0"

    # Duplicate publish remains idempotent without calling Halden Trail a second time.
    second = asyncio.run(
        manager.publish_release("order-vonly", "2026-12-19T08:01:00Z")
    )
    assert second["status"] == "published"
    assert second["idempotent"] is True
    assert len(outbound_calls) == 1


def test_real_git_repo_strictly_verifies_commit_sha_without_oci_fields(
    tmp_path,
    monkeypatch,
):
    store, repo_manager, _ = _seed_evaluated_order(
        tmp_path,
        monkeypatch,
        order_id="order-git-1",
        eval_outcome=None,
    )
    repo_manager.ensure_product_workspace("order-git-1")
    repo_manager.write_workspace_file("order-git-1", "app.py", "VERSION = '1.0.0'\n")
    real_sha = repo_manager.commit_workspace("order-git-1", "feat: initial build")

    store.append_build_record(
        create_build_record(
            product="order-git-1",
            order_id="order-git-1",
            stage="evaluate",
            harness="planner-harness",
            model="gemini-pro",
            tokens=100,
            cost=0.01,
            virtual_now="2026-12-19T08:05:00Z",
            outcome="passed",
            commit=real_sha,
        )
    )

    # Fabricated commit_sha non-existent in .git must fail closed.
    bad_calls = 0

    async def never_called(name, arguments):
        nonlocal bad_calls
        bad_calls += 1
        return types.CallToolResult(structured_content={}, content=[])

    bad_manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-git-1",
            "version": "1.0.0",
            "commit_sha": "1234567890abcdef",
        },
        halden_client=_make_halden_client(never_called),
        repo_manager=repo_manager,
    )
    rejected = asyncio.run(
        bad_manager.publish_release("order-git-1", "2026-12-19T08:10:00Z")
    )
    assert rejected["status"] == "failed"
    assert rejected["phase"] == "deployment"
    assert bad_calls == 0

    # Reset order state to building so real verified commit_sha publishes cleanly.
    store.update("order-git-1", state="building", stage="evaluate")
    good_calls = []

    async def ok_factory(name, arguments):
        good_calls.append(arguments)
        return types.CallToolResult(
            structured_content={
                "order_id": "order-git-1",
                "product_id": "order-git-1",
                "version": "1.0.0",
                "seq": 5,
                "repeat": False,
            },
            content=[],
        )

    good_manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": "order-git-1",
            "version": "1.0.0",
            "commit_sha": real_sha,
        },
        halden_client=_make_halden_client(ok_factory),
        repo_manager=repo_manager,
    )
    published = asyncio.run(
        good_manager.publish_release("order-git-1", "2026-12-19T08:15:00Z")
    )
    assert published["status"] == "published"
    assert good_calls == [
        {
            "order_id": "order-git-1",
            "release": {
                "product_id": "order-git-1",
                "version": "1.0.0",
                "commit_sha": real_sha,
            },
        }
    ]
    assert published["release"]["commit_sha"] == real_sha


def test_change_order_publish_release_without_commit_sha_omits_commit_outbound(
    tmp_path,
    monkeypatch,
):
    store, repo_mgr, db_path = _seed_live_new_and_built_change(
        tmp_path,
        monkeypatch,
        change_commit=None,
    )
    factory_calls = []

    async def change_handler(name, arguments):
        factory_calls.append((name, dict(arguments)))
        return types.CallToolResult(
            structured_content={
                "order_id": "order-chg-1",
                "version": "1.0.1",
                "seq": 22,
            },
            content=[],
        )

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {"version": "1.0.1"},
        halden_client=_make_halden_client(change_handler),
        repo_manager=repo_mgr,
    )
    res = asyncio.run(
        manager.publish_release("order-chg-1", "2026-12-19T08:20:00Z")
    )
    assert res["status"] == "published"
    assert res["version"] == "1.0.1"
    assert factory_calls == [
        (
            "report_change_live",
            {
                "order_id": "order-chg-1",
                "version": "1.0.1",
            },
        )
    ]

    reopened = OrderStore(db_path)
    live = reopened.get_live_release("order-init-1")
    assert live["version"] == "1.0.1"
    assert "commit_sha" not in live
