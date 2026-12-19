from __future__ import annotations

import asyncio
import json
from typing import Any

import mcp.types as types
import pytest

from app.handlers import submit_order
from app.order_store import OrderStore
from app.policies.model_router import ModelRouter
from app.policies.product_mold import create_product_mold
from app.services.builder import Builder
from app.services.change_order import ChangeOrderService
from app.services.halden_trail import HaldenTrailClient
from app.services.local_deployer import LocalDeployer, LocalDeployerError
from app.services.release_manager import ReleaseManager
from app.services.repo_manager import RepositoryManager


def _routing_config() -> dict[str, Any]:
    return {
        "harnesses": {"h1": {"available": True, "models": ["m1"]}},
        "models": {"m1": {"available": True}},
        "stage_routes": {},
        "default_route": {"harness": "h1", "model": "m1"},
    }


def _seed_ready_mold(store: OrderStore, order_id: str, product_id: str) -> None:
    store.save_product_mold(
        create_product_mold(
            product_id=product_id,
            order_id=order_id,
            purpose="Operate pantry workflow cleanly.",
            virtual_now="2026-12-19T08:00:00Z",
            scope_in=[{"item": "Core workflow", "provenance": "user_provided"}],
            capabilities=[
                {
                    "id": "cap-1",
                    "name": "Core",
                    "description": "Handle requests safely.",
                    "provenance": "user_provided",
                }
            ],
            completeness_status="ready_for_build",
        )
    )


def _make_halden_client(call_handler) -> HaldenTrailClient:
    class FakeSession:
        async def initialize(self):
            return None

        async def call_tool(self, name, arguments):
            return await call_handler(name, arguments)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def session_factory(mcp_url, factory_token):
        yield FakeSession()

    return HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-local-deployer",
        session_factory=session_factory,
    )


def test_local_deployer_new_product_uses_real_verified_commit_sha(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    repo_mgr = RepositoryManager(
        store,
        tmp_path / "repos",
        tmp_path / "harness",
    )
    repo_mgr.register_product_repo("prod-1", tmp_path / "repos" / "prod-1")
    repo_path = repo_mgr.ensure_product_workspace("prod-1")
    repo_mgr.write_workspace_files("prod-1", {"app.py": "VALUE = 1\n"})
    real_sha = repo_mgr.commit_workspace("prod-1", "Initial build")

    deployer = LocalDeployer(repo_manager=repo_mgr)
    release = deployer(
        {
            "order_id": "ord-1",
            "product_id": "prod-1",
            "kind": "new_product",
            "repo_path": str(repo_path),
            "evaluate_record": {"outcome": "passed", "commit": real_sha},
            "parent_live_release": None,
        }
    )

    assert release == {
        "product_id": "prod-1",
        "version": "1.0.0",
        "commit_sha": real_sha,
    }
    assert "image_digest" not in release
    assert "repo_url" not in release
    assert "endpoints" not in release


def test_local_deployer_omits_commit_sha_when_no_commit_exists():
    deployer = LocalDeployer(default_initial_version="0.1.0")
    release = deployer(
        {
            "order_id": "ord-1",
            "product_id": "prod-1",
            "kind": "new_product",
            "evaluate_record": {"outcome": "passed", "commit": None},
        }
    )

    assert release == {
        "product_id": "prod-1",
        "version": "0.1.0",
    }
    assert "commit_sha" not in release


def test_local_deployer_rejects_unverified_or_fabricated_commit_sha(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    repo_mgr = RepositoryManager(
        store,
        tmp_path / "repos",
        tmp_path / "harness",
    )
    repo_mgr.register_product_repo("prod-1", tmp_path / "repos" / "prod-1")
    repo_mgr.ensure_product_workspace("prod-1")
    repo_mgr.write_workspace_files("prod-1", {"app.py": "VALUE = 1\n"})
    repo_mgr.commit_workspace("prod-1", "Initial build")

    deployer = LocalDeployer(repo_manager=repo_mgr)
    with pytest.raises(LocalDeployerError, match="Cannot verify evaluated commit"):
        deployer(
            {
                "order_id": "ord-1",
                "product_id": "prod-1",
                "kind": "new_product",
                "evaluate_record": {"outcome": "passed", "commit": "deadbeef" * 5},
            }
        )


def test_local_deployer_change_order_version_bumping_and_validation(tmp_path):
    deployer = LocalDeployer()
    rel1 = deployer(
        {
            "order_id": "chg-1",
            "product_id": "prod-1",
            "kind": "change",
            "parent_live_release": {"version": "1.0.0"},
            "evaluate_record": {"outcome": "passed", "commit": None},
        }
    )
    assert rel1 == {"product_id": "prod-1", "version": "1.0.1"}

    rel_v = deployer(
        {
            "order_id": "chg-2",
            "product_id": "prod-1",
            "kind": "change",
            "parent_live_release": {"version": "v2.3.9"},
            "evaluate_record": {"outcome": "passed", "commit": None},
        }
    )
    assert rel_v == {"product_id": "prod-1", "version": "v2.3.10"}

    rel_custom_fmt = deployer(
        {
            "order_id": "chg-3",
            "product_id": "prod-1",
            "kind": "change",
            "parent_live_release": {"version": "larkspur-r1"},
            "evaluate_record": {"outcome": "passed", "commit": None},
        }
    )
    assert rel_custom_fmt == {"product_id": "prod-1", "version": "larkspur-r1.1"}

    bad_bumper = LocalDeployer(version_bumper=lambda parent, ctx: parent)
    with pytest.raises(LocalDeployerError, match="must differ from parent_live_version"):
        bad_bumper(
            {
                "order_id": "chg-4",
                "product_id": "prod-1",
                "kind": "change",
                "parent_live_release": {"version": "1.0.0"},
                "evaluate_record": {"outcome": "passed", "commit": None},
            }
        )


def test_local_deployer_rejects_secret_endpoints():
    with pytest.raises(LocalDeployerError, match="without secrets"):
        LocalDeployer(endpoints={"api_key": "secret-123"})


def test_local_deployer_integrates_with_builder_and_release_manager_end_to_end(
    tmp_path,
    monkeypatch,
):
    db_path = tmp_path / "orders.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    repo_mgr = RepositoryManager(
        store,
        tmp_path / "repos",
        tmp_path / "harness",
    )
    deployer = LocalDeployer(repo_manager=repo_mgr)

    submit_order(
        order_id="ord-lark-1",
        run_id="run-1",
        kind="new_product",
        client_name="Larkspur Pantry",
        request_text="Build operations tool",
        world={"mcp_url": "https://halden.example.com/mcp"},
        virtual_now="2026-12-19T08:00:00Z",
    )
    _seed_ready_mold(store, "ord-lark-1", "ord-lark-1")
    repo_mgr.register_product_repo(
        "ord-lark-1",
        tmp_path / "repos" / "ord-lark-1",
    )

    def stage_executor_v1(ctx):
        return {
            "outcome": "passed",
            "tokens": 20,
            "cost": 0.01,
            "files": {"app.py": f"# stage {ctx['stage']}\nVERSION = 1\n"}
            if ctx["stage"] == "implement"
            else None,
            "summary": f"ok {ctx['stage']}",
        }

    builder = Builder(
        store=store,
        router=ModelRouter(_routing_config()),
        repo_manager=repo_mgr,
        stage_executor=stage_executor_v1,
        auto_commit=True,
    )
    build1 = builder.run_build("ord-lark-1", virtual_now="2026-12-19T08:05:00Z")
    assert build1["status"] == "evaluated"

    factory_calls: list[tuple[str, dict[str, Any]]] = []

    async def factory_handler(name, arguments):
        factory_calls.append((name, json.loads(json.dumps(arguments))))
        if name == "mark_build_complete":
            return types.CallToolResult(
                structured_content={
                    "order_id": "ord-lark-1",
                    "product_id": "ord-lark-1",
                    "version": arguments["release"]["version"],
                    "seq": 1,
                    "repeat": False,
                },
                content=[],
            )
        if name == "report_change_live":
            return types.CallToolResult(
                structured_content={
                    "order_id": arguments["order_id"],
                    "version": arguments["version"],
                    "seq": 2,
                },
                content=[],
            )
        raise AssertionError(f"Unexpected tool {name}")

    manager = ReleaseManager(
        store=store,
        test_runner=lambda ctx: {"passed": True},
        deployer=deployer,
        halden_client=_make_halden_client(factory_handler),
        repo_manager=repo_mgr,
    )
    pub1 = asyncio.run(manager.publish_release("ord-lark-1", "2026-12-19T08:10:00Z"))
    assert pub1["status"] == "published"
    sha_v1 = repo_mgr.get_head_commit("ord-lark-1")
    assert sha_v1 is not None
    assert factory_calls[0] == (
        "mark_build_complete",
        {
            "order_id": "ord-lark-1",
            "release": {
                "product_id": "ord-lark-1",
                "version": "1.0.0",
                "commit_sha": sha_v1,
            },
        },
    )

    # Submit a change order without creating a git commit (commit omitted cleanly).
    submit_order(
        order_id="ord-lark-chg",
        run_id="run-1",
        kind="change",
        client_name="Larkspur Pantry",
        request_text="Adjust rule",
        world={"mcp_url": "https://halden.example.com/mcp"},
        virtual_now="2026-12-19T08:15:00Z",
        product_id="ord-lark-1",
    )
    ChangeOrderService(store).accept_change_order(
        "ord-lark-chg",
        virtual_now="2026-12-19T08:16:00Z",
        updates={"purpose": "Operate pantry workflow cleanly with updated rule."},
        completeness_status="ready_for_build",
    )

    builder_no_commit = Builder(
        store=store,
        router=ModelRouter(_routing_config()),
        repo_manager=repo_mgr,
        stage_executor=lambda ctx: {
            "outcome": "passed",
            "tokens": 10,
            "cost": 0.01,
            "summary": "evaluated without commit",
        },
        auto_commit=False,
    )
    build2 = builder_no_commit.run_build(
        "ord-lark-chg",
        virtual_now="2026-12-19T08:20:00Z",
    )
    assert build2["status"] == "evaluated"

    pub2 = asyncio.run(manager.publish_release("ord-lark-chg", "2026-12-19T08:25:00Z"))
    assert pub2["status"] == "published"
    assert pub2["version"] == "1.0.1"
    assert factory_calls[1] == (
        "report_change_live",
        {
            "order_id": "ord-lark-chg",
            "version": "1.0.1",
        },
    )
