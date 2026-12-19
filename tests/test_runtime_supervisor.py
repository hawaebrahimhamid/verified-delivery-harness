from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import threading
from typing import Any

import httpx
import mcp.types as mcp_types
import pytest

from app import handlers
from app.handlers import order_status, submit_order
from app.main import main as app_main
from app.order_store import OrderStore
from app.policies.model_router import ModelRouter
from app.services.halden_trail import HaldenTrailClient
from app.services.model_client import (
    HttpRequestSpec,
    HttpResponseData,
    ModelProviderAdapter,
    ModelRequest,
    ProviderRegistration,
)
from app.services.mold_synthesizer import MoldSynthesizer
from app.services.order_orchestrator import OrderOrchestrator
from app.services.repo_manager import RepositoryManager
from app.services.runtime_state import BudgetTracker, runtime_state
from app.services.runtime_supervisor import (
    RuntimeSupervisor,
    RuntimeSupervisorConfigError,
)
from app.services.world_discovery import WorldDiscoveryBridge
from app.services.world_mcp import ROLE_APP, ROLE_FACTORY, WorldMcpClient


FAKE_MCP_URL = "https://simhours.example.test/api/mcp/world"
FAKE_RELAY_URL = "https://simhours.example.test/api/mcp/relay"
FAKE_RELAY_KEY = "swrelay.v1.secret-supervisor-relay-000"
FAKE_FACTORY_TOKEN = "swfactory.v1.secret-sup-factory-111"
FAKE_APP_TOKEN = "swapp.v1.secret-sup-app-222"
FAKE_WEBHOOK_SECRET = "whsec_c2VjcmV0LXN1cC13ZWJob29rLTMzMw=="
FAKE_MODEL_KEY = "sk-sup-model-secret-44445555"
VALID_DIGEST = f"sha256:{'a1b2c3d4' * 8}"
EVAL_COMMIT = "a1b2c3d4"


def _routing_config() -> dict[str, Any]:
    return {
        "harnesses": {"h1": {"available": True, "models": ["m1"]}},
        "models": {"m1": {"available": True}},
        "stage_routes": {},
        "default_route": {"harness": "h1", "model": "m1"},
    }


def _make_tool(name: str) -> mcp_types.Tool:
    return mcp_types.Tool(
        name=name,
        description="Mock MCP tool",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    )


def _make_call_result(
    *,
    text: str | None = None,
    structured_content: dict[str, Any] | None = None,
    is_error: bool = False,
) -> mcp_types.CallToolResult:
    content: list[Any] = []
    if text is not None:
        content.append(mcp_types.TextContent(type="text", text=text))
    return mcp_types.CallToolResult(
        content=content,
        structuredContent=structured_content,
        isError=is_error,
    )


class _FakeWorldSession:
    def __init__(self, *, tools: list[mcp_types.Tool], call_handler: Any) -> None:
        self.tools = tools
        self.call_handler = call_handler

    async def initialize(self) -> None:
        return None

    async def list_tools(
        self, *, params: mcp_types.PaginatedRequestParams | None = None
    ) -> mcp_types.ListToolsResult:
        return mcp_types.ListToolsResult(tools=self.tools, nextCursor=None)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> mcp_types.CallToolResult:
        out = self.call_handler(name, arguments)
        if asyncio.iscoroutine(out):
            return await out
        return out


def _session_factory_for(session: _FakeWorldSession):
    @asynccontextmanager
    async def _factory(mcp_url: str, token: str):
        yield session

    return _factory


def _make_mock_adapter() -> ModelProviderAdapter:
    def build_request(
        request: ModelRequest,
        *,
        base_url: str,
        api_key: str | None,
    ) -> HttpRequestSpec:
        return HttpRequestSpec(
            method="POST",
            url=base_url.rstrip("/") + "/synth",
            headers={"content-type": "application/json"},
            json_body={
                "request_id": request.request_id,
                "model": request.model,
                "messages": list(request.messages),
            },
        )

    def parse_response(
        response: HttpResponseData,
        *,
        request: ModelRequest,
    ) -> dict[str, Any]:
        data = response.json()
        return {
            "provider": request.provider,
            "model": data.get("model", request.model),
            "content": data["content"],
            "input_tokens": data["input_tokens"],
            "output_tokens": data["output_tokens"],
            "total_tokens": data["total_tokens"],
            "cost_usd": data["cost_usd"],
        }

    return ModelProviderAdapter(
        build_request=build_request,
        parse_response=parse_response,
    )


def _mock_http_factory(handler):
    transport = httpx.MockTransport(handler)
    return lambda: httpx.Client(transport=transport)


def _valid_mold_draft() -> dict[str, Any]:
    return {
        "purpose": "Supervised product",
        "scope_in": [{"item": "Core workflow", "provenance": "user_provided"}],
        "scope_out": [{"item": "Billing", "provenance": "inferred_default"}],
        "capabilities": [
            {
                "id": "cap-1",
                "name": "Process",
                "description": "Handle request.",
                "provenance": "user_provided",
            }
        ],
        "workflows": [
            {
                "name": "Flow",
                "trigger": "deliver",
                "steps": ["step1"],
                "provenance": "user_provided",
            }
        ],
        "business_rules": [
            {
                "rule_id": "br-1",
                "description": "Always deterministic.",
                "provenance": "user_provided",
                "confirmed": True,
            }
        ],
        "constraints": [
            {"description": "Offline only.", "provenance": "inferred_default"}
        ],
        "services": [{"service_name": "orders_get", "role": "Orders", "required": False}],
        "decisions": [
            {
                "decision_id": "dec-1",
                "topic": "Format",
                "choice": "JSON",
                "provenance": "inferred_default",
                "reason": "Structured output.",
            }
        ],
        "success_measures": [
            {"measure": "Tests pass", "provenance": "user_provided"}
        ],
        "acceptance_criteria": [
            {
                "criterion_id": "ac-1",
                "description": "Verified.",
                "provenance": "user_provided",
            }
        ],
        "unresolved_questions": [],
        "completeness_status": "ready_for_build",
    }


def _default_stage_executor(stage_request: dict[str, Any]) -> dict[str, Any]:
    return {
        "outcome": "passed",
        "tokens": 40,
        "cost": 0.01,
        "commit": EVAL_COMMIT if stage_request["stage"] == "evaluate" else None,
        "summary": f"Completed {stage_request['stage']}",
    }


@pytest.fixture
def sup_env(tmp_path, monkeypatch):
    runtime_state.clear()
    db_path = tmp_path / "supervisor.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.order_queued_hook", None)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir()
    repo_manager = RepositoryManager(store, repos_root, harness_root)
    router = ModelRouter(_routing_config())
    yield store, runtime_state, repo_manager, router, repos_root
    monkeypatch.setattr("app.handlers.order_queued_hook", None)
    runtime_state.clear()


def _build_orchestrator(
    *,
    store: OrderStore,
    reg,
    repo_manager: RepositoryManager,
    router: ModelRouter,
    repos_root,
    world_session: _FakeWorldSession,
    stage_executor=_default_stage_executor,
    test_runner=lambda ctx: {"passed": True, "summary": "OK"},
    deployer=None,
) -> OrderOrchestrator:
    if deployer is None:
        deployer = lambda ctx: {
            "product_id": ctx["product_id"],
            "version": "1.0.0",
            "repo_url": f"https://git.example.com/org/{ctx['product_id']}",
            "commit_sha": EVAL_COMMIT,
            "image_digest": VALID_DIGEST,
            "endpoints": {"api": f"https://{ctx['product_id']}.example.com/api"},
        }

    def _bridge_factory(order_id: str) -> WorldDiscoveryBridge:
        order = store.get(order_id)
        mcp_url = order["world"]["mcp_url"]
        ftok = reg.get_factory_token(order_id)
        atok = reg.get_app_token(order_id)
        f_client = WorldMcpClient(
            mcp_url,
            ftok,
            ROLE_FACTORY,
            session_factory=_session_factory_for(world_session),
        )
        a_client = (
            WorldMcpClient(
                mcp_url,
                atok,
                ROLE_APP,
                session_factory=_session_factory_for(world_session),
            )
            if atok is not None
            else None
        )
        return WorldDiscoveryBridge(f_client, app_client=a_client)

    def _synth_factory(bridge: WorldDiscoveryBridge) -> MoldSynthesizer:
        def _model_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "synth-model",
                    "content": json.dumps(
                        {"action": "finalize_mold", "mold": _valid_mold_draft()}
                    ),
                    "input_tokens": 20,
                    "output_tokens": 10,
                    "total_tokens": 30,
                    "cost_usd": 0.01,
                },
            )

        return MoldSynthesizer(
            store=store,
            view_dispatcher=bridge.view,
            ask_person_dispatcher=bridge.ask_person,
            provider="p",
            model="synth-model",
            providers={
                "p": ProviderRegistration(
                    adapter=_make_mock_adapter(),
                    base_url="https://gw.example.com",
                    api_key=FAKE_MODEL_KEY,
                )
            },
            budget_tracker=BudgetTracker(budget_usd=5.0),
            http_client_factory=_mock_http_factory(_model_handler),
            cost_estimator=lambda _ctx: 0.01,
        )

    def _halden_factory(mcp_url: str, ftok: str) -> HaldenTrailClient:
        return HaldenTrailClient(
            mcp_url,
            ftok,
            session_factory=_session_factory_for(world_session),
        )

    return OrderOrchestrator(
        store=store,
        registry=reg,
        repo_manager=repo_manager,
        router=router,
        stage_executor=stage_executor,
        synthesizer_factory=_synth_factory,
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=_halden_factory,
        test_runner=test_runner,
        deployer=deployer,
        repo_path_resolver=lambda order: repos_root / order["product_id"],
    )


class TestSubmitOrderHook:
    def test_hook_fires_only_for_new_orders_never_duplicates_and_never_blocks(
        self, sup_env, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        store, reg, _, _, _ = sup_env
        hooked_orders: list[str] = []

        def _hook(order_id: str) -> None:
            # Secrets must ALREADY be registered in RAM before hook fires.
            assert reg.get_factory_token(order_id) == FAKE_FACTORY_TOKEN
            assert store.get(order_id)["state"] == "queued"
            hooked_orders.append(order_id)

        monkeypatch.setattr(handlers, "order_queued_hook", _hook)

        payload = {
            "order_id": "ord-hook-1",
            "run_id": "run-h1",
            "kind": "new_product",
            "client_name": "Larkspur",
            "request_text": "Hook test",
            "world": {
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
            },
            "virtual_now": "2026-12-18T16:00:00Z",
        }
        first = submit_order(**payload)
        assert first["accepted"] is True
        assert hooked_orders == ["ord-hook-1"]

        # Exact duplicate does NOT re-invoke hook.
        dup = submit_order(**payload)
        assert dup == first
        assert hooked_orders == ["ord-hook-1"]

        # Failing hook still returns accepted=True without leaking token.
        def _failing_hook(order_id: str) -> None:
            raise RuntimeError(f"queue wake failed {FAKE_FACTORY_TOKEN}")

        monkeypatch.setattr(handlers, "order_queued_hook", _failing_hook)
        res = submit_order(
            **{**payload, "order_id": "ord-hook-2", "product_id": "prod-hook-2"}
        )
        assert res["accepted"] is True
        assert FAKE_FACTORY_TOKEN not in caplog.text


class TestRuntimeSupervisor:
    def test_validates_config_inputs(self, sup_env) -> None:
        store, reg, repo_manager, router, repos_root = sup_env
        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(tools=[], call_handler=lambda n, a: None),
        )
        with pytest.raises(RuntimeSupervisorConfigError):
            RuntimeSupervisor(orchestrator="bad")  # type: ignore[arg-type]
        with pytest.raises(RuntimeSupervisorConfigError):
            RuntimeSupervisor(orchestrator=orch, max_concurrent_orders=0)
        with pytest.raises(RuntimeSupervisorConfigError):
            RuntimeSupervisor(orchestrator=orch, poll_interval_s=0)
        with pytest.raises(RuntimeSupervisorConfigError):
            RuntimeSupervisor(orchestrator=orch, drain_timeout_s=-1)

    def test_fifo_execution_bounded_concurrency_and_exact_once_per_order(
        self, sup_env, monkeypatch
    ) -> None:
        store, reg, repo_manager, router, repos_root = sup_env

        def _world_call(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Brief",
                        "people": [],
                        "virtual_now": "2026-12-18T16:01:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(
                    structured_content={
                        "ok": True,
                        "order_id": args["order_id"],
                        "product_id": args["release"]["product_id"],
                        "version": args["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(name)

        world_session = _FakeWorldSession(
            tools=[_make_tool("view")],
            call_handler=_world_call,
        )
        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=world_session,
        )

        # Spy on process_order_async to measure concurrency & exact FIFO start order.
        active = 0
        max_active = 0
        started_order: list[str] = []
        call_counts: dict[str, int] = {}
        orig_process = orch.process_order_async

        async def _spied_process(order_id: str, **kwargs: Any) -> dict[str, Any]:
            nonlocal active, max_active
            started_order.append(order_id)
            call_counts[order_id] = call_counts.get(order_id, 0) + 1
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.03)
                return await orig_process(order_id, **kwargs)
            finally:
                active -= 1

        monkeypatch.setattr(orch, "process_order_async", _spied_process)

        sup = RuntimeSupervisor(
            orchestrator=orch,
            max_concurrent_orders=2,
            poll_interval_s=0.05,
            drain_timeout_s=5.0,
        )
        monkeypatch.setattr(handlers, "order_queued_hook", sup.notify_order_queued)

        order_ids = [f"ord-batch-{i}" for i in range(5)]
        for oid in order_ids:
            submit_order(
                order_id=oid,
                run_id=f"run-{oid}",
                kind="new_product",
                client_name="Larkspur",
                request_text="Batch order",
                world={
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                    "app_token": FAKE_APP_TOKEN,
                },
                virtual_now="2026-12-18T16:00:00Z",
                product_id=f"prod-{oid}",
            )

        async def _run_and_stop() -> dict[str, int]:
            stop_event = asyncio.Event()

            async def _wait_complete() -> None:
                for _ in range(200):
                    if all(order_status(oid)["state"] == "live" for oid in order_ids):
                        stop_event.set()
                        return
                    await asyncio.sleep(0.02)
                stop_event.set()

            async with asyncio.TaskGroup() as tg:
                sup_task = tg.create_task(sup.run(stop_event=stop_event))
                tg.create_task(_wait_complete())
            return sup_task.result()

        stats = asyncio.run(_run_and_stop())
        assert stats["claimed"] == 5
        assert stats["completed"] == 5
        assert stats["cancelled_on_drain"] == 0
        assert max_active <= 2
        assert started_order == order_ids
        assert call_counts == {oid: 1 for oid in order_ids}
        assert all(order_status(oid)["state"] == "live" for oid in order_ids)

    def test_shutdown_stops_new_claims_and_drains_active_work(
        self, sup_env, monkeypatch
    ) -> None:
        store, reg, repo_manager, router, repos_root = sup_env
        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(tools=[], call_handler=lambda n, a: None),
        )

        entered = asyncio.Event()
        release = asyncio.Event()
        started: list[str] = []

        async def _blocking_process(order_id: str, **kwargs: Any) -> dict[str, Any]:
            started.append(order_id)
            entered.set()
            await release.wait()
            store.update(order_id, state="live", stage="Live", release="1.0.0")
            return {"status": "live"}

        monkeypatch.setattr(orch, "process_order_async", _blocking_process)

        sup = RuntimeSupervisor(
            orchestrator=orch,
            max_concurrent_orders=1,
            poll_interval_s=0.05,
            drain_timeout_s=5.0,
        )

        for oid in ("ord-drain-1", "ord-drain-2"):
            submit_order(
                order_id=oid,
                run_id=f"run-{oid}",
                kind="new_product",
                client_name="Larkspur",
                request_text="Drain check",
                world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
                virtual_now="2026-12-18T16:00:00Z",
            )

        async def _scenario() -> dict[str, int]:
            stop_event = asyncio.Event()

            async def _controller() -> None:
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                # Trigger shutdown while ord-drain-1 is still running and ord-drain-2 is queued.
                stop_event.set()
                await asyncio.sleep(0.05)
                release.set()

            async with asyncio.TaskGroup() as tg:
                sup_task = tg.create_task(sup.run(stop_event=stop_event))
                tg.create_task(_controller())
            return sup_task.result()

        stats = asyncio.run(_scenario())
        assert started == ["ord-drain-1"]
        assert stats["claimed"] == 1
        assert stats["completed"] == 1
        assert stats["cancelled_on_drain"] == 0
        # First drained cleanly to live; second remained queued cleanly without claiming after stop!
        assert order_status("ord-drain-1")["state"] == "live"
        assert order_status("ord-drain-2")["state"] == "queued"

    def test_drain_timeout_cancels_stuck_task_without_leaking_secrets(
        self, sup_env, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        store, reg, repo_manager, router, repos_root = sup_env
        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(tools=[], call_handler=lambda n, a: None),
        )

        entered = asyncio.Event()

        async def _hung_process(order_id: str, **kwargs: Any) -> dict[str, Any]:
            entered.set()
            await asyncio.sleep(10.0)
            return {"status": "live"}

        monkeypatch.setattr(orch, "process_order_async", _hung_process)

        sup = RuntimeSupervisor(
            orchestrator=orch,
            max_concurrent_orders=1,
            poll_interval_s=0.05,
            drain_timeout_s=0.05,
        )
        submit_order(
            order_id="ord-stuck-1",
            run_id="run-s1",
            kind="new_product",
            client_name="Larkspur",
            request_text="Hung order",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
            },
            virtual_now="2026-12-18T16:00:00Z",
        )

        async def _scenario() -> dict[str, int]:
            stop_event = asyncio.Event()

            async def _controller() -> None:
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                stop_event.set()

            async with asyncio.TaskGroup() as tg:
                sup_task = tg.create_task(sup.run(stop_event=stop_event))
                tg.create_task(_controller())
            return sup_task.result()

        stats = asyncio.run(_scenario())
        assert stats["claimed"] == 1
        assert stats["cancelled_on_drain"] == 1
        assert FAKE_FACTORY_TOKEN not in caplog.text
        assert FAKE_APP_TOKEN not in caplog.text

    def test_restarted_missing_credentials_fail_closed_and_preserve_building_orders(
        self, sup_env, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        store, reg, repo_manager, router, repos_root = sup_env
        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(tools=[], call_handler=lambda n, a: None),
        )

        # Simulate SQLite state surviving restart (RAM registry empty):
        # 1) Queued order without factory_token -> claimed once, failed closed (no retry loop).
        store["ord-restart-q"] = {
            "order_id": "ord-restart-q",
            "product_id": "prod-rq",
            "kind": "new_product",
            "world": {"mcp_url": FAKE_MCP_URL},
            "virtual_now": "2026-12-18T16:00:00Z",
            "state": "queued",
            "stage": "Order accepted",
        }
        # 2) Interrupted building order -> NOT reset to queued or overwritten.
        store["ord-restart-b"] = {
            "order_id": "ord-restart-b",
            "product_id": "prod-rb",
            "kind": "new_product",
            "world": {"mcp_url": FAKE_MCP_URL},
            "virtual_now": "2026-12-18T16:00:00Z",
            "state": "building",
            "stage": "implement",
        }

        sup = RuntimeSupervisor(
            orchestrator=orch,
            max_concurrent_orders=1,
            poll_interval_s=0.02,
            drain_timeout_s=2.0,
        )

        async def _scenario() -> dict[str, int]:
            stop_event = asyncio.Event()

            async def _wait_fail() -> None:
                for _ in range(100):
                    if order_status("ord-restart-q")["state"] == "failed":
                        await asyncio.sleep(0.05)  # Prove no infinite claim loop occurs.
                        stop_event.set()
                        return
                    await asyncio.sleep(0.01)
                stop_event.set()

            async with asyncio.TaskGroup() as tg:
                sup_task = tg.create_task(sup.run(stop_event=stop_event))
                tg.create_task(_wait_fail())
            return sup_task.result()

        stats = asyncio.run(_scenario())
        assert stats["claimed"] == 1
        q_status = order_status("ord-restart-q")
        assert q_status["state"] == "failed"
        assert "factory_token" in q_status["note"]
        assert "RAM-only" in q_status["note"]

        # Interrupted building order untouched!
        assert store["ord-restart-b"]["state"] == "building"
        assert store["ord-restart-b"]["stage"] == "implement"

    def test_relay_worker_to_supervisor_end_to_end_via_main(
        self, sup_env, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        store, reg, repo_manager, router, repos_root = sup_env

        def _world_call(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "End to end brief",
                        "people": [],
                        "virtual_now": "2026-12-18T16:01:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(
                    structured_content={
                        "ok": True,
                        "order_id": args["order_id"],
                        "product_id": args["release"]["product_id"],
                        "version": args["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(name)

        orch = _build_orchestrator(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(
                tools=[_make_tool("view")],
                call_handler=_world_call,
            ),
        )

        # Fake Relay session sending 1 submit_order call, then exiting after 1 iteration.
        inbox_items: list[dict[str, Any] | None] = [
            {
                "message_id": "msg-sub-1",
                "run_id": "run-r1",
                "kind": "call",
                "tool": "submit_order",
                "args": {
                    "order_id": "ord-e2e-sup-1",
                    "run_id": "run-r1",
                    "kind": "new_product",
                    "client_name": "Larkspur Pantry",
                    "request_text": "Automate pantry",
                    "world": {
                        "mcp_url": FAKE_MCP_URL,
                        "factory_token": FAKE_FACTORY_TOKEN,
                        "app_token": FAKE_APP_TOKEN,
                        "webhook_secret": FAKE_WEBHOOK_SECRET,
                    },
                    "virtual_now": "2026-12-18T16:00:00Z",
                    "product_id": "prod-e2e-sup-1",
                },
            }
        ]
        replies: list[dict[str, Any]] = []

        class _FakeRelaySession:
            async def call_tool(self, name: str, arguments: dict[str, Any] | None = None):
                if name == "endpoint_inbox_next":
                    item = inbox_items.pop(0) if inbox_items else None
                    return _make_call_result(structured_content={"item": item})
                if name == "endpoint_inbox_ack":
                    return _make_call_result(structured_content={"acked": True})
                if name == "endpoint_reply":
                    replies.append(dict(arguments or {}))
                    return _make_call_result(structured_content={"status": "accepted"})
                raise AssertionError(f"Unexpected relay tool {name}")

        @asynccontextmanager
        async def _relay_session_factory(url: str, relay_key: str):
            yield _FakeRelaySession()

        exit_code = app_main(
            env={"SIMHOURS_RELAY_URL": FAKE_RELAY_URL, "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY},
            load_dotenv_file=False,
            store=store,
            max_iterations=1,
            session_factory=_relay_session_factory,
            orchestrator=orch,
            poll_interval_s=0.02,
            drain_timeout_s=5.0,
        )

        assert exit_code == 0
        # Hook restored cleanly after main() exits.
        assert handlers.order_queued_hook is None

        # Relay submit_order reply succeeded immediately.
        assert len(replies) == 1
        assert replies[0]["output"]["accepted"] is True

        # Supervised orchestrator drove the queued order all the way to live!
        status = order_status("ord-e2e-sup-1")
        assert status["state"] == "live"
        assert status["release"] == "1.0.0"

        # Credentials redacted & separated cleanly.
        assert reg.get_factory_token("ord-e2e-sup-1") is None
        assert reg.get_app_token("ord-e2e-sup-1") == FAKE_APP_TOKEN
        assert reg.get_webhook_secret("ord-e2e-sup-1") == FAKE_WEBHOOK_SECRET
        for secret in (FAKE_RELAY_KEY, FAKE_FACTORY_TOKEN, FAKE_APP_TOKEN, FAKE_WEBHOOK_SECRET, FAKE_MODEL_KEY):
            assert secret not in caplog.text
