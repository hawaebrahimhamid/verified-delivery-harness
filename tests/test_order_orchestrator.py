from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import threading
import time
from typing import Any

import httpx
import mcp.types as mcp_types
import pytest

from app.handlers import order_status, submit_order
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
from app.services.order_orchestrator import (
    OrderOrchestrator,
    OrderOrchestratorConfigError,
    OrderOrchestratorConflictError,
)
from app.services.repo_manager import RepositoryManager
from app.services.runtime_state import BudgetTracker, runtime_state
from app.services.world_discovery import WorldDiscoveryBridge
from app.services.world_mcp import ROLE_APP, ROLE_FACTORY, WorldMcpClient


FAKE_MCP_URL = "https://simhours.example.test/api/mcp/world"
FAKE_FACTORY_TOKEN = "swfactory.v1.secret-orch-factory-111"
FAKE_APP_TOKEN = "swapp.v1.secret-orch-app-222"
FAKE_WEBHOOK_SECRET = "whsec_c2VjcmV0LW9yY2gtd2ViaG9vay0zMzM="
FAKE_MODEL_KEY = "sk-orch-model-secret-44445555"
VALID_DIGEST = f"sha256:{'a1b2c3d4' * 8}"
EVAL_COMMIT = "a1b2c3d4"


def _routing_config() -> dict[str, Any]:
    return {
        "harnesses": {"h1": {"available": True, "models": ["m1"]}},
        "models": {"m1": {"available": True}},
        "stage_routes": {},
        "default_route": {"harness": "h1", "model": "m1"},
    }


def _make_tool(name: str, input_schema: dict[str, Any] | None = None) -> mcp_types.Tool:
    return mcp_types.Tool(
        name=name,
        description="Mock MCP tool",
        inputSchema=input_schema
        if input_schema is not None
        else {"type": "object", "properties": {}, "additionalProperties": False},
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
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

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
        self.calls.append((name, arguments))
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
        headers = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        return HttpRequestSpec(
            method="POST",
            url=base_url.rstrip("/") + "/synth",
            headers=headers,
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


def _valid_mold_draft(*, status: str = "ready_for_build", questions=()) -> dict[str, Any]:
    return {
        "purpose": "Automate Larkspur Pantry workflows",
        "scope_in": [{"item": "Tickets & reports", "provenance": "user_provided"}],
        "scope_out": [{"item": "Payroll", "provenance": "inferred_default"}],
        "capabilities": [
            {
                "id": "cap-1",
                "name": "Support Automation",
                "description": "Handle intake and reporting.",
                "provenance": "user_provided",
            }
        ],
        "workflows": [
            {
                "name": "Main",
                "trigger": "deliver",
                "steps": ["validate", "execute"],
                "provenance": "user_provided",
            }
        ],
        "business_rules": [
            {
                "rule_id": "br-1",
                "description": "Refunds require approval above threshold.",
                "provenance": "user_provided",
                "confirmed": True,
            }
        ],
        "constraints": [
            {
                "description": "Use virtual_now strictly.",
                "provenance": "inferred_default",
            }
        ],
        "services": [
            {"service_name": "orders_get", "role": "Order lookup", "required": False}
        ],
        "decisions": [
            {
                "decision_id": "dec-1",
                "topic": "Format",
                "choice": "JSON",
                "provenance": "inferred_default",
                "reason": "Structured reporting.",
            }
        ],
        "success_measures": [
            {"measure": "All checks pass", "provenance": "user_provided"}
        ],
        "acceptance_criteria": [
            {
                "criterion_id": "ac-1",
                "description": "Deterministic behavior.",
                "provenance": "user_provided",
            }
        ],
        "unresolved_questions": list(questions),
        "completeness_status": status,
    }


def _default_stage_executor(stage_request: dict[str, Any]) -> dict[str, Any]:
    return {
        "outcome": "passed",
        "tokens": 100,
        "cost": 0.02,
        "commit": EVAL_COMMIT if stage_request["stage"] == "evaluate" else None,
        "summary": f"Completed {stage_request['stage']}",
    }


def _default_test_runner(ctx: dict[str, Any]) -> dict[str, Any]:
    return {"passed": True, "summary": "All offline tests passed"}


def _default_deployer(ctx: dict[str, Any]) -> dict[str, Any]:
    pid = ctx["product_id"]
    return {
        "product_id": pid,
        "version": "1.0.0",
        "repo_url": f"https://git.example.com/org/{pid}",
        "commit_sha": EVAL_COMMIT,
        "image_digest": VALID_DIGEST,
        "endpoints": {"api": f"https://{pid}.example.com/api"},
        "notes": "Offline mocked deployment",
    }


class _SpyBridge(WorldDiscoveryBridge):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.close_calls = 0

    def close(self, *, timeout: float = 5.0) -> None:
        self.close_calls += 1
        super().close(timeout=timeout)


@pytest.fixture
def orch_env(tmp_path, monkeypatch):
    runtime_state.clear()
    db_path = tmp_path / "orchestrator.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir()
    repo_manager = RepositoryManager(store, repos_root, harness_root)
    router = ModelRouter(_routing_config())
    yield store, runtime_state, repo_manager, router, repos_root
    runtime_state.clear()


def _make_orchestrator_factory(
    *,
    store: OrderStore,
    reg,
    repo_manager: RepositoryManager,
    router: ModelRouter,
    repos_root,
    world_session: _FakeWorldSession,
    model_handler,
    stage_executor=_default_stage_executor,
    test_runner=_default_test_runner,
    deployer=_default_deployer,
    spied_bridges: list[_SpyBridge] | None = None,
) -> OrderOrchestrator:
    def _bridge_factory(order_id: str) -> WorldDiscoveryBridge:
        order = store.get(order_id)
        mcp_url = order["world"]["mcp_url"]
        ftok = reg.get_factory_token(order_id)
        atok = reg.get_app_token(order_id)
        if ftok is None:
            raise AssertionError("factory_token missing in bridge factory")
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
        bridge = _SpyBridge(f_client, app_client=a_client)
        if spied_bridges is not None:
            spied_bridges.append(bridge)
        return bridge

    def _synth_factory(bridge: WorldDiscoveryBridge) -> MoldSynthesizer:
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
            http_client_factory=_mock_http_factory(model_handler),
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


class TestOrderOrchestratorSuccessAndLifecycle:
    def test_end_to_end_offline_orchestration_and_idempotency(self, orch_env) -> None:
        store, reg, repo_manager, router, repos_root = orch_env
        spied_bridges: list[_SpyBridge] = []

        # Existing submit_order behavior stays compatible and non-blocking.
        accepted = submit_order(
            order_id="ord-orch-1",
            run_id="run-1",
            kind="new_product",
            client_name="Larkspur Pantry",
            request_text="Automate pantry support.",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
                "webhook_secret": FAKE_WEBHOOK_SECRET,
            },
            virtual_now="2026-12-18T15:00:00Z",
            product_id="prod-orch-1",
        )
        assert accepted["accepted"] is True
        assert order_status("ord-orch-1")["state"] == "queued"

        def _world_call(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Larkspur brief",
                        "people": [{"id": "ops-1", "name": "Lee", "role": "Ops"}],
                        "virtual_now": "2026-12-18T15:01:00Z",
                    }
                )
            if name == "ask_person":
                return _make_call_result(text="Confirm packing at 06:00 UTC.")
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
            raise AssertionError(f"Unexpected tool {name}")

        world_session = _FakeWorldSession(
            tools=[
                _make_tool("view"),
                _make_tool(
                    "ask_person",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "persona_id": {"type": "string"},
                            "question": {"type": "string"},
                        },
                        "required": ["persona_id", "question"],
                    },
                ),
            ],
            call_handler=_world_call,
        )

        round_num = 0

        def _model_handler(req: httpx.Request) -> httpx.Response:
            nonlocal round_num
            round_num += 1
            if round_num == 1:
                content = {
                    "action": "ask_questions",
                    "questions": [
                        {"persona_id": "ops-1", "question": "When is packing?"}
                    ],
                }
            else:
                content = {
                    "action": "finalize_mold",
                    "mold": _valid_mold_draft(status="ready_for_build"),
                }
            return httpx.Response(
                200,
                json={
                    "model": "synth-model",
                    "content": json.dumps(content),
                    "input_tokens": 30,
                    "output_tokens": 20,
                    "total_tokens": 50,
                    "cost_usd": 0.01,
                },
            )

        orch = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=world_session,
            model_handler=_model_handler,
            spied_bridges=spied_bridges,
        )

        out = orch.process_order("ord-orch-1", virtual_now="2026-12-18T15:10:00Z")
        assert out["status"] == "live"
        assert out["version"] == "1.0.0"
        assert out["idempotent"] is False
        assert order_status("ord-orch-1")["state"] == "live"
        assert order_status("ord-orch-1")["release"] == "1.0.0"

        # Lifecycle transitions: factory_token cleared, app_token + webhook_secret preserved.
        assert reg.get_factory_token("ord-orch-1") is None
        assert reg.get_app_token("ord-orch-1") == FAKE_APP_TOKEN
        assert reg.get_webhook_secret("ord-orch-1") == FAKE_WEBHOOK_SECRET

        # Owned discovery bridge closed cleanly.
        assert len(spied_bridges) == 1
        assert spied_bridges[0].close_calls >= 1
        assert spied_bridges[0]._bridge.is_closed is True

        # No secrets leaked into SQLite order record.
        raw_order_json = json.dumps(store.get("ord-orch-1"))
        assert FAKE_FACTORY_TOKEN not in raw_order_json
        assert FAKE_APP_TOKEN not in raw_order_json
        assert FAKE_WEBHOOK_SECRET not in raw_order_json
        assert FAKE_MODEL_KEY not in raw_order_json

        # Repeated sequential invocation returns idempotent live result without re-running.
        replay = orch.process_order("ord-orch-1")
        assert replay["status"] == "live"
        assert replay["idempotent"] is True
        assert round_num == 2


class TestOrderOrchestratorFailureAndSafety:
    def test_missing_dependencies_and_credentials_fail_closed(self, orch_env) -> None:
        store, reg, repo_manager, router, repos_root = orch_env

        # Missing stage_executor / test_runner / deployer -> fail closed, no false success.
        submit_order(
            order_id="ord-nodeps",
            run_id="run-nd",
            kind="new_product",
            client_name="Larkspur",
            request_text="Check missing deps",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )
        incomplete_orch = OrderOrchestrator(
            store=store,
            registry=reg,
            repo_manager=repo_manager,
            router=router,
            stage_executor=_default_stage_executor,
            synthesizer_factory=lambda b: MoldSynthesizer(
                store=store,
                view_dispatcher=b.view,
                ask_person_dispatcher=b.ask_person,
                provider="p",
                model="m1",
                providers={"p": ProviderRegistration(adapter=_make_mock_adapter(), base_url="https://gw.example.com")},
            ),
            # test_runner and deployer intentionally omitted!
        )
        with pytest.raises(OrderOrchestratorConfigError, match="test_runner"):
            incomplete_orch.process_order("ord-nodeps")
        assert order_status("ord-nodeps")["state"] == "queued"

        # Missing factory_token -> fail closed.
        submit_order(
            order_id="ord-notok",
            run_id="run-nt",
            kind="new_product",
            client_name="Larkspur",
            request_text="Missing factory token",
            world={"mcp_url": FAKE_MCP_URL, "app_token": FAKE_APP_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )
        valid_session = _FakeWorldSession(tools=[], call_handler=lambda n, a: None)
        orch = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=valid_session,
            model_handler=lambda r: httpx.Response(200, json={}),
        )
        with pytest.raises(OrderOrchestratorConfigError, match="factory_token"):
            orch.process_order("ord-notok")

        # Missing mcp_url -> fail closed.
        submit_order(
            order_id="ord-nourl",
            run_id="run-nu",
            kind="new_product",
            client_name="Larkspur",
            request_text="Missing URL",
            world={"factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )
        with pytest.raises(OrderOrchestratorConfigError, match="mcp_url"):
            orch.process_order("ord-nourl")

    def test_discovery_failure_and_secret_redaction_and_cleanup(
        self, orch_env, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        store, reg, repo_manager, router, repos_root = orch_env
        spied_bridges: list[_SpyBridge] = []

        submit_order(
            order_id="ord-disc-fail",
            run_id="run-df",
            kind="new_product",
            client_name="Larkspur",
            request_text="Discovery error",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
            },
            virtual_now="2026-12-18T15:00:00Z",
        )

        failing_session = _FakeWorldSession(
            tools=[_make_tool("view")],
            call_handler=lambda n, a: _make_call_result(
                text=f"World unreachable with {FAKE_FACTORY_TOKEN} and {FAKE_APP_TOKEN}",
                is_error=True,
            ),
        )
        orch = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=failing_session,
            model_handler=lambda r: httpx.Response(200, json={}),
            spied_bridges=spied_bridges,
        )

        res = orch.process_order("ord-disc-fail")
        assert res["status"] == "failed"
        assert res["phase"] == "discovery"
        assert order_status("ord-disc-fail")["state"] == "failed"
        assert reg.get_factory_token("ord-disc-fail") is None
        assert reg.get_app_token("ord-disc-fail") is None

        # Secret scrubbed everywhere and bridge closed cleanly.
        assert FAKE_FACTORY_TOKEN not in res["note"]
        assert FAKE_APP_TOKEN not in res["note"]
        assert FAKE_FACTORY_TOKEN not in caplog.text
        assert FAKE_APP_TOKEN not in caplog.text
        assert len(spied_bridges) == 1
        assert spied_bridges[0]._bridge.is_closed is True

        # Re-running already failed order rejects safely.
        with pytest.raises(OrderOrchestratorConflictError, match="failed"):
            orch.process_order("ord-disc-fail")

    def test_build_and_release_failures_do_not_report_live(self, orch_env) -> None:
        store, reg, repo_manager, router, repos_root = orch_env

        def _make_session():
            return _FakeWorldSession(
                tools=[_make_tool("view")],
                call_handler=lambda n, a: _make_call_result(
                    structured_content={
                        "brief": "Brief",
                        "people": [],
                        "virtual_now": "2026-12-18T15:01:00Z",
                    }
                ),
            )

        def _ready_model(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "synth-model",
                    "content": json.dumps(
                        {"action": "finalize_mold", "mold": _valid_mold_draft()}
                    ),
                    "input_tokens": 10,
                    "output_tokens": 10,
                    "total_tokens": 20,
                    "cost_usd": 0.01,
                },
            )

        # 1. Build stage failure marks order failed and cleans up tokens.
        submit_order(
            order_id="ord-build-fail",
            run_id="run-bf",
            kind="new_product",
            client_name="Larkspur",
            request_text="Build fails",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )
        orch_bf = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_make_session(),
            model_handler=_ready_model,
            stage_executor=lambda req: {
                "outcome": "failed",
                "tokens": 50,
                "cost": 0.01,
                "summary": f"Syntax error leaked {FAKE_FACTORY_TOKEN}",
            },
        )
        bf_res = orch_bf.process_order("ord-build-fail")
        assert bf_res["status"] == "failed"
        assert bf_res["phase"] == "build"
        assert FAKE_FACTORY_TOKEN not in bf_res["note"]
        assert order_status("ord-build-fail")["state"] == "failed"
        assert reg.get_factory_token("ord-build-fail") is None

        # 2. Verification failure inside ReleaseManager marks order failed cleanly.
        submit_order(
            order_id="ord-rel-fail",
            run_id="run-rf",
            kind="new_product",
            client_name="Larkspur",
            request_text="Release verification fails",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )
        orch_rf = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_make_session(),
            model_handler=_ready_model,
            test_runner=lambda ctx: {"passed": False, "summary": "Smoke test failed"},
        )
        rf_res = orch_rf.process_order("ord-rel-fail")
        assert rf_res["status"] == "failed"
        assert rf_res["phase"] == "verification"
        assert order_status("ord-rel-fail")["state"] == "failed"
        assert reg.get_factory_token("ord-rel-fail") is None

        # 3. Uncertain factory mark_build_complete leaves status uncertain (never live).
        submit_order(
            order_id="ord-rel-unc",
            run_id="run-ru",
            kind="new_product",
            client_name="Larkspur",
            request_text="Uncertain factory response",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
            },
            virtual_now="2026-12-18T15:00:00Z",
        )

        def _uncertain_world(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Brief",
                        "people": [],
                        "virtual_now": "2026-12-18T15:01:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(text="504 gateway timeout", is_error=True)
            raise AssertionError(name)

        orch_ru = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=_FakeWorldSession(
                tools=[_make_tool("view")],
                call_handler=_uncertain_world,
            ),
            model_handler=_ready_model,
        )
        ru_res = orch_ru.process_order("ord-rel-unc")
        assert ru_res["status"] == "uncertain"
        assert order_status("ord-rel-unc")["state"] != "live"

    def test_concurrent_duplicate_processing_is_rejected(self, orch_env) -> None:
        store, reg, repo_manager, router, repos_root = orch_env
        submit_order(
            order_id="ord-conc-1",
            run_id="run-c1",
            kind="new_product",
            client_name="Larkspur",
            request_text="Concurrent test",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T15:00:00Z",
        )

        entered_event = threading.Event()
        release_event = threading.Event()

        def _slow_world(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            if name == "view":
                entered_event.set()
                assert release_event.wait(timeout=5.0)
                return _make_call_result(
                    structured_content={
                        "brief": "Brief",
                        "people": [],
                        "virtual_now": "2026-12-18T15:01:00Z",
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
            call_handler=_slow_world,
        )

        def _ready_model(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "synth-model",
                    "content": json.dumps(
                        {"action": "finalize_mold", "mold": _valid_mold_draft()}
                    ),
                    "input_tokens": 10,
                    "output_tokens": 10,
                    "total_tokens": 20,
                    "cost_usd": 0.01,
                },
            )

        orch = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=world_session,
            model_handler=_ready_model,
        )

        outcomes: list[Any] = []
        errors: list[BaseException] = []

        def _first() -> None:
            try:
                outcomes.append(orch.process_order("ord-conc-1"))
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_first)
        t1.start()
        assert entered_event.wait(timeout=5.0)

        with pytest.raises(OrderOrchestratorConflictError, match="already being orchestrated"):
            orch.process_order("ord-conc-1")

        release_event.set()
        t1.join(timeout=10.0)
        assert not t1.is_alive()
        assert errors == []
        assert len(outcomes) == 1
        assert outcomes[0]["status"] == "live"


class TestOrderOrchestratorChangeOrderLifecycle:
    def test_change_order_orchestration_calls_report_change_live_and_promotes_v2(
        self, orch_env
    ) -> None:
        from app.policies.product_mold import create_product_mold

        store, reg, repo_manager, router, repos_root = orch_env

        # Seed initial live v1.0.0 product & mold v1.
        submit_order(
            order_id="ord-v1",
            run_id="run-v1",
            kind="new_product",
            client_name="Larkspur Pantry",
            request_text="Initial pantry app.",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T14:00:00Z",
            product_id="prod-chg-orch",
        )
        repo_manager.register_product_repo(
            "prod-chg-orch",
            repos_root / "prod-chg-orch",
        )
        store.save_product_mold(
            create_product_mold(
                product_id="prod-chg-orch",
                order_id="ord-v1",
                purpose="Initial pantry",
                virtual_now="2026-12-18T14:00:00Z",
                completeness_status="ready_for_build",
            )
        )
        store.set_live_release(
            "prod-chg-orch",
            {
                "product_id": "prod-chg-orch",
                "order_id": "ord-v1",
                "version": "1.0.0",
                "mold_version": 1,
                "commit_sha": "1111aaaa",
                "image_digest": VALID_DIGEST,
                "endpoints": {"api": "https://pantry.example.test/v1"},
            },
        )
        store.update("ord-v1", state="live", stage="Live", release="1.0.0")

        # Submit change order targeting prod-chg-orch.
        chg_factory_tok = "swfactory.v1.secret-change-factory-999"
        chg_app_tok = "swapp.v1.secret-change-app-888"
        submit_order(
            order_id="ord-v2-chg",
            run_id="run-v2",
            kind="change",
            client_name="Larkspur Pantry",
            request_text="Add packing report webhook rule.",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": chg_factory_tok,
                "app_token": chg_app_tok,
            },
            virtual_now="2026-12-18T16:00:00Z",
            product_id="prod-chg-orch",
        )

        called_factory_ops: list[tuple[str, Any]] = []

        def _change_world_call(
            name: str, args: dict[str, Any] | None
        ) -> mcp_types.CallToolResult:
            called_factory_ops.append((name, args))
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Change order brief",
                        "people": [],
                        "virtual_now": "2026-12-18T16:01:00Z",
                    }
                )
            if name == "report_change_live":
                return _make_call_result(
                    structured_content={
                        "order_id": args["order_id"],
                        "version": args["version"],
                        "seq": 2,
                    }
                )
            raise AssertionError(f"Unexpected factory tool {name}")

        def _change_model(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "synth-model",
                    "content": json.dumps(
                        {
                            "action": "finalize_mold",
                            "mold": _valid_mold_draft(status="ready_for_build"),
                        }
                    ),
                    "input_tokens": 20,
                    "output_tokens": 15,
                    "total_tokens": 35,
                    "cost_usd": 0.01,
                },
            )

        def _change_deployer(ctx: dict[str, Any]) -> dict[str, Any]:
            assert ctx["kind"] == "change"
            assert ctx["parent_live_release"]["version"] == "1.0.0"
            return {
                "product_id": "prod-chg-orch",
                "version": "2.0.0",
                "repo_url": "https://git.example.com/org/prod-chg-orch",
                "commit_sha": EVAL_COMMIT,
                "image_digest": VALID_DIGEST,
                "endpoints": {"api": "https://pantry.example.test/v2"},
            }

        world_session = _FakeWorldSession(
            tools=[_make_tool("view")],
            call_handler=_change_world_call,
        )
        orch = _make_orchestrator_factory(
            store=store,
            reg=reg,
            repo_manager=repo_manager,
            router=router,
            repos_root=repos_root,
            world_session=world_session,
            model_handler=_change_model,
            deployer=_change_deployer,
        )

        out = orch.process_order("ord-v2-chg", virtual_now="2026-12-18T16:10:00Z")
        assert out["status"] == "live"
        assert out["version"] == "2.0.0"
        assert [op for op, _ in called_factory_ops] == ["view", "report_change_live"]
        assert store.get_live_release("prod-chg-orch")["version"] == "2.0.0"
        assert order_status("ord-v2-chg")["state"] == "live"
        assert order_status("ord-v2-chg")["release"] == "2.0.0"
        assert reg.get_factory_token("ord-v2-chg") is None
        assert reg.get_app_token("ord-v2-chg") == chg_app_tok


def test_orchestrator_persists_full_discovered_app_tool_catalog_without_secrets(
    orch_env,
):
    import sqlite3

    store, reg, repo_manager, router, repos_root = orch_env
    ftok = "swfactory.v1.cat-secret-factory"
    atok = "swapp.v1.cat-secret-app"
    whsec = "whsec_Y2F0YWxvZy1zZWNyZXQtdmFsdWUtMTIzNDU2Nzg5MA=="

    submit_order(
        order_id="ord-cat-1",
        run_id="run-cat",
        kind="new_product",
        client_name="Larkspur Pantry",
        request_text="Build Larkspur workflow",
        world={
            "mcp_url": "https://sim.example.test/mcp",
            "factory_token": ftok,
            "app_token": atok,
            "webhook_secret": whsec,
        },
        virtual_now="2026-12-19T09:10:00Z",
        product_id="prod-cat-1",
    )

    nested_input_schema = {
        "type": "object",
        "properties": {
            "ticket_id": {"type": "string"},
            "filters": {
                "type": "object",
                "properties": {"include_closed": {"type": "boolean"}},
            },
        },
        "required": ["ticket_id"],
        "additionalProperties": False,
    }
    expected_app_tool = mcp_types.Tool(
        name="helpdesk_get_ticket",
        description="Read ticket details safely.",
        inputSchema=nested_input_schema,
    )

    class _PagedAppSession:
        async def initialize(self):
            return None

        async def list_tools(self, *, params=None):
            if params is None:
                return mcp_types.ListToolsResult(
                    tools=[expected_app_tool],
                    nextCursor="page-2",
                )
            return mcp_types.ListToolsResult(
                tools=[
                    mcp_types.Tool(
                        name="orders_get",
                        description="Lookup order.",
                        inputSchema={"type": "object", "properties": {"order_id": {"type": "string"}}},
                    )
                ],
                nextCursor=None,
            )

    factory_tools_session = _FakeWorldSession(
        tools=[_make_tool("view"), _make_tool("mark_build_complete")],
        call_handler=lambda n, a: _make_call_result(
            structured_content=(
                {"brief": "Larkspur Pantry", "people": [], "virtual_now": "2026-12-19T09:10:00Z"}
                if n == "view"
                else {
                    "order_id": a["order_id"],
                    "product_id": a["release"]["product_id"],
                    "version": a["release"]["version"],
                    "seq": 1,
                    "repeat": False,
                }
            )
        ),
    )

    app_client = WorldMcpClient(
        "https://sim.example.test/mcp",
        atok,
        ROLE_APP,
        session_factory=_session_factory_for(_PagedAppSession()),
    )
    factory_client = WorldMcpClient(
        "https://sim.example.test/mcp",
        ftok,
        ROLE_FACTORY,
        session_factory=_session_factory_for(factory_tools_session),
    )

    def _model_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        if "<UNTRUSTED_STAGE_DATA_JSON>" in user_msg:
            content = json.dumps({"outcome": "passed", "summary": "ok"})
        else:
            content = json.dumps({"action": "finalize_mold", "mold": _valid_mold_draft()})
        return httpx.Response(
            200,
            json={
                "model": "m-1",
                "content": content,
                "input_tokens": 10,
                "output_tokens": 10,
                "total_tokens": 20,
                "cost_usd": 0.01,
            },
        )

    def _synth_factory(bridge: WorldDiscoveryBridge) -> MoldSynthesizer:
        return MoldSynthesizer(
            store=store,
            view_dispatcher=bridge.view,
            ask_person_dispatcher=bridge.ask_person,
            services_provider=bridge.discovered_services,
            provider="p",
            model="m-1",
            providers={"p": ProviderRegistration(adapter=_make_mock_adapter(), base_url="https://gw.example.com")},
            http_client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(_model_handler)
            ),
        )

    orch = OrderOrchestrator(
        store=store,
        registry=reg,
        repo_manager=repo_manager,
        router=router,
        stage_executor=_default_stage_executor,
        synthesizer_factory=_synth_factory,
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {
            "product_id": ctx["product_id"],
            "version": "1.0.0",
            "repo_url": "https://git.example.com/org/prod-cat-1",
            "commit_sha": EVAL_COMMIT,
            "image_digest": VALID_DIGEST,
        },
        discovery_bridge_factory=lambda oid: WorldDiscoveryBridge(factory_client, app_client=app_client),
        halden_client_factory=lambda u, t: HaldenTrailClient(u, t, session_factory=_session_factory_for(factory_tools_session)),
        repo_path_resolver=lambda order: repos_root / order["product_id"],
    )

    out = orch.process_order("ord-cat-1", virtual_now="2026-12-19T09:10:00Z")
    assert out["status"] == "live"

    saved_catalog = store.get_discovered_tool_catalog("ord-cat-1")
    assert saved_catalog is not None
    assert saved_catalog["role"] == "app"
    assert [t["name"] for t in saved_catalog["tools"]] == [
        "helpdesk_get_ticket",
        "orders_get",
    ]
    assert saved_catalog["tools"][0]["input_schema"] == nested_input_schema

    conn = sqlite3.connect(store.db_path)
    try:
        rows = conn.execute("SELECT tools_json FROM discovered_tool_catalogs").fetchall()
    finally:
        conn.close()
    raw_dump = json.dumps(rows)
    for secret in (ftok, atok, whsec):
        assert secret not in raw_dump


def test_orchestrator_persists_both_catalogs_on_incomplete_mold_and_preserves_creds_on_transient_failure(
    orch_env,
):
    import httpx2
    from app.services.mold_synthesizer import services_provider_for_bridge

    store, reg, repo_manager, router, repos_root = orch_env

    # 1. Incomplete mold still persists BOTH factory and app tool catalogs.
    submit_order(
        order_id="ord-inc-cat",
        run_id="run-inc",
        kind="new_product",
        client_name="Larkspur",
        request_text="Needs stakeholder answer",
        world={
            "mcp_url": FAKE_MCP_URL,
            "factory_token": "ftok-inc-1",
            "app_token": "atok-inc-1",
            "webhook_secret": "whsec_dGVzdA==",
        },
        virtual_now="2026-12-19T11:00:00Z",
        product_id="prod-inc-cat",
    )

    session_both = _FakeWorldSession(
        tools=[_make_tool("view"), _make_tool("ask_person")],
        call_handler=lambda n, a: _make_call_result(
            structured_content={"brief": "Unsure", "people": [{"id": "ops", "name": "Ops"}], "virtual_now": "2026-12-19T11:00:00Z"}
        ),
    )
    app_session = _FakeWorldSession(
        tools=[_make_tool("domain_ticket_list")],
        call_handler=lambda n, a: _make_call_result(structured_content={}),
    )
    factory_client = WorldMcpClient(
        FAKE_MCP_URL, "ftok-inc-1", ROLE_FACTORY, session_factory=_session_factory_for(session_both)
    )
    app_client = WorldMcpClient(
        FAKE_MCP_URL, "atok-inc-1", ROLE_APP, session_factory=_session_factory_for(app_session)
    )

    def _incomplete_model(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "model-1",
                "content": json.dumps(
                    {
                        "action": "finalize_mold",
                        "mold": {
                            "purpose": "Incomplete test",
                            "completeness_status": "incomplete",
                            "unresolved_questions": [
                                {
                                    "question_id": "q-1",
                                    "question": "Missing rule",
                                    "blocking": True,
                                    "status": "open",
                                    "raised_at_virtual": "2026-12-19T11:00:00Z",
                                }
                            ],
                        },
                    }
                ),
                "input_tokens": 10,
                "output_tokens": 10,
                "total_tokens": 20,
                "cost_usd": 0.001,
            },
        )

    orch_inc = OrderOrchestrator(
        store=store,
        registry=reg,
        repo_manager=repo_manager,
        router=router,
        stage_executor=lambda r: {"outcome": "passed", "tokens": 1, "cost": 0.0},
        synthesizer_factory=lambda b: MoldSynthesizer(
            store=store,
            view_dispatcher=b.view,
            ask_person_dispatcher=b.ask_person,
            services_provider=services_provider_for_bridge(b),
            provider="mock",
            model="model-1",
            providers={"mock": ProviderRegistration(adapter=_make_mock_adapter(), base_url="https://mock.test")},
            http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_incomplete_model)),
        ),
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {"product_id": ctx["product_id"], "version": "1.0.0"},
        discovery_bridge_factory=lambda oid: WorldDiscoveryBridge(factory_client, app_client=app_client),
        halden_client_factory=lambda u, t: HaldenTrailClient(u, t, session_factory=_session_factory_for(session_both)),
        repo_path_resolver=lambda o: repos_root / o["product_id"],
    )

    out_inc = orch_inc.process_order("ord-inc-cat")
    assert out_inc["status"] == "failed"
    persisted_mold = store.get_product_mold_by_order("ord-inc-cat")
    assert persisted_mold is not None and persisted_mold["completeness_status"] == "incomplete"
    app_cat = store.get_discovered_tool_catalog("ord-inc-cat", role="app")
    fac_cat = store.get_discovered_tool_catalog("ord-inc-cat", role="factory")
    assert app_cat is not None and [t["name"] for t in app_cat["tools"]] == ["domain_ticket_list"]
    assert fac_cat is not None and [t["name"] for t in fac_cat["tools"]] == ["view", "ask_person"]

    # 2. Retryable transient discovery failure does NOT purge runtime_state credentials and leaves order queued.
    submit_order(
        order_id="ord-transient-1",
        run_id="run-tr",
        kind="new_product",
        client_name="Larkspur",
        request_text="Retryable outage",
        world={
            "mcp_url": FAKE_MCP_URL,
            "factory_token": "ftok-tr-1",
            "app_token": "atok-tr-1",
            "webhook_secret": "whsec_dGVzdA==",
        },
        virtual_now="2026-12-19T11:05:00Z",
        product_id="prod-tr-1",
    )

    @asynccontextmanager
    async def _always_503_sf(_url: str, _tok: str):
        req = httpx2.Request("POST", FAKE_MCP_URL)
        resp = httpx2.Response(503, request=req)
        raise httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)
        yield  # pragma: no cover

    tr_factory_client = WorldMcpClient(
        FAKE_MCP_URL,
        "ftok-tr-1",
        ROLE_FACTORY,
        session_factory=_always_503_sf,
        max_transient_retries=0,
    )
    orch_tr = OrderOrchestrator(
        store=store,
        registry=reg,
        repo_manager=repo_manager,
        router=router,
        stage_executor=lambda r: {"outcome": "passed", "tokens": 1, "cost": 0.0},
        synthesizer_factory=lambda b: MoldSynthesizer(
            store=store,
            view_dispatcher=b.view,
            ask_person_dispatcher=b.ask_person,
            provider="mock",
            model="model-1",
            providers={"mock": ProviderRegistration(adapter=_make_mock_adapter(), base_url="https://mock.test")},
            http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(_incomplete_model)),
        ),
        test_runner=lambda ctx: {"passed": True},
        deployer=lambda ctx: {"product_id": ctx["product_id"], "version": "1.0.0"},
        discovery_bridge_factory=lambda oid: WorldDiscoveryBridge(tr_factory_client),
        halden_client_factory=lambda u, t: HaldenTrailClient(u, t, session_factory=_session_factory_for(session_both)),
        repo_path_resolver=lambda o: repos_root / o["product_id"],
    )

    out_tr = orch_tr.process_order("ord-transient-1")
    assert out_tr["status"] == "retryable"
    assert order_status("ord-transient-1")["state"] == "queued"
    assert reg.get_factory_token("ord-transient-1") == "ftok-tr-1"
    assert reg.get_app_token("ord-transient-1") == "atok-tr-1"
    assert reg.get_webhook_secret("ord-transient-1") == "whsec_dGVzdA=="
