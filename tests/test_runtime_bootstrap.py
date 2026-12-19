from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from typing import Any

import httpx
import mcp.types as types
import pytest

from app import handlers as app_handlers
from app.config import RuntimeConfig, RuntimeConfigError, load_runtime_config
from app.handlers import order_status, submit_order
from app.main import main as app_main
from app.order_store import OrderStore
from app.services.model_client import (
    HttpRequestSpec,
    HttpResponseData,
    ModelProviderAdapter,
    ModelRequest,
    ProviderRegistration,
)
from app.services.release_manager import (
    unconfigured_deployer,
    unconfigured_test_runner,
)
from app.services.repo_manager import RepoPathError
from app.services.runtime_bootstrap import (
    RuntimeBootstrapConfigError,
    build_runtime_orchestrator,
    build_runtime_repository_manager,
    inspect_runtime_readiness,
    try_build_runtime_orchestrator,
)
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.test_runner import SubprocessTestRunner
from app.services.world_discovery import WorldDiscoveryBridge
from app.services.world_mcp import ROLE_APP, ROLE_FACTORY, WorldMcpClient

FAKE_RELAY_URL = "https://simhours.example.test/api/mcp/relay"
FAKE_RELAY_KEY = "swrelay.v1.bootstrap-secret-relay-000"
FAKE_MCP_URL = "https://simhours.example.test/api/mcp/world"
FAKE_FACTORY_TOKEN = "swfactory.v1.bootstrap-secret-factory-111"
FAKE_APP_TOKEN = "swapp.v1.bootstrap-secret-app-222"
FAKE_WEBHOOK_SECRET = "whsec_Ym9vdHN0cmFwLXNlY3JldC0zMzM0NTY3ODkwMTI="
FAKE_MODEL_KEY = "sk-bootstrap-secret-model-444455556666"
VALID_DIGEST = f"sha256:{'a1b2c3d4' * 8}"


def _routing_config() -> dict[str, Any]:
    return {
        "harnesses": {"h1": {"available": True, "models": ["m1"]}},
        "models": {"m1": {"available": True}},
        "stage_routes": {},
        "default_route": {"harness": "h1", "model": "m1"},
    }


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
            url=base_url.rstrip("/") + "/invoke",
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


def _valid_mold_draft() -> dict[str, Any]:
    return {
        "purpose": "Automate bootstrapped product safely.",
        "scope_in": [{"item": "Core workflow", "provenance": "user_provided"}],
        "scope_out": [{"item": "Payroll", "provenance": "inferred_default"}],
        "capabilities": [
            {
                "id": "cap-1",
                "name": "Core",
                "description": "Execute validated rules.",
                "provenance": "user_provided",
            }
        ],
        "workflows": [
            {
                "name": "Default",
                "trigger": "deliver",
                "steps": ["validate", "respond"],
                "provenance": "user_provided",
            }
        ],
        "business_rules": [
            {
                "rule_id": "br-1",
                "description": "Require exact verification.",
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
        "decisions": [
            {
                "decision_id": "dec-1",
                "topic": "Output",
                "choice": "JSON",
                "provenance": "inferred_default",
                "reason": "Structured response.",
            }
        ],
        "success_measures": [
            {
                "measure": "Tests pass",
                "target": "100%",
                "provenance": "user_provided",
            }
        ],
        "acceptance_criteria": [
            {
                "criterion_id": "ac-1",
                "description": "Unit tests pass cleanly.",
                "provenance": "user_provided",
            }
        ],
        "unresolved_questions": [],
        "completeness_status": "ready_for_build",
    }


def _make_call_result(
    *,
    structured_content: dict[str, Any] | None = None,
) -> types.CallToolResult:
    return types.CallToolResult(
        content=[],
        structuredContent=structured_content,
        isError=False,
    )


def test_readiness_with_missing_and_injected_adapters_redacts_secrets(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_BUDGET_USD": "5.0",
            "SIMHOURS_WORKDIR": str(workdir),
        }
    )

    missing_readiness = inspect_runtime_readiness(
        config=cfg,
        store=store,
        harness_root=harness_root,
    )
    assert missing_readiness.ready is False
    assert set(missing_readiness.missing_components) == {
        "model_providers",
        "routing_config",
        "harness_to_provider",
        "deployer",
    }
    serialized_missing = json.dumps(missing_readiness.to_safe_dict())
    assert FAKE_MODEL_KEY not in serialized_missing
    assert FAKE_MODEL_KEY not in repr(missing_readiness)
    assert missing_readiness.to_safe_dict()["config"]["model_api_key"] == "[REDACTED]"

    providers = {
        "mock_provider": ProviderRegistration(
            adapter=_make_mock_adapter(),
            base_url="https://mock-gw.example.test",
            api_key=FAKE_MODEL_KEY,
        )
    }
    ready_snapshot = inspect_runtime_readiness(
        config=cfg,
        store=store,
        harness_root=harness_root,
        providers=providers,
        routing_config=_routing_config(),
        harness_to_provider={"h1": "mock_provider"},
        deployer=lambda ctx: {"status": "deployed"},
    )
    assert ready_snapshot.ready is True
    assert ready_snapshot.missing_components == ()
    assert ready_snapshot.repos_root is not None
    assert FAKE_MODEL_KEY not in json.dumps(ready_snapshot.to_safe_dict())


def test_invalid_runtime_config_and_sentinel_adapters_fail_closed(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    with pytest.raises(RuntimeConfigError):
        try_build_runtime_orchestrator(
            env={
                "SIMHOURS_BUDGET_USD": "-5",
                "DATABASE_PATH": ":memory:",
            },
            store=store,
            harness_root=harness_root,
        )

    overlapping_cfg = RuntimeConfig(workdir=harness_root)
    with pytest.raises(RuntimeBootstrapConfigError, match="overlap"):
        build_runtime_repository_manager(
            overlapping_cfg,
            store=store,
            harness_root=harness_root,
        )

    valid_cfg = RuntimeConfig(workdir=tmp_path / "work", model_api_key=FAKE_MODEL_KEY)
    with pytest.raises(RuntimeBootstrapConfigError, match="deployer"):
        try_build_runtime_orchestrator(
            config=valid_cfg,
            store=store,
            harness_root=harness_root,
            deployer=unconfigured_deployer,
        )
    with pytest.raises(RuntimeBootstrapConfigError, match="test_runner"):
        try_build_runtime_orchestrator(
            config=valid_cfg,
            store=store,
            harness_root=harness_root,
            test_runner=unconfigured_test_runner,
        )

    # Missing adapters raises RuntimeBootstrapConfigError with secrets scrubbed.
    with pytest.raises(RuntimeBootstrapConfigError) as exc_info:
        build_runtime_orchestrator(
            config=valid_cfg,
            store=store,
            harness_root=harness_root,
        )
    assert FAKE_MODEL_KEY not in str(exc_info.value)


def test_repo_path_containment_and_traversal_rejection(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    # Workdir inside harness_root must fail closed.
    inside_harness_cfg = RuntimeConfig(workdir=harness_root / "nested_work")
    with pytest.raises(RuntimeBootstrapConfigError):
        build_runtime_repository_manager(
            inside_harness_cfg,
            store=store,
            harness_root=harness_root,
        )

    cfg = RuntimeConfig(workdir=workdir)
    repo_mgr, resolve_repo_path = build_runtime_repository_manager(
        cfg,
        store=store,
        harness_root=harness_root,
    )

    good_path = resolve_repo_path({"product_id": "prod-boot-1"})
    assert good_path.is_relative_to(repo_mgr.repos_root)

    for bad_pid in ("../escape", "a/b", "a\\b", "..", ".", "bad\x00id", "C:/abs", "  ", " spaced "):
        with pytest.raises(RepoPathError):
            resolve_repo_path({"product_id": bad_pid})


def test_offline_orchestrator_via_bootstrap_and_main_single_supervisor(
    tmp_path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO)
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.runtime_state", reg)
    reg.clear()

    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    cfg = RuntimeConfig(
        workdir=workdir,
        model_api_key=FAKE_MODEL_KEY,
        budget_usd=2.0,
    )

    class _FakeWorldSession:
        def __init__(self, role: str) -> None:
            self.role = role

        async def initialize(self) -> None:
            return None

        async def list_tools(self, *, params=None):
            if self.role == ROLE_FACTORY:
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name="view",
                            description="View brief",
                            inputSchema={"type": "object", "properties": {}},
                        )
                    ],
                    nextCursor=None,
                )
            return types.ListToolsResult(
                tools=[
                    types.Tool(
                        name="orders_get",
                        description="Lookup order",
                        inputSchema={
                            "type": "object",
                            "properties": {"order_id": {"type": "string"}},
                        },
                    )
                ],
                nextCursor=None,
            )

        async def call_tool(self, name: str, arguments=None):
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Build offline tested product",
                        "people": [],
                        "virtual_now": "2026-12-19T07:30:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(
                    structured_content={
                        "order_id": arguments["order_id"],
                        "product_id": arguments["release"]["product_id"],
                        "version": arguments["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(f"Unexpected MCP tool {name}")

    def _bridge_factory(order_id: str) -> WorldDiscoveryBridge:
        @asynccontextmanager
        async def _factory_sf(url: str, token: str):
            yield _FakeWorldSession(ROLE_FACTORY)

        @asynccontextmanager
        async def _app_sf(url: str, token: str):
            yield _FakeWorldSession(ROLE_APP)

        factory_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_factory_sf,
        )
        app_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_app_sf,
        )
        return WorldDiscoveryBridge(factory_client, app_client=app_client)

    @asynccontextmanager
    async def _halden_sf(url: str, token: str):
        yield _FakeWorldSession(ROLE_FACTORY)

    from app.services.halden_trail import HaldenTrailClient

    def _model_http_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        req_id = body["request_id"]
        if ":synth:" in req_id:
            content = json.dumps(
                {"action": "finalize_mold", "mold": _valid_mold_draft()}
            )
        else:
            content = json.dumps({"outcome": "passed", "summary": f"{req_id} ok"})
        return httpx.Response(
            200,
            json={
                "model": "m1",
                "content": content,
                "input_tokens": 10,
                "output_tokens": 10,
                "total_tokens": 20,
                "cost_usd": 0.01,
            },
        )

    def _test_deployer(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "product_id": ctx["product_id"],
            "version": "1.0.0",
        }

    # Verify default SubprocessTestRunner + workspace creation when invoked directly.
    orch_direct = build_runtime_orchestrator(
        config=cfg,
        store=store,
        registry=reg,
        harness_root=harness_root,
        providers={
            "mock": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://mock-gw.example.test",
            )
        },
        routing_config=_routing_config(),
        harness_to_provider={"h1": "mock"},
        deployer=_test_deployer,
        http_client_factory=_mock_http_factory(_model_http_handler),
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=lambda url, tok: HaldenTrailClient(
            url, tok, session_factory=_halden_sf
        ),
    )
    assert isinstance(orch_direct._test_runner, SubprocessTestRunner)

    # Now drive end-to-end via app.main.main() with Relay session opened exactly once!
    inbox_items: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-boot-1",
            "run_id": "run-boot",
            "kind": "call",
            "tool": "submit_order",
            "args": {
                "order_id": "ord-boot-1",
                "run_id": "run-boot",
                "kind": "new_product",
                "client_name": "Larkspur",
                "request_text": "Bootstrap product",
                "world": {
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                    "app_token": FAKE_APP_TOKEN,
                    "webhook_secret": FAKE_WEBHOOK_SECRET,
                },
                "virtual_now": "2026-12-19T07:30:00Z",
                "product_id": "prod-boot-1",
            },
        }
    ]
    session_open_count = 0
    replies: list[dict[str, Any]] = []

    class _FakeRelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox_items.pop(0) if inbox_items else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                replies.append(dict(arguments or {}))
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(url: str, key: str):
        nonlocal session_open_count
        session_open_count += 1
        yield _FakeRelaySession()

    def _pass_runner(ctx: dict[str, Any]) -> dict[str, Any]:
        return {"passed": True, "summary": "offline verification passed"}

    exit_code = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_BUDGET_USD": "2.0",
            "SIMHOURS_WORKDIR": str(workdir),
        },
        load_dotenv_file=False,
        store=store,
        registry=reg,
        harness_root=harness_root,
        max_iterations=1,
        session_factory=_relay_sf,
        providers={
            "mock": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://mock-gw.example.test",
            )
        },
        routing_config=_routing_config(),
        harness_to_provider={"h1": "mock"},
        deployer=_test_deployer,
        test_runner=_pass_runner,
        http_client_factory=_mock_http_factory(_model_http_handler),
        cost_estimator=lambda _ctx: 0.05,
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=lambda url, tok: HaldenTrailClient(
            url, tok, session_factory=_halden_sf
        ),
        poll_interval_s=0.02,
        drain_timeout_s=5.0,
    )

    assert exit_code == 0
    assert session_open_count == 1
    assert app_handlers.order_queued_hook is None
    assert len(replies) == 1
    assert replies[0]["output"]["accepted"] is True

    status = order_status("ord-boot-1")
    assert status["state"] == "live"
    assert status["release"] == "1.0.0"

    mold = store.get_product_mold_by_order("ord-boot-1")
    assert mold is not None
    assert [s["service_name"] for s in mold["services"]] == ["orders_get"]

    for secret in (
        FAKE_RELAY_KEY,
        FAKE_FACTORY_TOKEN,
        FAKE_APP_TOKEN,
        FAKE_WEBHOOK_SECRET,
        FAKE_MODEL_KEY,
    ):
        assert secret not in caplog.text


def test_main_relay_only_backward_compat_and_require_orchestrator_fail_closed(
    tmp_path,
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO)
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    submit_calls = 0

    class _IdleRelaySession:
        async def call_tool(self, name: str, arguments=None):
            nonlocal submit_calls
            if name == "endpoint_inbox_next":
                submit_calls += 1
                return _make_call_result(
                    structured_content={
                        "item": {
                            "message_id": "msg-q-1",
                            "run_id": "run-q",
                            "kind": "call",
                            "tool": "submit_order",
                            "args": {
                                "order_id": "ord-relay-only-1",
                                "run_id": "run-q",
                                "kind": "new_product",
                                "client_name": "Client",
                                "request_text": "Stay queued without orchestrator",
                                "world": {"mcp_url": FAKE_MCP_URL},
                                "virtual_now": "2026-12-19T07:40:00Z",
                                "product_id": "prod-relay-only-1",
                            },
                        }
                    }
                )
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(url: str, key: str):
        yield _IdleRelaySession()

    # 1. Default require_orchestrator=False: runs Relay worker safely without crashing;
    #    queued order stays 'queued' and is NOT falsely marked live.
    code_ok = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_WORKDIR": str(tmp_path / "work"),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        max_iterations=1,
        session_factory=_relay_sf,
    )
    assert code_ok == 0
    assert submit_calls == 1
    assert order_status("ord-relay-only-1")["state"] == "queued"

    # 2. require_orchestrator=True: fails closed BEFORE connecting/polling Relay.
    calls_before = submit_calls
    code_fail = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_WORKDIR": str(tmp_path / "work"),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        max_iterations=1,
        session_factory=_relay_sf,
        require_orchestrator=True,
    )
    assert code_fail == 1
    assert submit_calls == calls_before

    captured = capsys.readouterr()
    assert "not ready" in captured.err.lower()
    for secret in (FAKE_RELAY_KEY, FAKE_MODEL_KEY):
        assert secret not in captured.err
        assert secret not in captured.out
        assert secret not in caplog.text


def test_main_wires_local_deployer_and_env_openai_provider_with_delivery_restore(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.INFO)
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.delivery_dispatcher", None)

    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    inbox_items: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-oai-1",
            "run_id": "run-oai",
            "kind": "call",
            "tool": "submit_order",
            "args": {
                "order_id": "ord-oai-1",
                "run_id": "run-oai",
                "kind": "new_product",
                "client_name": "Larkspur",
                "request_text": "Build app using LocalDeployer + OpenAI adapter",
                "world": {
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                    "app_token": FAKE_APP_TOKEN,
                    "webhook_secret": FAKE_WEBHOOK_SECRET,
                },
                "virtual_now": "2026-12-19T08:00:00Z",
                "product_id": "prod-oai-1",
            },
        }
    ]

    class _RelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox_items.pop(0) if inbox_items else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(url: str, key: str):
        yield _RelaySession()

    class _WorldSession:
        def __init__(self, role: str) -> None:
            self.role = role

        async def initialize(self) -> None:
            return None

        async def list_tools(self, *, params=None):
            if self.role == ROLE_FACTORY:
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name="view",
                            description="View brief",
                            inputSchema={"type": "object", "properties": {}},
                        )
                    ],
                    nextCursor=None,
                )
            return types.ListToolsResult(
                tools=[],
                nextCursor=None,
            )

        async def call_tool(self, name: str, arguments=None):
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Larkspur Pantry",
                        "people": [],
                        "virtual_now": "2026-12-19T08:00:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(
                    structured_content={
                        "order_id": "ord-oai-1",
                        "product_id": "prod-oai-1",
                        "version": arguments["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(name)

    @asynccontextmanager
    async def _factory_world_sf(url: str, tok: str):
        yield _WorldSession(ROLE_FACTORY)

    @asynccontextmanager
    async def _app_world_sf(url: str, tok: str):
        yield _WorldSession(ROLE_APP)

    def _bridge_factory(oid: str) -> WorldDiscoveryBridge:
        return WorldDiscoveryBridge(
            WorldMcpClient(
                FAKE_MCP_URL,
                FAKE_FACTORY_TOKEN,
                ROLE_FACTORY,
                session_factory=_factory_world_sf,
            ),
            app_client=WorldMcpClient(
                FAKE_MCP_URL,
                FAKE_APP_TOKEN,
                ROLE_APP,
                session_factory=_app_world_sf,
            ),
        )

    from app.services.halden_trail import HaldenTrailClient

    def _openai_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        user_content = body["messages"][1]["content"]
        if "<UNTRUSTED_STAGE_DATA_JSON>" in user_content:
            content = json.dumps(
                {
                    "outcome": "passed",
                    "summary": "ok",
                    "files": {"app.py": "VALUE = 1\n"},
                }
            )
        elif req.url.path.endswith("/chat/completions"):
            content = json.dumps(
                {"action": "finalize_mold", "mold": _valid_mold_draft()}
            )
        else:
            raise AssertionError(req.url)
        return httpx.Response(
            200,
            json={
                "model": "gpt-5",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "cost_usd": 0.01,
                },
            },
        )

    from app.services.delivery_channel import RoutingDeliveryDispatcher

    scoped_dispatcher = RoutingDeliveryDispatcher()
    exit_code = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://api.openai.test/v1",
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_BUDGET_USD": "2.0",
            "SIMHOURS_WORKDIR": str(workdir),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        max_iterations=1,
        session_factory=_relay_sf,
        # Note: NO providers= and NO deployer= passed! main() auto-wires both.
        routing_config=_routing_config(),
        harness_to_provider={"h1": "openai"},
        test_runner=lambda ctx: {"passed": True},
        http_client_factory=_mock_http_factory(_openai_handler),
        cost_estimator=lambda _ctx: 0.02,
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=lambda url, tok: HaldenTrailClient(
            url, tok, session_factory=_factory_world_sf
        ),
        delivery_dispatcher=scoped_dispatcher,
        poll_interval_s=0.02,
        drain_timeout_s=5.0,
    )

    assert exit_code == 0
    assert app_handlers.delivery_dispatcher is None
    assert order_status("ord-oai-1")["state"] == "live"
    assert order_status("ord-oai-1")["release"] == "1.0.0"
    live_rel = store.get_live_release("prod-oai-1")
    assert live_rel is not None and "commit_sha" in live_rel
    assert "Runtime readiness summary:" in caplog.text


def test_main_full_openrouter_env_driven_orchestration_and_missing_cost_fail_closed(
    tmp_path,
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
):
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    # 1. Missing cost rates / max_output_tokens while SIMHOURS_BUDGET_USD is active fails closed.
    code_missing_cost = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_WORKDIR": str(workdir),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        require_orchestrator=True,
    )
    assert code_missing_cost == 1
    captured = capsys.readouterr()
    assert "model_cost_estimation_config" in captured.err

    # 2. Complete OpenRouter env boots full orchestrator WITHOUT manual providers/routing/deployer/estimator.
    inbox_items: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-or-boot",
            "run_id": "run-or",
            "kind": "call",
            "tool": "submit_order",
            "args": {
                "order_id": "ord-or-boot",
                "run_id": "run-or",
                "kind": "new_product",
                "client_name": "Larkspur",
                "request_text": "OpenRouter env-driven build",
                "world": {
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                    "app_token": FAKE_APP_TOKEN,
                    "webhook_secret": FAKE_WEBHOOK_SECRET,
                },
                "virtual_now": "2026-12-19T08:00:00Z",
                "product_id": "prod-or-boot",
            },
        }
    ]

    class _RelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox_items.pop(0) if inbox_items else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(url: str, key: str):
        yield _RelaySession()

    class _WorldSession:
        def __init__(self, role: str) -> None:
            self.role = role

        async def initialize(self) -> None:
            return None

        async def list_tools(self, *, params=None):
            return types.ListToolsResult(
                tools=[
                    types.Tool(
                        name="view",
                        description="View brief",
                        inputSchema={"type": "object", "properties": {}},
                    )
                ],
                nextCursor=None,
            )

        async def call_tool(self, name: str, arguments=None):
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Larkspur Pantry",
                        "people": [],
                        "virtual_now": "2026-12-19T08:00:00Z",
                    }
                )
            if name == "mark_build_complete":
                return _make_call_result(
                    structured_content={
                        "order_id": "ord-or-boot",
                        "product_id": "prod-or-boot",
                        "version": arguments["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(name)

    @asynccontextmanager
    async def _world_sf(url: str, tok: str):
        yield _WorldSession(ROLE_FACTORY)

    def _bridge_factory(oid: str) -> WorldDiscoveryBridge:
        return WorldDiscoveryBridge(
            WorldMcpClient(
                FAKE_MCP_URL,
                FAKE_FACTORY_TOKEN,
                ROLE_FACTORY,
                session_factory=_world_sf,
            )
        )

    seen_models = []
    seen_formats = []
    seen_max_tokens = []

    def _openrouter_handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
        body = json.loads(req.content.decode("utf-8"))
        seen_models.append(body["model"])
        seen_formats.append(body.get("response_format"))
        seen_max_tokens.append(body.get("max_tokens"))
        user_content = body["messages"][1]["content"]
        if "<UNTRUSTED_STAGE_DATA_JSON>" in user_content:
            content = json.dumps(
                {
                    "outcome": "passed",
                    "summary": "stage done",
                    "files": {"app.py": "OK = True\n"},
                }
            )
        else:
            content = json.dumps(
                {"action": "finalize_mold", "mold": _valid_mold_draft()}
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 15,
                    "total_tokens": 45,
                    "cost": 0.0002,
                },
            },
        )

    from app.services.halden_trail import HaldenTrailClient

    exit_code = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_MODEL_INPUT_USD_PER_1M": "0.15",
            "SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "0.60",
            "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
            "SIMHOURS_WORKDIR": str(workdir),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        max_iterations=1,
        require_orchestrator=True,
        session_factory=_relay_sf,
        test_runner=lambda ctx: {"passed": True},
        http_client_factory=_mock_http_factory(_openrouter_handler),
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=lambda url, tok: HaldenTrailClient(
            url, tok, session_factory=_world_sf
        ),
        poll_interval_s=0.02,
        drain_timeout_s=5.0,
    )

    assert exit_code == 0
    assert order_status("ord-or-boot")["state"] == "live"
    assert order_status("ord-or-boot")["release"] == "1.0.0"
    # 1 synthesis call + 4 Builder stage calls = 5 calls, all pinned to openai/gpt-4o-mini.
    assert seen_models == ["openai/gpt-4o-mini"] * 5
    assert seen_formats == [{"type": "json_object"}] * 5
    assert seen_max_tokens == [2048] * 5


def test_main_wires_fail_closed_domain_delivery_scaffold_and_restores_handler(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.delivery_dispatcher", None)

    store["ord-del-rt"] = {
        "order_id": "ord-del-rt",
        "product_id": "prod-del-rt",
        "kind": "new_product",
        "state": "live",
    }
    store.set_live_release(
        "prod-del-rt",
        {"version": "1.0.0", "order_id": "ord-del-rt", "product_id": "prod-del-rt"},
    )

    replies: list[dict[str, Any]] = []
    inbox: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-del-1",
            "run_id": "run-del",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "product_id": "prod-del-rt",
                "request_id": "req-rt-ticket",
                "kind": "ticket.created",
                "virtual_now": "2026-12-19T09:30:00Z",
                "payload": {"ticket_id": "t-1", "order_id": "o-1"},
            },
        }
    ]

    class _DeliveryRelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox.pop(0) if inbox else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                replies.append(dict(arguments or {}))
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(url: str, key: str):
        yield _DeliveryRelaySession()

    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    exit_code = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_WORKDIR": str(tmp_path / "work"),
        },
        load_dotenv_file=False,
        store=store,
        harness_root=harness_root,
        max_iterations=1,
        session_factory=_relay_sf,
    )
    assert exit_code == 0
    assert app_handlers.delivery_dispatcher is None
    assert len(replies) == 1
    assert replies[0]["output"]["status"] == "rejected"
    assert "ticket.created" in replies[0]["output"]["summary"]


def test_relay_only_mode_overrides_openrouter_env_and_isolates_rehearsal_db(
    tmp_path,
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
):
    import httpx2
    from app import main as app_main_mod
    from app.order_store import reset_default_order_store

    caplog.set_level(logging.INFO)
    assert app_main_mod.parse_cli_args([]).relay_only is False
    assert app_main_mod.parse_cli_args(["--relay-only"]).relay_only is True

    normal_db = tmp_path / "normal_orders.sqlite3"
    rehearsal_db = tmp_path / "rehearsal" / "rehearsal_orders.sqlite3"

    # Sentinel: in relay_only=True, none of these orchestrator/provider/supervisor builders may be invoked.
    def _forbidden(*args, **kwargs):
        raise AssertionError("Orchestrator/provider/supervisor must not be constructed in relay_only mode.")

    monkeypatch.setattr(app_main_mod, "try_build_runtime_orchestrator", _forbidden)
    monkeypatch.setattr(app_main_mod, "build_runtime_providers", _forbidden)
    monkeypatch.setattr(app_main_mod, "build_single_model_routing_config", _forbidden)
    monkeypatch.setattr(app_main_mod, "make_conservative_cost_estimator", _forbidden)
    monkeypatch.setattr(app_main_mod, "LocalDeployer", _forbidden)
    monkeypatch.setattr(app_main_mod, "RuntimeSupervisor", _forbidden)

    # 1. Conflict check: relay_only=True + require_orchestrator=True fails safely before Relay connect.
    connect_calls = 0

    @asynccontextmanager
    async def _never_relay_sf(_url: str, _key: str):
        nonlocal connect_calls
        connect_calls += 1
        yield None  # pragma: no cover

    code_conflict = app_main_mod.main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_MODEL_INPUT_USD_PER_1M": "0.15",
            "SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "0.60",
            "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
            "DATABASE_PATH": str(rehearsal_db),
        },
        load_dotenv_file=False,
        relay_only=True,
        require_orchestrator=True,
        session_factory=_never_relay_sf,
    )
    assert code_conflict == 1
    assert connect_calls == 0
    assert "conflicts with require_orchestrator" in capsys.readouterr().err

    # 2. Relay-only rehearsal with valid OpenRouter env + isolated DATABASE_PATH:
    #    acknowledges synthetic submit_order without starting discovery/Builder/OpenRouter,
    #    persists only in rehearsal_db (leaving normal_db untouched), and preserves rehearsal_db on exit.
    inbox_items: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-reh-1",
            "run_id": "run-reh",
            "kind": "call",
            "tool": "submit_order",
            "args": {
                "order_id": "ord-reh-1",
                "run_id": "run-reh",
                "kind": "new_product",
                "client_name": "Contract Check",
                "request_text": "Synthetic rehearsal order",
                "world": {
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                },
                "virtual_now": "2026-12-19T14:00:00Z",
                "product_id": "prod-reh-1",
            },
        }
    ]
    replies: list[dict[str, Any]] = []

    class _RehearsalRelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox_items.pop(0) if inbox_items else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                replies.append(dict(arguments or {}))
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _rehearsal_sf(_url: str, _key: str):
        yield _RehearsalRelaySession()

    reset_default_order_store()
    try:
        # Simulate default normal store path if untouched, ensuring it stays isolated.
        assert not normal_db.exists()
        monkeypatch.setattr(app_main_mod, "configure_default_order_store", app_main_mod.configure_default_order_store)

        code_ok = app_main_mod.main(
            env={
                "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
                "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
                "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
                "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
                "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
                "SIMHOURS_BUDGET_USD": "2.50",
                "SIMHOURS_MODEL_INPUT_USD_PER_1M": "0.15",
                "SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "0.60",
                "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
                "SIMHOURS_WORKDIR": str(tmp_path / "work"),
                "DATABASE_PATH": str(rehearsal_db),
            },
            load_dotenv_file=False,
            relay_only=True,
            max_iterations=1,
            session_factory=_rehearsal_sf,
        )
        assert code_ok == 0
        assert len(replies) == 1
        assert replies[0]["output"]["accepted"] is True
        assert rehearsal_db.exists()
        assert not normal_db.exists()

        rehearsal_store = OrderStore(rehearsal_db)
        assert rehearsal_store["ord-reh-1"]["state"] == "queued"

        # 3. Relay 401 inside main(relay_only=True) stops cleanly with exit code 1 and secret redacted.
        attempts_401 = 0

        @asynccontextmanager
        async def _relay_401_sf(_url: str, _key: str):
            nonlocal attempts_401
            attempts_401 += 1
            req = httpx2.Request("POST", FAKE_RELAY_URL)
            resp = httpx2.Response(401, request=req, text=f"Invalid {FAKE_RELAY_KEY}")
            raise httpx2.HTTPStatusError("401 Unauthorized", request=req, response=resp)
            yield  # pragma: no cover

        code_401 = app_main_mod.main(
            env={
                "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
                "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
                "DATABASE_PATH": str(rehearsal_db),
            },
            load_dotenv_file=False,
            relay_only=True,
            session_factory=_relay_401_sf,
        )
        assert code_401 == 1
        assert attempts_401 == 1
        err_out = capsys.readouterr().err
        assert "Relay authentication failed" in err_out
        assert FAKE_RELAY_KEY not in err_out
        assert FAKE_RELAY_KEY not in caplog.text
        assert FAKE_MODEL_KEY not in caplog.text
    finally:
        reset_default_order_store()


def test_single_poller_lock_blocks_second_worker_for_same_relay_url(
    tmp_path,
    capsys,
):
    from app.main import _acquire_relay_poller_lock

    lock_dir = tmp_path / "locks"
    with _acquire_relay_poller_lock(FAKE_RELAY_URL, lock_dir=lock_dir):
        code_conflict = app_main(
            env={
                "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
                "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
                "DATABASE_PATH": str(tmp_path / "conflict.sqlite3"),
            },
            load_dotenv_file=False,
            relay_only=True,
            poller_lock_dir=lock_dir,
        )
        assert code_conflict == 1
        err_text = capsys.readouterr().err
        assert "already polling" in err_text
        assert FAKE_RELAY_KEY not in err_text


def test_end_to_end_normal_worker_real_pytest_git_commit_and_dual_catalogs(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "e2e_orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.runtime_state", reg)
    reg.clear()

    workdir = tmp_path / "work"
    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    lock_dir = tmp_path / "locks"
    published_releases: list[dict[str, Any]] = []

    class _FakeWorldSession:
        def __init__(self, role: str) -> None:
            self.role = role

        async def initialize(self) -> None:
            return None

        async def list_tools(self, *, params=None):
            if self.role == ROLE_FACTORY:
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name="view",
                            description="Inspect scenario",
                            inputSchema={"type": "object", "properties": {}},
                        ),
                        types.Tool(
                            name="ask_person",
                            description="Interview stakeholder",
                            inputSchema={"type": "object", "properties": {"persona_id": {"type": "string"}, "question": {"type": "string"}}},
                        ),
                    ],
                    nextCursor=None,
                )
            return types.ListToolsResult(
                tools=[
                    types.Tool(
                        name="larkspur_tool_example",
                        description="Simulated app tool",
                        inputSchema={"type": "object", "properties": {"id": {"type": "string"}}},
                    )
                ],
                nextCursor=None,
            )

        async def call_tool(self, name: str, arguments=None):
            if name == "view":
                return _make_call_result(
                    structured_content={
                        "brief": "Build isolated tested product",
                        "people": [{"id": "ops_lead", "name": "Ops Lead"}],
                        "virtual_now": "2026-12-19T12:00:00Z",
                    }
                )
            if name == "ask_person":
                return _make_call_result(
                    structured_content={"answer": "All amounts must be non-negative."}
                )
            if name == "mark_build_complete":
                published_releases.append(dict(arguments or {}))
                return _make_call_result(
                    structured_content={
                        "order_id": arguments["order_id"],
                        "product_id": arguments["release"]["product_id"],
                        "version": arguments["release"]["version"],
                        "seq": 1,
                        "repeat": False,
                    }
                )
            raise AssertionError(name)

    @asynccontextmanager
    async def _factory_world_sf(_url: str, _tok: str):
        yield _FakeWorldSession(ROLE_FACTORY)

    @asynccontextmanager
    async def _app_world_sf(_url: str, _tok: str):
        yield _FakeWorldSession(ROLE_APP)

    def _bridge_factory(_oid: str) -> WorldDiscoveryBridge:
        return WorldDiscoveryBridge(
            WorldMcpClient(FAKE_MCP_URL, FAKE_FACTORY_TOKEN, ROLE_FACTORY, session_factory=_factory_world_sf),
            app_client=WorldMcpClient(FAKE_MCP_URL, FAKE_APP_TOKEN, ROLE_APP, session_factory=_app_world_sf),
        )

    def _openrouter_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        user_content = body["messages"][1]["content"]
        if "<UNTRUSTED_STAGE_DATA_JSON>" in user_content:
            if "stage 'implement'" in sys_prompt:
                content = json.dumps(
                    {
                        "outcome": "passed",
                        "summary": "Implemented product module and pytest suite",
                        "files": {
                            "pantry_calc.py": "def normalize_box_count(count: int) -> int:\n    if count < 0:\n        raise ValueError('negative')\n    return count\n",
                            "test_pantry_calc.py": "import pytest\nfrom pantry_calc import normalize_box_count\n\n\ndef test_normalize():\n    assert normalize_box_count(4) == 4\n    with pytest.raises(ValueError):\n        normalize_box_count(-1)\n",
                        },
                    }
                )
            else:
                content = json.dumps({"outcome": "passed", "summary": "Verified stage"})
        else:
            content = json.dumps({"action": "finalize_mold", "mold": _valid_mold_draft()})
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 25,
                    "total_tokens": 50,
                    "cost": 0.0002,
                },
            },
        )

    inbox_items: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-e2e-1",
            "run_id": "run-e2e",
            "kind": "call",
            "tool": "submit_order",
            "args": {
                "order_id": "ord-e2e-1",
                "run_id": "run-e2e",
                "kind": "new_product",
                "client_name": "Larkspur Pantry",
                "request_text": "Build pantry box validation app",
                "world": {
                    "mcp_url": FAKE_MCP_URL,
                    "factory_token": FAKE_FACTORY_TOKEN,
                    "app_token": FAKE_APP_TOKEN,
                    "webhook_secret": FAKE_WEBHOOK_SECRET,
                },
                "virtual_now": "2026-12-19T12:00:00Z",
                "product_id": "prod-e2e-1",
            },
        }
    ]
    replies: list[dict[str, Any]] = []

    class _FakeRelaySession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                item = inbox_items.pop(0) if inbox_items else None
                return _make_call_result(structured_content={"item": item})
            if name == "endpoint_inbox_ack":
                return _make_call_result(structured_content={"acked": True})
            if name == "endpoint_reply":
                replies.append(dict(arguments or {}))
                return _make_call_result(structured_content={"status": "accepted"})
            raise AssertionError(name)

    @asynccontextmanager
    async def _relay_sf(_url: str, _key: str):
        yield _FakeRelaySession()

    from app.services.halden_trail import HaldenTrailClient

    exit_code = app_main(
        env={
            "SIMHOURS_RELAY_URL": FAKE_RELAY_URL,
            "SIMHOURS_RELAY_KEY": FAKE_RELAY_KEY,
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": FAKE_MODEL_KEY,
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_MODEL_INPUT_USD_PER_1M": "0.15",
            "SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "0.60",
            "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
            "SIMHOURS_WORKDIR": str(workdir),
        },
        load_dotenv_file=False,
        store=store,
        registry=reg,
        harness_root=harness_root,
        max_iterations=1,
        require_orchestrator=True,
        session_factory=_relay_sf,
        # Notice: test_runner=None -> runs REAL SubprocessTestRunner pytest -q inside isolated workspace!
        http_client_factory=_mock_http_factory(_openrouter_handler),
        discovery_bridge_factory=_bridge_factory,
        halden_client_factory=lambda u, t: HaldenTrailClient(u, t, session_factory=_factory_world_sf),
        poll_interval_s=0.02,
        drain_timeout_s=5.0,
        poller_lock_dir=lock_dir,
    )

    assert exit_code == 0
    assert order_status("ord-e2e-1")["state"] == "live"
    assert order_status("ord-e2e-1")["release"] == "1.0.0"
    assert len(published_releases) == 1
    rel_payload = published_releases[0]["release"]
    assert rel_payload["version"] == "1.0.0"
    assert len(rel_payload["commit_sha"]) == 40
    # Both factory and app catalogs persisted separately.
    assert store.get_discovered_tool_catalog("ord-e2e-1", role="app") is not None
    assert store.get_discovered_tool_catalog("ord-e2e-1", role="factory") is not None
    # Live tokens retained for Phase 2 while factory_token purged after completion.
    assert reg.get_factory_token("ord-e2e-1") is None
    assert reg.get_app_token("ord-e2e-1") == FAKE_APP_TOKEN
    assert reg.get_webhook_secret("ord-e2e-1") == FAKE_WEBHOOK_SECRET
