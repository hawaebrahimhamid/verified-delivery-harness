"""Tests for catalog- and mold-grounded ModelDomainDeliveryHandler & main() delivery wiring."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import mcp.types as types

from app import handlers as app_handlers
from app.config import RuntimeConfig
from app.handlers import deliver, order_status, submit_order
from app.main import main as app_main
from app.order_store import OrderStore
from app.services.delivery_channel import build_domain_delivery_dispatcher
from app.services.halden_trail import HaldenTrailClient
from app.services.model_client import ModelClient
from app.services.model_delivery import ModelDomainDeliveryHandler
from app.services.model_providers import (
    build_openai_provider_adapter,
    build_runtime_providers,
    make_conservative_cost_estimator,
    make_token_rate_cost_calculator,
)
from app.services.runtime_bootstrap import (
    build_runtime_delivery_dispatcher,
    inspect_runtime_readiness,
)
from app.services.runtime_state import BudgetTracker, OrderRuntimeRegistry
from app.services.world_discovery import WorldDiscoveryBridge
from app.services.world_mcp import ROLE_APP, ROLE_FACTORY, WorldMcpClient

FAKE_RELAY_URL = "https://relay.example.test/api/mcp/relay"
FAKE_RELAY_KEY = "swrelay.v1.test-delivery-key"
FAKE_MCP_URL = "https://world.example.test/mcp"
FAKE_FACTORY_TOKEN = "swfactory.v1.delivery-test-fac"
FAKE_APP_TOKEN = "swapp.v1.delivery-test-app"
FAKE_WEBHOOK_SECRET = "whsec_dGVzdGRlbGl2ZXJ5c2VjcmV0MTIzNDU2"
FAKE_MODEL_KEY = "sk-or-v1-test-delivery-secret-9999"


def _make_call_result(*, structured_content: dict[str, Any]) -> types.CallToolResult:
    return types.CallToolResult(
        structuredContent=structured_content,
        content=[],
        isError=False,
    )


def _valid_mold(
    product_id: str = "prod-del-1",
    order_id: str = "ord-del-1",
    version: int = 1,
) -> dict[str, Any]:
    return {
        "product_id": product_id,
        "version": version,
        "order_id": order_id,
        "order_kind": "new_product",
        "parent_version": None,
        "created_at_virtual": "2026-12-20T01:00:00Z",
        "updated_at_virtual": "2026-12-20T01:01:00Z",
        "purpose": "Process pantry helpdesk tickets and packing reports.",
        "scope_in": [
            {
                "item": "Handle ticket.created via helpdesk tools",
                "provenance": "user_provided",
            }
        ],
        "scope_out": [
            {
                "item": "Direct bank transfers",
                "provenance": "inferred_default",
            }
        ],
        "capabilities": [
            {
                "id": "cap-1",
                "name": "helpdesk_reply",
                "description": "Reply to customer tickets.",
                "provenance": "user_provided",
            }
        ],
        "workflows": [
            {
                "name": "Ticket routing",
                "trigger": "ticket.created",
                "steps": ["inspect", "reply"],
                "provenance": "user_provided",
            }
        ],
        "business_rules": [
            {
                "rule_id": "br-1",
                "description": "Never refund unverified requests.",
                "provenance": "user_provided",
                "confirmed": True,
            }
        ],
        "constraints": [
            {
                "description": "Only call discovered tools.",
                "provenance": "inferred_default",
            }
        ],
        "services": [
            {
                "service_name": "helpdesk_reply",
                "role": "Reply to a customer ticket.",
                "required": True,
                "provenance": "user_provided",
            }
        ],
        "decisions": [
            {
                "decision_id": "dec-1",
                "topic": "Helpdesk",
                "choice": "helpdesk_reply",
                "provenance": "user_provided",
                "reason": "Direct discovered tool match.",
            }
        ],
        "success_measures": [
            {
                "measure": "Ticket reply status",
                "target": "100%",
                "provenance": "user_provided",
            }
        ],
        "acceptance_criteria": [
            {
                "criterion_id": "ac-1",
                "description": "Persists delivery outcomes.",
                "provenance": "user_provided",
            }
        ],
        "evidence": [
            {
                "source_type": "order_brief",
                "content": "Handle pantry tickets.",
                "captured_at_virtual": "2026-12-20T01:00:00Z",
                "trusted": False,
            }
        ],
        "unresolved_questions": [],
        "completeness_status": "ready_for_build",
    }


def _mock_http_factory(handler: Any):
    def _factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    return _factory


def test_model_domain_delivery_executes_discovered_tool_and_fails_closed(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "model_delivery.sqlite3")
    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.runtime_state", reg)

    try:
        submit_order(
            order_id="ord-del-1",
            run_id="run-del-1",
            kind="new_product",
            client_name="Larkspur Pantry",
            request_text="Handle helpdesk tickets",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
                "webhook_secret": FAKE_WEBHOOK_SECRET,
            },
            virtual_now="2026-12-20T01:00:00Z",
            product_id="prod-del-1",
        )
        store.save_product_mold(_valid_mold("prod-del-1", "ord-del-1", 1))
        store.set_live_release(
            "prod-del-1",
            {
                "version": "1.0.0",
                "order_id": "ord-del-1",
                "product_id": "prod-del-1",
                "mold_version": 1,
            },
        )
        store.save_discovered_tool_catalog(
            "ord-del-1",
            [
                {
                    "name": "helpdesk_reply",
                    "description": "Reply to ticket.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {"type": "string"},
                            "message": {"type": "string"},
                        },
                        "required": ["ticket_id", "message"],
                    },
                }
            ],
            product_id="prod-del-1",
            role="app",
        )
        # Also save a factory catalog to verify factory-only tools stay isolated.
        store.save_discovered_tool_catalog(
            "ord-del-1",
            [
                {
                    "name": "view",
                    "description": "Factory view",
                    "input_schema": {"type": "object"},
                }
            ],
            product_id="prod-del-1",
            role="factory",
        )

        called_mcp: list[tuple[str, str, dict[str, Any]]] = []

        class _FakeAppSession:
            async def initialize(self) -> None:
                return None

            async def list_tools(self, *, params=None):
                return types.ListToolsResult(
                    tools=[
                        types.Tool(
                            name="helpdesk_reply",
                            description="Reply to ticket.",
                            inputSchema={
                                "type": "object",
                                "properties": {
                                    "ticket_id": {"type": "string"},
                                    "message": {"type": "string"},
                                },
                                "required": ["ticket_id", "message"],
                            },
                        )
                    ],
                    nextCursor=None,
                )

            async def call_tool(self, name: str, arguments=None):
                called_mcp.append((ROLE_APP, name, dict(arguments or {})))
                return _make_call_result(
                    structured_content={"sent": True, "ticket_id": arguments["ticket_id"]}
                )

        @asynccontextmanager
        async def _app_sf(url: str, token: str):
            assert token == FAKE_APP_TOKEN
            yield _FakeAppSession()

        model_turns: list[dict[str, Any]] = []

        def _http_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            model_turns.append(body)
            last_msg = body["messages"][-1]["content"]
            if "<UNTRUSTED_DELIVERY_DATA_JSON>" in last_msg and "t-bad" in last_msg:
                # Attempt disallowed factory tool 'view' -> must fail closed before MCP!
                content = json.dumps(
                    {"action": "call_tool", "tool": "view", "arguments": {}}
                )
            elif "<UNTRUSTED_DELIVERY_DATA_JSON>" in last_msg:
                assert "<UNTRUSTED_DELIVERY_DATA_JSON>" in last_msg
                assert FAKE_APP_TOKEN not in last_msg
                assert FAKE_FACTORY_TOKEN not in last_msg
                content = json.dumps(
                    {
                        "action": "call_tool",
                        "tool": "helpdesk_reply",
                        "arguments": {"ticket_id": "t-42", "message": "Received"},
                    }
                )
            else:
                assert "<UNTRUSTED_TOOL_OUTPUT_JSON>" in last_msg
                content = json.dumps(
                    {
                        "action": "finish",
                        "status": "handled",
                        "summary": f"Ticket handled (leaked? {FAKE_MODEL_KEY})",
                    }
                )
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-4o-mini",
                    "choices": [{"message": {"content": content}}],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                        "total_tokens": 30,
                        "cost": 0.0001,
                    },
                },
            )

        cfg = RuntimeConfig(
            model_openai_base_url="https://openrouter.ai/api/v1",
            model_api_key=FAKE_MODEL_KEY,
            model_id="openai/gpt-4o-mini",
            model_input_usd_per_1m=0.15,
            model_output_usd_per_1m=0.60,
            model_max_output_tokens=2048,
            budget_usd=2.50,
            workdir=tmp_path / "work",
            database_path=tmp_path / "model_delivery.sqlite3",
        )
        providers = build_runtime_providers(cfg)
        budget = BudgetTracker.from_config(cfg)
        estimator = make_conservative_cost_estimator(
            input_usd_per_1m=0.15,
            output_usd_per_1m=0.60,
            max_output_tokens=2048,
        )
        client = ModelClient.from_runtime_config(
            cfg,
            providers=providers,
            budget_tracker=budget,
            cost_calculator=make_token_rate_cost_calculator(
                {"openai:openai/gpt-4o-mini": {"input_per_1m_usd": 0.15, "output_per_1m_usd": 0.60}}
            ),
            http_client_factory=_mock_http_factory(_http_handler),
            require_actual_cost=True,
        )
        handler = ModelDomainDeliveryHandler(
            store=store,
            registry=reg,
            model_client=client,
            provider="openai",
            model="openai/gpt-4o-mini",
            cost_estimator=estimator,
        )
        dispatcher = build_domain_delivery_dispatcher(
            store=store,
            registry=reg,
            default_handler=handler,
            session_factory=_app_sf,
        )
        monkeypatch.setattr("app.handlers.delivery_dispatcher", dispatcher)

        # 1. Valid ticket.created calls helpdesk_reply, finishes handled, scrubs secrets.
        res_ok = deliver(
            product_id="prod-del-1",
            request_id="req-ok-1",
            kind="ticket.created",
            virtual_now="2026-12-20T01:05:00Z",
            payload={"ticket_id": "t-42", "subject": "Late box"},
        )
        assert res_ok["status"] == "handled"
        assert res_ok["served_by_version"] == "1.0.0"
        assert FAKE_MODEL_KEY not in res_ok["summary"]
        assert "[REDACTED]" in res_ok["summary"]
        assert called_mcp == [
            (ROLE_APP, "helpdesk_reply", {"ticket_id": "t-42", "message": "Received"})
        ]

        # 2. Disallowed/factory tool attempt rejects without touching MCP.
        res_bad = deliver(
            product_id="prod-del-1",
            request_id="req-bad-tool",
            kind="ticket.created",
            virtual_now="2026-12-20T01:06:00Z",
            payload={"ticket_id": "t-bad"},
        )
        assert res_bad["status"] == "rejected"
        assert "disallowed or unknown tool" in res_bad["summary"]
        assert len(called_mcp) == 1

        # 3. Missing ProductMold rejects cleanly before calling model/MCP.
        store.set_live_release(
            "prod-no-mold",
            {"version": "1.0.0", "order_id": "ord-del-1", "product_id": "prod-no-mold"},
        )
        res_nomold = deliver(
            product_id="prod-no-mold",
            request_id="req-nomold",
            kind="ticket.created",
            virtual_now="2026-12-20T01:07:00Z",
            payload={},
        )
        assert res_nomold["status"] == "rejected"
        assert "ProductMold" in res_nomold["summary"]
    finally:
        reg.clear()


def test_readiness_and_main_wire_model_delivery_end_to_end(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "main_del_e2e.sqlite3")
    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.runtime_state", reg)
    monkeypatch.setattr("app.handlers.delivery_dispatcher", None)

    cfg = RuntimeConfig(
        model_openai_base_url="https://openrouter.ai/api/v1",
        model_api_key=FAKE_MODEL_KEY,
        model_id="openai/gpt-4o-mini",
        model_input_usd_per_1m=0.15,
        model_output_usd_per_1m=0.60,
        model_max_output_tokens=2048,
        budget_usd=2.50,
        workdir=tmp_path / "work",
        database_path=tmp_path / "main_del_e2e.sqlite3",
    )
    providers = build_runtime_providers(cfg)

    # Empty scaffold emits delivery_dispatcher warning in inspect_runtime_readiness.
    empty_disp = build_runtime_delivery_dispatcher(store=store, registry=reg)
    r_empty = inspect_runtime_readiness(
        cfg,
        store=store,
        providers=providers,
        routing_config={"analyse": [{"provider": "openai", "model": "openai/gpt-4o-mini"}], "plan": [{"provider": "openai", "model": "openai/gpt-4o-mini"}], "implement": [{"provider": "openai", "model": "openai/gpt-4o-mini"}], "evaluate": [{"provider": "openai", "model": "openai/gpt-4o-mini"}]},
        harness_to_provider={"h": "openai"},
        deployer=lambda _ctx: {"version": "1.0.0"},
        cost_estimator=make_conservative_cost_estimator(input_usd_per_1m=0.15, output_usd_per_1m=0.60, max_output_tokens=2048),
        require_cost_estimator_for_budget=True,
        delivery_dispatcher=empty_disp,
        webhook_extractor=lambda item: item,
    )
    assert any("no registered handlers" in w for w in r_empty.optional_warnings)

    # Pre-seed an already-live release + mold + app catalog + app_token and serve deliver through app_main().
    store["ord-main-del"] = {
        "order_id": "ord-main-del",
        "product_id": "prod-main-del",
        "kind": "new_product",
        "world": {"mcp_url": FAKE_MCP_URL},
        "state": "live",
    }
    reg.register(
        "ord-main-del",
        factory_token=None,
        app_token=FAKE_APP_TOKEN,
        webhook_secret=FAKE_WEBHOOK_SECRET,
        store_key=str(store.db_path),
    )
    reg.mark_completed("ord-main-del", retain_live_secrets=True)
    store.save_product_mold(_valid_mold("prod-main-del", "ord-main-del", 1))
    store.set_live_release(
        "prod-main-del",
        {
            "version": "1.0.0",
            "order_id": "ord-main-del",
            "product_id": "prod-main-del",
            "mold_version": 1,
        },
    )
    store.save_discovered_tool_catalog(
        "ord-main-del",
        [{"name": "helpdesk_reply", "description": "Reply", "input_schema": {"type": "object"}}],
        product_id="prod-main-del",
        role="app",
    )

    replies: list[dict[str, Any]] = []
    inbox: list[dict[str, Any] | None] = [
        {
            "message_id": "msg-live-deliver",
            "run_id": "run-live-del",
            "kind": "call",
            "tool": "deliver",
            "args": {
                "product_id": "prod-main-del",
                "request_id": "req-live-1",
                "kind": "schedule.packing_report",
                "virtual_now": "2026-12-20T02:00:00Z",
                "payload": {"window": "morning"},
            },
        }
    ]

    class _RelaySession:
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
    async def _relay_sf(_url: str, _key: str):
        yield _RelaySession()

    def _openrouter_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "finish",
                                    "status": "handled",
                                    "summary": "Packing report prepared for morning window.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25, "cost": 0.0001},
            },
        )

    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    try:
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
                "SIMHOURS_WORKDIR": str(tmp_path / "work"),
            },
            load_dotenv_file=False,
            store=store,
            registry=reg,
            harness_root=harness_root,
            max_iterations=1,
            require_orchestrator=True,
            session_factory=_relay_sf,
            http_client_factory=_mock_http_factory(_openrouter_handler),
            poll_interval_s=0.02,
            drain_timeout_s=5.0,
            poller_lock_dir=tmp_path / "locks",
        )
        assert exit_code == 0
        assert len(replies) == 1
        out = replies[0]["output"]
        assert out == {
            "request_id": "req-live-1",
            "status": "handled",
            "served_by_version": "1.0.0",
            "summary": "Packing report prepared for morning window.",
        }
    finally:
        reg.clear()


def test_model_delivery_live_version_isolation_and_registered_handler_precedence(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "isolation_del.sqlite3")
    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.runtime_state", reg)

    try:
        submit_order(
            order_id="ord-v1",
            run_id="run-iso",
            kind="new_product",
            client_name="Larkspur",
            request_text="v1",
            world={"mcp_url": FAKE_MCP_URL, "app_token": FAKE_APP_TOKEN},
            virtual_now="2026-12-20T01:00:00Z",
            product_id="prod-iso",
        )
        submit_order(
            order_id="ord-v2-unreleased",
            run_id="run-iso",
            kind="change",
            client_name="Larkspur",
            request_text="v2 incomplete",
            world={"mcp_url": FAKE_MCP_URL, "app_token": "swapp.v1.v2-secret"},
            virtual_now="2026-12-20T01:10:00Z",
            product_id="prod-iso",
        )
        v1_mold = _valid_mold("prod-iso", "ord-v1", 1)
        v1_mold["purpose"] = "Serve live v1 cleanly"
        store.save_product_mold(v1_mold)

        v2_mold = _valid_mold("prod-iso", "ord-v2-unreleased", 2)
        v2_mold["order_kind"] = "change"
        v2_mold["parent_version"] = 1
        v2_mold["purpose"] = "UNRELEASED V2 SHOULD NOT BE USED"
        v2_mold["completeness_status"] = "incomplete"
        v2_mold["unresolved_questions"] = [
            {
                "question": "Need clarity?",
                "raised_at_virtual": "2026-12-20T01:10:00Z",
                "blocking": True,
                "status": "open",
            }
        ]
        store.save_product_mold(v2_mold)

        store.set_live_release(
            "prod-iso",
            {"version": "1.0.0", "order_id": "ord-v1", "product_id": "prod-iso"},
        )
        store.save_discovered_tool_catalog(
            "ord-v1",
            [{"name": "v1_tool", "description": "Live v1 tool", "input_schema": {"type": "object"}}],
            product_id="prod-iso",
            role="app",
        )
        store.save_discovered_tool_catalog(
            "ord-v2-unreleased",
            [{"name": "v2_only_tool", "description": "Unreleased v2 tool", "input_schema": {"type": "object"}}],
            product_id="prod-iso",
            role="app",
        )

        seen_prompts: list[str] = []

        def _http_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            seen_prompts.append(body["messages"][-1]["content"])
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-4o-mini",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"action": "finish", "status": "handled", "summary": "Used v1 mold"}
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0001},
                },
            )

        cfg = RuntimeConfig(
            model_openai_base_url="https://openrouter.ai/api/v1",
            model_api_key=FAKE_MODEL_KEY,
            model_id="openai/gpt-4o-mini",
            model_input_usd_per_1m=0.15,
            model_output_usd_per_1m=0.60,
            model_max_output_tokens=2048,
            budget_usd=2.50,
            workdir=tmp_path / "work",
            database_path=tmp_path / "isolation_del.sqlite3",
        )
        client = ModelClient.from_runtime_config(
            cfg,
            providers=build_runtime_providers(cfg),
            http_client_factory=_mock_http_factory(_http_handler),
        )
        handler = ModelDomainDeliveryHandler(
            store=store,
            registry=reg,
            model_client=client,
            provider="openai",
            model="openai/gpt-4o-mini",
            cost_estimator=make_conservative_cost_estimator(
                input_usd_per_1m=0.15, output_usd_per_1m=0.60, max_output_tokens=2048
            ),
        )
        dispatcher = build_domain_delivery_dispatcher(
            store=store,
            registry=reg,
            default_handler=handler,
            handlers={
                "custom.explicit": lambda _gw, rel, _req, _vn, _pl: {
                    "status": "handled",
                    "summary": f"Explicit handler on {rel['version']}",
                }
            },
        )
        monkeypatch.setattr("app.handlers.delivery_dispatcher", dispatcher)

        # Explicit registered handler takes precedence over default_handler.
        res_explicit = deliver(
            product_id="prod-iso",
            request_id="req-exp-1",
            kind="custom.explicit",
            virtual_now="2026-12-20T01:15:00Z",
            payload={},
        )
        assert res_explicit == {
            "request_id": "req-exp-1",
            "status": "handled",
            "served_by_version": "1.0.0",
            "summary": "Explicit handler on 1.0.0",
        }
        assert seen_prompts == []

        # Default handler uses ord-v1's ready mold & v1_tool, never unreleased v2!
        res_default = deliver(
            product_id="prod-iso",
            request_id="req-iso-1",
            kind="ticket.created",
            virtual_now="2026-12-20T01:16:00Z",
            payload={"ticket_id": "t-1"},
        )
        assert res_default["status"] == "handled"
        assert res_default["served_by_version"] == "1.0.0"
        assert len(seen_prompts) == 1
        assert "Serve live v1 cleanly" in seen_prompts[0]
        assert "v1_tool" in seen_prompts[0]
        assert "UNRELEASED V2 SHOULD NOT BE USED" not in seen_prompts[0]
        assert "v2_only_tool" not in seen_prompts[0]
    finally:
        reg.clear()


def test_model_delivery_transient_transport_retry_and_budget_exhaustion(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "retry_budget_del.sqlite3")
    reg = OrderRuntimeRegistry()
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr("app.handlers.runtime_state", reg)

    try:
        submit_order(
            order_id="ord-rb",
            run_id="run-rb",
            kind="new_product",
            client_name="Larkspur",
            request_text="Tickets",
            world={"mcp_url": FAKE_MCP_URL, "app_token": FAKE_APP_TOKEN},
            virtual_now="2026-12-20T01:00:00Z",
            product_id="prod-rb",
        )
        store.save_product_mold(_valid_mold("prod-rb", "ord-rb", 1))
        store.set_live_release(
            "prod-rb",
            {"version": "1.0.0", "order_id": "ord-rb", "product_id": "prod-rb", "mold_version": 1},
        )
        store.save_discovered_tool_catalog(
            "ord-rb",
            [{"name": "helpdesk_reply", "description": "Reply", "input_schema": {"type": "object"}}],
            product_id="prod-rb",
            role="app",
        )

        # 1. Persistent transient 503 fails cleanly as Transport failure (retryable, not falsely handled).
        def _always_503(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text=f"Service down {FAKE_MODEL_KEY}")

        cfg = RuntimeConfig(
            model_openai_base_url="https://openrouter.ai/api/v1",
            model_api_key=FAKE_MODEL_KEY,
            model_id="openai/gpt-4o-mini",
            model_input_usd_per_1m=0.15,
            model_output_usd_per_1m=0.60,
            model_max_output_tokens=2048,
            budget_usd=0.0001,
            workdir=tmp_path / "work",
            database_path=tmp_path / "retry_budget_del.sqlite3",
        )
        client_503 = ModelClient.from_runtime_config(
            cfg,
            providers=build_runtime_providers(cfg),
            http_client_factory=_mock_http_factory(_always_503),
        )
        disp_503 = build_domain_delivery_dispatcher(
            store=store,
            registry=reg,
            default_handler=ModelDomainDeliveryHandler(
                store=store,
                registry=reg,
                model_client=client_503,
                provider="openai",
                model="openai/gpt-4o-mini",
                cost_estimator=lambda _ctx: 0.00001,
            ),
        )
        monkeypatch.setattr("app.handlers.delivery_dispatcher", disp_503)

        res_503 = deliver(
            product_id="prod-rb",
            request_id="req-503",
            kind="ticket.created",
            virtual_now="2026-12-20T01:20:00Z",
            payload={},
        )
        assert res_503["status"] == "rejected"
        assert res_503["summary"].startswith("Transport failure:")
        assert FAKE_MODEL_KEY not in res_503["summary"]
        assert store.get_delivery("req-503")["status"] == "in_flight"

        # 2. Exceeding budget_usd fails closed (status=rejected) without calling HTTP.
        called_http = False

        def _should_not_run(_req: httpx.Request) -> httpx.Response:
            nonlocal called_http
            called_http = True
            raise AssertionError("Should not invoke HTTP when over budget")

        client_budget = ModelClient.from_runtime_config(
            cfg,
            providers=build_runtime_providers(cfg),
            http_client_factory=_mock_http_factory(_should_not_run),
        )
        disp_budget = build_domain_delivery_dispatcher(
            store=store,
            registry=reg,
            default_handler=ModelDomainDeliveryHandler(
                store=store,
                registry=reg,
                model_client=client_budget,
                provider="openai",
                model="openai/gpt-4o-mini",
                cost_estimator=lambda _ctx: 0.50,
            ),
        )
        monkeypatch.setattr("app.handlers.delivery_dispatcher", disp_budget)

        res_budget = deliver(
            product_id="prod-rb",
            request_id="req-budget",
            kind="ticket.created",
            virtual_now="2026-12-20T01:21:00Z",
            payload={},
        )
        assert res_budget["status"] == "rejected"
        assert called_http is False
    finally:
        reg.clear()
