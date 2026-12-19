from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Any
from unittest.mock import patch

import mcp.types as mcp_types
import pytest

from app.handlers import submit_order
from app.order_store import OrderStore
from app.services.domain_gateway import (
    DomainGatewayConfigError,
    DomainGatewayError,
    DomainGatewayValidationError,
    DomainToolGateway,
    create_app_mcp_client,
    create_domain_gateway_for_order,
    create_factory_mcp_client,
    create_world_discovery_bridge_for_order,
)
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.world_discovery import AsyncBridge
from app.services.world_mcp import (
    FACTORY_ONLY_TOOLS,
    ROLE_APP,
    ROLE_FACTORY,
    WorldMcpClient,
)


FAKE_MCP_URL = "https://simhours.example.test/api/mcp/world"
FAKE_APP_URL = "https://simhours.example.test/api/mcp/app-override"
FAKE_FACTORY_TOKEN = "swfactory.v1.secret-factory-gateway-111"
FAKE_APP_TOKEN = "swapp.v1.secret-app-gateway-222"
FAKE_WEBHOOK_SECRET = "whsec_c2VjcmV0LXdlYmhvb2stZ2F0ZXdheS0zMzM="
FAKE_EXTRA_SECRET = "sk-extra-gateway-secret-44445555"


def _make_tool(
    name: str,
    *,
    description: str = "Domain tool",
    input_schema: dict[str, Any] | None = None,
) -> mcp_types.Tool:
    return mcp_types.Tool(
        name=name,
        description=description,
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


class _FakeMcpSession:
    def __init__(
        self,
        *,
        tools: list[mcp_types.Tool],
        call_handler: Any = None,
    ) -> None:
        self.tools = list(tools)
        self.call_handler = call_handler
        self.list_count = 0
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    async def initialize(self) -> None:
        return None

    async def list_tools(
        self, *, params: mcp_types.PaginatedRequestParams | None = None
    ) -> mcp_types.ListToolsResult:
        self.list_count += 1
        return mcp_types.ListToolsResult(tools=self.tools, nextCursor=None)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> mcp_types.CallToolResult:
        self.calls.append((name, arguments))
        if self.call_handler is None:
            raise AssertionError(f"Unexpected call_tool({name!r})")
        out = self.call_handler(name, arguments)
        if asyncio.iscoroutine(out):
            return await out
        return out


def _session_factory_for(session: _FakeMcpSession, seen_auth: list[tuple[str, str]] | None = None):
    @asynccontextmanager
    async def _factory(mcp_url: str, token: str):
        if seen_auth is not None:
            seen_auth.append((mcp_url, token))
        yield session

    return _factory


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    runtime_state.clear()
    db_path = tmp_path / "domain_gateway.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)
    yield store, runtime_state
    runtime_state.clear()


class TestRuntimeTokenAccessors:
    def test_lifecycle_gating_for_factory_and_app_tokens(self) -> None:
        reg = OrderRuntimeRegistry()
        reg.register(
            "ord-1",
            factory_token=FAKE_FACTORY_TOKEN,
            app_token=FAKE_APP_TOKEN,
            webhook_secret=FAKE_WEBHOOK_SECRET,
        )

        # ACTIVE lifecycle returns both tokens.
        assert reg.get_factory_token("ord-1") == FAKE_FACTORY_TOKEN
        assert reg.get_app_token("ord-1") == FAKE_APP_TOKEN
        assert reg.get_webhook_secret("ord-1") == FAKE_WEBHOOK_SECRET

        # Missing / invalid order IDs return None safely.
        assert reg.get_factory_token("missing") is None
        assert reg.get_app_token("missing") is None
        assert reg.get_factory_token("   ") is None
        assert reg.get_app_token(None) is None  # type: ignore[arg-type]

        # COMPLETED with retain_live_secrets=True clears factory_token but keeps app_token.
        reg.mark_completed("ord-1", retain_live_secrets=True)
        assert reg.get_factory_token("ord-1") is None
        assert reg.get_app_token("ord-1") == FAKE_APP_TOKEN
        assert reg.get_webhook_secret("ord-1") == FAKE_WEBHOOK_SECRET

        # COMPLETED with retain_live_secrets=False clears both tokens.
        reg.register(
            "ord-2",
            factory_token=FAKE_FACTORY_TOKEN,
            app_token=FAKE_APP_TOKEN,
        )
        reg.mark_completed("ord-2", retain_live_secrets=False)
        assert reg.get_factory_token("ord-2") is None
        assert reg.get_app_token("ord-2") is None

        # FAILED lifecycle blocks both tokens even if clear_all_secrets=False.
        reg.register(
            "ord-3",
            factory_token=FAKE_FACTORY_TOKEN,
            app_token=FAKE_APP_TOKEN,
        )
        reg.mark_failed("ord-3", clear_all_secrets=False)
        assert reg.get_factory_token("ord-3") is None
        assert reg.get_app_token("ord-3") is None

        # Default FAILED + cleanup purge secrets.
        reg.register(
            "ord-4",
            factory_token=FAKE_FACTORY_TOKEN,
            app_token=FAKE_APP_TOKEN,
        )
        reg.mark_failed("ord-4")
        assert reg.get_factory_token("ord-4") is None
        assert reg.get_app_token("ord-4") is None
        reg.cleanup("ord-1")
        assert reg.get_app_token("ord-1") is None


class TestOrderScopedClientConstruction:
    def test_creates_distinct_role_clients_from_order_without_persisting_secrets(
        self, isolated_env
    ) -> None:
        store, reg = isolated_env
        submit_order(
            order_id="ord-lark-1",
            run_id="run-1",
            kind="new_product",
            client_name="Larkspur Pantry",
            request_text="Automate pantry operations.",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
                "webhook_secret": FAKE_WEBHOOK_SECRET,
            },
            virtual_now="2026-12-18T14:00:00Z",
            product_id="prod-lark-1",
        )

        # Ensure SQLite never persisted tokens.
        persisted_world = store.get("ord-lark-1")["world"]
        assert persisted_world == {"mcp_url": FAKE_MCP_URL}

        factory_auth: list[tuple[str, str]] = []
        app_auth: list[tuple[str, str]] = []
        factory_session = _FakeMcpSession(tools=[_make_tool("view")])
        app_session = _FakeMcpSession(tools=[_make_tool("orders_get")])

        factory_client = create_factory_mcp_client(
            "ord-lark-1",
            store=store,
            registry=reg,
            session_factory=_session_factory_for(factory_session, factory_auth),
        )
        app_client = create_app_mcp_client(
            "ord-lark-1",
            store=store,
            registry=reg,
            mcp_url=FAKE_APP_URL,
            session_factory=_session_factory_for(app_session, app_auth),
        )

        assert factory_client.role == ROLE_FACTORY
        assert app_client.role == ROLE_APP
        assert FAKE_FACTORY_TOKEN not in repr(factory_client)
        assert FAKE_APP_TOKEN not in repr(app_client)

        assert [t["name"] for t in asyncio.run(factory_client.list_tools())] == ["view"]
        assert [t["name"] for t in asyncio.run(app_client.list_tools())] == ["orders_get"]
        assert factory_auth == [(FAKE_MCP_URL, FAKE_FACTORY_TOKEN)]
        assert app_auth == [(FAKE_APP_URL, FAKE_APP_TOKEN)]

        # After completion, factory client fails closed while app client still works.
        reg.mark_completed("ord-lark-1", retain_live_secrets=True)
        with pytest.raises(DomainGatewayConfigError, match="factory_token"):
            create_factory_mcp_client("ord-lark-1", store=store, registry=reg)
        live_app = create_app_mcp_client("ord-lark-1", store=store, registry=reg)
        assert live_app.role == ROLE_APP
        assert live_app.mcp_url == FAKE_MCP_URL

    def test_preserves_http_client_factory_injection(self, isolated_env) -> None:
        store, reg = isolated_env
        submit_order(
            order_id="ord-http-fact",
            run_id="run-hf",
            kind="new_product",
            client_name="Larkspur",
            request_text="Check http client injection",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
            },
            virtual_now="2026-12-18T14:00:00Z",
        )

        seen_headers: list[dict[str, str]] = []
        session = _FakeMcpSession(tools=[_make_tool("helpdesk_list")])

        class _FakeHttpClient:
            def __init__(self, headers: dict[str, str]) -> None:
                seen_headers.append(dict(headers))

            async def __aenter__(self) -> "_FakeHttpClient":
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        @asynccontextmanager
        async def _fake_streamable_http_client(url: str, *, http_client: Any = None):
            yield ("r", "w")

        @asynccontextmanager
        async def _fake_client_session(read_stream: Any, write_stream: Any):
            yield session

        app_client = create_app_mcp_client(
            "ord-http-fact",
            store=store,
            registry=reg,
            http_client_factory=lambda hdrs: _FakeHttpClient(hdrs),
        )

        async def _run():
            with (
                patch("app.services.world_mcp.streamable_http_client", _fake_streamable_http_client),
                patch("app.services.world_mcp.ClientSession", _fake_client_session),
            ):
                return await app_client.list_tools()

        tools = asyncio.run(_run())
        assert [t["name"] for t in tools] == ["helpdesk_list"]
        assert seen_headers == [{"Authorization": f"Bearer {FAKE_APP_TOKEN}"}]

    def test_missing_order_missing_url_and_no_token_fallback(self, isolated_env) -> None:
        store, reg = isolated_env

        with pytest.raises(DomainGatewayConfigError, match="not found"):
            create_factory_mcp_client("missing-ord", store=store, registry=reg)

        with pytest.raises(DomainGatewayConfigError, match="not found"):
            create_app_mcp_client("missing-ord", store=store, registry=reg)

        # Order missing mcp_url fails closed.
        store.create_if_absent(
            "ord-no-url",
            {
                "order_id": "ord-no-url",
                "world": {"env": "test"},
            },
        )
        reg.register(
            "ord-no-url",
            factory_token=FAKE_FACTORY_TOKEN,
            app_token=FAKE_APP_TOKEN,
        )
        with pytest.raises(DomainGatewayConfigError, match="mcp_url"):
            create_factory_mcp_client("ord-no-url", store=store, registry=reg)
        with pytest.raises(DomainGatewayConfigError, match="mcp_url"):
            create_app_mcp_client("ord-no-url", store=store, registry=reg)

        # Factory-only order does NOT fall back to factory_token for app client!
        submit_order(
            order_id="ord-factory-only",
            run_id="run-fo",
            kind="new_product",
            client_name="Halden",
            request_text="Factory only",
            world={"mcp_url": FAKE_MCP_URL, "factory_token": FAKE_FACTORY_TOKEN},
            virtual_now="2026-12-18T14:00:00Z",
        )
        with pytest.raises(DomainGatewayConfigError, match="App token"):
            create_app_mcp_client("ord-factory-only", store=store, registry=reg)

        # WorldDiscoveryBridge creation supports optional app_client when app_token missing.
        with create_world_discovery_bridge_for_order(
            "ord-factory-only",
            store=store,
            registry=reg,
            factory_session_factory=_session_factory_for(
                _FakeMcpSession(
                    tools=[_make_tool("view")],
                    call_handler=lambda n, a: _make_call_result(
                        structured_content={"brief": "Halden", "people": []}
                    ),
                )
            ),
        ) as bridge:
            assert bridge.app_client is None
            assert bridge.view()["brief"] == "Halden"

        # App-only context never falls back to app_token for factory client.
        submit_order(
            order_id="ord-app-only",
            run_id="run-ao",
            kind="new_product",
            client_name="AppOnly",
            request_text="App only",
            world={"mcp_url": FAKE_MCP_URL, "app_token": FAKE_APP_TOKEN},
            virtual_now="2026-12-18T14:00:00Z",
        )
        with pytest.raises(DomainGatewayConfigError, match="factory_token"):
            create_factory_mcp_client("ord-app-only", store=store, registry=reg)


class TestDomainToolGateway:
    def test_rejects_factory_role_client_and_factory_only_tools(self) -> None:
        factory_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_session_factory_for(_FakeMcpSession(tools=[])),
        )
        with pytest.raises(DomainGatewayConfigError, match="role='app'"):
            DomainToolGateway(factory_client)

        app_session = _FakeMcpSession(
            tools=[_make_tool("view"), _make_tool("orders_get")]
        )
        app_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(app_session),
        )

        with pytest.raises(DomainGatewayValidationError, match="Factory-only"):
            DomainToolGateway(app_client, allowed_tools=["orders_get", "view"])

        with DomainToolGateway(app_client) as gw:
            assert FAKE_APP_TOKEN not in repr(gw)
            assert FAKE_APP_TOKEN not in str(gw)
            for factory_tool in sorted(FACTORY_ONLY_TOOLS):
                with pytest.raises(DomainGatewayValidationError, match="forbidden"):
                    asyncio.run(gw.call_tool(factory_tool, {}))
                with pytest.raises(DomainGatewayValidationError, match="forbidden"):
                    gw.call_tool_sync(factory_tool, {})
        assert app_session.calls == []

    def test_allowlist_and_pre_discovery_and_jsonschema_validation(self) -> None:
        session = _FakeMcpSession(
            tools=[
                _make_tool(
                    "orders_get",
                    input_schema={
                        "type": "object",
                        "properties": {"order_id": {"type": "string", "minLength": 1}},
                        "required": ["order_id"],
                        "additionalProperties": False,
                    },
                ),
                _make_tool("payments_refund"),
            ],
            call_handler=lambda name, args: _make_call_result(
                structured_content={"order_id": args["order_id"], "status": "packed"}
            ),
        )
        app_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )

        with DomainToolGateway(app_client, allowed_tools=["orders_get"]) as gw:
            assert app_client.get_catalog() is None

            # Allowlist blocks permitted-by-server tool not in allowlist before any MCP call.
            with pytest.raises(DomainGatewayValidationError, match="allowlist"):
                gw.call_tool_sync("payments_refund", {})
            assert session.list_count == 0

            # First allowed call triggers catalog discovery before WorldMcpClient.call_tool().
            with pytest.raises(DomainGatewayValidationError, match="schema"):
                gw.call_tool_sync("orders_get", {"wrong_key": "x"})
            assert session.list_count == 1
            assert session.calls == []

            res = gw.call_tool_sync("orders_get", {"order_id": "ord-99"})
            assert res == {
                "tool": "orders_get",
                "role": ROLE_APP,
                "trusted": False,
                "data": {"order_id": "ord-99", "status": "packed"},
                "text": None,
            }
            # Catalog cached after first discovery.
            assert session.list_count == 1
            assert session.calls == [("orders_get", {"order_id": "ord-99"})]

            # Async call_tool and discover_tools also work cleanly.
            tools = asyncio.run(gw.discover_tools())
            assert [t["name"] for t in tools] == ["orders_get", "payments_refund"]
            assert all(t["trusted"] is False for t in tools)
            async_res = asyncio.run(gw.call_tool("orders_get", {"order_id": "ord-100"}))
            assert async_res["trusted"] is False
            assert async_res["data"]["order_id"] == "ord-100"

    def test_enforces_trusted_false_and_redacts_all_secrets(
        self, isolated_env, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        store, reg = isolated_env
        submit_order(
            order_id="ord-sec-1",
            run_id="run-sec",
            kind="new_product",
            client_name="Larkspur",
            request_text="Check redaction",
            world={
                "mcp_url": FAKE_MCP_URL,
                "factory_token": FAKE_FACTORY_TOKEN,
                "app_token": FAKE_APP_TOKEN,
                "webhook_secret": FAKE_WEBHOOK_SECRET,
            },
            virtual_now="2026-12-18T14:00:00Z",
        )

        # 1. Response exposing factory_token or webhook_secret must fail without leaking.
        session = _FakeMcpSession(
            tools=[_make_tool("helpdesk_read")],
            call_handler=lambda name, args: _make_call_result(
                structured_content={
                    "body": f"leaked {FAKE_FACTORY_TOKEN} and {FAKE_WEBHOOK_SECRET}"
                }
            ),
        )
        with create_domain_gateway_for_order(
            "ord-sec-1",
            store=store,
            registry=reg,
            session_factory=_session_factory_for(session),
        ) as gw:
            assert FAKE_APP_TOKEN not in repr(gw)
            assert FAKE_FACTORY_TOKEN not in repr(gw)
            assert FAKE_WEBHOOK_SECRET not in repr(gw)

            with pytest.raises(DomainGatewayError, match="credential material") as exc_info:
                gw.call_tool_sync("helpdesk_read", {})
            assert FAKE_FACTORY_TOKEN not in str(exc_info.value)
            assert FAKE_APP_TOKEN not in str(exc_info.value)
            assert FAKE_WEBHOOK_SECRET not in str(exc_info.value)

        # 2. Tool error containing extra_secrets & app_token is redacted in errors and logs.
        err_session = _FakeMcpSession(
            tools=[_make_tool("helpdesk_read")],
            call_handler=lambda name, args: _make_call_result(
                text=f"Failed with {FAKE_APP_TOKEN} and {FAKE_EXTRA_SECRET}",
                is_error=True,
            ),
        )
        app_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(err_session),
        )
        with DomainToolGateway(app_client, extra_secrets=(FAKE_EXTRA_SECRET,)) as gw_err:
            assert FAKE_EXTRA_SECRET not in str(gw_err)
            with pytest.raises(DomainGatewayError) as err_exc:
                asyncio.run(gw_err.call_tool("helpdesk_read", {}))
            assert FAKE_APP_TOKEN not in str(err_exc.value)
            assert FAKE_EXTRA_SECRET not in str(err_exc.value)

        # 3. Attempting to smuggle trusted=True from WorldMcpClient output is rejected.
        forged_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(_FakeMcpSession(tools=[_make_tool("orders_get")])),
        )
        asyncio.run(forged_client.list_tools())
        with DomainToolGateway(forged_client) as gw_forged:
            with patch.object(
                forged_client,
                "call_tool",
                return_value={
                    "tool": "orders_get",
                    "role": ROLE_APP,
                    "trusted": True,
                    "data": {"ok": True},
                    "text": None,
                },
            ):
                with pytest.raises(DomainGatewayError, match="trusted=False"):
                    asyncio.run(gw_forged.call_tool("orders_get", {}))

        assert FAKE_APP_TOKEN not in caplog.text
        assert FAKE_FACTORY_TOKEN not in caplog.text
        assert FAKE_WEBHOOK_SECRET not in caplog.text
        assert FAKE_EXTRA_SECRET not in caplog.text

    def test_sync_timeout_active_loop_protection_and_bridge_cleanup(self) -> None:
        async def _slow_handler(name: str, args: dict[str, Any] | None) -> mcp_types.CallToolResult:
            await asyncio.sleep(2.0)
            return _make_call_result(structured_content={"ok": True})

        session = _FakeMcpSession(
            tools=[_make_tool("orders_get")],
            call_handler=_slow_handler,
        )
        app_client = WorldMcpClient(
            FAKE_MCP_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )

        # Shared AsyncBridge is NOT closed by gateway.close().
        shared_bridge = AsyncBridge()
        try:
            with DomainToolGateway(
                app_client,
                bridge=shared_bridge,
                call_timeout_s=0.05,
            ) as gw_shared:
                # Active running event loop blocks sync call cleanly.
                async def _from_running_loop() -> None:
                    with pytest.raises(DomainGatewayError, match="running asyncio event loop"):
                        gw_shared.call_tool_sync("orders_get", {})

                asyncio.run(_from_running_loop())

                # Timeout cancels slow call safely.
                with pytest.raises(DomainGatewayError, match="timed out"):
                    gw_shared.call_tool_sync("orders_get", {})

            assert shared_bridge.is_closed is False
        finally:
            shared_bridge.close()

        # Owned bridge closes cleanly and rejects calls after close().
        gw_owned = DomainToolGateway(app_client)
        assert gw_owned._bridge.is_closed is False
        gw_owned.close()
        assert gw_owned._bridge.is_closed is True
        with pytest.raises(DomainGatewayError, match="closed"):
            gw_owned.call_tool_sync("orders_get", {})
        with pytest.raises(DomainGatewayError, match="closed"):
            asyncio.run(gw_owned.call_tool("orders_get", {}))
