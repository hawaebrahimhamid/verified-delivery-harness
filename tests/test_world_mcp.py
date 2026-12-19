from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Any
from unittest.mock import patch

import httpx2
import mcp.types as mcp_types
import pytest

from app.services.world_mcp import (
    FACTORY_ONLY_TOOLS,
    ROLE_APP,
    ROLE_FACTORY,
    WorldMcpClient,
    WorldMcpConfigError,
    WorldMcpResponseError,
    WorldMcpRoleError,
    WorldMcpToolError,
    WorldMcpValidationError,
    normalize_tool_metadata,
)


FAKE_FACTORY_TOKEN = "swfactory.v1.secret-factory-token-9999"
FAKE_APP_TOKEN = "swapp.v1.secret-app-token-8888"
FAKE_URL = "https://simhours.example.test/api/mcp/world"


def _make_tool(
    name: str,
    *,
    description: str = "A tool",
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    title: str | None = None,
) -> mcp_types.Tool:
    return mcp_types.Tool(
        name=name,
        title=title,
        description=description,
        inputSchema=input_schema
        if input_schema is not None
        else {"type": "object", "properties": {}, "additionalProperties": False},
        outputSchema=output_schema,
    )


def _make_list_tools_result(
    tools: list[mcp_types.Tool],
    *,
    next_cursor: str | None = None,
) -> mcp_types.ListToolsResult:
    return mcp_types.ListToolsResult(tools=tools, nextCursor=next_cursor)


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


class _FakeSession:
    def __init__(
        self,
        *,
        list_pages: list[Any] | None = None,
        call_handler: Any = None,
    ) -> None:
        self.list_pages = list(list_pages or [])
        self.list_calls: list[Any] = []
        self.call_handler = call_handler
        self.tool_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.initialized = False

    async def initialize(self) -> None:
        self.initialized = True

    async def list_tools(
        self, *, params: mcp_types.PaginatedRequestParams | None = None
    ) -> Any:
        self.list_calls.append(params)
        if not self.list_pages:
            return _make_list_tools_result([])
        page = self.list_pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        self.tool_calls.append((name, arguments))
        if self.call_handler is None:
            raise AssertionError("Unexpected call_tool invocation")
        result = self.call_handler(name, arguments)
        if asyncio.iscoroutine(result):
            return await result
        return result


def _session_factory_for(session: _FakeSession):
    @asynccontextmanager
    async def _factory(mcp_url: str, token: str):
        yield session

    return _factory


class TestWorldMcpConfigAndNormalization:
    def test_validates_config_inputs(self) -> None:
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient("ftp://simhours.example.test/mcp", FAKE_APP_TOKEN, ROLE_APP)
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient("https:///missing-host", FAKE_APP_TOKEN, ROLE_APP)
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient(FAKE_URL, "   ", ROLE_APP)
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient(FAKE_URL, FAKE_APP_TOKEN, "admin")
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient(FAKE_URL, FAKE_APP_TOKEN, ROLE_APP, timeout_s=0)
        with pytest.raises(WorldMcpConfigError):
            WorldMcpClient(FAKE_URL, FAKE_APP_TOKEN, ROLE_APP, sse_read_timeout_s=-1)

    def test_repr_and_str_redact_token(self) -> None:
        client = WorldMcpClient(FAKE_URL, FAKE_FACTORY_TOKEN, ROLE_FACTORY)
        assert FAKE_FACTORY_TOKEN not in repr(client)
        assert FAKE_FACTORY_TOKEN not in str(client)
        assert ROLE_FACTORY in repr(client)

    def test_normalize_tool_metadata_marks_untrusted_and_detaches(self) -> None:
        schema = {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        }
        raw = _make_tool(
            "orders_get",
            title="Get Order",
            description="Fetch an order",
            input_schema=schema,
            output_schema={"type": "object"},
        )
        normalized = normalize_tool_metadata(raw)
        assert normalized["name"] == "orders_get"
        assert normalized["title"] == "Get Order"
        assert normalized["description"] == "Fetch an order"
        assert normalized["trusted"] is False
        assert normalized["input_schema"] == schema
        assert normalized["output_schema"] == {"type": "object"}

        normalized["input_schema"]["properties"]["order_id"]["type"] = "integer"
        assert schema["properties"]["order_id"]["type"] == "string"

    def test_normalize_tool_metadata_rejects_nul_and_forbidden_keys(self) -> None:
        with pytest.raises(WorldMcpResponseError):
            normalize_tool_metadata({"name": "bad\x00tool", "inputSchema": {"type": "object"}})

        with pytest.raises(WorldMcpResponseError):
            normalize_tool_metadata(
                {
                    "name": "bad_schema",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"api_key": {"type": "string"}},
                    },
                }
            )


class TestWorldMcpConnection:
    def test_http_client_factory_receives_bearer_header_and_initializes_session(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeAsyncHttpClient:
            def __init__(self, headers: dict[str, str]) -> None:
                captured["headers"] = dict(headers)

            async def __aenter__(self) -> "_FakeAsyncHttpClient":
                captured["entered"] = True
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                captured["exited"] = True

        session = _FakeSession(
            list_pages=[_make_list_tools_result([_make_tool("helpdesk_list_tickets")])]
        )

        @asynccontextmanager
        async def _fake_streamable_http_client(
            url: str,
            *,
            http_client: Any = None,
        ):
            captured["url"] = url
            captured["http_client"] = http_client
            yield ("read", "write")

        @asynccontextmanager
        async def _fake_client_session(read_stream: Any, write_stream: Any):
            captured["streams"] = (read_stream, write_stream)
            yield session

        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            http_client_factory=lambda hdrs: _FakeAsyncHttpClient(hdrs),
        )

        async def _run() -> list[dict[str, Any]]:
            with (
                patch("app.services.world_mcp.streamable_http_client", _fake_streamable_http_client),
                patch("app.services.world_mcp.ClientSession", _fake_client_session),
            ):
                return await client.list_tools()

        tools = asyncio.run(_run())
        assert [tool["name"] for tool in tools] == ["helpdesk_list_tickets"]
        assert captured["url"] == FAKE_URL
        assert captured["headers"] == {"Authorization": f"Bearer {FAKE_APP_TOKEN}"}
        assert captured["entered"] is True
        assert captured["exited"] is True
        assert session.initialized is True

    def test_default_http_client_configures_explicit_httpx2_timeout(self) -> None:
        captured: dict[str, Any] = {}

        class _CapturingAsyncClient:
            def __init__(self, *, headers: dict[str, str], timeout: httpx2.Timeout) -> None:
                captured["headers"] = dict(headers)
                captured["timeout"] = timeout

            async def __aenter__(self) -> "_CapturingAsyncClient":
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        session = _FakeSession(
            list_pages=[_make_list_tools_result([_make_tool("view")])]
        )

        @asynccontextmanager
        async def _fake_streamable_http_client(url: str, *, http_client: Any = None):
            yield ("read", "write")

        @asynccontextmanager
        async def _fake_client_session(read_stream: Any, write_stream: Any):
            yield session

        client = WorldMcpClient(
            FAKE_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            timeout_s=12.5,
            sse_read_timeout_s=45.0,
        )

        async def _run() -> list[dict[str, Any]]:
            with (
                patch("app.services.world_mcp.httpx2.AsyncClient", _CapturingAsyncClient),
                patch("app.services.world_mcp.streamable_http_client", _fake_streamable_http_client),
                patch("app.services.world_mcp.ClientSession", _fake_client_session),
            ):
                return await client.list_tools()

        tools = asyncio.run(_run())
        assert [tool["name"] for tool in tools] == ["view"]
        assert captured["headers"] == {"Authorization": f"Bearer {FAKE_FACTORY_TOKEN}"}
        assert isinstance(captured["timeout"], httpx2.Timeout)
        assert captured["timeout"].connect == 12.5
        assert captured["timeout"].read == 45.0


class TestWorldMcpListTools:
    def test_list_tools_paginates_with_next_cursor(self) -> None:
        session = _FakeSession(
            list_pages=[
                _make_list_tools_result(
                    [_make_tool("orders_get"), _make_tool("orders_list")],
                    next_cursor="cursor-page-2",
                ),
                _make_list_tools_result(
                    [_make_tool("payments_refund")],
                    next_cursor=None,
                ),
            ]
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )

        tools = asyncio.run(client.list_tools())
        assert [tool["name"] for tool in tools] == [
            "orders_get",
            "orders_list",
            "payments_refund",
        ]
        assert session.list_calls[0] is None
        assert isinstance(session.list_calls[1], mcp_types.PaginatedRequestParams)
        assert session.list_calls[1].cursor == "cursor-page-2"
        catalog = client.get_catalog()
        assert catalog is not None
        assert set(catalog.keys()) == {"orders_get", "orders_list", "payments_refund"}

    def test_list_tools_rejects_repeated_cursor_and_duplicate_tool_names(self) -> None:
        repeated_cursor_session = _FakeSession(
            list_pages=[
                _make_list_tools_result([_make_tool("orders_get")], next_cursor="c1"),
                _make_list_tools_result([_make_tool("orders_list")], next_cursor="c1"),
            ]
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(repeated_cursor_session),
        )
        with pytest.raises(WorldMcpResponseError, match="repeated next_cursor"):
            asyncio.run(client.list_tools())

        duplicate_tool_session = _FakeSession(
            list_pages=[
                _make_list_tools_result([_make_tool("orders_get")], next_cursor="c1"),
                _make_list_tools_result([_make_tool("orders_get")], next_cursor=None),
            ]
        )
        client_dup = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(duplicate_tool_session),
        )
        with pytest.raises(WorldMcpResponseError, match="duplicate tool"):
            asyncio.run(client_dup.list_tools())

    def test_list_tools_rejects_empty_or_non_string_cursor(self) -> None:
        session = _FakeSession(
            list_pages=[
                {
                    "tools": [
                        {"name": "orders_get", "inputSchema": {"type": "object"}}
                    ],
                    "nextCursor": "",
                }
            ]
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )
        with pytest.raises(WorldMcpResponseError, match="next_cursor"):
            asyncio.run(client.list_tools())


class TestWorldMcpCallTool:
    def test_call_tool_requires_discovered_catalog_and_enforces_role_separation(self) -> None:
        def _handler(name: str, arguments: dict[str, Any] | None) -> mcp_types.CallToolResult:
            return _make_call_result(structured_content={"ok": True})

        app_session = _FakeSession(
            list_pages=[
                _make_list_tools_result(
                    [
                        _make_tool("orders_get"),
                        _make_tool("view"),
                    ]
                )
            ],
            call_handler=_handler,
        )
        app_client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(app_session),
        )

        # Must run list_tools first
        with pytest.raises(WorldMcpValidationError, match="list_tools"):
            asyncio.run(app_client.call_tool("orders_get", {}))

        asyncio.run(app_client.list_tools())

        # App client cannot call factory-only tools even if returned in catalog
        for factory_tool in sorted(FACTORY_ONLY_TOOLS):
            with pytest.raises(WorldMcpRoleError):
                asyncio.run(app_client.call_tool(factory_tool, {}))

        # Unknown tool rejected
        with pytest.raises(WorldMcpValidationError, match="not present in the discovered"):
            asyncio.run(app_client.call_tool("nonexistent_tool", {}))

        # Factory client cannot call domain app tools
        factory_session = _FakeSession(
            list_pages=[
                _make_list_tools_result(
                    [
                        _make_tool("view"),
                        _make_tool("orders_get"),
                    ]
                )
            ],
            call_handler=_handler,
        )
        factory_client = WorldMcpClient(
            FAKE_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_session_factory_for(factory_session),
        )
        asyncio.run(factory_client.list_tools())
        with pytest.raises(WorldMcpRoleError):
            asyncio.run(factory_client.call_tool("orders_get", {}))

        res = asyncio.run(factory_client.call_tool("view", {}))
        assert res["tool"] == "view"
        assert res["role"] == ROLE_FACTORY
        assert res["trusted"] is False
        assert res["data"] == {"ok": True}

    def test_call_tool_validates_arguments_against_discovered_schema(self) -> None:
        session = _FakeSession(
            list_pages=[
                _make_list_tools_result(
                    [
                        _make_tool(
                            "orders_get",
                            input_schema={
                                "type": "object",
                                "properties": {
                                    "order_id": {"type": "string", "minLength": 1},
                                    "limit": {"type": "integer", "minimum": 1},
                                },
                                "required": ["order_id"],
                                "additionalProperties": False,
                            },
                        )
                    ]
                )
            ],
            call_handler=lambda n, a: _make_call_result(
                structured_content={"order_id": a["order_id"], "status": "open"}
            ),
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )
        asyncio.run(client.list_tools())

        with pytest.raises(WorldMcpValidationError, match="schema"):
            asyncio.run(client.call_tool("orders_get", {"limit": 5}))

        with pytest.raises(WorldMcpValidationError, match="schema"):
            asyncio.run(client.call_tool("orders_get", {"order_id": "ord-1", "extra": 1}))

        with pytest.raises(WorldMcpValidationError, match="Forbidden"):
            asyncio.run(client.call_tool("orders_get", {"order_id": "ord-1", "webhook_secret": "x"}))

        with pytest.raises(WorldMcpValidationError, match="NUL"):
            asyncio.run(client.call_tool("orders_get", {"order_id": "ord\x001"}))

        result = asyncio.run(client.call_tool("orders_get", {"order_id": "ord-1"}))
        assert result == {
            "tool": "orders_get",
            "role": ROLE_APP,
            "trusted": False,
            "data": {"order_id": "ord-1", "status": "open"},
            "text": None,
        }

    def test_call_tool_parses_json_text_and_plain_text_fallback(self) -> None:
        responses = [
            _make_call_result(text='{"ticket_id": "t-1", "priority": "high"}'),
            _make_call_result(text="Customer asked for earlier delivery."),
        ]
        session = _FakeSession(
            list_pages=[
                _make_list_tools_result(
                    [_make_tool("helpdesk_read"), _make_tool("policy_read")]
                )
            ],
            call_handler=lambda n, a: responses.pop(0),
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )
        asyncio.run(client.list_tools())

        json_res = asyncio.run(client.call_tool("helpdesk_read", {}))
        assert json_res["trusted"] is False
        assert json_res["data"] == {"ticket_id": "t-1", "priority": "high"}
        assert json_res["text"] == '{"ticket_id": "t-1", "priority": "high"}'

        text_res = asyncio.run(client.call_tool("policy_read", {}))
        assert text_res["trusted"] is False
        assert text_res["data"] is None
        assert text_res["text"] == "Customer asked for earlier delivery."

    def test_call_tool_is_error_and_secret_scrubbing(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        session = _FakeSession(
            list_pages=[_make_list_tools_result([_make_tool("orders_get")])],
            call_handler=lambda n, a: _make_call_result(
                text=f"Auth failed for Bearer {FAKE_APP_TOKEN}",
                is_error=True,
            ),
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )
        asyncio.run(client.list_tools())

        with pytest.raises(WorldMcpToolError) as exc_info:
            asyncio.run(client.call_tool("orders_get", {}))
        assert FAKE_APP_TOKEN not in str(exc_info.value)
        assert FAKE_APP_TOKEN not in caplog.text

    def test_response_exposing_token_raises_without_leaking(self) -> None:
        session = _FakeSession(
            list_pages=[_make_list_tools_result([_make_tool("orders_get")])],
            call_handler=lambda n, a: _make_call_result(
                structured_content={"leaked": FAKE_APP_TOKEN}
            ),
        )
        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_session_factory_for(session),
        )
        asyncio.run(client.list_tools())

        with pytest.raises(WorldMcpResponseError) as exc_info:
            asyncio.run(client.call_tool("orders_get", {}))
        assert FAKE_APP_TOKEN not in str(exc_info.value)


class TestWorldMcpErrorsAndCancellation:
    def test_timeout_and_exception_group_scrub_token(self) -> None:
        @asynccontextmanager
        async def _timeout_session(mcp_url: str, token: str):
            raise ExceptionGroup(
                "tg",
                [httpx2.ReadTimeout(f"timeout with {FAKE_APP_TOKEN}")],
            )
            yield  # pragma: no cover

        client = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_timeout_session,
        )
        with pytest.raises(WorldMcpToolError) as exc_info:
            asyncio.run(client.list_tools())
        assert FAKE_APP_TOKEN not in str(exc_info.value)
        assert "ReadTimeout" in str(exc_info.value)

    def test_cancelled_error_propagates_even_inside_exception_group(self) -> None:
        @asynccontextmanager
        async def _direct_cancel_session(mcp_url: str, token: str):
            raise asyncio.CancelledError()
            yield  # pragma: no cover

        client_direct = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_direct_cancel_session,
        )
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(client_direct.list_tools())

        @asynccontextmanager
        async def _grouped_cancel_session(mcp_url: str, token: str):
            raise BaseExceptionGroup(
                "tg",
                [asyncio.CancelledError()],
            )
            yield  # pragma: no cover

        client_grouped = WorldMcpClient(
            FAKE_URL,
            FAKE_APP_TOKEN,
            ROLE_APP,
            session_factory=_grouped_cancel_session,
        )
        with pytest.raises(BaseExceptionGroup) as exc_info:
            asyncio.run(client_grouped.list_tools())
        assert exc_info.value.subgroup(asyncio.CancelledError) is not None

    def test_transient_discovery_retries_401_403_stop_and_non_idempotent_tools_not_retried(
        self,
    ) -> None:
        from app.services.world_mcp import WorldMcpAuthError

        # 1. Safe discovery (list_tools + view + ask_person) retries transient 503/504.
        list_attempts = 0
        view_attempts = 0

        class _FlakyFactorySession:
            async def initialize(self) -> None:
                return None

            async def list_tools(self, *, params=None):
                nonlocal list_attempts
                list_attempts += 1
                if list_attempts == 1:
                    req = httpx2.Request("POST", FAKE_URL)
                    resp = httpx2.Response(503, request=req, headers={"Retry-After": "0"})
                    raise httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)
                return _make_list_tools_result(
                    [_make_tool("view"), _make_tool("ask_person"), _make_tool("mark_build_complete")]
                )

            async def call_tool(self, name: str, arguments=None):
                nonlocal view_attempts
                if name == "view":
                    view_attempts += 1
                    if view_attempts == 1:
                        req = httpx2.Request("POST", FAKE_URL)
                        resp = httpx2.Response(504, request=req)
                        raise httpx2.HTTPStatusError("504 Gateway Timeout", request=req, response=resp)
                    return _make_call_result(
                        structured_content={"brief": "Ok", "people": [], "virtual_now": "now"}
                    )
                if name == "mark_build_complete":
                    req = httpx2.Request("POST", FAKE_URL)
                    resp = httpx2.Response(503, request=req)
                    raise httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)
                raise AssertionError(name)

        @asynccontextmanager
        async def _flaky_sf(_url: str, _tok: str):
            yield _FlakyFactorySession()

        client = WorldMcpClient(
            FAKE_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_flaky_sf,
            max_transient_retries=2,
            retry_base_delay_s=0.0,
            retry_max_delay_s=0.0,
        )
        tools = asyncio.run(client.list_tools())
        assert list_attempts == 2
        assert [t["name"] for t in tools] == ["view", "ask_person", "mark_build_complete"]
        view_res = asyncio.run(client.call_tool("view", {}))
        assert view_attempts == 2
        assert view_res["data"]["brief"] == "Ok"

        # 2. Non-idempotent mark_build_complete must NOT be retried blindly on 503.
        mbc_attempts = 0

        @asynccontextmanager
        async def _mbc_sf(_url: str, _tok: str):
            nonlocal mbc_attempts
            mbc_attempts += 1
            yield _FlakyFactorySession()

        client_no_retry_post = WorldMcpClient(
            FAKE_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_mbc_sf,
            max_transient_retries=2,
            retry_base_delay_s=0.0,
            retry_max_delay_s=0.0,
        )
        asyncio.run(client_no_retry_post.list_tools())
        mbc_attempts = 0
        with pytest.raises(WorldMcpToolError):
            asyncio.run(client_no_retry_post.call_tool("mark_build_complete", {}))
        assert mbc_attempts == 1

        # 3. 401/403 stops immediately without retrying.
        auth_attempts = 0

        @asynccontextmanager
        async def _auth_sf(_url: str, _tok: str):
            nonlocal auth_attempts
            auth_attempts += 1
            req = httpx2.Request("POST", FAKE_URL)
            resp = httpx2.Response(403, request=req, text=f"Forbidden {FAKE_FACTORY_TOKEN}")
            raise httpx2.HTTPStatusError("403 Forbidden", request=req, response=resp)
            yield  # pragma: no cover

        auth_client = WorldMcpClient(
            FAKE_URL,
            FAKE_FACTORY_TOKEN,
            ROLE_FACTORY,
            session_factory=_auth_sf,
            max_transient_retries=2,
            retry_base_delay_s=0.0,
            retry_max_delay_s=0.0,
        )
        with pytest.raises(WorldMcpAuthError) as auth_err:
            asyncio.run(auth_client.list_tools())
        assert auth_attempts == 1
        assert auth_err.value.status_code == 403
        assert FAKE_FACTORY_TOKEN not in str(auth_err.value)
