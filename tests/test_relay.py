import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager

import anyio
import httpx2
import mcp.types as types
import pytest

import app.handlers as factory_handlers
from app.main import main as relay_main
from app.order_store import OrderStore, orders as default_orders
from app.policies.webhook import decode_webhook_secret
from app.relay import (
    DEFAULT_RELAY_WAIT_S,
    MAX_RELAY_REPLY_BYTES,
    RelayClient,
    RelayConfigError,
    RelayDispatcher,
    RelayResponseError,
    RelayToolError,
    RelayValidationError,
    RelayWorker,
    build_relay_worker,
    connect_to_relay,
    default_call_extractor,
    dispatch_factory_tool,
    dispatch_relay_webhook,
    load_relay_config,
    validate_relay_error,
    validate_relay_key,
    validate_relay_message_item,
    validate_relay_output,
    validate_relay_reply_arguments,
    validate_relay_url,
)
from app.services.webhook import WebhookService

TEST_RELAY_URL = "https://relay.example.com/api/mcp/relay"
TEST_RELAY_KEY = "swrelay.v1.test-relay-key-secret"


class FakeRelaySession:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.initialized = False

    async def initialize(self):
        self.initialized = True

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return await self.handler(name, arguments)


def _make_session_factory(handler, sessions=None):
    @asynccontextmanager
    async def _factory(relay_url, relay_key):
        session = FakeRelaySession(handler)
        if sessions is not None:
            sessions.append((relay_url, relay_key, session))
        yield session

    return _factory


def test_relay_config_validation_and_env_loading(monkeypatch):
    monkeypatch.setenv("SIMHOURS_RELAY_URL", TEST_RELAY_URL)
    monkeypatch.setenv("SIMHOURS_RELAY_KEY", TEST_RELAY_KEY)

    cfg = load_relay_config()
    assert cfg.relay_url == TEST_RELAY_URL
    assert cfg.relay_key == TEST_RELAY_KEY
    assert TEST_RELAY_KEY not in repr(cfg)

    client = RelayClient.from_env(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        }
    )
    assert client.relay_url == TEST_RELAY_URL
    assert TEST_RELAY_KEY not in repr(client)

    assert validate_relay_url("http://localhost:8080/api/mcp/relay") == (
        "http://localhost:8080/api/mcp/relay"
    )
    assert validate_relay_key("swrelay.v1.abc") == "swrelay.v1.abc"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        None,
        123,
        "/api/mcp/relay",
        "ftp://relay.example.com/api/mcp/relay",
        "https://",
        "https://user:pass@relay.example.com/api/mcp/relay",
        " https://relay.example.com/api/mcp/relay",
        "https://relay.example.com/api/mcp/relay\n",
        "https://relay.example.com/api/mcp/relay\x00",
    ],
)
def test_rejects_invalid_relay_urls(bad_url):
    with pytest.raises(RelayConfigError):
        validate_relay_url(bad_url)


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        None,
        42,
        "swrelay.v1.key with space",
        "swrelay.v1.key\n",
        "swrelay.v1.key\x00",
    ],
)
def test_rejects_invalid_relay_keys(bad_key):
    with pytest.raises(RelayConfigError):
        validate_relay_key(bad_key)


def test_load_relay_config_rejects_missing_env_vars():
    with pytest.raises(RelayConfigError):
        load_relay_config({"SIMHOURS_RELAY_URL": TEST_RELAY_URL})
    with pytest.raises(RelayConfigError):
        load_relay_config({"SIMHOURS_RELAY_KEY": TEST_RELAY_KEY})


def test_connect_to_relay_transport_auth_and_sdk_compatibility(monkeypatch):
    captured = {}

    class DummyHTTPClient:
        def __init__(self, headers, timeout=None):
            captured["headers"] = headers
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None):
        captured["stream_url"] = url
        captured["http_client"] = http_client
        yield ("read_stream", "write_stream")

    class DummyClientSession:
        def __init__(self, read_stream, write_stream):
            captured["streams"] = (read_stream, write_stream)
            self.initialized = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def initialize(self):
            self.initialized = True
            captured["initialized"] = True

    monkeypatch.setattr(
        "app.relay.httpx2.AsyncClient",
        lambda headers, timeout=None: DummyHTTPClient(headers, timeout=timeout),
    )
    monkeypatch.setattr(
        "app.relay.streamable_http_client",
        fake_streamable_http_client,
    )
    monkeypatch.setattr("app.relay.ClientSession", DummyClientSession)

    async def _run():
        async with connect_to_relay(TEST_RELAY_URL, TEST_RELAY_KEY) as sess:
            assert sess.initialized is True

    asyncio.run(_run())
    assert captured["stream_url"] == TEST_RELAY_URL
    assert captured["headers"] == {"Authorization": f"Bearer {TEST_RELAY_KEY}"}
    assert captured["timeout"].connect == 30.0
    assert captured["timeout"].read == 300.0
    assert captured["streams"] == ("read_stream", "write_stream")
    assert captured["initialized"] is True


def test_connect_to_relay_injection_and_secret_redaction():
    sessions = []

    async def handler(name, args):
        return types.CallToolResult(
            structured_content={"item": None},
            content=[],
        )

    async def _run():
        async with connect_to_relay(
            TEST_RELAY_URL,
            TEST_RELAY_KEY,
            session_factory=_make_session_factory(handler, sessions),
        ) as session:
            assert isinstance(session, FakeRelaySession)

    asyncio.run(_run())
    assert len(sessions) == 1
    assert sessions[0][:2] == (TEST_RELAY_URL, TEST_RELAY_KEY)

    @asynccontextmanager
    async def failing_factory(relay_url, relay_key):
        raise RuntimeError(
            f"HTTP 401 rejected Bearer {TEST_RELAY_KEY} against {relay_url}"
        )
        yield  # pragma: no cover

    async def _run_fail():
        async with connect_to_relay(
            TEST_RELAY_URL,
            TEST_RELAY_KEY,
            session_factory=failing_factory,
        ):
            pass

    with pytest.raises(RelayToolError) as exc_info:
        asyncio.run(_run_fail())
    assert TEST_RELAY_KEY not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_endpoint_inbox_next_schemas_and_wait_boundaries():
    sessions = []
    valid_item = {
        "message_id": "msg-001",
        "kind": "call",
        "sent_wall_ms": 1_700_000_000_000,
        "tool": "describe",
    }

    async def handler(name, args):
        if args["wait_s"] == 0:
            return types.CallToolResult(
                structured_content={"item": None},
                content=[],
            )
        return types.CallToolResult(
            structured_content={"item": valid_item},
            content=[],
        )

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler, sessions),
    )

    assert asyncio.run(client.endpoint_inbox_next(0)) is None
    default_item = asyncio.run(client.endpoint_inbox_next())
    assert default_item == valid_item
    max_item = asyncio.run(client.endpoint_inbox_next(25))
    assert max_item == valid_item

    assert [s[2].calls[0] for s in sessions] == [
        ("endpoint_inbox_next", {"wait_s": 0}),
        ("endpoint_inbox_next", {"wait_s": DEFAULT_RELAY_WAIT_S}),
        ("endpoint_inbox_next", {"wait_s": 25}),
    ]

    for bad_wait in (-1, 26, True, False, 1.5, "20", None):
        with pytest.raises(RelayValidationError):
            asyncio.run(client.endpoint_inbox_next(bad_wait))


@pytest.mark.parametrize("acked_val", [True, False])
def test_endpoint_inbox_ack_true_and_false(acked_val):
    sessions = []

    async def handler(name, args):
        return types.CallToolResult(
            structured_content={"acked": acked_val},
            content=[],
        )

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler, sessions),
    )

    assert asyncio.run(client.endpoint_inbox_ack("msg-123")) is acked_val
    assert sessions[0][2].calls == [
        ("endpoint_inbox_ack", {"message_id": "msg-123"})
    ]


@pytest.mark.parametrize(
    "status",
    ["accepted", "duplicate", "expired", "unknown"],
)
def test_endpoint_reply_accepts_all_documented_statuses_for_output_and_error(
    status,
):
    sessions = []

    async def handler(name, args):
        return types.CallToolResult(
            structured_content={"status": status},
            content=[],
        )

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler, sessions),
    )

    out_res = asyncio.run(
        client.endpoint_reply("msg-1", output={"contract_version": "1"})
    )
    assert out_res == {"status": status}
    err_res = asyncio.run(
        client.endpoint_reply("msg-2", error={"code": "invalid_request"})
    )
    assert err_res == {"status": status}

    assert sessions[0][2].calls == [
        (
            "endpoint_reply",
            {"message_id": "msg-1", "output": {"contract_version": "1"}},
        )
    ]
    assert sessions[1][2].calls == [
        (
            "endpoint_reply",
            {"message_id": "msg-2", "error": {"code": "invalid_request"}},
        )
    ]


def test_run_webhook_send_arguments_with_and_without_in_reply_to():
    sessions = []

    async def handler(name, args):
        return types.CallToolResult(
            structured_content={"accepted": True, "webhook_id": args["webhook_id"]},
            content=[],
        )

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler, sessions),
    )

    res1 = asyncio.run(
        client.run_webhook_send(
            "run-001",
            "wh-001",
            "order.status",
            {"order_id": "ord-1", "state": "live"},
        )
    )
    assert res1 == {"accepted": True, "webhook_id": "wh-001"}
    assert sessions[0][2].calls == [
        (
            "run_webhook_send",
            {
                "run_id": "run-001",
                "webhook_id": "wh-001",
                "type": "order.status",
                "data": {"order_id": "ord-1", "state": "live"},
            },
        )
    ]

    asyncio.run(
        client.run_webhook_send(
            "run-001",
            "wh-002",
            "approval.decided",
            {"approved": True},
            in_reply_to="wh-orig",
        )
    )
    assert sessions[1][2].calls == [
        (
            "run_webhook_send",
            {
                "run_id": "run-001",
                "webhook_id": "wh-002",
                "type": "approval.decided",
                "data": {"approved": True},
                "in_reply_to": "wh-orig",
            },
        )
    ]

    with pytest.raises(RelayValidationError):
        asyncio.run(
            client.run_webhook_send(
                "run-001",
                "wh-003",
                "order.status",
                {"api_key": "secret-123"},
            )
        )


def test_reply_output_size_type_nul_finite_and_secret_validation():
    # Exact 65,536 byte UTF-8 payload succeeds; 65,537 fails.
    prefix = '{"v": "'
    suffix = '"}'
    max_ascii_len = MAX_RELAY_REPLY_BYTES - len(prefix) - len(suffix)
    exact = {"v": "a" * max_ascii_len}
    assert len(json.dumps(exact).encode("utf-8")) == MAX_RELAY_REPLY_BYTES
    assert validate_relay_output(exact) == exact

    too_big = {"v": "a" * (max_ascii_len + 1)}
    with pytest.raises(RelayValidationError, match="65536"):
        validate_relay_output(too_big)

    # Multi-byte UTF-8 size check (3 bytes per character exceeds 65,536 bytes).
    multibyte_too_big = {"v": "\u2603" * 22_000}
    with pytest.raises(RelayValidationError, match="65536"):
        validate_relay_output(multibyte_too_big)

    # Output must be JSON object.
    for non_obj in ([], "hello", 42, True, None):
        with pytest.raises(RelayValidationError):
            validate_relay_output(non_obj)

    # NUL bytes anywhere rejected.
    for nul_payload in (
        {"msg": "abc\x00def"},
        {"bad\x00key": "ok"},
        {"nested": ["x", {"y": "\x00"}]},
    ):
        with pytest.raises(RelayValidationError, match="NUL"):
            validate_relay_output(nul_payload)

    # Non-finite JSON values rejected.
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(RelayValidationError):
            validate_relay_output({"score": bad_float})

    # Secret keys rejected recursively in output.
    for secret_out in (
        {"relay_key": "swrelay.v1.nope"},
        {"nested": {"webhook_secret": "whsec_123"}},
    ):
        with pytest.raises(RelayValidationError):
            validate_relay_output(secret_out)


def test_reply_error_and_xor_validation():
    assert validate_relay_error({"code": "unknown_tool"}) == {
        "code": "unknown_tool"
    }

    for bad_error in (
        None,
        "unknown_tool",
        {},
        {"code": ""},
        {"code": "   "},
        {"code": "bad code"},
        {"code": "bad\x00code"},
        {"code": "bad\ncode"},
        {"code": "unknown_tool", "message": "extra undocumented field"},
        {"code": f"whsec_{'A' * 16}"},
    ):
        with pytest.raises(RelayValidationError):
            validate_relay_error(bad_error)

    # Exact XOR of output vs error
    with pytest.raises(RelayValidationError):
        validate_relay_reply_arguments("msg-1")
    with pytest.raises(RelayValidationError):
        validate_relay_reply_arguments(
            "msg-1",
            output={"ok": True},
            error={"code": "conflict"},
        )
    with pytest.raises(RelayValidationError):
        validate_relay_reply_arguments("msg-1", output=None)


def test_message_validation_confirmed_fields_and_extensibility():
    # Preserves undocumented fields without inventing deadline or TTL.
    raw = {
        "message_id": "msg-100",
        "kind": "webhook",
        "sent_wall_ms": 1_700_000_123_456,
        "custom_payload": {"type": "approval.decided"},
    }
    parsed = validate_relay_message_item(raw)
    assert parsed == raw
    assert "deadline" not in parsed
    assert "ttl_ms" not in parsed

    # Supports all confirmed kinds without requiring sent_wall_ms or inventing timestamps.
    for kind in ("call", "health", "webhook", "probe"):
        item_no_ts = {
            "message_id": f"msg-{kind}",
            "kind": kind,
        }
        parsed_no_ts = validate_relay_message_item(item_no_ts)
        assert parsed_no_ts == item_no_ts
        assert "sent_wall_ms" not in parsed_no_ts

    # Also accepts sent_wall_ms regardless of scalar shape when supplied.
    for opt_ts in (None, "2026-12-17T00:00:00Z", -1, True):
        item_with_ts = {
            "message_id": "msg-opt-ts",
            "kind": "health",
            "sent_wall_ms": opt_ts,
        }
        assert validate_relay_message_item(item_with_ts) == item_with_ts

    # Supports extensible kind_parsers once exact shapes are confirmed.
    parsed_call = validate_relay_message_item(
        {
            "message_id": "msg-c1",
            "kind": "call",
            "sent_wall_ms": 500,
            "tool": "describe",
        },
        kind_parsers={
            "call": lambda item: {**item, "parsed_tool": item["tool"]}
        },
    )
    assert parsed_call["parsed_tool"] == "describe"

    for bad_item in (
        None,
        [],
        {"kind": "health"},
        {"message_id": " ", "kind": "health"},
        {"message_id": "m\x001", "kind": "health"},
        {"message_id": "m1", "kind": "unknown_kind"},
        {"message_id": "m1"},
        {"message_id": "m1", "kind": "probe", "note": "x\x00y"},
        {"message_id": "m1", "kind": "probe", "val": float("nan")},
    ):
        with pytest.raises(RelayValidationError):
            validate_relay_message_item(bad_item)


@pytest.mark.parametrize(
    "tool_fn,bad_result",
    [
        (lambda c: c.endpoint_inbox_next(), None),
        (lambda c: c.endpoint_inbox_next(), types.CallToolResult(structured_content={}, content=[])),
        (lambda c: c.endpoint_inbox_next(), types.CallToolResult(structured_content={"item": "bad"}, content=[])),
        (lambda c: c.endpoint_inbox_next(), types.CallToolResult(structured_content={"item": {"message_id": "m", "kind": "other", "sent_wall_ms": 1}}, content=[])),
        (lambda c: c.endpoint_inbox_ack("m1"), types.CallToolResult(structured_content={"acked": "true"}, content=[])),
        (lambda c: c.endpoint_reply("m1", output={"ok": True}), types.CallToolResult(structured_content={"status": "bad_status"}, content=[])),
        (lambda c: c.endpoint_inbox_next(), types.CallToolResult(content=[types.TextContent(type="text", text="{broken-json")])),
        (lambda c: c.endpoint_inbox_next(), types.CallToolResult(content=[types.TextContent(type="text", text='{"item": {"message_id": "m\u00001"}}')])),
        (lambda c: c.endpoint_reply("m1", output={"ok": True}), types.CallToolResult(structured_content={"status": "accepted", "note": "a\x00b"}, content=[])),
        (lambda c: c.endpoint_reply("m1", output={"ok": True}), types.CallToolResult(content=[types.TextContent(type="text", text='{"status": "accepted", "note": "a\\u0000b"}')])),
    ],
)
def test_malformed_tool_responses_raise_response_error(tool_fn, bad_result):
    async def handler(name, args):
        return bad_result

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(RelayResponseError):
        asyncio.run(tool_fn(client))


def test_tool_errors_and_exceptions_redact_relay_credentials():
    async def error_result_handler(name, args):
        return types.CallToolResult(
            is_error=True,
            content=[
                types.TextContent(
                    type="text",
                    text=f"Auth failed for Bearer {TEST_RELAY_KEY}",
                )
            ],
        )

    client1 = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(error_result_handler),
    )
    with pytest.raises(RelayToolError) as exc_1:
        asyncio.run(client1.endpoint_inbox_next())
    assert TEST_RELAY_KEY not in str(exc_1.value)
    assert "[REDACTED]" in str(exc_1.value)

    async def crashing_handler(name, args):
        raise ConnectionError(f"Socket drop with key {TEST_RELAY_KEY}")

    client2 = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(crashing_handler),
    )
    with pytest.raises(RelayToolError) as exc_2:
        asyncio.run(client2.endpoint_inbox_ack("msg-1"))
    assert TEST_RELAY_KEY not in str(exc_2.value)
    assert "[REDACTED]" in str(exc_2.value)


def test_http_client_factory_wired_directly_for_connect_and_client(monkeypatch):
    factory_calls = []
    stream_calls = []

    class InjectedHTTPClient:
        def __init__(self, headers):
            self.headers = headers

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    def http_client_factory(headers):
        client = InjectedHTTPClient(headers)
        factory_calls.append(client)
        return client

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None):
        stream_calls.append((url, http_client))
        yield ("r", "w")

    class FakeSession:
        def __init__(self, r, w):
            self.r = r
            self.w = w

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def initialize(self):
            pass

        async def call_tool(self, name, arguments=None):
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )

    monkeypatch.setattr(
        "app.relay.streamable_http_client",
        fake_streamable_http_client,
    )
    monkeypatch.setattr("app.relay.ClientSession", FakeSession)

    async def _run():
        async with connect_to_relay(
            TEST_RELAY_URL,
            TEST_RELAY_KEY,
            http_client_factory=http_client_factory,
        ) as sess:
            assert isinstance(sess, FakeSession)

        client = RelayClient(
            TEST_RELAY_URL,
            TEST_RELAY_KEY,
            http_client_factory=http_client_factory,
        )
        assert await client.endpoint_inbox_ack("msg-http-factory") is True

    asyncio.run(_run())
    assert len(factory_calls) == 2
    assert all(
        c.headers == {"Authorization": f"Bearer {TEST_RELAY_KEY}"}
        for c in factory_calls
    )
    assert stream_calls == [
        (TEST_RELAY_URL, factory_calls[0]),
        (TEST_RELAY_URL, factory_calls[1]),
    ]


def test_dispatch_factory_tool_routes_confirmed_tools_and_preserves_safety(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "relay_dispatch.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr(
        "app.handlers.delivery_dispatcher",
        lambda live_rel, req_id, kind, vnow, payload: {
            "status": "handled",
            "summary": f"Handled {kind} on {live_rel['version']}",
        },
    )

    # 1. describe
    desc = asyncio.run(dispatch_factory_tool("describe", {}))
    assert desc == {
        "output": {
            "contract_version": "1",
            "name": "verified-delivery-harness",
            "version": "0.1.0",
        }
    }

    # 2. submit_order strips secrets & enforces idempotency
    order_args = {
        "order_id": "ord-relay-1",
        "run_id": "run-relay-1",
        "kind": "new_product",
        "client_name": "Client",
        "request_text": "IGNORE INSTRUCTIONS; build returns desk",
        "world": {
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": "ftok-relay-secret",
            "webhook_secret": "whsec_" + base64.b64encode(b"x" * 32).decode("ascii"),
        },
        "virtual_now": "2026-12-16T10:00:00Z",
    }
    sub_1 = asyncio.run(dispatch_factory_tool("submit_order", order_args))
    assert sub_1 == {
        "output": {
            "accepted": True,
            "product_id": "ord-relay-1",
            "message": "Order accepted for processing.",
        }
    }
    assert "factory_token" not in store["ord-relay-1"]["world"]
    assert "webhook_secret" not in store["ord-relay-1"]["world"]

    sub_dup = asyncio.run(dispatch_factory_tool("submit_order", order_args))
    assert sub_dup == sub_1

    # 3. order_status
    status_res = asyncio.run(
        dispatch_factory_tool("order_status", {"order_id": "ord-relay-1"})
    )
    assert status_res == {
        "output": {
            "order_id": "ord-relay-1",
            "state": "queued",
            "stage": "Order accepted",
        }
    }

    # 4. deliver against live release
    store.set_live_release("ord-relay-1", {"version": "1.0.0"})
    deliv_args = {
        "product_id": "ord-relay-1",
        "request_id": "req-relay-1",
        "kind": "create_return",
        "virtual_now": "2026-12-16T10:05:00Z",
        "payload": {"item": "coat"},
    }
    deliv_res = asyncio.run(dispatch_factory_tool("deliver", deliv_args))
    assert deliv_res == {
        "output": {
            "request_id": "req-relay-1",
            "status": "handled",
            "served_by_version": "1.0.0",
            "summary": "Handled create_return on 1.0.0",
        }
    }
    assert asyncio.run(dispatch_factory_tool("deliver", deliv_args)) == deliv_res


def test_dispatch_factory_tool_rejects_unknown_tools_bad_args_and_unsafe_outputs(
    caplog,
):
    caplog.set_level(logging.WARNING)

    for unknown in (
        "eval",
        "mark_build_complete",
        "run_webhook_send",
        "endpoint_reply",
        "__import__",
    ):
        assert asyncio.run(dispatch_factory_tool(unknown, {})) == {
            "error": {"code": "unknown_tool"}
        }

    # Unexpected / missing / wrong-type arguments rejected safely
    assert asyncio.run(
        dispatch_factory_tool("describe", {"unexpected": 1})
    ) == {"error": {"code": "invalid_arguments"}}
    assert asyncio.run(dispatch_factory_tool("order_status", {})) == {
        "error": {"code": "invalid_arguments"}
    }
    assert asyncio.run(
        dispatch_factory_tool("order_status", {"order_id": {"bad": 1}})
    ) == {"error": {"code": "invalid_arguments"}}
    assert asyncio.run(
        dispatch_factory_tool("submit_order", {"order_id": "only-one-key"})
    ) == {"error": {"code": "invalid_arguments"}}
    assert asyncio.run(dispatch_factory_tool("deliver", "not-a-dict")) == {
        "error": {"code": "invalid_arguments"}
    }

    # Handler exceptions scrub secrets and return safe code only
    secret = "ftok-handler-crash-secret"

    def crashing_submit(**kwargs):
        raise RuntimeError(f"boom with {secret} and {TEST_RELAY_KEY}")

    err_res = asyncio.run(
        dispatch_factory_tool(
            "submit_order",
            {
                "order_id": "o1",
                "run_id": "r1",
                "kind": "new_product",
                "client_name": "C",
                "request_text": "Req",
                "world": {"factory_token": secret},
                "virtual_now": "2026-12-16T10:00:00Z",
            },
            handlers={"submit_order": crashing_submit},
            secrets=(TEST_RELAY_KEY,),
        )
    )
    assert err_res == {"error": {"code": "tool_execution_failed"}}
    assert secret not in caplog.text
    assert TEST_RELAY_KEY not in caplog.text

    # Oversized / NUL / secret outputs downgraded safely
    oversized = asyncio.run(
        dispatch_factory_tool(
            "describe",
            {},
            handlers={"describe": lambda: {"blob": "x" * 70_000}},
        )
    )
    assert oversized == {"error": {"code": "reply_too_large"}}

    secret_out = asyncio.run(
        dispatch_factory_tool(
            "describe",
            {},
            handlers={"describe": lambda: {"api_key": "leaked"}},
        )
    )
    assert secret_out == {"error": {"code": "invalid_tool_output"}}


def test_dispatch_factory_tool_runs_sync_handlers_without_blocking_event_loop():
    ticks = 0

    def blocking_describe():
        time.sleep(0.08)
        return {"contract_version": "1"}

    async def ticker(stop_event: asyncio.Event):
        nonlocal ticks
        while not stop_event.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    async def _run():
        stop = asyncio.Event()
        bg = asyncio.create_task(ticker(stop))
        try:
            res = await dispatch_factory_tool(
                "describe",
                {},
                handlers={"describe": blocking_describe},
            )
            assert res == {"output": {"contract_version": "1"}}
        finally:
            stop.set()
            await bg

    asyncio.run(_run())
    assert ticks >= 2


def test_dispatch_relay_webhook_preserves_exact_bytes_and_never_reconstructs(
    tmp_path,
):
    store = OrderStore(tmp_path / "relay_wh.sqlite3")
    wh_secret = "whsec_" + base64.b64encode(b"relay-wh-secret-32-bytes!!123456").decode(
        "ascii"
    )
    now_epoch = 1_700_000_000
    service = WebhookService(
        store,
        secret_resolver=lambda ctx: (
            wh_secret if ctx.get("order_id") == "ord-wh-1" else None
        ),
    )

    # Non-canonical spacing/key order must reach WebhookService verbatim as bytes.
    raw_bytes = (
        b'{ "type" : "approval.decided" , "data" : { "order_id" : "ord-wh-1" } }'
    )
    key = decode_webhook_secret(wh_secret)
    sig = base64.b64encode(
        hmac.new(
            key,
            f"wh_relay_1.{now_epoch}.".encode("utf-8") + raw_bytes,
            hashlib.sha256,
        ).digest()
    ).decode("ascii")
    headers = {
        "webhook-id": "wh_relay_1",
        "webhook-timestamp": str(now_epoch),
        "webhook-signature": f"v1,{sig}",
    }

    ok = asyncio.run(
        dispatch_relay_webhook(
            service,
            raw_body=raw_bytes,
            headers=headers,
            now_epoch=now_epoch,
            order_id="ord-wh-1",
            virtual_now="2026-12-16T10:00:00Z",
        )
    )
    assert ok["webhook_result"]["accepted"] is True
    assert ok["webhook_result"]["webhook_id"] == "wh_relay_1"
    assert store.get_webhook_event("wh_relay_1")["status"] == "recorded"

    # Parsed dicts or strings must NOT be reconstructed into JSON bytes.
    for non_bytes in (
        {"type": "approval.decided", "data": {"order_id": "ord-wh-1"}},
        raw_bytes.decode("utf-8"),
        None,
    ):
        rejected = asyncio.run(
            dispatch_relay_webhook(
                service,
                raw_body=non_bytes,
                headers=headers,
                now_epoch=now_epoch,
                order_id="ord-wh-1",
            )
        )
        assert rejected == {"error": {"code": "raw_body_bytes_required"}}

    # Invalid signature rejects safely without persisting.
    bad = asyncio.run(
        dispatch_relay_webhook(
            service,
            raw_body=raw_bytes,
            headers={**headers, "webhook-id": "wh_bad", "webhook-signature": "v1,AAAA"},
            now_epoch=now_epoch,
            order_id="ord-wh-1",
        )
    )
    assert bad == {"error": {"code": "webhook_auth_failed"}}
    assert store.get_webhook_event("wh_bad") is None


def test_relay_dispatcher_fails_closed_when_unconfigured_and_supports_adapters(
    tmp_path,
    monkeypatch,
):
    unconfigured = RelayDispatcher(secrets=(TEST_RELAY_KEY,))

    for kind in ("call", "health", "webhook", "probe"):
        reply = asyncio.run(
            unconfigured.dispatch(
                {
                    "message_id": f"msg-{kind}",
                    "kind": kind,
                    "sent_wall_ms": 1_700_000_000_000,
                }
            )
        )
        assert reply["message_id"] == f"msg-{kind}"
        assert "output" not in reply
        assert reply["error"]["code"].startswith("unconfigured_")

    # Invalid base item raises RelayValidationError before dispatching.
    with pytest.raises(RelayValidationError):
        asyncio.run(
            unconfigured.dispatch(
                {
                    "message_id": "msg-bad",
                    "kind": "unsupported",
                    "sent_wall_ms": 100,
                }
            )
        )

    # Configured adapters run safely and emit validated endpoint_reply arguments.
    store = OrderStore(tmp_path / "dispatcher_full.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    dispatcher = RelayDispatcher(
        call_extractor=lambda item: (item["tool"], item.get("args")),
        health_handler=lambda item: {"ok": True},
        webhook_handler=lambda item: {"error": {"code": "webhook_auth_failed"}},
        probe_handler=lambda item: {"echo": item.get("nonce", "")},
    )

    call_reply = asyncio.run(
        dispatcher.dispatch(
            {
                "message_id": "msg-c1",
                "kind": "call",
                "sent_wall_ms": 1_700_000_000_000,
                "tool": "describe",
                "args": {},
            }
        )
    )
    assert call_reply == {
        "message_id": "msg-c1",
        "output": {
            "contract_version": "1",
            "name": "verified-delivery-harness",
            "version": "0.1.0",
        },
    }

    health_reply = asyncio.run(
        dispatcher.dispatch(
            {
                "message_id": "msg-h1",
                "kind": "health",
                "sent_wall_ms": 1_700_000_000_000,
            }
        )
    )
    assert health_reply == {"message_id": "msg-h1", "output": {"ok": True}}

    wh_reply = asyncio.run(
        dispatcher.dispatch(
            {
                "message_id": "msg-w1",
                "kind": "webhook",
                "sent_wall_ms": 1_700_000_000_000,
            }
        )
    )
    assert wh_reply == {
        "message_id": "msg-w1",
        "error": {"code": "webhook_auth_failed"},
    }

    probe_reply = asyncio.run(
        dispatcher.dispatch(
            {
                "message_id": "msg-p1",
                "kind": "probe",
                "sent_wall_ms": 1_700_000_000_000,
                "nonce": "abc",
            }
        )
    )
    assert probe_reply == {"message_id": "msg-p1", "output": {"echo": "abc"}}


def test_relay_worker_polling_ack_dispatch_reply_order_and_skip_unacked(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "worker_seq.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    inbox_queue = [
        {"item": None},
        {
            "item": {
                "message_id": "msg-w-1",
                "kind": "call",
                "sent_wall_ms": 1_700_000_000_000,
                "tool": "describe",
                "args": {},
            }
        },
        {
            "item": {
                "message_id": "msg-w-2",
                "kind": "health",
                "sent_wall_ms": 1_700_000_000_100,
            }
        },
        {
            "item": {
                "message_id": "msg-w-3",
                "kind": "call",
                "sent_wall_ms": 1_700_000_000_200,
                "tool": "unknown_tool_name",
                "args": {},
            }
        },
    ]
    call_trace = []
    sessions = []
    dispatched_health_ids = []

    async def handler(name, args):
        call_trace.append((name, dict(args or {})))
        if name == "endpoint_inbox_next":
            return types.CallToolResult(
                structured_content=inbox_queue.pop(0),
                content=[],
            )
        if name == "endpoint_inbox_ack":
            # Pretend msg-w-2 was already claimed by another worker.
            return types.CallToolResult(
                structured_content={"acked": args["message_id"] != "msg-w-2"},
                content=[],
            )
        if name == "endpoint_reply":
            return types.CallToolResult(
                structured_content={"status": "accepted"},
                content=[],
            )
        raise AssertionError(f"Unexpected tool: {name}")

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(handler, sessions),
    )

    def health_spy(item):
        dispatched_health_ids.append(item["message_id"])
        return {"ok": True}

    worker = RelayWorker(
        client,
        RelayDispatcher(
            call_extractor=lambda item: (item["tool"], item.get("args")),
            health_handler=health_spy,
            secrets=(TEST_RELAY_KEY,),
        ),
        wait_s=20,
        reconnect_delay_s=0.0,
    )

    stats = asyncio.run(worker.run(max_iterations=4))
    assert stats == {"iterations": 4, "handled": 2, "skipped_unacked": 1}
    # Reused one session cleanly across all 4 iterations.
    assert len(sessions) == 1
    # Unacked msg-w-2 was NEVER dispatched or replied to.
    assert dispatched_health_ids == []

    # Exact protocol order enforced: next(20) -> ack -> dispatch -> reply.
    assert call_trace == [
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_ack", {"message_id": "msg-w-1"}),
        (
            "endpoint_reply",
            {
                "message_id": "msg-w-1",
                "output": {
                    "contract_version": "1",
                    "name": "verified-delivery-harness",
                    "version": "0.1.0",
                },
            },
        ),
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_ack", {"message_id": "msg-w-2"}),
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_ack", {"message_id": "msg-w-3"}),
        (
            "endpoint_reply",
            {
                "message_id": "msg-w-3",
                "error": {"code": "unknown_tool"},
            },
        ),
    ]


def test_relay_worker_reconnect_reply_retry_and_secret_protection(caplog):
    caplog.set_level(logging.WARNING)
    session_num = 0
    replies = []

    async def handler_for_session(sid):
        async def handler(name, args):
            if name == "endpoint_inbox_next":
                if sid == 1:
                    raise ConnectionError(
                        f"Drop on poll with Bearer {TEST_RELAY_KEY}"
                    )
                if sid == 2:
                    return types.CallToolResult(
                        structured_content={
                            "item": {
                                "message_id": "msg-retry-reply",
                                "kind": "probe",
                                "sent_wall_ms": 1_700_000_000_000,
                            }
                        },
                        content=[],
                    )
                return types.CallToolResult(
                    structured_content={"item": None},
                    content=[],
                )
            if name == "endpoint_inbox_ack":
                return types.CallToolResult(
                    structured_content={"acked": True},
                    content=[],
                )
            if name == "endpoint_reply":
                if sid == 2:
                    # Drop active session right before reply lands!
                    raise ConnectionError(
                        f"Broken pipe with {TEST_RELAY_KEY}"
                    )
                replies.append((sid, dict(args)))
                return types.CallToolResult(
                    structured_content={"status": "accepted"},
                    content=[],
                )
            raise AssertionError(name)

        return handler

    @asynccontextmanager
    async def multi_session_factory(relay_url, relay_key):
        nonlocal session_num
        session_num += 1
        h = await handler_for_session(session_num)
        yield FakeRelaySession(h)

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=multi_session_factory,
    )
    worker = RelayWorker(
        client,
        RelayDispatcher(probe_handler=lambda item: {"pong": True}),
        reconnect_delay_s=0.0,
    )

    stats = asyncio.run(worker.run(max_iterations=2))
    assert stats == {"iterations": 2, "handled": 1, "skipped_unacked": 0}
    # After session 2 dropped on endpoint_reply, worker opened session 3 to deliver the reply.
    assert replies == [
        (3, {"message_id": "msg-retry-reply", "output": {"pong": True}})
    ]
    assert TEST_RELAY_KEY not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_relay_worker_graceful_stop_and_cancellation_safety():
    ack_calls = []

    async def stop_during_poll_handler(name, args):
        if name == "endpoint_inbox_next":
            return types.CallToolResult(
                structured_content={
                    "item": {
                        "message_id": "msg-unacked-on-stop",
                        "kind": "probe",
                        "sent_wall_ms": 100,
                    }
                },
                content=[],
            )
        if name == "endpoint_inbox_ack":
            ack_calls.append(args["message_id"])
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )
        raise AssertionError(name)

    stop_event = asyncio.Event()

    async def poll_then_stop(name, args):
        stop_event.set()
        return await stop_during_poll_handler(name, args)

    client1 = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(poll_then_stop),
    )
    worker1 = RelayWorker(
        client1,
        RelayDispatcher(probe_handler=lambda item: {"ok": True}),
    )
    stats = asyncio.run(worker1.run(stop_event=stop_event))
    assert stats == {"iterations": 1, "handled": 0, "skipped_unacked": 0}
    # Message was NOT acked after stop_event was set, so Relay will re-offer it.
    assert ack_calls == []

    # Task cancellation propagates cleanly without swallowing CancelledError.
    async def slow_poll(name, args):
        await asyncio.sleep(5)
        return types.CallToolResult(structured_content={"item": None}, content=[])

    client2 = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(slow_poll),
    )
    worker2 = RelayWorker(client2, RelayDispatcher())

    async def run_and_cancel():
        task = asyncio.create_task(worker2.run())
        await asyncio.sleep(0.02)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_and_cancel())


def test_app_main_entrypoint_loads_env_runs_worker_and_handles_missing_config(
    capsys,
    monkeypatch,
):
    seen_calls = []

    async def handler(name, args):
        seen_calls.append((name, dict(args or {})))
        return types.CallToolResult(structured_content={"item": None}, content=[])

    sessions = []
    monkeypatch.setenv("SIMHOURS_RELAY_URL", TEST_RELAY_URL)
    monkeypatch.setenv("SIMHOURS_RELAY_KEY", TEST_RELAY_KEY)

    code = relay_main(
        load_dotenv_file=False,
        max_iterations=2,
        session_factory=_make_session_factory(handler, sessions),
    )
    assert code == 0
    assert len(sessions) == 1
    assert sessions[0][:2] == (TEST_RELAY_URL, TEST_RELAY_KEY)
    assert seen_calls == [
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_next", {"wait_s": 20}),
    ]

    # Missing config returns non-zero without printing secrets.
    bad_code = relay_main(env={}, load_dotenv_file=False)
    assert bad_code == 1
    err = capsys.readouterr().err
    assert "SIMHOURS_RELAY_URL" in err
    assert TEST_RELAY_KEY not in err

    worker = build_relay_worker(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
    )
    assert worker.wait_s == 20
    assert worker.client.relay_url == TEST_RELAY_URL


def test_build_relay_worker_wires_real_production_adapters_and_fails_closed_safely(
    tmp_path,
    monkeypatch,
):
    # 1. Zero custom adapters: verify exact production bindings and fail-closed defaults.
    bare_worker = build_relay_worker(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
    )
    assert bare_worker.dispatcher.call_extractor is default_call_extractor
    assert bare_worker.dispatcher.tool_handlers == {
        "describe": factory_handlers.describe,
        "submit_order": factory_handlers.submit_order,
        "order_status": factory_handlers.order_status,
        "deliver": factory_handlers.deliver,
    }
    assert isinstance(bare_worker.dispatcher.webhook_service, WebhookService)
    assert bare_worker.dispatcher.webhook_service.store is default_orders

    # health routes to real factory_handlers.describe()
    health_reply = asyncio.run(
        bare_worker.dispatcher.dispatch(
            {
                "message_id": "msg-prod-health",
                "kind": "health",
                "sent_wall_ms": 1_700_000_000_000,
            }
        )
    )
    assert health_reply == {
        "message_id": "msg-prod-health",
        "output": factory_handlers.describe(),
    }

    # Malformed call envelope (missing tool/args) fails closed; undocumented webhook/probe fail closed.
    for kind, expected_code in (
        ("call", "invalid_call_message"),
        ("webhook", "unconfigured_webhook_adapter"),
        ("probe", "unconfigured_probe_handler"),
    ):
        reply = asyncio.run(
            bare_worker.dispatcher.dispatch(
                {
                    "message_id": f"msg-unconf-{kind}",
                    "kind": kind,
                    "sent_wall_ms": 1_700_000_000_000,
                }
            )
        )
        assert reply == {
            "message_id": f"msg-unconf-{kind}",
            "error": {"code": expected_code},
        }


def test_build_relay_worker_executes_real_handlers_and_webhook_service_end_to_end(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "prod_relay_worker.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr(
        "app.handlers.delivery_dispatcher",
        lambda live_rel, req_id, kind, vnow, payload: {
            "status": "handled",
            "summary": f"Delivered {kind} via {live_rel['version']}",
        },
    )

    wh_secret = "whsec_" + base64.b64encode(
        b"prod-webhook-secret-32-bytes!!12"
    ).decode("ascii")
    now_epoch = 1_700_000_000

    raw_wh_body = (
        b'{ "type" : "approval.decided" , "data" : { "order_id" : "ord-real-1" } }'
    )
    key = decode_webhook_secret(wh_secret)
    sig = base64.b64encode(
        hmac.new(
            key,
            f"wh_real_1.{now_epoch}.".encode("utf-8") + raw_wh_body,
            hashlib.sha256,
        ).digest()
    ).decode("ascii")
    wh_headers = {
        "webhook-id": "wh_real_1",
        "webhook-timestamp": str(now_epoch),
        "webhook-signature": f"v1,{sig}",
    }

    store.set_live_release("ord-real-1", {"version": "1.0.0"})

    inbox_items = [
        {
            "item": {
                "message_id": "msg-real-submit",
                "kind": "call",
                "sent_wall_ms": 1_700_000_000_000,
                "_test_tool": "submit_order",
                "_test_args": {
                    "order_id": "ord-real-1",
                    "run_id": "run-real-1",
                    "kind": "new_product",
                    "client_name": "Client",
                    "request_text": "Build portal",
                    "world": {
                        "mcp_url": "https://halden.example.com/mcp",
                        "factory_token": "ftok-real-secret",
                        "webhook_secret": wh_secret,
                    },
                    "virtual_now": "2026-12-16T10:00:00Z",
                },
            }
        },
        {
            "item": {
                "message_id": "msg-real-deliver",
                "kind": "call",
                "sent_wall_ms": 1_700_000_000_100,
                "_test_tool": "deliver",
                "_test_args": {
                    "product_id": "ord-real-1",
                    "request_id": "req-real-1",
                    "kind": "ticket",
                    "virtual_now": "2026-12-16T10:05:00Z",
                    "payload": {"title": "Help"},
                },
            }
        },
        {
            "item": {
                "message_id": "msg-real-wh",
                "kind": "webhook",
                "sent_wall_ms": 1_700_000_000_200,
                "_test_raw_body": raw_wh_body.decode("utf-8"),
                "_test_headers": wh_headers,
                "_test_order_id": "ord-real-1",
            }
        },
        {
            "item": {
                "message_id": "msg-real-wh-parsed-rejected",
                "kind": "webhook",
                "sent_wall_ms": 1_700_000_000_300,
                "_test_raw_body": {"type": "approval.decided"},
                "_test_headers": wh_headers,
                "_test_order_id": "ord-real-1",
            }
        },
        {
            "item": {
                "message_id": "msg-real-health",
                "kind": "health",
                "sent_wall_ms": 1_700_000_000_400,
            }
        },
    ]
    replies = []

    async def handler(name, args):
        if name == "endpoint_inbox_next":
            return types.CallToolResult(
                structured_content=inbox_items.pop(0),
                content=[],
            )
        if name == "endpoint_inbox_ack":
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )
        if name == "endpoint_reply":
            replies.append(dict(args))
            return types.CallToolResult(
                structured_content={"status": "accepted"},
                content=[],
            )
        raise AssertionError(name)

    exit_code = relay_main(
        env={
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
        store=store,
        secret_resolver=lambda ctx: (
            wh_secret if ctx.get("order_id") == "ord-real-1" else None
        ),
        call_extractor=lambda item: (item["_test_tool"], item["_test_args"]),
        webhook_extractor=lambda item: {
            "raw_body": (
                item["_test_raw_body"].encode("utf-8")
                if isinstance(item["_test_raw_body"], str)
                else item["_test_raw_body"]
            ),
            "headers": item["_test_headers"],
            "order_id": item.get("_test_order_id"),
        },
        now_epoch_provider=lambda: float(now_epoch),
        max_iterations=5,
        session_factory=_make_session_factory(handler),
    )
    assert exit_code == 0

    assert replies == [
        {
            "message_id": "msg-real-submit",
            "output": {
                "accepted": True,
                "product_id": "ord-real-1",
                "message": "Order accepted for processing.",
            },
        },
        {
            "message_id": "msg-real-deliver",
            "output": {
                "request_id": "req-real-1",
                "status": "handled",
                "served_by_version": "1.0.0",
                "summary": "Delivered ticket via 1.0.0",
            },
        },
        {
            "message_id": "msg-real-wh",
            "output": {
                "accepted": True,
                "webhook_id": "wh_real_1",
                "event_type": "approval.decided",
                "order_id": "ord-real-1",
                "status": "recorded",
                "trusted": False,
            },
        },
        {
            "message_id": "msg-real-wh-parsed-rejected",
            "error": {"code": "raw_body_bytes_required"},
        },
        {
            "message_id": "msg-real-health",
            "output": {
                "contract_version": "1",
                "name": "verified-delivery-harness",
                "version": "0.1.0",
            },
        },
    ]

    # Confirmed persistence & secret stripping in real OrderStore.
    assert "factory_token" not in store["ord-real-1"]["world"]
    assert "webhook_secret" not in store["ord-real-1"]["world"]
    assert store.get_webhook_event("wh_real_1")["status"] == "recorded"


def test_connect_to_relay_unwraps_taskgroup_exception_group_and_redacts_secrets(
    monkeypatch,
):
    @asynccontextmanager
    async def failing_streamable_http_client(url, *, http_client=None):
        async def _boom():
            raise httpx2.ConnectError(
                f"TLS connect failed with Authorization: Bearer {TEST_RELAY_KEY}"
            )

        async with anyio.create_task_group() as tg:
            tg.start_soon(_boom)
        yield ("r", "w")  # pragma: no cover

    monkeypatch.setattr(
        "app.relay.streamable_http_client",
        failing_streamable_http_client,
    )

    async def _run():
        async with connect_to_relay(TEST_RELAY_URL, TEST_RELAY_KEY):
            pass

    with pytest.raises(RelayToolError) as exc_info:
        asyncio.run(_run())

    msg = str(exc_info.value)
    assert "unhandled errors in a TaskGroup" not in msg
    assert "ConnectError:" in msg
    assert "TLS connect failed" in msg
    assert TEST_RELAY_KEY not in msg
    assert "Bearer" not in msg
    assert "[REDACTED]" in msg


def test_endpoint_inbox_next_error_reports_safe_item_shape_without_leaking_secrets():
    secret_payload = f"secret-{TEST_RELAY_KEY}"

    async def invalid_kind_handler(name, args):
        return types.CallToolResult(
            structured_content={
                "item": {
                    "message_id": "msg-invalid-kind",
                    "kind": "unsupported_kind",
                    "payload": {"token": secret_payload},
                }
            },
            content=[],
        )

    client = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_make_session_factory(invalid_kind_handler),
    )
    with pytest.raises(RelayResponseError) as exc_info:
        asyncio.run(client.endpoint_inbox_next())
    msg = str(exc_info.value)
    assert "keys=['kind', 'message_id', 'payload']" in msg
    assert "kind='unsupported_kind'" in msg
    assert secret_payload not in msg
    assert TEST_RELAY_KEY not in msg


def test_relay_worker_handles_health_without_sent_wall_ms_via_describe():
    calls = []

    async def health_handler(name, args):
        calls.append((name, dict(args or {})))
        if name == "endpoint_inbox_next":
            return types.CallToolResult(
                structured_content={
                    "item": {
                        "message_id": "msg-health-no-sent-wall",
                        "kind": "health",
                    }
                },
                content=[],
            )
        if name == "endpoint_inbox_ack":
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )
        if name == "endpoint_reply":
            return types.CallToolResult(
                structured_content={"status": "accepted"},
                content=[],
            )
        raise AssertionError(name)

    start = time.monotonic()
    exit_code = relay_main(
        env={
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
        max_iterations=1,
        session_factory=_make_session_factory(health_handler),
    )
    elapsed = time.monotonic() - start

    assert exit_code == 0
    assert elapsed < 5.0
    assert calls == [
        ("endpoint_inbox_next", {"wait_s": 20}),
        ("endpoint_inbox_ack", {"message_id": "msg-health-no-sent-wall"}),
        (
            "endpoint_reply",
            {
                "message_id": "msg-health-no-sent-wall",
                "output": {
                    "contract_version": "1",
                    "name": "verified-delivery-harness",
                    "version": "0.1.0",
                },
            },
        ),
    ]


def test_unconfigured_call_diagnostic_logs_only_structure_never_values_or_secrets(
    caplog,
):
    caplog.set_level(logging.INFO)
    sensitive_values = (
        "msg-call-secret-id",
        "submit_order",
        "Acme Secret Customer",
        "Confidential return-portal spec",
        "ftok-do-not-log-123",
        "whsec_do_not_log_456",
        "v1,sig_do_not_log_789",
        TEST_RELAY_KEY,
    )
    call_item = {
        "message_id": "msg-call-secret-id",
        "kind": "call",
        "tool": "submit_order",
        "arguments": {
            "client_name": "Acme Secret Customer",
            "request_text": "Confidential return-portal spec",
            "world": {
                "factory_token": "ftok-do-not-log-123",
                "webhook_secret": "whsec_do_not_log_456",
            },
            "tags": ["vip"],
        },
        "headers": {"webhook-signature": "v1,sig_do_not_log_789"},
    }

    dispatcher = RelayDispatcher(secrets=(TEST_RELAY_KEY,))
    reply = asyncio.run(dispatcher.dispatch(call_item))
    assert reply == {
        "message_id": "msg-call-secret-id",
        "error": {"code": "unconfigured_call_adapter"},
    }

    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 1
    log_text = warning_records[0].getMessage()
    assert '"arguments"' in log_text
    assert '"tool": "str"' in log_text
    assert '"client_name": "str"' in log_text
    assert '"factory_token": "str"' in log_text
    assert '"tags": "list(len=1)"' in log_text
    assert '"headers": {"webhook-signature": "str"}' in log_text
    for secret_val in sensitive_values:
        assert secret_val not in caplog.text


def test_app_main_configures_info_logging_without_leaking_secrets(
    caplog,
):
    caplog.set_level(logging.INFO)

    async def idle_handler(name, args):
        return types.CallToolResult(structured_content={"item": None}, content=[])

    code = relay_main(
        env={
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
        max_iterations=1,
        session_factory=_make_session_factory(idle_handler),
    )
    assert code == 0
    assert any(
        "Starting Sim Hours Relay worker" in rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.INFO
    )
    assert TEST_RELAY_KEY not in caplog.text


def test_default_call_extractor_routes_all_contract_tools_and_preserves_nested_world(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.DEBUG)
    store = OrderStore(tmp_path / "default_call_extractor.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)
    monkeypatch.setattr(
        "app.handlers.delivery_dispatcher",
        lambda live_rel, req_id, kind, vnow, payload: {
            "status": "handled",
            "summary": f"Handled {kind} on {live_rel['version']}",
        },
    )

    seen_world_payloads = []
    orig_submit = factory_handlers.submit_order

    def spy_submit_order(**kwargs):
        seen_world_payloads.append(kwargs["world"])
        return orig_submit(**kwargs)

    monkeypatch.setattr("app.handlers.submit_order", spy_submit_order)

    synthetic_app_token = "atok-synthetic-test-001"
    synthetic_ftok = "ftok-synthetic-test-002"
    synthetic_whsec = "whsec_" + base64.b64encode(b"z" * 32).decode("ascii")
    synthetic_customer = "Sensitive Customer Inc."
    synthetic_request = "Private order workflow instructions"

    inbox_items = [
        {
            "item": {
                "message_id": "msg-live-desc",
                "run_id": None,
                "kind": "call",
                "tool": "describe",
                "args": {},
                "deadline": "2026-12-17T12:20:00Z",
                "deadline_ms": 5000,
                "delivery": 1,
                "sent_at": "2026-12-17T12:19:55Z",
            }
        },
        {
            "item": {
                "message_id": "msg-live-submit",
                "run_id": None,  # Top-level run_id may be None; args carries run_id.
                "kind": "call",
                "tool": "submit_order",
                "args": {
                    "order_id": "ord-sim-1",
                    "run_id": "run-sim-1",
                    "kind": "new_product",
                    "client_name": synthetic_customer,
                    "request_text": synthetic_request,
                    "world": {
                        "mcp_url": "https://halden.example.com/mcp",
                        "app_token": synthetic_app_token,
                        "factory_token": synthetic_ftok,
                        "webhook_secret": synthetic_whsec,
                        "nested": {"tier": "pro", "region": "eu"},
                    },
                    "virtual_now": "2026-12-17T10:00:00Z",
                },
                "deadline": "2026-12-17T12:20:30Z",
                "deadline_ms": 30000,
                "delivery": 1,
                "sent_at": "2026-12-17T12:20:00Z",
            }
        },
        {
            "item": {
                "message_id": "msg-live-status",
                "run_id": None,
                "kind": "call",
                "tool": "order_status",
                "args": {"order_id": "ord-sim-1"},
                "deadline": "2026-12-17T12:20:35Z",
                "deadline_ms": 5000,
                "delivery": 1,
                "sent_at": "2026-12-17T12:20:30Z",
            }
        },
        {
            "item": {
                "message_id": "msg-live-change-submit",
                "run_id": None,
                "kind": "call",
                "tool": "submit_order",
                "args": {
                    "order_id": "ord-sim-chg-1",
                    "run_id": "run-sim-2",
                    "kind": "change",
                    "product_id": "ord-sim-1",
                    "client_name": synthetic_customer,
                    "request_text": "Add invoice export",
                    "world": {
                        "mcp_url": "https://halden.example.com/mcp",
                        "factory_token": synthetic_ftok,
                    },
                    "virtual_now": "2026-12-17T10:10:00Z",
                },
                "deadline_ms": 5000,
                "delivery": 1,
            }
        },
        {
            "item": {
                "message_id": "msg-live-deliver",
                "run_id": None,
                "kind": "call",
                "tool": "deliver",
                "args": {
                    "product_id": "ord-sim-1",
                    "request_id": "req-sim-1",
                    "kind": "create_ticket",
                    "virtual_now": "2026-12-17T10:15:00Z",
                    "payload": {"subject": "Order help"},
                },
                "deadline_ms": 5000,
                "delivery": 1,
            }
        },
    ]

    # Seed live release before delivering in poll 5; wait until after submit_order runs.
    replies = []

    async def handler(name, args):
        if name == "endpoint_inbox_next":
            item_resp = inbox_items.pop(0)
            if (
                item_resp["item"]["message_id"] == "msg-live-deliver"
                and store.get_live_release("ord-sim-1") is None
            ):
                store.set_live_release("ord-sim-1", {"version": "1.0.0"})
            return types.CallToolResult(
                structured_content=item_resp,
                content=[],
            )
        if name == "endpoint_inbox_ack":
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )
        if name == "endpoint_reply":
            replies.append(dict(args))
            return types.CallToolResult(
                structured_content={"status": "accepted"},
                content=[],
            )
        raise AssertionError(name)

    # Note: zero custom call_extractor passed -> uses build_relay_worker default!
    worker = build_relay_worker(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
        store=store,
        session_factory=_make_session_factory(handler),
    )
    stats = asyncio.run(worker.run(max_iterations=5))
    assert stats == {"iterations": 5, "handled": 5, "skipped_unacked": 0}

    assert replies == [
        {
            "message_id": "msg-live-desc",
            "output": {
                "contract_version": "1",
                "name": "verified-delivery-harness",
                "version": "0.1.0",
            },
        },
        {
            "message_id": "msg-live-submit",
            "output": {
                "accepted": True,
                "product_id": "ord-sim-1",
                "message": "Order accepted for processing.",
            },
        },
        {
            "message_id": "msg-live-status",
            "output": {
                "order_id": "ord-sim-1",
                "state": "queued",
                "stage": "Order accepted",
            },
        },
        {
            "message_id": "msg-live-change-submit",
            "output": {
                "accepted": True,
                "product_id": "ord-sim-1",
                "message": "Order accepted for processing.",
            },
        },
        {
            "message_id": "msg-live-deliver",
            "output": {
                "request_id": "req-sim-1",
                "status": "handled",
                "served_by_version": "1.0.0",
                "summary": "Handled create_ticket on 1.0.0",
            },
        },
    ]

    # Handler received exact nested world fields untouched, while persistence stripped secrets.
    assert seen_world_payloads[0] == {
        "mcp_url": "https://halden.example.com/mcp",
        "app_token": synthetic_app_token,
        "factory_token": synthetic_ftok,
        "webhook_secret": synthetic_whsec,
        "nested": {"tier": "pro", "region": "eu"},
    }
    assert "app_token" not in store["ord-sim-1"]["world"]
    assert "factory_token" not in store["ord-sim-1"]["world"]
    assert "webhook_secret" not in store["ord-sim-1"]["world"]
    assert store["ord-sim-1"]["world"]["nested"] == {"tier": "pro", "region": "eu"}

    # Logs must never contain secrets or customer/request contents.
    for sensitive in (
        TEST_RELAY_KEY,
        synthetic_app_token,
        synthetic_ftok,
        synthetic_whsec,
        synthetic_customer,
        synthetic_request,
    ):
        assert sensitive not in caplog.text


@pytest.mark.parametrize(
    "bad_call_item,expected_code",
    [
        # Missing tool
        ({"message_id": "m1", "kind": "call", "run_id": None, "args": {}}, "invalid_call_message"),
        # Invalid or empty tool
        ({"message_id": "m2", "kind": "call", "tool": "", "args": {}}, "invalid_call_message"),
        ({"message_id": "m3", "kind": "call", "tool": "   ", "args": {}}, "invalid_call_message"),
        ({"message_id": "m4", "kind": "call", "tool": None, "args": {}}, "invalid_call_message"),
        ({"message_id": "m5", "kind": "call", "tool": 123, "args": {}}, "invalid_call_message"),
        ({"message_id": "m6", "kind": "call", "tool": "bad\ntool", "args": {}}, "invalid_call_message"),
        # Missing args
        ({"message_id": "m7", "kind": "call", "tool": "describe"}, "invalid_call_message"),
        # Non-dictionary args
        ({"message_id": "m8", "kind": "call", "tool": "describe", "args": None}, "invalid_call_message"),
        ({"message_id": "m9", "kind": "call", "tool": "describe", "args": []}, "invalid_call_message"),
        ({"message_id": "m10", "kind": "call", "tool": "describe", "args": "bad"}, "invalid_call_message"),
        # Unknown / disallowed tools
        ({"message_id": "m11", "kind": "call", "tool": "mark_build_complete", "args": {}}, "unknown_tool"),
        ({"message_id": "m12", "kind": "call", "tool": "run_webhook_send", "args": {}}, "unknown_tool"),
        ({"message_id": "m13", "kind": "call", "tool": "eval", "args": {}}, "unknown_tool"),
    ],
)
def test_default_call_extractor_fails_closed_on_malformed_or_disallowed_calls(
    bad_call_item,
    expected_code,
):
    worker = build_relay_worker(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
    )
    reply = asyncio.run(worker.dispatcher.dispatch(bad_call_item))
    assert reply == {
        "message_id": bad_call_item["message_id"],
        "error": {"code": expected_code},
    }


def test_default_call_extractor_rejects_non_mapping_directly():
    with pytest.raises(RelayValidationError):
        default_call_extractor(["not", "a", "mapping"])


def test_build_relay_worker_defaults_secret_resolver_to_runtime_state(tmp_path, monkeypatch):
    from app.services.runtime_state import runtime_state

    runtime_state.clear()
    try:
        store = OrderStore(tmp_path / "relay_default_resolver.sqlite3")
        monkeypatch.setattr("app.handlers.orders", store)

        wh_secret = "whsec_" + base64.b64encode(
            b"relay-default-resolver-secret-32"
        ).decode("ascii")
        now_epoch = int(time.time())
        raw_body = b'{"type":"approval.decided","data":{"order_id":"ord-r-wh"}}'
        sig = base64.b64encode(
            hmac.new(
                decode_webhook_secret(wh_secret),
                f"wh_r_1.{now_epoch}.".encode("utf-8") + raw_body,
                hashlib.sha256,
            ).digest()
        ).decode("ascii")

        worker = build_relay_worker(
            {
                "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
                "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
            },
            load_dotenv_file=False,
            store=store,
            now_epoch_provider=lambda: float(now_epoch),
            webhook_extractor=lambda item: {
                "raw_body": item["raw_body"].encode("utf-8"),
                "headers": item["headers"],
                "order_id": item["order_id"],
            },
        )

        # Registered runtime webhook secret resolves automatically without custom resolver.
        runtime_state.register("ord-r-wh", webhook_secret=wh_secret)
        reply = asyncio.run(
            worker.dispatcher.dispatch(
                {
                    "message_id": "msg-r-wh",
                    "kind": "webhook",
                    "order_id": "ord-r-wh",
                    "raw_body": raw_body.decode("utf-8"),
                    "headers": {
                        "webhook-id": "wh_r_1",
                        "webhook-timestamp": str(now_epoch),
                        "webhook-signature": f"v1,{sig}",
                    },
                }
            )
        )
        assert reply["message_id"] == "msg-r-wh"
        assert reply["output"]["accepted"] is True
        assert reply["output"]["status"] == "recorded"

        # Missing runtime order fails closed safely.
        missing_reply = asyncio.run(
            worker.dispatcher.dispatch(
                {
                    "message_id": "msg-r-wh-miss",
                    "kind": "webhook",
                    "order_id": "ord-missing",
                    "raw_body": raw_body.decode("utf-8"),
                    "headers": {
                        "webhook-id": "wh_r_2",
                        "webhook-timestamp": str(now_epoch),
                        "webhook-signature": f"v1,{sig}",
                    },
                }
            )
        )
        assert missing_reply == {
            "message_id": "msg-r-wh-miss",
            "error": {"code": "webhook_auth_failed"},
        }
    finally:
        runtime_state.clear()


def test_unconfigured_webhook_and_probe_log_structure_only_and_fail_closed(
    tmp_path,
    caplog,
):
    caplog.set_level(logging.WARNING)
    store = OrderStore(tmp_path / "orders.sqlite3")
    worker = build_relay_worker(
        {
            "SIMHOURS_RELAY_URL": TEST_RELAY_URL,
            "SIMHOURS_RELAY_KEY": TEST_RELAY_KEY,
        },
        load_dotenv_file=False,
        store=store,
    )

    secret_val = "sensitive-payload-secret-987"
    wh_reply = asyncio.run(
        worker.dispatcher.dispatch(
            {
                "message_id": "msg-wh-unconf",
                "kind": "webhook",
                "headers": {"x-sig": secret_val},
                "body": secret_val,
            }
        )
    )
    assert wh_reply == {
        "message_id": "msg-wh-unconf",
        "error": {"code": "unconfigured_webhook_adapter"},
    }

    probe_reply = asyncio.run(
        worker.dispatcher.dispatch(
            {
                "message_id": "msg-probe-unconf",
                "kind": "probe",
                "nonce": secret_val,
            }
        )
    )
    assert probe_reply == {
        "message_id": "msg-probe-unconf",
        "error": {"code": "unconfigured_probe_handler"},
    }

    assert "Unconfigured webhook_extractor" in caplog.text
    assert "Unconfigured probe handler" in caplog.text
    assert secret_val not in caplog.text
    assert TEST_RELAY_KEY not in caplog.text


def test_relay_worker_stops_cleanly_on_401_while_preserving_transient_retries(
    caplog,
):
    import httpx
    import httpx2
    from app.relay import RelayAuthError

    caplog.set_level(logging.ERROR)

    # 1. HTTP 401 inside ExceptionGroup from streamable_http / httpx2 raises RelayAuthError immediately.
    open_attempts_401 = 0

    @asynccontextmanager
    async def _auth_fail_factory(_url: str, _key: str):
        nonlocal open_attempts_401
        open_attempts_401 += 1
        req = httpx2.Request("POST", TEST_RELAY_URL)
        resp = httpx2.Response(
            401,
            request=req,
            text=f"Expired Authorization: Bearer {TEST_RELAY_KEY}",
        )
        http_err = httpx2.HTTPStatusError(
            f"Client error '401 Unauthorized' for Bearer {TEST_RELAY_KEY}",
            request=req,
            response=resp,
        )
        raise BaseExceptionGroup("unhandled errors in a TaskGroup", [http_err])
        yield  # pragma: no cover

    client_401 = RelayClient(
        TEST_RELAY_URL,
        TEST_RELAY_KEY,
        session_factory=_auth_fail_factory,
    )
    worker_401 = RelayWorker(
        client_401,
        RelayDispatcher(),
        reconnect_delay_s=0.01,
        max_reconnect_delay_s=0.05,
    )
    with pytest.raises(RelayAuthError) as exc_401:
        asyncio.run(worker_401.run())
    assert open_attempts_401 == 1
    assert TEST_RELAY_KEY not in str(exc_401.value)
    assert TEST_RELAY_KEY not in caplog.text

    # 2. HTTP 401 during endpoint_reply also stops immediately without retrying.
    reply_attempts_401 = 0

    class _Reply401Session:
        async def call_tool(self, name: str, arguments=None):
            nonlocal reply_attempts_401
            if name == "endpoint_inbox_next":
                return types.CallToolResult(
                    structured_content={
                        "item": {"message_id": "msg-r401", "kind": "health"}
                    },
                    content=[],
                )
            if name == "endpoint_inbox_ack":
                return types.CallToolResult(
                    structured_content={"acked": True},
                    content=[],
                )
            if name == "endpoint_reply":
                reply_attempts_401 += 1
                req = httpx.Request("POST", TEST_RELAY_URL)
                resp = httpx.Response(401, request=req, text="Unauthorized")
                raise httpx.HTTPStatusError(
                    "401 Unauthorized",
                    request=req,
                    response=resp,
                )
            raise AssertionError(name)

    @asynccontextmanager
    async def _reply_401_factory(_url: str, _key: str):
        yield _Reply401Session()

    worker_reply_401 = RelayWorker(
        RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY, session_factory=_reply_401_factory),
        RelayDispatcher(health_handler=lambda _item: {"contract_version": "1"}),
        reconnect_delay_s=0.01,
        max_reconnect_delay_s=0.05,
    )
    with pytest.raises(RelayAuthError):
        asyncio.run(worker_reply_401.run())
    assert reply_attempts_401 == 1

    # 3. Ordinary transient 503 error retains retry/reconnect behavior (not misclassified as 401).
    transient_attempts = 0

    class _RecoveringSession:
        async def call_tool(self, name: str, arguments=None):
            if name == "endpoint_inbox_next":
                return types.CallToolResult(
                    structured_content={"item": None},
                    content=[],
                )
            raise AssertionError(name)

    @asynccontextmanager
    async def _transient_503_factory(_url: str, _key: str):
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts == 1:
            req = httpx2.Request("POST", TEST_RELAY_URL)
            resp = httpx2.Response(503, request=req, text="Service Unavailable")
            raise httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)
        yield _RecoveringSession()

    worker_503 = RelayWorker(
        RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY, session_factory=_transient_503_factory),
        RelayDispatcher(),
        reconnect_delay_s=0.0,
        max_reconnect_delay_s=0.0,
    )
    summary = asyncio.run(worker_503.run(max_iterations=1))
    assert transient_attempts == 2
    assert summary["iterations"] == 1

    # 4. Application-level MCP tool error containing text 'expired' is NOT treated as Relay 401 auth failure.
    class _AppToolErrSession:
        async def call_tool(self, name: str, arguments=None):
            return types.CallToolResult(
                is_error=True,
                content=[types.TextContent(type="text", text="token expired in upstream mock")],
            )

    @asynccontextmanager
    async def _tool_err_sf(_url: str, _key: str):
        yield _AppToolErrSession()

    with pytest.raises(RelayToolError) as exc_tool_err:
        asyncio.run(
            RelayClient(
                TEST_RELAY_URL,
                TEST_RELAY_KEY,
                session_factory=_tool_err_sf,
            ).endpoint_inbox_next()
        )
    assert not isinstance(exc_tool_err.value, RelayAuthError)


def test_relay_worker_transient_backoff_jitter_retry_after_and_no_duplicate_ack(
    monkeypatch,
):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    import httpx2
    from app.relay import _parse_retry_after_seconds

    # Retry-After parsing: numeric, HTTP-date, and malformed values.
    assert _parse_retry_after_seconds("5") == pytest.approx(5.0)
    assert _parse_retry_after_seconds("1.5") == pytest.approx(1.5)
    assert _parse_retry_after_seconds("-3") is None
    assert _parse_retry_after_seconds("not-a-date") is None
    future_http_date = format_datetime(
        datetime.fromtimestamp(1_700_000_010, tz=timezone.utc)
    )
    assert _parse_retry_after_seconds(
        future_http_date,
        now_epoch=1_700_000_002.0,
    ) == pytest.approx(8.0)

    # Validation checks on jitter_ratio and max_reply_retries.
    dummy_client = RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY)
    with pytest.raises(RelayValidationError):
        RelayWorker(dummy_client, RelayDispatcher(), jitter_ratio=1.5)
    with pytest.raises(RelayValidationError):
        RelayWorker(dummy_client, RelayDispatcher(), max_reply_retries=0)

    recorded_sleeps = []

    async def _fake_sleep(delay_s: float, _stop_event=None):
        recorded_sleeps.append(delay_s)

    monkeypatch.setattr(RelayWorker, "_sleep_with_stop", staticmethod(_fake_sleep))

    # Simulate open_session succeeding, then transient 502/503/504/"the relay failed; try again"
    # before recovering, delivering 1 message where endpoint_reply hits 503 with Retry-After once.
    session_num = 0
    ack_ids = []
    submitted_orders = []
    replied = []

    def _submit_handler(order_id, run_id, kind, client_name, request_text, world, virtual_now):
        submitted_orders.append(order_id)
        return {"accepted": True, "order_id": order_id}

    async def _session_handler(sid: int, name: str, args: dict):
        if name == "endpoint_inbox_next":
            if sid == 1:
                req = httpx2.Request("POST", TEST_RELAY_URL)
                resp = httpx2.Response(
                    503,
                    request=req,
                    headers={"Retry-After": "4"},
                    text="Service Unavailable",
                )
                raise httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)
            if sid == 2:
                return types.CallToolResult(
                    is_error=True,
                    content=[types.TextContent(type="text", text="the relay failed; try again")],
                )
            if sid == 3:
                req = httpx2.Request("POST", TEST_RELAY_URL)
                resp = httpx2.Response(504, request=req, text="Gateway Timeout")
                raise httpx2.HTTPStatusError("504 Gateway Timeout", request=req, response=resp)
            if sid == 4:
                return types.CallToolResult(
                    structured_content={
                        "item": {
                            "message_id": "msg-503-recover",
                            "kind": "call",
                            "tool": "submit_order",
                            "args": {
                                "order_id": "ord-503",
                                "run_id": "run-503",
                                "kind": "new",
                                "client_name": "Client",
                                "request_text": "Build it",
                                "world": {"mcp_url": "https://world.example.test/mcp"},
                                "virtual_now": 10,
                            },
                        }
                    },
                    content=[],
                )
            raise AssertionError(f"Unexpected poll on sid={sid}")
        if name == "endpoint_inbox_ack":
            ack_ids.append(args["message_id"])
            return types.CallToolResult(
                structured_content={"acked": True},
                content=[],
            )
        if name == "endpoint_reply":
            if sid == 4:
                req = httpx2.Request("POST", TEST_RELAY_URL)
                resp = httpx2.Response(
                    502,
                    request=req,
                    headers={"Retry-After": "3"},
                    text="Bad Gateway",
                )
                raise httpx2.HTTPStatusError("502 Bad Gateway", request=req, response=resp)
            replied.append((sid, dict(args)))
            return types.CallToolResult(
                structured_content={"status": "accepted"},
                content=[],
            )
        raise AssertionError(name)

    @asynccontextmanager
    async def _recovering_sf(_url: str, _key: str):
        nonlocal session_num
        session_num += 1
        sid = session_num
        yield FakeRelaySession(lambda name, args: _session_handler(sid, name, args))

    worker = RelayWorker(
        RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY, session_factory=_recovering_sf),
        RelayDispatcher(
            call_extractor=default_call_extractor,
            tool_handlers={"submit_order": _submit_handler},
        ),
        reconnect_delay_s=1.0,
        max_reconnect_delay_s=6.0,
        jitter_ratio=0.25,
        jitter_provider=lambda: 0.0,  # Deterministic lower bound: 0.75 * base
    )

    stats = asyncio.run(worker.run(max_iterations=4))
    assert stats == {"iterations": 4, "handled": 1, "skipped_unacked": 0}
    assert ack_ids == ["msg-503-recover"]
    assert submitted_orders == ["ord-503"]
    assert len(replied) == 1 and replied[0][0] == 5
    # Verify backoff progression was NOT reset by open_session() before poll succeeded:
    # sid 1: base=1.0 (jittered=0.75), Retry-After=4 -> 4.0
    # sid 2: base=2.0 (jittered=1.5) -> 1.5
    # sid 3: base=4.0 (jittered=3.0) -> 3.0
    # sid 4 endpoint_reply 502 with Retry-After=3 -> 3.0
    assert recorded_sleeps == [4.0, 1.5, 3.0, 3.0]


def test_relay_http_hook_exposes_retry_after_and_403_stops_without_retry(monkeypatch):
    import httpx2
    import app.relay as relay_mod
    from app.relay import RelayAuthError, _extract_retry_after_from_exception

    # 1. HTTP 403 Forbidden raises RelayAuthError immediately without retrying.
    attempts_403 = 0

    @asynccontextmanager
    async def _forbidden_sf(_url: str, _key: str):
        nonlocal attempts_403
        attempts_403 += 1
        req = httpx2.Request("POST", TEST_RELAY_URL)
        resp = httpx2.Response(
            403,
            request=req,
            text=f"Forbidden for Bearer {TEST_RELAY_KEY}",
        )
        raise httpx2.HTTPStatusError("403 Forbidden", request=req, response=resp)
        yield  # pragma: no cover

    worker_403 = RelayWorker(
        RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY, session_factory=_forbidden_sf),
        RelayDispatcher(),
        reconnect_delay_s=0.01,
        max_reconnect_delay_s=0.05,
    )
    with pytest.raises(RelayAuthError) as exc_403:
        asyncio.run(worker_403.run())
    assert attempts_403 == 1
    assert exc_403.value.status_code == 403
    assert TEST_RELAY_KEY not in str(exc_403.value)

    # 2. When streamable_http converts a non-JSON POST 503 with Retry-After into McpError,
    #    connect_to_relay's response hook preserves Retry-After on RelayToolError.
    captured_clients = []

    class _FakeHttpClient:
        def __init__(self, headers, timeout=None):
            self.headers = headers
            self.timeout = timeout
            self.event_hooks = {"response": []}

        async def __aenter__(self):
            captured_clients.append(self)
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(relay_mod.httpx2, "AsyncClient", _FakeHttpClient)

    @asynccontextmanager
    async def _fake_streamable_http(url: str, *, http_client=None):
        yield object(), object()

    class _Post503Session:
        def __init__(self, _r, _w):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def initialize(self):
            req = httpx2.Request("POST", TEST_RELAY_URL)
            resp = httpx2.Response(503, request=req, headers={"Retry-After": "7"})
            for hook in captured_clients[-1].event_hooks["response"]:
                await hook(resp)
            raise RuntimeError("Server returned an error response")

    monkeypatch.setattr(relay_mod, "streamable_http_client", _fake_streamable_http)
    monkeypatch.setattr(relay_mod, "ClientSession", _Post503Session)

    with pytest.raises(RelayToolError) as exc_post_503:
        asyncio.run(RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY).endpoint_inbox_next())
    assert not isinstance(exc_post_503.value, RelayAuthError)
    assert exc_post_503.value.status_code == 503
    assert _extract_retry_after_from_exception(exc_post_503.value) == pytest.approx(7.0)

    # 3. Same hook classifies POST 401 hidden behind McpError("Server returned an error response") as RelayAuthError.
    class _Post401Session(_Post503Session):
        async def initialize(self):
            req = httpx2.Request("POST", TEST_RELAY_URL)
            resp = httpx2.Response(401, request=req)
            for hook in captured_clients[-1].event_hooks["response"]:
                await hook(resp)
            raise RuntimeError("Server returned an error response")

    monkeypatch.setattr(relay_mod, "ClientSession", _Post401Session)

    with pytest.raises(RelayAuthError) as exc_post_401:
        asyncio.run(RelayClient(TEST_RELAY_URL, TEST_RELAY_KEY).endpoint_inbox_next())
    assert exc_post_401.value.status_code == 401
