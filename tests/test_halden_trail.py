import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager

import httpx2
import mcp.types as types
import pytest

from app.handlers import submit_order
from app.order_store import OrderStore
from app.services.halden_trail import (
    HaldenTrailClient,
    HaldenTrailResponseError,
    HaldenTrailToolError,
    HaldenTrailValidationError,
)


class FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.initialized = False

    async def initialize(self):
        self.initialized = True

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return await self.handler(name, arguments)


def _make_session_factory(handler, created_sessions=None):
    @asynccontextmanager
    async def _factory(mcp_url, factory_token):
        session = FakeSession(handler)
        if created_sessions is not None:
            created_sessions.append((mcp_url, factory_token, session))
        yield session

    return _factory


def _valid_release():
    return {
        "product_id": "prod-001",
        "version": "1.0.0",
        "repo_url": "https://git.example.com/org/prod-001",
        "commit_sha": "a1b2c3d4",
        "image_digest": f"sha256:{'a1b2c3d4' * 8}",
        "webhook_url": "https://harness.example.com/webhook",
        "endpoints": {"api": "https://prod.example.com/api"},
        "notes": "Verified build ready.",
    }


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        None,
        123,
        "ftp://example.com/mcp",
        "/relative/mcp",
        "https://",
        "https://user:pass@example.com/mcp",
    ],
)
def test_rejects_missing_or_invalid_mcp_url(bad_url):
    with pytest.raises(HaldenTrailValidationError):
        HaldenTrailClient(bad_url, "valid-factory-token")


@pytest.mark.parametrize(
    "bad_token",
    ["", "   ", "\t\n", None, 123, "bad\ntoken", "bad\x00token"],
)
def test_rejects_missing_or_empty_factory_token(bad_token):
    with pytest.raises(HaldenTrailValidationError):
        HaldenTrailClient("https://halden.example.com/mcp", bad_token)


def test_default_transport_passes_bearer_auth_to_http_client(monkeypatch):
    captured_headers = []
    captured_streams = []
    fake_session = FakeSession(
        lambda name, args: _async_return(
            types.CallToolResult(
                structured_content={"phase": "discovery"},
                content=[],
            )
        )
    )

    class FakeHttpClient:
        def __init__(self, headers):
            captured_headers.append(headers)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None):
        captured_streams.append((url, http_client))
        yield ("read-stream", "write-stream")

    @asynccontextmanager
    async def fake_client_session(read_stream, write_stream):
        assert (read_stream, write_stream) == ("read-stream", "write-stream")
        yield fake_session

    monkeypatch.setattr(
        "app.services.halden_trail.streamable_http_client",
        fake_streamable_http_client,
    )
    monkeypatch.setattr(
        "app.services.halden_trail.ClientSession",
        fake_client_session,
    )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-secret-bearer-999",
        http_client_factory=FakeHttpClient,
    )

    result = asyncio.run(client.view())

    assert result == {"phase": "discovery"}
    assert captured_headers == [
        {"Authorization": "Bearer ftok-secret-bearer-999"}
    ]
    assert captured_streams[0][0] == "https://halden.example.com/mcp"
    assert fake_session.initialized is True
    assert fake_session.calls == [("view", None)]


async def _async_return(value):
    return value


def test_view_calls_exact_tool_with_no_arguments():
    sessions = []
    expected = {
        "brief": "Build returns desk",
        "people": [{"id": "p-1", "name": "Alex", "role": "Owner"}],
        "virtual_now": "2026-12-16T09:00:00Z",
        "phase": "discovery",
    }

    async def handler(name, arguments):
        return types.CallToolResult(structured_content=expected, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    result = asyncio.run(client.view())

    assert result == expected
    assert sessions[0][2].calls == [("view", None)]


def test_ask_person_forwards_exact_args_and_rejects_over_500_chars():
    sessions = []

    async def handler(name, arguments):
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text='{"reply": "30 day return window"}',
                )
            ]
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    exact_500 = "q" * 500
    reply = asyncio.run(client.ask_person("p-1", exact_500))

    assert reply == {"reply": "30 day return window"}
    assert sessions[0][2].calls == [
        ("ask_person", {"persona_id": "p-1", "question": exact_500})
    ]

    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.ask_person("p-1", "q" * 501))

    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.ask_person("   ", "Valid question?"))

    assert len(sessions) == 1


def test_mark_build_complete_forwards_official_release_and_product_id():
    sessions = []
    expected_response = {
        "order_id": "order-001",
        "product_id": "prod-001",
        "version": "1.0.0",
        "seq": 1,
        "repeat": False,
    }

    async def handler(name, arguments):
        return types.CallToolResult(
            structured_content=expected_response,
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    release = _valid_release()
    result = asyncio.run(client.mark_build_complete("order-001", release))

    assert result == expected_response
    assert sessions[0][2].calls == [
        (
            "mark_build_complete",
            {
                "order_id": "order-001",
                "release": release,
            },
        )
    ]

    # Missing version or invalid product_id/commit_sha must be rejected.
    no_version = _valid_release()
    del no_version["version"]
    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", no_version))

    empty_product = _valid_release()
    empty_product["product_id"] = "   "
    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", empty_product))

    bad_sha = _valid_release()
    bad_sha["commit_sha"] = "not-hex"
    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", bad_sha))


def test_mark_build_complete_accepts_version_only_and_individual_optional_fields():
    sessions = []

    async def handler(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": arguments["order_id"],
                "product_id": "prod-001",
                "version": arguments["release"]["version"],
                "seq": 10,
                "repeat": False,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    version_only_result = asyncio.run(
        client.mark_build_complete("order-001", {"version": "1.0.0"})
    )
    assert version_only_result["version"] == "1.0.0"
    assert sessions[0][2].calls == [
        ("mark_build_complete", {"order_id": "order-001", "release": {"version": "1.0.0"}})
    ]

    with_commit = asyncio.run(
        client.mark_build_complete(
            "order-001",
            {"version": "1.0.1", "commit_sha": "deadbeef", "notes": "Verified locally"},
        )
    )
    assert with_commit["version"] == "1.0.1"
    assert sessions[1][2].calls == [
        (
            "mark_build_complete",
            {
                "order_id": "order-001",
                "release": {
                    "version": "1.0.1",
                    "commit_sha": "deadbeef",
                    "notes": "Verified locally",
                },
            },
        )
    ]


def test_report_change_live_forwards_exact_official_arguments():
    sessions = []

    async def handler(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": arguments["order_id"],
                "version": arguments["version"],
                "seq": 12 if arguments["order_id"] == "order-002" else 13,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    endpoints = {"web": "https://prod.example.com"}
    result = asyncio.run(
        client.report_change_live(
            "order-002",
            "2.0.0",
            "deadbeef",
            endpoints=endpoints,
        )
    )
    assert result == {
        "order_id": "order-002",
        "version": "2.0.0",
        "seq": 12,
    }
    assert sessions[0][2].calls == [
        (
            "report_change_live",
            {
                "order_id": "order-002",
                "version": "2.0.0",
                "commit_sha": "deadbeef",
                "endpoints": endpoints,
            },
        )
    ]

    # When endpoints is None, it is omitted from arguments.
    asyncio.run(
        client.report_change_live("order-003", "2.0.1", "cafe1234")
    )
    assert sessions[1][2].calls == [
        (
            "report_change_live",
            {
                "order_id": "order-003",
                "version": "2.0.1",
                "commit_sha": "cafe1234",
            },
        )
    ]

    # When commit_sha is omitted/None, it is omitted per Factory Contract v1.
    res_no_commit = asyncio.run(
        client.report_change_live("order-004", "2.0.2")
    )
    assert res_no_commit == {
        "order_id": "order-004",
        "version": "2.0.2",
        "seq": 13,
    }
    assert sessions[2][2].calls == [
        (
            "report_change_live",
            {
                "order_id": "order-004",
                "version": "2.0.2",
            },
        )
    ]

    # Invalid explicit commit_sha still fails validation.
    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(
            client.report_change_live("order-005", "2.0.3", commit_sha="not-hex")
        )


def test_mcp_tool_errors_and_no_auto_retry_on_mutating_calls():
    calls = 0

    async def error_handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(
            is_error=True,
            content=[
                types.TextContent(
                    type="text",
                    text="Build rejected with token ftok-super-secret",
                )
            ],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-super-secret",
        session_factory=_make_session_factory(error_handler),
    )

    with pytest.raises(HaldenTrailToolError) as exc_info:
        asyncio.run(client.mark_build_complete("order-001", _valid_release()))

    assert calls == 1
    assert "ftok-super-secret" not in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_result",
    [
        None,
        types.CallToolResult(content=[]),
        types.CallToolResult(
            content=[types.TextContent(type="text", text="{invalid-json")]
        ),
        types.CallToolResult(
            content=[types.TextContent(type="text", text='["not-a-dict"]')]
        ),
    ],
)
def test_malformed_responses_are_rejected_clearly(bad_result):
    async def bad_handler(name, arguments):
        return bad_result

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(bad_handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.view())


def test_token_never_appears_in_repr_logs_exceptions_returns_or_sqlite(
    tmp_path,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.DEBUG)
    secret_token = "ftok-never-leak-777"
    db_path = tmp_path / "test_orders.sqlite3"
    store = OrderStore(db_path)
    monkeypatch.setattr("app.handlers.orders", store)

    submit_order(
        order_id="order-sec",
        run_id="run-sec",
        kind="new_product",
        client_name="Client",
        request_text="Build app",
        world={
            "mcp_url": "https://halden.example.com/mcp",
            "factory_token": secret_token,
        },
        virtual_now="2026-12-16T09:00:00Z",
    )

    async def crashing_handler(name, arguments):
        raise RuntimeError(f"Transport failed using {secret_token}")

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        secret_token,
        session_factory=_make_session_factory(crashing_handler),
    )

    assert secret_token not in repr(client)

    with pytest.raises(HaldenTrailToolError) as exc_info:
        asyncio.run(client.view())
    assert secret_token not in str(exc_info.value)

    # Also verify a tool returning the token in payload is rejected safely.
    async def leaky_handler(name, arguments):
        return types.CallToolResult(
            structured_content={"leaked": secret_token},
            content=[],
        )

    leaky_client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        secret_token,
        session_factory=_make_session_factory(leaky_handler),
    )
    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(leaky_client.view())

    # Confirm zero logs and zero SQLite rows contain the token.
    assert secret_token not in caplog.text

    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT data_json FROM orders"
        ).fetchall()
    finally:
        connection.close()
    assert all(secret_token not in row[0] for row in rows)


@pytest.mark.parametrize(
    "valid_sha",
    [
        "a1b2c3d",
        "0123456789abcdef" * 4,
        "ABCDEF0123456789" * 4,
    ],
)
def test_mark_build_complete_accepts_valid_commit_sha_lengths(valid_sha):
    sessions = []

    async def handler(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "prod-001",
                "version": "1.0.0",
                "seq": 7,
                "repeat": True,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    release = _valid_release()
    release["commit_sha"] = valid_sha
    result = asyncio.run(client.mark_build_complete("order-001", release))

    assert result["seq"] == 7
    assert result["repeat"] is True
    assert sessions[0][2].calls[0][1]["release"]["commit_sha"] == valid_sha


@pytest.mark.parametrize(
    "bad_sha",
    [
        "",
        "   ",
        "123456",
        "a" * 65,
        "g123456",
        "a1b2c3-",
        1234567,
        False,
    ],
)
def test_mark_build_complete_rejects_invalid_commit_sha(bad_sha):
    sessions = []

    async def handler(name, arguments):
        raise AssertionError("MCP session must not be called for invalid SHA")

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    release = _valid_release()
    release["commit_sha"] = bad_sha
    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", release))

    assert sessions == []


@pytest.mark.parametrize(
    "valid_digest",
    [
        f"sha256:{'0123456789abcdef' * 4}",
        f"sha256:{'ABCDEF0123456789' * 4}",
    ],
)
def test_mark_build_complete_accepts_valid_sha256_digest(valid_digest):
    async def handler(name, arguments):
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "prod-001",
                "version": "1.0.0",
                "seq": 2,
                "repeat": False,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    release = _valid_release()
    release["image_digest"] = valid_digest
    result = asyncio.run(client.mark_build_complete("order-001", release))

    assert result["version"] == "1.0.0"


@pytest.mark.parametrize(
    "bad_digest",
    [
        None,
        "",
        "   ",
        "deadbeef",
        "sha256:deadbeef",
        f"sha512:{'a' * 64}",
        f"SHA256:{'a' * 64}",
        'a' * 64,
        f"sha256:{'a' * 63}",
        f"sha256:{'a' * 65}",
        f"sha256:{'g' * 64}",
        f"sha256:{'a' * 63} ",
    ],
)
def test_mark_build_complete_rejects_invalid_image_digest(bad_digest):
    sessions = []

    async def handler(name, arguments):
        raise AssertionError("MCP session must not be called for invalid digest")

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    release = _valid_release()
    if bad_digest is None:
        release["image_digest"] = 123
    else:
        release["image_digest"] = bad_digest

    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", release))

    assert sessions == []


@pytest.mark.parametrize(
    "secret_release_patch",
    [
        {"token": "tok-1"},
        {"endpoints": {"api_key": "key-1"}},
        {"endpoints": {"nested": {"oauth_client_secret": "sec-1"}}},
        {"endpoints": [{"headers": {"authorization": "Bearer abc"}}]},
        {"endpoints": [{"service_api_key": "key-2"}]},
    ],
)
def test_mark_build_complete_rejects_nested_forbidden_secret_keys(
    secret_release_patch,
):
    sessions = []

    async def handler(name, arguments):
        raise AssertionError("MCP session must not be called when secrets exist")

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler, sessions),
    )

    release = _valid_release()
    release.update(secret_release_patch)

    with pytest.raises(HaldenTrailValidationError):
        asyncio.run(client.mark_build_complete("order-001", release))

    assert sessions == []


@pytest.mark.parametrize(
    "missing_field",
    ["order_id", "product_id", "version", "seq", "repeat"],
)
def test_mark_build_complete_rejects_missing_factory_response_fields(
    missing_field,
):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        payload = {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": 3,
            "repeat": False,
        }
        del payload[missing_field]
        return types.CallToolResult(structured_content=payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.mark_build_complete("order-001", _valid_release()))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"order_id": "order-002", "version": "2.0.0"},  # missing seq
        {"order_id": "order-002", "version": "2.0.0", "seq": True},
        {"order_id": "order-002", "version": "2.0.0", "seq": "12"},
        {"order_id": "order-other", "version": "2.0.0", "seq": 12},
        {"order_id": "", "version": "2.0.0", "seq": 12},
        {"order_id": "order-002", "version": "1.0.0", "seq": 12},
        {"order_id": "order-002", "version": " ", "seq": 12},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "ok": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "accepted": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "status": "rejected"},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "error": "boom"},
    ],
)
def test_report_change_live_rejects_malformed_or_failed_responses(bad_payload):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(structured_content=bad_payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.report_change_live("order-002", "2.0.0", "deadbeef"))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_seq",
    [True, False, None, "1", 1.5, [1]],
)
def test_mark_build_complete_rejects_invalid_seq_type(bad_seq):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "prod-001",
                "version": "1.0.0",
                "seq": bad_seq,
                "repeat": False,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.mark_build_complete("order-001", _valid_release()))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"order_id": "order-002", "version": "2.0.0"},  # missing seq
        {"order_id": "order-002", "version": "2.0.0", "seq": True},
        {"order_id": "order-002", "version": "2.0.0", "seq": "12"},
        {"order_id": "order-other", "version": "2.0.0", "seq": 12},
        {"order_id": "", "version": "2.0.0", "seq": 12},
        {"order_id": "order-002", "version": "1.0.0", "seq": 12},
        {"order_id": "order-002", "version": " ", "seq": 12},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "ok": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "accepted": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "status": "rejected"},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "error": "boom"},
    ],
)
def test_report_change_live_rejects_malformed_or_failed_responses(bad_payload):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(structured_content=bad_payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.report_change_live("order-002", "2.0.0", "deadbeef"))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_repeat",
    [None, 0, 1, "false", "true", []],
)
def test_mark_build_complete_rejects_invalid_repeat_type(bad_repeat):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(
            structured_content={
                "order_id": "order-001",
                "product_id": "prod-001",
                "version": "1.0.0",
                "seq": 1,
                "repeat": bad_repeat,
            },
            content=[],
        )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.mark_build_complete("order-001", _valid_release()))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"order_id": "order-002", "version": "2.0.0"},  # missing seq
        {"order_id": "order-002", "version": "2.0.0", "seq": True},
        {"order_id": "order-002", "version": "2.0.0", "seq": "12"},
        {"order_id": "order-other", "version": "2.0.0", "seq": 12},
        {"order_id": "", "version": "2.0.0", "seq": 12},
        {"order_id": "order-002", "version": "1.0.0", "seq": 12},
        {"order_id": "order-002", "version": " ", "seq": 12},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "ok": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "accepted": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "status": "rejected"},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "error": "boom"},
    ],
)
def test_report_change_live_rejects_malformed_or_failed_responses(bad_payload):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(structured_content=bad_payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.report_change_live("order-002", "2.0.0", "deadbeef"))

    assert calls == 1


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("order_id", "order-other"),
        ("order_id", "   "),
        ("product_id", "prod-other"),
        ("product_id", ""),
        ("version", "2.0.0"),
        ("version", None),
    ],
)
def test_mark_build_complete_rejects_mismatched_identifiers_or_version(
    field,
    bad_value,
):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        payload = {
            "order_id": "order-001",
            "product_id": "prod-001",
            "version": "1.0.0",
            "seq": 1,
            "repeat": False,
        }
        payload[field] = bad_value
        return types.CallToolResult(structured_content=payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.mark_build_complete("order-001", _valid_release()))

    assert calls == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"order_id": "order-002", "version": "2.0.0"},  # missing seq
        {"order_id": "order-002", "version": "2.0.0", "seq": True},
        {"order_id": "order-002", "version": "2.0.0", "seq": "12"},
        {"order_id": "order-other", "version": "2.0.0", "seq": 12},
        {"order_id": "", "version": "2.0.0", "seq": 12},
        {"order_id": "order-002", "version": "1.0.0", "seq": 12},
        {"order_id": "order-002", "version": " ", "seq": 12},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "ok": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "accepted": False},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "status": "rejected"},
        {"order_id": "order-002", "version": "2.0.0", "seq": 12, "error": "boom"},
    ],
)
def test_report_change_live_rejects_malformed_or_failed_responses(bad_payload):
    calls = 0

    async def handler(name, arguments):
        nonlocal calls
        calls += 1
        return types.CallToolResult(structured_content=bad_payload, content=[])

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-123",
        session_factory=_make_session_factory(handler),
    )

    with pytest.raises(HaldenTrailResponseError):
        asyncio.run(client.report_change_live("order-002", "2.0.0", "deadbeef"))

    assert calls == 1


def test_default_http_client_configures_30s_timeout(monkeypatch):
    captured_clients = []
    fake_session = FakeSession(
        lambda name, args: _async_return(
            types.CallToolResult(
                structured_content={"phase": "discovery"},
                content=[],
            )
        )
    )

    @asynccontextmanager
    async def fake_streamable_http_client(url, *, http_client=None):
        captured_clients.append((url, http_client, http_client.timeout))
        yield ("read-stream", "write-stream")

    @asynccontextmanager
    async def fake_client_session(read_stream, write_stream):
        assert (read_stream, write_stream) == ("read-stream", "write-stream")
        yield fake_session

    monkeypatch.setattr(
        "app.services.halden_trail.streamable_http_client",
        fake_streamable_http_client,
    )
    monkeypatch.setattr(
        "app.services.halden_trail.ClientSession",
        fake_client_session,
    )

    client = HaldenTrailClient(
        "https://halden.example.com/mcp",
        "ftok-secret-timeout-check",
    )

    result = asyncio.run(client.view())

    assert result == {"phase": "discovery"}
    assert len(captured_clients) == 1
    url, http_client, timeout = captured_clients[0]
    assert url == "https://halden.example.com/mcp"
    assert isinstance(http_client, httpx2.AsyncClient)
    assert timeout == httpx2.Timeout(30.0)
    assert http_client.headers["Authorization"] == "Bearer ftok-secret-timeout-check"
