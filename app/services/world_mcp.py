"""Generic role-separated MCP client for dynamic Sim Hours world discovery & tool calls."""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import httpx2
import jsonschema
import mcp.types as types
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import (
    MCP_DEFAULT_SSE_READ_TIMEOUT,
    MCP_DEFAULT_TIMEOUT,
)

from app.config import redact_secret
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)

ROLE_FACTORY = "factory"
ROLE_APP = "app"
VALID_WORLD_ROLES = frozenset({ROLE_FACTORY, ROLE_APP})

FACTORY_ONLY_TOOLS = frozenset(
    {
        "view",
        "ask_person",
        "mark_build_complete",
        "report_change_live",
    }
)

MAX_PAGINATION_PAGES = 100

HttpClientFactory = Callable[[dict[str, str]], Any]
SessionFactory = Callable[[str, str], AsyncIterator[Any]]


class WorldMcpError(Exception):
    """Base exception for sanitized World MCP client errors."""


class WorldMcpConfigError(WorldMcpError, ValueError):
    """Raised when World MCP client URL, token, role, or timeout config is invalid."""


class WorldMcpValidationError(WorldMcpError, ValueError):
    """Raised when tool names, arguments, or catalog checks fail."""


class WorldMcpRoleError(WorldMcpValidationError):
    """Raised when a role attempts to invoke a disallowed tool category."""


class WorldMcpToolError(WorldMcpError):
    """Raised when MCP transport or remote tool invocation fails."""

    def __init__(
        self,
        *args: Any,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(*args)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.transient = transient


class WorldMcpAuthError(WorldMcpToolError):
    """Raised when World MCP rejects credentials (HTTP 401/403)."""


class WorldMcpResponseError(WorldMcpError, ValueError):
    """Raised when MCP list_tools or call_tool returns malformed/unsafe data."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _contains_nul_byte(value: Any) -> bool:
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, Mapping):
        return any(
            _contains_nul_byte(k) or _contains_nul_byte(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_nul_byte(item) for item in value)
    return False


def _validate_mcp_url(mcp_url: Any) -> str:
    if not _is_non_empty_string(mcp_url) or _has_control_chars(mcp_url):
        raise WorldMcpConfigError(
            "mcp_url must be a non-empty HTTP(S) URL without control characters."
        )
    if mcp_url != mcp_url.strip():
        raise WorldMcpConfigError(
            "mcp_url must not contain leading or trailing whitespace."
        )
    parsed = urlparse(mcp_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise WorldMcpConfigError(
            "mcp_url must be a valid HTTP(S) URL with a hostname."
        )
    if parsed.username or parsed.password:
        raise WorldMcpConfigError("mcp_url must not embed credentials.")
    return mcp_url


def _validate_token(token: Any) -> str:
    if not isinstance(token, str) or not token.strip():
        raise WorldMcpConfigError("token must be a non-empty string.")
    if _has_control_chars(token) or any(ch.isspace() for ch in token):
        raise WorldMcpConfigError(
            "token must not contain whitespace or control characters."
        )
    return token


def _validate_role(role: Any) -> str:
    if not isinstance(role, str) or role not in VALID_WORLD_ROLES:
        raise WorldMcpConfigError(
            f"role must be one of {sorted(VALID_WORLD_ROLES)}."
        )
    return role


def _validate_positive_timeout(value: Any, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise WorldMcpConfigError(
            f"{field_name} must be a positive finite number."
        )
    return float(value)


_PERMANENT_AUTH_STATUS_CODES = frozenset({401, 403})
_TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 502, 503, 504})
SAFE_RETRYABLE_DISCOVERY_TOOLS = frozenset({"view", "ask_person"})
_HTTP_AUTH_RE = re.compile(
    r"(?i)(?:\bhttp\s+(401|403)\b|\b(401)\s+unauthorized\b|\b(403)\s+forbidden\b|\bstatus_code\s*=\s*(401|403)\b)"
)
_HTTP_TRANSIENT_RE = re.compile(
    r"(?i)(?:\bhttp\s+(429|502|503|504)\b|\b(?:502|503|504)\s+(?:bad gateway|service unavailable|gateway time-?out)\b|\bstatus_code\s*=\s*(429|502|503|504)\b|\btimed?\s*out\b)"
)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    result: list[BaseException] = []
    while queue:
        cur = queue.pop(0)
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(cur, BaseExceptionGroup):
            queue.extend(cur.exceptions)
        else:
            result.append(cur)
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)
    return result


def _parse_retry_after_seconds(
    value: Any,
    *,
    now_epoch: float | None = None,
) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        return num if math.isfinite(num) and num >= 0.0 else None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        numeric = float(stripped)
    except ValueError:
        numeric = None
    if numeric is not None:
        return numeric if math.isfinite(numeric) and numeric >= 0.0 else None
    try:
        parsed_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError):
        return None
    if not isinstance(parsed_dt, datetime):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    ref = time.time() if now_epoch is None else float(now_epoch)
    delta = parsed_dt.timestamp() - ref
    return max(0.0, delta) if math.isfinite(delta) else None


def _extract_retry_after_from_response(response: Any) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw_value: Any = None
    if isinstance(headers, Mapping):
        for key, val in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                raw_value = val
                break
    elif hasattr(headers, "get"):
        raw_value = headers.get("retry-after")
    return _parse_retry_after_seconds(raw_value)


def _classify_world_transport_exc(
    exc: BaseException,
    *,
    hook_status: int | None = None,
    hook_retry_after: float | None = None,
) -> tuple[int | None, float | None, bool, int | None]:
    auth_status: int | None = None
    status_code: int | None = None
    retry_afters: list[float] = []
    transient = False

    for leaf in _iter_exception_chain(exc):
        if isinstance(leaf, WorldMcpAuthError):
            code = getattr(leaf, "status_code", None)
            auth_status = code if code in _PERMANENT_AUTH_STATUS_CODES else 401
        if isinstance(leaf, WorldMcpToolError) and getattr(leaf, "transient", False):
            transient = True
        explicit_ra = getattr(leaf, "retry_after_s", None)
        if (
            isinstance(explicit_ra, (int, float))
            and not isinstance(explicit_ra, bool)
            and math.isfinite(explicit_ra)
            and explicit_ra >= 0.0
        ):
            retry_afters.append(float(explicit_ra))

        if isinstance(leaf, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
            code = getattr(leaf.response, "status_code", None)
            if isinstance(code, int) and not isinstance(code, bool):
                status_code = status_code or code
                if code in _PERMANENT_AUTH_STATUS_CODES and auth_status is None:
                    auth_status = code
                if code in _TRANSIENT_HTTP_STATUS_CODES:
                    transient = True
            ra = _extract_retry_after_from_response(leaf.response)
            if ra is not None:
                retry_afters.append(ra)
        else:
            leaf_code = getattr(leaf, "status_code", None)
            if isinstance(leaf_code, int) and not isinstance(leaf_code, bool):
                status_code = status_code or leaf_code
                if leaf_code in _PERMANENT_AUTH_STATUS_CODES and auth_status is None:
                    auth_status = leaf_code
                if leaf_code in _TRANSIENT_HTTP_STATUS_CODES:
                    transient = True
            resp = getattr(leaf, "response", None)
            resp_code = getattr(resp, "status_code", None)
            if isinstance(resp_code, int) and not isinstance(resp_code, bool):
                status_code = status_code or resp_code
                if resp_code in _PERMANENT_AUTH_STATUS_CODES and auth_status is None:
                    auth_status = resp_code
                if resp_code in _TRANSIENT_HTTP_STATUS_CODES:
                    transient = True
            ra = _extract_retry_after_from_response(resp)
            if ra is not None:
                retry_afters.append(ra)

        if isinstance(
            leaf,
            (
                TimeoutError,
                asyncio.TimeoutError,
                ConnectionError,
                httpx.TimeoutException,
                httpx.TransportError,
                httpx2.TimeoutException,
                httpx2.TransportError,
            ),
        ):
            transient = True

        msg = str(leaf)
        m_auth = _HTTP_AUTH_RE.search(msg)
        if m_auth is not None and auth_status is None:
            for g in m_auth.groups():
                if g is not None:
                    auth_status = int(g)
                    break
        if _HTTP_TRANSIENT_RE.search(msg):
            transient = True

    if auth_status is None and hook_status in _PERMANENT_AUTH_STATUS_CODES:
        auth_status = hook_status
    if status_code is None and hook_status is not None:
        status_code = hook_status
        if hook_status in _TRANSIENT_HTTP_STATUS_CODES:
            transient = True
    if not retry_afters and hook_retry_after is not None:
        retry_afters.append(hook_retry_after)
    if auth_status is not None:
        transient = False

    return auth_status, (max(retry_afters) if retry_afters else None), transient, status_code


@dataclass
class _WorldTransportState:
    last_status_code: int | None = None
    last_retry_after_s: float | None = None

    def record_response(self, response: Any) -> None:
        try:
            status = getattr(response, "status_code", None)
            if not isinstance(status, int) or isinstance(status, bool):
                return
            if 200 <= status < 400:
                self.last_status_code = None
                self.last_retry_after_s = None
                return
            self.last_status_code = status
            self.last_retry_after_s = _extract_retry_after_from_response(response)
        except Exception:
            return

    def consume_failure(self) -> tuple[int | None, float | None]:
        status = self.last_status_code
        retry_after = self.last_retry_after_s
        self.last_status_code = None
        self.last_retry_after_s = None
        return status, retry_after


_CURRENT_WORLD_STATE: ContextVar[_WorldTransportState | None] = ContextVar(
    "_world_transport_state",
    default=None,
)


def _iter_leaf_exceptions(exc: BaseException) -> list[BaseException]:
    leaves: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, BaseExceptionGroup):
            stack = list(current.exceptions) + stack
            continue
        leaves.append(current)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        elif current.__context__ is not None and not current.__suppress_context__:
            stack.append(current.__context__)
    return leaves


def _format_safe_exception(exc: BaseException, secrets: Sequence[str] = ()) -> str:
    formatted: list[str] = []
    seen: set[str] = set()
    for leaf in _iter_leaf_exceptions(exc):
        detail = redact_secret(str(leaf), secrets).strip()
        entry = f"{type(leaf).__name__}: {detail}" if detail else type(leaf).__name__
        if entry not in seen:
            seen.add(entry)
            formatted.append(entry)
    return "; ".join(formatted) if formatted else redact_secret(str(exc), secrets)


def _raise_if_cancellation(exc: BaseException) -> None:
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        raise exc
    if isinstance(exc, BaseExceptionGroup):
        cancelled, _ = exc.split(
            lambda leaf: isinstance(
                leaf,
                (asyncio.CancelledError, KeyboardInterrupt, SystemExit),
            )
        )
        if cancelled is not None:
            raise exc


def _validate_json_safe_dict(
    value: Any,
    *,
    field_name: str,
    check_secrets: bool = True,
    error_cls: type[Exception] = WorldMcpResponseError,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise error_cls(f"{field_name} must be a mapping.")
    if _contains_nul_byte(value):
        raise error_cls(f"{field_name} must not contain NUL bytes.")
    raw = dict(value)
    if check_secrets:
        try:
            _ensure_no_forbidden_keys(raw, field_name)
        except MoldValidationError as exc:
            raise error_cls(str(exc)) from None
    try:
        serialized = json.dumps(raw, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise error_cls(
            f"{field_name} must be strictly JSON serializable: {exc}"
        ) from None
    if "\x00" in serialized:
        raise error_cls(f"{field_name} must not contain NUL bytes.")
    decoded = json.loads(serialized)
    if _contains_nul_byte(decoded):
        raise error_cls(f"{field_name} must not contain NUL bytes.")
    return decoded


def normalize_tool_metadata(raw_tool: Any) -> dict[str, Any]:
    """Normalize an MCP Tool object or mapping into a safe untrusted catalog entry."""

    if isinstance(raw_tool, Mapping):
        name = raw_tool.get("name")
        title = raw_tool.get("title")
        description = raw_tool.get("description")
        input_schema = (
            raw_tool["input_schema"]
            if "input_schema" in raw_tool
            else raw_tool.get("inputSchema")
        )
        output_schema = (
            raw_tool["output_schema"]
            if "output_schema" in raw_tool
            else raw_tool.get("outputSchema")
        )
    else:
        name = getattr(raw_tool, "name", None)
        title = getattr(raw_tool, "title", None)
        description = getattr(raw_tool, "description", None)
        input_schema = getattr(raw_tool, "input_schema", None)
        if input_schema is None:
            input_schema = getattr(raw_tool, "inputSchema", None)
        output_schema = getattr(raw_tool, "output_schema", None)
        if output_schema is None:
            output_schema = getattr(raw_tool, "outputSchema", None)

    if (
        not _is_non_empty_string(name)
        or _has_control_chars(name)
        or any(ch.isspace() for ch in name)
    ):
        raise WorldMcpResponseError(
            "Tool descriptor.name must be a non-empty identifier without whitespace."
        )

    if title is not None:
        if not isinstance(title, str) or _contains_nul_byte(title):
            raise WorldMcpResponseError(
                f"Tool {name!r} has invalid title metadata."
            )

    if description is not None:
        if not isinstance(description, str) or _contains_nul_byte(description):
            raise WorldMcpResponseError(
                f"Tool {name!r} has invalid description metadata."
            )

    if input_schema is None:
        clean_input_schema: dict[str, Any] = {"type": "object"}
    else:
        clean_input_schema = _validate_json_safe_dict(
            input_schema,
            field_name=f"tool[{name!r}].input_schema",
            check_secrets=True,
            error_cls=WorldMcpResponseError,
        )

    clean_output_schema: dict[str, Any] | None = None
    if output_schema is not None:
        clean_output_schema = _validate_json_safe_dict(
            output_schema,
            field_name=f"tool[{name!r}].output_schema",
            check_secrets=True,
            error_cls=WorldMcpResponseError,
        )

    return {
        "name": name,
        "title": title,
        "description": description,
        "input_schema": clean_input_schema,
        "output_schema": clean_output_schema,
        "trusted": False,
    }


def _extract_tool_error_message(result: Any) -> str:
    content = getattr(result, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        if parts:
            return "; ".join(parts)
    return "MCP tool returned an error."


def _normalize_call_tool_result(
    result: Any,
    *,
    tool_name: str,
    role: str,
    secrets: Sequence[str],
) -> dict[str, Any]:
    if result is None:
        raise WorldMcpResponseError(
            f"MCP tool {tool_name!r} returned None."
        )

    is_error = getattr(result, "is_error", getattr(result, "isError", False))
    if not isinstance(is_error, bool):
        raise WorldMcpResponseError(
            f"MCP tool {tool_name!r} returned non-boolean is_error."
        )
    if is_error:
        safe_err = redact_secret(_extract_tool_error_message(result), secrets)
        raise WorldMcpToolError(
            f"MCP tool {tool_name!r} reported an error: {safe_err}"
        )

    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)

    text_parts: list[str] = []
    content = getattr(result, "content", None)
    if content is not None:
        if not isinstance(content, list):
            raise WorldMcpResponseError(
                f"MCP tool {tool_name!r} returned non-list content."
            )
        for item in content:
            text = getattr(item, "text", None)
            if text is None:
                continue
            if not isinstance(text, str):
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} text content must be a string."
                )
            if "\x00" in text:
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} returned NUL bytes in text content."
                )
            for secret in secrets:
                if secret and secret in text:
                    raise WorldMcpResponseError(
                        f"MCP tool {tool_name!r} response exposed credential material."
                    )
            if text.strip():
                text_parts.append(text)

    combined_text = "\n".join(text_parts) if text_parts else None

    if structured is not None:
        clean_structured = _validate_json_safe_dict(
            structured,
            field_name=f"tool[{tool_name!r}].structured_content",
            check_secrets=True,
            error_cls=WorldMcpResponseError,
        )
        serialized = json.dumps(clean_structured, allow_nan=False)
        for secret in secrets:
            if secret and secret in serialized:
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} response exposed credential material."
                )
        return {
            "tool": tool_name,
            "role": role,
            "trusted": False,
            "data": clean_structured,
            "text": combined_text,
        }

    if combined_text is not None:
        parsed_data: dict[str, Any] | None = None
        try:
            maybe_json = json.loads(combined_text)
        except ValueError:
            maybe_json = None
        if maybe_json is not None:
            if isinstance(maybe_json, Mapping):
                parsed_data = _validate_json_safe_dict(
                    maybe_json,
                    field_name=f"tool[{tool_name!r}].json_text",
                    check_secrets=True,
                    error_cls=WorldMcpResponseError,
                )
            elif _contains_nul_byte(maybe_json):
                raise WorldMcpResponseError(
                    f"MCP tool {tool_name!r} JSON text contained NUL bytes."
                )

        return {
            "tool": tool_name,
            "role": role,
            "trusted": False,
            "data": parsed_data,
            "text": combined_text,
        }

    raise WorldMcpResponseError(
        f"MCP tool {tool_name!r} returned neither structured_content nor text content."
    )


class WorldMcpClient:
    """Role-separated, dependency-injected MCP client with dynamic tool discovery."""

    def __init__(
        self,
        mcp_url: str,
        token: str,
        role: str,
        *,
        session_factory: SessionFactory | None = None,
        http_client_factory: HttpClientFactory | None = None,
        timeout_s: float = MCP_DEFAULT_TIMEOUT,
        sse_read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
        max_transient_retries: int = 2,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 8.0,
    ) -> None:
        self.mcp_url = _validate_mcp_url(mcp_url)
        self._token = _validate_token(token)
        self.role = _validate_role(role)
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory
        self.timeout_s = _validate_positive_timeout(timeout_s, "timeout_s")
        self.sse_read_timeout_s = _validate_positive_timeout(
            sse_read_timeout_s, "sse_read_timeout_s"
        )
        if isinstance(max_transient_retries, bool) or not isinstance(
            max_transient_retries, int
        ) or max_transient_retries < 0:
            raise WorldMcpConfigError("max_transient_retries must be an integer >= 0.")
        if (
            isinstance(retry_base_delay_s, bool)
            or not isinstance(retry_base_delay_s, (int, float))
            or not math.isfinite(float(retry_base_delay_s))
            or float(retry_base_delay_s) < 0.0
        ):
            raise WorldMcpConfigError("retry_base_delay_s must be a finite number >= 0.")
        if (
            isinstance(retry_max_delay_s, bool)
            or not isinstance(retry_max_delay_s, (int, float))
            or not math.isfinite(float(retry_max_delay_s))
            or float(retry_max_delay_s) < float(retry_base_delay_s)
        ):
            raise WorldMcpConfigError("retry_max_delay_s must be >= retry_base_delay_s.")
        self.max_transient_retries = max_transient_retries
        self.retry_base_delay_s = float(retry_base_delay_s)
        self.retry_max_delay_s = float(retry_max_delay_s)
        self._catalog: dict[str, dict[str, Any]] | None = None

    def _compute_retry_delay(
        self,
        attempt: int,
        *,
        retry_after_s: float | None = None,
    ) -> float:
        if self.retry_max_delay_s <= 0.0:
            return 0.0
        base = min(self.retry_base_delay_s * (2**attempt), self.retry_max_delay_s)
        jittered = base * (0.75 + 0.25 * random.random()) if base > 0.0 else 0.0
        if (
            retry_after_s is not None
            and math.isfinite(retry_after_s)
            and retry_after_s >= 0.0
        ):
            return min(self.retry_max_delay_s, max(jittered, float(retry_after_s)))
        return jittered

    def __repr__(self) -> str:
        catalog_count = len(self._catalog) if self._catalog is not None else None
        return (
            f"WorldMcpClient(mcp_url={self.mcp_url!r}, role={self.role!r}, "
            f"discovered_tools={catalog_count})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def get_catalog(self) -> dict[str, dict[str, Any]] | None:
        """Return a detached copy of the discovered tool catalog, if loaded."""

        if self._catalog is None:
            return None
        return json.loads(json.dumps(self._catalog, allow_nan=False))

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[Any]:
        secrets = (self._token,)
        if self._session_factory is not None:
            try:
                async with self._session_factory(
                    self.mcp_url,
                    self._token,
                ) as session:
                    yield session
            except (
                WorldMcpConfigError,
                WorldMcpValidationError,
                WorldMcpResponseError,
                WorldMcpAuthError,
                WorldMcpToolError,
            ):
                raise
            except BaseException as exc:
                _raise_if_cancellation(exc)
                safe_msg = _format_safe_exception(exc, secrets)
                auth_status, retry_after_s, transient, status_code = (
                    _classify_world_transport_exc(exc)
                )
                if auth_status is not None:
                    label = "authentication" if auth_status == 401 else "authorization"
                    raise WorldMcpAuthError(
                        f"World MCP {label} failed (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                raise WorldMcpToolError(
                    f"World MCP session failed: {safe_msg}",
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    transient=transient,
                ) from None
            return

        headers = {"Authorization": f"Bearer {self._token}"}
        default_timeout = httpx2.Timeout(
            self.timeout_s,
            read=self.sse_read_timeout_s,
        )
        transport_state = _WorldTransportState()

        async def _on_http_response(response: httpx2.Response) -> None:
            transport_state.record_response(response)

        def _default_http_client(hdrs: dict[str, str]) -> Any:
            client = httpx2.AsyncClient(headers=hdrs, timeout=default_timeout)
            event_hooks = getattr(client, "event_hooks", None)
            if isinstance(event_hooks, dict):
                response_hooks = event_hooks.get("response")
                if isinstance(response_hooks, list):
                    response_hooks.append(_on_http_response)
                else:
                    event_hooks["response"] = [_on_http_response]
            return client

        client_factory = self._http_client_factory or _default_http_client
        state_token = _CURRENT_WORLD_STATE.set(transport_state)
        try:
            async with client_factory(headers) as http_client:
                async with streamable_http_client(
                    self.mcp_url,
                    http_client=http_client,
                ) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream,
                        write_stream,
                    ) as session:
                        await session.initialize()
                        yield session
        except (
            WorldMcpConfigError,
            WorldMcpValidationError,
            WorldMcpResponseError,
            WorldMcpAuthError,
            WorldMcpToolError,
        ):
            raise
        except BaseException as exc:
            _raise_if_cancellation(exc)
            safe_msg = _format_safe_exception(exc, secrets)
            hook_status, hook_retry_after = transport_state.consume_failure()
            auth_status, retry_after_s, transient, status_code = (
                _classify_world_transport_exc(
                    exc,
                    hook_status=hook_status,
                    hook_retry_after=hook_retry_after,
                )
            )
            if auth_status is not None:
                label = "authentication" if auth_status == 401 else "authorization"
                raise WorldMcpAuthError(
                    f"World MCP {label} failed (HTTP {auth_status}): {safe_msg}",
                    status_code=auth_status,
                ) from None
            raise WorldMcpToolError(
                f"World MCP connection failed: {safe_msg}",
                status_code=status_code,
                retry_after_s=retry_after_s,
                transient=transient,
            ) from None
        finally:
            _CURRENT_WORLD_STATE.reset(state_token)

    async def list_tools(
        self,
        *,
        session: Any = None,
    ) -> list[dict[str, Any]]:
        """Discover and normalize all available tools using MCP cursor pagination."""

        discovered: dict[str, dict[str, Any]] = {}
        ordered_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        async def _fetch_all(active_session: Any) -> None:
            nonlocal cursor
            for _page in range(MAX_PAGINATION_PAGES):
                try:
                    if cursor is None:
                        page_res = await active_session.list_tools()
                    else:
                        page_res = await active_session.list_tools(
                            params=types.PaginatedRequestParams(cursor=cursor)
                        )
                except (
                    WorldMcpConfigError,
                    WorldMcpValidationError,
                    WorldMcpResponseError,
                    WorldMcpAuthError,
                    WorldMcpToolError,
                ):
                    raise
                except BaseException as exc:
                    _raise_if_cancellation(exc)
                    safe_msg = _format_safe_exception(exc, (self._token,))
                    t_state = _CURRENT_WORLD_STATE.get()
                    hook_status, hook_retry_after = (
                        t_state.consume_failure()
                        if t_state is not None
                        else (None, None)
                    )
                    auth_status, retry_after_s, transient, status_code = (
                        _classify_world_transport_exc(
                            exc,
                            hook_status=hook_status,
                            hook_retry_after=hook_retry_after,
                        )
                    )
                    if auth_status is not None:
                        label = "authentication" if auth_status == 401 else "authorization"
                        raise WorldMcpAuthError(
                            f"World MCP {label} failed on list_tools (HTTP {auth_status}): {safe_msg}",
                            status_code=auth_status,
                        ) from None
                    raise WorldMcpToolError(
                        f"World MCP list_tools failed: {safe_msg}",
                        status_code=status_code,
                        retry_after_s=retry_after_s,
                        transient=transient,
                    ) from None

                if page_res is None:
                    raise WorldMcpResponseError(
                        "list_tools returned None."
                    )

                raw_tools = (
                    page_res.get("tools")
                    if isinstance(page_res, Mapping)
                    else getattr(page_res, "tools", None)
                )
                if not isinstance(raw_tools, Sequence) or isinstance(
                    raw_tools, (str, bytes)
                ):
                    raise WorldMcpResponseError(
                        "list_tools result.tools must be a sequence."
                    )

                for raw_tool in raw_tools:
                    normalized = normalize_tool_metadata(raw_tool)
                    tool_name = normalized["name"]
                    if tool_name in discovered:
                        raise WorldMcpResponseError(
                            f"list_tools returned duplicate tool {tool_name!r}."
                        )
                    discovered[tool_name] = normalized
                    ordered_tools.append(normalized)

                if isinstance(page_res, Mapping):
                    next_cursor = (
                        page_res.get("next_cursor")
                        if "next_cursor" in page_res
                        else page_res.get("nextCursor")
                    )
                else:
                    next_cursor = getattr(page_res, "next_cursor", None)
                    if next_cursor is None:
                        next_cursor = getattr(page_res, "nextCursor", None)

                if next_cursor is None:
                    return

                if (
                    not _is_non_empty_string(next_cursor)
                    or _has_control_chars(next_cursor)
                ):
                    raise WorldMcpResponseError(
                        "list_tools returned malformed next_cursor."
                    )
                if next_cursor == cursor or next_cursor in seen_cursors:
                    raise WorldMcpResponseError(
                        "list_tools returned repeated next_cursor."
                    )
                seen_cursors.add(next_cursor)
                cursor = next_cursor

            raise WorldMcpResponseError(
                f"list_tools exceeded maximum pagination depth ({MAX_PAGINATION_PAGES})."
            )

        if session is not None:
            await _fetch_all(session)
        else:
            for attempt in range(self.max_transient_retries + 1):
                discovered.clear()
                ordered_tools.clear()
                cursor = None
                seen_cursors.clear()
                try:
                    async with self.open_session() as active_session:
                        await _fetch_all(active_session)
                    break
                except WorldMcpAuthError:
                    raise
                except WorldMcpToolError as exc:
                    if not exc.transient or attempt >= self.max_transient_retries:
                        raise
                    delay = self._compute_retry_delay(
                        attempt,
                        retry_after_s=exc.retry_after_s,
                    )
                    if delay > 0.0:
                        await asyncio.sleep(delay)

        self._catalog = discovered
        return json.loads(json.dumps(ordered_tools, allow_nan=False))

    def _validate_call(
        self,
        name: Any,
        arguments: Any,
    ) -> tuple[str, dict[str, Any]]:
        if (
            not _is_non_empty_string(name)
            or _has_control_chars(name)
            or any(ch.isspace() for ch in name)
        ):
            raise WorldMcpValidationError(
                "Tool name must be a non-empty identifier without whitespace."
            )

        if self.role == ROLE_FACTORY and name not in FACTORY_ONLY_TOOLS:
            raise WorldMcpRoleError(
                f"Role 'factory' cannot invoke domain tool {name!r}."
            )
        if self.role == ROLE_APP and name in FACTORY_ONLY_TOOLS:
            raise WorldMcpRoleError(
                f"Role 'app' cannot invoke factory-only tool {name!r}."
            )

        if self._catalog is None:
            raise WorldMcpValidationError(
                "Tool catalog has not been discovered; call list_tools() before call_tool()."
            )
        tool_meta = self._catalog.get(name)
        if tool_meta is None:
            raise WorldMcpValidationError(
                f"Tool {name!r} is not present in the discovered {self.role!r} catalog."
            )

        if arguments is None:
            clean_args: dict[str, Any] = {}
        else:
            clean_args = _validate_json_safe_dict(
                arguments,
                field_name=f"arguments[{name!r}]",
                check_secrets=True,
                error_cls=WorldMcpValidationError,
            )

        input_schema = tool_meta.get("input_schema")
        if input_schema is not None:
            try:
                jsonschema.validate(instance=clean_args, schema=input_schema)
            except jsonschema.ValidationError as exc:
                raise WorldMcpValidationError(
                    f"Arguments for tool {name!r} failed schema validation: "
                    f"{redact_secret(exc.message, (self._token,))}"
                ) from None
            except jsonschema.SchemaError as exc:
                raise WorldMcpResponseError(
                    f"Discovered input_schema for tool {name!r} is invalid: {exc.message}"
                ) from None

        return name, clean_args

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        session: Any = None,
    ) -> dict[str, Any]:
        """Validate role, catalog membership, and arguments, then invoke an MCP tool."""

        clean_name, clean_args = self._validate_call(name, arguments)

        async def _invoke(active_session: Any) -> Any:
            try:
                return await active_session.call_tool(clean_name, clean_args)
            except (
                WorldMcpConfigError,
                WorldMcpValidationError,
                WorldMcpResponseError,
                WorldMcpAuthError,
                WorldMcpToolError,
            ):
                raise
            except BaseException as exc:
                _raise_if_cancellation(exc)
                safe_msg = _format_safe_exception(exc, (self._token,))
                t_state = _CURRENT_WORLD_STATE.get()
                hook_status, hook_retry_after = (
                    t_state.consume_failure()
                    if t_state is not None
                    else (None, None)
                )
                auth_status, retry_after_s, transient, status_code = (
                    _classify_world_transport_exc(
                        exc,
                        hook_status=hook_status,
                        hook_retry_after=hook_retry_after,
                    )
                )
                if auth_status is not None:
                    label = "authentication" if auth_status == 401 else "authorization"
                    raise WorldMcpAuthError(
                        f"World MCP {label} failed calling {clean_name!r} (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                raise WorldMcpToolError(
                    f"Failed calling World MCP tool {clean_name!r}: {safe_msg}",
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    transient=transient,
                ) from None

        if session is not None:
            raw_result = await _invoke(session)
        elif clean_name in SAFE_RETRYABLE_DISCOVERY_TOOLS:
            raw_result = None
            for attempt in range(self.max_transient_retries + 1):
                try:
                    async with self.open_session() as active_session:
                        raw_result = await _invoke(active_session)
                    break
                except WorldMcpAuthError:
                    raise
                except WorldMcpToolError as exc:
                    if not exc.transient or attempt >= self.max_transient_retries:
                        raise
                    delay = self._compute_retry_delay(
                        attempt,
                        retry_after_s=exc.retry_after_s,
                    )
                    if delay > 0.0:
                        await asyncio.sleep(delay)
        else:
            async with self.open_session() as active_session:
                raw_result = await _invoke(active_session)

        t_state = _CURRENT_WORLD_STATE.get()
        if t_state is not None:
            t_state.consume_failure()

        return _normalize_call_tool_result(
            raw_result,
            tool_name=clean_name,
            role=self.role,
            secrets=(self._token,),
        )
