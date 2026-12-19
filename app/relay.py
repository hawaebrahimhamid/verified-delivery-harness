"""Relay MCP client, confirmed tool wrappers, and payload validation."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx
import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import (
    MCP_DEFAULT_SSE_READ_TIMEOUT,
    MCP_DEFAULT_TIMEOUT,
)

from app import handlers as factory_handlers
from app.contract import REQUIRED_TOOLS
from app.order_store import OrderStore, orders as default_orders
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)
from app.policies.webhook import WebhookSignatureError, WebhookValidationError
from app.services.runtime_state import runtime_state
from app.services.webhook import (
    UnsupportedWebhookEventError,
    WebhookConflictError,
    WebhookCredentialError,
    WebhookNotConfiguredError,
    WebhookPostVerifyCallback,
    WebhookSecretResolver,
    WebhookService,
    WebhookStorageError,
)

logger = logging.getLogger(__name__)

ENV_RELAY_URL = "SIMHOURS_RELAY_URL"
ENV_RELAY_KEY = "SIMHOURS_RELAY_KEY"

DEFAULT_RELAY_WAIT_S = 20
MIN_RELAY_WAIT_S = 0
MAX_RELAY_WAIT_S = 25
MAX_RELAY_REPLY_BYTES = 65_536

SUPPORTED_RELAY_KINDS = frozenset({"call", "health", "webhook", "probe"})
VALID_RELAY_REPLY_STATUSES = frozenset(
    {"accepted", "duplicate", "expired", "unknown"}
)

_UNSET = object()

_SENSITIVE_VALUE_RE = re.compile(
    r"(?i)(?:authorization\s*[:=]\s*(?:(?:bearer|basic)\s+)?['\"]?[^\s'\";,}\]]+['\"]?|bearer\s+\S+|basic\s+\S+|swrelay\.v1\.[A-Za-z0-9._-]+|whsec_[A-Za-z0-9+/=_-]+)"
)

HttpClientFactory = Callable[[dict[str, str]], Any]
SessionFactory = Callable[[str, str], AsyncIterator[Any]]
KindParser = Callable[[dict[str, Any]], dict[str, Any]]


class RelayConfigError(ValueError):
    """Raised when Relay URL, key, or environment configuration is invalid."""


class RelayValidationError(ValueError):
    """Raised when Relay tool inputs, reply payloads, or message fields are invalid."""


class RelayToolError(Exception):
    """Raised when Relay transport or MCP tool invocation fails."""

    def __init__(
        self,
        *args: Any,
        retry_after_s: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(*args)
        self.retry_after_s = retry_after_s
        self.status_code = status_code


class RelayAuthError(RelayToolError):
    """Raised when the Relay endpoint rejects credentials (HTTP 401/403)."""


class RelayResponseError(ValueError):
    """Raised when a Relay MCP tool returns a missing or malformed response."""


@dataclass(frozen=True)
class RelayConfig:
    """Validated runtime configuration for the Sim Hours MCP Relay."""

    relay_url: str
    relay_key: str = field(repr=False)

    def __repr__(self) -> str:
        return f"RelayConfig(relay_url={self.relay_url!r})"


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _validate_non_empty_identifier(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise RelayValidationError(f"{field_name} must be a non-empty string.")
    if _has_control_chars(value):
        raise RelayValidationError(
            f"{field_name} must not contain control characters or NUL bytes."
        )
    return value


def validate_relay_url(relay_url: Any) -> str:
    """Validate an HTTP(S) Relay endpoint URL without embedded credentials."""

    if not _is_non_empty_string(relay_url) or _has_control_chars(relay_url):
        raise RelayConfigError(
            "relay_url must be a non-empty string without control characters."
        )
    if relay_url != relay_url.strip():
        raise RelayConfigError(
            "relay_url must not contain leading or trailing whitespace."
        )

    parsed = urlparse(relay_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise RelayConfigError(
            "relay_url must be a valid HTTP(S) URL with a hostname."
        )
    if parsed.username or parsed.password:
        raise RelayConfigError("relay_url must not embed credentials.")
    return relay_url


def validate_relay_key(relay_key: Any) -> str:
    """Validate a non-empty Relay authentication secret."""

    if not isinstance(relay_key, str) or not relay_key.strip():
        raise RelayConfigError("relay_key must be a non-empty string.")
    if _has_control_chars(relay_key) or any(ch.isspace() for ch in relay_key):
        raise RelayConfigError(
            "relay_key must not contain whitespace or control characters."
        )
    return relay_key


def load_relay_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = False,
) -> RelayConfig:
    """Load and validate Relay configuration from environment variables."""

    if env is None and load_dotenv_file:
        load_dotenv()

    source = env if env is not None else os.environ
    raw_url = source.get(ENV_RELAY_URL)
    raw_key = source.get(ENV_RELAY_KEY)

    if not _is_non_empty_string(raw_url):
        raise RelayConfigError(
            f"Missing required Relay configuration {ENV_RELAY_URL!r}."
        )
    if not _is_non_empty_string(raw_key):
        raise RelayConfigError(
            f"Missing required Relay configuration {ENV_RELAY_KEY!r}."
        )

    return RelayConfig(
        relay_url=validate_relay_url(raw_url),
        relay_key=validate_relay_key(raw_key),
    )


def scrub_relay_secrets(
    text: str,
    secrets: Sequence[str] = (),
) -> str:
    """Redact Relay keys, bearer headers, and token prefixes from text."""

    cleaned = str(text)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return _SENSITIVE_VALUE_RE.sub("[REDACTED]", cleaned)


_PERMANENT_AUTH_STATUS_CODES = frozenset({401, 403})

_HTTP_AUTH_RE = re.compile(
    r"(?i)(?:\bhttp\s+(401|403)\b|\b(401)\s+unauthorized\b|\b(403)\s+forbidden\b|\bstatus_code\s*=\s*(401|403)\b)"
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


def _detect_relay_auth_status(exc: BaseException) -> int | None:
    for leaf in _iter_exception_chain(exc):
        if isinstance(leaf, RelayAuthError):
            code = getattr(leaf, "status_code", None)
            return code if code in _PERMANENT_AUTH_STATUS_CODES else 401
        if isinstance(leaf, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
            code = getattr(leaf.response, "status_code", None)
            if code in _PERMANENT_AUTH_STATUS_CODES:
                return int(code)
        status_code = getattr(leaf, "status_code", None)
        if (
            isinstance(status_code, int)
            and not isinstance(status_code, bool)
            and status_code in _PERMANENT_AUTH_STATUS_CODES
        ):
            return status_code
        response = getattr(leaf, "response", None)
        resp_code = getattr(response, "status_code", None)
        if (
            isinstance(resp_code, int)
            and not isinstance(resp_code, bool)
            and resp_code in _PERMANENT_AUTH_STATUS_CODES
        ):
            return resp_code
        match = _HTTP_AUTH_RE.search(str(leaf))
        if match is not None:
            for group in match.groups():
                if group is not None:
                    return int(group)
    return None


def _is_relay_auth_exception(exc: BaseException) -> bool:
    return _detect_relay_auth_status(exc) is not None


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
    if not math.isfinite(delta):
        return None
    return max(0.0, delta)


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


def _extract_retry_after_from_exception(exc: BaseException) -> float | None:
    found: list[float] = []
    for leaf in _iter_exception_chain(exc):
        explicit = getattr(leaf, "retry_after_s", None)
        if (
            isinstance(explicit, (int, float))
            and not isinstance(explicit, bool)
            and math.isfinite(explicit)
            and explicit >= 0.0
        ):
            found.append(float(explicit))
        resp_delay = _extract_retry_after_from_response(getattr(leaf, "response", None))
        if resp_delay is not None:
            found.append(resp_delay)
    return max(found) if found else None


def _extract_status_code_from_exception(exc: BaseException) -> int | None:
    for leaf in _iter_exception_chain(exc):
        if isinstance(leaf, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
            code = getattr(leaf.response, "status_code", None)
            if isinstance(code, int) and not isinstance(code, bool):
                return code
        code = getattr(leaf, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
        resp_code = getattr(getattr(leaf, "response", None), "status_code", None)
        if isinstance(resp_code, int) and not isinstance(resp_code, bool):
            return resp_code
    return None


@dataclass
class _RelayTransportState:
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


_CURRENT_TRANSPORT_STATE: ContextVar[_RelayTransportState | None] = ContextVar(
    "_relay_transport_state",
    default=None,
)


def _iter_leaf_exceptions(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_iter_leaf_exceptions(sub))
        return leaves
    return [exc]


def format_safe_exception(
    exc: BaseException,
    secrets: Sequence[str] = (),
) -> str:
    """Flatten TaskGroup ExceptionGroups into sanitized leaf exception messages."""

    formatted: list[str] = []
    seen: set[str] = set()
    for leaf in _iter_leaf_exceptions(exc):
        detail = scrub_relay_secrets(str(leaf), secrets).strip()
        if not detail and leaf.__cause__ is not None:
            detail = format_safe_exception(leaf.__cause__, secrets)
        entry = f"{type(leaf).__name__}: {detail}" if detail else type(leaf).__name__
        if entry not in seen:
            seen.add(entry)
            formatted.append(entry)
    return "; ".join(formatted) if formatted else scrub_relay_secrets(str(exc), secrets)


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


def _serialize_json_object(
    value: Any,
    *,
    field_name: str,
    check_secrets: bool = True,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise RelayValidationError(f"{field_name} must be a JSON object.")
    if _contains_nul_byte(value):
        raise RelayValidationError(f"{field_name} must not contain NUL bytes.")

    raw_dict = dict(value)
    if check_secrets:
        try:
            _ensure_no_forbidden_keys(raw_dict, field_name)
        except MoldValidationError as exc:
            raise RelayValidationError(str(exc)) from exc

    try:
        serialized = json.dumps(raw_dict, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise RelayValidationError(
            f"{field_name} must be strictly JSON serializable: {exc}"
        ) from exc

    if "\x00" in serialized:
        raise RelayValidationError(f"{field_name} must not contain NUL bytes.")

    return serialized, json.loads(serialized)


def validate_relay_output(output: Any) -> dict[str, Any]:
    """Validate an endpoint_reply output payload (JSON object, <=64 KiB, no NUL)."""

    serialized, detached = _serialize_json_object(
        output,
        field_name="output",
        check_secrets=True,
    )
    byte_length = len(serialized.encode("utf-8"))
    if byte_length > MAX_RELAY_REPLY_BYTES:
        raise RelayValidationError(
            f"Relay reply output exceeds {MAX_RELAY_REPLY_BYTES} UTF-8 bytes "
            f"(got {byte_length})."
        )
    return detached


def validate_relay_error(error: Any) -> dict[str, str]:
    """Validate an endpoint_reply error payload containing only {'code': ...}."""

    if not isinstance(error, Mapping):
        raise RelayValidationError("error must be a JSON object.")

    keys = set(error.keys())
    if keys != {"code"}:
        raise RelayValidationError(
            "Relay reply error must contain only the 'code' field."
        )

    code = error.get("code")
    if not _is_non_empty_string(code):
        raise RelayValidationError(
            "Relay reply error.code must be a non-empty string."
        )
    if _has_control_chars(code) or any(ch.isspace() for ch in code):
        raise RelayValidationError(
            "Relay reply error.code must not contain whitespace or control characters."
        )
    if _SENSITIVE_VALUE_RE.search(code):
        raise RelayValidationError(
            "Relay reply error.code must not contain credential material."
        )
    return {"code": code}


def validate_relay_reply_arguments(
    message_id: Any,
    *,
    output: Any = _UNSET,
    error: Any = _UNSET,
) -> dict[str, Any]:
    """Validate endpoint_reply inputs using exact XOR of output vs error."""

    clean_id = _validate_non_empty_identifier(message_id, "message_id")
    has_output = output is not _UNSET
    has_error = error is not _UNSET

    if has_output == has_error:
        raise RelayValidationError(
            "endpoint_reply requires exactly one of 'output' or 'error'."
        )

    if has_output:
        return {
            "message_id": clean_id,
            "output": validate_relay_output(output),
        }

    return {
        "message_id": clean_id,
        "error": validate_relay_error(error),
    }


def validate_relay_message_item(
    item: Any,
    *,
    kind_parsers: Mapping[str, KindParser] | None = None,
) -> dict[str, Any]:
    """Validate confirmed Relay inbox item fields without inventing schemas.

    Confirmed fields:
    - message_id: non-empty string without control characters
    - kind: one of call, health, webhook, probe

    Other fields (such as optional sent_wall_ms or nested kind payloads) are
    preserved unchanged as detached JSON data without fabricating timestamps or
    deadlines, unless an explicit caller-supplied parser handles that kind.
    """

    _, detached = _serialize_json_object(
        item,
        field_name="item",
        check_secrets=False,
    )

    message_id = _validate_non_empty_identifier(
        detached.get("message_id"),
        "item.message_id",
    )

    kind = detached.get("kind")
    if not _is_non_empty_string(kind):
        raise RelayValidationError("item.kind must be a non-empty string.")
    if kind not in SUPPORTED_RELAY_KINDS:
        raise RelayValidationError(
            f"Unsupported Relay message kind {kind!r}; expected one of "
            f"{sorted(SUPPORTED_RELAY_KINDS)}."
        )

    normalized = dict(detached)
    normalized["message_id"] = message_id
    normalized["kind"] = kind

    if kind_parsers is not None and kind in kind_parsers:
        parsed = kind_parsers[kind](dict(normalized))
        _, cleaned_parsed = _serialize_json_object(
            parsed,
            field_name=f"parsed[{kind!r}]",
            check_secrets=False,
        )
        return cleaned_parsed

    return normalized


def _extract_error_message(result: Any) -> str:
    content = getattr(result, "content", None)
    if isinstance(content, list):
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        if parts:
            return "; ".join(parts)
    return "Relay MCP tool returned an error."


def _extract_structured_result(result: Any, tool_name: str) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)

    if structured is not None:
        if not isinstance(structured, Mapping):
            raise RelayResponseError(
                f"Relay tool {tool_name!r} returned non-mapping structured content."
            )
        try:
            serialized = json.dumps(dict(structured), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise RelayResponseError(
                f"Relay tool {tool_name!r} returned non-JSON structured content."
            ) from exc
        decoded = json.loads(serialized)
        if _contains_nul_byte(decoded):
            raise RelayResponseError(
                f"Relay tool {tool_name!r} returned NUL bytes."
            )
        return decoded

    content = getattr(result, "content", None)
    if not isinstance(content, list) or not content:
        raise RelayResponseError(
            f"Relay tool {tool_name!r} returned no structured result."
        )

    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            if "\x00" in text:
                raise RelayResponseError(
                    f"Relay tool {tool_name!r} returned NUL bytes."
                )
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise RelayResponseError(
                    f"Relay tool {tool_name!r} returned malformed JSON text."
                ) from exc
            if not isinstance(parsed, Mapping):
                raise RelayResponseError(
                    f"Relay tool {tool_name!r} JSON result must be an object."
                )
            try:
                serialized = json.dumps(dict(parsed), allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise RelayResponseError(
                    f"Relay tool {tool_name!r} JSON result has non-finite values."
                ) from exc
            decoded = json.loads(serialized)
            if _contains_nul_byte(decoded):
                raise RelayResponseError(
                    f"Relay tool {tool_name!r} returned NUL bytes."
                )
            return decoded

    raise RelayResponseError(
        f"Relay tool {tool_name!r} returned no structured or JSON text content."
    )


@asynccontextmanager
async def connect_to_relay(
    relay_url: str,
    relay_key: str,
    *,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
) -> AsyncIterator[Any]:
    """Connect to the Sim Hours Relay and yield an initialized MCP session."""

    clean_url = validate_relay_url(relay_url)
    clean_key = validate_relay_key(relay_key)

    if session_factory is not None:
        try:
            async with session_factory(clean_url, clean_key) as session:
                yield session
        except (
            RelayConfigError,
            RelayValidationError,
            RelayResponseError,
            RelayAuthError,
            RelayToolError,
        ):
            raise
        except Exception as exc:
            safe_msg = format_safe_exception(exc, (clean_key,))
            auth_status = _detect_relay_auth_status(exc)
            if auth_status is not None:
                label = "authentication" if auth_status == 401 else "authorization"
                raise RelayAuthError(
                    f"Relay {label} failed (HTTP {auth_status}): {safe_msg}",
                    status_code=auth_status,
                ) from None
            retry_after_s = _extract_retry_after_from_exception(exc)
            status_code = _extract_status_code_from_exception(exc)
            raise RelayToolError(
                f"Relay session failed: {safe_msg}",
                retry_after_s=retry_after_s,
                status_code=status_code,
            ) from None
        return

    headers = {
        "Authorization": f"Bearer {clean_key}",
    }
    default_timeout = httpx2.Timeout(
        MCP_DEFAULT_TIMEOUT,
        read=MCP_DEFAULT_SSE_READ_TIMEOUT,
    )
    transport_state = _RelayTransportState()

    async def _on_http_response(response: httpx2.Response) -> None:
        transport_state.record_response(response)

    def _default_http_client(hdrs: dict[str, str]) -> Any:
        client = httpx2.AsyncClient(
            headers=hdrs,
            timeout=default_timeout,
        )
        event_hooks = getattr(client, "event_hooks", None)
        if isinstance(event_hooks, dict):
            response_hooks = event_hooks.get("response")
            if isinstance(response_hooks, list):
                response_hooks.append(_on_http_response)
            else:
                event_hooks["response"] = [_on_http_response]
        return client

    client_factory = http_client_factory or _default_http_client

    state_token = _CURRENT_TRANSPORT_STATE.set(transport_state)
    try:
        async with client_factory(headers) as http_client:
            async with streamable_http_client(
                clean_url,
                http_client=http_client,
            ) as (read_stream, write_stream):
                async with ClientSession(
                    read_stream,
                    write_stream,
                ) as session:
                    await session.initialize()
                    yield session
    except (
        RelayConfigError,
        RelayValidationError,
        RelayResponseError,
        RelayAuthError,
        RelayToolError,
    ):
        raise
    except Exception as exc:
        safe_msg = format_safe_exception(exc, (clean_key,))
        hook_status, hook_retry_after = transport_state.consume_failure()
        auth_status = _detect_relay_auth_status(exc)
        if auth_status is None and hook_status in _PERMANENT_AUTH_STATUS_CODES:
            auth_status = hook_status
        if auth_status is not None:
            label = "authentication" if auth_status == 401 else "authorization"
            raise RelayAuthError(
                f"Relay {label} failed (HTTP {auth_status}): {safe_msg}",
                status_code=auth_status,
            ) from None
        retry_after_s = _extract_retry_after_from_exception(exc)
        if retry_after_s is None:
            retry_after_s = hook_retry_after
        status_code = _extract_status_code_from_exception(exc)
        if status_code is None:
            status_code = hook_status
        raise RelayToolError(
            f"Relay connection failed: {safe_msg}",
            retry_after_s=retry_after_s,
            status_code=status_code,
        ) from None
    finally:
        _CURRENT_TRANSPORT_STATE.reset(state_token)


class RelayClient:
    """Dependency-injected typed MCP wrapper for confirmed Relay tools."""

    def __init__(
        self,
        relay_url: str,
        relay_key: str,
        *,
        session_factory: SessionFactory | None = None,
        http_client_factory: HttpClientFactory | None = None,
        kind_parsers: Mapping[str, KindParser] | None = None,
    ) -> None:
        self.relay_url = validate_relay_url(relay_url)
        self._relay_key = validate_relay_key(relay_key)
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory
        self._kind_parsers = (
            dict(kind_parsers) if kind_parsers is not None else None
        )

    def __repr__(self) -> str:
        return f"RelayClient(relay_url={self.relay_url!r})"

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = False,
        session_factory: SessionFactory | None = None,
        http_client_factory: HttpClientFactory | None = None,
        kind_parsers: Mapping[str, KindParser] | None = None,
    ) -> RelayClient:
        config = load_relay_config(env, load_dotenv_file=load_dotenv_file)
        return cls(
            config.relay_url,
            config.relay_key,
            session_factory=session_factory,
            http_client_factory=http_client_factory,
            kind_parsers=kind_parsers,
        )

    @asynccontextmanager
    async def open_session(self) -> AsyncIterator[Any]:
        async with connect_to_relay(
            self.relay_url,
            self._relay_key,
            session_factory=self._session_factory,
            http_client_factory=self._http_client_factory,
        ) as session:
            yield session

    async def _call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session: Any = None,
    ) -> dict[str, Any]:
        async def _invoke(active_session: Any) -> Any:
            try:
                return await active_session.call_tool(tool_name, arguments)
            except (
                RelayAuthError,
                RelayToolError,
                RelayResponseError,
                RelayValidationError,
            ):
                raise
            except Exception as exc:
                safe_msg = format_safe_exception(exc, (self._relay_key,))
                transport_state = _CURRENT_TRANSPORT_STATE.get()
                hook_status, hook_retry_after = (
                    transport_state.consume_failure()
                    if transport_state is not None
                    else (None, None)
                )
                auth_status = _detect_relay_auth_status(exc)
                if (
                    auth_status is None
                    and hook_status in _PERMANENT_AUTH_STATUS_CODES
                ):
                    auth_status = hook_status
                if auth_status is not None:
                    label = (
                        "authentication"
                        if auth_status == 401
                        else "authorization"
                    )
                    raise RelayAuthError(
                        f"Relay {label} failed calling {tool_name!r} (HTTP {auth_status}): {safe_msg}",
                        status_code=auth_status,
                    ) from None
                retry_after_s = _extract_retry_after_from_exception(exc)
                if retry_after_s is None:
                    retry_after_s = hook_retry_after
                status_code = _extract_status_code_from_exception(exc)
                if status_code is None:
                    status_code = hook_status
                raise RelayToolError(
                    f"Failed calling Relay tool {tool_name!r}: {safe_msg}",
                    retry_after_s=retry_after_s,
                    status_code=status_code,
                ) from None

        if session is not None:
            result = await _invoke(session)
        else:
            async with self.open_session() as active_session:
                result = await _invoke(active_session)

        transport_state = _CURRENT_TRANSPORT_STATE.get()
        if transport_state is not None:
            transport_state.consume_failure()

        if result is None:
            raise RelayResponseError(
                f"Relay tool {tool_name!r} returned None."
            )

        if getattr(result, "is_error", False) or getattr(
            result, "isError", False
        ):
            safe_err = scrub_relay_secrets(
                _extract_error_message(result),
                (self._relay_key,),
            )
            raise RelayToolError(
                f"Relay tool {tool_name!r} error: {safe_err}"
            )

        return _extract_structured_result(result, tool_name)

    async def endpoint_inbox_next(
        self,
        wait_s: int = DEFAULT_RELAY_WAIT_S,
        *,
        session: Any = None,
    ) -> dict[str, Any] | None:
        """Poll for the next queued Relay inbox item (wait_s in 0..25)."""

        if (
            isinstance(wait_s, bool)
            or not isinstance(wait_s, int)
            or wait_s < MIN_RELAY_WAIT_S
            or wait_s > MAX_RELAY_WAIT_S
        ):
            raise RelayValidationError(
                f"wait_s must be an integer between {MIN_RELAY_WAIT_S} "
                f"and {MAX_RELAY_WAIT_S}."
            )

        data = await self._call_tool(
            "endpoint_inbox_next",
            {"wait_s": wait_s},
            session=session,
        )
        if "item" not in data:
            raise RelayResponseError(
                "endpoint_inbox_next response is missing 'item'."
            )

        raw_item = data["item"]
        if raw_item is None:
            return None
        if not isinstance(raw_item, Mapping):
            raise RelayResponseError(
                "endpoint_inbox_next response.item must be an object or null."
            )

        try:
            return validate_relay_message_item(
                raw_item,
                kind_parsers=self._kind_parsers,
            )
        except RelayValidationError as exc:
            item_keys = sorted(str(k) for k in raw_item.keys())
            raw_kind = raw_item.get("kind")
            safe_kind = (
                scrub_relay_secrets(repr(raw_kind)[:32], (self._relay_key,))
                if isinstance(raw_kind, str)
                else type(raw_kind).__name__
            )
            raise RelayResponseError(
                f"endpoint_inbox_next returned malformed item: {exc} "
                f"(keys={item_keys}, kind={safe_kind})"
            ) from exc

    async def endpoint_inbox_ack(
        self,
        message_id: str,
        *,
        session: Any = None,
    ) -> bool:
        """Acknowledge a Relay inbox message before handling it."""

        clean_id = _validate_non_empty_identifier(message_id, "message_id")
        data = await self._call_tool(
            "endpoint_inbox_ack",
            {"message_id": clean_id},
            session=session,
        )
        acked = data.get("acked")
        if not isinstance(acked, bool):
            raise RelayResponseError(
                "endpoint_inbox_ack response.acked must be a boolean."
            )
        return acked

    async def endpoint_reply(
        self,
        message_id: str,
        *,
        output: Any = _UNSET,
        error: Any = _UNSET,
        session: Any = None,
    ) -> dict[str, Any]:
        """Send an output object or safe error code reply for a message_id."""

        arguments = validate_relay_reply_arguments(
            message_id,
            output=output,
            error=error,
        )
        data = await self._call_tool(
            "endpoint_reply",
            arguments,
            session=session,
        )
        status = data.get("status")
        if not isinstance(status, str) or status not in VALID_RELAY_REPLY_STATUSES:
            raise RelayResponseError(
                f"endpoint_reply response.status ({status!r}) must be one of "
                f"{sorted(VALID_RELAY_REPLY_STATUSES)}."
            )
        return data

    async def run_webhook_send(
        self,
        run_id: str,
        webhook_id: str,
        event_type: str,
        data: Mapping[str, Any],
        *,
        in_reply_to: str | None = None,
        session: Any = None,
    ) -> dict[str, Any]:
        """Send an outbound run webhook via the confirmed Relay tool."""

        clean_run_id = _validate_non_empty_identifier(run_id, "run_id")
        clean_webhook_id = _validate_non_empty_identifier(
            webhook_id,
            "webhook_id",
        )
        clean_type = _validate_non_empty_identifier(event_type, "type")
        _, clean_data = _serialize_json_object(
            data,
            field_name="data",
            check_secrets=True,
        )

        arguments: dict[str, Any] = {
            "run_id": clean_run_id,
            "webhook_id": clean_webhook_id,
            "type": clean_type,
            "data": clean_data,
        }
        if in_reply_to is not None:
            arguments["in_reply_to"] = _validate_non_empty_identifier(
                in_reply_to,
                "in_reply_to",
            )

        return await self._call_tool(
            "run_webhook_send",
            arguments,
            session=session,
        )


_TOOL_SIGNATURES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "describe": (frozenset(), frozenset()),
    "submit_order": (
        frozenset(
            {
                "order_id",
                "run_id",
                "kind",
                "client_name",
                "request_text",
                "world",
                "virtual_now",
            }
        ),
        frozenset({"product_id", "model_gateway"}),
    ),
    "order_status": (frozenset({"order_id"}), frozenset()),
    "deliver": (
        frozenset({"product_id", "request_id", "kind", "virtual_now", "payload"}),
        frozenset(),
    ),
}


def _collect_nested_strings(value: Any) -> list[str]:
    collected: list[str] = []
    if isinstance(value, str):
        if value.strip():
            collected.append(value)
    elif isinstance(value, Mapping):
        for nested in value.values():
            collected.extend(_collect_nested_strings(nested))
    elif isinstance(value, (list, tuple)):
        for item in value:
            collected.extend(_collect_nested_strings(item))
    return collected


async def _invoke_handler(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _validate_tool_call_arguments(
    tool_name: Any,
    arguments: Any,
) -> tuple[str, dict[str, Any]]:
    if not _is_non_empty_string(tool_name) or _has_control_chars(tool_name):
        raise RelayValidationError("invalid_tool_name")
    if tool_name not in REQUIRED_TOOLS or tool_name not in _TOOL_SIGNATURES:
        raise LookupError(f"unknown_tool:{tool_name}")

    if arguments is None:
        args_mapping: Mapping[str, Any] = {}
    elif isinstance(arguments, Mapping):
        args_mapping = arguments
    else:
        raise RelayValidationError("invalid_arguments")

    required_keys, optional_keys = _TOOL_SIGNATURES[tool_name]
    allowed_keys = required_keys | optional_keys
    provided_keys = set(args_mapping.keys())

    if provided_keys - allowed_keys:
        raise RelayValidationError("invalid_arguments")
    if required_keys - provided_keys:
        raise RelayValidationError("invalid_arguments")

    if tool_name == "order_status" and not isinstance(
        args_mapping["order_id"], str
    ):
        raise RelayValidationError("invalid_arguments")

    if tool_name == "submit_order":
        if "model_gateway" in args_mapping and args_mapping["model_gateway"] is not None:
            # Never reject a runtime/config gateway here, but copy other JSON args safely.
            pass
        clean_args = {
            k: v for k, v in args_mapping.items()
        }
        return tool_name, clean_args

    clean_args = dict(args_mapping)
    return tool_name, clean_args


def _validate_output_or_error(
    result: Any,
    *,
    invalid_code: str = "invalid_output",
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return {"error": validate_relay_error({"code": invalid_code})}
    try:
        return {"output": validate_relay_output(result)}
    except RelayValidationError as exc:
        code = "reply_too_large" if "bytes" in str(exc) else invalid_code
        return {"error": validate_relay_error({"code": code})}


async def dispatch_factory_tool(
    tool_name: Any,
    arguments: Any = None,
    *,
    handlers: Mapping[str, Callable[..., Any]] | None = None,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate and execute a confirmed Factory Contract v1 tool asynchronously.

    Returns either ``{"output": <validated dict>}`` or
    ``{"error": {"code": "<safe_code>"}}`` ready for ``endpoint_reply``.
    """

    try:
        clean_name, clean_args = _validate_tool_call_arguments(
            tool_name,
            arguments,
        )
    except LookupError:
        return {"error": validate_relay_error({"code": "unknown_tool"})}
    except RelayValidationError:
        return {"error": validate_relay_error({"code": "invalid_arguments"})}

    if handlers is not None:
        handler_fn = handlers.get(clean_name)
    else:
        handler_fn = getattr(factory_handlers, clean_name, None)

    if not callable(handler_fn):
        return {"error": validate_relay_error({"code": "unknown_tool"})}

    runtime_secrets = list(secrets)
    if clean_name == "submit_order" and "world" in clean_args:
        runtime_secrets.extend(_collect_nested_strings(clean_args["world"]))

    handler_start = time.monotonic()
    handler_ok = False
    try:
        raw_result = await _invoke_handler(handler_fn, **clean_args)
        handler_ok = True
    except Exception as exc:
        safe_exc = scrub_relay_secrets(str(exc), runtime_secrets)
        logger.warning(
            "Relay factory tool %s raised an error: %s",
            clean_name,
            safe_exc,
        )
        return {"error": validate_relay_error({"code": "tool_execution_failed"})}
    finally:
        handler_ms = (time.monotonic() - handler_start) * 1000.0
        logger.info(
            "Relay timing tool=%s outcome=%s handler_ms=%.2f",
            clean_name,
            "success" if handler_ok else "failure",
            handler_ms,
        )

    return _validate_output_or_error(
        raw_result,
        invalid_code="invalid_tool_output",
    )


async def dispatch_relay_webhook(
    webhook_service: WebhookService,
    *,
    raw_body: Any,
    headers: Any,
    now_epoch: int | float | None = None,
    order_id: str | None = None,
    virtual_now: str | None = None,
    secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Dispatch exact-bytes webhook data through WebhookService without reconstruction.

    Returns ``{"webhook_result": <dict>}`` on success or
    ``{"error": {"code": "<safe_code>"}}`` on rejection/failure.
    """

    if not isinstance(webhook_service, WebhookService):
        return {
            "error": validate_relay_error({"code": "unconfigured_webhook_handler"})
        }

    # Never reconstruct bytes from parsed JSON dicts or strings.
    if not isinstance(raw_body, bytes):
        return {"error": validate_relay_error({"code": "raw_body_bytes_required"})}
    if not isinstance(headers, Mapping):
        return {"error": validate_relay_error({"code": "invalid_webhook"})}

    effective_epoch = float(time.time() if now_epoch is None else now_epoch)
    try:
        webhook_result = await webhook_service.handle_webhook(
            raw_body=raw_body,
            headers=headers,
            now_epoch=effective_epoch,
            order_id=order_id,
            virtual_now=virtual_now,
        )
    except WebhookNotConfiguredError:
        return {"error": validate_relay_error({"code": "webhook_not_configured"})}
    except (WebhookCredentialError, WebhookSignatureError):
        return {"error": validate_relay_error({"code": "webhook_auth_failed"})}
    except UnsupportedWebhookEventError:
        return {
            "error": validate_relay_error({"code": "unsupported_webhook_event"})
        }
    except WebhookValidationError:
        return {"error": validate_relay_error({"code": "invalid_webhook"})}
    except WebhookConflictError:
        return {"error": validate_relay_error({"code": "webhook_conflict"})}
    except WebhookStorageError as exc:
        logger.warning(
            "Relay webhook persistence error: %s",
            scrub_relay_secrets(str(exc), secrets),
        )
        return {"error": validate_relay_error({"code": "webhook_storage_error"})}
    except Exception as exc:
        logger.warning(
            "Unexpected Relay webhook error: %s",
            scrub_relay_secrets(str(exc), secrets),
        )
        return {"error": validate_relay_error({"code": "internal_error"})}

    return {"webhook_result": webhook_result}


CallExtractor = Callable[[dict[str, Any]], tuple[str, Mapping[str, Any] | None]]
WebhookExtractor = Callable[[dict[str, Any]], Mapping[str, Any]]
KindHandler = Callable[[dict[str, Any]], Any]


def build_production_tool_handlers() -> dict[str, Callable[..., Any]]:
    """Return the confirmed Factory Contract v1 tool handlers from app.handlers."""

    return {
        "describe": factory_handlers.describe,
        "submit_order": factory_handlers.submit_order,
        "order_status": factory_handlers.order_status,
        "deliver": factory_handlers.deliver,
    }


def default_health_handler(_item: dict[str, Any]) -> dict[str, Any]:
    """Return the documented harness identity via app.handlers.describe()."""

    return factory_handlers.describe()


def default_call_extractor(item: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract (tool_name, args) from a confirmed Sim Hours Relay call item."""

    if not isinstance(item, Mapping):
        raise RelayValidationError("call item must be a mapping.")

    if "tool" not in item:
        raise RelayValidationError("call item is missing 'tool'.")
    tool_name = _validate_non_empty_identifier(item.get("tool"), "item.tool")

    if "args" not in item:
        raise RelayValidationError("call item is missing 'args'.")
    args = item.get("args")
    if not isinstance(args, Mapping):
        raise RelayValidationError("call item.args must be a dictionary.")

    return tool_name, dict(args)


def build_production_webhook_handler(
    webhook_service: WebhookService,
    *,
    webhook_extractor: WebhookExtractor | None = None,
    now_epoch_provider: Callable[[], float] | None = None,
    secrets: Sequence[str] = (),
) -> KindHandler:
    """Build a Relay webhook handler backed by WebhookService with raw-bytes safety."""

    clock = now_epoch_provider if now_epoch_provider is not None else time.time

    async def _handle_webhook_item(item: dict[str, Any]) -> Any:
        if webhook_extractor is None:
            logger.warning(
                "Unconfigured webhook_extractor rejected Relay webhook item; structure=%s",
                json.dumps(_describe_key_structure(item), sort_keys=True),
            )
            return {
                "error": validate_relay_error(
                    {"code": "unconfigured_webhook_adapter"}
                )
            }

        try:
            extracted = await _invoke_handler(webhook_extractor, dict(item))
        except RelayValidationError:
            return {"error": validate_relay_error({"code": "invalid_webhook"})}
        except Exception as exc:
            logger.warning(
                "Relay webhook extractor failed: %s",
                scrub_relay_secrets(str(exc), secrets),
            )
            return {"error": validate_relay_error({"code": "invalid_webhook"})}

        if not isinstance(extracted, Mapping):
            return {"error": validate_relay_error({"code": "invalid_webhook"})}

        result = await dispatch_relay_webhook(
            webhook_service,
            raw_body=extracted.get("raw_body"),
            headers=extracted.get("headers"),
            now_epoch=float(clock()),
            order_id=extracted.get("order_id"),
            virtual_now=extracted.get("virtual_now"),
            secrets=secrets,
        )
        if "error" in result:
            return result
        return result["webhook_result"]

    return _handle_webhook_item


def _describe_key_structure(
    value: Any,
    *,
    max_depth: int = 3,
    _depth: int = 0,
) -> Any:
    """Return nested dict keys and leaf type names without any field values."""

    if isinstance(value, Mapping):
        if _depth >= max_depth:
            return f"dict(keys={sorted(str(k) for k in value.keys())})"
        return {
            str(k): _describe_key_structure(
                v,
                max_depth=max_depth,
                _depth=_depth + 1,
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, list):
        return f"list(len={len(value)})"
    return type(value).__name__


class RelayDispatcher:
    """Kind-safe dispatcher producing validated endpoint_reply payloads.

    Supports ``call`` via confirmed Factory tools and requires explicit
    schema adapters/handlers for ``health``, ``webhook``, and ``probe`` (or a
    ``call_extractor`` for ``call`` envelopes) rather than inventing undocumented
    Relay item fields or response schemas.
    """

    def __init__(
        self,
        *,
        call_extractor: CallExtractor | None = None,
        health_handler: KindHandler | None = None,
        webhook_handler: KindHandler | None = None,
        probe_handler: KindHandler | None = None,
        tool_handlers: Mapping[str, Callable[..., Any]] | None = None,
        webhook_service: WebhookService | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self.call_extractor = call_extractor
        self.health_handler = health_handler
        self.webhook_handler = webhook_handler
        self.probe_handler = probe_handler
        self.tool_handlers = tool_handlers
        self.webhook_service = webhook_service
        self.secrets = tuple(s for s in secrets if s)

    async def dispatch(self, item: Mapping[str, Any]) -> dict[str, Any]:
        """Validate ``item`` and return validated ``endpoint_reply`` arguments."""

        validated_item = validate_relay_message_item(item)
        message_id = validated_item["message_id"]
        kind = validated_item["kind"]

        if kind == "call":
            reply_part = await self._dispatch_call(validated_item)
        elif kind == "health":
            reply_part = await self._dispatch_configured_kind(
                validated_item,
                handler=self.health_handler,
                unconfigured_code="unconfigured_health_handler",
            )
        elif kind == "webhook":
            reply_part = await self._dispatch_configured_kind(
                validated_item,
                handler=self.webhook_handler,
                unconfigured_code="unconfigured_webhook_handler",
            )
        elif kind == "probe":
            reply_part = await self._dispatch_configured_kind(
                validated_item,
                handler=self.probe_handler,
                unconfigured_code="unconfigured_probe_handler",
            )
        else:  # pragma: no cover - guarded by validate_relay_message_item
            reply_part = {
                "error": validate_relay_error({"code": "unsupported_kind"})
            }

        return validate_relay_reply_arguments(message_id, **reply_part)

    async def _dispatch_call(self, item: dict[str, Any]) -> dict[str, Any]:
        if self.call_extractor is None:
            logger.warning(
                "Unconfigured call_extractor rejected Relay call item; structure=%s",
                json.dumps(_describe_key_structure(item), sort_keys=True),
            )
            return {
                "error": validate_relay_error({"code": "unconfigured_call_adapter"})
            }

        try:
            extracted = await _invoke_handler(self.call_extractor, dict(item))
        except RelayValidationError:
            return {
                "error": validate_relay_error({"code": "invalid_call_message"})
            }
        except Exception as exc:
            logger.warning(
                "Relay call extractor failed: %s",
                scrub_relay_secrets(str(exc), self.secrets),
            )
            return {
                "error": validate_relay_error({"code": "invalid_call_message"})
            }

        if not isinstance(extracted, tuple) or len(extracted) != 2:
            return {
                "error": validate_relay_error({"code": "invalid_call_message"})
            }

        tool_name, arguments = extracted
        return await dispatch_factory_tool(
            tool_name,
            arguments,
            handlers=self.tool_handlers,
            secrets=self.secrets,
        )

    async def _dispatch_configured_kind(
        self,
        item: dict[str, Any],
        *,
        handler: KindHandler | None,
        unconfigured_code: str,
    ) -> dict[str, Any]:
        if handler is None:
            logger.warning(
                "Unconfigured %s handler rejected Relay %s item; structure=%s",
                item["kind"],
                item["kind"],
                json.dumps(_describe_key_structure(item), sort_keys=True),
            )
            return {"error": validate_relay_error({"code": unconfigured_code})}

        try:
            raw_result = await _invoke_handler(handler, dict(item))
        except Exception as exc:
            logger.warning(
                "Relay %s handler failed: %s",
                item["kind"],
                scrub_relay_secrets(str(exc), self.secrets),
            )
            return {"error": validate_relay_error({"code": "handler_failed"})}

        if (
            isinstance(raw_result, Mapping)
            and set(raw_result.keys()) == {"error"}
        ):
            try:
                return {"error": validate_relay_error(raw_result["error"])}
            except RelayValidationError:
                return {"error": validate_relay_error({"code": "invalid_output"})}

        if (
            isinstance(raw_result, Mapping)
            and set(raw_result.keys()) == {"output"}
        ):
            return _validate_output_or_error(raw_result["output"])

        return _validate_output_or_error(raw_result)


class RelayWorker:
    """Poll Relay inbox, ack before handle, dispatch safely, and send reply."""

    def __init__(
        self,
        client: RelayClient,
        dispatcher: RelayDispatcher,
        *,
        wait_s: int = DEFAULT_RELAY_WAIT_S,
        reconnect_delay_s: float = 1.0,
        max_reconnect_delay_s: float = 30.0,
        jitter_ratio: float = 0.25,
        max_reply_retries: int = 2,
        jitter_provider: Callable[[], float] | None = None,
    ) -> None:
        if (
            isinstance(wait_s, bool)
            or not isinstance(wait_s, int)
            or wait_s < MIN_RELAY_WAIT_S
            or wait_s > MAX_RELAY_WAIT_S
        ):
            raise RelayValidationError(
                f"wait_s must be an integer between {MIN_RELAY_WAIT_S} "
                f"and {MAX_RELAY_WAIT_S}."
            )
        if (
            isinstance(reconnect_delay_s, bool)
            or not isinstance(reconnect_delay_s, (int, float))
            or not math.isfinite(reconnect_delay_s)
            or reconnect_delay_s < 0
        ):
            raise RelayValidationError(
                "reconnect_delay_s must be a non-negative finite number."
            )
        if (
            isinstance(max_reconnect_delay_s, bool)
            or not isinstance(max_reconnect_delay_s, (int, float))
            or not math.isfinite(max_reconnect_delay_s)
            or max_reconnect_delay_s < reconnect_delay_s
        ):
            raise RelayValidationError(
                "max_reconnect_delay_s must be >= reconnect_delay_s."
            )
        if (
            isinstance(jitter_ratio, bool)
            or not isinstance(jitter_ratio, (int, float))
            or not math.isfinite(jitter_ratio)
            or jitter_ratio < 0.0
            or jitter_ratio > 1.0
        ):
            raise RelayValidationError(
                "jitter_ratio must be a finite number between 0.0 and 1.0."
            )
        if (
            isinstance(max_reply_retries, bool)
            or not isinstance(max_reply_retries, int)
            or max_reply_retries < 1
        ):
            raise RelayValidationError(
                "max_reply_retries must be a positive integer."
            )

        self.client = client
        self.dispatcher = dispatcher
        self.wait_s = wait_s
        self.reconnect_delay_s = float(reconnect_delay_s)
        self.max_reconnect_delay_s = float(max_reconnect_delay_s)
        self.jitter_ratio = float(jitter_ratio)
        self.max_reply_retries = max_reply_retries
        self._jitter_provider = jitter_provider

    def _compute_backoff_delay(
        self,
        base_delay_s: float,
        *,
        retry_after_s: float | None = None,
    ) -> float:
        if self.max_reconnect_delay_s <= 0.0:
            return 0.0
        bounded_base = min(max(float(base_delay_s), 0.0), self.max_reconnect_delay_s)
        if bounded_base > 0.0 and self.jitter_ratio > 0.0:
            raw_sample = (
                self._jitter_provider()
                if self._jitter_provider is not None
                else random.random()
            )
            sample = min(max(float(raw_sample), 0.0), 1.0)
            jittered = bounded_base * (
                (1.0 - self.jitter_ratio) + (self.jitter_ratio * sample)
            )
        else:
            jittered = bounded_base
        if (
            retry_after_s is not None
            and isinstance(retry_after_s, (int, float))
            and not isinstance(retry_after_s, bool)
            and math.isfinite(retry_after_s)
            and retry_after_s >= 0.0
        ):
            return min(
                self.max_reconnect_delay_s,
                max(jittered, float(retry_after_s)),
            )
        return jittered

    @staticmethod
    async def _sleep_with_stop(
        delay_s: float,
        stop_event: asyncio.Event | None,
    ) -> None:
        if delay_s <= 0.0:
            return
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay_s)
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(delay_s)

    def _secrets(self) -> tuple[str, ...]:
        return tuple(
            s
            for s in (self.client._relay_key, *self.dispatcher.secrets)
            if s
        )

    async def process_once(
        self,
        session: Any,
        *,
        stop_event: asyncio.Event | None = None,
    ) -> dict[str, Any] | None:
        """Execute one inbox_next -> inbox_ack -> dispatch -> reply cycle."""

        item = await self.client.endpoint_inbox_next(
            self.wait_s,
            session=session,
        )
        if item is None:
            return None

        if stop_event is not None and stop_event.is_set():
            # Leave unacked so the Relay safely re-offers it after 30s.
            return None

        received_at = time.monotonic()
        message_id = item["message_id"]
        kind = item["kind"]
        raw_tool = item.get("tool")
        safe_tool = (
            raw_tool
            if kind == "call" and isinstance(raw_tool, str) and raw_tool in REQUIRED_TOOLS
            else ("unknown" if kind == "call" else "none")
        )
        receive_to_dispatch_ms: float | None = None
        dispatch_outcome = "failure"
        reply_ms: float | None = None
        reply_outcome = "failure"
        total_outcome = "failure"

        try:
            acked = await self.client.endpoint_inbox_ack(
                message_id,
                session=session,
            )
            if not acked:
                logger.info(
                    "Skipped Relay message_id=%s kind=%s (not acked).",
                    message_id,
                    kind,
                )
                return {
                    "message_id": message_id,
                    "kind": kind,
                    "acked": False,
                    "replied": False,
                }

            try:
                reply_args = await self.dispatcher.dispatch(item)
                dispatch_outcome = "success"
            finally:
                receive_to_dispatch_ms = (time.monotonic() - received_at) * 1000.0

            reply_kwargs: dict[str, Any] = (
                {"output": reply_args["output"]}
                if "output" in reply_args
                else {"error": reply_args["error"]}
            )

            reply_res: dict[str, Any] | None = None
            reply_start = time.monotonic()
            try:
                for attempt in range(self.max_reply_retries + 1):
                    reply_session = session if attempt == 0 else None
                    try:
                        reply_res = await self.client.endpoint_reply(
                            message_id,
                            session=reply_session,
                            **reply_kwargs,
                        )
                        break
                    except RelayAuthError:
                        raise
                    except (RelayToolError, RelayResponseError) as reply_exc:
                        if _is_relay_auth_exception(reply_exc):
                            auth_status = _detect_relay_auth_status(reply_exc) or 401
                            raise RelayAuthError(
                                scrub_relay_secrets(str(reply_exc), self._secrets()),
                                status_code=auth_status,
                            ) from None
                        if attempt >= self.max_reply_retries:
                            raise
                        retry_after_s = _extract_retry_after_from_exception(reply_exc)
                        base_reply_delay = (
                            min(self.reconnect_delay_s * (2**attempt), 5.0)
                            if self.reconnect_delay_s > 0.0
                            else 0.0
                        )
                        reply_wait_s = self._compute_backoff_delay(
                            base_reply_delay,
                            retry_after_s=retry_after_s,
                        )
                        logger.warning(
                            "Relay endpoint_reply failed on %s for message_id=%s (%s); "
                            "retrying on a fresh session (attempt %d/%d).",
                            "active session" if attempt == 0 else "fresh session",
                            message_id,
                            scrub_relay_secrets(str(reply_exc), self._secrets()),
                            attempt + 1,
                            self.max_reply_retries,
                        )
                        await self._sleep_with_stop(reply_wait_s, stop_event)
                assert reply_res is not None
                reply_outcome = "success"
            finally:
                reply_ms = (time.monotonic() - reply_start) * 1000.0

            total_outcome = "success"
            logger.info(
                "Processed Relay message_id=%s kind=%s reply_status=%s.",
                message_id,
                kind,
                reply_res["status"],
            )
            return {
                "message_id": message_id,
                "kind": kind,
                "acked": True,
                "replied": True,
                "reply_status": reply_res["status"],
            }
        finally:
            total_ms = (time.monotonic() - received_at) * 1000.0
            logger.info(
                "Relay timing kind=%s tool=%s receive_to_dispatch_ms=%s "
                "dispatch_outcome=%s reply_ms=%s reply_outcome=%s "
                "total_ms=%.2f outcome=%s",
                kind,
                safe_tool,
                (
                    f"{receive_to_dispatch_ms:.2f}"
                    if receive_to_dispatch_ms is not None
                    else "n/a"
                ),
                dispatch_outcome,
                f"{reply_ms:.2f}" if reply_ms is not None else "n/a",
                reply_outcome,
                total_ms,
                total_outcome,
            )

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        max_iterations: int | None = None,
        max_consecutive_errors: int | None = None,
    ) -> dict[str, int]:
        """Continuously poll and handle Relay messages until stopped or bounded."""

        if max_iterations is not None and (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 0
        ):
            raise RelayValidationError(
                "max_iterations must be a non-negative integer."
            )
        if max_consecutive_errors is not None and (
            isinstance(max_consecutive_errors, bool)
            or not isinstance(max_consecutive_errors, int)
            or max_consecutive_errors < 1
        ):
            raise RelayValidationError(
                "max_consecutive_errors must be a positive integer."
            )

        iterations = 0
        handled = 0
        skipped_unacked = 0
        consecutive_errors = 0
        delay = self.reconnect_delay_s

        def _should_stop() -> bool:
            if stop_event is not None and stop_event.is_set():
                return True
            if max_iterations is not None and iterations >= max_iterations:
                return True
            return False

        while not _should_stop():
            try:
                async with self.client.open_session() as session:
                    while not _should_stop():
                        iterations += 1
                        outcome = await self.process_once(
                            session,
                            stop_event=stop_event,
                        )
                        consecutive_errors = 0
                        delay = self.reconnect_delay_s
                        if outcome is None:
                            continue
                        if outcome["acked"]:
                            handled += 1
                        else:
                            skipped_unacked += 1
            except asyncio.CancelledError:
                raise
            except (RelayConfigError, RelayValidationError, RelayAuthError) as exc:
                if isinstance(exc, RelayAuthError):
                    logger.error(
                        "Relay authentication failed; stopping Relay worker: %s",
                        format_safe_exception(exc, self._secrets()),
                    )
                raise
            except (RelayToolError, RelayResponseError, Exception) as exc:
                if _is_relay_auth_exception(exc):
                    auth_status = _detect_relay_auth_status(exc) or 401
                    auth_exc = RelayAuthError(
                        format_safe_exception(exc, self._secrets()),
                        status_code=auth_status,
                    )
                    logger.error(
                        "Relay authentication failed; stopping Relay worker: %s",
                        format_safe_exception(auth_exc, self._secrets()),
                    )
                    raise auth_exc from None
                consecutive_errors += 1
                logger.warning(
                    "Relay worker session error (%d): %s",
                    consecutive_errors,
                    format_safe_exception(exc, self._secrets()),
                )
                if (
                    max_consecutive_errors is not None
                    and consecutive_errors >= max_consecutive_errors
                ):
                    raise
                if _should_stop():
                    break
                retry_after_s = _extract_retry_after_from_exception(exc)
                sleep_s = self._compute_backoff_delay(
                    delay,
                    retry_after_s=retry_after_s,
                )
                await self._sleep_with_stop(sleep_s, stop_event)
                delay = min(
                    max(delay * 2, self.reconnect_delay_s),
                    self.max_reconnect_delay_s,
                )

        return {
            "iterations": iterations,
            "handled": handled,
            "skipped_unacked": skipped_unacked,
        }


def build_relay_worker(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = True,
    store: OrderStore | None = None,
    secret_resolver: WebhookSecretResolver | None = None,
    webhook_service: WebhookService | None = None,
    post_verify_callback: WebhookPostVerifyCallback | None = None,
    require_post_verify_callback: bool = False,
    call_extractor: CallExtractor | None = None,
    webhook_extractor: WebhookExtractor | None = None,
    health_handler: KindHandler | None = None,
    probe_handler: KindHandler | None = None,
    now_epoch_provider: Callable[[], float] | None = None,
    dispatcher: RelayDispatcher | None = None,
    wait_s: int = DEFAULT_RELAY_WAIT_S,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
) -> RelayWorker:
    """Create a configured RelayWorker wired to production handlers and stores."""

    client = RelayClient.from_env(
        env,
        load_dotenv_file=load_dotenv_file,
        session_factory=session_factory,
        http_client_factory=http_client_factory,
    )
    if dispatcher is not None:
        active_dispatcher = dispatcher
    else:
        active_store = store if store is not None else default_orders
        active_resolver = (
            secret_resolver
            if secret_resolver is not None
            else runtime_state.make_secret_resolver()
        )
        active_webhook_service = (
            webhook_service
            if webhook_service is not None
            else WebhookService(
                active_store,
                secret_resolver=active_resolver,
                post_verify_callback=post_verify_callback,
                require_post_verify_callback=require_post_verify_callback,
            )
        )
        secrets = (client._relay_key,)
        active_dispatcher = RelayDispatcher(
            call_extractor=(
                call_extractor
                if call_extractor is not None
                else default_call_extractor
            ),
            health_handler=(
                health_handler
                if health_handler is not None
                else default_health_handler
            ),
            webhook_handler=build_production_webhook_handler(
                active_webhook_service,
                webhook_extractor=webhook_extractor,
                now_epoch_provider=now_epoch_provider,
                secrets=secrets,
            ),
            probe_handler=probe_handler,
            tool_handlers=build_production_tool_handlers(),
            webhook_service=active_webhook_service,
            secrets=secrets,
        )
    return RelayWorker(
        client,
        active_dispatcher,
        wait_s=wait_s,
    )
