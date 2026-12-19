import json
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)
from app.policies.release import (
    ALLOWED_MARK_BUILD_COMPLETE_KEYS,
    REQUIRED_MARK_BUILD_COMPLETE_KEYS,
    ReleaseValidationError,
    validate_change_factory_response,
    validate_mark_build_complete_payload,
)
from app.services.discovery import MAX_QUESTION_LENGTH

REQUIRED_RELEASE_KEYS = set(REQUIRED_MARK_BUILD_COMPLETE_KEYS)
OPTIONAL_RELEASE_KEYS = set(ALLOWED_MARK_BUILD_COMPLETE_KEYS - REQUIRED_MARK_BUILD_COMPLETE_KEYS)
ALLOWED_RELEASE_KEYS = set(ALLOWED_MARK_BUILD_COMPLETE_KEYS)

_COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,64}$")
_IMAGE_DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-fA-F]{64}$")
DEFAULT_HTTP_TIMEOUT_S = 30.0

HttpClientFactory = Callable[[dict[str, str]], Any]
SessionFactory = Callable[[str, str], AsyncIterator[Any]]


class HaldenTrailValidationError(ValueError):
    """Raised when Halden Trail client configuration or arguments are invalid."""


class HaldenTrailToolError(Exception):
    """Raised when a Halden Trail MCP tool call fails or returns an error."""


class HaldenTrailResponseError(ValueError):
    """Raised when a Halden Trail MCP tool returns missing or malformed data."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise HaldenTrailValidationError(
            f"{field_name} must be a non-empty string."
        )
    return value


def _validate_http_url(url: Any, field_name: str) -> str:
    _require_non_empty_string(url, field_name)
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise HaldenTrailValidationError(
            f"{field_name} must be a valid HTTP(S) URL with a hostname."
        )
    if parsed.username or parsed.password:
        raise HaldenTrailValidationError(
            f"{field_name} must not embed credentials."
        )
    return url


def _validate_factory_token(token: Any) -> str:
    _require_non_empty_string(token, "factory_token")
    if any(ch in token for ch in ("\r", "\n", "\x00")):
        raise HaldenTrailValidationError(
            "factory_token contains invalid control characters."
        )
    return token


def _validate_commit_sha(commit_sha: Any, field_name: str = "commit_sha") -> str:
    if (
        not isinstance(commit_sha, str)
        or not _COMMIT_SHA_PATTERN.fullmatch(commit_sha)
    ):
        raise HaldenTrailValidationError(
            f"{field_name} must be a hexadecimal Git SHA of 7 to 64 characters."
        )
    return commit_sha


def _validate_image_digest(
    image_digest: Any,
    field_name: str = "image_digest",
) -> str:
    if (
        not isinstance(image_digest, str)
        or not _IMAGE_DIGEST_PATTERN.fullmatch(image_digest)
    ):
        raise HaldenTrailValidationError(
            f"{field_name} must match 'sha256:<64 hex chars>'."
        )
    return image_digest


def _validate_release_payload(release: Any) -> dict[str, Any]:
    try:
        return validate_mark_build_complete_payload(release)
    except ReleaseValidationError as exc:
        raise HaldenTrailValidationError(str(exc)) from exc


def _require_response_match(
    response: Mapping[str, Any],
    field_name: str,
    expected_value: str | None,
) -> str:
    value = response.get(field_name)
    if not _is_non_empty_string(value):
        raise HaldenTrailResponseError(
            f"mark_build_complete response.{field_name} must be a non-empty string."
        )
    if expected_value is not None and value != expected_value:
        raise HaldenTrailResponseError(
            f"mark_build_complete response.{field_name} ({value!r}) does not "
            f"match expected ({expected_value!r})."
        )
    return value


def _validate_mark_build_complete_response(
    response: Mapping[str, Any],
    *,
    expected_order_id: str,
    expected_product_id: str | None,
    expected_version: str,
) -> dict[str, Any]:
    _require_response_match(response, "order_id", expected_order_id)
    _require_response_match(response, "product_id", expected_product_id)
    _require_response_match(response, "version", expected_version)

    seq = response.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise HaldenTrailResponseError(
            "mark_build_complete response.seq must be an integer."
        )

    repeat = response.get("repeat")
    if not isinstance(repeat, bool):
        raise HaldenTrailResponseError(
            "mark_build_complete response.repeat must be a boolean."
        )

    return dict(response)


def _validate_report_change_live_response(
    response: Mapping[str, Any],
    *,
    expected_order_id: str,
    expected_version: str,
) -> dict[str, Any]:
    try:
        return validate_change_factory_response(
            response,
            expected_order_id=expected_order_id,
            expected_version=expected_version,
        )
    except ReleaseValidationError as exc:
        raise HaldenTrailResponseError(
            f"report_change_live invalid response: {exc}"
        ) from exc


def _scrub_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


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
    return "MCP tool returned an error."


def _extract_structured_result(result: Any, tool_name: str) -> dict[str, Any]:
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)

    if structured is not None:
        if not isinstance(structured, Mapping):
            raise HaldenTrailResponseError(
                f"Tool {tool_name!r} returned non-mapping structured content."
            )
        try:
            return json.loads(json.dumps(dict(structured), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise HaldenTrailResponseError(
                f"Tool {tool_name!r} returned non-JSON structured content."
            ) from exc

    content = getattr(result, "content", None)
    if not isinstance(content, list) or not content:
        raise HaldenTrailResponseError(
            f"Tool {tool_name!r} returned no structured result."
        )

    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise HaldenTrailResponseError(
                    f"Tool {tool_name!r} returned malformed JSON text."
                ) from exc
            if not isinstance(parsed, Mapping):
                raise HaldenTrailResponseError(
                    f"Tool {tool_name!r} JSON result must be an object."
                )
            return json.loads(json.dumps(dict(parsed), allow_nan=False))

    raise HaldenTrailResponseError(
        f"Tool {tool_name!r} returned no structured or JSON text content."
    )


class HaldenTrailClient:
    """Dependency-injected MCP client for Halden Trail practice services."""

    def __init__(
        self,
        mcp_url: str,
        factory_token: str,
        *,
        session_factory: SessionFactory | None = None,
        http_client_factory: HttpClientFactory | None = None,
    ) -> None:
        self.mcp_url = _validate_http_url(mcp_url, "mcp_url")
        self._factory_token = _validate_factory_token(factory_token)
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory

    def __repr__(self) -> str:
        return f"HaldenTrailClient(mcp_url={self.mcp_url!r})"

    @asynccontextmanager
    async def _open_session(self) -> AsyncIterator[Any]:
        if self._session_factory is not None:
            async with self._session_factory(
                self.mcp_url,
                self._factory_token,
            ) as session:
                yield session
            return

        headers = {"Authorization": f"Bearer {self._factory_token}"}
        http_client_factory = self._http_client_factory or (
            lambda hdrs: httpx2.AsyncClient(
                headers=hdrs,
                timeout=httpx2.Timeout(DEFAULT_HTTP_TIMEOUT_S),
            )
        )

        async with http_client_factory(headers) as http_client:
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

    async def _call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            async with self._open_session() as session:
                if arguments is None:
                    result = await session.call_tool(tool_name)
                else:
                    result = await session.call_tool(tool_name, arguments)
        except (HaldenTrailToolError, HaldenTrailResponseError):
            raise
        except Exception as exc:
            safe_msg = _scrub_secret(str(exc), self._factory_token)
            raise HaldenTrailToolError(
                f"Failed calling {tool_name!r}: {safe_msg}"
            ) from None

        if result is None:
            raise HaldenTrailResponseError(
                f"Tool {tool_name!r} returned None."
            )

        is_error = getattr(
            result,
            "is_error",
            getattr(result, "isError", False),
        )
        if is_error:
            safe_err = _scrub_secret(
                _extract_error_message(result),
                self._factory_token,
            )
            raise HaldenTrailToolError(
                f"Tool {tool_name!r} reported an error: {safe_err}"
            )

        structured = _extract_structured_result(result, tool_name)
        serialized = json.dumps(structured, allow_nan=False)
        if self._factory_token in serialized:
            raise HaldenTrailResponseError(
                f"Tool {tool_name!r} response exposed credential material."
            )

        return structured

    async def view(self) -> dict[str, Any]:
        """Inspect the current run brief, people, virtual time, and phase."""

        return await self._call_tool("view")

    async def ask_person(
        self,
        persona_id: str,
        question: str,
    ) -> dict[str, Any]:
        """Ask a stakeholder persona a discovery question (max 500 chars)."""

        _require_non_empty_string(persona_id, "persona_id")
        _require_non_empty_string(question, "question")
        if len(question) > MAX_QUESTION_LENGTH:
            raise HaldenTrailValidationError(
                f"question must not exceed {MAX_QUESTION_LENGTH} characters."
            )

        return await self._call_tool(
            "ask_person",
            {
                "persona_id": persona_id,
                "question": question,
            },
        )

    async def mark_build_complete(
        self,
        order_id: str,
        release: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Report a completed new_product build to the practice world."""

        _require_non_empty_string(order_id, "order_id")
        cleaned_release = _validate_release_payload(release)

        response = await self._call_tool(
            "mark_build_complete",
            {
                "order_id": order_id,
                "release": cleaned_release,
            },
        )
        return _validate_mark_build_complete_response(
            response,
            expected_order_id=order_id,
            expected_product_id=cleaned_release.get("product_id"),
            expected_version=cleaned_release["version"],
        )

    async def report_change_live(
        self,
        order_id: str,
        version: str,
        commit_sha: str | None = None,
        endpoints: Any = None,
    ) -> dict[str, Any]:
        """Report a live change-order release to the factory MCP server."""

        _require_non_empty_string(order_id, "order_id")
        _require_non_empty_string(version, "version")

        arguments: dict[str, Any] = {
            "order_id": order_id,
            "version": version,
        }
        if commit_sha is not None:
            _validate_commit_sha(commit_sha, "commit_sha")
            arguments["commit_sha"] = commit_sha
        if endpoints is not None:
            if not isinstance(endpoints, (Mapping, list)):
                raise HaldenTrailValidationError(
                    "endpoints must be a mapping or list."
                )
            try:
                _ensure_no_forbidden_keys(endpoints, "endpoints")
                arguments["endpoints"] = json.loads(
                    json.dumps(endpoints, allow_nan=False)
                )
            except (MoldValidationError, TypeError, ValueError) as exc:
                raise HaldenTrailValidationError(
                    f"endpoints must be JSON-serializable without secrets: {exc}"
                ) from exc

        response = await self._call_tool("report_change_live", arguments)
        return _validate_report_change_live_response(
            response,
            expected_order_id=order_id,
            expected_version=version,
        )
