"""Synchronous bridge between async WorldMcpClient and MoldSynthesizer discovery."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import math
import threading
from collections.abc import Coroutine, Mapping, Sequence
from typing import Any, TypeVar

from app.config import redact_secret
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    _is_forbidden_secret_key,
    _validate_services,
)
from app.services.discovery import MAX_QUESTION_LENGTH
from app.services.world_mcp import (
    ROLE_APP,
    ROLE_FACTORY,
    WorldMcpAuthError,
    WorldMcpClient,
    WorldMcpError,
    WorldMcpToolError,
)

T = TypeVar("T")

DEFAULT_BRIDGE_CALL_TIMEOUT_S = 30.0
DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S = 5.0
MAX_SERVICE_ROLE_LENGTH = 240


class WorldDiscoveryBridgeError(RuntimeError):
    """Raised when the sync-to-async world discovery bridge fails safely."""

    def __init__(
        self,
        *args: Any,
        status_code: int | None = None,
        auth_failure: bool = False,
        transient: bool = False,
    ) -> None:
        super().__init__(*args)
        self.status_code = status_code
        self.auth_failure = auth_failure
        self.transient = transient


class WorldDiscoveryValidationError(WorldDiscoveryBridgeError, ValueError):
    """Raised when bridge configuration, inputs, or tool metadata are invalid."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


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


def _validate_positive_timeout(value: Any, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise WorldDiscoveryValidationError(
            f"{field_name} must be a finite number > 0."
        )
    return float(value)


def _sanitize_role_text(
    raw_text: Any,
    fallback_name: str,
    *,
    max_length: int = MAX_SERVICE_ROLE_LENGTH,
) -> str:
    if not isinstance(raw_text, str):
        return f"Discovered MCP tool {fallback_name}"
    if "\x00" in raw_text:
        raise WorldDiscoveryValidationError(
            f"Tool {fallback_name!r} metadata contains NUL bytes."
        )
    collapsed = " ".join(raw_text.replace("\r", " ").replace("\n", " ").split())
    if not collapsed:
        return f"Discovered MCP tool {fallback_name}"
    if len(collapsed) <= max_length:
        return collapsed
    if max_length <= 3:
        return collapsed[:max_length]
    return collapsed[: max_length - 3].rstrip() + "..."


def _extract_safe_parameter_names(
    tool_name: str,
    input_schema: Any,
) -> list[str]:
    if input_schema is None:
        return []
    if not isinstance(input_schema, Mapping):
        raise WorldDiscoveryValidationError(
            f"Tool {tool_name!r} input_schema must be a mapping."
        )
    properties = input_schema.get("properties")
    if properties is None:
        return []
    if not isinstance(properties, Mapping):
        raise WorldDiscoveryValidationError(
            f"Tool {tool_name!r} input_schema.properties must be a mapping."
        )
    names: list[str] = []
    for raw_key in properties.keys():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise WorldDiscoveryValidationError(
                f"Tool {tool_name!r} schema parameter names must be non-empty strings."
            )
        if any(ch in raw_key for ch in ("\r", "\n", "\x00")):
            raise WorldDiscoveryValidationError(
                f"Tool {tool_name!r} schema parameter name contains control characters."
            )
        if _is_forbidden_secret_key(raw_key):
            raise WorldDiscoveryValidationError(
                f"Tool {tool_name!r} contains forbidden secret parameter {raw_key!r}."
            )
        names.append(raw_key)
    return sorted(names)


def tools_to_mold_services(
    tools: Sequence[Mapping[str, Any]],
    *,
    max_role_length: int = MAX_SERVICE_ROLE_LENGTH,
) -> list[dict[str, Any]]:
    """Convert normalized untrusted MCP tool metadata into ProductMold.services entries."""

    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise WorldDiscoveryValidationError("tools must be a sequence of tool mappings.")
    if (
        isinstance(max_role_length, bool)
        or not isinstance(max_role_length, int)
        or max_role_length < 16
    ):
        raise WorldDiscoveryValidationError(
            "max_role_length must be an integer >= 16."
        )

    services: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for idx, raw_tool in enumerate(tools):
        if not isinstance(raw_tool, Mapping):
            raise WorldDiscoveryValidationError(
                f"tools[{idx}] must be a mapping."
            )
        if _contains_nul_byte(raw_tool):
            raise WorldDiscoveryValidationError(
                f"tools[{idx}] must not contain NUL bytes."
            )
        try:
            _ensure_no_forbidden_keys(raw_tool, f"tools[{idx}]")
            json.dumps(dict(raw_tool), allow_nan=False)
        except (MoldValidationError, TypeError, ValueError) as exc:
            raise WorldDiscoveryValidationError(
                f"tools[{idx}] failed safety/JSON validation: {exc}"
            ) from None

        tool_name = raw_tool.get("name")
        if (
            not _is_non_empty_string(tool_name)
            or any(ch in tool_name for ch in ("\r", "\n", "\x00"))
            or any(ch.isspace() for ch in tool_name)
        ):
            raise WorldDiscoveryValidationError(
                f"tools[{idx}].name must be a non-empty identifier without whitespace."
            )
        if tool_name in seen_names:
            raise WorldDiscoveryValidationError(
                f"Duplicate tool descriptor {tool_name!r} in tools list."
            )
        seen_names.add(tool_name)

        description = raw_tool.get("description")
        title = raw_tool.get("title")
        if isinstance(description, str) and description.strip():
            role = _sanitize_role_text(
                description,
                tool_name,
                max_length=max_role_length,
            )
        elif isinstance(title, str) and title.strip():
            role = _sanitize_role_text(
                title,
                tool_name,
                max_length=max_role_length,
            )
        else:
            role = f"Discovered MCP tool {tool_name}"

        input_schema = (
            raw_tool["input_schema"]
            if "input_schema" in raw_tool
            else raw_tool.get("inputSchema")
        )
        parameter_names = _extract_safe_parameter_names(tool_name, input_schema)

        services.append(
            {
                "service_name": tool_name,
                "role": role,
                "required": False,
                "trusted": False,
                "parameter_names": parameter_names,
            }
        )

    try:
        _ensure_no_forbidden_keys(services, "services")
        validated = _validate_services(services)
        serialized = json.dumps(validated, allow_nan=False)
    except (MoldValidationError, TypeError, ValueError) as exc:
        raise WorldDiscoveryValidationError(
            f"Mapped services failed ProductMold validation: {exc}"
        ) from None

    return json.loads(serialized)


class AsyncBridge:
    """Owned background event-loop thread for safe synchronous->async calls."""

    def __init__(self, *, name: str = "world-discovery-async-bridge") -> None:
        if not _is_non_empty_string(name):
            raise WorldDiscoveryValidationError("Bridge thread name must be non-empty.")
        self._state_lock = threading.Lock()
        self._ready = threading.Event()
        self._closing = False
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._startup_error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._thread_main,
            name=name,
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S):
            raise WorldDiscoveryBridgeError(
                "AsyncBridge background event loop failed to start."
            )
        if self._startup_error is not None:
            raise WorldDiscoveryBridgeError(
                f"AsyncBridge background event loop failed: {self._startup_error}"
            )

    @property
    def is_closed(self) -> bool:
        with self._state_lock:
            return self._closed or self._closing

    def _thread_main(self) -> None:
        loop: asyncio.AbstractEventLoop | None = None
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
            return

        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            finally:
                try:
                    asyncio.set_event_loop(None)
                except Exception:
                    pass
                loop.close()

    def run(
        self,
        coro: Coroutine[Any, Any, T],
        *,
        timeout: float | None = DEFAULT_BRIDGE_CALL_TIMEOUT_S,
    ) -> T:
        """Run a coroutine on the owned event loop and wait safely for its result."""

        if not inspect.iscoroutine(coro):
            raise WorldDiscoveryValidationError(
                "AsyncBridge.run() requires a coroutine object."
            )

        effective_timeout: float | None = None
        if timeout is not None:
            effective_timeout = _validate_positive_timeout(timeout, "timeout")

        if threading.get_ident() == self._thread.ident:
            coro.close()
            raise WorldDiscoveryBridgeError(
                "AsyncBridge.run() cannot be called from its own event-loop thread."
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            coro.close()
            raise WorldDiscoveryBridgeError(
                "AsyncBridge.run() cannot block a thread with a running asyncio event loop."
            )

        with self._state_lock:
            if self._closed or self._closing or self._loop is None:
                coro.close()
                raise WorldDiscoveryBridgeError("AsyncBridge is closed.")
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)

        try:
            return future.result(timeout=effective_timeout)
        except TimeoutError:
            future.cancel()
            raise WorldDiscoveryBridgeError(
                f"Bridged async call timed out after {effective_timeout}s."
            ) from None
        except concurrent.futures.CancelledError:
            raise WorldDiscoveryBridgeError(
                "Bridged async operation was cancelled."
            ) from None
        except BaseException:
            if not future.done():
                future.cancel()
            raise

    def close(
        self,
        *,
        timeout: float = DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S,
    ) -> None:
        """Stop the background event loop cleanly and join its worker thread."""

        join_timeout = _validate_positive_timeout(timeout, "timeout")
        with self._state_lock:
            if self._closed:
                return
            self._closing = True
            loop = self._loop

        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass

        if threading.get_ident() != self._thread.ident:
            self._thread.join(timeout=join_timeout)
            if self._thread.is_alive():
                raise WorldDiscoveryBridgeError(
                    f"AsyncBridge thread did not terminate within {join_timeout}s."
                )

        with self._state_lock:
            self._closed = True

    def __enter__(self) -> "AsyncBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class WorldDiscoveryBridge:
    """Synchronous adapter bridging WorldMcpClient into MoldSynthesizer dispatchers."""

    def __init__(
        self,
        factory_client: WorldMcpClient,
        *,
        app_client: WorldMcpClient | None = None,
        bridge: AsyncBridge | None = None,
        call_timeout_s: float = DEFAULT_BRIDGE_CALL_TIMEOUT_S,
    ) -> None:
        if not isinstance(factory_client, WorldMcpClient):
            raise WorldDiscoveryValidationError(
                "factory_client must be a WorldMcpClient instance."
            )
        if factory_client.role != ROLE_FACTORY:
            raise WorldDiscoveryValidationError(
                f"factory_client must have role={ROLE_FACTORY!r}, got {factory_client.role!r}."
            )

        if app_client is not None:
            if not isinstance(app_client, WorldMcpClient):
                raise WorldDiscoveryValidationError(
                    "app_client must be a WorldMcpClient instance when provided."
                )
            if app_client.role != ROLE_APP:
                raise WorldDiscoveryValidationError(
                    f"app_client must have role={ROLE_APP!r}, got {app_client.role!r}."
                )

        if bridge is not None and not isinstance(bridge, AsyncBridge):
            raise WorldDiscoveryValidationError(
                "bridge must be an AsyncBridge instance when provided."
            )

        self.factory_client = factory_client
        self.app_client = app_client
        self.call_timeout_s = _validate_positive_timeout(
            call_timeout_s,
            "call_timeout_s",
        )
        self._owns_bridge = bridge is None
        self._bridge = bridge if bridge is not None else AsyncBridge()
        self._factory_lock = threading.Lock()
        self._app_lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"WorldDiscoveryBridge(factory_client={self.factory_client!r}, "
            f"has_app_client={self.app_client is not None})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _secrets(self) -> tuple[str, ...]:
        secrets = [self.factory_client._token]
        if self.app_client is not None:
            secrets.append(self.app_client._token)
        return tuple(dict.fromkeys(s for s in secrets if s))

    def _run_coro(self, coro: Coroutine[Any, Any, T]) -> T:
        secrets = self._secrets()
        try:
            return self._bridge.run(coro, timeout=self.call_timeout_s)
        except WorldDiscoveryBridgeError:
            raise
        except WorldMcpAuthError as exc:
            raise WorldDiscoveryBridgeError(
                redact_secret(str(exc), secrets),
                status_code=exc.status_code,
                auth_failure=True,
                transient=False,
            ) from None
        except WorldMcpToolError as exc:
            raise WorldDiscoveryBridgeError(
                redact_secret(str(exc), secrets),
                status_code=exc.status_code,
                auth_failure=False,
                transient=exc.transient,
            ) from None
        except WorldMcpError as exc:
            raise WorldDiscoveryBridgeError(
                redact_secret(str(exc), secrets)
            ) from None
        except Exception as exc:
            raise WorldDiscoveryBridgeError(
                f"World discovery MCP call failed: {redact_secret(str(exc), secrets)}"
            ) from None

    def discover_factory_tools(self) -> list[dict[str, Any]]:
        """Discover and cache the factory MCP client's tool catalog synchronously."""

        with self._factory_lock:
            return self._run_coro(self.factory_client.list_tools())

    def discover_app_tools(self) -> list[dict[str, Any]]:
        """Discover and cache the optional app MCP client's read-only tool catalog."""

        if self.app_client is None:
            raise WorldDiscoveryValidationError(
                "app_client is not configured on WorldDiscoveryBridge."
            )
        with self._app_lock:
            return self._run_coro(self.app_client.list_tools())

    def discovered_services(self) -> list[dict[str, Any]]:
        """Discover optional app tools and map them to untrusted ProductMold.services."""

        tools = self.discover_app_tools()
        return tools_to_mold_services(tools)

    def _call_factory_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        async def _discover_if_needed_and_call() -> dict[str, Any]:
            if self.factory_client.get_catalog() is None:
                async with self.factory_client.open_session() as session:
                    await self.factory_client.list_tools(session=session)
                    return await self.factory_client.call_tool(
                        tool_name,
                        arguments,
                        session=session,
                    )
            return await self.factory_client.call_tool(tool_name, arguments)

        with self._factory_lock:
            return self._run_coro(_discover_if_needed_and_call())

    def view(self) -> dict[str, Any]:
        """Synchronous view_dispatcher compatible with MoldSynthesizer and discovery.view()."""

        result = self._call_factory_tool("view", {})
        if result.get("trusted") is not False:
            raise WorldDiscoveryBridgeError(
                "MCP 'view' tool returned non-untrusted envelope."
            )
        data = result.get("data")
        if not isinstance(data, Mapping):
            raise WorldDiscoveryBridgeError(
                "MCP 'view' tool did not return a structured mapping snapshot."
            )

        secrets = self._secrets()
        try:
            _ensure_no_forbidden_keys(data, "view_snapshot")
            serialized = json.dumps(dict(data), allow_nan=False)
        except (MoldValidationError, TypeError, ValueError) as exc:
            raise WorldDiscoveryBridgeError(
                f"Invalid MCP 'view' snapshot: {redact_secret(str(exc), secrets)}"
            ) from None

        if "\x00" in serialized:
            raise WorldDiscoveryBridgeError(
                "MCP 'view' snapshot must not contain NUL bytes."
            )
        for secret in secrets:
            if secret in serialized:
                raise WorldDiscoveryBridgeError(
                    "MCP 'view' snapshot exposed credential material."
                )

        return json.loads(serialized)

    def ask_person(
        self,
        persona_id: str,
        question: str,
    ) -> str | dict[str, Any]:
        """Synchronous ask_person_dispatcher compatible with MoldSynthesizer."""

        if not _is_non_empty_string(persona_id) or "\x00" in persona_id:
            raise WorldDiscoveryValidationError(
                "persona_id must be a non-empty string without NUL bytes."
            )
        if not _is_non_empty_string(question) or "\x00" in question:
            raise WorldDiscoveryValidationError(
                "question must be a non-empty string without NUL bytes."
            )
        if len(question) > MAX_QUESTION_LENGTH:
            raise WorldDiscoveryValidationError(
                f"question must not exceed {MAX_QUESTION_LENGTH} characters."
            )

        result = self._call_factory_tool(
            "ask_person",
            {"persona_id": persona_id, "question": question},
        )
        if result.get("trusted") is not False:
            raise WorldDiscoveryBridgeError(
                "MCP 'ask_person' tool returned non-untrusted envelope."
            )

        secrets = self._secrets()
        data = result.get("data")
        if data is not None:
            if not isinstance(data, Mapping):
                raise WorldDiscoveryBridgeError(
                    "MCP 'ask_person' structured data must be a mapping."
                )
            try:
                _ensure_no_forbidden_keys(data, "ask_person_reply")
                serialized = json.dumps(dict(data), allow_nan=False)
            except (MoldValidationError, TypeError, ValueError) as exc:
                raise WorldDiscoveryBridgeError(
                    f"Invalid MCP 'ask_person' reply: {redact_secret(str(exc), secrets)}"
                ) from None
            if "\x00" in serialized:
                raise WorldDiscoveryBridgeError(
                    "MCP 'ask_person' reply must not contain NUL bytes."
                )
            for secret in secrets:
                if secret in serialized:
                    raise WorldDiscoveryBridgeError(
                        "MCP 'ask_person' reply exposed credential material."
                    )
            return json.loads(serialized)

        text = result.get("text")
        if not _is_non_empty_string(text):
            raise WorldDiscoveryBridgeError(
                "MCP 'ask_person' tool returned an empty response."
            )
        assert isinstance(text, str)
        if "\x00" in text:
            raise WorldDiscoveryBridgeError(
                "MCP 'ask_person' reply must not contain NUL bytes."
            )
        for secret in secrets:
            if secret in text:
                raise WorldDiscoveryBridgeError(
                    "MCP 'ask_person' reply exposed credential material."
                )
        return text

    def close(
        self,
        *,
        timeout: float = DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S,
    ) -> None:
        """Close the internally owned AsyncBridge if created by this instance."""

        if self._owns_bridge:
            self._bridge.close(timeout=timeout)

    def __enter__(self) -> "WorldDiscoveryBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
