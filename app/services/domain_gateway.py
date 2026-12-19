"""Token-separated World MCP client construction and generic DomainToolGateway."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from app.config import redact_secret
from app.order_store import OrderStore, orders as default_orders
from app.policies.product_mold import MoldValidationError, _ensure_no_forbidden_keys
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.world_discovery import (
    DEFAULT_BRIDGE_CALL_TIMEOUT_S,
    DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S,
    AsyncBridge,
    WorldDiscoveryBridge,
    WorldDiscoveryBridgeError,
)
from app.services.world_mcp import (
    FACTORY_ONLY_TOOLS,
    MCP_DEFAULT_SSE_READ_TIMEOUT,
    MCP_DEFAULT_TIMEOUT,
    ROLE_APP,
    ROLE_FACTORY,
    HttpClientFactory,
    SessionFactory,
    WorldMcpClient,
    WorldMcpConfigError,
    WorldMcpError,
    WorldMcpValidationError,
)


class DomainGatewayError(RuntimeError):
    """Raised when domain tool gateway setup or execution fails safely."""


class DomainGatewayConfigError(DomainGatewayError, ValueError):
    """Raised when order-scoped MCP client or gateway configuration is invalid."""


class DomainGatewayValidationError(DomainGatewayError, ValueError):
    """Raised when tool selection, arguments, allowlists, or outputs fail validation."""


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


def _validate_positive_timeout(value: Any, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise DomainGatewayConfigError(f"{field_name} must be a finite number > 0.")
    return float(value)


def _validate_tool_identifier(value: Any, field_name: str = "tool name") -> str:
    if (
        not _is_non_empty_string(value)
        or _has_control_chars(value)
        or any(ch.isspace() for ch in value)
    ):
        raise DomainGatewayValidationError(
            f"{field_name} must be a non-empty identifier without whitespace."
        )
    return value


def _collect_registry_secrets(
    order_id: str,
    registry: OrderRuntimeRegistry,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, ...]:
    collected: list[str] = []
    ctx = registry.get(order_id)
    if ctx is not None:
        collected.extend(ctx.secret_values())
    for secret in extra_secrets:
        if isinstance(secret, str) and secret:
            collected.append(secret)
    return tuple(dict.fromkeys(s for s in collected if s))


def _resolve_order_mcp_url(
    order_id: Any,
    store: OrderStore,
    explicit_mcp_url: Any = None,
) -> str:
    if not _is_non_empty_string(order_id) or _has_control_chars(order_id):
        raise DomainGatewayValidationError(
            "order_id must be a non-empty string without control characters."
        )
    if not isinstance(store, OrderStore):
        raise DomainGatewayConfigError("store must be an OrderStore instance.")

    order = store.get(order_id)
    if order is None:
        raise DomainGatewayConfigError(
            f"Order {order_id!r} was not found in OrderStore."
        )

    if explicit_mcp_url is not None:
        if not _is_non_empty_string(explicit_mcp_url):
            raise DomainGatewayConfigError(
                "Explicit mcp_url override must be a non-empty HTTP(S) URL."
            )
        return explicit_mcp_url

    world = order.get("world")
    if not isinstance(world, Mapping) or not _is_non_empty_string(world.get("mcp_url")):
        raise DomainGatewayConfigError(
            f"Order {order_id!r} is missing world['mcp_url']."
        )
    return str(world["mcp_url"])


def create_factory_mcp_client(
    order_id: str,
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    mcp_url: str | None = None,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
    timeout_s: float = MCP_DEFAULT_TIMEOUT,
    sse_read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
) -> WorldMcpClient:
    """Create a factory-role WorldMcpClient for an active order using its factory_token."""

    active_store = store if store is not None else default_orders
    active_registry = registry if registry is not None else runtime_state
    if not isinstance(active_registry, OrderRuntimeRegistry):
        raise DomainGatewayConfigError(
            "registry must be an OrderRuntimeRegistry instance."
        )

    secrets = _collect_registry_secrets(order_id, active_registry)
    resolved_url = _resolve_order_mcp_url(order_id, active_store, mcp_url)

    factory_token = active_registry.get_factory_token(order_id)
    if factory_token is None:
        raise DomainGatewayConfigError(
            f"Active factory_token is unavailable for order {order_id!r}."
        )

    try:
        return WorldMcpClient(
            resolved_url,
            factory_token,
            ROLE_FACTORY,
            session_factory=session_factory,
            http_client_factory=http_client_factory,
            timeout_s=timeout_s,
            sse_read_timeout_s=sse_read_timeout_s,
        )
    except WorldMcpConfigError as exc:
        raise DomainGatewayConfigError(
            redact_secret(str(exc), (*secrets, factory_token))
        ) from None


def create_app_mcp_client(
    order_id: str,
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    mcp_url: str | None = None,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
    timeout_s: float = MCP_DEFAULT_TIMEOUT,
    sse_read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
) -> WorldMcpClient:
    """Create an app-role WorldMcpClient for a non-failed order using its app_token."""

    active_store = store if store is not None else default_orders
    active_registry = registry if registry is not None else runtime_state
    if not isinstance(active_registry, OrderRuntimeRegistry):
        raise DomainGatewayConfigError(
            "registry must be an OrderRuntimeRegistry instance."
        )

    secrets = _collect_registry_secrets(order_id, active_registry)
    resolved_url = _resolve_order_mcp_url(order_id, active_store, mcp_url)

    app_token = active_registry.get_app_token(order_id)
    if app_token is None:
        raise DomainGatewayConfigError(
            f"App token is unavailable for order {order_id!r}."
        )

    try:
        return WorldMcpClient(
            resolved_url,
            app_token,
            ROLE_APP,
            session_factory=session_factory,
            http_client_factory=http_client_factory,
            timeout_s=timeout_s,
            sse_read_timeout_s=sse_read_timeout_s,
        )
    except WorldMcpConfigError as exc:
        raise DomainGatewayConfigError(
            redact_secret(str(exc), (*secrets, app_token))
        ) from None


def create_world_discovery_bridge_for_order(
    order_id: str,
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    factory_mcp_url: str | None = None,
    app_mcp_url: str | None = None,
    bridge: AsyncBridge | None = None,
    call_timeout_s: float = DEFAULT_BRIDGE_CALL_TIMEOUT_S,
    factory_session_factory: SessionFactory | None = None,
    app_session_factory: SessionFactory | None = None,
    factory_http_client_factory: HttpClientFactory | None = None,
    app_http_client_factory: HttpClientFactory | None = None,
    timeout_s: float = MCP_DEFAULT_TIMEOUT,
    sse_read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
) -> WorldDiscoveryBridge:
    """Create a WorldDiscoveryBridge for an order, leaving app_client optional."""

    active_store = store if store is not None else default_orders
    active_registry = registry if registry is not None else runtime_state
    if not isinstance(active_registry, OrderRuntimeRegistry):
        raise DomainGatewayConfigError(
            "registry must be an OrderRuntimeRegistry instance."
        )

    factory_client = create_factory_mcp_client(
        order_id,
        store=active_store,
        registry=active_registry,
        mcp_url=factory_mcp_url,
        session_factory=factory_session_factory,
        http_client_factory=factory_http_client_factory,
        timeout_s=timeout_s,
        sse_read_timeout_s=sse_read_timeout_s,
    )

    app_client: WorldMcpClient | None = None
    if active_registry.get_app_token(order_id) is not None:
        app_client = create_app_mcp_client(
            order_id,
            store=active_store,
            registry=active_registry,
            mcp_url=app_mcp_url,
            session_factory=app_session_factory,
            http_client_factory=app_http_client_factory,
            timeout_s=timeout_s,
            sse_read_timeout_s=sse_read_timeout_s,
        )

    return WorldDiscoveryBridge(
        factory_client,
        app_client=app_client,
        bridge=bridge,
        call_timeout_s=call_timeout_s,
    )


class DomainToolGateway:
    """Generic app-role MCP domain gateway with strict role/schema/allowlist checks."""

    def __init__(
        self,
        app_client: WorldMcpClient,
        *,
        allowed_tools: Iterable[str] | None = None,
        bridge: AsyncBridge | None = None,
        call_timeout_s: float = DEFAULT_BRIDGE_CALL_TIMEOUT_S,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        if not isinstance(app_client, WorldMcpClient):
            raise DomainGatewayConfigError(
                "app_client must be a WorldMcpClient instance."
            )
        if app_client.role != ROLE_APP:
            raise DomainGatewayConfigError(
                f"DomainToolGateway requires role={ROLE_APP!r}, got {app_client.role!r}."
            )

        if bridge is not None and not isinstance(bridge, AsyncBridge):
            raise DomainGatewayConfigError(
                "bridge must be an AsyncBridge instance when provided."
            )

        validated_timeout = _validate_positive_timeout(
            call_timeout_s,
            "call_timeout_s",
        )

        validated_allowlist: frozenset[str] | None = None
        if allowed_tools is not None:
            if isinstance(allowed_tools, (str, bytes, Mapping)):
                raise DomainGatewayConfigError(
                    "allowed_tools must be an iterable of tool name strings."
                )
            names: list[str] = []
            for raw_name in allowed_tools:
                clean = _validate_tool_identifier(
                    raw_name,
                    field_name="allowed_tools entry",
                )
                if clean in FACTORY_ONLY_TOOLS:
                    raise DomainGatewayValidationError(
                        f"Factory-only tool {clean!r} cannot be added to allowed_tools."
                    )
                names.append(clean)
            validated_allowlist = frozenset(names)

        cleaned_extra: list[str] = []
        for candidate in extra_secrets:
            if isinstance(candidate, str) and candidate:
                cleaned_extra.append(candidate)

        self.app_client = app_client
        self.allowed_tools = validated_allowlist
        self.call_timeout_s = validated_timeout
        self._extra_secrets = tuple(dict.fromkeys(cleaned_extra))
        self._owns_bridge = bridge is None
        self._bridge = bridge if bridge is not None else AsyncBridge(name="domain-gateway-async-bridge")
        self._sync_lock = threading.Lock()
        self._closed = False

    def __repr__(self) -> str:
        allow_count = len(self.allowed_tools) if self.allowed_tools is not None else None
        return (
            f"DomainToolGateway(app_client={self.app_client!r}, "
            f"allowed_tools_count={allow_count})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def _secrets(self) -> tuple[str, ...]:
        secrets = [self.app_client._token, *self._extra_secrets]
        return tuple(dict.fromkeys(s for s in secrets if s))

    def _scrub(self, text: Any) -> str:
        return redact_secret(str(text), self._secrets())

    def _validate_safe_payload(
        self,
        value: Any,
        *,
        field_name: str,
        error_cls: type[DomainGatewayError],
    ) -> Any:
        if _contains_nul_byte(value):
            raise error_cls(f"{field_name} must not contain NUL bytes.")
        try:
            _ensure_no_forbidden_keys(value, field_name)
            serialized = json.dumps(value, allow_nan=False, ensure_ascii=False)
        except (MoldValidationError, TypeError, ValueError) as exc:
            raise error_cls(
                f"{field_name} failed safety/JSON validation: {self._scrub(exc)}"
            ) from None

        if "\x00" in serialized:
            raise error_cls(f"{field_name} must not contain NUL bytes.")
        for secret in self._secrets():
            if secret in serialized:
                raise error_cls(
                    f"{field_name} exposed credential material."
                )
        decoded = json.loads(serialized)
        if _contains_nul_byte(decoded):
            raise error_cls(f"{field_name} must not contain NUL bytes.")
        return decoded

    def _validate_tool_call_inputs(
        self,
        name: Any,
        arguments: Any,
    ) -> tuple[str, dict[str, Any]]:
        clean_name = _validate_tool_identifier(name, field_name="tool_name")
        if clean_name in FACTORY_ONLY_TOOLS:
            raise DomainGatewayValidationError(
                f"Factory-only tool {clean_name!r} is forbidden in DomainToolGateway."
            )
        if self.allowed_tools is not None and clean_name not in self.allowed_tools:
            raise DomainGatewayValidationError(
                f"Tool {clean_name!r} is not permitted by DomainToolGateway allowlist."
            )

        if arguments is None:
            clean_args: dict[str, Any] = {}
        elif not isinstance(arguments, Mapping):
            raise DomainGatewayValidationError(
                "Tool arguments must be a mapping or None."
            )
        else:
            clean_args = self._validate_safe_payload(
                dict(arguments),
                field_name=f"arguments[{clean_name!r}]",
                error_cls=DomainGatewayValidationError,
            )

        return clean_name, clean_args

    async def discover_tools(
        self,
        *,
        session: Any = None,
    ) -> list[dict[str, Any]]:
        """Discover and normalize app-role MCP tools cleanly without trusting output."""

        if self._closed:
            raise DomainGatewayError("DomainToolGateway is closed.")
        try:
            tools = await self.app_client.list_tools(session=session)
        except BaseException as exc:
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, BaseExceptionGroup):
                cancelled, _ = exc.split(
                    lambda leaf: isinstance(
                        leaf, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
                    )
                )
                if cancelled is not None:
                    raise
            if isinstance(exc, WorldMcpValidationError):
                raise DomainGatewayValidationError(self._scrub(exc)) from None
            if isinstance(exc, WorldMcpError):
                raise DomainGatewayError(self._scrub(exc)) from None
            raise DomainGatewayError(
                f"Domain tool discovery failed: {self._scrub(exc)}"
            ) from None

        validated = self._validate_safe_payload(
            tools,
            field_name="discovered_tools",
            error_cls=DomainGatewayError,
        )
        if not isinstance(validated, list):
            raise DomainGatewayError("Discovered tools payload must be a list.")
        for entry in validated:
            if not isinstance(entry, Mapping) or entry.get("trusted") is not False:
                raise DomainGatewayError(
                    "Discovered tool metadata must mark trusted=False."
                )
        return validated

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        session: Any = None,
    ) -> dict[str, Any]:
        """Discover catalog if needed and call an app tool via WorldMcpClient."""

        if self._closed:
            raise DomainGatewayError("DomainToolGateway is closed.")

        clean_name, clean_args = self._validate_tool_call_inputs(name, arguments)

        try:
            if self.app_client.get_catalog() is None:
                if session is not None:
                    await self.app_client.list_tools(session=session)
                    raw_result = await self.app_client.call_tool(
                        clean_name,
                        clean_args,
                        session=session,
                    )
                else:
                    async with self.app_client.open_session() as active_session:
                        await self.app_client.list_tools(session=active_session)
                        raw_result = await self.app_client.call_tool(
                            clean_name,
                            clean_args,
                            session=active_session,
                        )
            else:
                raw_result = await self.app_client.call_tool(
                    clean_name,
                    clean_args,
                    session=session,
                )
        except BaseException as exc:
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, BaseExceptionGroup):
                cancelled, _ = exc.split(
                    lambda leaf: isinstance(
                        leaf, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)
                    )
                )
                if cancelled is not None:
                    raise
            if isinstance(exc, DomainGatewayError):
                raise type(exc)(self._scrub(exc)) from None
            if isinstance(exc, WorldMcpValidationError):
                raise DomainGatewayValidationError(self._scrub(exc)) from None
            if isinstance(exc, WorldMcpError):
                raise DomainGatewayError(self._scrub(exc)) from None
            raise DomainGatewayError(
                f"Domain tool {clean_name!r} invocation failed: {self._scrub(exc)}"
            ) from None

        if not isinstance(raw_result, Mapping):
            raise DomainGatewayError(
                f"Domain tool {clean_name!r} returned a non-mapping envelope."
            )
        if raw_result.get("trusted") is not False:
            raise DomainGatewayError(
                f"Domain tool {clean_name!r} response must have trusted=False."
            )
        if raw_result.get("role") != ROLE_APP:
            raise DomainGatewayError(
                f"Domain tool {clean_name!r} response role must be {ROLE_APP!r}."
            )

        clean_result = self._validate_safe_payload(
            dict(raw_result),
            field_name=f"domain_result[{clean_name!r}]",
            error_cls=DomainGatewayError,
        )
        return clean_result

    def discover_tools_sync(self) -> list[dict[str, Any]]:
        """Synchronously discover app tools via the AsyncBridge."""

        if self._closed:
            raise DomainGatewayError("DomainToolGateway is closed.")
        with self._sync_lock:
            try:
                return self._bridge.run(
                    self.discover_tools(),
                    timeout=self.call_timeout_s,
                )
            except DomainGatewayError:
                raise
            except WorldDiscoveryBridgeError as exc:
                raise DomainGatewayError(self._scrub(exc)) from None
            except Exception as exc:
                raise DomainGatewayError(
                    f"Sync domain discovery failed: {self._scrub(exc)}"
                ) from None

    def call_tool_sync(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronously execute an app tool via the AsyncBridge."""

        if self._closed:
            raise DomainGatewayError("DomainToolGateway is closed.")
        clean_name, clean_args = self._validate_tool_call_inputs(name, arguments)
        with self._sync_lock:
            try:
                return self._bridge.run(
                    self.call_tool(clean_name, clean_args),
                    timeout=self.call_timeout_s,
                )
            except DomainGatewayError:
                raise
            except WorldDiscoveryBridgeError as exc:
                raise DomainGatewayError(self._scrub(exc)) from None
            except Exception as exc:
                raise DomainGatewayError(
                    f"Sync domain call failed: {self._scrub(exc)}"
                ) from None

    def close(
        self,
        *,
        timeout: float = DEFAULT_BRIDGE_SHUTDOWN_TIMEOUT_S,
    ) -> None:
        """Close the internally owned AsyncBridge if created by this gateway."""

        self._closed = True
        if self._owns_bridge:
            self._bridge.close(timeout=timeout)

    def __enter__(self) -> "DomainToolGateway":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def create_domain_gateway_for_order(
    order_id: str,
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    mcp_url: str | None = None,
    allowed_tools: Iterable[str] | None = None,
    bridge: AsyncBridge | None = None,
    call_timeout_s: float = DEFAULT_BRIDGE_CALL_TIMEOUT_S,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
    timeout_s: float = MCP_DEFAULT_TIMEOUT,
    sse_read_timeout_s: float = MCP_DEFAULT_SSE_READ_TIMEOUT,
) -> DomainToolGateway:
    """Create a token-separated, secret-scrubbed DomainToolGateway for an order."""

    active_store = store if store is not None else default_orders
    active_registry = registry if registry is not None else runtime_state
    if not isinstance(active_registry, OrderRuntimeRegistry):
        raise DomainGatewayConfigError(
            "registry must be an OrderRuntimeRegistry instance."
        )

    extra_secrets = _collect_registry_secrets(order_id, active_registry)
    app_client = create_app_mcp_client(
        order_id,
        store=active_store,
        registry=active_registry,
        mcp_url=mcp_url,
        session_factory=session_factory,
        http_client_factory=http_client_factory,
        timeout_s=timeout_s,
        sse_read_timeout_s=sse_read_timeout_s,
    )
    return DomainToolGateway(
        app_client,
        allowed_tools=allowed_tools,
        bridge=bridge,
        call_timeout_s=call_timeout_s,
        extra_secrets=extra_secrets,
    )
