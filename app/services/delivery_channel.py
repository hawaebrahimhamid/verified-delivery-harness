from collections.abc import Callable, Iterable, Mapping
from typing import Any

from app.config import redact_secret
from app.order_store import OrderStore, orders as default_orders
from app.services.domain_gateway import (
    DomainGatewayConfigError,
    DomainGatewayError,
    DomainGatewayValidationError,
    DomainToolGateway,
    create_domain_gateway_for_order,
)
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.world_mcp import (
    FACTORY_ONLY_TOOLS,
    HttpClientFactory,
    SessionFactory,
)

MAX_ROUTED_SUMMARY_LENGTH = 2000
SUPPORTED_DELIVERY_STATUSES = frozenset({"handled", "deferred", "rejected"})


class DeliveryTransportError(Exception):
    """Raised when a delivery transport attempt fails due to network or timeout."""


class DeliveryChannelNotConfiguredError(Exception):
    """Raised when no live delivery channel dispatcher is configured."""


DeliveryDispatcher = Callable[
    [Mapping[str, Any], str, str, str, dict[str, Any]],
    Mapping[str, Any],
]
DeliveryKindHandler = Callable[
    [Mapping[str, Any], str, str, dict[str, Any]],
    Mapping[str, Any],
]
DomainDeliveryKindHandler = Callable[
    [DomainToolGateway | None, Mapping[str, Any], str, str, dict[str, Any]],
    Mapping[str, Any],
]
DomainDefaultDeliveryKindHandler = Callable[
    [DomainToolGateway, Mapping[str, Any], str, str, str, dict[str, Any]],
    Mapping[str, Any],
]


class RoutingDeliveryDispatcher:
    """Fail-closed delivery router keyed by delivery event `kind`.

    Unknown or unregistered event kinds reject safely without guessing
    undocumented world schemas.
    """

    def __init__(
        self,
        handlers: Mapping[str, DeliveryKindHandler] | None = None,
    ) -> None:
        self._handlers: dict[str, DeliveryKindHandler] = {}
        if handlers is not None:
            if not isinstance(handlers, Mapping):
                raise TypeError("handlers must be a mapping.")
            for kind, fn in handlers.items():
                self.register(kind, fn)

    def register(self, kind: str, handler: DeliveryKindHandler) -> None:
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Delivery kind must be a non-empty string.")
        if not callable(handler):
            raise TypeError(f"Handler for delivery kind {kind!r} must be callable.")
        self._handlers[kind] = handler

    @property
    def registered_kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers.keys()))

    def __call__(
        self,
        live_release: Mapping[str, Any],
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: dict[str, Any],
    ) -> Mapping[str, Any]:
        handler = self._handlers.get(kind)
        if handler is None:
            return {
                "status": "rejected",
                "summary": (
                    f"Unsupported or unconfigured delivery event kind {kind!r}."
                )[:MAX_ROUTED_SUMMARY_LENGTH],
            }
        return handler(live_release, request_id, virtual_now, payload)


class DomainToolGatewayDeliveryDispatcher:
    """Fail-closed delivery dispatcher scaffold backed by DomainToolGateway.

    Routes only explicitly registered event kinds, opens an order-scoped
    app-role DomainToolGateway using RAM-only `runtime_state` app_tokens,
    restricts calls strictly to discovered/allowlisted non-factory tools, and
    closes the gateway safely after handling each event.
    """

    def __init__(
        self,
        *,
        store: OrderStore | None = None,
        registry: OrderRuntimeRegistry | None = None,
        handlers: Mapping[str, DomainDeliveryKindHandler] | None = None,
        default_handler: DomainDefaultDeliveryKindHandler | None = None,
        session_factory: SessionFactory | None = None,
        http_client_factory: HttpClientFactory | None = None,
        gateway_factory: Callable[..., DomainToolGateway] | None = None,
        require_discovered_catalog: bool = True,
    ) -> None:
        self.store = store if store is not None else default_orders
        self.registry = registry if registry is not None else runtime_state
        self._session_factory = session_factory
        self._http_client_factory = http_client_factory
        self._gateway_factory = (
            gateway_factory
            if gateway_factory is not None
            else create_domain_gateway_for_order
        )
        self.require_discovered_catalog = require_discovered_catalog
        self._router = RoutingDeliveryDispatcher()
        if default_handler is not None and not callable(default_handler):
            raise TypeError("default_handler must be callable when provided.")
        self._default_handler = default_handler

        if handlers is not None:
            if not isinstance(handlers, Mapping):
                raise TypeError("handlers must be a mapping.")
            for kind, handler in handlers.items():
                self.register(kind, handler)

    def _run_with_gateway(
        self,
        *,
        live_release: Mapping[str, Any],
        request_id: str,
        virtual_now: str,
        payload: dict[str, Any],
        invoke_fn: Callable[[DomainToolGateway], Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        order_id = (
            live_release.get("order_id") if isinstance(live_release, Mapping) else None
        )
        if not isinstance(order_id, str) or not order_id.strip():
            return {
                "status": "rejected",
                "summary": "Live release is missing order_id for domain tool dispatch.",
            }

        allowed_tools: tuple[str, ...] | None = None
        catalog = self.store.get_discovered_tool_catalog(order_id, role="app")

        if catalog is None:
            if self.require_discovered_catalog:
                return {
                    "status": "rejected",
                    "summary": "No discovered app tool catalog is available for this release.",
                }
        else:
            tools = catalog.get("tools", ())
            allowed_tools = tuple(
                entry["name"]
                for entry in tools
                if isinstance(entry, Mapping)
                and isinstance(entry.get("name"), str)
                and entry["name"] not in FACTORY_ONLY_TOOLS
            )

        app_token = self.registry.get_app_token(order_id)
        if app_token is None:
            return {
                "status": "rejected",
                "summary": "App runtime credential is unavailable for domain delivery.",
            }

        ctx = self.registry.get(order_id)
        order_secrets = ctx.secret_values() if ctx is not None else (app_token,)

        gateway: DomainToolGateway | None = None
        try:
            gateway_kwargs: dict[str, Any] = {
                "store": self.store,
                "registry": self.registry,
                "allowed_tools": allowed_tools,
            }
            if self._session_factory is not None:
                gateway_kwargs["session_factory"] = self._session_factory
            if self._http_client_factory is not None:
                gateway_kwargs["http_client_factory"] = self._http_client_factory
            gateway = self._gateway_factory(order_id, **gateway_kwargs)
            raw = invoke_fn(gateway)
        except (DomainGatewayConfigError, DomainGatewayValidationError) as exc:
            safe_exc = redact_secret(str(exc), order_secrets)
            return {
                "status": "rejected",
                "summary": f"Domain delivery rejected: {safe_exc}"[:MAX_ROUTED_SUMMARY_LENGTH],
            }
        except DomainGatewayError as exc:
            raise DeliveryTransportError(
                redact_secret(str(exc), order_secrets)
            ) from None
        finally:
            if gateway is not None:
                try:
                    gateway.close()
                except Exception:
                    pass

        if not isinstance(raw, Mapping):
            return {
                "status": "rejected",
                "summary": "Delivery handler returned invalid non-mapping response.",
            }
        status = raw.get("status")
        if status not in SUPPORTED_DELIVERY_STATUSES:
            return {
                "status": "rejected",
                "summary": "Delivery handler returned unsupported status.",
            }
        return raw

    def register(self, kind: str, handler: DomainDeliveryKindHandler) -> None:
        if not callable(handler):
            raise TypeError(f"Handler for delivery kind {kind!r} must be callable.")

        def _bound_handler(
            live_release: Mapping[str, Any],
            request_id: str,
            virtual_now: str,
            payload: dict[str, Any],
        ) -> Mapping[str, Any]:
            return self._run_with_gateway(
                live_release=live_release,
                request_id=request_id,
                virtual_now=virtual_now,
                payload=payload,
                invoke_fn=lambda gw: handler(
                    gw, live_release, request_id, virtual_now, payload
                ),
            )

        self._router.register(kind, _bound_handler)

    @property
    def registered_kinds(self) -> tuple[str, ...]:
        return self._router.registered_kinds

    @property
    def default_handler(self) -> DomainDefaultDeliveryKindHandler | None:
        return self._default_handler

    @property
    def has_handlers(self) -> bool:
        return bool(self._router.registered_kinds or self._default_handler is not None)

    def __call__(
        self,
        live_release: Mapping[str, Any],
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: dict[str, Any],
    ) -> Mapping[str, Any]:
        if kind in self._router.registered_kinds:
            return self._router(
                live_release,
                request_id,
                kind,
                virtual_now,
                payload,
            )
        if self._default_handler is not None:
            default_fn = self._default_handler
            return self._run_with_gateway(
                live_release=live_release,
                request_id=request_id,
                virtual_now=virtual_now,
                payload=payload,
                invoke_fn=lambda gw: default_fn(
                    gw, live_release, request_id, kind, virtual_now, payload
                ),
            )
        return self._router(
            live_release,
            request_id,
            kind,
            virtual_now,
            payload,
        )


def build_domain_delivery_dispatcher(
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    handlers: Mapping[str, DomainDeliveryKindHandler] | None = None,
    default_handler: DomainDefaultDeliveryKindHandler | None = None,
    session_factory: SessionFactory | None = None,
    http_client_factory: HttpClientFactory | None = None,
    gateway_factory: Callable[..., DomainToolGateway] | None = None,
    require_discovered_catalog: bool = True,
) -> DomainToolGatewayDeliveryDispatcher:
    """Build a fail-closed DomainToolGateway-backed delivery dispatcher scaffold."""

    return DomainToolGatewayDeliveryDispatcher(
        store=store,
        registry=registry,
        handlers=handlers,
        default_handler=default_handler,
        session_factory=session_factory,
        http_client_factory=http_client_factory,
        gateway_factory=gateway_factory,
        require_discovered_catalog=require_discovered_catalog,
    )


def unconfigured_dispatcher(
    live_release: Mapping[str, Any],
    request_id: str,
    kind: str,
    virtual_now: str,
    payload: dict[str, Any],
) -> Mapping[str, Any]:
    """Fail clearly when no live product delivery transport is configured."""

    raise DeliveryChannelNotConfiguredError(
        "No live delivery channel dispatcher is configured."
    )


default_dispatcher: DeliveryDispatcher = unconfigured_dispatcher


def dispatch_delivery(
    live_release: Mapping[str, Any],
    request_id: str,
    kind: str,
    virtual_now: str,
    payload: dict[str, Any],
    dispatcher: DeliveryDispatcher | None = None,
) -> Mapping[str, Any]:
    """Forward a delivery to the live release, retrying transport errors once."""

    active_dispatcher = (
        dispatcher if dispatcher is not None else default_dispatcher
    )

    for attempt in range(2):
        try:
            return active_dispatcher(
                live_release,
                request_id,
                kind,
                virtual_now,
                payload,
            )
        except (DeliveryTransportError, TimeoutError):
            if attempt == 1:
                raise

    raise AssertionError("Unreachable")
