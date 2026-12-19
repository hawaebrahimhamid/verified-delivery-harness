"""Minimal dependency-injected OrderOrchestrator for discovery -> build -> release."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from app.config import redact_secret
from app.order_store import OrderStore, orders as default_orders
from app.policies.model_router import ModelRouter
from app.policies.product_mold import _is_forbidden_secret_key
from app.policies.release import (
    PUBLICATION_FAILED,
    PUBLICATION_PENDING,
    PUBLICATION_PUBLISHED,
    PUBLICATION_UNCERTAIN,
)
from app.services.builder import (
    Builder,
    BuilderNotConfiguredError,
    BuildPreflightError,
    StageExecutor,
    unconfigured_stage_executor,
)
from app.services.domain_gateway import (
    DomainGatewayError,
    create_world_discovery_bridge_for_order,
)
from app.services.halden_trail import HaldenTrailClient
from app.services.model_client import ModelAuthError, ModelTransportError
from app.services.mold_synthesizer import (
    MoldSynthesizer,
    SynthesisConfigurationError,
    SynthesisExecutionError,
)
from app.services.release_manager import (
    Deployer,
    ReleaseManager,
    ReleaseManagerNotConfiguredError,
    ReleasePreflightError,
    ReleaseStateConflictError,
    TestRunner,
    unconfigured_deployer,
    unconfigured_test_runner,
)
from app.services.repo_manager import RepoConflictError, RepoPathError, RepositoryManager
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.world_discovery import (
    WorldDiscoveryBridge,
    WorldDiscoveryBridgeError,
)

logger = logging.getLogger(__name__)

SynthesizerFactory = Callable[[WorldDiscoveryBridge], MoldSynthesizer]
DiscoveryBridgeFactory = Callable[[str], WorldDiscoveryBridge]
HaldenClientFactory = Callable[[str, str], Any]
RepoPathResolver = Callable[[Mapping[str, Any]], Path | str]


class OrderOrchestratorError(RuntimeError):
    """Raised when order orchestration fails safely."""


class OrderOrchestratorConfigError(OrderOrchestratorError, ValueError):
    """Raised when required orchestrator dependencies or credentials are missing."""


class OrderOrchestratorValidationError(OrderOrchestratorError, ValueError):
    """Raised when order identifiers, states, or inputs are invalid."""


class OrderOrchestratorConflictError(OrderOrchestratorError):
    """Raised when concurrent or conflicting processing is attempted for an order."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _detach_json(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _is_permanent_auth_failure(exc: BaseException) -> bool:
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, BaseExceptionGroup):
            queue.extend(cur.exceptions)
        if getattr(cur, "auth_failure", False) or isinstance(cur, ModelAuthError):
            return True
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)
    return False


def _is_transient_orchestrator_error(exc: BaseException) -> bool:
    if _is_permanent_auth_failure(exc):
        return False
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, BaseExceptionGroup):
            queue.extend(cur.exceptions)
        if getattr(cur, "transient", False):
            return True
        if isinstance(cur, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
            return True
        if isinstance(cur, ModelTransportError) and cur.transient:
            return True
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)
    return False


def _collect_secret_strings(
    value: Any,
    *,
    parent_is_secret: bool = False,
) -> list[str]:
    collected: list[str] = []
    if isinstance(value, str):
        if parent_is_secret and value.strip():
            collected.append(value)
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            key_secret = parent_is_secret or (
                isinstance(key, str) and _is_forbidden_secret_key(key)
            )
            collected.extend(
                _collect_secret_strings(nested, parent_is_secret=key_secret)
            )
    elif isinstance(value, (list, tuple)):
        for item in value:
            collected.extend(
                _collect_secret_strings(item, parent_is_secret=parent_is_secret)
            )
    else:
        for attr in (
            "_token",
            "_factory_token",
            "_app_token",
            "factory_token",
            "app_token",
            "webhook_secret",
            "_api_key",
            "api_key",
            "token",
            "secret",
        ):
            attr_val = getattr(value, attr, None)
            if isinstance(attr_val, str) and attr_val.strip():
                collected.append(attr_val)
    return collected


class OrderOrchestrator:
    """Coordinates factory discovery, mold synthesis, build, and release."""

    def __init__(
        self,
        *,
        store: OrderStore | None = None,
        registry: OrderRuntimeRegistry | None = None,
        repo_manager: RepositoryManager,
        router: ModelRouter | None = None,
        stage_executor: StageExecutor | None = None,
        synthesizer: MoldSynthesizer | None = None,
        synthesizer_factory: SynthesizerFactory | None = None,
        builder: Builder | None = None,
        release_manager: ReleaseManager | None = None,
        test_runner: TestRunner | None = None,
        deployer: Deployer | None = None,
        halden_client_factory: HaldenClientFactory | None = None,
        discovery_bridge_factory: DiscoveryBridgeFactory | None = None,
        repo_path_resolver: RepoPathResolver | None = None,
        retain_live_secrets_on_success: bool = True,
    ) -> None:
        active_store = store if store is not None else default_orders
        if not isinstance(active_store, OrderStore):
            raise OrderOrchestratorConfigError(
                "store must be an OrderStore instance."
            )
        active_registry = registry if registry is not None else runtime_state
        if not isinstance(active_registry, OrderRuntimeRegistry):
            raise OrderOrchestratorConfigError(
                "registry must be an OrderRuntimeRegistry instance."
            )
        if not isinstance(repo_manager, RepositoryManager):
            raise OrderOrchestratorConfigError(
                "repo_manager must be a RepositoryManager instance."
            )
        if repo_manager.store is not active_store:
            raise OrderOrchestratorConfigError(
                "repo_manager.store must match orchestrator store."
            )
        if router is not None and not isinstance(router, ModelRouter):
            raise OrderOrchestratorConfigError(
                "router must be a ModelRouter instance when provided."
            )
        if builder is not None and not isinstance(builder, Builder):
            raise OrderOrchestratorConfigError(
                "builder must be a Builder instance when provided."
            )
        if release_manager is not None and not isinstance(
            release_manager, ReleaseManager
        ):
            raise OrderOrchestratorConfigError(
                "release_manager must be a ReleaseManager instance when provided."
            )
        if synthesizer is not None and not isinstance(synthesizer, MoldSynthesizer):
            raise OrderOrchestratorConfigError(
                "synthesizer must be a MoldSynthesizer instance when provided."
            )
        if not isinstance(retain_live_secrets_on_success, bool):
            raise OrderOrchestratorConfigError(
                "retain_live_secrets_on_success must be a boolean."
            )

        self.store = active_store
        self.registry = active_registry
        self.repo_manager = repo_manager
        self._router = router
        self._stage_executor = stage_executor
        self._synthesizer = synthesizer
        self._synthesizer_factory = synthesizer_factory
        self._builder = builder
        self._release_manager = release_manager
        self._test_runner = test_runner
        self._deployer = deployer
        self._halden_client_factory = halden_client_factory
        self._discovery_bridge_factory = discovery_bridge_factory
        self._repo_path_resolver = repo_path_resolver
        self.retain_live_secrets_on_success = retain_live_secrets_on_success

        self._inflight_lock = threading.Lock()
        self._inflight_orders: set[tuple[str, str]] = set()

    def _collect_secrets(
        self,
        order_id: str,
        model_gateway: Any,
        *extra_sources: Any,
    ) -> tuple[str, ...]:
        secrets: list[str] = []
        ctx = self.registry.get(order_id)
        if ctx is not None:
            secrets.extend(ctx.secret_values())
        if model_gateway is not None:
            secrets.extend(_collect_secret_strings(model_gateway))
        for src in extra_sources:
            if src is not None:
                secrets.extend(_collect_secret_strings(src))
        return tuple(dict.fromkeys(s for s in secrets if s))

    def _scrub(self, text: Any, secrets: Sequence[str]) -> str:
        return redact_secret(str(text), secrets)

    def _validate_dependencies_before_run(self) -> None:
        if self._synthesizer is None and self._synthesizer_factory is None:
            raise OrderOrchestratorConfigError(
                "OrderOrchestrator requires synthesizer or synthesizer_factory."
            )

        if self._builder is None:
            if self._router is None:
                raise OrderOrchestratorConfigError(
                    "OrderOrchestrator requires router when builder is not supplied."
                )
            if (
                self._stage_executor is None
                or self._stage_executor is unconfigured_stage_executor
            ):
                raise OrderOrchestratorConfigError(
                    "OrderOrchestrator requires configured stage_executor when builder is not supplied."
                )
        elif (
            self._builder.stage_executor is None
            or self._builder.stage_executor is unconfigured_stage_executor
        ):
            raise OrderOrchestratorConfigError(
                "Injected Builder has unconfigured stage_executor."
            )

        if self._release_manager is None:
            if (
                self._test_runner is None
                or self._test_runner is unconfigured_test_runner
            ):
                raise OrderOrchestratorConfigError(
                    "OrderOrchestrator requires configured test_runner when release_manager is not supplied."
                )
            if self._deployer is None or self._deployer is unconfigured_deployer:
                raise OrderOrchestratorConfigError(
                    "OrderOrchestrator requires configured deployer when release_manager is not supplied."
                )
        else:
            if (
                self._release_manager.test_runner is None
                or self._release_manager.test_runner is unconfigured_test_runner
            ):
                raise OrderOrchestratorConfigError(
                    "Injected ReleaseManager has unconfigured test_runner."
                )
            if (
                self._release_manager.deployer is None
                or self._release_manager.deployer is unconfigured_deployer
            ):
                raise OrderOrchestratorConfigError(
                    "Injected ReleaseManager has unconfigured deployer."
                )
            if self._release_manager.halden_client is None:
                raise OrderOrchestratorConfigError(
                    "Injected ReleaseManager has no halden_client configured."
                )

    def _build_discovery_bridge(
        self,
        order_id: str,
        secrets: Sequence[str],
    ) -> tuple[WorldDiscoveryBridge, bool]:
        if self._discovery_bridge_factory is not None:
            try:
                bridge = self._discovery_bridge_factory(order_id)
            except DomainGatewayError as exc:
                raise OrderOrchestratorConfigError(
                    self._scrub(exc, secrets)
                ) from None
            if not isinstance(bridge, WorldDiscoveryBridge):
                raise OrderOrchestratorConfigError(
                    "discovery_bridge_factory must return a WorldDiscoveryBridge."
                )
            return bridge, True

        try:
            bridge = create_world_discovery_bridge_for_order(
                order_id,
                store=self.store,
                registry=self.registry,
            )
            return bridge, True
        except DomainGatewayError as exc:
            raise OrderOrchestratorConfigError(self._scrub(exc, secrets)) from None

    def _build_release_manager(
        self,
        *,
        mcp_url: str,
        factory_token: str,
        secrets: Sequence[str],
    ) -> ReleaseManager:
        if self._release_manager is not None:
            return self._release_manager

        assert self._test_runner is not None
        assert self._deployer is not None
        if self._halden_client_factory is not None:
            halden_client = self._halden_client_factory(mcp_url, factory_token)
        else:
            halden_client = HaldenTrailClient(mcp_url, factory_token)

        if halden_client is None:
            raise OrderOrchestratorConfigError(
                "halden_client_factory returned None."
            )

        try:
            return ReleaseManager(
                self.store,
                test_runner=self._test_runner,
                deployer=self._deployer,
                halden_client=halden_client,
                repo_manager=self.repo_manager,
            )
        except Exception as exc:
            raise OrderOrchestratorConfigError(
                f"Failed to configure ReleaseManager: {self._scrub(exc, secrets)}"
            ) from None

    def _ensure_product_repo(
        self,
        order: Mapping[str, Any],
        product_id: str,
        secrets: Sequence[str],
    ) -> None:
        existing = self.repo_manager.get_product_repo(product_id)
        if existing is not None:
            try:
                self.repo_manager.validate_repo_path(existing["repo_path"])
            except RepoPathError as exc:
                raise OrderOrchestratorError(
                    self._scrub(exc, secrets)
                ) from None
            return

        if self._repo_path_resolver is None:
            raise OrderOrchestratorConfigError(
                f"No registered repository for product {product_id!r} and no repo_path_resolver configured."
            )

        candidate_path = self._repo_path_resolver(order)
        try:
            self.repo_manager.register_product_repo(product_id, candidate_path)
        except (RepoPathError, RepoConflictError) as exc:
            raise OrderOrchestratorError(self._scrub(exc, secrets)) from None

    def _mark_order_failed(
        self,
        *,
        order_id: str,
        product_id: str,
        phase: str,
        stage: str,
        note: str,
        secrets: Sequence[str],
        purge_credentials: bool = True,
    ) -> dict[str, Any]:
        safe_note = self._scrub(note, secrets)
        try:
            if self.store.get(order_id) is not None:
                self.store.update(
                    order_id,
                    state="failed" if purge_credentials else "queued",
                    stage=stage,
                    note=safe_note,
                )
        finally:
            if purge_credentials:
                self.registry.mark_failed(order_id, clear_all_secrets=True)

        logger.warning(
            "Order orchestration %s order_id=%s phase=%s stage=%s note=%s",
            "failed" if purge_credentials else "paused for retry",
            order_id,
            phase,
            stage,
            safe_note,
        )
        return {
            "order_id": order_id,
            "product_id": product_id,
            "status": "failed" if purge_credentials else "retryable",
            "phase": phase,
            "stage": stage,
            "note": safe_note,
        }

    async def _persist_discovered_catalogs(
        self,
        *,
        owned_bridge: WorldDiscoveryBridge | None,
        order_id: str,
        product_id: str,
        effective_virtual_now: str,
        only_cached: bool = False,
    ) -> None:
        if owned_bridge is None:
            return

        # Persist factory catalog separately without overwriting app catalog.
        factory_catalog = owned_bridge.factory_client.get_catalog()
        factory_tools: list[dict[str, Any]] | None = None
        if factory_catalog is not None:
            factory_tools = list(factory_catalog.values())
        elif not only_cached:
            factory_tools = await asyncio.to_thread(
                owned_bridge.discover_factory_tools
            )
        if factory_tools is not None:
            self.store.save_discovered_tool_catalog(
                order_id,
                factory_tools,
                product_id=product_id,
                role=owned_bridge.factory_client.role,
                captured_at_virtual=effective_virtual_now,
            )

        if owned_bridge.app_client is not None:
            app_catalog = owned_bridge.app_client.get_catalog()
            app_tools: list[dict[str, Any]] | None = None
            if app_catalog is not None:
                app_tools = list(app_catalog.values())
            elif not only_cached:
                app_tools = await asyncio.to_thread(
                    owned_bridge.discover_app_tools
                )
            if app_tools is not None:
                self.store.save_discovered_tool_catalog(
                    order_id,
                    app_tools,
                    product_id=product_id,
                    role=owned_bridge.app_client.role,
                    captured_at_virtual=effective_virtual_now,
                )

    async def process_order_async(
        self,
        order_id: str,
        *,
        virtual_now: str | None = None,
        model_gateway: Any = None,
    ) -> dict[str, Any]:
        """Run discovery, build, and release asynchronously for a queued order."""

        if not _is_non_empty_string(order_id) or _has_control_chars(order_id):
            raise OrderOrchestratorValidationError(
                "order_id must be a non-empty string without control characters."
            )

        secrets = self._collect_secrets(order_id, model_gateway)
        self._validate_dependencies_before_run()

        db_key = str(getattr(self.store, "db_path", ""))
        inflight_key = (db_key, order_id)
        with self._inflight_lock:
            if inflight_key in self._inflight_orders:
                raise OrderOrchestratorConflictError(
                    f"Order {order_id!r} is already being orchestrated."
                )
            self._inflight_orders.add(inflight_key)

        owned_bridge: WorldDiscoveryBridge | None = None
        owns_bridge = False

        try:
            order = self.store.get(order_id)
            if order is None:
                raise OrderOrchestratorValidationError(
                    f"Order {order_id!r} was not found."
                )

            product_id = order.get("product_id")
            if not _is_non_empty_string(product_id):
                raise OrderOrchestratorValidationError(
                    f"Order {order_id!r} is missing product_id."
                )

            effective_virtual_now = (
                virtual_now
                if _is_non_empty_string(virtual_now)
                else order.get("virtual_now")
            )
            if not _is_non_empty_string(effective_virtual_now):
                raise OrderOrchestratorValidationError(
                    "A non-empty virtual_now timestamp is required."
                )
            assert isinstance(effective_virtual_now, str)

            existing_attempts = self.store.list_release_records_by_order(order_id)
            for attempt in existing_attempts:
                status = attempt.get("status")
                if status == PUBLICATION_PENDING:
                    raise OrderOrchestratorConflictError(
                        f"Order {order_id!r} has a pending release attempt."
                    )
                if status == PUBLICATION_UNCERTAIN:
                    raise OrderOrchestratorConflictError(
                        f"Order {order_id!r} has an uncertain release attempt requiring reconciliation."
                    )

            order_state = order.get("state")
            if order_state == "live":
                published = [
                    a
                    for a in existing_attempts
                    if a.get("status") == PUBLICATION_PUBLISHED
                ]
                if published and published[-1].get("product_id") == product_id:
                    latest = published[-1]
                    return {
                        "order_id": order_id,
                        "product_id": product_id,
                        "status": "live",
                        "version": latest["version"],
                        "release": _detach_json(latest["release"]),
                        "idempotent": True,
                    }
                raise OrderOrchestratorConflictError(
                    f"Order {order_id!r} is already 'live' without a matching published release record."
                )

            if order_state == "failed":
                raise OrderOrchestratorConflictError(
                    f"Order {order_id!r} is already in terminal state 'failed'."
                )

            # Verify required world MCP URL & active factory token before mutating state.
            world = order.get("world")
            if not isinstance(world, Mapping) or not _is_non_empty_string(
                world.get("mcp_url")
            ):
                raise OrderOrchestratorConfigError(
                    f"Order {order_id!r} is missing world['mcp_url']."
                )
            mcp_url = str(world["mcp_url"])

            factory_token = self.registry.get_factory_token(order_id)
            if factory_token is None:
                raise OrderOrchestratorConfigError(
                    f"Active factory_token is unavailable for order {order_id!r}."
                )
            secrets = self._collect_secrets(
                order_id,
                model_gateway,
                {"factory_token": factory_token},
            )

            # Verify repository readiness before running discovery/model work when possible.
            existing_repo = self.repo_manager.get_product_repo(product_id)
            if existing_repo is None and self._repo_path_resolver is None:
                raise OrderOrchestratorConfigError(
                    f"No repository registered for product {product_id!r} and no repo_path_resolver configured."
                )

            # Build per-order discovery bridge & synthesizer if factory provided.
            if self._synthesizer_factory is not None:
                owned_bridge, owns_bridge = self._build_discovery_bridge(
                    order_id,
                    secrets,
                )
                synthesizer = self._synthesizer_factory(owned_bridge)
                if not isinstance(synthesizer, MoldSynthesizer):
                    raise OrderOrchestratorConfigError(
                        "synthesizer_factory must return a MoldSynthesizer."
                    )
            else:
                assert self._synthesizer is not None
                if self._discovery_bridge_factory is not None:
                    owned_bridge, owns_bridge = self._build_discovery_bridge(
                        order_id,
                        secrets,
                    )
                synthesizer = self._synthesizer

            # Prepare builder and release manager before executing irreversible discovery steps.
            active_builder = (
                self._builder
                if self._builder is not None
                else Builder(
                    self.store,
                    self._router,  # type: ignore[arg-type]
                    self.repo_manager,
                    stage_executor=self._stage_executor,
                )
            )
            active_release_manager = self._build_release_manager(
                mcp_url=mcp_url,
                factory_token=factory_token,
                secrets=secrets,
            )

            # 1. Discovery & Mold Synthesis (with single transient retry before giving up)
            self.store.update(order_id, state="building", stage="Discovery")
            synthesis_result: Any = None
            for synth_attempt in range(2):
                try:
                    synthesis_result = await asyncio.to_thread(
                        synthesizer.synthesize_for_order,
                        order_id,
                        virtual_now=effective_virtual_now,
                        model_gateway=model_gateway,
                    )
                    break
                except SynthesisConfigurationError as exc:
                    raise OrderOrchestratorConfigError(
                        self._scrub(exc, secrets)
                    ) from None
                except (SynthesisExecutionError, WorldDiscoveryBridgeError, ModelTransportError) as exc:
                    is_transient = _is_transient_orchestrator_error(exc)
                    if is_transient and synth_attempt == 0:
                        await asyncio.sleep(0.5)
                        continue
                    try:
                        await self._persist_discovered_catalogs(
                            owned_bridge=owned_bridge,
                            order_id=order_id,
                            product_id=product_id,
                            effective_virtual_now=effective_virtual_now,
                            only_cached=True,
                        )
                    except Exception:
                        pass
                    return self._mark_order_failed(
                        order_id=order_id,
                        product_id=product_id,
                        phase="discovery",
                        stage="Discovery",
                        note=f"Discovery synthesis failed: {exc}",
                        secrets=secrets,
                        purge_credentials=not is_transient,
                    )
                except Exception as exc:
                    is_transient = _is_transient_orchestrator_error(exc)
                    try:
                        await self._persist_discovered_catalogs(
                            owned_bridge=owned_bridge,
                            order_id=order_id,
                            product_id=product_id,
                            effective_virtual_now=effective_virtual_now,
                            only_cached=True,
                        )
                    except Exception:
                        pass
                    return self._mark_order_failed(
                        order_id=order_id,
                        product_id=product_id,
                        phase="discovery",
                        stage="Discovery",
                        note=f"Unexpected discovery error: {exc}",
                        secrets=secrets,
                        purge_credentials=not is_transient,
                    )

            # Persist both factory and app catalogs immediately after discovery, even if mold is incomplete.
            try:
                await self._persist_discovered_catalogs(
                    owned_bridge=owned_bridge,
                    order_id=order_id,
                    product_id=product_id,
                    effective_virtual_now=effective_virtual_now,
                    only_cached=False,
                )
            except Exception as exc:
                is_transient = _is_transient_orchestrator_error(exc)
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="discovery",
                    stage="Discovery",
                    note=f"Failed to persist discovered tool catalog: {exc}",
                    secrets=secrets,
                    purge_credentials=not is_transient,
                )

            if not isinstance(synthesis_result, Mapping):
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="discovery",
                    stage="Discovery",
                    note="MoldSynthesizer returned an invalid response.",
                    secrets=secrets,
                )

            if synthesis_result.get("status") != "ready_for_build":
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="discovery",
                    stage="Discovery",
                    note=(
                        "Discovery did not reach ready_for_build "
                        f"(status={synthesis_result.get('status')!r})."
                    ),
                    secrets=secrets,
                )

            # Close discovery bridge immediately once discovery phase completes.
            if owned_bridge is not None and owns_bridge:
                owned_bridge.close()
                owns_bridge = False

            # 2. Ensure Product Repository
            try:
                self._ensure_product_repo(order, product_id, secrets)
            except OrderOrchestratorConfigError:
                raise
            except OrderOrchestratorError as exc:
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="repository",
                    stage="Repository",
                    note=str(exc),
                    secrets=secrets,
                )

            # 3. Four-Stage Build Loop
            try:
                build_result = await asyncio.to_thread(
                    active_builder.run_build,
                    order_id,
                    effective_virtual_now,
                    model_gateway=model_gateway,
                )
            except BuilderNotConfiguredError as exc:
                raise OrderOrchestratorConfigError(
                    self._scrub(exc, secrets)
                ) from None
            except BuildPreflightError as exc:
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="build",
                    stage="Build",
                    note=f"Build preflight failed: {exc}",
                    secrets=secrets,
                )
            except Exception as exc:
                is_transient = _is_transient_orchestrator_error(exc)
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="build",
                    stage="Build",
                    note=f"Build execution error: {exc}",
                    secrets=secrets,
                    purge_credentials=not is_transient,
                )

            if not isinstance(build_result, Mapping) or build_result.get("status") != "evaluated":
                failed_stage = (
                    build_result.get("failed_stage", "Build")
                    if isinstance(build_result, Mapping)
                    else "Build"
                )
                fail_note = (
                    build_result.get("note", "Build did not complete evaluation.")
                    if isinstance(build_result, Mapping)
                    else "Builder returned an invalid result."
                )
                is_transient_build = bool(
                    isinstance(build_result, Mapping) and build_result.get("transient")
                )
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="build",
                    stage=str(failed_stage),
                    note=str(fail_note),
                    secrets=secrets,
                    purge_credentials=not is_transient_build,
                )

            # 4. Verification, Deployment & Factory Release
            try:
                release_result = await active_release_manager.publish_release(
                    order_id,
                    effective_virtual_now,
                )
            except ReleaseManagerNotConfiguredError as exc:
                raise OrderOrchestratorConfigError(
                    self._scrub(exc, secrets)
                ) from None
            except ReleaseStateConflictError as exc:
                raise OrderOrchestratorConflictError(
                    self._scrub(exc, secrets)
                ) from None
            except ReleasePreflightError as exc:
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="release",
                    stage="Release",
                    note=f"Release preflight failed: {exc}",
                    secrets=secrets,
                )
            except Exception as exc:
                is_transient = _is_transient_orchestrator_error(exc)
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="release",
                    stage="Release",
                    note=f"Release execution error: {exc}",
                    secrets=secrets,
                    purge_credentials=not is_transient,
                )

            if not isinstance(release_result, Mapping):
                return self._mark_order_failed(
                    order_id=order_id,
                    product_id=product_id,
                    phase="release",
                    stage="Release",
                    note="ReleaseManager returned an invalid response.",
                    secrets=secrets,
                )

            pub_status = release_result.get("status")
            if pub_status == PUBLICATION_PUBLISHED:
                latest_order = self.store.get(order_id)
                if latest_order is None or latest_order.get("state") != "live":
                    return self._mark_order_failed(
                        order_id=order_id,
                        product_id=product_id,
                        phase="release",
                        stage="Release",
                        note="ReleaseManager reported published but order did not reach state 'live'.",
                        secrets=secrets,
                    )

                self.registry.mark_completed(
                    order_id,
                    retain_live_secrets=self.retain_live_secrets_on_success,
                )
                return {
                    "order_id": order_id,
                    "product_id": product_id,
                    "status": "live",
                    "version": release_result["version"],
                    "release": _detach_json(release_result["release"]),
                    "discovery": _detach_json(synthesis_result),
                    "build": _detach_json(build_result),
                    "idempotent": False,
                }

            if pub_status == PUBLICATION_UNCERTAIN:
                safe_note = self._scrub(
                    release_result.get("note", "Release status uncertain."),
                    secrets,
                )
                return {
                    "order_id": order_id,
                    "product_id": product_id,
                    "status": "uncertain",
                    "attempt_id": release_result.get("attempt_id"),
                    "version": release_result.get("version"),
                    "note": safe_note,
                }

            # Terminal release failure
            self.registry.mark_failed(order_id, clear_all_secrets=True)
            safe_note = self._scrub(
                release_result.get("note", "Release publication failed."),
                secrets,
            )
            return {
                "order_id": order_id,
                "product_id": product_id,
                "status": "failed",
                "phase": str(release_result.get("phase", "release")),
                "note": safe_note,
            }
        finally:
            if owned_bridge is not None and owns_bridge:
                try:
                    owned_bridge.close()
                except Exception:
                    pass
            with self._inflight_lock:
                self._inflight_orders.discard(inflight_key)

    def process_order(
        self,
        order_id: str,
        *,
        virtual_now: str | None = None,
        model_gateway: Any = None,
    ) -> dict[str, Any]:
        """Synchronous entrypoint for calling OrderOrchestrator outside an active loop."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise OrderOrchestratorError(
                "OrderOrchestrator.process_order() cannot be called inside a running asyncio event loop; use await process_order_async()."
            )

        return asyncio.run(
            self.process_order_async(
                order_id,
                virtual_now=virtual_now,
                model_gateway=model_gateway,
            )
        )
