"""Contract-independent runtime readiness diagnostics and safe orchestration bootstrap."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from app import handlers as app_handlers
from app.config import (
    ENV_MODEL_API_KEY,
    PROJECT_ROOT,
    RuntimeConfig,
    load_runtime_config,
    redact_secret,
)
from app.order_store import OrderStore, orders as default_orders
from app.policies.model_router import ModelRouter, RoutingConfigError
from app.services.builder import (
    Builder,
    StageExecutor,
    unconfigured_stage_executor,
)
from app.services.delivery_channel import (
    DomainDefaultDeliveryKindHandler,
    DomainDeliveryKindHandler,
    DomainToolGatewayDeliveryDispatcher,
    build_domain_delivery_dispatcher,
)
from app.services.model_client import (
    HttpClientFactory,
    ModelClient,
    ModelConfigError,
    ProviderRegistration,
)
from app.services.model_providers import (
    has_complete_cost_estimation_config,
)
from app.services.mold_synthesizer import (
    CostEstimator,
    MoldSynthesizer,
    SynthesisConfigurationError,
    services_provider_for_bridge,
)
from app.services.order_orchestrator import (
    DiscoveryBridgeFactory,
    HaldenClientFactory,
    OrderOrchestrator,
    OrderOrchestratorConfigError,
    RepoPathResolver,
)
from app.services.release_manager import (
    Deployer,
    TestRunner,
    unconfigured_deployer,
    unconfigured_test_runner,
)
from app.services.repo_manager import RepoPathError, RepositoryManager
from app.services.runtime_state import (
    BudgetTracker,
    OrderRuntimeRegistry,
    runtime_state,
)
from app.services.stage_executor import ModelStageExecutor, StageConfigurationError
from app.services.test_runner import SubprocessTestRunner, TestRunnerConfigError
from app.services.world_discovery import WorldDiscoveryBridge

DEFAULT_PRODUCT_REPOS_DIRNAME = "product_repos"
DEFAULT_SUBPROCESS_TEST_TIMEOUT_S = 60.0

CostCalculator = Callable[[str, str, int, int], float | None]


class RuntimeBootstrapError(RuntimeError):
    """Base error for runtime bootstrap assembly failures."""


class RuntimeBootstrapConfigError(RuntimeBootstrapError, ValueError):
    """Raised when required bootstrap configuration or adapters are missing/invalid."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _validate_product_id_segment(product_id: Any) -> str:
    if not _is_non_empty_string(product_id) or _has_control_chars(product_id):
        raise RepoPathError("product_id must be a non-empty safe identifier.")
    if product_id != product_id.strip():
        raise RepoPathError(
            "product_id must not contain leading or trailing whitespace."
        )
    if "/" in product_id or "\\" in product_id or product_id in {".", ".."}:
        raise RepoPathError(
            f"product_id {product_id!r} must not contain path separators or traversal."
        )
    if ".." in product_id:
        raise RepoPathError(
            f"product_id {product_id!r} must not contain traversal sequences."
        )
    win_pure = PureWindowsPath(product_id)
    posix_pure = PurePosixPath(product_id)
    if win_pure.is_absolute() or posix_pure.is_absolute() or bool(win_pure.drive):
        raise RepoPathError(
            f"product_id {product_id!r} must not be an absolute or drive-prefixed path."
        )
    return product_id


def _collect_bootstrap_secrets(
    config: RuntimeConfig | None,
    providers: Mapping[str, ProviderRegistration] | None,
    deployer: Any,
    test_runner: Any,
) -> tuple[str, ...]:
    secrets: list[str] = []
    if config is not None and config.model_api_key:
        secrets.append(config.model_api_key)
    env_key = os.environ.get(ENV_MODEL_API_KEY)
    if isinstance(env_key, str) and env_key.strip():
        secrets.append(env_key)
    if isinstance(providers, Mapping):
        for reg in providers.values():
            if isinstance(reg, ProviderRegistration) and reg.api_key:
                secrets.append(reg.api_key)
    for obj in (deployer, test_runner):
        if obj is None:
            continue
        for attr in ("api_key", "_api_key", "token", "secret", "_relay_key"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val.strip():
                secrets.append(val)
    return tuple(dict.fromkeys(s for s in secrets if s))


@dataclass(frozen=True)
class RuntimeReadiness:
    """Secret-safe readiness snapshot for runtime orchestration and delivery."""

    ready: bool
    missing_components: tuple[str, ...]
    optional_warnings: tuple[str, ...]
    repos_root: str | None
    config_summary: dict[str, Any]

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, secret-redacted diagnostic summary."""

        return {
            "ready": self.ready,
            "missing_components": list(self.missing_components),
            "optional_warnings": list(self.optional_warnings),
            "repos_root": self.repos_root,
            "config": dict(self.config_summary),
        }

    def __repr__(self) -> str:
        return (
            "RuntimeReadiness("
            f"ready={self.ready!r}, "
            f"missing_components={self.missing_components!r}, "
            f"repos_root={self.repos_root!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


def build_runtime_repository_manager(
    config: RuntimeConfig,
    *,
    store: OrderStore | None = None,
    harness_root: Path | str | None = None,
) -> tuple[RepositoryManager, RepoPathResolver]:
    """Create a RepositoryManager rooted strictly under `config.workdir` without overlap."""

    if not isinstance(config, RuntimeConfig):
        raise RuntimeBootstrapConfigError("config must be a RuntimeConfig instance.")

    active_store = store if store is not None else default_orders
    if not isinstance(active_store, OrderStore):
        raise RuntimeBootstrapConfigError("store must be an OrderStore instance.")

    resolved_harness = (
        Path(harness_root).resolve(strict=False)
        if harness_root is not None
        else PROJECT_ROOT
    )
    repos_root = (
        Path(config.workdir).resolve(strict=False) / DEFAULT_PRODUCT_REPOS_DIRNAME
    )

    try:
        repo_manager = RepositoryManager(
            store=active_store,
            repos_root=repos_root,
            harness_root=resolved_harness,
        )
        # Validate a probe path to catch workdir/harness_root overlap before any order runs.
        repo_manager.validate_repo_path("__readiness_probe__")
    except RepoPathError as exc:
        raise RuntimeBootstrapConfigError(
            config.scrub_secrets(str(exc))
        ) from exc

    def resolve_repo_path(order: Mapping[str, Any]) -> Path:
        if not isinstance(order, Mapping):
            raise RepoPathError("order must be a mapping.")
        product_id = _validate_product_id_segment(order.get("product_id"))
        return repo_manager.validate_repo_path(repos_root / product_id)

    return repo_manager, resolve_repo_path


def build_runtime_budget_tracker(config: RuntimeConfig) -> BudgetTracker:
    """Construct process-wide BudgetTracker honoring `config.budget_usd`."""

    if not isinstance(config, RuntimeConfig):
        raise RuntimeBootstrapConfigError("config must be a RuntimeConfig instance.")
    return BudgetTracker.from_config(config)


def build_runtime_delivery_dispatcher(
    *,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    handlers: Mapping[str, DomainDeliveryKindHandler] | None = None,
    default_handler: DomainDefaultDeliveryKindHandler | None = None,
    session_factory: Any = None,
    http_client_factory: Any = None,
    require_discovered_catalog: bool = True,
) -> DomainToolGatewayDeliveryDispatcher:
    """Construct the fail-closed DomainToolGateway-backed delivery dispatcher scaffold."""

    active_store = store if store is not None else default_orders
    if not isinstance(active_store, OrderStore):
        raise RuntimeBootstrapConfigError("store must be an OrderStore instance.")
    active_registry = registry if registry is not None else runtime_state
    if not isinstance(active_registry, OrderRuntimeRegistry):
        raise RuntimeBootstrapConfigError(
            "registry must be an OrderRuntimeRegistry instance."
        )
    return build_domain_delivery_dispatcher(
        store=active_store,
        registry=active_registry,
        handlers=handlers,
        default_handler=default_handler,
        session_factory=session_factory,
        http_client_factory=http_client_factory,
        require_discovered_catalog=require_discovered_catalog,
    )


def inspect_runtime_readiness(
    config: RuntimeConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = False,
    store: OrderStore | None = None,
    harness_root: Path | str | None = None,
    providers: Mapping[str, ProviderRegistration] | None = None,
    routing_config: Mapping[str, Any] | None = None,
    harness_to_provider: Mapping[str, str] | None = None,
    stage_executor: StageExecutor | None = None,
    deployer: Deployer | None = None,
    test_runner: TestRunner | None = None,
    cost_estimator: CostEstimator | None = None,
    require_cost_estimator_for_budget: bool = False,
    delivery_dispatcher: Any = None,
    webhook_extractor: Any = None,
) -> RuntimeReadiness:
    """Inspect whether runtime orchestration dependencies are present without leaking secrets."""

    active_config = (
        config
        if config is not None
        else load_runtime_config(env=env, load_dotenv_file=load_dotenv_file)
    )
    if not isinstance(active_config, RuntimeConfig):
        raise RuntimeBootstrapConfigError("config must be a RuntimeConfig instance.")

    missing: list[str] = []
    warnings: list[str] = []

    repos_root_str: str | None = None
    try:
        repo_mgr, _ = build_runtime_repository_manager(
            active_config,
            store=store,
            harness_root=harness_root,
        )
        repos_root_str = str(repo_mgr.repos_root)
    except RuntimeBootstrapConfigError:
        missing.append("valid_workdir_isolation")

    if not providers:
        missing.append("model_providers")
    if routing_config is None:
        missing.append("routing_config")

    if stage_executor is None:
        if not harness_to_provider:
            missing.append("harness_to_provider")
        if not providers and not active_config.is_model_configured:
            warnings.append(
                "SIMHOURS_MODEL_OPENAI_BASE_URL and SIMHOURS_MODEL_ANTHROPIC_BASE_URL are unset."
            )
    elif stage_executor is unconfigured_stage_executor:
        missing.append("stage_executor")

    if deployer is None or deployer is unconfigured_deployer:
        missing.append("deployer")

    if test_runner is unconfigured_test_runner:
        missing.append("test_runner")

    if (
        require_cost_estimator_for_budget
        and active_config.budget_usd is not None
        and cost_estimator is None
        and not has_complete_cost_estimation_config(active_config)
    ):
        missing.append("model_cost_estimation_config")

    active_delivery = (
        delivery_dispatcher
        if delivery_dispatcher is not None
        else app_handlers.delivery_dispatcher
    )
    if active_delivery is None:
        warnings.append("delivery_dispatcher is unconfigured (deliver calls will reject).")
    elif (
        isinstance(active_delivery, DomainToolGatewayDeliveryDispatcher)
        and not active_delivery.has_handlers
    ):
        warnings.append(
            "delivery_dispatcher has no registered handlers or default handler (deliver calls will reject)."
        )
    if webhook_extractor is None:
        warnings.append("Relay webhook_extractor is unconfigured (Relay webhook items fail closed).")

    return RuntimeReadiness(
        ready=not missing,
        missing_components=tuple(missing),
        optional_warnings=tuple(warnings),
        repos_root=repos_root_str,
        config_summary=active_config.to_safe_dict(),
    )


def _resolve_synthesis_target(
    *,
    synthesis_provider: str | None,
    synthesis_model: str | None,
    providers: Mapping[str, ProviderRegistration],
    router: ModelRouter | None,
    harness_to_provider: Mapping[str, str] | None,
) -> tuple[str, str]:
    if synthesis_provider is not None or synthesis_model is not None:
        if not _is_non_empty_string(synthesis_provider) or _has_control_chars(
            str(synthesis_provider)
        ):
            raise RuntimeBootstrapConfigError(
                "synthesis_provider must be a non-empty string."
            )
        if not _is_non_empty_string(synthesis_model) or _has_control_chars(
            str(synthesis_model)
        ):
            raise RuntimeBootstrapConfigError(
                "synthesis_model must be a non-empty string."
            )
        if synthesis_provider not in providers:
            raise RuntimeBootstrapConfigError(
                f"synthesis_provider {synthesis_provider!r} is not present in providers."
            )
        assert synthesis_provider is not None and synthesis_model is not None
        return synthesis_provider, synthesis_model

    if router is None or not harness_to_provider:
        raise RuntimeBootstrapConfigError(
            "Explicit synthesis_provider and synthesis_model are required when router/harness_to_provider are absent."
        )

    try:
        route = router.route_stage("analyse")
    except Exception as exc:
        raise RuntimeBootstrapConfigError(
            f"Cannot resolve synthesis model from routing_config ('analyse'): {exc}"
        ) from exc

    mapped_provider = harness_to_provider.get(route["harness"])
    if not _is_non_empty_string(mapped_provider):
        raise RuntimeBootstrapConfigError(
            f"No provider mapping in harness_to_provider for harness {route['harness']!r}."
        )
    if mapped_provider not in providers:
        raise RuntimeBootstrapConfigError(
            f"Mapped synthesis provider {mapped_provider!r} is not registered in providers."
        )
    assert mapped_provider is not None
    return mapped_provider, route["model"]


def build_runtime_orchestrator(
    *,
    config: RuntimeConfig | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = False,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    harness_root: Path | str | None = None,
    providers: Mapping[str, ProviderRegistration] | None = None,
    routing_config: Mapping[str, Any] | None = None,
    harness_to_provider: Mapping[str, str] | None = None,
    stage_executor: StageExecutor | None = None,
    deployer: Deployer | None = None,
    test_runner: TestRunner | None = None,
    test_command: Sequence[str] | None = None,
    test_timeout_s: float = DEFAULT_SUBPROCESS_TEST_TIMEOUT_S,
    budget_tracker: BudgetTracker | None = None,
    cost_calculator: CostCalculator | None = None,
    cost_estimator: CostEstimator | None = None,
    http_client_factory: HttpClientFactory | None = None,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
    discovery_bridge_factory: DiscoveryBridgeFactory | None = None,
    halden_client_factory: HaldenClientFactory | None = None,
    retain_live_secrets_on_success: bool = True,
) -> OrderOrchestrator:
    """Assemble an OrderOrchestrator from explicit validated runtime dependencies."""

    active_config = (
        config
        if config is not None
        else load_runtime_config(env=env, load_dotenv_file=load_dotenv_file)
    )
    if not isinstance(active_config, RuntimeConfig):
        raise RuntimeBootstrapConfigError("config must be a RuntimeConfig instance.")

    secrets = _collect_bootstrap_secrets(
        active_config,
        providers,
        deployer,
        test_runner,
    )

    try:
        active_store = store if store is not None else default_orders
        if not isinstance(active_store, OrderStore):
            raise RuntimeBootstrapConfigError("store must be an OrderStore instance.")

        active_registry = registry if registry is not None else runtime_state
        if not isinstance(active_registry, OrderRuntimeRegistry):
            raise RuntimeBootstrapConfigError(
                "registry must be an OrderRuntimeRegistry instance."
            )

        if providers is None or not isinstance(providers, Mapping) or not providers:
            raise RuntimeBootstrapConfigError(
                "Explicit non-empty providers mapping is required to assemble OrderOrchestrator."
            )

        if deployer is None or deployer is unconfigured_deployer or not callable(deployer):
            raise RuntimeBootstrapConfigError(
                "Explicit configured deployer callable is required to assemble OrderOrchestrator."
            )

        if routing_config is None:
            raise RuntimeBootstrapConfigError(
                "Explicit routing_config mapping is required to assemble OrderOrchestrator."
            )
        active_router = ModelRouter(routing_config)

        repo_manager, repo_path_resolver = build_runtime_repository_manager(
            active_config,
            store=active_store,
            harness_root=harness_root,
        )

        active_budget = (
            budget_tracker
            if budget_tracker is not None
            else build_runtime_budget_tracker(active_config)
        )

        shared_model_client = ModelClient.from_runtime_config(
            active_config,
            providers=providers,
            budget_tracker=active_budget,
            cost_calculator=cost_calculator,
            http_client_factory=http_client_factory,
            require_actual_cost=True,
            max_transient_retries=2,
        )

        require_build_files = test_runner is None
        if stage_executor is None:
            if not harness_to_provider:
                raise RuntimeBootstrapConfigError(
                    "Explicit harness_to_provider mapping is required when stage_executor is not provided."
                )
            active_stage_executor: StageExecutor = ModelStageExecutor(
                harness_to_provider=harness_to_provider,
                base_client=shared_model_client,
                providers=providers,
                runtime_config=active_config,
                budget_tracker=active_budget,
                cost_calculator=cost_calculator,
                http_client_factory=http_client_factory,
                cost_estimator=cost_estimator,
                require_files_for_stages=(
                    ("implement",) if require_build_files else ()
                ),
            )
        elif stage_executor is unconfigured_stage_executor or not callable(
            stage_executor
        ):
            raise RuntimeBootstrapConfigError(
                "stage_executor must be a configured callable StageExecutor."
            )
        else:
            active_stage_executor = stage_executor

        synth_provider, synth_model = _resolve_synthesis_target(
            synthesis_provider=synthesis_provider,
            synthesis_model=synthesis_model,
            providers=providers,
            router=active_router,
            harness_to_provider=harness_to_provider,
        )

        def build_synthesizer(bridge: WorldDiscoveryBridge) -> MoldSynthesizer:
            return MoldSynthesizer(
                store=active_store,
                view_dispatcher=bridge.view,
                ask_person_dispatcher=bridge.ask_person,
                services_provider=services_provider_for_bridge(bridge),
                provider=synth_provider,
                model=synth_model,
                base_client=shared_model_client,
                providers=providers,
                runtime_config=active_config,
                budget_tracker=active_budget,
                cost_calculator=cost_calculator,
                http_client_factory=http_client_factory,
                cost_estimator=cost_estimator,
            )

        active_builder = Builder(
            store=active_store,
            router=active_router,
            repo_manager=repo_manager,
            stage_executor=active_stage_executor,
            initialize_workspace=True,
            auto_commit=True,
            require_non_empty_files=require_build_files,
        )

        if test_runner is unconfigured_test_runner:
            raise RuntimeBootstrapConfigError(
                "test_runner cannot be unconfigured_test_runner."
            )
        if test_runner is not None:
            if not callable(test_runner):
                raise RuntimeBootstrapConfigError("test_runner must be callable.")
            active_test_runner: TestRunner = test_runner
        else:
            cmd = (
                tuple(test_command)
                if test_command is not None
                else (sys.executable, "-m", "pytest", "-q")
            )
            active_test_runner = SubprocessTestRunner(
                cmd,
                timeout_s=test_timeout_s,
                repo_manager=repo_manager,
                extra_secrets=secrets,
            )

        return OrderOrchestrator(
            store=active_store,
            registry=active_registry,
            repo_manager=repo_manager,
            router=active_router,
            stage_executor=active_stage_executor,
            synthesizer_factory=build_synthesizer,
            builder=active_builder,
            test_runner=active_test_runner,
            deployer=deployer,
            discovery_bridge_factory=discovery_bridge_factory,
            halden_client_factory=halden_client_factory,
            repo_path_resolver=repo_path_resolver,
            retain_live_secrets_on_success=retain_live_secrets_on_success,
        )
    except (
        RuntimeBootstrapConfigError,
        RoutingConfigError,
        ModelConfigError,
        StageConfigurationError,
        SynthesisConfigurationError,
        TestRunnerConfigError,
        OrderOrchestratorConfigError,
        RepoPathError,
    ) as exc:
        raise RuntimeBootstrapConfigError(redact_secret(str(exc), secrets)) from None


def try_build_runtime_orchestrator(
    *,
    config: RuntimeConfig | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = False,
    store: OrderStore | None = None,
    registry: OrderRuntimeRegistry | None = None,
    harness_root: Path | str | None = None,
    providers: Mapping[str, ProviderRegistration] | None = None,
    routing_config: Mapping[str, Any] | None = None,
    harness_to_provider: Mapping[str, str] | None = None,
    stage_executor: StageExecutor | None = None,
    deployer: Deployer | None = None,
    test_runner: TestRunner | None = None,
    test_command: Sequence[str] | None = None,
    test_timeout_s: float = DEFAULT_SUBPROCESS_TEST_TIMEOUT_S,
    budget_tracker: BudgetTracker | None = None,
    cost_calculator: CostCalculator | None = None,
    cost_estimator: CostEstimator | None = None,
    http_client_factory: HttpClientFactory | None = None,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
    discovery_bridge_factory: DiscoveryBridgeFactory | None = None,
    halden_client_factory: HaldenClientFactory | None = None,
    retain_live_secrets_on_success: bool = True,
    delivery_dispatcher: Any = None,
    webhook_extractor: Any = None,
    require_cost_estimator_for_budget: bool = False,
) -> tuple[OrderOrchestrator | None, RuntimeReadiness]:
    """Validate config & readiness, returning `(orchestrator, readiness)` safely.

    Returns `(None, readiness)` only when optional live/runtime adapters are simply
    unconfigured. Invalid configuration, workdir/harness overlap, or invalid explicit
    adapters fail closed immediately.
    """

    active_config = (
        config
        if config is not None
        else load_runtime_config(env=env, load_dotenv_file=load_dotenv_file)
    )

    # Validate repository isolation even when adapters are absent (fails closed on bad workdir).
    build_runtime_repository_manager(
        active_config,
        store=store,
        harness_root=harness_root,
    )

    readiness = inspect_runtime_readiness(
        config=active_config,
        store=store,
        harness_root=harness_root,
        providers=providers,
        routing_config=routing_config,
        harness_to_provider=harness_to_provider,
        stage_executor=stage_executor,
        deployer=deployer,
        test_runner=test_runner,
        cost_estimator=cost_estimator,
        require_cost_estimator_for_budget=require_cost_estimator_for_budget,
        delivery_dispatcher=delivery_dispatcher,
        webhook_extractor=webhook_extractor,
    )

    if not readiness.ready:
        # Reject explicitly invalid partial/sentinel adapters rather than masking config mistakes.
        if deployer is unconfigured_deployer:
            raise RuntimeBootstrapConfigError(
                "deployer cannot be unconfigured_deployer."
            )
        if test_runner is unconfigured_test_runner:
            raise RuntimeBootstrapConfigError(
                "test_runner cannot be unconfigured_test_runner."
            )
        if stage_executor is unconfigured_stage_executor:
            raise RuntimeBootstrapConfigError(
                "stage_executor cannot be unconfigured_stage_executor."
            )
        if routing_config is not None:
            ModelRouter(routing_config)
        return None, readiness

    orchestrator = build_runtime_orchestrator(
        config=active_config,
        store=store,
        registry=registry,
        harness_root=harness_root,
        providers=providers,
        routing_config=routing_config,
        harness_to_provider=harness_to_provider,
        stage_executor=stage_executor,
        deployer=deployer,
        test_runner=test_runner,
        test_command=test_command,
        test_timeout_s=test_timeout_s,
        budget_tracker=budget_tracker,
        cost_calculator=cost_calculator,
        cost_estimator=cost_estimator,
        http_client_factory=http_client_factory,
        synthesis_provider=synthesis_provider,
        synthesis_model=synthesis_model,
        discovery_bridge_factory=discovery_bridge_factory,
        halden_client_factory=halden_client_factory,
        retain_live_secrets_on_success=retain_live_secrets_on_success,
    )
    return orchestrator, readiness
