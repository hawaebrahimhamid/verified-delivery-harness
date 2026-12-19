"""Minimal ASGI HTTP entrypoint exposing the inbound webhook endpoint."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app import handlers as app_handlers
from app.config import (
    ENV_MODEL_API_KEY,
    RuntimeConfig,
    RuntimeConfigError,
    load_runtime_config,
    redact_secret,
)
from app.order_store import (
    OrderStore,
    configure_default_order_store,
    orders,
)
from app.policies.webhook import WebhookSignatureError, WebhookValidationError
from app.relay import (
    RelayAuthError,
    RelayConfigError,
    build_relay_worker,
    scrub_relay_secrets,
)
from app.services.local_deployer import LocalDeployer, LocalDeployerError
from app.services.model_client import ModelClient
from app.services.model_delivery import ModelDomainDeliveryHandler
from app.services.model_providers import (
    DEFAULT_PINNED_PROVIDER_NAME,
    build_runtime_providers,
    build_single_model_routing_config,
    build_single_provider_mapping,
    has_complete_cost_estimation_config,
    make_conservative_cost_estimator,
    make_token_rate_cost_calculator,
)
from app.services.order_orchestrator import (
    OrderOrchestrator,
    OrderOrchestratorConfigError,
)
from app.services.runtime_bootstrap import (
    RuntimeBootstrapConfigError,
    build_runtime_budget_tracker,
    build_runtime_delivery_dispatcher,
    build_runtime_repository_manager,
    try_build_runtime_orchestrator,
)
from app.services.runtime_state import OrderRuntimeRegistry, runtime_state
from app.services.runtime_supervisor import RuntimeSupervisor, RuntimeSupervisorConfigError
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


def create_app(
    *,
    store: OrderStore | None = None,
    secret_resolver: WebhookSecretResolver | None = None,
    webhook_service: WebhookService | None = None,
    post_verify_callback: WebhookPostVerifyCallback | None = None,
    require_post_verify_callback: bool = False,
    now_epoch_provider: Callable[[], float] | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = False,
) -> Starlette:
    """Create the minimal Starlette application for inbound Factory webhooks."""

    if store is None and webhook_service is None and (load_dotenv_file or env is not None):
        configure_default_order_store(env=env, load_dotenv_file=load_dotenv_file)

    active_store = store if store is not None else orders
    active_resolver = (
        secret_resolver
        if secret_resolver is not None
        else runtime_state.make_secret_resolver()
    )
    active_service = (
        webhook_service
        if webhook_service is not None
        else WebhookService(
            active_store,
            secret_resolver=active_resolver,
            post_verify_callback=post_verify_callback,
            require_post_verify_callback=require_post_verify_callback,
        )
    )
    clock = now_epoch_provider if now_epoch_provider is not None else time.time

    async def receive_webhook(request: Request) -> JSONResponse:
        raw_body = await request.body()
        headers = dict(request.headers)
        order_id = request.path_params["order_id"]

        try:
            result = await active_service.handle_webhook(
                raw_body=raw_body,
                headers=headers,
                now_epoch=float(clock()),
                order_id=order_id,
            )
        except WebhookNotConfiguredError:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Webhook service is not configured.",
                },
                status_code=503,
            )
        except (WebhookCredentialError, WebhookSignatureError):
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Webhook authentication failed.",
                },
                status_code=401,
            )
        except UnsupportedWebhookEventError:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Unsupported webhook event type.",
                },
                status_code=400,
            )
        except WebhookValidationError:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Invalid webhook request.",
                },
                status_code=400,
            )
        except WebhookConflictError:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Webhook ID conflict.",
                },
                status_code=409,
            )
        except WebhookStorageError:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Failed to persist webhook event.",
                },
                status_code=500,
            )
        except Exception:
            return JSONResponse(
                {
                    "accepted": False,
                    "error": "Internal webhook processing error.",
                },
                status_code=500,
            )

        return JSONResponse(result, status_code=200)

    routes = [
        Route("/webhooks/{order_id}", receive_webhook, methods=["POST"]),
    ]

    lifespan = None
    if (
        store is None
        and webhook_service is None
        and env is None
        and not load_dotenv_file
    ):
        @asynccontextmanager
        async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
            configure_default_order_store(load_dotenv_file=True)
            yield

        lifespan = _lifespan

    return Starlette(routes=routes, lifespan=lifespan)


app: Any = create_app()


class RelayPollerLockError(RuntimeError):
    """Raised when another Relay worker is already polling the same Relay URL."""


_POLLER_LOCK_GUARD = threading.Lock()
_ACTIVE_POLLER_LOCKS: set[str] = set()


@contextmanager
def _acquire_relay_poller_lock(
    relay_url: str,
    *,
    lock_dir: Path | str | None = None,
) -> AsyncIterator[Path] | Any:
    """Acquire a non-blocking single-poller lock for `relay_url`."""

    target_dir = (
        Path(lock_dir)
        if lock_dir is not None
        else Path(tempfile.gettempdir()) / "verified-delivery-harness"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(relay_url.encode("utf-8")).hexdigest()[:16]
    lock_path = target_dir / f"relay-poller-{digest}.lock"
    inproc_key = str(lock_path.resolve(strict=False))

    with _POLLER_LOCK_GUARD:
        if inproc_key in _ACTIVE_POLLER_LOCKS:
            raise RelayPollerLockError(
                f"Another Relay worker is already polling {relay_url}."
            )
        _ACTIVE_POLLER_LOCKS.add(inproc_key)

    fd: int | None = None
    locked_os = False
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"1")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked_os = True
        except OSError as exc:
            raise RelayPollerLockError(
                f"Another Relay worker is already polling {relay_url}."
            ) from exc

        yield lock_path
    finally:
        try:
            if fd is not None and locked_os:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            with _POLLER_LOCK_GUARD:
                _ACTIVE_POLLER_LOCKS.discard(inproc_key)


def _collect_main_secrets(
    env: Mapping[str, str] | None,
    runtime_config: RuntimeConfig | None,
    providers: Mapping[str, Any] | None,
    worker: Any = None,
) -> tuple[str, ...]:
    secrets: list[str] = []
    if runtime_config is not None and runtime_config.model_api_key:
        secrets.append(runtime_config.model_api_key)
    for source in (env, os.environ):
        if isinstance(source, Mapping):
            for key in (
                ENV_MODEL_API_KEY,
                "SIMHOURS_RELAY_KEY",
            ):
                val = source.get(key)
                if isinstance(val, str) and val.strip():
                    secrets.append(val)
    if isinstance(providers, Mapping):
        for reg in providers.values():
            api_key = getattr(reg, "api_key", None)
            if isinstance(api_key, str) and api_key.strip():
                secrets.append(api_key)
    if worker is not None:
        secrets_fn = getattr(worker, "_secrets", None)
        if callable(secrets_fn):
            secrets.extend(secrets_fn())
    return tuple(dict.fromkeys(s for s in secrets if s))


def main(
    *,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = True,
    store: OrderStore | None = None,
    secret_resolver: WebhookSecretResolver | None = None,
    webhook_service: WebhookService | None = None,
    call_extractor: Any = None,
    webhook_extractor: Any = None,
    health_handler: Any = None,
    probe_handler: Any = None,
    now_epoch_provider: Callable[[], float] | None = None,
    max_iterations: int | None = None,
    session_factory: Any = None,
    orchestrator: OrderOrchestrator | None = None,
    stop_event: asyncio.Event | None = None,
    max_concurrent_orders: int = 2,
    poll_interval_s: float = 0.5,
    drain_timeout_s: float = 10.0,
    require_orchestrator: bool = False,
    relay_only: bool = False,
    runtime_config: RuntimeConfig | None = None,
    registry: OrderRuntimeRegistry | None = None,
    harness_root: Path | str | None = None,
    providers: Mapping[str, Any] | None = None,
    routing_config: Mapping[str, Any] | None = None,
    harness_to_provider: Mapping[str, str] | None = None,
    stage_executor: Any = None,
    deployer: Any = None,
    test_runner: Any = None,
    test_command: Sequence[str] | None = None,
    test_timeout_s: float = 60.0,
    cost_calculator: Any = None,
    cost_estimator: Any = None,
    http_client_factory: Any = None,
    synthesis_provider: str | None = None,
    synthesis_model: str | None = None,
    discovery_bridge_factory: Any = None,
    halden_client_factory: Any = None,
    delivery_dispatcher: Any = None,
    post_verify_callback: WebhookPostVerifyCallback | None = None,
    require_post_verify_callback: bool = False,
    poller_lock_dir: Path | str | None = None,
) -> int:
    """Run the Sim Hours Relay polling worker (and optional RuntimeSupervisor)."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main_logger = logging.getLogger(__name__)
    active_config: RuntimeConfig | None = runtime_config
    worker: Any = None

    try:
        if not isinstance(relay_only, bool):
            raise ValueError("relay_only must be a boolean.")
        if relay_only and require_orchestrator:
            raise RuntimeBootstrapConfigError(
                "relay_only=True conflicts with require_orchestrator=True."
            )
        if relay_only and orchestrator is not None:
            raise RuntimeBootstrapConfigError(
                "relay_only=True conflicts with an explicit orchestrator."
            )

        if store is None:
            active_store = configure_default_order_store(
                env=env,
                load_dotenv_file=load_dotenv_file,
            )
        else:
            active_store = store

        if active_config is None:
            active_config = load_runtime_config(
                env=env,
                load_dotenv_file=(load_dotenv_file and store is not None and env is None),
            )
        elif not isinstance(active_config, RuntimeConfig):
            raise RuntimeConfigError("runtime_config must be a RuntimeConfig instance.")

        worker = build_relay_worker(
            env,
            load_dotenv_file=load_dotenv_file,
            store=active_store,
            secret_resolver=secret_resolver,
            webhook_service=webhook_service,
            post_verify_callback=post_verify_callback,
            require_post_verify_callback=require_post_verify_callback,
            call_extractor=call_extractor,
            webhook_extractor=webhook_extractor,
            health_handler=health_handler,
            probe_handler=probe_handler,
            now_epoch_provider=now_epoch_provider,
            session_factory=session_factory,
        )

        active_registry = registry if registry is not None else runtime_state
        explicit_delivery = (
            delivery_dispatcher
            if delivery_dispatcher is not None
            else app_handlers.delivery_dispatcher
        )
        active_delivery = (
            explicit_delivery
            if explicit_delivery is not None
            else build_runtime_delivery_dispatcher(
                store=active_store,
                registry=active_registry,
            )
        )

        active_orchestrator: OrderOrchestrator | None = orchestrator
        if relay_only:
            active_orchestrator = None
            main_logger.info(
                "Relay-only mode enabled; skipping OrderOrchestrator, RuntimeSupervisor, Builder, and ModelClient initialization."
            )
        elif active_orchestrator is not None:
            if not isinstance(active_orchestrator, OrderOrchestrator):
                raise OrderOrchestratorConfigError(
                    "orchestrator must be an OrderOrchestrator instance."
                )
            if active_orchestrator.store is not active_store:
                raise OrderOrchestratorConfigError(
                    "orchestrator.store must match the active OrderStore."
                )
            active_orchestrator._validate_dependencies_before_run()
        else:
            active_providers = providers
            if active_providers is None and (
                active_config.model_openai_base_url is not None
                or active_config.model_anthropic_base_url is not None
            ):
                active_providers = build_runtime_providers(active_config) or None

            active_routing_config = routing_config
            active_harness_to_provider = harness_to_provider
            if active_config.model_id is not None:
                if active_routing_config is None:
                    active_routing_config = build_single_model_routing_config(
                        active_config.model_id
                    )
                if active_harness_to_provider is None:
                    active_harness_to_provider = build_single_provider_mapping(
                        provider=DEFAULT_PINNED_PROVIDER_NAME
                    )

            active_cost_estimator = cost_estimator
            if (
                active_cost_estimator is None
                and has_complete_cost_estimation_config(active_config)
            ):
                assert active_config.model_input_usd_per_1m is not None
                assert active_config.model_output_usd_per_1m is not None
                assert active_config.model_max_output_tokens is not None
                active_cost_estimator = make_conservative_cost_estimator(
                    input_usd_per_1m=active_config.model_input_usd_per_1m,
                    output_usd_per_1m=active_config.model_output_usd_per_1m,
                    max_output_tokens=active_config.model_max_output_tokens,
                )

            active_cost_calculator = cost_calculator
            if (
                active_cost_calculator is None
                and active_config.model_id is not None
                and active_config.model_input_usd_per_1m is not None
                and active_config.model_output_usd_per_1m is not None
            ):
                active_cost_calculator = make_token_rate_cost_calculator(
                    {
                        f"{DEFAULT_PINNED_PROVIDER_NAME}:{active_config.model_id}": {
                            "input_per_1m_usd": active_config.model_input_usd_per_1m,
                            "output_per_1m_usd": active_config.model_output_usd_per_1m,
                        }
                    }
                )

            active_budget = build_runtime_budget_tracker(active_config)

            if explicit_delivery is None and active_providers and active_config.model_id is not None:
                delivery_provider: str | None = None
                if (
                    isinstance(active_harness_to_provider, Mapping)
                    and active_harness_to_provider
                    and len(set(active_harness_to_provider.values())) == 1
                ):
                    candidate = next(iter(active_harness_to_provider.values()))
                    if candidate in active_providers:
                        delivery_provider = candidate
                elif DEFAULT_PINNED_PROVIDER_NAME in active_providers:
                    delivery_provider = DEFAULT_PINNED_PROVIDER_NAME

                budget_ready = (
                    active_config.budget_usd is None
                    or active_cost_estimator is not None
                )
                if delivery_provider is not None and budget_ready:
                    delivery_model_client = ModelClient.from_runtime_config(
                        active_config,
                        providers=active_providers,
                        budget_tracker=active_budget,
                        cost_calculator=active_cost_calculator,
                        http_client_factory=http_client_factory,
                        require_actual_cost=True,
                        max_transient_retries=2,
                    )
                    default_delivery_handler = ModelDomainDeliveryHandler(
                        store=active_store,
                        registry=active_registry,
                        model_client=delivery_model_client,
                        provider=delivery_provider,
                        model=active_config.model_id,
                        cost_estimator=active_cost_estimator,
                    )
                    active_delivery = build_runtime_delivery_dispatcher(
                        store=active_store,
                        registry=active_registry,
                        default_handler=default_delivery_handler,
                    )

            active_deployer = deployer
            if active_deployer is None:
                repo_mgr_for_deployer, _ = build_runtime_repository_manager(
                    active_config,
                    store=active_store,
                    harness_root=harness_root,
                )
                active_deployer = LocalDeployer(repo_manager=repo_mgr_for_deployer)

            active_orchestrator, readiness = try_build_runtime_orchestrator(
                config=active_config,
                store=active_store,
                registry=registry,
                harness_root=harness_root,
                providers=active_providers,
                routing_config=active_routing_config,
                harness_to_provider=active_harness_to_provider,
                stage_executor=stage_executor,
                deployer=active_deployer,
                test_runner=test_runner,
                test_command=test_command,
                test_timeout_s=test_timeout_s,
                budget_tracker=active_budget,
                cost_calculator=active_cost_calculator,
                cost_estimator=active_cost_estimator,
                http_client_factory=http_client_factory,
                synthesis_provider=synthesis_provider,
                synthesis_model=synthesis_model,
                discovery_bridge_factory=discovery_bridge_factory,
                halden_client_factory=halden_client_factory,
                delivery_dispatcher=active_delivery,
                webhook_extractor=webhook_extractor,
                require_cost_estimator_for_budget=True,
            )
            main_logger.info(
                "Runtime readiness summary: %s",
                json.dumps(readiness.to_safe_dict(), sort_keys=True),
            )
            if active_orchestrator is None and require_orchestrator:
                missing_list = ", ".join(readiness.missing_components) or "unknown"
                raise RuntimeBootstrapConfigError(
                    f"Runtime orchestration is required but not ready (missing: {missing_list})."
                )

        supervisor: RuntimeSupervisor | None = None
        if active_orchestrator is not None:
            supervisor = RuntimeSupervisor(
                relay_worker=worker,
                orchestrator=active_orchestrator,
                store=active_store,
                registry=active_orchestrator.registry,
                max_concurrent_orders=max_concurrent_orders,
                poll_interval_s=poll_interval_s,
                drain_timeout_s=drain_timeout_s,
            )
    except (
        RelayConfigError,
        RuntimeConfigError,
        RuntimeBootstrapConfigError,
        OrderOrchestratorConfigError,
        RuntimeSupervisorConfigError,
        LocalDeployerError,
        ValueError,
    ) as exc:
        safe_exc = redact_secret(
            str(exc),
            _collect_main_secrets(env, active_config, providers, worker),
        )
        print(f"Configuration error: {safe_exc}", file=sys.stderr)
        return 1

    main_logger.info(
        "Starting Sim Hours Relay worker for %s (wait_s=%d).",
        worker.client.relay_url,
        worker.wait_s,
    )
    previous_hook = app_handlers.order_queued_hook
    previous_delivery = app_handlers.delivery_dispatcher
    try:
        with _acquire_relay_poller_lock(
            worker.client.relay_url,
            lock_dir=poller_lock_dir,
        ):
            app_handlers.delivery_dispatcher = active_delivery
            if supervisor is not None:
                app_handlers.order_queued_hook = supervisor.notify_order_queued
                asyncio.run(
                    supervisor.run(
                        stop_event=stop_event,
                        relay_max_iterations=max_iterations,
                        stop_on_relay_exit=(max_iterations is not None),
                    )
                )
            else:
                if not relay_only:
                    main_logger.info(
                        "OrderOrchestrator adapters not configured; Relay worker running without autonomous build/release supervisor."
                    )
                asyncio.run(
                    worker.run(
                        stop_event=stop_event,
                        max_iterations=max_iterations,
                    )
                )
    except RelayPollerLockError as exc:
        safe_msg = redact_secret(
            scrub_relay_secrets(str(exc), worker._secrets()),
            _collect_main_secrets(env, active_config, providers, worker),
        )
        print(f"Relay poller lock conflict: {safe_msg}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        main_logger.info(
            "Relay worker interrupted; shutting down cleanly."
        )
        return 0
    except RelayAuthError as exc:
        safe_msg = redact_secret(
            scrub_relay_secrets(str(exc), worker._secrets()),
            _collect_main_secrets(env, active_config, providers, worker),
        )
        print(f"Relay authentication failed: {safe_msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        safe_msg = redact_secret(
            scrub_relay_secrets(str(exc), worker._secrets()),
            _collect_main_secrets(env, active_config, providers, worker),
        )
        print(f"Relay worker stopped with error: {safe_msg}", file=sys.stderr)
        return 1
    finally:
        app_handlers.order_queued_hook = previous_hook
        app_handlers.delivery_dispatcher = previous_delivery
    return 0


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse supported CLI flags for running `python -m app.main`."""

    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Run the Verified Delivery Harness Sim Hours Relay worker.",
    )
    parser.add_argument(
        "--relay-only",
        action="store_true",
        help=(
            "Run Relay polling/dispatch only without initializing or starting "
            "RuntimeSupervisor, OrderOrchestrator, Builder, or model providers."
        ),
    )
    return parser.parse_args(list(argv) if argv is not None else None)


if __name__ == "__main__":
    cli_args = parse_cli_args()
    raise SystemExit(main(relay_only=cli_args.relay_only))
