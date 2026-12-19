"""Managed asyncio runtime supervisor coordinating RelayWorker and OrderOrchestrator."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from app.config import redact_secret
from app.order_store import OrderStore
from app.services.order_orchestrator import (
    OrderOrchestrator,
    OrderOrchestratorConfigError,
    OrderOrchestratorConflictError,
    OrderOrchestratorValidationError,
    _is_transient_orchestrator_error,
)
from app.services.runtime_state import OrderRuntimeRegistry

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENT_ORDERS = 2
DEFAULT_POLL_INTERVAL_S = 0.5
DEFAULT_DRAIN_TIMEOUT_S = 10.0


class RuntimeSupervisorError(RuntimeError):
    """Raised when runtime supervisor configuration or execution fails."""


class RuntimeSupervisorConfigError(RuntimeSupervisorError, ValueError):
    """Raised when RuntimeSupervisor configuration is invalid."""


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RuntimeSupervisorConfigError(
            f"{field_name} must be an integer >= 1."
        )
    return value


def _validate_positive_float(value: Any, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise RuntimeSupervisorConfigError(
            f"{field_name} must be a finite number > 0."
        )
    return float(value)


def _validate_non_negative_float(value: Any, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise RuntimeSupervisorConfigError(
            f"{field_name} must be a finite number >= 0."
        )
    return float(value)


class RuntimeSupervisor:
    """Structured asyncio supervisor claiming SQLite queued orders cleanly.

    Note on process restarts: because per-order `factory_token`, `app_token`,
    `webhook_secret`, and `model_gateway` live exclusively in in-memory RAM
    (`OrderRuntimeRegistry`), queued or interrupted building orders persisted
    before a process restart lack active credentials and fail closed cleanly.
    """

    def __init__(
        self,
        *,
        orchestrator: OrderOrchestrator,
        relay_worker: Any = None,
        store: OrderStore | None = None,
        registry: OrderRuntimeRegistry | None = None,
        max_concurrent_orders: int = DEFAULT_MAX_CONCURRENT_ORDERS,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
    ) -> None:
        if not isinstance(orchestrator, OrderOrchestrator):
            raise RuntimeSupervisorConfigError(
                "orchestrator must be an OrderOrchestrator instance."
            )
        if relay_worker is not None and not callable(getattr(relay_worker, "run", None)):
            raise RuntimeSupervisorConfigError(
                "relay_worker must expose an async run(...) method when provided."
            )

        active_store = store if store is not None else orchestrator.store
        active_registry = registry if registry is not None else orchestrator.registry
        if not isinstance(active_store, OrderStore):
            raise RuntimeSupervisorConfigError("store must be an OrderStore instance.")
        if active_store is not orchestrator.store:
            raise RuntimeSupervisorConfigError(
                "store must match orchestrator.store."
            )
        if not isinstance(active_registry, OrderRuntimeRegistry):
            raise RuntimeSupervisorConfigError(
                "registry must be an OrderRuntimeRegistry instance."
            )
        if active_registry is not orchestrator.registry:
            raise RuntimeSupervisorConfigError(
                "registry must match orchestrator.registry."
            )

        self.orchestrator = orchestrator
        self.relay_worker = relay_worker
        self.store = active_store
        self.registry = active_registry
        self.max_concurrent_orders = _validate_positive_int(
            max_concurrent_orders,
            "max_concurrent_orders",
        )
        self.poll_interval_s = _validate_positive_float(
            poll_interval_s,
            "poll_interval_s",
        )
        self.drain_timeout_s = _validate_non_negative_float(
            drain_timeout_s,
            "drain_timeout_s",
        )

        self._state_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._stop_event: asyncio.Event | None = None
        self._idle_event: asyncio.Event | None = None
        self._pending_wake = False
        self._stopping = False
        self._running = False

    def notify_order_queued(self, order_id: str | None = None) -> None:
        """Non-blocking, thread-safe signal waking the claim loop after order submission."""

        del order_id  # Queue membership comes strictly from SQLite; wake only signals.
        with self._state_lock:
            if self._stopping:
                return
            loop = self._loop
            wake_event = self._wake_event
            if loop is None or wake_event is None or loop.is_closed():
                self._pending_wake = True
                return

        try:
            loop.call_soon_threadsafe(wake_event.set)
        except RuntimeError:
            pass

    def request_shutdown(self) -> None:
        """Thread-safe shutdown trigger stopping new claims and draining active tasks."""

        with self._state_lock:
            self._stopping = True
            loop = self._loop
            stop_event = self._stop_event
            wake_event = self._wake_event

        if loop is not None and not loop.is_closed():
            if stop_event is not None:
                try:
                    loop.call_soon_threadsafe(stop_event.set)
                except RuntimeError:
                    pass
            if wake_event is not None:
                try:
                    loop.call_soon_threadsafe(wake_event.set)
                except RuntimeError:
                    pass

    def _order_secrets(self, order_id: str) -> tuple[str, ...]:
        secrets: list[str] = []
        ctx = self.registry.get(order_id)
        if ctx is not None:
            secrets.extend(ctx.secret_values())
        if self.relay_worker is not None:
            secrets_fn = getattr(self.relay_worker, "_secrets", None)
            if callable(secrets_fn):
                secrets.extend(secrets_fn())
        return tuple(dict.fromkeys(s for s in secrets if s))

    def _scrub(self, text: Any, secrets: Sequence[str] = ()) -> str:
        return redact_secret(str(text), secrets)

    async def _process_claimed_order(self, claimed_order: Mapping[str, Any]) -> None:
        order_id = claimed_order.get("order_id")
        if not isinstance(order_id, str) or not order_id.strip():
            logger.warning("RuntimeSupervisor skipped claimed order without valid order_id.")
            return

        secrets = self._order_secrets(order_id)
        factory_token = self.registry.get_factory_token(order_id)
        if factory_token is None:
            note = (
                "Active factory_token runtime credential is unavailable for claimed order "
                f"{order_id!r}; failing closed (RAM-only credentials do not survive process restarts)."
            )
            try:
                await asyncio.to_thread(
                    self.store.update,
                    order_id,
                    state="failed",
                    stage="Supervisor",
                    note=note,
                )
            except Exception as exc:
                logger.warning(
                    "Failed recording missing credential failure order_id=%s: %s",
                    order_id,
                    self._scrub(exc, secrets),
                )
            finally:
                self.registry.mark_failed(order_id, clear_all_secrets=True)
            return

        try:
            await self.orchestrator.process_order_async(order_id)
        except asyncio.CancelledError:
            logger.info("Order orchestration cancelled during shutdown order_id=%s", order_id)
            raise
        except OrderOrchestratorConflictError as exc:
            logger.warning(
                "Supervisor skipped conflicting order_id=%s: %s",
                order_id,
                self._scrub(exc, secrets),
            )
        except (OrderOrchestratorConfigError, OrderOrchestratorValidationError) as exc:
            safe_note = self._scrub(exc, secrets)
            try:
                if await asyncio.to_thread(self.store.get, order_id) is not None:
                    await asyncio.to_thread(
                        self.store.update,
                        order_id,
                        state="failed",
                        stage="Supervisor",
                        note=safe_note,
                    )
            finally:
                self.registry.mark_failed(order_id, clear_all_secrets=True)
            logger.warning(
                "Order orchestration failed preflight order_id=%s note=%s",
                order_id,
                safe_note,
            )
        except Exception as exc:
            is_transient = _is_transient_orchestrator_error(exc)
            safe_note = self._scrub(
                f"Supervisor orchestration error: {exc}",
                secrets,
            )
            try:
                if await asyncio.to_thread(self.store.get, order_id) is not None:
                    await asyncio.to_thread(
                        self.store.update,
                        order_id,
                        state="queued" if is_transient else "failed",
                        stage="Supervisor",
                        note=safe_note,
                    )
            finally:
                if not is_transient:
                    self.registry.mark_failed(order_id, clear_all_secrets=True)
            if is_transient:
                await asyncio.sleep(min(self.poll_interval_s, 0.5))
            logger.warning(
                "Order orchestration %s order_id=%s note=%s",
                "paused for retry" if is_transient else "failed unexpectedly",
                order_id,
                safe_note,
            )

    async def _wait_for_wake(
        self,
        wake_event: asyncio.Event,
    ) -> None:
        if wake_event.is_set():
            return
        try:
            await asyncio.wait_for(wake_event.wait(), timeout=self.poll_interval_s)
        except asyncio.TimeoutError:
            pass

    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        relay_max_iterations: int | None = None,
        stop_on_relay_exit: bool = False,
    ) -> dict[str, int]:
        """Run RelayWorker and bounded order workers under structured TaskGroup ownership."""

        self.orchestrator._validate_dependencies_before_run()

        loop = asyncio.get_running_loop()
        active_stop = stop_event if stop_event is not None else asyncio.Event()
        wake_event = asyncio.Event()
        idle_event = asyncio.Event()
        idle_event.set()

        with self._state_lock:
            if self._running:
                raise RuntimeSupervisorError(
                    "RuntimeSupervisor.run() is already active."
                )
            self._running = True
            self._stopping = active_stop.is_set()
            self._loop = loop
            self._wake_event = wake_event
            self._stop_event = active_stop
            self._idle_event = idle_event
            if self._pending_wake:
                wake_event.set()
                self._pending_wake = False

        active_tasks: set[asyncio.Task[Any]] = set()
        claimed_count = 0
        completed_count = 0
        cancelled_on_drain = 0

        def _on_order_task_done(task: asyncio.Task[Any]) -> None:
            nonlocal completed_count
            active_tasks.discard(task)
            if not task.cancelled():
                completed_count += 1
            if not active_tasks:
                idle_event.set()
            if not active_stop.is_set():
                wake_event.set()

        async def _claim_loop(tg: asyncio.TaskGroup) -> None:
            nonlocal claimed_count, cancelled_on_drain
            while not active_stop.is_set():
                wake_event.clear()

                while (
                    not active_stop.is_set()
                    and len(active_tasks) < self.max_concurrent_orders
                ):
                    claimed = await asyncio.to_thread(
                        self.store.claim_next_queued_order
                    )
                    if claimed is None:
                        break
                    claimed_count += 1
                    idle_event.clear()
                    task = tg.create_task(
                        self._process_claimed_order(claimed),
                        name=f"order-worker-{claimed.get('order_id')}",
                    )
                    active_tasks.add(task)
                    task.add_done_callback(_on_order_task_done)

                if active_stop.is_set():
                    break

                await self._wait_for_wake(wake_event)

            # Drain in-flight worker tasks up to drain_timeout_s after shutdown begins.
            if active_tasks:
                if self.drain_timeout_s > 0:
                    _, pending = await asyncio.wait(
                        set(active_tasks),
                        timeout=self.drain_timeout_s,
                    )
                else:
                    pending = set(active_tasks)

                if pending:
                    cancelled_on_drain += len(pending)
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)

        async def _relay_runner() -> Any:
            assert self.relay_worker is not None
            try:
                return await self.relay_worker.run(
                    stop_event=active_stop,
                    max_iterations=relay_max_iterations,
                )
            finally:
                if stop_on_relay_exit and not active_stop.is_set():
                    # Allow queued orders submitted on the last Relay turn to claim & finish.
                    while not active_stop.is_set():
                        queued = await asyncio.to_thread(
                            self.store.list_orders_by_state,
                            "queued",
                        )
                        if not queued and not active_tasks:
                            break
                        wake_event.set()
                        await asyncio.sleep(0.02)
                    self.request_shutdown()

        async def _watch_stop() -> None:
            await active_stop.wait()
            wake_event.set()

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(_watch_stop(), name="supervisor-stop-watcher")
                tg.create_task(_claim_loop(tg), name="supervisor-claim-loop")
                if self.relay_worker is not None:
                    tg.create_task(_relay_runner(), name="supervisor-relay-worker")
        finally:
            with self._state_lock:
                self._running = False
                self._loop = None
                self._wake_event = None
                self._stop_event = None
                self._idle_event = None

        return {
            "claimed": claimed_count,
            "completed": completed_count,
            "cancelled_on_drain": cancelled_on_drain,
        }
