"""In-memory per-order runtime credentials and USD budget tracking (never persisted)."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.config import RuntimeConfig, redact_secret

LIFECYCLE_ACTIVE = "active"
LIFECYCLE_COMPLETED = "completed"
LIFECYCLE_FAILED = "failed"
VALID_LIFECYCLE_STATES = frozenset(
    {LIFECYCLE_ACTIVE, LIFECYCLE_COMPLETED, LIFECYCLE_FAILED}
)


class RuntimeStateError(ValueError):
    """Raised when runtime state arguments are invalid."""


class BudgetValidationError(ValueError):
    """Raised when a budget configuration or spend amount is invalid."""


class BudgetExceededError(RuntimeError):
    """Raised when a model reservation would exceed SIMHOURS_BUDGET_USD."""


class BudgetReservationError(ValueError):
    """Raised when a budget reservation ID is missing, conflicted, or invalid."""


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeStateError(f"{field_name} must be a non-empty string.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise RuntimeStateError(
            f"{field_name} must not contain control characters."
        )
    return value


def _require_non_empty_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeStateError(f"{field_name} must be a non-empty string.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise RuntimeStateError(
            f"{field_name} must not contain control characters."
        )
    return value


def _to_decimal_usd(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BudgetValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise BudgetValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    return Decimal(str(numeric))


@dataclass(frozen=True)
class OrderRuntimeContext:
    """Ephemeral per-order secrets and runtime objects kept in RAM only."""

    order_id: str
    factory_token: str | None = field(default=None, repr=False)
    app_token: str | None = field(default=None, repr=False)
    webhook_secret: str | None = field(default=None, repr=False)
    model_gateway: Any = field(default=None, repr=False)
    store_key: str | None = None
    lifecycle_state: str = LIFECYCLE_ACTIVE

    def __repr__(self) -> str:
        return (
            f"OrderRuntimeContext(order_id={self.order_id!r}, "
            f"has_factory_token={self.factory_token is not None}, "
            f"has_app_token={self.app_token is not None}, "
            f"has_webhook_secret={self.webhook_secret is not None}, "
            f"has_model_gateway={self.model_gateway is not None}, "
            f"lifecycle_state={self.lifecycle_state!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def to_safe_summary(self) -> dict[str, Any]:
        """Return observability metadata without any secrets or gateway objects."""

        return {
            "order_id": self.order_id,
            "has_factory_token": self.factory_token is not None,
            "has_app_token": self.app_token is not None,
            "has_webhook_secret": self.webhook_secret is not None,
            "has_model_gateway": self.model_gateway is not None,
            "lifecycle_state": self.lifecycle_state,
        }

    def secret_values(self) -> tuple[str, ...]:
        """Return configured secret strings for log/error redaction."""

        secrets: list[str] = []
        for candidate in (
            self.factory_token,
            self.app_token,
            self.webhook_secret,
        ):
            if isinstance(candidate, str) and candidate:
                secrets.append(candidate)
        if isinstance(self.model_gateway, Mapping):
            for value in self.model_gateway.values():
                if isinstance(value, str) and value:
                    secrets.append(value)
        return tuple(secrets)

    def scrub_text(self, text: str) -> str:
        return redact_secret(text, self.secret_values())


class OrderRuntimeRegistry:
    """Thread-safe in-memory store of ephemeral per-order runtime credentials.

    Secrets stored here (`factory_token`, `app_token`, `webhook_secret`, and
    runtime `model_gateway`) are intentionally separated from SQLite persistence.
    On completion or failure, callers should transition lifecycle state and
    purge credentials that are no longer required.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, OrderRuntimeContext] = {}

    def register(
        self,
        order_id: str,
        *,
        factory_token: str | None = None,
        app_token: str | None = None,
        webhook_secret: str | None = None,
        model_gateway: Any = None,
        store_key: str | None = None,
        replace_on_store_mismatch: bool = False,
    ) -> tuple[bool, OrderRuntimeContext]:
        """Store runtime context for `order_id` without overwriting existing entries.

        Returns `(created, context)`. Duplicate registrations for the same
        `order_id` (and matching `store_key`) return `(False, existing)` and
        leave the original entry intact.
        """

        clean_order_id = _require_non_empty_id(order_id, "order_id")
        clean_factory = _optional_non_empty_str(factory_token, "factory_token")
        clean_app = _optional_non_empty_str(app_token, "app_token")
        clean_wh = _optional_non_empty_str(webhook_secret, "webhook_secret")

        with self._lock:
            existing = self._entries.get(clean_order_id)
            if existing is not None:
                same_store = (
                    not replace_on_store_mismatch
                    or existing.store_key == store_key
                )
                if same_store:
                    return False, existing

            ctx = OrderRuntimeContext(
                order_id=clean_order_id,
                factory_token=clean_factory,
                app_token=clean_app,
                webhook_secret=clean_wh,
                model_gateway=model_gateway,
                store_key=store_key,
                lifecycle_state=LIFECYCLE_ACTIVE,
            )
            self._entries[clean_order_id] = ctx
            return True, ctx

    def get(self, order_id: str) -> OrderRuntimeContext | None:
        """Retrieve the in-memory runtime context for `order_id`, if present."""

        if not isinstance(order_id, str) or not order_id.strip():
            return None
        with self._lock:
            return self._entries.get(order_id)

    def get_webhook_secret(self, order_id: str) -> str | None:
        """Return the runtime webhook secret for `order_id`, if active and present."""

        if not isinstance(order_id, str) or not order_id.strip():
            return None
        with self._lock:
            ctx = self._entries.get(order_id)
            if ctx is None or ctx.lifecycle_state == LIFECYCLE_FAILED:
                return None
            return ctx.webhook_secret

    def get_factory_token(self, order_id: str) -> str | None:
        """Return the runtime factory token for `order_id` only while lifecycle is ACTIVE."""

        if not isinstance(order_id, str) or not order_id.strip():
            return None
        with self._lock:
            ctx = self._entries.get(order_id)
            if ctx is None or ctx.lifecycle_state != LIFECYCLE_ACTIVE:
                return None
            return ctx.factory_token

    def get_app_token(self, order_id: str) -> str | None:
        """Return the runtime app token for `order_id` while lifecycle is not FAILED."""

        if not isinstance(order_id, str) or not order_id.strip():
            return None
        with self._lock:
            ctx = self._entries.get(order_id)
            if ctx is None or ctx.lifecycle_state == LIFECYCLE_FAILED:
                return None
            return ctx.app_token

    def make_secret_resolver(self):
        """Return a WebhookService-compatible `secret_resolver` backed by RAM only."""

        def _resolve_secret(lookup_context: Mapping[str, Any]) -> str | None:
            if not isinstance(lookup_context, Mapping):
                return None
            order_id = lookup_context.get("order_id")
            if not isinstance(order_id, str) or not order_id.strip():
                return None
            return self.get_webhook_secret(order_id.strip())

        return _resolve_secret

    def mark_completed(
        self,
        order_id: str,
        *,
        retain_live_secrets: bool = True,
    ) -> OrderRuntimeContext | None:
        """Transition order lifecycle to completed and scrub build-only credentials.

        When `retain_live_secrets=True`, `factory_token` and `model_gateway` are
        cleared while `app_token` and `webhook_secret` may remain available for
        live traffic/webhooks until explicit `cleanup(order_id)`. When `False`,
        all runtime secrets and objects are cleared immediately.
        """

        clean_order_id = _require_non_empty_id(order_id, "order_id")
        with self._lock:
            existing = self._entries.get(clean_order_id)
            if existing is None:
                return None
            updated = OrderRuntimeContext(
                order_id=clean_order_id,
                factory_token=None,
                app_token=existing.app_token if retain_live_secrets else None,
                webhook_secret=(
                    existing.webhook_secret if retain_live_secrets else None
                ),
                model_gateway=None,
                store_key=existing.store_key,
                lifecycle_state=LIFECYCLE_COMPLETED,
            )
            self._entries[clean_order_id] = updated
            return updated

    def mark_failed(
        self,
        order_id: str,
        *,
        clear_all_secrets: bool = True,
    ) -> OrderRuntimeContext | None:
        """Transition order lifecycle to failed and purge credentials by default."""

        clean_order_id = _require_non_empty_id(order_id, "order_id")
        with self._lock:
            existing = self._entries.get(clean_order_id)
            if existing is None:
                return None
            if clear_all_secrets:
                updated = OrderRuntimeContext(
                    order_id=clean_order_id,
                    factory_token=None,
                    app_token=None,
                    webhook_secret=None,
                    model_gateway=None,
                    store_key=existing.store_key,
                    lifecycle_state=LIFECYCLE_FAILED,
                )
            else:
                updated = OrderRuntimeContext(
                    order_id=clean_order_id,
                    factory_token=existing.factory_token,
                    app_token=existing.app_token,
                    webhook_secret=existing.webhook_secret,
                    model_gateway=existing.model_gateway,
                    store_key=existing.store_key,
                    lifecycle_state=LIFECYCLE_FAILED,
                )
            self._entries[clean_order_id] = updated
            return updated

    def cleanup(self, order_id: str) -> bool:
        """Remove an order's runtime context completely from memory."""

        if not isinstance(order_id, str) or not order_id.strip():
            return False
        with self._lock:
            return self._entries.pop(order_id, None) is not None

    def clear(self) -> None:
        """Remove all in-memory runtime contexts."""

        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __repr__(self) -> str:
        with self._lock:
            return f"OrderRuntimeRegistry(count={len(self._entries)})"


@dataclass(frozen=True)
class BudgetReservation:
    """Snapshot of a single budget reservation/commit lifecycle entry."""

    reservation_id: str
    order_id: str | None
    reserved_usd: float
    committed_usd: float | None
    status: str  # "reserved", "committed", "released"


class BudgetTracker:
    """Concurrency-safe in-memory USD budget tracker for `SIMHOURS_BUDGET_USD`.

    Scope assumption: Because `SIMHOURS_BUDGET_USD` is provided as a single
    process/sandbox environment variable (and the Sim Hours contract in this repo
    does not specify per-order spend caps in `submit_order`), this tracker
    enforces a **process-wide** cumulative cap when `budget_usd` is configured,
    while also recording per-order committed spend for observability. When
    `budget_usd` is `None`, spend is tracked without imposing a limit.
    """

    def __init__(self, budget_usd: float | None = None) -> None:
        if budget_usd is not None:
            if isinstance(budget_usd, bool) or not isinstance(
                budget_usd, (int, float)
            ):
                raise BudgetValidationError(
                    "budget_usd must be a positive finite number or None."
                )
            numeric = float(budget_usd)
            if not math.isfinite(numeric) or numeric <= 0:
                raise BudgetValidationError(
                    "budget_usd must be a positive finite number or None."
                )
            self._budget_dec: Decimal | None = Decimal(str(numeric))
        else:
            self._budget_dec = None

        self._lock = threading.Lock()
        self._spent_dec = Decimal("0")
        self._reserved_dec = Decimal("0")
        self._per_order_spent: dict[str, Decimal] = {}
        self._reservations: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_config(cls, config: RuntimeConfig) -> BudgetTracker:
        return cls(budget_usd=config.budget_usd)

    @property
    def budget_usd(self) -> float | None:
        return float(self._budget_dec) if self._budget_dec is not None else None

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return float(self._spent_dec)

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return float(self._reserved_dec)

    @property
    def remaining_usd(self) -> float | None:
        if self._budget_dec is None:
            return None
        with self._lock:
            remaining = self._budget_dec - self._spent_dec - self._reserved_dec
            return float(max(Decimal("0"), remaining))

    @property
    def is_exhausted(self) -> bool:
        if self._budget_dec is None:
            return False
        with self._lock:
            return (self._spent_dec + self._reserved_dec) >= self._budget_dec

    def reserve(
        self,
        reservation_id: str,
        amount_usd: float,
        *,
        order_id: str | None = None,
    ) -> BudgetReservation:
        """Atomically reserve `amount_usd` idempotently under `reservation_id`."""

        clean_res_id = _require_non_empty_id(reservation_id, "reservation_id")
        clean_order_id = _optional_non_empty_str(order_id, "order_id")
        amount_dec = _to_decimal_usd(amount_usd, "amount_usd")

        with self._lock:
            existing = self._reservations.get(clean_res_id)
            if existing is not None:
                if (
                    existing["reserved_dec"] == amount_dec
                    and existing["order_id"] == clean_order_id
                ):
                    return self._to_snapshot(clean_res_id, existing)
                raise BudgetReservationError(
                    f"Reservation {clean_res_id!r} already exists with conflicting parameters."
                )

            if self._budget_dec is not None:
                projected = self._spent_dec + self._reserved_dec + amount_dec
                if projected > self._budget_dec:
                    remaining = max(
                        Decimal("0"),
                        self._budget_dec - self._spent_dec - self._reserved_dec,
                    )
                    raise BudgetExceededError(
                        f"Insufficient budget: requested {float(amount_dec):.6f} USD, "
                        f"remaining {float(remaining):.6f} USD."
                    )

            entry = {
                "order_id": clean_order_id,
                "reserved_dec": amount_dec,
                "committed_dec": None,
                "status": "reserved",
            }
            self._reservations[clean_res_id] = entry
            self._reserved_dec += amount_dec
            return self._to_snapshot(clean_res_id, entry)

    def commit(
        self,
        reservation_id: str,
        actual_amount_usd: float | None = None,
    ) -> BudgetReservation:
        """Finalize a reservation into committed spend without double-charging."""

        clean_res_id = _require_non_empty_id(reservation_id, "reservation_id")
        actual_dec = (
            _to_decimal_usd(actual_amount_usd, "actual_amount_usd")
            if actual_amount_usd is not None
            else None
        )

        with self._lock:
            entry = self._reservations.get(clean_res_id)
            if entry is None:
                raise BudgetReservationError(
                    f"Unknown reservation_id {clean_res_id!r}."
                )

            if entry["status"] == "committed":
                if (
                    actual_dec is None
                    or entry["committed_dec"] == actual_dec
                ):
                    return self._to_snapshot(clean_res_id, entry)
                raise BudgetReservationError(
                    f"Reservation {clean_res_id!r} was already committed with a different amount."
                )

            if entry["status"] == "released":
                raise BudgetReservationError(
                    f"Reservation {clean_res_id!r} was already released and cannot be committed."
                )

            charge_dec = (
                entry["reserved_dec"] if actual_dec is None else actual_dec
            )
            self._reserved_dec -= entry["reserved_dec"]
            self._spent_dec += charge_dec

            order_id = entry["order_id"]
            if order_id is not None:
                prior = self._per_order_spent.get(order_id, Decimal("0"))
                self._per_order_spent[order_id] = prior + charge_dec

            entry["committed_dec"] = charge_dec
            entry["status"] = "committed"
            return self._to_snapshot(clean_res_id, entry)

    def release(self, reservation_id: str) -> BudgetReservation:
        """Release an uncommitted reservation back to available budget idempotently."""

        clean_res_id = _require_non_empty_id(reservation_id, "reservation_id")

        with self._lock:
            entry = self._reservations.get(clean_res_id)
            if entry is None:
                raise BudgetReservationError(
                    f"Unknown reservation_id {clean_res_id!r}."
                )

            if entry["status"] == "released":
                return self._to_snapshot(clean_res_id, entry)

            if entry["status"] == "committed":
                raise BudgetReservationError(
                    f"Reservation {clean_res_id!r} was already committed and cannot be released."
                )

            self._reserved_dec -= entry["reserved_dec"]
            entry["status"] = "released"
            return self._to_snapshot(clean_res_id, entry)

    def snapshot(self) -> dict[str, Any]:
        """Return a safe, secret-free observability snapshot of budget state."""

        with self._lock:
            budget = (
                float(self._budget_dec)
                if self._budget_dec is not None
                else None
            )
            spent = float(self._spent_dec)
            reserved = float(self._reserved_dec)
            remaining = (
                float(
                    max(
                        Decimal("0"),
                        self._budget_dec - self._spent_dec - self._reserved_dec,
                    )
                )
                if self._budget_dec is not None
                else None
            )
            exhausted = (
                (self._spent_dec + self._reserved_dec) >= self._budget_dec
                if self._budget_dec is not None
                else False
            )
            per_order = {
                order_id: float(amount)
                for order_id, amount in sorted(self._per_order_spent.items())
            }
            return {
                "budget_usd": budget,
                "spent_usd": spent,
                "reserved_usd": reserved,
                "remaining_usd": remaining,
                "enforced": self._budget_dec is not None,
                "exhausted": exhausted,
                "per_order_spent_usd": per_order,
            }

    @staticmethod
    def _to_snapshot(
        reservation_id: str,
        entry: Mapping[str, Any],
    ) -> BudgetReservation:
        return BudgetReservation(
            reservation_id=reservation_id,
            order_id=entry["order_id"],
            reserved_usd=float(entry["reserved_dec"]),
            committed_usd=(
                float(entry["committed_dec"])
                if entry["committed_dec"] is not None
                else None
            ),
            status=entry["status"],
        )


runtime_state = OrderRuntimeRegistry()
