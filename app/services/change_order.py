"""Step 11.4 change-order acceptance, product association, and mold derivation."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any

from app.order_store import OrderStore, orders
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    derive_change_order_mold,
    validate_product_mold,
)

_change_order_locks_guard = threading.Lock()
_change_order_locks: dict[tuple[str, str], threading.Lock] = {}


class ChangeOrderValidationError(ValueError):
    """Raised when a change order fails product, release, or mold validation."""


class ChangeOrderConflictError(ValueError):
    """Raised when a change order conflicts with persisted mold/order state."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _detach_json(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _get_change_order_lock(store: OrderStore, order_id: str) -> threading.Lock:
    lock_key = (str(getattr(store, "db_path", "")), order_id)
    with _change_order_locks_guard:
        lock = _change_order_locks.get(lock_key)
        if lock is None:
            lock = threading.Lock()
            _change_order_locks[lock_key] = lock
        return lock


def _resolve_live_base_mold(
    store: OrderStore,
    product_id: str,
    live_release: Mapping[str, Any],
) -> dict[str, Any]:
    mold_version = live_release.get("mold_version")
    live_order_id = live_release.get("order_id")

    base_mold: dict[str, Any] | None = None
    if mold_version is not None:
        if isinstance(mold_version, bool) or not isinstance(mold_version, int):
            raise ChangeOrderValidationError(
                "Live release mold_version must be an integer."
            )
        base_mold = store.get_product_mold(product_id, version=mold_version)
    elif _is_non_empty_string(live_order_id):
        base_mold = store.get_product_mold_by_order(live_order_id)
    else:
        raise ChangeOrderValidationError(
            f"Live release for product {product_id!r} must identify its "
            "originating mold via 'mold_version' or 'order_id'."
        )

    if base_mold is None:
        raise ChangeOrderValidationError(
            f"No base Product Mold found for live product {product_id!r}."
        )

    try:
        validated = validate_product_mold(base_mold)
    except MoldValidationError as exc:
        raise ChangeOrderValidationError(
            f"Live product mold for {product_id!r} is invalid: {exc}"
        ) from exc

    if validated["product_id"] != product_id:
        raise ChangeOrderValidationError(
            f"Base mold product_id ({validated['product_id']!r}) does not match "
            f"order product_id ({product_id!r})."
        )
    if (
        _is_non_empty_string(live_order_id)
        and validated["order_id"] != live_order_id
    ):
        raise ChangeOrderValidationError(
            f"Base mold order_id ({validated['order_id']!r}) does not match "
            f"live release order_id ({live_order_id!r})."
        )

    return validated


def _verify_live_release_consistency(
    store: OrderStore,
    product_id: str,
) -> tuple[dict[str, Any], str]:
    live_release = store.get_live_release(product_id)
    if live_release is None or not isinstance(live_release, Mapping):
        raise ChangeOrderValidationError(
            f"Product {product_id!r} has no published live release."
        )

    live_version = live_release.get("version")
    if not _is_non_empty_string(live_version):
        raise ChangeOrderValidationError(
            f"Live release for product {product_id!r} is missing a version."
        )

    live_order_id = live_release.get("order_id")
    if _is_non_empty_string(live_order_id):
        origin_order = store.get(live_order_id)
        if origin_order is not None:
            if origin_order.get("product_id") != product_id:
                raise ChangeOrderValidationError(
                    f"Live release origin order {live_order_id!r} belongs to "
                    f"product {origin_order.get('product_id')!r}, expected "
                    f"{product_id!r}."
                )
            if origin_order.get("state") in {"queued", "failed"}:
                raise ChangeOrderValidationError(
                    f"Origin order {live_order_id!r} for product {product_id!r} "
                    f"is in state {origin_order.get('state')!r}, not live."
                )

    release_records = store.list_release_records_by_product(product_id)
    if release_records:
        published_matching = [
            rec
            for rec in release_records
            if rec.get("status") == "published"
            and rec.get("version") == live_version
            and (
                not _is_non_empty_string(live_order_id)
                or rec.get("order_id") == live_order_id
            )
        ]
        if not published_matching:
            raise ChangeOrderValidationError(
                f"Product {product_id!r} live release {live_version!r} is not "
                "backed by a published release record."
            )

    return _detach_json(dict(live_release)), live_version


class ChangeOrderService:
    """Associate validated change orders with live products and derived molds."""

    def __init__(self, store: OrderStore | None = None) -> None:
        self.store = store if store is not None else orders

    def accept_change_order(
        self,
        order_id: str,
        *,
        virtual_now: str,
        updates: Mapping[str, Any] | None = None,
        completeness_status: str | None = None,
    ) -> dict[str, Any]:
        """Validate a change order against its live product and persist its derived mold."""

        if not _is_non_empty_string(order_id):
            raise ChangeOrderValidationError(
                "order_id must be a non-empty string."
            )
        if not _is_non_empty_string(virtual_now):
            raise ChangeOrderValidationError(
                "virtual_now must be a non-empty string."
            )
        if updates is not None and not isinstance(updates, Mapping):
            raise ChangeOrderValidationError("updates must be a mapping.")
        if updates is not None:
            try:
                _ensure_no_forbidden_keys(updates, "updates")
            except MoldValidationError as exc:
                raise ChangeOrderValidationError(str(exc)) from exc

        with _get_change_order_lock(self.store, order_id):
            order = self.store.get(order_id)
            if order is None:
                raise ChangeOrderValidationError(
                    f"Order {order_id!r} was not found."
                )

            if "order_id" in order and order.get("order_id") != order_id:
                raise ChangeOrderValidationError(
                    f"Stored order_id ({order.get('order_id')!r}) does not match "
                    f"requested order_id ({order_id!r})."
                )

            if order.get("kind") != "change":
                raise ChangeOrderValidationError(
                    f"Order {order_id!r} has kind {order.get('kind')!r}; "
                    "expected 'change'."
                )

            product_id = order.get("product_id")
            if not _is_non_empty_string(product_id):
                raise ChangeOrderValidationError(
                    f"Change order {order_id!r} is missing a valid product_id."
                )
            if product_id == order_id:
                raise ChangeOrderValidationError(
                    f"Change order {order_id!r} must reference an existing "
                    "product_id rather than itself."
                )

            request_text = order.get("request_text")
            if not _is_non_empty_string(request_text):
                raise ChangeOrderValidationError(
                    f"Change order {order_id!r} is missing request_text."
                )

            live_release, live_release_version = _verify_live_release_consistency(
                self.store,
                product_id,
            )
            base_mold = _resolve_live_base_mold(
                self.store,
                product_id,
                live_release,
            )

            change_evidence_id = f"change-request-{order_id}"
            change_evidence = {
                "evidence_id": change_evidence_id,
                "source_type": "order_brief",
                "persona_id": None,
                "question": None,
                "content": request_text,
                "captured_at_virtual": (
                    order.get("virtual_now")
                    if _is_non_empty_string(order.get("virtual_now"))
                    else virtual_now
                ),
                "trusted": False,
            }

            merged_updates: dict[str, Any] = (
                _detach_json(dict(updates)) if updates is not None else {}
            )
            if completeness_status is not None:
                merged_updates["completeness_status"] = completeness_status

            combined_evidence: list[dict[str, Any]] = list(base_mold["evidence"])
            if "evidence" in merged_updates:
                raw_extra = merged_updates["evidence"]
                if not isinstance(raw_extra, list):
                    raise ChangeOrderValidationError(
                        "updates.evidence must be a list."
                    )
                combined_evidence.extend(raw_extra)
            if not any(
                isinstance(entry, Mapping)
                and entry.get("evidence_id") == change_evidence_id
                for entry in combined_evidence
            ):
                combined_evidence.append(change_evidence)
            merged_updates["evidence"] = combined_evidence

            try:
                draft_mold = derive_change_order_mold(
                    base_mold,
                    order_id=order_id,
                    virtual_now=virtual_now,
                    updates=merged_updates,
                )
            except MoldValidationError as exc:
                raise ChangeOrderValidationError(str(exc)) from exc

            try:
                outcome, result_payload = self.store.accept_change_order_mold(
                    order_id=order_id,
                    product_id=product_id,
                    draft_mold=draft_mold,
                    live_release_version=live_release_version,
                    expected_base_version=base_mold["version"],
                    stage="Change accepted",
                    compared_fields=draft_mold if updates is not None else None,
                )
            except MoldValidationError as exc:
                raise ChangeOrderValidationError(str(exc)) from exc

            if outcome == "conflict":
                raise ChangeOrderConflictError(result_payload["reason"])

            return {
                "accepted": True,
                "order_id": order_id,
                "product_id": product_id,
                "parent_version": result_payload["parent_version"],
                "parent_live_version": live_release_version,
                "mold_version": result_payload["version"],
                "mold": result_payload,
                "idempotent": outcome == "existing",
            }


def accept_change_order(
    order_id: str,
    *,
    virtual_now: str,
    store: OrderStore | None = None,
    updates: Mapping[str, Any] | None = None,
    completeness_status: str | None = None,
) -> dict[str, Any]:
    """Convenience helper wrapping ChangeOrderService.accept_change_order."""

    return ChangeOrderService(store=store).accept_change_order(
        order_id,
        virtual_now=virtual_now,
        updates=updates,
        completeness_status=completeness_status,
    )
