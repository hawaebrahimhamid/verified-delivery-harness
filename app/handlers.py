from typing import Any

from app.contract import CONTRACT_VERSION
from app.order_store import orders


def describe() -> dict:
    """Return the Factory contract identity of this harness."""

    return {
        "contract_version": CONTRACT_VERSION,
        "name": "verified-delivery-harness",
        "version": "0.1.0",
    }


def submit_order(
    order_id: str,
    run_id: str,
    kind: str,
    client_name: str,
    request_text: str,
    world: dict[str, Any],
    virtual_now: str,
    product_id: str | None = None,
    model_gateway: Any = None,
) -> dict:
    """Accept a Factory order without processing it twice."""

    required_values = {
        "order_id": order_id,
        "run_id": run_id,
        "client_name": client_name,
        "request_text": request_text,
        "virtual_now": virtual_now,
    }

    if any(not value for value in required_values.values()):
        return {
            "accepted": False,
            "message": "One or more required fields are missing.",
        }

    if kind not in {"new_product", "change"}:
        return {
            "accepted": False,
            "message": "Unsupported order kind.",
        }

    if not isinstance(world, dict) or not world:
        return {
            "accepted": False,
            "message": "World information is missing.",
        }

    if kind == "change" and not product_id:
        return {
            "accepted": False,
            "message": "A product_id is required for a change order.",
        }

    if order_id in orders:
        return orders[order_id]["submit_result"]

    resolved_product_id = product_id or order_id

    result = {
        "accepted": True,
        "product_id": resolved_product_id,
        "message": "Order accepted for processing.",
    }

    orders[order_id] = {
        "order_id": order_id,
        "run_id": run_id,
        "kind": kind,
        "client_name": client_name,
        "request_text": request_text,
        "world": world,
        "virtual_now": virtual_now,
        "product_id": resolved_product_id,
        "model_gateway": model_gateway,
        "state": "queued",
        "stage": "Order accepted",
        "release": None,
        "submit_result": result,
    }

    return result

def order_status(order_id: str) -> dict:
    """Return the current status of a submitted order."""

    order = orders.get(order_id)

    if order is None:
        return {
            "order_id": order_id,
            "state": "failed",
            "note": "Order not found.",
        }

    result = {
        "order_id": order_id,
        "state": order["state"],
        "stage": order["stage"],
    }

    if order.get("release") is not None:
        result["release"] = order["release"]

    return result
