import json
from collections.abc import Mapping
from typing import Any

from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    _is_non_empty_string,
)

ALLOWED_CONFIG_KEYS = {
    "harnesses",
    "models",
    "stage_routes",
    "default_route",
}
REQUIRED_CONFIG_KEYS = {"harnesses", "models", "stage_routes"}
ALLOWED_ROUTE_KEYS = {"harness", "model"}


class RoutingConfigError(ValueError):
    """Raised when routing configuration is malformed or unsafe."""


class RoutingValidationError(ValueError):
    """Raised when a routing request input fails validation."""


class RouteNotFoundError(ValueError):
    """Raised when no stage route or default route matches the stage."""


class RoutingUnavailableError(ValueError):
    """Raised when a routed harness or model is missing, disabled, or unsupported."""


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not _is_non_empty_string(value):
        raise RoutingConfigError(f"{field_name} must be a non-empty string.")
    return value


def _validate_route_entry(route: Any, field_name: str) -> dict[str, str]:
    if not isinstance(route, Mapping):
        raise RoutingConfigError(f"{field_name} must be a mapping.")

    unknown_keys = set(route.keys()) - ALLOWED_ROUTE_KEYS
    if unknown_keys:
        raise RoutingConfigError(
            f"{field_name} contains unexpected keys: {sorted(unknown_keys)}."
        )

    harness_id = _require_non_empty_str(
        route.get("harness"),
        f"{field_name}.harness",
    )
    model_id = _require_non_empty_str(
        route.get("model"),
        f"{field_name}.model",
    )
    return {
        "harness": harness_id,
        "model": model_id,
    }


def _validate_harnesses(harnesses: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(harnesses, Mapping):
        raise RoutingConfigError("harnesses must be a mapping.")

    validated: dict[str, dict[str, Any]] = {}
    for harness_id, entry in harnesses.items():
        _require_non_empty_str(harness_id, "harness ID")
        label = f"harnesses[{harness_id!r}]"
        if not isinstance(entry, Mapping):
            raise RoutingConfigError(f"{label} must be a mapping.")

        unknown_keys = set(entry.keys()) - {"available", "models"}
        if unknown_keys:
            raise RoutingConfigError(
                f"{label} contains unexpected keys: {sorted(unknown_keys)}."
            )

        available = entry.get("available")
        if not isinstance(available, bool):
            raise RoutingConfigError(f"{label}.available must be a boolean.")

        normalized_entry: dict[str, Any] = {"available": available}

        if "models" in entry:
            supported_models = entry["models"]
            if not isinstance(supported_models, list):
                raise RoutingConfigError(
                    f"{label}.models must be a list of model IDs."
                )
            for idx, model_id in enumerate(supported_models):
                _require_non_empty_str(model_id, f"{label}.models[{idx}]")
            normalized_entry["models"] = list(supported_models)

        validated[harness_id] = normalized_entry

    return validated


def _validate_models(models: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(models, Mapping):
        raise RoutingConfigError("models must be a mapping.")

    validated: dict[str, dict[str, Any]] = {}
    for model_id, entry in models.items():
        _require_non_empty_str(model_id, "model ID")
        label = f"models[{model_id!r}]"
        if not isinstance(entry, Mapping):
            raise RoutingConfigError(f"{label} must be a mapping.")

        unknown_keys = set(entry.keys()) - {"available"}
        if unknown_keys:
            raise RoutingConfigError(
                f"{label} contains unexpected keys: {sorted(unknown_keys)}."
            )

        available = entry.get("available")
        if not isinstance(available, bool):
            raise RoutingConfigError(f"{label}.available must be a boolean.")

        validated[model_id] = {"available": available}

    return validated


def validate_routing_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate routing configuration and return a detached JSON-safe copy."""

    if not isinstance(config, Mapping):
        raise RoutingConfigError("Routing config must be a mapping.")

    try:
        _ensure_no_forbidden_keys(config)
    except MoldValidationError as exc:
        raise RoutingConfigError(str(exc)) from exc

    unknown_keys = set(config.keys()) - ALLOWED_CONFIG_KEYS
    if unknown_keys:
        raise RoutingConfigError(
            f"Routing config contains unexpected keys: {sorted(unknown_keys)}."
        )

    missing_keys = sorted(REQUIRED_CONFIG_KEYS - set(config.keys()))
    if missing_keys:
        raise RoutingConfigError(
            f"Routing config is missing required keys: {missing_keys}."
        )

    harnesses = _validate_harnesses(config["harnesses"])
    models = _validate_models(config["models"])

    raw_stage_routes = config["stage_routes"]
    if not isinstance(raw_stage_routes, Mapping):
        raise RoutingConfigError("stage_routes must be a mapping.")

    stage_routes: dict[str, dict[str, str]] = {}
    for stage_name, route in raw_stage_routes.items():
        _require_non_empty_str(stage_name, "stage_routes stage name")
        stage_routes[stage_name] = _validate_route_entry(
            route,
            f"stage_routes[{stage_name!r}]",
        )

    raw_default_route = config.get("default_route")
    default_route = (
        _validate_route_entry(raw_default_route, "default_route")
        if raw_default_route is not None
        else None
    )

    normalized = {
        "harnesses": harnesses,
        "models": models,
        "stage_routes": stage_routes,
        "default_route": default_route,
    }

    try:
        serialized = json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RoutingConfigError(
            f"Routing config must be strictly JSON serializable: {exc}"
        ) from exc

    return json.loads(serialized)


class ModelRouter:
    """Deterministic stage-to-(harness, model) routing policy."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self._config = validate_routing_config(config)

    def list_available_harnesses(self) -> list[str]:
        """Return sorted IDs of available harnesses."""

        return sorted(
            harness_id
            for harness_id, entry in self._config["harnesses"].items()
            if entry["available"]
        )

    def list_available_models(self) -> list[str]:
        """Return sorted IDs of available models."""

        return sorted(
            model_id
            for model_id, entry in self._config["models"].items()
            if entry["available"]
        )

    def route_stage(self, stage: str) -> dict[str, Any]:
        """Resolve a build stage to a validated, available (harness, model) pair."""

        if not _is_non_empty_string(stage):
            raise RoutingValidationError("stage must be a non-empty string.")

        stage_routes = self._config["stage_routes"]
        if stage in stage_routes:
            route = stage_routes[stage]
            route_source = "stage_route"
        elif self._config["default_route"] is not None:
            route = self._config["default_route"]
            route_source = "default_route"
        else:
            raise RouteNotFoundError(
                f"No route configured for stage {stage!r}."
            )

        harness_id = route["harness"]
        model_id = route["model"]

        harness_entry = self._config["harnesses"].get(harness_id)
        if harness_entry is None or not harness_entry["available"]:
            raise RoutingUnavailableError(
                f"Harness {harness_id!r} for stage {stage!r} is unavailable."
            )

        model_entry = self._config["models"].get(model_id)
        if model_entry is None or not model_entry["available"]:
            raise RoutingUnavailableError(
                f"Model {model_id!r} for stage {stage!r} is unavailable."
            )

        supported_models = harness_entry.get("models")
        if supported_models is not None and model_id not in supported_models:
            raise RoutingUnavailableError(
                f"Model {model_id!r} is not supported by harness {harness_id!r}."
            )

        return {
            "stage": stage,
            "harness": harness_id,
            "model": model_id,
            "route_source": route_source,
        }


def route_stage(stage: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate config and deterministically route a single stage."""

    return ModelRouter(config).route_stage(stage)
