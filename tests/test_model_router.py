import copy

import pytest

from app.policies.build_ledger import create_build_record, validate_build_record
from app.policies.model_router import (
    ModelRouter,
    RouteNotFoundError,
    RoutingConfigError,
    RoutingUnavailableError,
    RoutingValidationError,
    route_stage,
    validate_routing_config,
)


def _sample_config():
    return {
        "harnesses": {
            "opencode": {
                "available": True,
                "models": ["gemini-pro", "claude-sonnet"],
            },
            "codex-cli": {
                "available": True,
                "models": ["gpt-5"],
            },
            "disabled-harness": {
                "available": False,
                "models": ["gpt-5"],
            },
        },
        "models": {
            "gemini-pro": {"available": True},
            "claude-sonnet": {"available": True},
            "gpt-5": {"available": True},
            "disabled-model": {"available": False},
        },
        "stage_routes": {
            "analyse": {"harness": "opencode", "model": "gemini-pro"},
            "plan": {"harness": "opencode", "model": "claude-sonnet"},
            "implement": {"harness": "codex-cli", "model": "gpt-5"},
            "evaluate": {"harness": "opencode", "model": "claude-sonnet"},
        },
        "default_route": None,
    }


@pytest.mark.parametrize(
    "stage,expected_harness,expected_model",
    [
        ("analyse", "opencode", "gemini-pro"),
        ("plan", "opencode", "claude-sonnet"),
        ("implement", "codex-cli", "gpt-5"),
        ("evaluate", "opencode", "claude-sonnet"),
    ],
)
def test_deterministic_routing_for_example_stages(
    stage,
    expected_harness,
    expected_model,
):
    router = ModelRouter(_sample_config())

    first = router.route_stage(stage)
    second = route_stage(stage, _sample_config())

    expected = {
        "stage": stage,
        "harness": expected_harness,
        "model": expected_model,
        "route_source": "stage_route",
    }
    assert first == expected
    assert second == expected


def test_list_available_harnesses_and_models():
    router = ModelRouter(_sample_config())

    assert router.list_available_harnesses() == ["codex-cli", "opencode"]
    assert router.list_available_models() == [
        "claude-sonnet",
        "gemini-pro",
        "gpt-5",
    ]


def test_custom_stage_routing_and_default_route_fallback():
    config = _sample_config()
    config["stage_routes"]["security_review"] = {
        "harness": "opencode",
        "model": "claude-sonnet",
    }
    config["default_route"] = {
        "harness": "codex-cli",
        "model": "gpt-5",
    }
    router = ModelRouter(config)

    assert router.route_stage("security_review") == {
        "stage": "security_review",
        "harness": "opencode",
        "model": "claude-sonnet",
        "route_source": "stage_route",
    }
    assert router.route_stage("triage") == {
        "stage": "triage",
        "harness": "codex-cli",
        "model": "gpt-5",
        "route_source": "default_route",
    }


def test_missing_route_without_default_raises_route_not_found():
    router = ModelRouter(_sample_config())

    with pytest.raises(RouteNotFoundError):
        router.route_stage("unmapped_stage")


@pytest.mark.parametrize("bad_stage", ["", "   ", "\t\n", None, 123, ["plan"]])
def test_invalid_stage_inputs_raise_routing_validation_error(bad_stage):
    router = ModelRouter(_sample_config())

    with pytest.raises(RoutingValidationError):
        router.route_stage(bad_stage)


def test_missing_and_unavailable_harnesses_raise_routing_unavailable():
    config = _sample_config()
    config["stage_routes"]["missing_h"] = {
        "harness": "nonexistent-harness",
        "model": "gpt-5",
    }
    config["stage_routes"]["disabled_h"] = {
        "harness": "disabled-harness",
        "model": "gpt-5",
    }

    router = ModelRouter(config)

    with pytest.raises(RoutingUnavailableError):
        router.route_stage("missing_h")

    with pytest.raises(RoutingUnavailableError):
        router.route_stage("disabled_h")


def test_missing_and_unavailable_models_raise_routing_unavailable():
    config = _sample_config()
    config["stage_routes"]["missing_m"] = {
        "harness": "codex-cli",
        "model": "nonexistent-model",
    }
    config["stage_routes"]["disabled_m"] = {
        "harness": "codex-cli",
        "model": "disabled-model",
    }
    config["harnesses"]["codex-cli"]["models"].append("disabled-model")

    router = ModelRouter(config)

    with pytest.raises(RoutingUnavailableError):
        router.route_stage("missing_m")

    with pytest.raises(RoutingUnavailableError):
        router.route_stage("disabled_m")


def test_unsupported_model_for_harness_raises_routing_unavailable():
    config = _sample_config()
    # gpt-5 is globally available, but not in opencode's supported models list.
    config["stage_routes"]["mismatch"] = {
        "harness": "opencode",
        "model": "gpt-5",
    }
    router = ModelRouter(config)

    with pytest.raises(RoutingUnavailableError):
        router.route_stage("mismatch")

    # A harness without a "models" allowlist allows any available model.
    config["harnesses"]["flexible"] = {"available": True}
    config["stage_routes"]["flex_stage"] = {
        "harness": "flexible",
        "model": "gpt-5",
    }
    flex_router = ModelRouter(config)
    assert flex_router.route_stage("flex_stage")["harness"] == "flexible"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: "not-a-dict",
        lambda c: {k: v for k, v in c.items() if k != "harnesses"},
        lambda c: {k: v for k, v in c.items() if k != "models"},
        lambda c: {k: v for k, v in c.items() if k != "stage_routes"},
        lambda c: {**c, "extra_key": {}},
        lambda c: {**c, "harnesses": "bad"},
        lambda c: {**c, "harnesses": {"   ": {"available": True}}},
        lambda c: {**c, "harnesses": {"h": {"available": True, "models": "gpt-5"}}},
        lambda c: {**c, "harnesses": {"h": {"available": True, "models": [""]}}},
        lambda c: {**c, "models": "bad"},
        lambda c: {**c, "models": {"": {"available": True}}},
        lambda c: {**c, "stage_routes": "bad"},
        lambda c: {**c, "stage_routes": {"   ": {"harness": "opencode", "model": "gpt-5"}}},
        lambda c: {**c, "stage_routes": {"analyse": {"harness": "", "model": "gpt-5"}}},
        lambda c: {**c, "stage_routes": {"analyse": {"harness": "opencode", "model": "  "}}},
        lambda c: {**c, "default_route": {"harness": "opencode"}},
    ],
)
def test_invalid_config_structure_and_identifiers_rejected(mutator):
    bad_config = mutator(_sample_config())

    with pytest.raises(RoutingConfigError):
        validate_routing_config(bad_config)


@pytest.mark.parametrize("bad_available", [1, 0, "true", None, []])
def test_invalid_available_types_rejected(bad_available):
    cfg_harness = _sample_config()
    cfg_harness["harnesses"]["opencode"]["available"] = bad_available
    with pytest.raises(RoutingConfigError):
        validate_routing_config(cfg_harness)

    cfg_model = _sample_config()
    cfg_model["models"]["gpt-5"]["available"] = bad_available
    with pytest.raises(RoutingConfigError):
        validate_routing_config(cfg_model)


@pytest.mark.parametrize(
    "secret_key",
    [
        "model_gateway",
        "api_key",
        "oauth_client_secret",
        "github_pat",
        "service_api_key",
        "access_token",
        "db_password",
        "relay_key",
        "credentials",
    ],
)
def test_rejects_nested_forbidden_secret_and_runtime_keys(secret_key):
    config = _sample_config()
    config["harnesses"]["opencode"][secret_key] = "secret-value"

    with pytest.raises(RoutingConfigError):
        validate_routing_config(config)


def test_rejects_non_json_values_and_non_finite_numbers():
    config_obj = _sample_config()
    config_obj["harnesses"]["opencode"]["models"].append(object())
    with pytest.raises(RoutingConfigError):
        validate_routing_config(config_obj)

    config_nan = _sample_config()
    config_nan["harnesses"]["opencode"]["models"].append(float("nan"))
    with pytest.raises(RoutingConfigError):
        validate_routing_config(config_nan)


def test_config_and_decision_copy_isolation():
    config = _sample_config()
    original_snapshot = copy.deepcopy(config)
    router = ModelRouter(config)

    # Mutating caller's config after initialization must not affect router.
    config["stage_routes"]["implement"]["harness"] = "disabled-harness"
    config["harnesses"]["codex-cli"]["available"] = False

    decision = router.route_stage("implement")
    assert decision == {
        "stage": "implement",
        "harness": "codex-cli",
        "model": "gpt-5",
        "route_source": "stage_route",
    }

    # Mutating returned decision must not affect subsequent calls.
    decision["harness"] = "tampered"
    assert router.route_stage("implement")["harness"] == "codex-cli"
    assert validate_routing_config(original_snapshot) == original_snapshot


def test_decision_compatible_with_build_ledger():
    router = ModelRouter(_sample_config())
    decision = router.route_stage("implement")

    record = create_build_record(
        product="prod-001",
        order_id="order-001",
        stage=decision["stage"],
        harness=decision["harness"],
        model=decision["model"],
        tokens=800,
        cost=0.04,
        virtual_now="2026-12-16T10:00:00Z",
        outcome="passed",
        commit="a1b2c3d",
    )

    assert validate_build_record(record) == record
    assert record["stage"] == "implement"
    assert record["harness"] == "codex-cli"
    assert record["model"] == "gpt-5"
