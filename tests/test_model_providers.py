from __future__ import annotations

import json

import httpx
import pytest

from app.config import load_runtime_config
from app.services.model_client import (
    ModelBudgetExceededError,
    ModelClient,
    ModelConfigError,
    ModelRequest,
    ModelTransportError,
)
from app.services.model_providers import (
    build_anthropic_provider_adapter,
    build_openai_provider_adapter,
    build_runtime_providers,
    make_token_rate_cost_calculator,
)
from app.services.runtime_state import BudgetTracker


def _mock_client_factory(handler):
    transport = httpx.MockTransport(handler)
    return lambda: httpx.Client(transport=transport)


def test_openai_provider_adapter_request_response_and_secret_redaction():
    captured: list[dict] = []
    secret_key = "sk-openai-test-secret-999"

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(req.url),
                "auth": req.headers.get("authorization"),
                "body": json.loads(req.content.decode("utf-8")),
            }
        )
        if req.headers.get("authorization") == f"Bearer {secret_key}" and "fail" in str(req.url):
            return httpx.Response(401, text=f"bad key {secret_key}")
        return httpx.Response(
            200,
            json={
                "model": "gpt-5",
                "choices": [{"message": {"content": '{"outcome": "passed"}'}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 40,
                    "total_tokens": 160,
                },
            },
        )

    cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://api.openai.test/v1",
            "SIMHOURS_MODEL_API_KEY": secret_key,
            "SIMHOURS_BUDGET_USD": "5.0",
        }
    )
    providers = build_runtime_providers(cfg)
    assert set(providers.keys()) == {"openai"}

    calc = make_token_rate_cost_calculator(
        {"openai:gpt-5": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 8.0}}
    )
    budget = BudgetTracker(budget_usd=5.0)
    client = ModelClient.from_runtime_config(
        cfg,
        providers=providers,
        budget_tracker=budget,
        cost_calculator=calc,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=True,
    )

    resp = client.invoke(
        ModelRequest(
            request_id="req-oai-1",
            provider="openai",
            model="gpt-5",
            messages=(
                {"role": "system", "content": "Be strict."},
                {"role": "user", "content": "Check policy"},
            ),
            estimated_cost_usd=0.01,
            extra_params={"temperature": 0},
        )
    )
    assert captured[0]["url"] == "https://api.openai.test/v1/chat/completions"
    assert captured[0]["auth"] == f"Bearer {secret_key}"
    assert captured[0]["body"]["temperature"] == 0
    assert resp.content == '{"outcome": "passed"}'
    assert resp.input_tokens == 120
    assert resp.output_tokens == 40
    assert resp.total_tokens == 160
    # 120 * 2/1e6 + 40 * 8/1e6 = 0.00024 + 0.00032 = 0.00056
    assert resp.cost_usd == pytest.approx(0.00056)

    # Error response must redact secret key completely.
    fail_cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://api.openai.test/fail",
            "SIMHOURS_MODEL_API_KEY": secret_key,
        }
    )
    fail_client = ModelClient.from_runtime_config(
        fail_cfg,
        providers=build_runtime_providers(fail_cfg),
        http_client_factory=_mock_client_factory(handler),
    )
    with pytest.raises(ModelTransportError) as exc_info:
        fail_client.invoke(
            ModelRequest(
                request_id="req-oai-fail",
                provider="openai",
                model="gpt-5",
                messages=({"role": "user", "content": "hi"},),
                estimated_cost_usd=0.01,
            )
        )
    assert secret_key not in str(exc_info.value)


def test_anthropic_provider_adapter_extracts_system_and_blocks():
    captured: list[dict] = []
    secret_key = "sk-ant-test-secret-777"

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(req.url),
                "x_api_key": req.headers.get("x-api-key"),
                "version": req.headers.get("anthropic-version"),
                "body": json.loads(req.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet",
                "content": [
                    {"type": "text", "text": '{"outcome": "passed",'},
                    {"type": "text", "text": ' "summary": "ok"}'},
                ],
                "usage": {"input_tokens": 500, "output_tokens": 100},
            },
        )

    cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_ANTHROPIC_BASE_URL": "https://api.anthropic.test/v1",
            "SIMHOURS_MODEL_API_KEY": secret_key,
            "SIMHOURS_BUDGET_USD": "2.0",
        }
    )
    providers = build_runtime_providers(cfg)
    assert set(providers.keys()) == {"anthropic"}

    calc = make_token_rate_cost_calculator(
        {"anthropic:claude-sonnet": {"input_per_1m_usd": 3.0, "output_per_1m_usd": 15.0}}
    )
    client = ModelClient.from_runtime_config(
        cfg,
        providers=providers,
        cost_calculator=calc,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=True,
    )
    resp = client.invoke(
        ModelRequest(
            request_id="req-ant-1",
            provider="anthropic",
            model="claude-sonnet",
            messages=(
                {"role": "system", "content": "System instruction"},
                {"role": "user", "content": "User prompt"},
            ),
            estimated_cost_usd=0.05,
        )
    )
    assert captured[0]["url"] == "https://api.anthropic.test/v1/messages"
    assert captured[0]["x_api_key"] == secret_key
    assert captured[0]["version"] == "2023-06-01"
    assert captured[0]["body"]["system"] == "System instruction"
    assert captured[0]["body"]["messages"] == [{"role": "user", "content": "User prompt"}]
    assert "outcome" in resp.content
    assert resp.total_tokens == 600
    assert resp.cost_usd == pytest.approx(0.003)


def test_unconfigured_providers_and_unlisted_pricing_fail_closed():
    empty_cfg = load_runtime_config(env={})
    assert build_runtime_providers(empty_cfg) == {}

    calc = make_token_rate_cost_calculator(
        {"openai:gpt-5": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 2.0}}
    )
    assert calc("openai", "unknown-model", 1000, 500) is None

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "unpriced-model",
                "choices": [{"message": {"content": '{"outcome": "passed"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://api.openai.test/v1",
            "SIMHOURS_MODEL_API_KEY": "sk-test-000",
        }
    )
    strict_client = ModelClient.from_runtime_config(
        cfg,
        providers=build_runtime_providers(cfg),
        cost_calculator=calc,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=True,
    )
    with pytest.raises(Exception, match="actual cost_usd"):
        strict_client.invoke(
            ModelRequest(
                request_id="req-unpriced",
                provider="openai",
                model="unpriced-model",
                messages=({"role": "user", "content": "hi"},),
                estimated_cost_usd=0.01,
            )
        )

    with pytest.raises(ModelConfigError):
        build_openai_provider_adapter(path_suffix="no-leading-slash")
    with pytest.raises(ModelConfigError):
        build_anthropic_provider_adapter(default_max_tokens=0)
    with pytest.raises(ModelConfigError):
        make_token_rate_cost_calculator({"openai:m": {"input_per_1m_usd": -1, "output_per_1m_usd": 1}})

    # Also verify budget limit enforced cleanly when estimated_cost exceeds budget.
    tiny_budget_client = ModelClient.from_runtime_config(
        load_runtime_config(
            env={
                "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://api.openai.test/v1",
                "SIMHOURS_MODEL_API_KEY": "sk-test-000",
                "SIMHOURS_BUDGET_USD": "0.01",
            }
        ),
        providers=build_runtime_providers(cfg),
        cost_calculator=calc,
        http_client_factory=_mock_client_factory(handler),
    )
    with pytest.raises(ModelBudgetExceededError):
        tiny_budget_client.invoke(
            ModelRequest(
                request_id="req-over-budget",
                provider="openai",
                model="gpt-5",
                messages=({"role": "user", "content": "hi"},),
                estimated_cost_usd=0.05,
            )
        )


def test_single_model_routing_and_conservative_cost_estimation_openrouter():
    from app.policies.model_router import ModelRouter
    from app.services.model_providers import (
        DEFAULT_PINNED_HARNESS_ID,
        build_single_model_routing_config,
        build_single_provider_mapping,
        make_conservative_cost_estimator,
    )

    routing = build_single_model_routing_config("openai/gpt-4o-mini")
    router = ModelRouter(routing)
    for stage in ("analyse", "plan", "implement", "evaluate"):
        dec = router.route_stage(stage)
        assert dec["harness"] == DEFAULT_PINNED_HARNESS_ID
        assert dec["model"] == "openai/gpt-4o-mini"

    mapping = build_single_provider_mapping()
    assert mapping == {DEFAULT_PINNED_HARNESS_ID: "openai"}

    # Requires API key to build active runtime providers (fails closed when missing).
    no_key_cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
        }
    )
    assert build_runtime_providers(no_key_cfg) == {}

    # Conservative estimator reserves upper bound using prompt bytes + max_output_tokens.
    estimator = make_conservative_cost_estimator(
        input_usd_per_1m=0.15,
        output_usd_per_1m=0.60,
        max_output_tokens=2048,
    )
    msgs = (
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello " * 100},
    )
    est = estimator({"messages": msgs})
    # Output ceiling alone: 2048 * 0.60 / 1e6 = 0.0012288 USD; total est must exceed that.
    assert est > (2048 * 0.60 / 1_000_000.0)
    with pytest.raises(ModelConfigError):
        estimator({})

    # End-to-end budget reservation settles exclusively to OpenRouter usage.cost (no double count).
    cfg = load_runtime_config(
        env={
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": "sk-or-v1-test-000",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
        }
    )
    budget = BudgetTracker.from_config(cfg)
    seen_bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [{"message": {"content": '{"outcome": "passed"}'}}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70,
                    "cost": 0.00012,
                },
            },
        )

    client = ModelClient.from_runtime_config(
        cfg,
        providers=build_runtime_providers(cfg),
        budget_tracker=budget,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=True,
    )
    resp = client.invoke(
        ModelRequest(
            request_id="req-or-1",
            provider="openai",
            model="openai/gpt-4o-mini",
            messages=msgs,
            order_id="ord-1",
            estimated_cost_usd=est,
            extra_params={"response_format": {"type": "json_object"}},
        )
    )
    assert seen_bodies[0]["max_tokens"] == 2048
    assert seen_bodies[0]["response_format"] == {"type": "json_object"}
    assert resp.cost_usd == pytest.approx(0.00012)
    assert resp.cost_source == "provider_response"
    assert budget.reserved_usd == 0.0
    assert budget.spent_usd == pytest.approx(0.00012)
    assert budget.remaining_usd == pytest.approx(2.50 - 0.00012)
