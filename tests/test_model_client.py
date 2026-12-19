import json
import logging
import threading

import httpx
import pytest

from app.config import load_runtime_config
from app.services.model_client import (
    HttpRequestSpec,
    HttpResponseData,
    ModelAdapterNotConfiguredError,
    ModelBudgetExceededError,
    ModelClient,
    ModelConfigError,
    ModelProviderAdapter,
    ModelRequest,
    ModelRequestConflictError,
    ModelRequestError,
    ModelResponse,
    ModelResponseError,
    ModelTransportError,
    ProviderRegistration,
    validate_model_response,
)
from app.services.runtime_state import BudgetExceededError, BudgetTracker


def _make_mock_adapter(
    *,
    path_suffix: str = "/custom-provider-endpoint",
    auth_header: str = "x-custom-auth",
    force_cost: float | None = None,
    force_cost_present: bool = True,
) -> ModelProviderAdapter:
    """Test-only adapter demonstrating caller-injected paths and headers."""

    def build_request(
        request: ModelRequest,
        *,
        base_url: str,
        api_key: str | None,
    ) -> HttpRequestSpec:
        headers = {"content-type": "application/json"}
        if api_key:
            headers[auth_header] = api_key
        return HttpRequestSpec(
            method="POST",
            url=base_url.rstrip("/") + path_suffix,
            headers=headers,
            json_body={
                "model": request.model,
                "messages": list(request.messages),
                **dict(request.extra_params),
            },
        )

    def parse_response(
        response: HttpResponseData,
        *,
        request: ModelRequest,
    ) -> dict:
        data = response.json()
        out = {
            "provider": request.provider,
            "model": data.get("model", request.model),
            "content": data["text"],
            "input_tokens": data["usage"]["in"],
            "output_tokens": data["usage"]["out"],
            "total_tokens": data["usage"].get("total"),
            "stop_reason": data.get("stop_reason"),
        }
        if force_cost_present:
            if force_cost is not None:
                out["cost_usd"] = force_cost
            elif "cost_usd" in data:
                out["cost_usd"] = data["cost_usd"]
        if "cost_source" in data:
            out["cost_source"] = data["cost_source"]
        return out

    return ModelProviderAdapter(
        build_request=build_request,
        parse_response=parse_response,
    )


def _mock_client_factory(handler):
    transport = httpx.MockTransport(handler)
    return lambda: httpx.Client(transport=transport)


def test_fails_closed_for_unconfigured_provider_missing_url_and_bad_requests():
    client = ModelClient(providers={})

    req = ModelRequest(
        request_id="req-unconf-1",
        provider="custom-ai",
        model="m-1",
        messages=[{"role": "user", "content": "Hello"}],
    )
    with pytest.raises(ModelAdapterNotConfiguredError):
        client.invoke(req)

    client_no_url = ModelClient(
        providers={
            "custom-ai": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url=None,
                api_key="test-key-1",
            )
        }
    )
    with pytest.raises(ModelConfigError):
        client_no_url.invoke(req)

    for bad_req_kwargs in (
        {"request_id": " ", "provider": "p", "model": "m", "messages": [{"role": "user", "content": "x"}]},
        {"request_id": "r1", "provider": "", "model": "m", "messages": [{"role": "user", "content": "x"}]},
        {"request_id": "r1", "provider": "p", "model": "m\n", "messages": [{"role": "user", "content": "x"}]},
        {"request_id": "r1", "provider": "p", "model": "m", "messages": []},
        {"request_id": "r1", "provider": "p", "model": "m", "messages": [{"role": "user", "content": "a\x00b"}]},
        {"request_id": "r1", "provider": "p", "model": "m", "messages": [{"role": "user", "content": "x"}], "estimated_cost_usd": -0.1},
        {"request_id": "r1", "provider": "p", "model": "m", "messages": [{"role": "user", "content": "x"}], "estimated_cost_usd": True},
        {"request_id": "r1", "provider": "p", "model": "m", "messages": [{"role": "user", "content": "x"}], "extra_params": {"api_key": "nope"}},
    ):
        with pytest.raises(ModelRequestError):
            ModelRequest(**bad_req_kwargs)


def test_configurable_adapter_executes_mock_http_and_normalizes_response():
    seen_requests = []

    def handler(http_req: httpx.Request) -> httpx.Response:
        seen_requests.append(
            (
                http_req.method,
                str(http_req.url),
                dict(http_req.headers),
                json.loads(http_req.content.decode("utf-8")),
            )
        )
        return httpx.Response(
            200,
            json={
                "model": "model-v1",
                "text": "Normalized answer",
                "usage": {"in": 120, "out": 30, "total": 150},
                "cost_usd": 0.0045,
                "cost_source": "header",
                "stop_reason": "end_turn",
            },
        )

    synthetic_key = "test-model-secret-xyz"
    cfg = load_runtime_config(
        {
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://proxy.example.com/custom-prefix",
            "SIMHOURS_MODEL_API_KEY": synthetic_key,
            "SIMHOURS_BUDGET_USD": "1.00",
        }
    )

    client = ModelClient.from_runtime_config(
        cfg,
        providers={
            "openai": ProviderRegistration(
                adapter=_make_mock_adapter(
                    path_suffix="/gateway-call",
                    auth_header="x-gateway-token",
                )
            )
        },
        http_client_factory=_mock_client_factory(handler),
    )

    req = ModelRequest(
        request_id="req-ok-1",
        provider="openai",
        model="model-v1",
        messages=[{"role": "user", "content": "Summarize brief"}],
        order_id="ord-100",
        estimated_cost_usd=0.01,
    )
    resp = client.invoke(req)

    assert isinstance(resp, ModelResponse)
    assert resp.to_dict() == {
        "provider": "openai",
        "model": "model-v1",
        "content": "Normalized answer",
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
        "cost_usd": 0.0045,
        "cost_source": "header",
        "stop_reason": "end_turn",
    }
    assert len(seen_requests) == 1
    method, url, headers, body = seen_requests[0]
    assert method == "POST"
    assert url == "https://proxy.example.com/custom-prefix/gateway-call"
    assert headers["x-gateway-token"] == synthetic_key
    assert body["model"] == "model-v1"
    assert client.budget_tracker is not None
    assert client.budget_tracker.spent_usd == pytest.approx(0.0045)
    assert client.budget_tracker.remaining_usd == pytest.approx(0.9955)


def test_idempotency_prevents_second_http_call_and_budget_charge():
    http_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "m-1",
                "text": "Once only",
                "usage": {"in": 10, "out": 5, "total": 15},
                "cost_usd": 0.25,
            },
        )

    tracker = BudgetTracker(budget_usd=1.00)
    client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://proxy.example.com",
                api_key="key-idemp",
            )
        },
        budget_tracker=tracker,
        http_client_factory=_mock_client_factory(handler),
    )

    req = ModelRequest(
        request_id="req-dup-1",
        provider="p",
        model="m-1",
        messages=[{"role": "user", "content": "Run once"}],
        order_id="ord-1",
        estimated_cost_usd=0.30,
    )

    first = client.invoke(req)
    second = client.invoke(req)
    assert first == second
    assert http_calls == 1
    assert tracker.spent_usd == pytest.approx(0.25)
    assert tracker.reserved_usd == 0.0

    # Conflicting reuse of same request_id rejects before HTTP dispatch or budget reserve.
    conflicting = ModelRequest(
        request_id="req-dup-1",
        provider="p",
        model="m-1",
        messages=[{"role": "user", "content": "MODIFIED PROMPT"}],
        order_id="ord-1",
        estimated_cost_usd=0.30,
    )
    with pytest.raises(ModelRequestConflictError):
        client.invoke(conflicting)
    assert http_calls == 1
    assert tracker.spent_usd == pytest.approx(0.25)


def test_concurrent_identical_requests_dispatch_single_http_call():
    http_calls = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(6)

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        with count_lock:
            http_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "m-1",
                "text": "Shared",
                "usage": {"in": 10, "out": 10},
                "cost_usd": 0.10,
            },
        )

    tracker = BudgetTracker(budget_usd=0.50)
    client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://proxy.example.com",
            )
        },
        budget_tracker=tracker,
        http_client_factory=_mock_client_factory(handler),
    )

    req = ModelRequest(
        request_id="req-conc-same-id",
        provider="p",
        model="m-1",
        messages=[{"role": "user", "content": "Hi"}],
        estimated_cost_usd=0.10,
    )
    results = []
    res_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        out = client.invoke(req)
        with res_lock:
            results.append(out)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 6
    assert all(r == results[0] for r in results)
    assert http_calls == 1
    assert tracker.spent_usd == pytest.approx(0.10)


def test_unknown_cost_is_never_converted_to_zero():
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "m-1",
                "text": "No cost returned",
                "usage": {"in": 25, "out": 25, "total": 50},
            },
        )

    # 1. With BudgetTracker active, missing cost fails closed and releases reservation.
    tracker = BudgetTracker(budget_usd=1.00)
    strict_client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(force_cost_present=False),
                base_url="https://proxy.example.com",
            )
        },
        budget_tracker=tracker,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=True,
    )
    with pytest.raises(ModelResponseError, match="0\\.0"):
        strict_client.invoke(
            ModelRequest(
                request_id="req-no-cost-strict",
                provider="p",
                model="m-1",
                messages=[{"role": "user", "content": "Hi"}],
                estimated_cost_usd=0.20,
            )
        )
    assert tracker.reserved_usd == 0.0
    assert tracker.spent_usd == 0.0
    assert tracker.remaining_usd == pytest.approx(1.00)

    # 2. When explicitly allowed without budget commit, cost_usd stays None (never 0.0).
    permissive_client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(force_cost_present=False),
                base_url="https://proxy.example.com",
            )
        },
        budget_tracker=None,
        http_client_factory=_mock_client_factory(handler),
        require_actual_cost=False,
    )
    resp = permissive_client.invoke(
        ModelRequest(
            request_id="req-no-cost-none",
            provider="p",
            model="m-1",
            messages=[{"role": "user", "content": "Hi"}],
        )
    )
    assert resp.cost_usd is None
    assert resp.cost_source == "unknown"
    assert resp.to_dict()["cost_usd"] is None

    # 3. Direct calculator supplies cost when provider omits it.
    calculated = validate_model_response(
        {
            "provider": "p",
            "model": "m-1",
            "content": "Calculated",
            "input_tokens": 100,
            "output_tokens": 50,
        },
        cost_calculator=lambda _prov, _mod, _in, _out: 0.015,
    )
    assert calculated.cost_usd == 0.015
    assert calculated.cost_source == "calculator"


def test_budget_enforcement_releases_on_http_error_and_allows_safe_retry():
    calls = 0

    def flaky_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="Temporary upstream outage")
        return httpx.Response(
            200,
            json={
                "model": "m-1",
                "text": "Recovered",
                "usage": {"in": 10, "out": 20, "total": 30},
                "cost_usd": 0.12,
            },
        )

    tracker = BudgetTracker(budget_usd=0.50)
    client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://proxy.example.com",
            )
        },
        budget_tracker=tracker,
        http_client_factory=_mock_client_factory(flaky_handler),
    )

    # Enforced budget requires explicit estimated_cost_usd.
    with pytest.raises(ModelRequestError, match="estimated_cost_usd"):
        client.invoke(
            ModelRequest(
                request_id="req-no-est",
                provider="p",
                model="m-1",
                messages=[{"role": "user", "content": "Hi"}],
            )
        )

    # Exceeding budget blocks before HTTP dispatch.
    with pytest.raises(ModelBudgetExceededError) as exc_info:
        client.invoke(
            ModelRequest(
                request_id="req-over-budget",
                provider="p",
                model="m-1",
                messages=[{"role": "user", "content": "Hi"}],
                estimated_cost_usd=0.75,
            )
        )
    assert isinstance(exc_info.value, BudgetExceededError)
    assert calls == 0

    # Transient 503 failure releases reservation cleanly.
    retry_req = ModelRequest(
        request_id="req-flaky-1",
        provider="p",
        model="m-1",
        messages=[{"role": "user", "content": "Retry me"}],
        estimated_cost_usd=0.20,
    )
    with pytest.raises(ModelTransportError) as transport_err:
        client.invoke(retry_req)
    assert transport_err.value.status_code == 503
    assert tracker.reserved_usd == 0.0
    assert tracker.spent_usd == 0.0

    # Retry of same request_id after failure succeeds and commits once.
    recovered = client.invoke(retry_req)
    assert recovered.content == "Recovered"
    assert tracker.spent_usd == pytest.approx(0.12)
    assert tracker.remaining_usd == pytest.approx(0.38)


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not-a-mapping",
        {"provider": "p", "model": "m", "content": None, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.1},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": True, "output_tokens": 1, "cost_usd": 0.1},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 1, "output_tokens": -1, "cost_usd": 0.1},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 2, "output_tokens": 3, "total_tokens": 99, "cost_usd": 0.1},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 1, "output_tokens": 1, "cost_usd": True},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 1, "output_tokens": 1, "cost_usd": float("nan")},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 1, "output_tokens": 1, "cost_usd": -0.01},
        {"provider": "p", "model": "m", "content": "bad\x00nul", "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.1},
        {"provider": "p", "model": "m", "content": "ok", "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.1, "api_key": "leaked"},
    ],
)
def test_strict_response_validation_rejects_malformed_and_secret_bearing_payloads(
    bad_raw,
):
    with pytest.raises(ModelResponseError):
        validate_model_response(bad_raw)


def test_secret_redaction_across_repr_http_error_bodies_and_nested_exceptions(
    caplog,
):
    raw_api_key = "custom-gw-secret-value-777"
    extra_bearer = "sk-nested-bearer-secret-888"

    def error_body_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": (
                    f"Unauthorized: Authorization: Bearer {extra_bearer}; "
                    f'"x-api-key": "{raw_api_key}"'
                )
            },
        )

    reg = ProviderRegistration(
        adapter=_make_mock_adapter(),
        base_url="https://proxy.example.com",
        api_key=raw_api_key,
    )
    client = ModelClient(
        providers={"p": reg},
        http_client_factory=_mock_client_factory(error_body_handler),
        require_actual_cost=False,
    )

    assert raw_api_key not in repr(reg)
    assert raw_api_key not in str(reg)
    assert raw_api_key not in repr(client)
    assert raw_api_key not in str(client)

    with caplog.at_level(logging.INFO):
        logging.getLogger("test.model_client").info("Using %s / %s", reg, client)
        with pytest.raises(ModelTransportError) as http_exc:
            client.invoke(
                ModelRequest(
                    request_id="req-401",
                    provider="p",
                    model="m-1",
                    messages=[{"role": "user", "content": "Hi"}],
                )
            )

    err_msg = str(http_exc.value)
    assert "HTTP 401" in err_msg
    assert raw_api_key not in err_msg
    assert extra_bearer not in err_msg
    assert "[REDACTED]" in err_msg
    assert raw_api_key not in caplog.text

    # Nested transport exceptions and ExceptionGroups also scrub secrets.
    def nested_crashing_client():
        class _BoomClient:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def request(self, **kwargs):
                try:
                    raise OSError(f"Socket drop with x-api-key={raw_api_key}")
                except OSError as inner:
                    raise RuntimeError(
                        f"Proxy failed for Authorization: Bearer {extra_bearer}"
                    ) from inner

        return _BoomClient()

    crashing_client = ModelClient(
        providers={"p": reg},
        http_client_factory=nested_crashing_client,
        require_actual_cost=False,
    )
    with pytest.raises(ModelTransportError) as nested_exc:
        crashing_client.invoke(
            ModelRequest(
                request_id="req-nested-err",
                provider="p",
                model="m-1",
                messages=[{"role": "user", "content": "Hi"}],
            )
        )

    nested_msg = str(nested_exc.value)
    assert raw_api_key not in nested_msg
    assert extra_bearer not in nested_msg
    assert "OSError:" in nested_msg
    assert "[REDACTED]" in nested_msg


def test_model_client_retries_transient_503_with_single_budget_and_stops_on_401_403():
    from app.services.model_client import ModelAuthError

    calls = 0

    def _flaky_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "0"},
                text="Transient 503",
            )
        if calls == 2:
            return httpx.Response(
                200,
                json={
                    "model": "m-1",
                    "text": "Recovered cleanly",
                    "usage": {"in": 10, "out": 15, "total": 25},
                    "cost_usd": 0.05,
                },
            )
        return httpx.Response(401, text="Unauthorized sk-secret-should-redact")

    tracker = BudgetTracker(budget_usd=0.50)
    client = ModelClient(
        providers={
            "p": ProviderRegistration(
                adapter=_make_mock_adapter(),
                base_url="https://proxy.example.com",
                api_key="sk-secret-should-redact",
            )
        },
        budget_tracker=tracker,
        http_client_factory=_mock_client_factory(_flaky_handler),
        max_transient_retries=2,
        retry_base_delay_s=0.0,
        retry_max_delay_s=0.0,
    )

    resp = client.invoke(
        ModelRequest(
            request_id="req-transient-1",
            provider="p",
            model="m-1",
            messages=[{"role": "user", "content": "Hello"}],
            estimated_cost_usd=0.10,
        )
    )
    assert resp.content == "Recovered cleanly"
    assert calls == 2
    assert tracker.spent_usd == pytest.approx(0.05)
    assert tracker.reserved_usd == pytest.approx(0.0)

    # HTTP 401/403 raises ModelAuthError immediately without retrying and releases reservation.
    calls_before_auth = calls
    with pytest.raises(ModelAuthError) as auth_err:
        client.invoke(
            ModelRequest(
                request_id="req-auth-401",
                provider="p",
                model="m-1",
                messages=[{"role": "user", "content": "Hello"}],
                estimated_cost_usd=0.10,
            )
        )
    assert auth_err.value.status_code == 401
    assert calls == calls_before_auth + 1
    assert "sk-secret-should-redact" not in str(auth_err.value)
    assert tracker.reserved_usd == pytest.approx(0.0)
    assert tracker.spent_usd == pytest.approx(0.05)
