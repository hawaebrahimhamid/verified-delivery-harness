"""Standard OpenAI & Anthropic ModelProviderAdapter builders (no hardcoded pricing)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from decimal import Decimal, ROUND_UP
from typing import Any

from app.config import RuntimeConfig
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)
from app.services.model_client import (
    CostCalculator,
    HttpRequestSpec,
    HttpResponseData,
    ModelConfigError,
    ModelProviderAdapter,
    ModelRequest,
    ModelResponseError,
    ProviderRegistration,
)

DEFAULT_OPENAI_PATH_SUFFIX = "/chat/completions"
DEFAULT_ANTHROPIC_PATH_SUFFIX = "/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MAX_TOKENS = 4096
DEFAULT_PINNED_HARNESS_ID = "pinned-harness"
DEFAULT_PINNED_PROVIDER_NAME = "openai"


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _validate_path_suffix(path_suffix: str, field_name: str) -> str:
    if (
        not _is_non_empty_string(path_suffix)
        or _has_control_chars(path_suffix)
        or path_suffix != path_suffix.strip()
        or not path_suffix.startswith("/")
    ):
        raise ModelConfigError(
            f"{field_name} must be a non-empty relative path starting with '/'."
        )
    return path_suffix


def _validate_strict_non_neg_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelResponseError(
            f"{field_name} must be a non-negative integer."
        )
    return value


def _extract_optional_cost(usage: Mapping[str, Any], data: Mapping[str, Any]) -> float | None:
    raw_cost = usage.get("cost_usd")
    if raw_cost is None:
        raw_cost = usage.get("cost")
    if raw_cost is None:
        raw_cost = data.get("cost_usd")
    if raw_cost is None:
        return None
    if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
        raise ModelResponseError("Reported cost must be a finite non-negative number.")
    parsed = float(raw_cost)
    if not math.isfinite(parsed) or parsed < 0:
        raise ModelResponseError("Reported cost must be a finite non-negative number.")
    return parsed


def build_openai_provider_adapter(
    *,
    path_suffix: str = DEFAULT_OPENAI_PATH_SUFFIX,
    default_max_tokens: int | None = None,
) -> ModelProviderAdapter:
    """Build a ModelProviderAdapter for standard OpenAI Chat Completions endpoints."""

    clean_suffix = _validate_path_suffix(path_suffix, "openai.path_suffix")
    if default_max_tokens is not None and (
        isinstance(default_max_tokens, bool)
        or not isinstance(default_max_tokens, int)
        or default_max_tokens <= 0
    ):
        raise ModelConfigError("openai.default_max_tokens must be a positive integer.")

    def build_request(
        request: ModelRequest,
        *,
        base_url: str,
        api_key: str | None,
    ) -> HttpRequestSpec:
        if not _is_non_empty_string(api_key):
            raise ModelConfigError(
                "OpenAI provider requires a non-empty API key (SIMHOURS_MODEL_API_KEY or reg.api_key)."
            )

        body: dict[str, Any] = {}
        for key, value in request.extra_params.items():
            if key in {"model", "messages"}:
                raise ModelConfigError(
                    f"extra_params cannot override reserved field {key!r}."
                )
            body[key] = value
        if default_max_tokens is not None:
            body.setdefault("max_tokens", default_max_tokens)
        body["model"] = request.model
        body["messages"] = list(request.messages)

        return HttpRequestSpec(
            method="POST",
            url=base_url.rstrip("/") + clean_suffix,
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {api_key}",
            },
            json_body=body,
        )

    def parse_response(
        response: HttpResponseData,
        *,
        request: ModelRequest,
    ) -> dict[str, Any]:
        data = response.json()
        if not isinstance(data, Mapping):
            raise ModelResponseError("OpenAI response JSON must be an object.")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise ModelResponseError("OpenAI response missing choices[0].")
        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            raise ModelResponseError("OpenAI response choices[0] missing message.")

        raw_content = message.get("content")
        if isinstance(raw_content, list):
            parts = [
                str(block.get("text", ""))
                for block in raw_content
                if isinstance(block, Mapping) and isinstance(block.get("text"), str)
            ]
            content_text = "\n".join(p for p in parts if p)
        elif isinstance(raw_content, str):
            content_text = raw_content
        else:
            raise ModelResponseError("OpenAI response message.content must be text.")

        usage = data.get("usage")
        if not isinstance(usage, Mapping):
            raise ModelResponseError("OpenAI response missing usage object.")

        input_tokens = _validate_strict_non_neg_int(
            usage.get("prompt_tokens"),
            "usage.prompt_tokens",
        )
        output_tokens = _validate_strict_non_neg_int(
            usage.get("completion_tokens"),
            "usage.completion_tokens",
        )
        raw_total = usage.get("total_tokens")
        total_tokens = (
            _validate_strict_non_neg_int(raw_total, "usage.total_tokens")
            if raw_total is not None
            else input_tokens + output_tokens
        )

        result: dict[str, Any] = {
            "provider": request.provider,
            "model": (
                data["model"]
                if isinstance(data.get("model"), str) and data["model"].strip()
                else request.model
            ),
            "content": content_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": _extract_optional_cost(usage, data),
        }
        return result

    return ModelProviderAdapter(
        build_request=build_request,
        parse_response=parse_response,
    )


def build_anthropic_provider_adapter(
    *,
    path_suffix: str = DEFAULT_ANTHROPIC_PATH_SUFFIX,
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
    default_max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
) -> ModelProviderAdapter:
    """Build a ModelProviderAdapter for standard Anthropic Messages endpoints."""

    clean_suffix = _validate_path_suffix(path_suffix, "anthropic.path_suffix")
    if not _is_non_empty_string(anthropic_version) or _has_control_chars(anthropic_version):
        raise ModelConfigError("anthropic_version must be a non-empty string.")
    if (
        isinstance(default_max_tokens, bool)
        or not isinstance(default_max_tokens, int)
        or default_max_tokens <= 0
    ):
        raise ModelConfigError("default_max_tokens must be a positive integer.")

    def build_request(
        request: ModelRequest,
        *,
        base_url: str,
        api_key: str | None,
    ) -> HttpRequestSpec:
        if not _is_non_empty_string(api_key):
            raise ModelConfigError(
                "Anthropic provider requires a non-empty API key (SIMHOURS_MODEL_API_KEY or reg.api_key)."
            )

        system_parts: list[str] = []
        non_system_messages: list[dict[str, Any]] = []
        for msg in request.messages:
            role = msg.get("role")
            if role == "system":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
            else:
                non_system_messages.append(dict(msg))

        if not non_system_messages:
            raise ModelConfigError(
                "Anthropic request requires at least one non-system message."
            )

        body: dict[str, Any] = {}
        for key, value in request.extra_params.items():
            if key in {"model", "messages", "system"}:
                raise ModelConfigError(
                    f"extra_params cannot override reserved field {key!r}."
                )
            body[key] = value
        body.setdefault("max_tokens", default_max_tokens)
        body["model"] = request.model
        body["messages"] = non_system_messages
        if system_parts:
            body["system"] = "\n\n".join(system_parts)

        return HttpRequestSpec(
            method="POST",
            url=base_url.rstrip("/") + clean_suffix,
            headers={
                "content-type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": anthropic_version,
            },
            json_body=body,
        )

    def parse_response(
        response: HttpResponseData,
        *,
        request: ModelRequest,
    ) -> dict[str, Any]:
        data = response.json()
        if not isinstance(data, Mapping):
            raise ModelResponseError("Anthropic response JSON must be an object.")

        content_blocks = data.get("content")
        if not isinstance(content_blocks, list):
            raise ModelResponseError("Anthropic response missing content block list.")

        text_parts: list[str] = []
        for block in content_blocks:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        content_text = "\n".join(text_parts)

        usage = data.get("usage")
        if not isinstance(usage, Mapping):
            raise ModelResponseError("Anthropic response missing usage object.")

        input_tokens = _validate_strict_non_neg_int(
            usage.get("input_tokens"),
            "usage.input_tokens",
        )
        output_tokens = _validate_strict_non_neg_int(
            usage.get("output_tokens"),
            "usage.output_tokens",
        )

        return {
            "provider": request.provider,
            "model": (
                data["model"]
                if isinstance(data.get("model"), str) and data["model"].strip()
                else request.model
            ),
            "content": content_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": _extract_optional_cost(usage, data),
        }

    return ModelProviderAdapter(
        build_request=build_request,
        parse_response=parse_response,
    )


def build_runtime_providers(
    config: RuntimeConfig,
    *,
    openai_path_suffix: str = DEFAULT_OPENAI_PATH_SUFFIX,
    anthropic_path_suffix: str = DEFAULT_ANTHROPIC_PATH_SUFFIX,
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
) -> dict[str, ProviderRegistration]:
    """Construct standard providers explicitly configured in RuntimeConfig.

    Only builds providers whose base URLs are explicitly configured on `config`.
    Never assumes undocumented base URLs, API keys, or pricing.
    """

    if not isinstance(config, RuntimeConfig):
        raise ModelConfigError("config must be a RuntimeConfig instance.")

    providers: dict[str, ProviderRegistration] = {}
    if not _is_non_empty_string(config.model_api_key):
        return providers

    if config.model_openai_base_url is not None:
        providers["openai"] = ProviderRegistration(
            adapter=build_openai_provider_adapter(
                path_suffix=openai_path_suffix,
                default_max_tokens=config.model_max_output_tokens,
            ),
            base_url=config.model_openai_base_url,
            api_key=config.model_api_key,
        )
    if config.model_anthropic_base_url is not None:
        anthropic_max_tokens = (
            config.model_max_output_tokens
            if config.model_max_output_tokens is not None
            else DEFAULT_ANTHROPIC_MAX_TOKENS
        )
        providers["anthropic"] = ProviderRegistration(
            adapter=build_anthropic_provider_adapter(
                path_suffix=anthropic_path_suffix,
                anthropic_version=anthropic_version,
                default_max_tokens=anthropic_max_tokens,
            ),
            base_url=config.model_anthropic_base_url,
            api_key=config.model_api_key,
        )
    return providers


def build_single_model_routing_config(
    model_id: str,
    *,
    harness_id: str = DEFAULT_PINNED_HARNESS_ID,
) -> dict[str, Any]:
    """Build a single-model ModelRouter config pinning all stages to `model_id`."""

    if not _is_non_empty_string(model_id) or _has_control_chars(model_id) or any(
        ch.isspace() for ch in model_id
    ):
        raise ModelConfigError("model_id must be a valid non-empty identifier.")
    if not _is_non_empty_string(harness_id) or _has_control_chars(harness_id) or any(
        ch.isspace() for ch in harness_id
    ):
        raise ModelConfigError("harness_id must be a valid non-empty identifier.")

    route = {"harness": harness_id, "model": model_id}
    return {
        "harnesses": {
            harness_id: {
                "available": True,
                "models": [model_id],
            }
        },
        "models": {
            model_id: {"available": True},
        },
        "stage_routes": {
            "analyse": dict(route),
            "plan": dict(route),
            "implement": dict(route),
            "evaluate": dict(route),
        },
        "default_route": dict(route),
    }


def build_single_provider_mapping(
    *,
    harness_id: str = DEFAULT_PINNED_HARNESS_ID,
    provider: str = DEFAULT_PINNED_PROVIDER_NAME,
) -> dict[str, str]:
    """Build explicit harness_to_provider mapping for the pinned single model."""

    if not _is_non_empty_string(harness_id) or _has_control_chars(harness_id) or any(
        ch.isspace() for ch in harness_id
    ):
        raise ModelConfigError("harness_id must be a valid non-empty identifier.")
    if not _is_non_empty_string(provider) or _has_control_chars(provider) or any(
        ch.isspace() for ch in provider
    ):
        raise ModelConfigError("provider must be a valid non-empty identifier.")
    return {harness_id: provider}


def make_conservative_cost_estimator(
    *,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
    max_output_tokens: int,
) -> Callable[[Mapping[str, Any]], float]:
    """Build a conservative pre-call USD cost estimator from explicit limits & rates.

    Uses serialized UTF-8 prompt byte length (+ 64 tokens framing overhead per
    message) as a strict upper bound on input tokens, combined with the enforced
    `max_output_tokens` ceiling, so reservations never under-reserve actual usage.
    """

    for name, val in (
        ("input_usd_per_1m", input_usd_per_1m),
        ("output_usd_per_1m", output_usd_per_1m),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ModelConfigError(f"{name} must be a non-negative number.")
        num = float(val)
        if not math.isfinite(num) or num < 0:
            raise ModelConfigError(f"{name} must be a finite non-negative number.")

    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens < 1
    ):
        raise ModelConfigError("max_output_tokens must be an integer >= 1.")

    in_rate_dec = Decimal(str(float(input_usd_per_1m)))
    out_rate_dec = Decimal(str(float(output_usd_per_1m)))
    max_out_dec = Decimal(max_output_tokens)
    per_million = Decimal("1000000")

    def _estimate(context: Mapping[str, Any]) -> float:
        if not isinstance(context, Mapping):
            raise ModelConfigError("Cost estimation context must be a mapping.")
        messages = context.get("messages")
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ModelConfigError(
                "Cost estimation requires serialized request messages to upper-bound input tokens."
            )
        try:
            encoded = json.dumps(
                list(messages),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ModelConfigError(
                f"Cannot serialize request messages for cost estimation: {exc}"
            ) from None

        # Every UTF-8 byte is at most 1 token; +64 tokens per message covers chat framing.
        input_tokens_upper = len(encoded) + 64 * len(messages)
        est_dec = (
            Decimal(input_tokens_upper) * in_rate_dec + max_out_dec * out_rate_dec
        ) / per_million
        rounded = est_dec.quantize(Decimal("0.00000001"), rounding=ROUND_UP)
        return float(rounded)

    return _estimate


def has_complete_cost_estimation_config(config: RuntimeConfig) -> bool:
    """Return True iff explicit rates and max_output_tokens are all configured."""

    return (
        isinstance(config, RuntimeConfig)
        and config.model_input_usd_per_1m is not None
        and config.model_output_usd_per_1m is not None
        and config.model_max_output_tokens is not None
    )


def missing_cost_estimation_env_names(config: RuntimeConfig) -> tuple[str, ...]:
    """Return names of missing cost estimation env settings when incomplete."""

    missing: list[str] = []
    if config.model_input_usd_per_1m is None:
        missing.append("SIMHOURS_MODEL_INPUT_USD_PER_1M")
    if config.model_output_usd_per_1m is None:
        missing.append("SIMHOURS_MODEL_OUTPUT_USD_PER_1M")
    if config.model_max_output_tokens is None:
        missing.append("SIMHOURS_MODEL_MAX_OUTPUT_TOKENS")
    return tuple(missing)


def make_token_rate_cost_calculator(
    pricing_table: Mapping[str, Mapping[str, Any]],
) -> CostCalculator:
    """Create a CostCalculator from caller-supplied per-1M-token USD pricing.

    Example `pricing_table` keys: `"openai:gpt-5"` or `"gpt-5"`, each mapped to
    `{"input_per_1m_usd": <float>, "output_per_1m_usd": <float>}`.
    Returns None when a `(provider, model)` entry is absent (failing closed
    when `require_actual_cost=True` rather than fabricating zero/guessed prices).
    """

    if not isinstance(pricing_table, Mapping):
        raise ModelConfigError("pricing_table must be a mapping.")
    try:
        _ensure_no_forbidden_keys(pricing_table, "pricing_table")
        detached = json.loads(json.dumps(dict(pricing_table), allow_nan=False))
    except (MoldValidationError, TypeError, ValueError) as exc:
        raise ModelConfigError(f"Invalid pricing_table: {exc}") from exc

    normalized: dict[str, tuple[float, float]] = {}
    for key, rates in detached.items():
        if not _is_non_empty_string(key) or _has_control_chars(key):
            raise ModelConfigError("pricing_table keys must be non-empty strings.")
        if not isinstance(rates, Mapping):
            raise ModelConfigError(f"pricing_table[{key!r}] must be a mapping.")
        in_rate = rates.get("input_per_1m_usd")
        out_rate = rates.get("output_per_1m_usd")
        for label, rate in (("input_per_1m_usd", in_rate), ("output_per_1m_usd", out_rate)):
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ModelConfigError(
                    f"pricing_table[{key!r}].{label} must be a non-negative number."
                )
            num = float(rate)
            if not math.isfinite(num) or num < 0:
                raise ModelConfigError(
                    f"pricing_table[{key!r}].{label} must be a finite non-negative number."
                )
        normalized[key] = (float(in_rate), float(out_rate))

    def _calculate(
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float | None:
        rates = normalized.get(f"{provider}:{model}")
        if rates is None:
            rates = normalized.get(model)
        if rates is None:
            return None
        in_rate, out_rate = rates
        return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

    return _calculate
