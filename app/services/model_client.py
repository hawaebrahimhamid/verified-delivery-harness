"""Contract-independent model client, strict response validation, and budget integration."""

from __future__ import annotations

import json
import math
import random
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.config import (
    RuntimeConfig,
    redact_secret,
    validate_optional_api_key,
    validate_optional_http_url,
)
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
)
from app.services.runtime_state import (
    BudgetExceededError,
    BudgetReservationError,
    BudgetTracker,
    BudgetValidationError,
)

DEFAULT_TIMEOUT_S = 60.0
VALID_COST_SOURCES = frozenset(
    {"provider_response", "header", "calculator", "unknown"}
)

_EXTRA_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(x-api-key|api-key|authorization)(['\"]?\s*[:=]\s*)(?:(bearer|basic)(\s+))?(['\"]?)([^\s'\";,}\]]+)\5"
)

HttpClientFactory = Callable[[], httpx.Client]


class ModelClientError(Exception):
    """Base exception for sanitized model client failures."""


class ModelConfigError(ModelClientError, ValueError):
    """Raised when provider URL, API key, or runtime config is invalid or missing."""


class ModelAdapterNotConfiguredError(ModelClientError):
    """Raised when no adapter is registered for the requested provider."""


class ModelRequestError(ModelClientError, ValueError):
    """Raised when a model request violates validation or budget preconditions."""


class ModelRequestConflictError(ModelRequestError):
    """Raised when an existing request_id is reused with different parameters."""


class ModelBudgetExceededError(ModelRequestError, BudgetExceededError):
    """Raised when BudgetTracker blocks a request that would exceed budget."""


class ModelTransportError(ModelClientError):
    """Raised when HTTP transport or non-success status occurs."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.transient = transient


class ModelAuthError(ModelTransportError):
    """Raised when a model endpoint rejects credentials (HTTP 401/403)."""


_PERMANENT_MODEL_AUTH_CODES = frozenset({401, 403})
_TRANSIENT_MODEL_HTTP_CODES = frozenset({429, 502, 503, 504})


def _parse_model_retry_after(
    value: Any,
    *,
    now_epoch: float | None = None,
) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        return num if math.isfinite(num) and num >= 0.0 else None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        numeric = float(stripped)
    except ValueError:
        numeric = None
    if numeric is not None:
        return numeric if math.isfinite(numeric) and numeric >= 0.0 else None
    try:
        parsed_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError):
        return None
    if not isinstance(parsed_dt, datetime):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
    ref = time.time() if now_epoch is None else float(now_epoch)
    delta = parsed_dt.timestamp() - ref
    return max(0.0, delta) if math.isfinite(delta) else None


class ModelResponseError(ModelClientError, ValueError):
    """Raised when provider output violates strict schema, secret, or cost rules."""


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _contains_nul_byte(value: Any) -> bool:
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, Mapping):
        return any(
            _contains_nul_byte(k) or _contains_nul_byte(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_nul_byte(item) for item in value)
    return False


def _scrub_text(text: str, secrets: Sequence[str] = ()) -> str:
    cleaned = redact_secret(str(text), secrets)
    return _EXTRA_AUTH_HEADER_RE.sub(
        lambda m: (
            f"{m.group(1)}{m.group(2)}{m.group(3)}{m.group(4)}[REDACTED]"
            if m.group(3) is not None
            else f"{m.group(1)}{m.group(2)}{m.group(5)}[REDACTED]{m.group(5)}"
        ),
        cleaned,
    )


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    collected: list[BaseException] = []
    seen_ids: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop(0)
        if id(current) in seen_ids:
            continue
        seen_ids.add(id(current))
        if isinstance(current, BaseExceptionGroup):
            stack = list(current.exceptions) + stack
            continue
        collected.append(current)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        elif current.__context__ is not None and not current.__suppress_context__:
            stack.append(current.__context__)
    return collected


def format_safe_model_error(
    exc: BaseException,
    secrets: Sequence[str] = (),
) -> str:
    """Format nested exceptions and error details with secrets redacted."""

    parts: list[str] = []
    seen_entries: set[str] = set()
    for item in _iter_exception_chain(exc):
        detail = _scrub_text(str(item), secrets).strip()
        entry = f"{type(item).__name__}: {detail}" if detail else type(item).__name__
        if entry not in seen_entries:
            seen_entries.add(entry)
            parts.append(entry)
    return "; caused by ".join(parts) if parts else _scrub_text(str(exc), secrets)


@dataclass(frozen=True)
class HttpRequestSpec:
    """Provider-built HTTP request payload without assumed endpoints or headers."""

    method: str
    url: str
    headers: Mapping[str, str] = field(default_factory=dict)
    json_body: Any = None
    content: bytes | None = None

    def __repr__(self) -> str:
        return (
            f"HttpRequestSpec(method={self.method!r}, url={self.url!r}, "
            f"header_names={sorted(self.headers.keys())!r})"
        )


@dataclass(frozen=True)
class HttpResponseData:
    """Raw HTTP response passed into a provider adapter's parser."""

    status_code: int
    headers: Mapping[str, str]
    body_bytes: bytes

    def json(self) -> Any:
        return json.loads(self.body_bytes.decode("utf-8"))


RequestBuilder = Callable[..., HttpRequestSpec]
ResponseParser = Callable[..., Mapping[str, Any]]
CostCalculator = Callable[[str, str, int, int], float | None]


@dataclass(frozen=True)
class ModelProviderAdapter:
    """Configurable provider adapter holding caller-supplied request/parse logic."""

    build_request: RequestBuilder
    parse_response: ResponseParser


@dataclass(frozen=True)
class ProviderRegistration:
    """Validated runtime configuration + adapter for a single named provider."""

    adapter: ModelProviderAdapter
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.adapter, ModelProviderAdapter):
            raise ModelConfigError("adapter must be a ModelProviderAdapter.")
        if not callable(self.adapter.build_request) or not callable(
            self.adapter.parse_response
        ):
            raise ModelConfigError(
                "ModelProviderAdapter.build_request and parse_response must be callable."
            )
        if self.base_url is not None:
            try:
                validate_optional_http_url(self.base_url, "base_url")
            except ValueError as exc:
                raise ModelConfigError(str(exc)) from exc
        if self.api_key is not None:
            try:
                validate_optional_api_key(self.api_key, "api_key")
            except ValueError as exc:
                raise ModelConfigError(str(exc)) from exc

    def __repr__(self) -> str:
        return (
            f"ProviderRegistration(base_url={self.base_url!r}, "
            f"has_api_key={self.api_key is not None})"
        )

    def __str__(self) -> str:
        return self.__repr__()


@dataclass(frozen=True)
class ModelRequest:
    """Validated, provider-independent model invocation request."""

    request_id: str
    provider: str
    model: str
    messages: tuple[dict[str, Any], ...]
    order_id: str | None = None
    estimated_cost_usd: float | None = None
    extra_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not _is_non_empty_string(self.request_id)
            or _has_control_chars(self.request_id)
        ):
            raise ModelRequestError(
                "request_id must be a non-empty string without control characters."
            )
        if (
            not _is_non_empty_string(self.provider)
            or _has_control_chars(self.provider)
        ):
            raise ModelRequestError(
                "provider must be a non-empty string without control characters."
            )
        if (
            not _is_non_empty_string(self.model)
            or _has_control_chars(self.model)
        ):
            raise ModelRequestError(
                "model must be a non-empty string without control characters."
            )
        if self.order_id is not None and (
            not _is_non_empty_string(self.order_id)
            or _has_control_chars(self.order_id)
        ):
            raise ModelRequestError(
                "order_id must be a non-empty string without control characters."
            )
        if not isinstance(self.messages, Sequence) or isinstance(
            self.messages, (str, bytes)
        ) or not self.messages:
            raise ModelRequestError(
                "messages must be a non-empty sequence of JSON-safe mappings."
            )

        cleaned_messages: list[dict[str, Any]] = []
        for idx, msg in enumerate(self.messages):
            if not isinstance(msg, Mapping):
                raise ModelRequestError(
                    f"messages[{idx}] must be a mapping."
                )
            if _contains_nul_byte(msg):
                raise ModelRequestError(
                    f"messages[{idx}] must not contain NUL bytes."
                )
            try:
                serialized = json.dumps(dict(msg), allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ModelRequestError(
                    f"messages[{idx}] must be strictly JSON serializable: {exc}"
                ) from exc
            cleaned_messages.append(json.loads(serialized))
        object.__setattr__(self, "messages", tuple(cleaned_messages))

        if not isinstance(self.extra_params, Mapping):
            raise ModelRequestError("extra_params must be a mapping.")
        if _contains_nul_byte(self.extra_params):
            raise ModelRequestError("extra_params must not contain NUL bytes.")
        try:
            _ensure_no_forbidden_keys(self.extra_params, "extra_params")
        except MoldValidationError as exc:
            raise ModelRequestError(str(exc)) from exc
        try:
            serialized_extra = json.dumps(
                dict(self.extra_params),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ModelRequestError(
                f"extra_params must be strictly JSON serializable: {exc}"
            ) from exc
        object.__setattr__(self, "extra_params", json.loads(serialized_extra))

        if self.estimated_cost_usd is not None:
            if isinstance(self.estimated_cost_usd, bool) or not isinstance(
                self.estimated_cost_usd, (int, float)
            ):
                raise ModelRequestError(
                    "estimated_cost_usd must be a finite non-negative number."
                )
            est = float(self.estimated_cost_usd)
            if not math.isfinite(est) or est < 0:
                raise ModelRequestError(
                    "estimated_cost_usd must be a finite non-negative number."
                )
            object.__setattr__(self, "estimated_cost_usd", est)

    def fingerprint(self) -> str:
        """Canonical JSON fingerprint distinguishing conflicting request_id reuse."""

        payload = {
            "provider": self.provider,
            "model": self.model,
            "messages": list(self.messages),
            "order_id": self.order_id,
            "estimated_cost_usd": self.estimated_cost_usd,
            "extra_params": dict(self.extra_params),
        }
        return json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class ModelResponse:
    """Strict, secret-free normalized model output schema.

    Note: `cost_usd` is `None` (never coerced to `0.0`) when the provider or an
    explicit `cost_calculator` does not report cost and `require_actual_cost`
    is `False`. Integration with `Builder.StageExecutor` (which currently
    requires a numeric `cost`) remains deferred until live pricing/reporting is
    confirmed.
    """

    provider: str
    model: str
    content: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float | None
    cost_source: str
    stop_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "content": self.content,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "cost_source": self.cost_source,
            "stop_reason": self.stop_reason,
        }


def _validate_strict_non_neg_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelResponseError(
            f"{field_name} must be a non-negative integer (booleans disallowed)."
        )
    return value


def _validate_optional_non_neg_cost(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelResponseError(
            f"{field_name} must be a finite non-negative number or None."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ModelResponseError(
            f"{field_name} must be a finite non-negative number or None."
        )
    return numeric


def validate_model_response(
    raw: Any,
    *,
    expected_provider: str | None = None,
    expected_model: str | None = None,
    cost_calculator: CostCalculator | None = None,
    require_actual_cost: bool = True,
) -> ModelResponse:
    """Validate and normalize an adapter-parsed response without inventing prices."""

    if not isinstance(raw, Mapping):
        raise ModelResponseError("Model response must be a mapping.")
    if _contains_nul_byte(raw):
        raise ModelResponseError("Model response must not contain NUL bytes.")

    try:
        _ensure_no_forbidden_keys(raw, "response")
    except MoldValidationError as exc:
        raise ModelResponseError(str(exc)) from exc

    provider = raw.get("provider", expected_provider)
    if not _is_non_empty_string(provider) or _has_control_chars(provider):
        raise ModelResponseError("response.provider must be a non-empty string.")
    if expected_provider is not None and provider != expected_provider:
        raise ModelResponseError(
            f"response.provider ({provider!r}) does not match requested ({expected_provider!r})."
        )

    model = raw.get("model", expected_model)
    if not _is_non_empty_string(model) or _has_control_chars(model):
        raise ModelResponseError("response.model must be a non-empty string.")

    content = raw.get("content")
    if not isinstance(content, str):
        raise ModelResponseError("response.content must be a string.")

    input_tokens = _validate_strict_non_neg_int(
        raw.get("input_tokens"),
        "response.input_tokens",
    )
    output_tokens = _validate_strict_non_neg_int(
        raw.get("output_tokens"),
        "response.output_tokens",
    )
    expected_total = input_tokens + output_tokens
    if "total_tokens" in raw and raw["total_tokens"] is not None:
        total_tokens = _validate_strict_non_neg_int(
            raw["total_tokens"],
            "response.total_tokens",
        )
        if total_tokens != expected_total:
            raise ModelResponseError(
                f"response.total_tokens ({total_tokens}) does not match "
                f"input_tokens + output_tokens ({expected_total})."
            )
    else:
        total_tokens = expected_total

    stop_reason = raw.get("stop_reason")
    if stop_reason is not None and (
        not _is_non_empty_string(stop_reason) or _has_control_chars(stop_reason)
    ):
        raise ModelResponseError(
            "response.stop_reason must be a non-empty string or None."
        )

    raw_cost = _validate_optional_non_neg_cost(
        raw.get("cost_usd"),
        "response.cost_usd",
    )
    raw_cost_source = raw.get("cost_source")

    if raw_cost is not None:
        if raw_cost_source is None:
            cost_source = "provider_response"
        elif (
            isinstance(raw_cost_source, str)
            and raw_cost_source in VALID_COST_SOURCES
            and raw_cost_source != "unknown"
        ):
            cost_source = raw_cost_source
        else:
            raise ModelResponseError(
                f"response.cost_source ({raw_cost_source!r}) is invalid for numeric cost_usd."
            )
        cost_usd: float | None = raw_cost
    elif cost_calculator is not None:
        calc_raw = cost_calculator(provider, model, input_tokens, output_tokens)
        calc_cost = _validate_optional_non_neg_cost(
            calc_raw,
            "cost_calculator()",
        )
        if calc_cost is not None:
            cost_usd = calc_cost
            cost_source = "calculator"
        else:
            cost_usd = None
            cost_source = "unknown"
    else:
        cost_usd = None
        cost_source = "unknown"

    if require_actual_cost and cost_usd is None:
        raise ModelResponseError(
            "Model response is missing actual cost_usd; unknown cost cannot be "
            "treated as 0.0."
        )

    return ModelResponse(
        provider=provider,
        model=model,
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        cost_source=cost_source,
        stop_reason=stop_reason,
    )


def parse_strict_json_object(
    raw_text: Any,
    *,
    error_cls: type[Exception] = ModelResponseError,
    label: str = "model response",
) -> dict[str, Any]:
    """Parse a JSON object strictly, unwrapping only a single outer markdown fence."""

    if not _is_non_empty_string(raw_text):
        raise error_cls(f"{label} returned empty content.")

    candidate = raw_text.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        lines = candidate.splitlines()
        if (
            len(lines) >= 3
            and lines[0].strip().lower() in {"```", "```json"}
            and lines[-1].strip() == "```"
        ):
            candidate = "\n".join(lines[1:-1]).strip()

    try:
        parsed = json.loads(candidate)
    except ValueError as exc:
        raise error_cls(f"{label} is not valid JSON: {exc}") from None

    if not isinstance(parsed, Mapping):
        raise error_cls(f"{label} JSON must be an object.")

    return dict(parsed)


class ModelClient:
    """Provider-independent HTTP model client with idempotency and BudgetTracker."""

    def __init__(
        self,
        *,
        providers: Mapping[str, ProviderRegistration] | None = None,
        budget_tracker: BudgetTracker | None = None,
        cost_calculator: CostCalculator | None = None,
        http_client_factory: HttpClientFactory | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        require_actual_cost: bool = True,
        extra_secrets: Sequence[str] = (),
        max_transient_retries: int = 0,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 8.0,
    ) -> None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ModelConfigError("timeout_s must be a positive finite number.")
        if (
            isinstance(max_transient_retries, bool)
            or not isinstance(max_transient_retries, int)
            or max_transient_retries < 0
        ):
            raise ModelConfigError("max_transient_retries must be an integer >= 0.")
        if (
            isinstance(retry_base_delay_s, bool)
            or not isinstance(retry_base_delay_s, (int, float))
            or not math.isfinite(float(retry_base_delay_s))
            or float(retry_base_delay_s) < 0.0
        ):
            raise ModelConfigError("retry_base_delay_s must be a finite number >= 0.")
        if (
            isinstance(retry_max_delay_s, bool)
            or not isinstance(retry_max_delay_s, (int, float))
            or not math.isfinite(float(retry_max_delay_s))
            or float(retry_max_delay_s) < float(retry_base_delay_s)
        ):
            raise ModelConfigError("retry_max_delay_s must be >= retry_base_delay_s.")

        validated_providers: dict[str, ProviderRegistration] = {}
        if providers is not None:
            if not isinstance(providers, Mapping):
                raise ModelConfigError("providers must be a mapping.")
            for name, reg in providers.items():
                if not _is_non_empty_string(name) or _has_control_chars(name):
                    raise ModelConfigError(
                        "Provider names must be non-empty strings without control chars."
                    )
                if not isinstance(reg, ProviderRegistration):
                    raise ModelConfigError(
                        f"providers[{name!r}] must be a ProviderRegistration."
                    )
                validated_providers[name] = reg

        self._providers = validated_providers
        self.budget_tracker = budget_tracker
        self.cost_calculator = cost_calculator
        self._timeout_s = float(timeout_s)
        self._http_client_factory = http_client_factory or (
            lambda: httpx.Client(timeout=self._timeout_s)
        )
        self.require_actual_cost = require_actual_cost
        self._extra_secrets = tuple(s for s in extra_secrets if s)
        self.max_transient_retries = max_transient_retries
        self.retry_base_delay_s = float(retry_base_delay_s)
        self.retry_max_delay_s = float(retry_max_delay_s)

        self._state_lock = threading.Lock()
        self._request_locks: dict[str, threading.Lock] = {}
        self._completed_calls: dict[str, tuple[str, ModelResponse]] = {}
        self._attempt_counts: dict[str, int] = {}

    def _compute_retry_delay(
        self,
        attempt: int,
        *,
        retry_after_s: float | None = None,
    ) -> float:
        if self.retry_max_delay_s <= 0.0:
            return 0.0
        base = min(self.retry_base_delay_s * (2**attempt), self.retry_max_delay_s)
        jittered = base * (0.75 + 0.25 * random.random()) if base > 0.0 else 0.0
        if (
            retry_after_s is not None
            and math.isfinite(retry_after_s)
            and retry_after_s >= 0.0
        ):
            return min(self.retry_max_delay_s, max(jittered, float(retry_after_s)))
        return jittered

    @classmethod
    def from_runtime_config(
        cls,
        config: RuntimeConfig,
        *,
        providers: Mapping[str, ProviderRegistration] | None = None,
        budget_tracker: BudgetTracker | None = None,
        cost_calculator: CostCalculator | None = None,
        http_client_factory: HttpClientFactory | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        require_actual_cost: bool = True,
        max_transient_retries: int = 0,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 8.0,
    ) -> ModelClient:
        """Build a ModelClient filling missing base URLs/key from RuntimeConfig."""

        if not isinstance(config, RuntimeConfig):
            raise ModelConfigError("config must be a RuntimeConfig.")

        resolved_providers: dict[str, ProviderRegistration] = {}
        base_url_by_provider = {
            "openai": config.model_openai_base_url,
            "anthropic": config.model_anthropic_base_url,
        }
        if providers is not None:
            for name, reg in providers.items():
                if not isinstance(reg, ProviderRegistration):
                    raise ModelConfigError(
                        f"providers[{name!r}] must be a ProviderRegistration."
                    )
                effective_url = (
                    reg.base_url
                    if reg.base_url is not None
                    else base_url_by_provider.get(name)
                )
                effective_key = (
                    reg.api_key
                    if reg.api_key is not None
                    else config.model_api_key
                )
                resolved_providers[name] = ProviderRegistration(
                    adapter=reg.adapter,
                    base_url=effective_url,
                    api_key=effective_key,
                )

        active_budget = (
            budget_tracker
            if budget_tracker is not None
            else BudgetTracker.from_config(config)
        )
        extra = (config.model_api_key,) if config.model_api_key else ()
        return cls(
            providers=resolved_providers,
            budget_tracker=active_budget,
            cost_calculator=cost_calculator,
            http_client_factory=http_client_factory,
            timeout_s=timeout_s,
            require_actual_cost=require_actual_cost,
            extra_secrets=extra,
            max_transient_retries=max_transient_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
        )

    def _secrets(self) -> tuple[str, ...]:
        collected: list[str] = list(self._extra_secrets)
        for reg in self._providers.values():
            if reg.api_key:
                collected.append(reg.api_key)
        return tuple(dict.fromkeys(collected))

    def _get_request_lock(self, request_id: str) -> threading.Lock:
        with self._state_lock:
            lock = self._request_locks.get(request_id)
            if lock is None:
                lock = threading.Lock()
                self._request_locks[request_id] = lock
            return lock

    def _next_reservation_id(self, request_id: str) -> str:
        with self._state_lock:
            attempt = self._attempt_counts.get(request_id, 0) + 1
            self._attempt_counts[request_id] = attempt
        return request_id if attempt == 1 else f"{request_id}:attempt-{attempt}"

    def __repr__(self) -> str:
        return (
            f"ModelClient(providers={sorted(self._providers.keys())!r}, "
            f"budget_enforced={self.budget_tracker is not None and self.budget_tracker.budget_usd is not None})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Execute a single model request with idempotency and budget accounting."""

        if not isinstance(request, ModelRequest):
            raise ModelRequestError("request must be a ModelRequest.")

        fingerprint = request.fingerprint()
        req_lock = self._get_request_lock(request.request_id)

        with req_lock:
            with self._state_lock:
                existing = self._completed_calls.get(request.request_id)
            if existing is not None:
                stored_fp, stored_response = existing
                if stored_fp == fingerprint:
                    return stored_response
                raise ModelRequestConflictError(
                    f"request_id {request.request_id!r} already exists with "
                    "conflicting parameters."
                )

            registration = self._providers.get(request.provider)
            if registration is None:
                raise ModelAdapterNotConfiguredError(
                    f"No provider adapter is configured for {request.provider!r}."
                )
            if not _is_non_empty_string(registration.base_url):
                raise ModelConfigError(
                    f"Missing base_url for model provider {request.provider!r}."
                )
            assert registration.base_url is not None

            secrets = self._secrets()
            tracker = self.budget_tracker
            requires_budget_enforcement = (
                tracker is not None and tracker.budget_usd is not None
            )
            should_reserve = tracker is not None and (
                requires_budget_enforcement
                or request.estimated_cost_usd is not None
            )
            if requires_budget_enforcement and request.estimated_cost_usd is None:
                raise ModelRequestError(
                    "estimated_cost_usd is required when SIMHOURS_BUDGET_USD "
                    "budget enforcement is active."
                )

            must_require_actual_cost = (
                self.require_actual_cost or should_reserve
            )

            try:
                http_spec = registration.adapter.build_request(
                    request,
                    base_url=registration.base_url,
                    api_key=registration.api_key,
                )
            except ModelClientError:
                raise
            except Exception as exc:
                safe_msg = format_safe_model_error(exc, secrets)
                raise ModelRequestError(
                    f"Provider adapter failed building request: {safe_msg}"
                ) from None

            if not isinstance(http_spec, HttpRequestSpec):
                raise ModelConfigError(
                    "Provider adapter build_request must return HttpRequestSpec."
                )

            try:
                validate_optional_http_url(http_spec.url, "http_spec.url")
            except ValueError as exc:
                safe_msg = _scrub_text(str(exc), secrets)
                raise ModelConfigError(safe_msg) from None

            reservation_id: str | None = None
            if should_reserve:
                assert tracker is not None
                assert request.estimated_cost_usd is not None
                reservation_id = self._next_reservation_id(request.request_id)
                try:
                    tracker.reserve(
                        reservation_id,
                        request.estimated_cost_usd,
                        order_id=request.order_id,
                    )
                except BudgetExceededError as exc:
                    safe_msg = format_safe_model_error(exc, secrets)
                    raise ModelBudgetExceededError(safe_msg) from None
                except (
                    BudgetValidationError,
                    BudgetReservationError,
                ) as exc:
                    safe_msg = format_safe_model_error(exc, secrets)
                    raise ModelRequestError(safe_msg) from None

            try:
                response_data: HttpResponseData | None = None
                for attempt in range(self.max_transient_retries + 1):
                    try:
                        response_data = self._execute_http(http_spec, secrets)
                        break
                    except ModelAuthError:
                        raise
                    except ModelTransportError as transport_exc:
                        if (
                            not transport_exc.transient
                            or attempt >= self.max_transient_retries
                        ):
                            raise
                        delay = self._compute_retry_delay(
                            attempt,
                            retry_after_s=transport_exc.retry_after_s,
                        )
                        if delay > 0.0:
                            time.sleep(delay)
                assert response_data is not None
                parsed_raw = self._parse_adapter_response(
                    registration.adapter,
                    response_data,
                    request,
                    secrets,
                )
                normalized = validate_model_response(
                    parsed_raw,
                    expected_provider=request.provider,
                    expected_model=request.model,
                    cost_calculator=self.cost_calculator,
                    require_actual_cost=must_require_actual_cost,
                )
            except Exception as exc:
                if reservation_id is not None and tracker is not None:
                    try:
                        tracker.release(reservation_id)
                    except BudgetReservationError:
                        pass
                if isinstance(exc, ModelClientError):
                    raise
                safe_msg = format_safe_model_error(exc, secrets)
                raise ModelResponseError(safe_msg) from None

            if reservation_id is not None and tracker is not None:
                if normalized.cost_usd is None:
                    try:
                        tracker.release(reservation_id)
                    except BudgetReservationError:
                        pass
                    raise ModelResponseError(
                        "Cannot commit unknown cost_usd to BudgetTracker; "
                        "unknown cost cannot be recorded as 0.0."
                    )
                tracker.commit(
                    reservation_id,
                    actual_amount_usd=normalized.cost_usd,
                )

            with self._state_lock:
                self._completed_calls[request.request_id] = (
                    fingerprint,
                    normalized,
                )
            return normalized

    def _execute_http(
        self,
        spec: HttpRequestSpec,
        secrets: tuple[str, ...],
    ) -> HttpResponseData:
        try:
            with self._http_client_factory() as client:
                raw_resp = client.request(
                    method=spec.method,
                    url=spec.url,
                    headers=dict(spec.headers),
                    json=spec.json_body,
                    content=spec.content,
                )
        except Exception as exc:
            safe_msg = format_safe_model_error(exc, secrets)
            raise ModelTransportError(
                f"Model HTTP transport failed: {safe_msg}",
                transient=isinstance(
                    exc,
                    (
                        TimeoutError,
                        ConnectionError,
                        httpx.TimeoutException,
                        httpx.TransportError,
                    ),
                ),
            ) from None

        status_code = raw_resp.status_code
        if status_code < 200 or status_code >= 300:
            body_preview = ""
            try:
                body_preview = _scrub_text(
                    raw_resp.text[:500],
                    secrets,
                ).strip()
            except Exception:
                body_preview = ""
            detail = f": {body_preview}" if body_preview else ""
            if status_code in _PERMANENT_MODEL_AUTH_CODES:
                raise ModelAuthError(
                    f"Model endpoint returned HTTP {status_code}{detail}",
                    status_code=status_code,
                    transient=False,
                )
            retry_after_s = None
            raw_headers = getattr(raw_resp, "headers", None)
            if raw_headers is not None and hasattr(raw_headers, "get"):
                retry_after_s = _parse_model_retry_after(raw_headers.get("retry-after"))
            raise ModelTransportError(
                f"Model endpoint returned HTTP {status_code}{detail}",
                status_code=status_code,
                retry_after_s=retry_after_s,
                transient=status_code in _TRANSIENT_MODEL_HTTP_CODES,
            )

        return HttpResponseData(
            status_code=status_code,
            headers={str(k).lower(): str(v) for k, v in raw_resp.headers.items()},
            body_bytes=bytes(raw_resp.content),
        )

    def _parse_adapter_response(
        self,
        adapter: ModelProviderAdapter,
        response_data: HttpResponseData,
        request: ModelRequest,
        secrets: tuple[str, ...],
    ) -> Mapping[str, Any]:
        try:
            return adapter.parse_response(response_data, request=request)
        except ModelResponseError as exc:
            raise ModelResponseError(_scrub_text(str(exc), secrets)) from None
        except Exception as exc:
            safe_msg = format_safe_model_error(exc, secrets)
            raise ModelResponseError(
                f"Failed to parse model response: {safe_msg}"
            ) from None
