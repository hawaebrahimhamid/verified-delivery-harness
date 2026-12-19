"""Centralized runtime configuration for local Final 1 and Final 2 sandbox execution."""

from __future__ import annotations

import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import find_dotenv, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "orders.sqlite3"
DEFAULT_WORKDIR = (
    Path(tempfile.gettempdir()) / "verified-delivery-harness" / "workdir"
)
DEFAULT_PORT = 8080

ENV_MODEL_OPENAI_BASE_URL = "SIMHOURS_MODEL_OPENAI_BASE_URL"
ENV_MODEL_ANTHROPIC_BASE_URL = "SIMHOURS_MODEL_ANTHROPIC_BASE_URL"
ENV_MODEL_API_KEY = "SIMHOURS_MODEL_API_KEY"
ENV_MODEL_ID = "SIMHOURS_MODEL_ID"
ENV_MODEL_INPUT_USD_PER_1M = "SIMHOURS_MODEL_INPUT_USD_PER_1M"
ENV_MODEL_OUTPUT_USD_PER_1M = "SIMHOURS_MODEL_OUTPUT_USD_PER_1M"
ENV_MODEL_MAX_OUTPUT_TOKENS = "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS"
ENV_BUDGET_USD = "SIMHOURS_BUDGET_USD"
ENV_GIT_REMOTE = "SIMHOURS_GIT_REMOTE"
ENV_WORKDIR = "SIMHOURS_WORKDIR"
ENV_PORT = "PORT"
ENV_DATABASE_PATH = "DATABASE_PATH"

_INTEGER_PATTERN = re.compile(r"^[+-]?[0-9]+$")
_SENSITIVE_PATTERN = re.compile(
    r"(?i)(?:authorization\s*[:=]\s*(?:(?:bearer|basic)\s+)?['\"]?[^\s'\";,}\]]+['\"]?|bearer\s+\S+|basic\s+\S+|swrelay\.v1\.[A-Za-z0-9._-]+|whsec_[A-Za-z0-9+/=_-]+|sk-[A-Za-z0-9._-]{8,})"
)


class RuntimeConfigError(ValueError):
    """Raised when runtime environment configuration fails validation."""


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _read_optional_env_value(
    source: Mapping[str, str],
    env_name: str,
) -> str | None:
    if env_name not in source:
        return None
    raw = source[env_name]
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise RuntimeConfigError(f"{env_name} must be a string.")
    if not raw.strip():
        raise RuntimeConfigError(f"{env_name} must not be whitespace-only.")
    return raw


def redact_secret(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact explicit secret values and common credential patterns from text."""

    cleaned = str(text)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return _SENSITIVE_PATTERN.sub("[REDACTED]", cleaned)


def validate_optional_http_url(
    value: Any,
    field_name: str,
) -> str | None:
    """Validate an optional HTTP(S) base URL without embedded credentials."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeConfigError(
            f"{field_name} must be a non-empty HTTP(S) URL string."
        )
    if _has_control_chars(value) or value != value.strip():
        raise RuntimeConfigError(
            f"{field_name} must not contain leading/trailing whitespace or control characters."
        )

    parsed = urlparse(value)
    hostname = parsed.hostname
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not hostname
        or any(ch.isspace() for ch in hostname)
    ):
        raise RuntimeConfigError(
            f"{field_name} must be a valid HTTP(S) URL with a hostname."
        )
    if parsed.username or parsed.password:
        raise RuntimeConfigError(
            f"{field_name} must not embed credentials."
        )
    return value


def validate_optional_api_key(
    value: Any,
    field_name: str = ENV_MODEL_API_KEY,
) -> str | None:
    """Validate an optional API key string without printing or storing plaintext."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeConfigError(
            f"{field_name} must be a non-empty string when provided."
        )
    if _has_control_chars(value) or any(ch.isspace() for ch in value):
        raise RuntimeConfigError(
            f"{field_name} must not contain whitespace or control characters."
        )
    return value


def validate_optional_model_id(
    value: Any,
    field_name: str = ENV_MODEL_ID,
) -> str | None:
    """Validate an optional pinned model identifier."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeConfigError(
            f"{field_name} must be a non-empty string when provided."
        )
    if _has_control_chars(value) or any(ch.isspace() for ch in value):
        raise RuntimeConfigError(
            f"{field_name} must not contain whitespace or control characters."
        )
    return value


def validate_optional_non_neg_float(
    value: Any,
    field_name: str,
) -> float | None:
    """Validate an optional finite non-negative float (e.g. token pricing rates)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise RuntimeConfigError(
            f"{field_name} must be a finite non-negative number."
        )
    if isinstance(value, str):
        if _has_control_chars(value) or value != value.strip() or not value:
            raise RuntimeConfigError(
                f"{field_name} must be a finite non-negative number without extra whitespace."
            )
        try:
            numeric = float(value)
        except ValueError as exc:
            raise RuntimeConfigError(
                f"{field_name} must be a valid number."
            ) from exc
    elif isinstance(value, (int, float)):
        numeric = float(value)
    else:
        raise RuntimeConfigError(
            f"{field_name} must be a finite non-negative number."
        )

    if not math.isfinite(numeric) or numeric < 0:
        raise RuntimeConfigError(
            f"{field_name} must be a finite non-negative number."
        )
    return numeric


def validate_optional_positive_int(
    value: Any,
    field_name: str,
) -> int | None:
    """Validate an optional positive integer >= 1 (e.g. max output tokens)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise RuntimeConfigError(
            f"{field_name} must be an integer >= 1."
        )
    if isinstance(value, str):
        if (
            _has_control_chars(value)
            or value != value.strip()
            or not _INTEGER_PATTERN.fullmatch(value)
        ):
            raise RuntimeConfigError(
                f"{field_name} must be an integer >= 1."
            )
        parsed = int(value)
    elif isinstance(value, int):
        parsed = value
    else:
        raise RuntimeConfigError(
            f"{field_name} must be an integer >= 1."
        )
    if parsed < 1:
        raise RuntimeConfigError(
            f"{field_name} must be an integer >= 1."
        )
    return parsed


def validate_budget_usd(value: Any) -> float | None:
    """Validate an optional positive finite USD budget limit."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise RuntimeConfigError(
            f"{ENV_BUDGET_USD} must be a positive finite number."
        )

    if isinstance(value, str):
        if _has_control_chars(value) or value != value.strip() or not value:
            raise RuntimeConfigError(
                f"{ENV_BUDGET_USD} must be a positive finite number without extra whitespace."
            )
        try:
            numeric = float(value)
        except ValueError as exc:
            raise RuntimeConfigError(
                f"{ENV_BUDGET_USD} must be a valid number."
            ) from exc
    elif isinstance(value, (int, float)):
        numeric = float(value)
    else:
        raise RuntimeConfigError(
            f"{ENV_BUDGET_USD} must be a positive finite number."
        )

    if not math.isfinite(numeric) or numeric <= 0:
        raise RuntimeConfigError(
            f"{ENV_BUDGET_USD} must be a positive finite number."
        )
    return numeric


def validate_port(value: Any) -> int:
    """Validate a TCP port number (1..65535)."""

    if isinstance(value, bool):
        raise RuntimeConfigError(
            f"{ENV_PORT} must be an integer between 1 and 65535."
        )
    if isinstance(value, str):
        if _has_control_chars(value) or value != value.strip() or not _INTEGER_PATTERN.fullmatch(value):
            raise RuntimeConfigError(
                f"{ENV_PORT} must be an integer between 1 and 65535."
            )
        port = int(value)
    elif isinstance(value, int):
        port = value
    else:
        raise RuntimeConfigError(
            f"{ENV_PORT} must be an integer between 1 and 65535."
        )

    if port < 1 or port > 65535:
        raise RuntimeConfigError(
            f"{ENV_PORT} must be an integer between 1 and 65535."
        )
    return port


def validate_git_remote(value: Any) -> str | None:
    """Validate an optional Git remote URL or path without embedded passwords/tokens."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RuntimeConfigError(
            f"{ENV_GIT_REMOTE} must be a non-empty string when provided."
        )
    if (
        _has_control_chars(value)
        or value != value.strip()
        or any(ch.isspace() for ch in value)
    ):
        raise RuntimeConfigError(
            f"{ENV_GIT_REMOTE} must not contain whitespace or control characters."
        )

    if "://" in value:
        parsed = urlparse(value)
        scheme = parsed.scheme.lower()
        if scheme in {"http", "https"}:
            if not parsed.hostname:
                raise RuntimeConfigError(
                    f"{ENV_GIT_REMOTE} HTTP(S) URL must include a hostname."
                )
            if parsed.username or parsed.password:
                raise RuntimeConfigError(
                    f"{ENV_GIT_REMOTE} must not embed credentials."
                )
        elif parsed.password is not None:
            raise RuntimeConfigError(
                f"{ENV_GIT_REMOTE} must not embed passwords or tokens."
            )
    elif "@" in value and ":" in value:
        user_part = value.split("@", 1)[0]
        if ":" in user_part or not user_part:
            raise RuntimeConfigError(
                f"{ENV_GIT_REMOTE} must not embed passwords or empty userinfo."
            )
    else:
        candidate = Path(value)
        if candidate.drive and not candidate.is_absolute():
            raise RuntimeConfigError(
                f"{ENV_GIT_REMOTE} must not be a drive-relative path."
            )

    return value


def validate_path_setting(
    value: Any,
    field_name: str,
    *,
    reject_memory_sqlite: bool = False,
) -> Path:
    """Validate a filesystem path setting without creating directories."""

    if isinstance(value, bool) or not isinstance(value, (str, Path)):
        raise RuntimeConfigError(
            f"{field_name} must be a non-empty filesystem path."
        )

    text = str(value)
    if not text.strip() or _has_control_chars(text) or text != text.strip():
        raise RuntimeConfigError(
            f"{field_name} must be a valid non-empty path without control characters."
        )
    if reject_memory_sqlite and text.lower() == ":memory:":
        raise RuntimeConfigError(
            f"{field_name} must be a persistent filesystem path, not ':memory:'."
        )

    raw_path = Path(text)
    if raw_path.drive and not raw_path.is_absolute():
        raise RuntimeConfigError(
            f"{field_name} must not be a drive-relative path."
        )

    return raw_path.expanduser().resolve(strict=False)


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated runtime configuration for Final 1 local and Final 2 sandbox execution."""

    model_openai_base_url: str | None = None
    model_anthropic_base_url: str | None = None
    model_api_key: str | None = field(default=None, repr=False)
    model_id: str | None = None
    model_input_usd_per_1m: float | None = None
    model_output_usd_per_1m: float | None = None
    model_max_output_tokens: int | None = None
    budget_usd: float | None = None
    git_remote: str | None = None
    workdir: Path = DEFAULT_WORKDIR
    port: int = DEFAULT_PORT
    database_path: Path = DEFAULT_DATABASE_PATH

    def __repr__(self) -> str:
        key_state = "[REDACTED]" if self.model_api_key else None
        return (
            "RuntimeConfig("
            f"model_openai_base_url={self.model_openai_base_url!r}, "
            f"model_anthropic_base_url={self.model_anthropic_base_url!r}, "
            f"model_api_key={key_state!r}, "
            f"model_id={self.model_id!r}, "
            f"model_input_usd_per_1m={self.model_input_usd_per_1m!r}, "
            f"model_output_usd_per_1m={self.model_output_usd_per_1m!r}, "
            f"model_max_output_tokens={self.model_max_output_tokens!r}, "
            f"budget_usd={self.budget_usd!r}, "
            f"git_remote={self.git_remote!r}, "
            f"workdir={str(self.workdir)!r}, "
            f"port={self.port!r}, "
            f"database_path={str(self.database_path)!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def is_model_configured(self) -> bool:
        return bool(
            self.model_openai_base_url or self.model_anthropic_base_url
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary with secrets redacted."""

        return {
            "model_openai_base_url": self.model_openai_base_url,
            "model_anthropic_base_url": self.model_anthropic_base_url,
            "model_api_key": "[REDACTED]" if self.model_api_key else None,
            "model_id": self.model_id,
            "model_input_usd_per_1m": self.model_input_usd_per_1m,
            "model_output_usd_per_1m": self.model_output_usd_per_1m,
            "model_max_output_tokens": self.model_max_output_tokens,
            "budget_usd": self.budget_usd,
            "git_remote": self.git_remote,
            "workdir": str(self.workdir),
            "port": self.port,
            "database_path": str(self.database_path),
        }

    def scrub_secrets(self, text: str) -> str:
        """Redact configured model API key and common secret patterns from text."""

        secrets = (self.model_api_key,) if self.model_api_key else ()
        return redact_secret(text, secrets)


def load_runtime_dotenv() -> bool:
    """Load `.env` from cwd first if present, falling back to repository search."""

    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        return load_dotenv(dotenv_path=cwd_env)
    return load_dotenv()


def resolve_database_path(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = False,
) -> Path:
    """Resolve DATABASE_PATH or fall back to DEFAULT_DATABASE_PATH."""

    if env is None and load_dotenv_file:
        load_runtime_dotenv()

    source = env if env is not None else os.environ
    raw = _read_optional_env_value(source, ENV_DATABASE_PATH)
    if raw is None:
        return DEFAULT_DATABASE_PATH
    return validate_path_setting(
        raw,
        ENV_DATABASE_PATH,
        reject_memory_sqlite=True,
    )


def resolve_workdir(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = False,
) -> Path:
    """Resolve SIMHOURS_WORKDIR or fall back to DEFAULT_WORKDIR."""

    if env is None and load_dotenv_file:
        load_runtime_dotenv()

    source = env if env is not None else os.environ
    raw = _read_optional_env_value(source, ENV_WORKDIR)
    if raw is None:
        return DEFAULT_WORKDIR
    return validate_path_setting(raw, ENV_WORKDIR)


def load_runtime_config(
    env: Mapping[str, str] | None = None,
    *,
    load_dotenv_file: bool = False,
) -> RuntimeConfig:
    """Load and validate runtime configuration with safe local defaults."""

    if env is None and load_dotenv_file:
        load_runtime_dotenv()

    source = env if env is not None else os.environ

    raw_openai_url = _read_optional_env_value(source, ENV_MODEL_OPENAI_BASE_URL)
    raw_anthropic_url = _read_optional_env_value(
        source, ENV_MODEL_ANTHROPIC_BASE_URL
    )
    raw_api_key = _read_optional_env_value(source, ENV_MODEL_API_KEY)
    raw_model_id = _read_optional_env_value(source, ENV_MODEL_ID)
    raw_in_rate = _read_optional_env_value(source, ENV_MODEL_INPUT_USD_PER_1M)
    raw_out_rate = _read_optional_env_value(source, ENV_MODEL_OUTPUT_USD_PER_1M)
    raw_max_out_tokens = _read_optional_env_value(
        source, ENV_MODEL_MAX_OUTPUT_TOKENS
    )
    raw_budget = _read_optional_env_value(source, ENV_BUDGET_USD)
    raw_git_remote = _read_optional_env_value(source, ENV_GIT_REMOTE)
    raw_workdir = _read_optional_env_value(source, ENV_WORKDIR)
    raw_port = _read_optional_env_value(source, ENV_PORT)
    raw_db_path = _read_optional_env_value(source, ENV_DATABASE_PATH)

    return RuntimeConfig(
        model_openai_base_url=validate_optional_http_url(
            raw_openai_url,
            ENV_MODEL_OPENAI_BASE_URL,
        ),
        model_anthropic_base_url=validate_optional_http_url(
            raw_anthropic_url,
            ENV_MODEL_ANTHROPIC_BASE_URL,
        ),
        model_api_key=validate_optional_api_key(
            raw_api_key,
            ENV_MODEL_API_KEY,
        ),
        model_id=validate_optional_model_id(
            raw_model_id,
            ENV_MODEL_ID,
        ),
        model_input_usd_per_1m=validate_optional_non_neg_float(
            raw_in_rate,
            ENV_MODEL_INPUT_USD_PER_1M,
        ),
        model_output_usd_per_1m=validate_optional_non_neg_float(
            raw_out_rate,
            ENV_MODEL_OUTPUT_USD_PER_1M,
        ),
        model_max_output_tokens=validate_optional_positive_int(
            raw_max_out_tokens,
            ENV_MODEL_MAX_OUTPUT_TOKENS,
        ),
        budget_usd=validate_budget_usd(raw_budget),
        git_remote=validate_git_remote(raw_git_remote),
        workdir=(
            validate_path_setting(raw_workdir, ENV_WORKDIR)
            if raw_workdir is not None
            else DEFAULT_WORKDIR
        ),
        port=validate_port(raw_port) if raw_port is not None else DEFAULT_PORT,
        database_path=(
            validate_path_setting(
                raw_db_path,
                ENV_DATABASE_PATH,
                reject_memory_sqlite=True,
            )
            if raw_db_path is not None
            else DEFAULT_DATABASE_PATH
        ),
    )
