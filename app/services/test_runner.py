"""Concrete subprocess TestRunner for isolated product repositories."""

from __future__ import annotations

import math
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.config import redact_secret
from app.policies.product_mold import _is_forbidden_secret_key
from app.services.repo_manager import RepoPathError, RepositoryManager

DEFAULT_TEST_TIMEOUT_S = 60.0
DEFAULT_MAX_OUTPUT_CHARS = 4000


class TestRunnerConfigError(ValueError):
    """Raised when SubprocessTestRunner configuration is invalid."""

    __test__ = False


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_control_chars(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _collect_mapping_secrets(
    value: Any,
    *,
    parent_is_secret: bool = False,
) -> list[str]:
    collected: list[str] = []
    if isinstance(value, str):
        if parent_is_secret and value.strip():
            collected.append(value)
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            key_secret = parent_is_secret or (
                isinstance(key, str) and _is_forbidden_secret_key(key)
            )
            collected.extend(
                _collect_mapping_secrets(nested, parent_is_secret=key_secret)
            )
    elif isinstance(value, (list, tuple)):
        for item in value:
            collected.extend(
                _collect_mapping_secrets(item, parent_is_secret=parent_is_secret)
            )
    return collected


def _decode_subprocess_output(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _sanitize_output(
    text: str,
    *,
    secrets: Sequence[str],
    max_chars: int,
) -> str:
    cleaned = redact_secret(text.replace("\x00", ""), secrets).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def _is_sensitive_env_name(name: str) -> bool:
    upper = name.upper()
    if upper.startswith("SIMHOURS_"):
        return True
    if _is_forbidden_secret_key(name):
        return True
    return any(
        marker in upper
        for marker in ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDENTIAL", "AUTH")
    )


class SubprocessTestRunner:
    """Run configured verification commands inside a validated product workspace."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
        repo_manager: RepositoryManager | None = None,
        env_overrides: Mapping[str, str] | None = None,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        extra_secrets: Sequence[str] = (),
    ) -> None:
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
            raise TestRunnerConfigError(
                "command must be a non-empty sequence of argument strings."
            )
        clean_cmd: list[str] = []
        for idx, arg in enumerate(command):
            if not _is_non_empty_string(arg) or _has_control_chars(arg):
                raise TestRunnerConfigError(
                    f"command[{idx}] must be a non-empty string without control chars."
                )
            clean_cmd.append(arg)
        if not clean_cmd:
            raise TestRunnerConfigError("command must not be empty.")

        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise TestRunnerConfigError("timeout_s must be a finite number > 0.")

        if (
            isinstance(max_output_chars, bool)
            or not isinstance(max_output_chars, int)
            or max_output_chars < 1
        ):
            raise TestRunnerConfigError(
                "max_output_chars must be an integer >= 1."
            )

        if repo_manager is not None and not isinstance(
            repo_manager, RepositoryManager
        ):
            raise TestRunnerConfigError(
                "repo_manager must be a RepositoryManager instance."
            )

        clean_overrides: dict[str, str] = {}
        if env_overrides is not None:
            if not isinstance(env_overrides, Mapping):
                raise TestRunnerConfigError("env_overrides must be a mapping.")
            for key, val in env_overrides.items():
                if not _is_non_empty_string(key) or _has_control_chars(key):
                    raise TestRunnerConfigError(
                        "env_overrides keys must be non-empty strings."
                    )
                if _is_sensitive_env_name(key):
                    raise TestRunnerConfigError(
                        f"env_overrides cannot set sensitive variable {key!r}."
                    )
                if not isinstance(val, str) or "\x00" in val:
                    raise TestRunnerConfigError(
                        f"env_overrides[{key!r}] must be a string without NUL."
                    )
                clean_overrides[key] = val

        self.command = tuple(clean_cmd)
        self.timeout_s = float(timeout_s)
        self.repo_manager = repo_manager
        self.env_overrides = clean_overrides
        self.max_output_chars = max_output_chars
        self._extra_secrets = tuple(
            s for s in extra_secrets if isinstance(s, str) and s
        )

    def _build_subprocess_env(self) -> tuple[dict[str, str], list[str]]:
        clean_env: dict[str, str] = {}
        stripped_secrets: list[str] = list(self._extra_secrets)

        for key, val in os.environ.items():
            if not isinstance(key, str) or not isinstance(val, str):
                continue
            if _is_sensitive_env_name(key):
                if val.strip():
                    stripped_secrets.append(val)
                continue
            clean_env[key] = val

        clean_env["CI"] = "true"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        clean_env.update(self.env_overrides)
        return clean_env, stripped_secrets

    def _resolve_repo_path(self, context: Mapping[str, Any]) -> Path:
        raw_repo = context.get("repo_path")
        if not _is_non_empty_string(raw_repo) or _has_control_chars(raw_repo):
            raise RepoPathError(
                "Release context is missing a valid 'repo_path'."
            )

        if self.repo_manager is not None:
            canonical = self.repo_manager.validate_repo_path(raw_repo)
            product_id = context.get("product_id")
            if _is_non_empty_string(product_id):
                reg = self.repo_manager.get_product_repo(product_id)
                if reg is None:
                    raise RepoPathError(
                        f"No repository registered for product {product_id!r}."
                    )
                reg_canonical = self.repo_manager.validate_repo_path(
                    reg["repo_path"]
                )
                if canonical != reg_canonical:
                    raise RepoPathError(
                        f"repo_path ({canonical}) does not match registered repository "
                        f"({reg_canonical}) for product {product_id!r}."
                    )
            resolved = canonical
        else:
            raw_path = Path(raw_repo)
            if not raw_path.is_absolute():
                raise RepoPathError(
                    "repo_path must be an absolute path when repo_manager is not set."
                )
            resolved = Path(os.path.normcase(str(raw_path.resolve(strict=False))))

        if not resolved.exists() or not resolved.is_dir():
            raise RepoPathError(
                f"Product repository directory does not exist: {resolved}"
            )
        return resolved

    def __call__(self, context: Mapping[str, Any]) -> dict[str, Any]:
        """Execute verification tests inside the validated product repository."""

        if not isinstance(context, Mapping):
            raise ValueError("context must be a mapping.")

        repo_path = self._resolve_repo_path(context)
        sub_env, env_secrets = self._build_subprocess_env()
        ctx_secrets = _collect_mapping_secrets(context)
        secrets = tuple(dict.fromkeys([*env_secrets, *ctx_secrets]))

        start = time.monotonic()
        try:
            proc = subprocess.run(
                list(self.command),
                cwd=str(repo_path),
                env=sub_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - start
            safe_stdout = _sanitize_output(
                _decode_subprocess_output(exc.stdout),
                secrets=secrets,
                max_chars=self.max_output_chars,
            )
            safe_stderr = _sanitize_output(
                _decode_subprocess_output(exc.stderr),
                secrets=secrets,
                max_chars=self.max_output_chars,
            )
            summary = f"Verification command timed out after {self.timeout_s:g}s."
            return {
                "passed": False,
                "exit_code": None,
                "timed_out": True,
                "command": list(self.command),
                "repo_path": str(repo_path),
                "duration_s": round(elapsed, 4),
                "stdout": safe_stdout,
                "stderr": safe_stderr,
                "summary": summary,
            }
        except OSError as exc:
            elapsed = time.monotonic() - start
            safe_detail = redact_secret(str(exc), secrets)
            return {
                "passed": False,
                "exit_code": None,
                "timed_out": False,
                "command": list(self.command),
                "repo_path": str(repo_path),
                "duration_s": round(elapsed, 4),
                "stdout": "",
                "stderr": "",
                "summary": f"Verification command failed to launch: {safe_detail}",
            }

        elapsed = time.monotonic() - start
        safe_stdout = _sanitize_output(
            proc.stdout or "",
            secrets=secrets,
            max_chars=self.max_output_chars,
        )
        safe_stderr = _sanitize_output(
            proc.stderr or "",
            secrets=secrets,
            max_chars=self.max_output_chars,
        )
        passed = proc.returncode == 0
        if passed:
            summary = (
                safe_stdout
                or f"Verification passed (exit_code=0, duration={elapsed:.2f}s)."
            )
        else:
            detail = safe_stderr or safe_stdout
            if detail:
                summary = (
                    f"Verification failed with exit code {proc.returncode}: {detail}"
                )
            else:
                summary = f"Verification failed with exit code {proc.returncode}."

        return {
            "passed": passed,
            "exit_code": proc.returncode,
            "timed_out": False,
            "command": list(self.command),
            "repo_path": str(repo_path),
            "duration_s": round(elapsed, 4),
            "stdout": safe_stdout,
            "stderr": safe_stderr,
            "summary": summary,
        }


ProductTestRunner = SubprocessTestRunner
