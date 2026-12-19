import logging
import os
from pathlib import Path

import pytest

from app.config import (
    DEFAULT_DATABASE_PATH,
    DEFAULT_PORT,
    DEFAULT_WORKDIR,
    PROJECT_ROOT,
    RuntimeConfigError,
    load_runtime_config,
    redact_secret,
    resolve_database_path,
    resolve_workdir,
    validate_budget_usd,
    validate_git_remote,
    validate_port,
)
from app.order_store import DATABASE_PATH, OrderStore, orders
from app.relay import RelayClient


def test_defaults_when_optional_environment_variables_are_absent():
    cfg = load_runtime_config({})

    assert cfg.model_openai_base_url is None
    assert cfg.model_anthropic_base_url is None
    assert cfg.model_api_key is None
    assert cfg.budget_usd is None
    assert cfg.git_remote is None
    assert cfg.workdir == DEFAULT_WORKDIR
    assert cfg.port == DEFAULT_PORT
    assert cfg.database_path == DEFAULT_DATABASE_PATH
    assert cfg.is_model_configured is False
    assert not cfg.workdir.is_relative_to(PROJECT_ROOT)
    assert DATABASE_PATH == DEFAULT_DATABASE_PATH
    assert orders.db_path == DEFAULT_DATABASE_PATH


def test_reads_valid_environment_values_and_resolves_paths(tmp_path):
    custom_db = tmp_path / "db" / "custom.sqlite3"
    custom_workdir = tmp_path / "workdir"
    synthetic_key = "sk-synthetic-model-key-123456"

    cfg = load_runtime_config(
        {
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openai-gw.example.com/v1",
            "SIMHOURS_MODEL_ANTHROPIC_BASE_URL": "https://anthropic-gw.example.com",
            "SIMHOURS_MODEL_API_KEY": synthetic_key,
            "SIMHOURS_BUDGET_USD": "12.50",
            "SIMHOURS_GIT_REMOTE": "https://git.example.com/org/product-repo.git",
            "SIMHOURS_WORKDIR": str(custom_workdir),
            "PORT": "9090",
            "DATABASE_PATH": str(custom_db),
        }
    )

    assert cfg.model_openai_base_url == "https://openai-gw.example.com/v1"
    assert cfg.model_anthropic_base_url == "https://anthropic-gw.example.com"
    assert cfg.model_api_key == synthetic_key
    assert cfg.budget_usd == 12.5
    assert cfg.git_remote == "https://git.example.com/org/product-repo.git"
    assert cfg.workdir == custom_workdir.resolve(strict=False)
    assert cfg.port == 9090
    assert cfg.database_path == custom_db.resolve(strict=False)
    assert cfg.is_model_configured is True
    # Config loading must not create directories or touch disk.
    assert not custom_workdir.exists()
    assert not custom_db.parent.exists()


@pytest.mark.parametrize(
    "bad_port",
    ["0", "-1", "65536", "8080.5", "abc", "   ", "8080\n", " 8080"],
)
def test_rejects_invalid_port_values(bad_port):
    with pytest.raises(RuntimeConfigError):
        load_runtime_config({"PORT": bad_port})


@pytest.mark.parametrize("bad_port_obj", [0, 65536, True, False, 80.5])
def test_validate_port_rejects_non_int_and_bool(bad_port_obj):
    with pytest.raises(RuntimeConfigError):
        validate_port(bad_port_obj)


@pytest.mark.parametrize(
    "bad_budget",
    ["0", "-5", "-0.01", "nan", "inf", "-inf", "abc", "   ", "10\n", " 10"],
)
def test_rejects_invalid_budget_values(bad_budget):
    with pytest.raises(RuntimeConfigError):
        load_runtime_config({"SIMHOURS_BUDGET_USD": bad_budget})


@pytest.mark.parametrize(
    "bad_budget_obj",
    [0, -1, float("nan"), float("inf"), True, False],
)
def test_validate_budget_rejects_non_positive_or_bool(bad_budget_obj):
    with pytest.raises(RuntimeConfigError):
        validate_budget_usd(bad_budget_obj)


def test_missing_or_partial_optional_model_configuration_allowed():
    only_relay_like_env = load_runtime_config(
        {
            "PORT": "8081",
        }
    )
    assert only_relay_like_env.is_model_configured is False
    assert only_relay_like_env.model_api_key is None
    assert only_relay_like_env.port == 8081

    empty_strings = load_runtime_config(
        {
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "",
            "SIMHOURS_MODEL_ANTHROPIC_BASE_URL": "",
            "SIMHOURS_MODEL_API_KEY": "",
            "SIMHOURS_BUDGET_USD": "",
            "SIMHOURS_GIT_REMOTE": "",
            "SIMHOURS_WORKDIR": "",
            "PORT": "",
            "DATABASE_PATH": "",
        }
    )
    assert empty_strings == load_runtime_config({})

    only_openai = load_runtime_config(
        {"SIMHOURS_MODEL_OPENAI_BASE_URL": "http://localhost:4000/v1"}
    )
    assert only_openai.is_model_configured is True
    assert only_openai.model_anthropic_base_url is None


@pytest.mark.parametrize(
    "env_key,bad_url",
    [
        ("SIMHOURS_MODEL_OPENAI_BASE_URL", "not-a-url"),
        ("SIMHOURS_MODEL_OPENAI_BASE_URL", "ftp://model.example.com"),
        ("SIMHOURS_MODEL_OPENAI_BASE_URL", "https://user:pass@model.example.com"),
        ("SIMHOURS_MODEL_OPENAI_BASE_URL", " https://model.example.com"),
        ("SIMHOURS_MODEL_ANTHROPIC_BASE_URL", "https://"),
        ("SIMHOURS_MODEL_ANTHROPIC_BASE_URL", "https://model.example.com\n"),
    ],
)
def test_rejects_invalid_model_urls(env_key, bad_url):
    with pytest.raises(RuntimeConfigError):
        load_runtime_config({env_key: bad_url})


@pytest.mark.parametrize(
    "bad_remote",
    [
        "https://user:secret@git.example.com/org/repo.git",
        "https://token@git.example.com/org/repo.git",
        "ssh://git:pass@git.example.com/org/repo.git",
        "git:pass@git.example.com:org/repo.git",
        "https://git.example.com/repo.git\n",
        "   ",
        " https://git.example.com/repo.git",
    ],
)
def test_rejects_unsafe_or_credential_bearing_git_remotes(bad_remote):
    with pytest.raises(RuntimeConfigError):
        load_runtime_config({"SIMHOURS_GIT_REMOTE": bad_remote})


def test_accepts_safe_git_remote_formats(tmp_path):
    assert (
        validate_git_remote("https://git.example.com/org/repo.git")
        == "https://git.example.com/org/repo.git"
    )
    assert (
        validate_git_remote("ssh://git@git.example.com/org/repo.git")
        == "ssh://git@git.example.com/org/repo.git"
    )
    assert (
        validate_git_remote("git@git.example.com:org/repo.git")
        == "git@git.example.com:org/repo.git"
    )
    local_bare = str(tmp_path / "bare-repo.git")
    assert validate_git_remote(local_bare) == local_bare


def test_secret_redaction_in_repr_str_safe_dict_and_logs(caplog):
    synthetic_key = "sk-synthetic-never-leak-987654"
    cfg = load_runtime_config(
        {
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://gateway.example.com/v1",
            "SIMHOURS_MODEL_API_KEY": synthetic_key,
        }
    )

    assert synthetic_key not in repr(cfg)
    assert synthetic_key not in str(cfg)
    assert "[REDACTED]" in repr(cfg)

    safe_summary = cfg.to_safe_dict()
    assert safe_summary["model_api_key"] == "[REDACTED]"
    assert synthetic_key not in str(safe_summary)

    with caplog.at_level(logging.INFO):
        logger = logging.getLogger("test.runtime_config")
        logger.info("Loaded config: %s", cfg)
        err_msg = cfg.scrub_secrets(
            f"Gateway call failed with key={synthetic_key} and Authorization: Bearer {synthetic_key}"
        )
        logger.warning("%s", err_msg)

    assert synthetic_key not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert "swrelay.v1." not in redact_secret(
        "Bearer swrelay.v1.secret-token-xyz"
    )


def test_rejects_invalid_model_api_key_whitespace_and_control_chars():
    for bad_key in ("   ", "sk-has space", "sk-has\nnewline", "sk-has\x00nul"):
        with pytest.raises(RuntimeConfigError):
            load_runtime_config({"SIMHOURS_MODEL_API_KEY": bad_key})


def test_configurable_database_path_updates_default_order_store(
    tmp_path,
    monkeypatch,
):
    custom_db = tmp_path / "nested" / "runtime_orders.sqlite3"
    monkeypatch.setenv("DATABASE_PATH", str(custom_db))

    resolved = resolve_database_path()
    assert resolved == custom_db.resolve(strict=False)

    store = OrderStore()
    assert store.db_path == custom_db.resolve(strict=False)
    assert store.db_path.exists()

    store["ord-cfg-1"] = {"order_id": "ord-cfg-1", "state": "queued"}
    reopened = OrderStore()
    assert reopened["ord-cfg-1"]["state"] == "queued"

    # Explicit db_path always overrides DATABASE_PATH env var.
    explicit_db = tmp_path / "explicit.sqlite3"
    explicit_store = OrderStore(explicit_db)
    assert explicit_store.db_path == explicit_db
    assert len(explicit_store) == 0


def test_rejects_invalid_database_and_workdir_paths():
    for bad_path in ("   ", ":memory:", "bad\npath", "bad\x00path", " path"):
        with pytest.raises(RuntimeConfigError):
            load_runtime_config({"DATABASE_PATH": bad_path})

    for bad_workdir in ("   ", "bad\nworkdir", "bad\x00workdir", " workdir"):
        with pytest.raises(RuntimeConfigError):
            load_runtime_config({"SIMHOURS_WORKDIR": bad_workdir})

    if os.name == "nt":
        with pytest.raises(RuntimeConfigError):
            load_runtime_config({"DATABASE_PATH": "C:relative.sqlite3"})
        with pytest.raises(RuntimeConfigError):
            load_runtime_config({"SIMHOURS_WORKDIR": "C:relative-workdir"})


def test_configurable_workdir_resolution(tmp_path, monkeypatch):
    workdir = tmp_path / "sandbox-work"
    monkeypatch.setenv("SIMHOURS_WORKDIR", str(workdir))

    assert resolve_workdir() == workdir.resolve(strict=False)
    assert not workdir.exists()


def test_backward_compatibility_with_final1_relay_config(monkeypatch):
    for var in (
        "SIMHOURS_MODEL_OPENAI_BASE_URL",
        "SIMHOURS_MODEL_ANTHROPIC_BASE_URL",
        "SIMHOURS_MODEL_API_KEY",
        "SIMHOURS_BUDGET_USD",
        "SIMHOURS_GIT_REMOTE",
        "SIMHOURS_WORKDIR",
        "PORT",
        "DATABASE_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("SIMHOURS_RELAY_URL", "https://relay.example.com/api/mcp/relay")
    monkeypatch.setenv("SIMHOURS_RELAY_KEY", "swrelay.v1.synthetic-final1-key")

    runtime_cfg = load_runtime_config()
    relay_client = RelayClient.from_env()

    assert runtime_cfg.database_path == DEFAULT_DATABASE_PATH
    assert runtime_cfg.port == DEFAULT_PORT
    assert runtime_cfg.is_model_configured is False
    assert relay_client.relay_url == "https://relay.example.com/api/mcp/relay"


def test_openrouter_pinned_model_and_cost_config_validation_and_gitignore():
    cfg = load_runtime_config(
        {
            "SIMHOURS_MODEL_OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "SIMHOURS_MODEL_API_KEY": "sk-or-v1-synthetic-000",
            "SIMHOURS_MODEL_ID": "openai/gpt-4o-mini",
            "SIMHOURS_BUDGET_USD": "2.50",
            "SIMHOURS_MODEL_INPUT_USD_PER_1M": "0.15",
            "SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "0.60",
            "SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "2048",
        }
    )
    assert cfg.model_id == "openai/gpt-4o-mini"
    assert cfg.model_input_usd_per_1m == 0.15
    assert cfg.model_output_usd_per_1m == 0.60
    assert cfg.model_max_output_tokens == 2048
    assert cfg.to_safe_dict()["model_api_key"] == "[REDACTED]"
    assert cfg.to_safe_dict()["model_id"] == "openai/gpt-4o-mini"

    for bad_env in (
        {"SIMHOURS_MODEL_ID": "   "},
        {"SIMHOURS_MODEL_ID": "openai/gpt 4o"},
        {"SIMHOURS_MODEL_INPUT_USD_PER_1M": "-0.01"},
        {"SIMHOURS_MODEL_OUTPUT_USD_PER_1M": "NaN"},
        {"SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "0"},
        {"SIMHOURS_MODEL_MAX_OUTPUT_TOKENS": "abc"},
    ):
        with pytest.raises(RuntimeConfigError):
            load_runtime_config(bad_env)

    # Confirm .env remains listed in .gitignore.
    from pathlib import Path

    gitignore_lines = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(
        encoding="utf-8"
    ).splitlines()
    assert ".env" in gitignore_lines
