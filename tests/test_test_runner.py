from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager

import mcp.types as types
import pytest

from app.handlers import order_status, submit_order
from app.order_store import OrderStore
from app.policies.model_router import ModelRouter
from app.policies.product_mold import create_product_mold
from app.services.builder import Builder
from app.services.halden_trail import HaldenTrailClient
from app.services.release_manager import ReleaseManager
from app.services.repo_manager import RepoPathError, RepositoryManager
from app.services.test_runner import SubprocessTestRunner, TestRunnerConfigError


def _setup_workspace(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite3")
    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    repo_manager = RepositoryManager(store, repos_root, harness_root)
    repo_manager.register_product_repo("prod-1", "prod-1")
    ws = repo_manager.ensure_product_workspace("prod-1")
    return store, repo_manager, repos_root, ws


def test_subprocess_test_runner_validates_config():
    with pytest.raises(TestRunnerConfigError):
        SubprocessTestRunner([])
    with pytest.raises(TestRunnerConfigError):
        SubprocessTestRunner("pytest")  # type: ignore[arg-type]
    with pytest.raises(TestRunnerConfigError):
        SubprocessTestRunner([sys.executable], timeout_s=0)
    with pytest.raises(TestRunnerConfigError):
        SubprocessTestRunner(
            [sys.executable],
            env_overrides={"SIMHOURS_RELAY_KEY": "bad"},
        )


def test_subprocess_test_runner_success_and_secret_scrubbing(tmp_path, monkeypatch):
    _, repo_manager, _, ws = _setup_workspace(tmp_path)
    repo_manager.write_workspace_file(
        "prod-1",
        "test_ok.py",
        (
            "import os\n"
            "def test_pass():\n"
            "    assert 'SIMHOURS_RELAY_KEY' not in os.environ\n"
            "    assert 'FACTORY_TOKEN' not in os.environ\n"
            "    print('ALL_GREEN')\n"
        ),
    )

    monkeypatch.setenv("SIMHOURS_RELAY_KEY", "swrelay.v1.secret-child-111")
    monkeypatch.setenv("FACTORY_TOKEN", "ftok-secret-child-222")

    runner = SubprocessTestRunner(
        [sys.executable, "-m", "pytest", "-q", "-s"],
        timeout_s=30.0,
        repo_manager=repo_manager,
        extra_secrets=("extra-runner-secret-333",),
    )
    res = runner(
        {
            "product_id": "prod-1",
            "repo_path": str(ws),
            "order": {"world": {"app_token": "atok-ctx-444"}},
        }
    )

    assert res["passed"] is True
    assert res["exit_code"] == 0
    assert res["timed_out"] is False
    assert "ALL_GREEN" in res["stdout"]
    assert "passed" in res["stdout"].lower()

    # Verify secret values explicitly printed by a script are still scrubbed.
    leaky_runner = SubprocessTestRunner(
        [
            sys.executable,
            "-c",
            "print('leak swrelay.v1.secret-child-111 and ftok-secret-child-222 and atok-ctx-444')",
        ],
        timeout_s=10.0,
        repo_manager=repo_manager,
    )
    leak_res = leaky_runner(
        {
            "product_id": "prod-1",
            "repo_path": str(ws),
            "order": {"world": {"app_token": "atok-ctx-444"}},
        }
    )
    assert leak_res["passed"] is True
    for secret in ("swrelay.v1.secret-child-111", "ftok-secret-child-222", "atok-ctx-444"):
        assert secret not in leak_res["stdout"]
        assert secret not in leak_res["summary"]
    assert "[REDACTED]" in leak_res["stdout"]


def test_subprocess_test_runner_failure_and_timeout(tmp_path):
    _, repo_manager, _, ws = _setup_workspace(tmp_path)
    repo_manager.write_workspace_file(
        "prod-1",
        "test_fail.py",
        "def test_broken():\n    assert 1 == 2\n",
    )

    failing_runner = SubprocessTestRunner(
        [sys.executable, "-m", "pytest", "-q"],
        timeout_s=30.0,
        repo_manager=repo_manager,
    )
    fail_res = failing_runner({"product_id": "prod-1", "repo_path": str(ws)})
    assert fail_res["passed"] is False
    assert fail_res["exit_code"] != 0
    assert fail_res["timed_out"] is False
    assert "exit code" in fail_res["summary"].lower()

    timeout_runner = SubprocessTestRunner(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_s=0.15,
        repo_manager=repo_manager,
    )
    timeout_res = timeout_runner({"product_id": "prod-1", "repo_path": str(ws)})
    assert timeout_res["passed"] is False
    assert timeout_res["timed_out"] is True
    assert timeout_res["exit_code"] is None
    assert "timed out" in timeout_res["summary"].lower()


def test_subprocess_test_runner_rejects_traversal_and_unregistered_paths(tmp_path):
    _, repo_manager, _, _ = _setup_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    runner = SubprocessTestRunner(
        [sys.executable, "-c", "print('should-not-run')"],
        repo_manager=repo_manager,
    )

    for bad_repo in (str(outside), "../outside", "", "bad\x00path"):
        with pytest.raises(RepoPathError):
            runner({"product_id": "prod-1", "repo_path": bad_repo})

    with pytest.raises(RepoPathError, match="does not match registered"):
        repo_manager.register_product_repo("prod-other", "prod-other")
        repo_manager.ensure_product_workspace("prod-other")
        runner(
            {
                "product_id": "prod-1",
                "repo_path": str(tmp_path / "product_repos" / "prod-other"),
            }
        )


def test_release_manager_integration_with_builder_git_and_test_runner(
    tmp_path,
    monkeypatch,
):
    store = OrderStore(tmp_path / "orders.sqlite3")
    monkeypatch.setattr("app.handlers.orders", store)

    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    repo_manager = RepositoryManager(store, repos_root, harness_root)

    router = ModelRouter(
        {
            "harnesses": {"h": {"available": True, "models": ["m"]}},
            "models": {"m": {"available": True}},
            "stage_routes": {},
            "default_route": {"harness": "h", "model": "m"},
        }
    )

    submit_order(
        order_id="ord-int-1",
        run_id="run-int",
        kind="new_product",
        client_name="Client",
        request_text="Build calculator",
        world={"mcp_url": "https://sim.example.test/mcp"},
        virtual_now="2026-12-19T00:00:00Z",
        product_id="prod-int",
    )
    store.save_product_mold(
        create_product_mold(
            product_id="prod-int",
            order_id="ord-int-1",
            purpose="Calculator",
            virtual_now="2026-12-19T00:00:00Z",
            completeness_status="ready_for_build",
        )
    )
    repo_manager.register_product_repo("prod-int", "prod-int")

    def stage_executor(req):
        if req["stage"] == "implement":
            return {
                "outcome": "passed",
                "tokens": 100,
                "cost": 0.01,
                "files": {
                    "calc.py": "def add(a, b):\n    return a + b\n",
                    "test_calc.py": "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
                },
            }
        return {"outcome": "passed", "tokens": 50, "cost": 0.005}

    builder = Builder(
        store=store,
        router=router,
        repo_manager=repo_manager,
        stage_executor=stage_executor,
        initialize_workspace=True,
        auto_commit=True,
    )
    build_out = builder.run_build("ord-int-1", "2026-12-19T00:05:00Z")
    assert build_out["status"] == "evaluated"
    real_sha = build_out["stages"][-1]["commit"]
    assert real_sha is not None and len(real_sha) == 40

    class FakeFactorySession:
        async def initialize(self):
            return None

        async def call_tool(self, name, arguments=None):
            assert name == "mark_build_complete"
            return types.CallToolResult(
                content=[],
                structuredContent={
                    "order_id": arguments["order_id"],
                    "product_id": arguments["release"]["product_id"],
                    "version": arguments["release"]["version"],
                    "seq": 1,
                    "repeat": False,
                },
                isError=False,
            )

    @asynccontextmanager
    async def session_factory(url, tok):
        yield FakeFactorySession()

    halden = HaldenTrailClient(
        "https://sim.example.test/mcp",
        "ftok-int",
        session_factory=session_factory,
    )

    test_runner = SubprocessTestRunner(
        [sys.executable, "-m", "pytest", "-q"],
        timeout_s=30.0,
        repo_manager=repo_manager,
    )

    def deployer(ctx):
        sha = repo_manager.verify_commit_exists(ctx["product_id"], ctx["evaluate_record"]["commit"])
        return {
            "product_id": ctx["product_id"],
            "version": "1.0.0",
            "repo_url": "https://git.example.com/org/prod-int",
            "commit_sha": sha,
            "image_digest": "sha256:" + ("a" * 64),
            "endpoints": {"api": "https://prod-int.example.com/api"},
        }

    rm = ReleaseManager(
        store=store,
        halden_client=halden,
        repo_manager=repo_manager,
        test_runner=test_runner,
        deployer=deployer,
    )
    rel_out = asyncio.run(rm.publish_release("ord-int-1", "2026-12-19T00:10:00Z"))
    assert rel_out["status"] == "published"
    assert rel_out["release"]["commit_sha"] == real_sha
    assert order_status("ord-int-1")["state"] == "live"
