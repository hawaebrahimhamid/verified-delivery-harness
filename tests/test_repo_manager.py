import os
import subprocess
from pathlib import Path

import pytest

from app.order_store import OrderStore
from app.services.repo_manager import (
    RepoConflictError,
    RepoGitError,
    RepoPathError,
    RepositoryManager,
)


def _create_dir_symlink(link_path: Path, target_path: Path) -> None:
    try:
        os.symlink(target_path, link_path, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlinks are not supported in this environment: {exc}")


@pytest.fixture
def repo_setup(tmp_path):
    repos_root = tmp_path / "product_repos"
    repos_root.mkdir()
    harness_root = tmp_path / "verified-delivery-harness"
    harness_root.mkdir()
    store = OrderStore(tmp_path / "test_orders.sqlite3")
    manager = RepositoryManager(
        store=store,
        repos_root=repos_root,
        harness_root=harness_root,
    )
    return manager, store, repos_root, harness_root


def test_registers_valid_nonexistent_path_without_creating_directory(
    repo_setup,
):
    manager, store, repos_root, _ = repo_setup
    candidate = repos_root / "prod-001"
    assert not candidate.exists()

    registered = manager.register_product_repo("prod-001", candidate)

    assert not candidate.exists()
    assert registered == {
        "product_id": "prod-001",
        "repo_path": os.path.normcase(str(candidate.resolve(strict=False))),
    }
    assert Path(registered["repo_path"]) == candidate.resolve(strict=False)
    assert manager.get_product_repo("prod-001") == registered
    assert store.get_product_repo("prod-001") == registered


def test_rejects_candidate_equal_to_root(repo_setup):
    manager, store, repos_root, _ = repo_setup

    for candidate in (repos_root, repos_root / ".", "."):
        with pytest.raises(RepoPathError):
            manager.register_product_repo("prod-root", candidate)

    assert store.get_product_repo("prod-root") is None


def test_rejects_path_traversal_outside_root(repo_setup):
    manager, store, repos_root, _ = repo_setup

    traversal_paths = [
        repos_root / ".." / "escaped",
        repos_root / "nested" / ".." / ".." / "escaped",
        "../escaped",
        "nested/../../escaped",
    ]

    for candidate in traversal_paths:
        with pytest.raises(RepoPathError):
            manager.register_product_repo("prod-escape", candidate)

    assert store.get_product_repo("prod-escape") is None


def test_rejects_absolute_path_and_sibling_prefix_outside_root(
    repo_setup,
    tmp_path,
):
    manager, store, repos_root, _ = repo_setup

    outside = tmp_path / "elsewhere" / "prod-001"
    sibling_same_prefix = Path(f"{repos_root}_other") / "prod-001"

    for candidate in (outside, sibling_same_prefix):
        with pytest.raises(RepoPathError):
            manager.register_product_repo("prod-outside", candidate)

    assert store.get_product_repo("prod-outside") is None


def test_rejects_symlink_pointing_outside_root(repo_setup, tmp_path):
    manager, store, repos_root, _ = repo_setup
    outside_target = tmp_path / "outside_target"
    outside_target.mkdir()

    symlink_path = repos_root / "prod-link"
    _create_dir_symlink(symlink_path, outside_target)

    with pytest.raises(RepoPathError):
        manager.register_product_repo("prod-symlink-out", symlink_path)

    assert store.get_product_repo("prod-symlink-out") is None


def test_allows_symlink_pointing_inside_root(repo_setup):
    manager, store, repos_root, _ = repo_setup
    real_target = repos_root / "real_target"
    real_target.mkdir()

    symlink_path = repos_root / "prod-alias"
    _create_dir_symlink(symlink_path, real_target)

    registered = manager.register_product_repo("prod-symlink-in", symlink_path)

    assert registered == {
        "product_id": "prod-symlink-in",
        "repo_path": os.path.normcase(str(real_target.resolve(strict=False))),
    }
    assert Path(registered["repo_path"]) == real_target.resolve(strict=False)
    assert store.get_product_repo("prod-symlink-in") == registered


def test_rejects_harness_root_and_overlapping_paths_in_both_directions(
    tmp_path,
):
    store = OrderStore(tmp_path / "test_orders.sqlite3")

    # Case 1: harness_root sits inside repos_root (overlapping parent/child).
    repos_root = tmp_path / "workspace"
    harness_root = repos_root / "verified-delivery-harness"
    inside_harness = harness_root / "subproject"
    harness_root.mkdir(parents=True)

    manager = RepositoryManager(
        store=store,
        repos_root=repos_root,
        harness_root=harness_root,
    )

    with pytest.raises(RepoPathError):
        manager.register_product_repo("prod-harness", harness_root)

    with pytest.raises(RepoPathError):
        manager.register_product_repo("prod-in-harness", inside_harness)

    # Case 2: candidate inside repos_root contains harness_root.
    container_candidate = repos_root / "outer"
    nested_harness = container_candidate / "verified-delivery-harness"
    nested_harness.mkdir(parents=True)

    nested_manager = RepositoryManager(
        store=store,
        repos_root=repos_root,
        harness_root=nested_harness,
    )

    with pytest.raises(RepoPathError):
        nested_manager.register_product_repo(
            "prod-contains-harness",
            container_candidate,
        )

    assert store.get_product_repo("prod-harness") is None
    assert store.get_product_repo("prod-in-harness") is None
    assert store.get_product_repo("prod-contains-harness") is None


def test_one_product_one_repo_conflicts_and_idempotency(repo_setup):
    manager, store, repos_root, _ = repo_setup
    path_a = repos_root / "prod-a"
    path_b = repos_root / "prod-b"

    first = manager.register_product_repo("prod-a", path_a)
    again = manager.register_product_repo("prod-a", "prod-a")
    assert again == first

    # Existing product cannot change its registered path.
    with pytest.raises(RepoConflictError):
        manager.register_product_repo("prod-a", path_b)
    assert store.get_product_repo("prod-a") == first

    # Two products cannot register the same canonical path.
    with pytest.raises(RepoConflictError):
        manager.register_product_repo("prod-b", path_a)
    assert store.get_product_repo("prod-b") is None


def test_windows_path_comparison_and_case_handling(repo_setup):
    manager, store, repos_root, harness_root = repo_setup

    # Alternate separator/case pointing to existing repos_root and harness_root.
    lowered_harness = str(harness_root).lower().replace("\\", "/")
    with pytest.raises(RepoPathError):
        manager.register_product_repo("prod-win-harness", lowered_harness)

    lowered_root_candidate = f"{str(repos_root).lower()}/Prod-Win"
    first = manager.register_product_repo("prod-win", lowered_root_candidate)

    # On Windows, mixed-case equivalent path for the same product is idempotent,
    # and a different product cannot register the same nonexistent path with
    # different casing.
    if os.name == "nt":
        upper_candidate = f"{str(repos_root).upper()}/prod-win"
        again = manager.register_product_repo("prod-win", upper_candidate)
        assert again == first

        with pytest.raises(RepoConflictError):
            manager.register_product_repo("prod-win-other", upper_candidate)
        assert store.get_product_repo("prod-win-other") is None
    else:
        exact_again = manager.register_product_repo(
            "prod-win",
            repos_root / "Prod-Win",
        )
        assert exact_again == first

        distinct = manager.register_product_repo(
            "prod-win-other",
            repos_root / "prod-win",
        )
        assert distinct["product_id"] == "prod-win-other"

    assert store.get_product_repo("prod-win") == first


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123, "bad\x00id"])
def test_rejects_invalid_product_ids_without_writing(repo_setup, bad_id):
    manager, _, repos_root, _ = repo_setup

    with pytest.raises(RepoPathError):
        manager.register_product_repo(bad_id, repos_root / "valid-dir")

    with pytest.raises(RepoPathError):
        manager.get_product_repo(bad_id)


@pytest.mark.parametrize("bad_path", ["", "   ", None, 123, "bad\x00path"])
def test_rejects_invalid_repo_paths_without_writing(repo_setup, bad_path):
    manager, store, _, _ = repo_setup

    with pytest.raises(RepoPathError):
        manager.register_product_repo("prod-001", bad_path)

    assert store.get_product_repo("prod-001") is None


@pytest.mark.skipif(
    os.name != "nt",
    reason="Drive-relative paths apply only on Windows.",
)
def test_rejects_windows_drive_relative_path(repo_setup):
    manager, store, repos_root, _ = repo_setup
    drive = repos_root.drive or "C:"

    for candidate in (f"{drive}subdir", "D:other"):
        with pytest.raises(RepoPathError):
            manager.register_product_repo("prod-drive-rel", candidate)

    assert store.get_product_repo("prod-drive-rel") is None


def test_ensure_workspace_initializes_isolated_git_repo_and_captures_real_commit(
    repo_setup,
):
    manager, _, repos_root, _ = repo_setup
    registered = manager.register_product_repo("prod-git", "prod-git")
    assert not Path(registered["repo_path"]).exists()

    ws = manager.ensure_product_workspace("prod-git")
    assert ws.is_dir()
    assert (ws / ".git").exists()
    assert manager.get_head_commit("prod-git") is None
    assert manager.has_workspace_changes("prod-git") is False

    # Confirm empty workspace refuses commit by default (never fabricates SHA).
    with pytest.raises(RepoGitError, match="No workspace changes"):
        manager.commit_workspace("prod-git", "Empty commit should fail")

    written = manager.write_workspace_files(
        "prod-git",
        {
            "app/__init__.py": "",
            "app/service.py": "def run():\n    return {'ok': True}\n",
            "tests/test_service.py": "from app.service import run\n\ndef test_ok():\n    assert run()['ok'] is True\n",
        },
    )
    assert len(written) == 3
    assert manager.has_workspace_changes("prod-git") is True

    sha = manager.commit_workspace("prod-git", "feat: initial product app")
    assert len(sha) == 40
    assert manager.get_head_commit("prod-git") == sha
    assert manager.verify_commit_exists("prod-git", sha) == sha
    assert manager.has_workspace_changes("prod-git") is False

    # Cross-check SHA directly with git log inside the isolated repo.
    git_log = subprocess.run(
        ["git", "-C", str(ws), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert git_log.stdout.strip().lower() == sha

    # Non-existent/fabricated SHA must fail verification.
    with pytest.raises(RepoGitError, match="does not exist"):
        manager.verify_commit_exists("prod-git", "deadbeef")


def test_workspace_rejects_parent_git_repo_and_path_traversal_atomically(
    tmp_path,
):
    store = OrderStore(tmp_path / "orders.sqlite3")
    outer_parent = tmp_path / "outer_git_parent"
    outer_parent.mkdir()
    subprocess.run(
        ["git", "-C", str(outer_parent), "init"],
        capture_output=True,
        text=True,
        check=True,
    )

    repos_root = outer_parent / "repos"
    repos_root.mkdir()
    harness_root = tmp_path / "harness"
    harness_root.mkdir()

    manager = RepositoryManager(store, repos_root, harness_root)
    manager.register_product_repo("prod-iso", "prod-iso")
    ws = manager.ensure_product_workspace("prod-iso")
    assert (ws / ".git").exists()

    manager.write_workspace_file("prod-iso", "ok.txt", "safe")
    sha = manager.commit_workspace("prod-iso", "isolated commit")
    assert manager.verify_commit_exists("prod-iso", sha) == sha

    # Enclosing parent git repository must remain untouched with no commits.
    parent_head = subprocess.run(
        ["git", "-C", str(outer_parent), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    assert parent_head.returncode != 0

    bad_paths = [
        "../outside.py",
        "sub/../../outside.py",
        "/abs/path.py",
        "C:/abs.py",
        ".git/hooks/pre-commit",
        ".GIT/config",
        "bad\x00file.py",
        "",
        "dir/",
    ]
    for bad in bad_paths:
        with pytest.raises(RepoPathError):
            manager.write_workspace_files(
                "prod-iso",
                {
                    "never_written.py": "should_not_exist = True\n",
                    bad: "evil",
                },
            )
    assert not (ws / "never_written.py").exists()


def test_workspace_rejects_symlink_escape_during_file_write(
    repo_setup,
    tmp_path,
):
    manager, _, repos_root, _ = repo_setup
    outside_dir = tmp_path / "outside_escape"
    outside_dir.mkdir()

    manager.register_product_repo("prod-sym", repos_root / "prod-sym")
    ws = manager.ensure_product_workspace("prod-sym")
    escape_link = ws / "escape_dir"
    _create_dir_symlink(escape_link, outside_dir)

    with pytest.raises(RepoPathError, match="symlink"):
        manager.write_workspace_file("prod-sym", "escape_dir/pwn.py", "print(1)\n")

    assert not (outside_dir / "pwn.py").exists()
