import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from app.order_store import OrderStore

DEFAULT_GIT_AUTHOR_NAME = "Verified Delivery Harness"
DEFAULT_GIT_AUTHOR_EMAIL = "harness@local.invalid"
DEFAULT_GIT_TIMEOUT_S = 30.0
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_FULL_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


class RepoPathError(ValueError):
    """Raised when a repository path or root is invalid, unsafe, or overlaps the harness."""


class RepoConflictError(ValueError):
    """Raised when a product or repository path conflicts with an existing registration."""


class RepoGitError(RuntimeError):
    """Raised when isolated product-repository Git operations fail safely."""


def _validate_non_empty_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RepoPathError(f"{field_name} must be a non-empty string.")
    if "\x00" in value:
        raise RepoPathError(f"{field_name} must not contain null bytes.")
    return value


def _resolve_root(raw_root: Path | str, field_name: str) -> Path:
    if isinstance(raw_root, Path):
        text = str(raw_root)
    elif isinstance(raw_root, str):
        text = raw_root
    else:
        raise RepoPathError(
            f"{field_name} must be a Path or non-empty string."
        )

    _validate_non_empty_text(text, field_name)

    try:
        return Path(os.path.normcase(str(Path(text).resolve(strict=False))))
    except (OSError, RuntimeError, ValueError) as exc:
        raise RepoPathError(f"Invalid {field_name}: {exc}") from exc


class RepositoryManager:
    """Safely validate and register isolated product repository paths."""

    def __init__(
        self,
        store: OrderStore,
        repos_root: Path | str,
        harness_root: Path | str,
    ) -> None:
        if not hasattr(store, "register_product_repo") or not hasattr(
            store, "get_product_repo"
        ):
            raise TypeError(
                "store must provide register_product_repo and get_product_repo."
            )

        self.store = store
        self.repos_root = _resolve_root(repos_root, "repos_root")
        self.harness_root = _resolve_root(harness_root, "harness_root")

    def validate_repo_path(self, repo_path: Path | str) -> Path:
        """Validate repo_path and return its canonical resolved Path."""

        if isinstance(repo_path, Path):
            text = str(repo_path)
        elif isinstance(repo_path, str):
            text = repo_path
        else:
            raise RepoPathError(
                "repo_path must be a Path or non-empty string."
            )

        _validate_non_empty_text(text, "repo_path")
        raw_candidate = Path(text)

        if raw_candidate.drive and not raw_candidate.is_absolute():
            raise RepoPathError(
                "Drive-relative repository paths are not allowed."
            )

        try:
            if raw_candidate.is_absolute():
                resolved = raw_candidate.resolve(strict=False)
            else:
                resolved = (self.repos_root / raw_candidate).resolve(
                    strict=False
                )
            canonical = Path(os.path.normcase(str(resolved)))
        except (OSError, RuntimeError, ValueError) as exc:
            raise RepoPathError(f"Invalid repository path: {exc}") from exc

        if canonical == self.repos_root:
            raise RepoPathError(
                "Repository path cannot be the repositories root itself."
            )

        if not canonical.is_relative_to(self.repos_root):
            raise RepoPathError(
                "Repository path must be strictly inside the configured "
                "repositories root."
            )

        if (
            canonical == self.harness_root
            or canonical.is_relative_to(self.harness_root)
            or self.harness_root.is_relative_to(canonical)
        ):
            raise RepoPathError(
                "Repository path cannot be or overlap the harness repository."
            )

        return canonical

    def register_product_repo(
        self,
        product_id: str,
        repo_path: Path | str,
    ) -> dict[str, Any]:
        """Validate repo_path and register it to product_id in OrderStore."""

        _validate_non_empty_text(product_id, "product_id")
        canonical_path = self.validate_repo_path(repo_path)

        existing = self.store.get_product_repo(product_id)
        if existing is not None:
            existing_canonical = Path(
                os.path.normcase(
                    str(Path(existing["repo_path"]).resolve(strict=False))
                )
            )
            if existing_canonical == canonical_path:
                return existing
            raise RepoConflictError(
                f"Product {product_id!r} is already registered to "
                f"{existing['repo_path']!r}."
            )

        try:
            return self.store.register_product_repo(
                product_id,
                str(canonical_path),
            )
        except ValueError as exc:
            raise RepoConflictError(str(exc)) from exc

    def get_product_repo(self, product_id: str) -> dict[str, Any] | None:
        """Return the registered repository mapping for product_id, if any."""

        _validate_non_empty_text(product_id, "product_id")
        return self.store.get_product_repo(product_id)

    def _require_registered_repo_path(self, product_id: str) -> Path:
        _validate_non_empty_text(product_id, "product_id")
        record = self.store.get_product_repo(product_id)
        if record is None:
            raise RepoPathError(
                f"No repository registered for product {product_id!r}."
            )
        return self.validate_repo_path(record["repo_path"])

    def _verify_existing_repo_root(self, canonical_path: Path) -> Path:
        if not canonical_path.exists():
            raise RepoPathError(
                f"Product workspace does not exist: {canonical_path}"
            )
        if not canonical_path.is_dir():
            raise RepoPathError(
                f"Product workspace is not a directory: {canonical_path}"
            )
        resolved = self.validate_repo_path(canonical_path)
        return resolved

    def _git_env(
        self,
        *,
        author_name: str = DEFAULT_GIT_AUTHOR_NAME,
        author_email: str = DEFAULT_GIT_AUTHOR_EMAIL,
    ) -> dict[str, str]:
        safe_keys = (
            "PATH",
            "SYSTEMROOT",
            "PATHEXT",
            "COMSPEC",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LANG",
            "LC_ALL",
        )
        env = {
            k: os.environ[k]
            for k in safe_keys
            if k in os.environ and os.environ[k] is not None
        }
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        env["GIT_AUTHOR_NAME"] = author_name
        env["GIT_AUTHOR_EMAIL"] = author_email
        env["GIT_COMMITTER_NAME"] = author_name
        env["GIT_COMMITTER_EMAIL"] = author_email
        return env

    def _run_git(
        self,
        repo_path: Path,
        args: Sequence[str],
        *,
        timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
        author_name: str = DEFAULT_GIT_AUTHOR_NAME,
        author_email: str = DEFAULT_GIT_AUTHOR_EMAIL,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_path), *args],
                cwd=str(repo_path),
                env=self._git_env(
                    author_name=author_name,
                    author_email=author_email,
                ),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RepoGitError(
                f"Git command timed out after {timeout_s}s: git {' '.join(args)}"
            ) from exc
        except OSError as exc:
            raise RepoGitError(f"Failed to execute git: {exc}") from exc

        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RepoGitError(
                f"Git command failed (exit {proc.returncode}): {detail}"
            )
        return proc

    def _assert_isolated_git_toplevel(self, repo_path: Path) -> None:
        git_marker = repo_path / ".git"
        if not git_marker.exists():
            raise RepoGitError(
                f"Product workspace is not an initialized Git repository: {repo_path}"
            )
        proc = self._run_git(
            repo_path,
            ("rev-parse", "--show-toplevel"),
            check=True,
        )
        raw_top = proc.stdout.strip()
        if not raw_top:
            raise RepoGitError("Git did not return a repository top-level path.")
        canonical_top = _resolve_root(raw_top, "git_toplevel")
        if canonical_top != repo_path:
            raise RepoPathError(
                f"Git top-level ({canonical_top}) does not match isolated product workspace ({repo_path})."
            )
        if (
            canonical_top == self.harness_root
            or canonical_top.is_relative_to(self.harness_root)
            or self.harness_root.is_relative_to(canonical_top)
        ):
            raise RepoPathError(
                "Git repository top-level overlaps the harness repository."
            )

    def ensure_product_workspace(
        self,
        product_id: str,
        *,
        init_git: bool = True,
        default_branch: str = "main",
    ) -> Path:
        """Create and optionally Git-initialize an isolated registered workspace."""

        canonical_path = self._require_registered_repo_path(product_id)

        # Verify no existing parent inside repos_root escapes via symlink.
        for ancestor in reversed(canonical_path.parents):
            if ancestor == self.repos_root:
                break
            if ancestor.is_relative_to(self.repos_root) and ancestor.exists():
                resolved_ancestor = Path(
                    os.path.normcase(str(ancestor.resolve(strict=True)))
                )
                if not resolved_ancestor.is_relative_to(self.repos_root):
                    raise RepoPathError(
                        "Workspace ancestor symlink escapes repositories root."
                    )

        if canonical_path.exists():
            if not canonical_path.is_dir():
                raise RepoPathError(
                    f"Registered workspace path is not a directory: {canonical_path}"
                )
        else:
            canonical_path.mkdir(parents=True, exist_ok=True)

        # Re-validate after directory creation (strict resolution).
        resolved_actual = Path(
            os.path.normcase(str(canonical_path.resolve(strict=True)))
        )
        if resolved_actual != canonical_path:
            raise RepoPathError(
                "Workspace directory resolved outside its canonical registered path."
            )
        canonical_path = self.validate_repo_path(resolved_actual)

        if init_git:
            git_dir = canonical_path / ".git"
            if not git_dir.exists():
                init_proc = self._run_git(
                    canonical_path,
                    ("init", "-b", default_branch),
                    check=False,
                )
                if init_proc.returncode != 0:
                    self._run_git(canonical_path, ("init",), check=True)
            self._assert_isolated_git_toplevel(canonical_path)

        return canonical_path

    def resolve_workspace_file_path(
        self,
        product_id: str,
        relative_path: str,
    ) -> Path:
        """Validate and resolve a file path strictly inside the product workspace."""

        repo_path = self._require_registered_repo_path(product_id)
        _validate_non_empty_text(relative_path, "relative_path")
        if any(ch in relative_path for ch in ("\r", "\n", "\x00")):
            raise RepoPathError(
                "relative_path must not contain control characters."
            )

        win_pure = PureWindowsPath(relative_path)
        posix_pure = PurePosixPath(relative_path)
        if (
            win_pure.is_absolute()
            or posix_pure.is_absolute()
            or bool(win_pure.drive)
            or relative_path.startswith(("/", "\\"))
        ):
            raise RepoPathError(
                f"Workspace file path must be relative: {relative_path!r}"
            )

        normalized_slashes = relative_path.replace("\\", "/")
        raw_parts = [part for part in normalized_slashes.split("/") if part != ""]
        if not raw_parts or normalized_slashes.endswith("/"):
            raise RepoPathError(
                f"Workspace file path must name a file: {relative_path!r}"
            )

        for part in raw_parts:
            if part in {".", ".."}:
                raise RepoPathError(
                    f"Workspace file path must not contain traversal segments: {relative_path!r}"
                )
            if part.lower() == ".git":
                raise RepoPathError(
                    "Workspace file path must not target '.git'."
                )

        if repo_path.exists():
            repo_path = self._verify_existing_repo_root(repo_path)

        candidate = repo_path.joinpath(*raw_parts)

        # Verify no existing parent or target is a symlink escaping repo_path.
        probe = repo_path
        for part in raw_parts:
            probe = probe / part
            if probe.exists() or probe.is_symlink():
                try:
                    resolved_probe = Path(
                        os.path.normcase(str(probe.resolve(strict=False)))
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise RepoPathError(
                        f"Invalid workspace path component {part!r}: {exc}"
                    ) from exc
                if (
                    resolved_probe == repo_path
                    or not resolved_probe.is_relative_to(repo_path)
                ):
                    raise RepoPathError(
                        f"Workspace file path escapes repository via symlink: {relative_path!r}"
                    )

        try:
            resolved_candidate = Path(
                os.path.normcase(str(candidate.resolve(strict=False)))
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise RepoPathError(
                f"Invalid workspace file path {relative_path!r}: {exc}"
            ) from exc

        if (
            resolved_candidate == repo_path
            or not resolved_candidate.is_relative_to(repo_path)
        ):
            raise RepoPathError(
                f"Workspace file path must remain inside {repo_path}: {relative_path!r}"
            )
        if (
            resolved_candidate == self.harness_root
            or resolved_candidate.is_relative_to(self.harness_root)
        ):
            raise RepoPathError(
                "Workspace file path cannot target the harness repository."
            )

        return candidate

    def write_workspace_file(
        self,
        product_id: str,
        relative_path: str,
        content: str | bytes,
    ) -> Path:
        """Safely write a single UTF-8 or binary file inside the product workspace."""

        written = self.write_workspace_files(product_id, {relative_path: content})
        return written[0]

    def write_workspace_files(
        self,
        product_id: str,
        files: Mapping[str, str | bytes],
    ) -> list[Path]:
        """Validate all paths upfront and write files inside the registered workspace."""

        if not isinstance(files, Mapping):
            raise RepoPathError("files must be a mapping of relative_path -> content.")

        workspace_path = self.ensure_product_workspace(product_id, init_git=False)

        prepared: list[tuple[Path, bytes]] = []
        for rel_path, content in files.items():
            target = self.resolve_workspace_file_path(product_id, rel_path)
            if isinstance(content, str):
                encoded = content.encode("utf-8")
            elif isinstance(content, bytes):
                encoded = content
            else:
                raise RepoPathError(
                    f"Content for {rel_path!r} must be str or bytes."
                )
            prepared.append((target, encoded))

        written_paths: list[Path] = []
        for target, encoded in prepared:
            target.parent.mkdir(parents=True, exist_ok=True)
            resolved_parent = Path(
                os.path.normcase(str(target.parent.resolve(strict=True)))
            )
            if not resolved_parent.is_relative_to(workspace_path):
                raise RepoPathError(
                    f"Target parent directory escapes repository: {target.parent}"
                )
            if target.is_symlink():
                resolved_target = Path(
                    os.path.normcase(str(target.resolve(strict=False)))
                )
                if not resolved_target.is_relative_to(workspace_path):
                    raise RepoPathError(
                        f"Target symlink escapes repository: {target}"
                    )
            target.write_bytes(encoded)
            written_paths.append(target)

        return written_paths

    def has_workspace_changes(self, product_id: str) -> bool:
        """Return True when the isolated product workspace has uncommitted changes."""

        repo_path = self._verify_existing_repo_root(
            self._require_registered_repo_path(product_id)
        )
        self._assert_isolated_git_toplevel(repo_path)
        proc = self._run_git(
            repo_path,
            ("-c", "core.quotepath=false", "status", "--porcelain", "-uall"),
            check=True,
        )
        return bool(proc.stdout.strip())

    def get_head_commit(self, product_id: str) -> str | None:
        """Return the real HEAD commit SHA in the isolated product repo, or None if unborn."""

        repo_path = self._verify_existing_repo_root(
            self._require_registered_repo_path(product_id)
        )
        self._assert_isolated_git_toplevel(repo_path)
        proc = self._run_git(
            repo_path,
            ("rev-parse", "--verify", "HEAD"),
            check=False,
        )
        if proc.returncode != 0:
            return None
        sha = proc.stdout.strip()
        if not _FULL_COMMIT_SHA_RE.fullmatch(sha):
            raise RepoGitError(f"Unexpected HEAD commit SHA returned by git: {sha!r}")
        return sha.lower()

    def verify_commit_exists(self, product_id: str, commit_sha: str) -> str:
        """Verify that commit_sha exists inside the isolated product repository."""

        _validate_non_empty_text(commit_sha, "commit_sha")
        if not _COMMIT_SHA_RE.fullmatch(commit_sha):
            raise RepoGitError(
                f"Invalid commit SHA format: {commit_sha!r}"
            )
        repo_path = self._verify_existing_repo_root(
            self._require_registered_repo_path(product_id)
        )
        self._assert_isolated_git_toplevel(repo_path)
        proc = self._run_git(
            repo_path,
            ("rev-parse", "--verify", f"{commit_sha}^{{commit}}"),
            check=False,
        )
        if proc.returncode != 0:
            raise RepoGitError(
                f"Commit {commit_sha!r} does not exist in product repository {repo_path}."
            )
        resolved = proc.stdout.strip()
        if not _FULL_COMMIT_SHA_RE.fullmatch(resolved):
            raise RepoGitError(f"Invalid resolved commit SHA: {resolved!r}")
        return resolved.lower()

    def commit_workspace(
        self,
        product_id: str,
        message: str,
        *,
        paths: Sequence[str] | None = None,
        author_name: str = DEFAULT_GIT_AUTHOR_NAME,
        author_email: str = DEFAULT_GIT_AUTHOR_EMAIL,
        allow_empty: bool = False,
    ) -> str:
        """Stage validated files inside the isolated product repo and return the real commit SHA."""

        _validate_non_empty_text(message, "commit message")
        if "\x00" in message:
            raise RepoGitError("Commit message must not contain null bytes.")

        repo_path = self.ensure_product_workspace(product_id, init_git=True)
        self._assert_isolated_git_toplevel(repo_path)

        stage_paths: list[str] = []
        if paths is not None:
            for rel_path in paths:
                resolved = self.resolve_workspace_file_path(product_id, rel_path)
                stage_paths.append(resolved.relative_to(repo_path).as_posix())
        else:
            status_proc = self._run_git(
                repo_path,
                ("-c", "core.quotepath=false", "status", "--porcelain", "-uall", "-z"),
                check=True,
            )
            tokens = status_proc.stdout.split("\x00")
            idx = 0
            while idx < len(tokens):
                entry = tokens[idx]
                idx += 1
                if not entry:
                    continue
                code = entry[:2]
                rel = entry[3:] if len(entry) > 3 else ""
                if rel:
                    stage_paths.append(rel)
                if ("R" in code or "C" in code) and idx < len(tokens):
                    orig_rel = tokens[idx]
                    idx += 1
                    if orig_rel:
                        stage_paths.append(orig_rel)

        if stage_paths:
            dedup_paths = list(dict.fromkeys(stage_paths))
            self._run_git(
                repo_path,
                ("add", "-A", "--", *dedup_paths),
                author_name=author_name,
                author_email=author_email,
                check=True,
            )

        diff_proc = self._run_git(
            repo_path,
            ("diff", "--cached", "--quiet"),
            check=False,
        )
        if diff_proc.returncode == 0 and not allow_empty:
            raise RepoGitError(
                f"No workspace changes to commit for product {product_id!r}."
            )
        if diff_proc.returncode not in (0, 1):
            detail = (diff_proc.stderr or diff_proc.stdout or "").strip()
            raise RepoGitError(f"Failed checking staged diff: {detail}")

        commit_args = ["commit", "-m", message.strip()]
        if allow_empty:
            commit_args.append("--allow-empty")

        self._run_git(
            repo_path,
            commit_args,
            author_name=author_name,
            author_email=author_email,
            check=True,
        )

        head_sha = self.get_head_commit(product_id)
        if head_sha is None:
            raise RepoGitError("Git commit completed but HEAD could not be resolved.")
        return head_sha
