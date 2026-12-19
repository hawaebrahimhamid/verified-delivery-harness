"""Asynchronous Step 10.3 release and deployment coordinator."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from app.order_store import OrderStore
from app.policies.build_ledger import KNOWN_BUILD_STAGES
from app.policies.product_mold import MoldValidationError, validate_product_mold
from app.policies.release import (
    PUBLICATION_FAILED,
    PUBLICATION_PENDING,
    PUBLICATION_PUBLISHED,
    PUBLICATION_UNCERTAIN,
    ReleaseValidationError,
    validate_change_factory_response,
    validate_change_release_payload,
    validate_factory_release_response,
    validate_internal_release_payload,
    validate_mark_build_complete_payload,
    validate_release_payload,
)
from app.services.halden_trail import (
    HaldenTrailResponseError,
    HaldenTrailToolError,
    HaldenTrailValidationError,
)
from app.services.repo_manager import RepoGitError, RepoPathError, RepositoryManager

EVALUATE_STAGE = KNOWN_BUILD_STAGES[-1]
SUCCESSFUL_EVALUATE_OUTCOMES = frozenset({"passed", "succeeded", "completed"})
ALLOWED_DEPLOYER_WRAPPER_STATUSES = frozenset(
    {"succeeded", "success", "deployed", "passed", "ok"}
)

TestRunner = Callable[
    [dict[str, Any]],
    Mapping[str, Any] | Awaitable[Mapping[str, Any]],
]
Deployer = Callable[
    [dict[str, Any]],
    Mapping[str, Any] | Awaitable[Mapping[str, Any]],
]


class ReleaseManagerNotConfiguredError(Exception):
    """Raised when ReleaseManager lacks required verification/deploy adapters."""


class ReleasePreflightError(ValueError):
    """Raised when evaluation or order preflight fails before release."""


class ReleaseStateConflictError(ValueError):
    """Raised when release publication state blocks duplicate or unsafe actions."""


def unconfigured_test_runner(context: dict[str, Any]) -> Mapping[str, Any]:
    """Fail closed when no verification test runner is configured."""

    raise ReleaseManagerNotConfiguredError(
        "No verification test_runner is configured for ReleaseManager."
    )


def unconfigured_deployer(context: dict[str, Any]) -> Mapping[str, Any]:
    """Fail closed when no deployment adapter is configured."""

    raise ReleaseManagerNotConfiguredError(
        "No deployment adapter is configured for ReleaseManager."
    )


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _detach_json(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


async def _invoke_adapter(
    adapter: Callable[[dict[str, Any]], Any],
    context: dict[str, Any],
) -> Any:
    result = adapter(context)
    if inspect.isawaitable(result):
        result = await result
    return result


_SECRET_ATTR_NAMES = (
    "_factory_token",
    "factory_token",
    "_app_token",
    "app_token",
    "_webhook_secret",
    "webhook_secret",
    "_inbound_secret",
    "inbound_secret",
    "_relay_key",
    "relay_key",
    "_api_key",
    "api_key",
    "_token",
    "token",
    "_secret",
    "secret",
    "_authorization",
    "authorization",
)
_WORLD_SECRET_KEYS = frozenset(
    {
        "factory_token",
        "app_token",
        "webhook_secret",
        "inbound_secret",
        "relay_key",
        "api_key",
        "token",
        "secret",
        "authorization",
        "password",
    }
)
_AUTH_HEADER_PATTERN = re.compile(
    r"(?i)\b(Authorization)(\s*[:=]\s*)"
    r"(?:(Bearer|Basic)(\s+)(?!\[REDACTED\])([^\s,;'\"]+)"
    r"|(?!\[REDACTED\])([^\s,;'\"]+))"
)
_BEARER_PATTERN = re.compile(
    r"(?i)\b(Bearer)(\s+)(?!\[REDACTED\])([A-Za-z0-9._~+/=-]+)"
)
_KV_SECRET_PATTERN = re.compile(
    r"(?i)\b(factory_token|app_token|webhook_secret|inbound_secret|"
    r"relay_key|api_key|access_token|refresh_token|client_secret|password)"
    r"(\s*[:=]\s*)(['\"]?)(?!\[REDACTED\])([^\s,'\";\}\]]+)(\3)"
)
_URL_CREDENTIALS_PATTERN = re.compile(
    r"(https?://)(?!\[REDACTED\]@)([^:\s/@]+):([^@\s/]+)@"
)


def _collect_client_secrets(
    *sources: Any,
    order: Mapping[str, Any] | None = None,
) -> list[str]:
    found: set[str] = set()
    for source in sources:
        if source is None:
            continue
        for attr in _SECRET_ATTR_NAMES:
            value = getattr(source, attr, None)
            if isinstance(value, str) and value:
                found.add(value)
        if isinstance(source, Mapping):
            for key, value in source.items():
                if (
                    isinstance(key, str)
                    and key.lower() in _WORLD_SECRET_KEYS
                    and isinstance(value, str)
                    and value
                ):
                    found.add(value)

    if isinstance(order, Mapping):
        world = order.get("world")
        if isinstance(world, Mapping):
            for key, value in world.items():
                if (
                    isinstance(key, str)
                    and key.lower() in _WORLD_SECRET_KEYS
                    and isinstance(value, str)
                    and value
                ):
                    found.add(value)

    return sorted(found, key=len, reverse=True)


def _scrub_secrets(text: str, secrets: list[str]) -> str:
    cleaned = text
    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _AUTH_HEADER_PATTERN.sub(
        lambda m: (
            f"{m.group(1)}{m.group(2)}{m.group(3)}{m.group(4)}[REDACTED]"
            if m.group(3) is not None
            else f"{m.group(1)}{m.group(2)}[REDACTED]"
        ),
        cleaned,
    )
    cleaned = _BEARER_PATTERN.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _KV_SECRET_PATTERN.sub(r"\1\2\3[REDACTED]\5", cleaned)
    cleaned = _URL_CREDENTIALS_PATTERN.sub(r"\1[REDACTED]@", cleaned)
    return cleaned


def _classify_factory_tool_error(message: str) -> str:
    """Classify HaldenTrailToolError as definitive failed vs uncertain."""

    lowered = message.lower()
    if message.startswith("Failed calling "):
        return PUBLICATION_UNCERTAIN

    ambiguous_markers = (
        "timeout",
        "timed out",
        "connection",
        "temporarily unavailable",
        "service unavailable",
        "502",
        "503",
        "504",
    )
    if message.startswith("Tool ") and " reported an error:" in message:
        if any(marker in lowered for marker in ambiguous_markers):
            return PUBLICATION_UNCERTAIN
        return PUBLICATION_FAILED

    return PUBLICATION_UNCERTAIN


class ReleaseManager:
    """Coordinate post-evaluate verification, deployment, and factory release."""

    def __init__(
        self,
        store: OrderStore,
        test_runner: TestRunner | None = None,
        deployer: Deployer | None = None,
        halden_client: Any = None,
        *,
        repo_manager: RepositoryManager | None = None,
    ) -> None:
        self.store = store
        self.test_runner = (
            test_runner if test_runner is not None else unconfigured_test_runner
        )
        self.deployer = (
            deployer if deployer is not None else unconfigured_deployer
        )
        self.halden_client = halden_client
        self.repo_manager = repo_manager

    def _preflight(
        self,
        order_id: str,
        virtual_now: str,
    ) -> tuple[
        dict[str, Any],
        str,
        dict[str, Any] | None,
        str | None,
        dict[str, Any],
    ]:
        if not _is_non_empty_string(order_id):
            raise ReleasePreflightError("order_id must be a non-empty string.")
        if not _is_non_empty_string(virtual_now):
            raise ReleasePreflightError(
                "virtual_now must be a non-empty string."
            )

        order = self.store.get(order_id)
        if order is None:
            raise ReleasePreflightError(f"Order {order_id!r} was not found.")

        if "order_id" in order and order.get("order_id") != order_id:
            raise ReleasePreflightError(
                f"Stored order record order_id ({order.get('order_id')!r}) "
                f"does not match requested order_id ({order_id!r})."
            )

        product_id = order.get("product_id")
        if not _is_non_empty_string(product_id):
            raise ReleasePreflightError(
                f"Order {order_id!r} is missing a valid product_id."
            )

        kind = order.get("kind")
        if kind not in {"new_product", "change"}:
            raise ReleasePreflightError(
                f"Order {order_id!r} has unsupported kind {kind!r}."
            )

        if order.get("state") == "failed":
            raise ReleasePreflightError(
                f"Order {order_id!r} is in state 'failed' and cannot be released."
            )

        ledger_records = self.store.list_build_records_by_order(order_id)
        if not ledger_records:
            raise ReleasePreflightError(
                f"No build ledger records found for order {order_id!r}."
            )

        for record in ledger_records:
            if record.get("order_id") != order_id:
                raise ReleasePreflightError(
                    f"Build ledger record belongs to order "
                    f"{record.get('order_id')!r}, expected {order_id!r}."
                )
            if record.get("product") != product_id:
                raise ReleasePreflightError(
                    f"Build ledger record belongs to product "
                    f"{record.get('product')!r}, expected {product_id!r}."
                )

        latest_record = ledger_records[-1]
        if latest_record.get("stage") != EVALUATE_STAGE:
            raise ReleasePreflightError(
                f"Order {order_id!r} has not completed stage {EVALUATE_STAGE!r} "
                f"(latest stage: {latest_record.get('stage')!r})."
            )
        if latest_record.get("outcome") not in SUCCESSFUL_EVALUATE_OUTCOMES:
            raise ReleasePreflightError(
                f"Order {order_id!r} evaluate stage outcome "
                f"{latest_record.get('outcome')!r} is not successful."
            )

        mold = self.store.get_product_mold_by_order(order_id)
        if mold is None and kind == "new_product":
            mold = self.store.get_product_mold(product_id)
        validated_mold: dict[str, Any] | None = None
        if mold is not None:
            try:
                validated_mold = validate_product_mold(mold)
            except MoldValidationError as exc:
                raise ReleasePreflightError(
                    f"Stored product mold for {order_id!r} is invalid: {exc}"
                ) from exc

        repo = self.store.get_product_repo(product_id)
        repo_path: str | None = None
        if repo is not None:
            raw_repo_path = repo.get("repo_path")
            if not _is_non_empty_string(raw_repo_path):
                raise ReleasePreflightError(
                    f"Registered repository path for {product_id!r} is invalid."
                )
            if self.repo_manager is not None:
                try:
                    repo_path = str(
                        self.repo_manager.validate_repo_path(raw_repo_path)
                    )
                except RepoPathError as exc:
                    raise ReleasePreflightError(
                        f"Registered repository path failed safety checks: {exc}"
                    ) from exc
            else:
                repo_path = raw_repo_path

        return (
            _detach_json(order),
            product_id,
            validated_mold,
            repo_path,
            _detach_json(latest_record),
        )

    def _fail_order(
        self,
        *,
        order_id: str,
        product_id: str,
        phase: str,
        stage: str,
        note: str,
    ) -> dict[str, Any]:
        self.store.update(
            order_id,
            state="failed",
            stage=stage,
            note=note,
        )
        return {
            "order_id": order_id,
            "product_id": product_id,
            "status": PUBLICATION_FAILED,
            "phase": phase,
            "note": note,
        }

    def _check_existing_release_state(
        self,
        order_id: str,
        product_id: str,
    ) -> dict[str, Any] | None:
        attempts = self.store.list_release_records_by_order(order_id)
        for attempt in attempts:
            status = attempt.get("status")
            if status == PUBLICATION_PENDING:
                raise ReleaseStateConflictError(
                    f"Order {order_id!r} already has a pending release attempt "
                    f"(attempt_id={attempt.get('attempt_id')})."
                )
            if status == PUBLICATION_UNCERTAIN:
                raise ReleaseStateConflictError(
                    f"Order {order_id!r} has an uncertain release attempt "
                    f"(attempt_id={attempt.get('attempt_id')}) requiring "
                    "reconciliation before another publication attempt."
                )

        published = [
            attempt
            for attempt in attempts
            if attempt.get("status") == PUBLICATION_PUBLISHED
        ]
        if published:
            latest_published = published[-1]
            if latest_published.get("product_id") != product_id:
                raise ReleaseStateConflictError(
                    f"Published release product_id "
                    f"({latest_published.get('product_id')!r}) does not match "
                    f"order product_id ({product_id!r})."
                )
            return {
                "order_id": order_id,
                "product_id": product_id,
                "version": latest_published["version"],
                "status": PUBLICATION_PUBLISHED,
                "attempt_id": latest_published["attempt_id"],
                "release": _detach_json(latest_published["release"]),
                "factory_response": _detach_json(
                    latest_published["factory_response"]
                ),
                "idempotent": True,
            }

        return None

    async def publish_release(
        self,
        order_id: str,
        virtual_now: str,
    ) -> dict[str, Any]:
        """Verify, deploy, publish to Halden Trail, and atomically promote."""

        order, product_id, mold, repo_path, eval_record = self._preflight(
            order_id,
            virtual_now,
        )

        existing = self._check_existing_release_state(order_id, product_id)
        if existing is not None:
            return existing

        order_kind = order.get("kind")
        parent_live_release: dict[str, Any] | None = None
        parent_live_version: str | None = None
        if order_kind == "change":
            parent_live_release = self.store.get_live_release(product_id)
            if parent_live_release is None or not _is_non_empty_string(
                parent_live_release.get("version")
            ):
                raise ReleasePreflightError(
                    f"Change order {order_id!r} requires an active live release "
                    f"for product {product_id!r}."
                )
            parent_live_version = parent_live_release["version"]
            order_parent_live = order.get("parent_live_version")
            if (
                order_parent_live is not None
                and order_parent_live != parent_live_version
            ):
                raise ReleasePreflightError(
                    f"Change order {order_id!r} parent_live_version "
                    f"({order_parent_live!r}) does not match current live "
                    f"version ({parent_live_version!r})."
                )
            if mold is not None:
                if mold.get("order_id") != order_id or mold.get("product_id") != product_id:
                    raise ReleasePreflightError(
                        f"Stored mold for change order {order_id!r} does not "
                        "match order/product identity."
                    )
                if mold.get("order_kind") != "change":
                    raise ReleasePreflightError(
                        f"Stored mold for change order {order_id!r} has "
                        f"order_kind {mold.get('order_kind')!r}; expected 'change'."
                    )
                order_mold_version = order.get("mold_version")
                if (
                    order_mold_version is not None
                    and mold.get("version") != order_mold_version
                ):
                    raise ReleasePreflightError(
                        f"Change order {order_id!r} mold_version "
                        f"({order_mold_version!r}) does not match stored mold "
                        f"version ({mold.get('version')!r})."
                    )
                live_mold_version = parent_live_release.get("mold_version")
                if (
                    live_mold_version is not None
                    and mold.get("parent_version") != live_mold_version
                ):
                    raise ReleasePreflightError(
                        f"Change order {order_id!r} mold parent_version "
                        f"({mold.get('parent_version')!r}) does not match live "
                        f"release mold_version ({live_mold_version!r})."
                    )

        if self.test_runner is unconfigured_test_runner:
            unconfigured_test_runner({})
        if self.deployer is unconfigured_deployer:
            unconfigured_deployer({})
        if self.halden_client is None:
            raise ReleaseManagerNotConfiguredError(
                "No halden_client is configured for ReleaseManager."
            )

        secrets = _collect_client_secrets(
            self.halden_client,
            self.test_runner,
            self.deployer,
            order=order,
        )

        def _build_context() -> dict[str, Any]:
            return {
                "order_id": order_id,
                "product_id": product_id,
                "kind": order_kind,
                "order": _detach_json(order),
                "mold": _detach_json(mold) if mold is not None else None,
                "repo_path": repo_path,
                "evaluate_record": _detach_json(eval_record),
                "parent_live_release": (
                    _detach_json(parent_live_release)
                    if parent_live_release is not None
                    else None
                ),
                "virtual_now": virtual_now,
            }

        # 1. Verification test gate
        try:
            test_result = await _invoke_adapter(
                self.test_runner,
                _build_context(),
            )
        except ReleaseManagerNotConfiguredError:
            raise
        except Exception as exc:
            safe_note = _scrub_secrets(
                f"Verification test runner failed: {exc}",
                secrets,
            )
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="verification",
                stage="Verification",
                note=safe_note,
            )

        if not isinstance(test_result, Mapping):
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="verification",
                stage="Verification",
                note="Verification test runner returned a non-mapping result.",
            )

        passed = test_result.get("passed")
        if not isinstance(passed, bool) or not passed:
            raw_detail = (
                test_result.get("summary")
                or test_result.get("note")
                or "Verification tests did not pass."
            )
            safe_note = _scrub_secrets(str(raw_detail), secrets)
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="verification",
                stage="Verification",
                note=safe_note,
            )

        # 2. Deployment adapter
        try:
            deploy_result = await _invoke_adapter(
                self.deployer,
                _build_context(),
            )
        except ReleaseManagerNotConfiguredError:
            raise
        except Exception as exc:
            safe_note = _scrub_secrets(
                f"Deployment adapter failed: {exc}",
                secrets,
            )
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="deployment",
                stage="Deployment",
                note=safe_note,
            )

        if not isinstance(deploy_result, Mapping):
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="deployment",
                stage="Deployment",
                note="Deployment adapter returned a non-mapping result.",
            )

        deploy_status = deploy_result.get("status")
        if deploy_result.get("success") is False or (
            isinstance(deploy_status, str)
            and deploy_status.lower() == "failed"
        ):
            raw_detail = (
                deploy_result.get("summary")
                or deploy_result.get("note")
                or "Deployment adapter reported failure."
            )
            safe_note = _scrub_secrets(str(raw_detail), secrets)
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="deployment",
                stage="Deployment",
                note=safe_note,
            )

        if "release" in deploy_result:
            if deploy_status is not None and (
                not isinstance(deploy_status, str)
                or deploy_status.lower() not in ALLOWED_DEPLOYER_WRAPPER_STATUSES
            ):
                safe_note = _scrub_secrets(
                    f"Unsupported deployment status {deploy_status!r}.",
                    secrets,
                )
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    phase="deployment",
                    stage="Deployment",
                    note=safe_note,
                )
            raw_release = deploy_result.get("release")
        else:
            raw_release = deploy_result

        try:
            if order_kind == "change":
                outbound_release = validate_change_release_payload(
                    raw_release,
                    expected_product_id=product_id,
                    order_id=order_id,
                    order=order,
                    parent_live_version=parent_live_version,
                    require_product_id=False,
                )
                internal_candidate = dict(outbound_release)
                if "product_id" not in internal_candidate:
                    internal_candidate["product_id"] = product_id
                cleaned_release = validate_change_release_payload(
                    internal_candidate,
                    expected_product_id=product_id,
                    order_id=order_id,
                    order=order,
                    parent_live_version=parent_live_version,
                    require_product_id=True,
                )
            else:
                outbound_release = validate_mark_build_complete_payload(
                    raw_release,
                    expected_product_id=product_id,
                    order_id=order_id,
                    order=order,
                )
                internal_candidate = dict(outbound_release)
                if "product_id" not in internal_candidate:
                    internal_candidate["product_id"] = product_id
                cleaned_release = validate_internal_release_payload(
                    internal_candidate,
                    expected_product_id=product_id,
                    order_id=order_id,
                    order=order,
                )
        except ReleaseValidationError as exc:
            safe_note = _scrub_secrets(
                f"Invalid release metadata from deployment adapter: {exc}",
                secrets,
            )
            return self._fail_order(
                order_id=order_id,
                product_id=product_id,
                phase="deployment",
                stage="Deployment",
                note=safe_note,
            )

        eval_commit = eval_record.get("commit")
        release_commit = cleaned_release.get("commit_sha")
        if eval_commit is not None and release_commit is not None:
            if release_commit.lower() != eval_commit.lower():
                safe_note = _scrub_secrets(
                    (
                        f"Deployment commit_sha ({release_commit!r}) "
                        f"does not match evaluated build commit ({eval_commit!r})."
                    ),
                    secrets,
                )
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    phase="deployment",
                    stage="Deployment",
                    note=safe_note,
                )

        if (
            self.repo_manager is not None
            and repo_path is not None
            and (Path(repo_path) / ".git").exists()
        ):
            for sha_to_verify in tuple(
                dict.fromkeys(
                    sha for sha in (release_commit, eval_commit) if sha is not None
                )
            ):
                try:
                    self.repo_manager.verify_commit_exists(
                        product_id,
                        sha_to_verify,
                    )
                except (RepoPathError, RepoGitError) as exc:
                    safe_note = _scrub_secrets(
                        f"Commit verification failed in product repository: {exc}",
                        secrets,
                    )
                    return self._fail_order(
                        order_id=order_id,
                        product_id=product_id,
                        phase="deployment",
                        stage="Deployment",
                        note=safe_note,
                    )

        # 3. Persist publication_pending attempt BEFORE calling Halden Trail
        factory_op = (
            "report_change_live"
            if order_kind == "change"
            else "mark_build_complete"
        )
        attempt = self.store.create_release_attempt(
            order_id,
            cleaned_release,
            virtual_now=virtual_now,
            note=f"Awaiting factory {factory_op} acceptance.",
            release_kind=order_kind,
            expected_parent_live_version=parent_live_version,
        )
        attempt_id = attempt["attempt_id"]

        # 4. Call factory operation once (no SQLite lock held, no auto-retry)
        try:
            if order_kind == "change":
                raw_response = await self.halden_client.report_change_live(
                    order_id,
                    outbound_release["version"],
                    commit_sha=outbound_release.get("commit_sha"),
                    endpoints=outbound_release.get("endpoints"),
                )
                validated_response = validate_change_factory_response(
                    raw_response,
                    expected_order_id=order_id,
                    expected_version=outbound_release["version"],
                    expected_product_id=product_id,
                )
            else:
                raw_response = await self.halden_client.mark_build_complete(
                    order_id,
                    outbound_release,
                )
                validated_response = validate_factory_release_response(
                    raw_response,
                    expected_order_id=order_id,
                    expected_product_id=product_id,
                    expected_version=cleaned_release["version"],
                )
        except (HaldenTrailResponseError, ReleaseValidationError) as exc:
            safe_note = _scrub_secrets(
                f"Uncertain factory response for {factory_op}: {exc}",
                secrets,
            )
            self.store.record_release_outcome(
                attempt_id,
                PUBLICATION_UNCERTAIN,
                virtual_now=virtual_now,
                note=safe_note,
            )
            return {
                "order_id": order_id,
                "product_id": product_id,
                "version": cleaned_release["version"],
                "status": PUBLICATION_UNCERTAIN,
                "attempt_id": attempt_id,
                "note": safe_note,
            }
        except HaldenTrailValidationError as exc:
            safe_note = _scrub_secrets(
                f"Factory client rejected release payload locally: {exc}",
                secrets,
            )
            self.store.record_release_outcome(
                attempt_id,
                PUBLICATION_FAILED,
                virtual_now=virtual_now,
                note=safe_note,
            )
            return {
                "order_id": order_id,
                "product_id": product_id,
                "version": cleaned_release["version"],
                "status": PUBLICATION_FAILED,
                "phase": "factory",
                "attempt_id": attempt_id,
                "note": safe_note,
            }
        except HaldenTrailToolError as exc:
            safe_note = _scrub_secrets(str(exc), secrets)
            outcome_status = _classify_factory_tool_error(str(exc))
            self.store.record_release_outcome(
                attempt_id,
                outcome_status,
                virtual_now=virtual_now,
                note=safe_note,
            )
            result_payload: dict[str, Any] = {
                "order_id": order_id,
                "product_id": product_id,
                "version": cleaned_release["version"],
                "status": outcome_status,
                "attempt_id": attempt_id,
                "note": safe_note,
            }
            if outcome_status == PUBLICATION_FAILED:
                result_payload["phase"] = "factory"
            return result_payload
        except Exception as exc:
            safe_note = _scrub_secrets(
                f"Uncertain factory transport/dispatch failure: {exc}",
                secrets,
            )
            self.store.record_release_outcome(
                attempt_id,
                PUBLICATION_UNCERTAIN,
                virtual_now=virtual_now,
                note=safe_note,
            )
            return {
                "order_id": order_id,
                "product_id": product_id,
                "version": cleaned_release["version"],
                "status": PUBLICATION_UNCERTAIN,
                "attempt_id": attempt_id,
                "note": safe_note,
            }

        # 5. Atomic promotion after validated factory acceptance
        try:
            promoted = self.store.promote_release(
                attempt_id,
                validated_response,
                virtual_now=virtual_now,
                stage="Live",
                note="Release accepted by Halden Trail and promoted live.",
            )
        except Exception as exc:
            safe_err = _scrub_secrets(str(exc), secrets)
            inconsistency_note = (
                f"Factory accepted release version {cleaned_release['version']!r} "
                f"(seq={validated_response['seq']}), but atomic local promotion "
                f"failed and requires reconciliation: {safe_err}"
            )
            try:
                self.store.record_release_outcome(
                    attempt_id,
                    PUBLICATION_UNCERTAIN,
                    virtual_now=virtual_now,
                    note=inconsistency_note,
                )
            except Exception:
                pass
            raise ReleaseStateConflictError(inconsistency_note) from exc

        return {
            "order_id": order_id,
            "product_id": product_id,
            "version": promoted["version"],
            "status": PUBLICATION_PUBLISHED,
            "attempt_id": promoted["attempt_id"],
            "release": promoted["release"],
            "factory_response": promoted["factory_response"],
            "idempotent": False,
        }
