import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from app.order_store import OrderStore
from app.policies.build_ledger import (
    KNOWN_BUILD_STAGES,
    BuildLedgerValidationError,
    create_build_record,
)
from app.policies.model_router import (
    ModelRouter,
    RouteNotFoundError,
    RoutingUnavailableError,
    RoutingValidationError,
)
from app.policies.product_mold import MoldValidationError, validate_product_mold
from app.services.repo_manager import RepoGitError, RepoPathError, RepositoryManager

BUILD_STAGES = KNOWN_BUILD_STAGES
SUCCESSFUL_STAGE_OUTCOMES = {"passed", "succeeded", "completed"}


class BuilderNotConfiguredError(Exception):
    """Raised when no stage executor is configured for Builder."""


class BuildPreflightError(ValueError):
    """Raised when pre-flight validation for a build fails."""


StageExecutor = Callable[[dict[str, Any]], Mapping[str, Any]]


def unconfigured_stage_executor(
    stage_request: dict[str, Any],
) -> Mapping[str, Any]:
    """Fail clearly when no coding-harness stage executor is configured."""

    raise BuilderNotConfiguredError(
        "No stage executor is configured for Builder."
    )


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _detach_json(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


class Builder:
    """Minimal dependency-injected orchestrator for the four-stage build loop."""

    def __init__(
        self,
        store: OrderStore,
        router: ModelRouter,
        repo_manager: RepositoryManager,
        stage_executor: StageExecutor | None = None,
        *,
        initialize_workspace: bool = False,
        auto_commit: bool = False,
        require_non_empty_files: bool = False,
    ) -> None:
        if not isinstance(initialize_workspace, bool):
            raise TypeError("initialize_workspace must be a boolean.")
        if not isinstance(auto_commit, bool):
            raise TypeError("auto_commit must be a boolean.")
        if not isinstance(require_non_empty_files, bool):
            raise TypeError("require_non_empty_files must be a boolean.")
        self.store = store
        self.router = router
        self.repo_manager = repo_manager
        self.initialize_workspace = initialize_workspace
        self.auto_commit = auto_commit
        self.require_non_empty_files = require_non_empty_files
        self.stage_executor = (
            stage_executor
            if stage_executor is not None
            else unconfigured_stage_executor
        )

    def _preflight(
        self,
        order_id: str,
        virtual_now: str,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        if not _is_non_empty_string(order_id):
            raise BuildPreflightError("order_id must be a non-empty string.")
        if not _is_non_empty_string(virtual_now):
            raise BuildPreflightError(
                "virtual_now must be a non-empty string."
            )

        order = self.store.get(order_id)
        if order is None:
            raise BuildPreflightError(f"Order {order_id!r} was not found.")

        order_kind = order.get("kind")
        if order_kind not in {"new_product", "change"}:
            raise BuildPreflightError(
                f"Order {order_id!r} has unsupported kind {order_kind!r}."
            )

        product_id = order.get("product_id")
        if not _is_non_empty_string(product_id):
            raise BuildPreflightError(
                f"Order {order_id!r} is missing a valid product_id."
            )

        mold = self.store.get_product_mold_by_order(order_id)
        if mold is None:
            if order_kind == "change":
                raise BuildPreflightError(
                    f"Change order {order_id!r} does not have its own "
                    "derived product mold."
                )
            mold = self.store.get_product_mold(product_id)
        if mold is None:
            raise BuildPreflightError(
                f"No product mold found for order {order_id!r} "
                f"(product {product_id!r})."
            )

        try:
            validated_mold = validate_product_mold(mold)
        except MoldValidationError as exc:
            raise BuildPreflightError(str(exc)) from exc

        if validated_mold["product_id"] != product_id:
            raise BuildPreflightError(
                f"Product mold product_id ({validated_mold['product_id']!r}) "
                f"does not match order product_id ({product_id!r})."
            )

        if validated_mold["order_kind"] != order_kind:
            raise BuildPreflightError(
                f"Product mold order_kind ({validated_mold['order_kind']!r}) "
                f"does not match order kind ({order_kind!r})."
            )

        if order_kind == "change":
            if validated_mold["order_id"] != order_id:
                raise BuildPreflightError(
                    f"Change-order mold belongs to order "
                    f"{validated_mold['order_id']!r}, expected {order_id!r}."
                )

            live_release = self.store.get_live_release(product_id)
            if live_release is None:
                raise BuildPreflightError(
                    f"Change order {order_id!r} targets product {product_id!r} "
                    "which has no published live release."
                )

            if (
                order.get("parent_live_version") is not None
                and order.get("parent_live_version")
                != live_release.get("version")
            ):
                raise BuildPreflightError(
                    f"Change order {order_id!r} parent live version "
                    f"({order.get('parent_live_version')!r}) does not match "
                    f"current live release ({live_release.get('version')!r})."
                )

            live_mold: dict[str, Any] | None = None
            live_mold_version = live_release.get("mold_version")
            live_origin_order = live_release.get("order_id")
            if live_mold_version is not None:
                if (
                    isinstance(live_mold_version, bool)
                    or not isinstance(live_mold_version, int)
                ):
                    raise BuildPreflightError(
                        "Live release mold_version must be an integer."
                    )
                live_mold = self.store.get_product_mold(
                    product_id,
                    version=live_mold_version,
                )
                if live_mold is None:
                    raise BuildPreflightError(
                        f"Missing base mold version {live_mold_version} for "
                        f"live product {product_id!r}."
                    )
            elif _is_non_empty_string(live_origin_order):
                live_mold = self.store.get_product_mold_by_order(
                    live_origin_order
                )
                if live_mold is None:
                    raise BuildPreflightError(
                        f"Missing base mold for live release order "
                        f"{live_origin_order!r}."
                    )
            else:
                raise BuildPreflightError(
                    f"Live release for product {product_id!r} must identify "
                    "its originating mold_version or order_id."
                )

            if live_mold.get("product_id") != product_id:
                raise BuildPreflightError(
                    f"Live mold product_id ({live_mold.get('product_id')!r}) "
                    f"does not match product {product_id!r}."
                )
            if (
                _is_non_empty_string(live_origin_order)
                and live_mold.get("order_id") != live_origin_order
            ):
                raise BuildPreflightError(
                    f"Live mold order_id ({live_mold.get('order_id')!r}) "
                    f"does not match live release order_id "
                    f"({live_origin_order!r})."
                )
            if validated_mold["parent_version"] != live_mold["version"]:
                raise BuildPreflightError(
                    f"Change-order mold parent_version "
                    f"({validated_mold['parent_version']}) does not match "
                    f"current live mold version ({live_mold['version']})."
                )

        if validated_mold["completeness_status"] != "ready_for_build":
            raise BuildPreflightError(
                f"Product mold for {product_id!r} is not ready_for_build."
            )

        repo = self.repo_manager.get_product_repo(product_id)
        if repo is None:
            raise BuildPreflightError(
                f"No repository registered for product {product_id!r}."
            )

        try:
            canonical_repo_path = self.repo_manager.validate_repo_path(
                repo["repo_path"]
            )
        except RepoPathError as exc:
            raise BuildPreflightError(str(exc)) from exc

        return _detach_json(order), validated_mold, str(canonical_repo_path)

    def _fail_order(
        self,
        *,
        order_id: str,
        product_id: str,
        stage: str,
        note: str,
        recorded_stages: list[dict[str, Any]],
        transient: bool = False,
    ) -> dict[str, Any]:
        self.store.update(
            order_id,
            state="queued" if transient else "failed",
            stage=stage,
            note=note,
        )
        return {
            "order_id": order_id,
            "product_id": product_id,
            "status": "failed",
            "failed_stage": stage,
            "note": note,
            "stages": recorded_stages,
            "transient": transient,
        }

    def run_build(
        self,
        order_id: str,
        virtual_now: str,
        *,
        model_gateway: Any = None,
    ) -> dict[str, Any]:
        """Run analyse, plan, implement, and evaluate for a validated order."""

        order, mold, repo_path = self._preflight(order_id, virtual_now)
        product_id = order["product_id"]

        if self.stage_executor is unconfigured_stage_executor:
            unconfigured_stage_executor(
                {
                    "order_id": order_id,
                    "product_id": product_id,
                    "stage": BUILD_STAGES[0],
                }
            )

        if self.initialize_workspace:
            try:
                self.repo_manager.ensure_product_workspace(product_id, init_git=True)
            except (RepoPathError, RepoGitError) as exc:
                raise BuildPreflightError(
                    f"Failed to initialize product workspace: {exc}"
                ) from exc

        recorded_stages: list[dict[str, Any]] = []
        files_written_in_build = False
        discovered_tools: list[dict[str, Any]] | None = None
        get_catalog = getattr(self.store, "get_discovered_tool_catalog", None)
        if callable(get_catalog):
            catalog_rec = get_catalog(order_id)
            if catalog_rec is None:
                get_by_prod = getattr(
                    self.store,
                    "get_discovered_tool_catalog_by_product",
                    None,
                )
                if callable(get_by_prod):
                    catalog_rec = get_by_prod(product_id)
            if isinstance(catalog_rec, Mapping) and isinstance(
                catalog_rec.get("tools"), list
            ):
                discovered_tools = _detach_json(catalog_rec["tools"])

        for stage in BUILD_STAGES:
            self.store.update(order_id, state="building", stage=stage)

            try:
                decision = self.router.route_stage(stage)
            except (
                RoutingValidationError,
                RouteNotFoundError,
                RoutingUnavailableError,
            ) as exc:
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=f"Routing failed for stage {stage!r}: {exc}",
                    recorded_stages=recorded_stages,
                )

            stage_request: dict[str, Any] = {
                "order_id": order_id,
                "product_id": product_id,
                "stage": stage,
                "harness": decision["harness"],
                "model": decision["model"],
                "order": _detach_json(order),
                "mold": _detach_json(mold),
                "repo_path": repo_path,
                "virtual_now": virtual_now,
                "prior_results": _detach_json(recorded_stages),
            }
            if model_gateway is not None:
                stage_request["model_gateway"] = model_gateway
            if discovered_tools is not None:
                stage_request["discovered_tools"] = _detach_json(discovered_tools)

            try:
                executor_result = self.stage_executor(stage_request)
            except BuilderNotConfiguredError:
                raise
            except Exception as exc:
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=(
                        f"Stage {stage!r} execution failed without telemetry: "
                        f"{exc}"
                    ),
                    recorded_stages=recorded_stages,
                    transient=bool(getattr(exc, "transient", False)),
                )

            if not isinstance(executor_result, Mapping):
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=(
                        f"Stage {stage!r} returned an invalid result; "
                        "telemetry could not be recorded."
                    ),
                    recorded_stages=recorded_stages,
                )

            missing_telemetry = [
                key
                for key in ("outcome", "tokens", "cost")
                if key not in executor_result
            ]
            if missing_telemetry:
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=(
                        f"Stage {stage!r} missing required telemetry fields "
                        f"{missing_telemetry}; ledger entry not written."
                    ),
                    recorded_stages=recorded_stages,
                )

            outcome_val = executor_result["outcome"]
            wrote_files = False
            if "files" in executor_result and executor_result["files"] is not None:
                raw_files = executor_result["files"]
                if not isinstance(raw_files, Mapping) or not raw_files:
                    return self._fail_order(
                        order_id=order_id,
                        product_id=product_id,
                        stage=stage,
                        note=(
                            f"Stage {stage!r} returned empty or invalid 'files' mapping; "
                            "workspace not modified."
                        ),
                        recorded_stages=recorded_stages,
                    )
                if outcome_val in SUCCESSFUL_STAGE_OUTCOMES:
                    try:
                        self.repo_manager.ensure_product_workspace(
                            product_id,
                            init_git=True,
                        )
                        written = self.repo_manager.write_workspace_files(
                            product_id,
                            raw_files,
                        )
                        wrote_files = bool(written)
                        if wrote_files:
                            files_written_in_build = True
                    except (RepoPathError, RepoGitError, OSError) as exc:
                        return self._fail_order(
                            order_id=order_id,
                            product_id=product_id,
                            stage=stage,
                            note=(
                                f"Stage {stage!r} workspace write failed: {exc}"
                            ),
                            recorded_stages=recorded_stages,
                        )

            stage_commit = executor_result.get("commit")
            if (
                stage_commit is None
                and outcome_val in SUCCESSFUL_STAGE_OUTCOMES
                and (
                    wrote_files
                    or (
                        self.auto_commit
                        and stage in {"implement", "evaluate"}
                    )
                )
            ):
                try:
                    self.repo_manager.ensure_product_workspace(
                        product_id,
                        init_git=True,
                    )
                    if self.repo_manager.has_workspace_changes(product_id):
                        stage_commit = self.repo_manager.commit_workspace(
                            product_id,
                            f"build({order_id}): {stage} [mold v{mold['version']}]",
                        )
                    else:
                        stage_commit = self.repo_manager.get_head_commit(product_id)
                except (RepoPathError, RepoGitError) as exc:
                    return self._fail_order(
                        order_id=order_id,
                        product_id=product_id,
                        stage=stage,
                        note=(
                            f"Stage {stage!r} Git commit capture failed: {exc}"
                        ),
                        recorded_stages=recorded_stages,
                    )

            try:
                ledger_record = create_build_record(
                    product=product_id,
                    order_id=order_id,
                    stage=decision["stage"],
                    harness=decision["harness"],
                    model=decision["model"],
                    tokens=executor_result["tokens"],
                    cost=executor_result["cost"],
                    virtual_now=virtual_now,
                    outcome=outcome_val,
                    commit=stage_commit,
                    mold_version=mold["version"],
                    summary=executor_result.get("summary"),
                )
            except BuildLedgerValidationError as exc:
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=(
                        f"Stage {stage!r} returned invalid telemetry: {exc}"
                    ),
                    recorded_stages=recorded_stages,
                )

            saved_record = self.store.append_build_record(ledger_record)
            recorded_stages.append(saved_record)

            outcome = saved_record["outcome"]
            if outcome not in SUCCESSFUL_STAGE_OUTCOMES:
                note = saved_record.get("summary") or (
                    f"Stage {stage!r} ended with outcome {outcome!r}."
                )
                return self._fail_order(
                    order_id=order_id,
                    product_id=product_id,
                    stage=stage,
                    note=note,
                    recorded_stages=recorded_stages,
                )

            if (
                self.require_non_empty_files
                and stage == BUILD_STAGES[-1]
            ):
                workspace_entries = [
                    p.name
                    for p in Path(repo_path).iterdir()
                    if p.name != ".git"
                ] if Path(repo_path).exists() else []
                head_commit = self.repo_manager.get_head_commit(product_id)
                if (
                    not workspace_entries
                    or head_commit is None
                    or (order.get("kind") == "new_product" and not files_written_in_build)
                ):
                    return self._fail_order(
                        order_id=order_id,
                        product_id=product_id,
                        stage=stage,
                        note=(
                            "Build produced no committed product files in the isolated workspace."
                        ),
                        recorded_stages=recorded_stages,
                    )

        return {
            "order_id": order_id,
            "product_id": product_id,
            "status": "evaluated",
            "stage": BUILD_STAGES[-1],
            "stages": recorded_stages,
        }
