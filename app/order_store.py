
import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.config import (
    DEFAULT_DATABASE_PATH,
    ENV_DATABASE_PATH,
    load_runtime_dotenv,
    resolve_database_path,
)

from app.policies.build_ledger import validate_build_record
from app.policies.product_mold import (
    MoldValidationError,
    _ensure_no_forbidden_keys,
    validate_product_mold,
)
from app.policies.release import (
    PUBLICATION_FAILED,
    PUBLICATION_PENDING,
    PUBLICATION_PUBLISHED,
    PUBLICATION_UNCERTAIN,
    RECORDABLE_OUTCOME_STATUSES,
    validate_change_factory_response,
    validate_change_release_payload,
    validate_factory_release_response,
    validate_internal_release_payload,
    validate_order_product_consistency,
    validate_release_payload,
)


DATABASE_PATH = DEFAULT_DATABASE_PATH


class OrderStore:
    """A small SQLite-backed store with a dictionary-like interface."""

    def __init__(self, db_path: Path | str | None = None):
        if db_path is not None:
            resolved_path = Path(db_path)
        elif (
            ENV_DATABASE_PATH in os.environ
            and os.environ[ENV_DATABASE_PATH] != ""
        ):
            resolved_path = resolve_database_path()
        else:
            resolved_path = Path(DATABASE_PATH)

        self.db_path = resolved_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(
        self,
        *,
        immediate: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)

        try:
            if immediate:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS deliveries (
                    request_id TEXT PRIMARY KEY,
                    fingerprint_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    response_json TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS product_molds (
                    product_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    order_id TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY (product_id, version)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_product_molds_order_id
                    ON product_molds (order_id)
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_product_molds_change_order_unique
                    ON product_molds (order_id)
                    WHERE json_extract(data_json, '$.order_kind') = 'change'
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS build_ledger (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    data_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_build_ledger_product_seq
                    ON build_ledger (product_id, seq)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_build_ledger_order_seq
                    ON build_ledger (order_id, seq)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_build_ledger_product_stage_seq
                    ON build_ledger (product_id, stage, seq)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS product_repos (
                    product_id TEXT PRIMARY KEY,
                    repo_path TEXT NOT NULL UNIQUE,
                    data_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS discovery_usage (
                    order_id TEXT PRIMARY KEY,
                    question_count INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS releases (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    data_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_releases_order_seq
                    ON releases (order_id, seq)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_releases_product_seq
                    ON releases (product_id, seq)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS webhook_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    webhook_id TEXT NOT NULL UNIQUE,
                    order_id TEXT,
                    event_type TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    received_at_virtual TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_webhook_events_order_seq
                    ON webhook_events (order_id, seq)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_webhook_events_type_seq
                    ON webhook_events (event_type, seq)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS discovered_tool_catalogs (
                    order_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    captured_at_virtual TEXT,
                    tools_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_discovered_tool_catalogs_product
                    ON discovered_tool_catalogs (product_id)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS discovered_role_tool_catalogs (
                    order_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    captured_at_virtual TEXT,
                    tools_json TEXT NOT NULL,
                    PRIMARY KEY (order_id, role)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_discovered_role_tool_catalogs_product
                    ON discovered_role_tool_catalogs (product_id, role)
                """
            )

    def __contains__(self, order_id: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "SELECT 1 FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()

        return result is not None

    def __getitem__(self, order_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            result = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()

        if result is None:
            raise KeyError(order_id)

        return json.loads(result[0])

    def __setitem__(
        self,
        order_id: str,
        order_data: dict[str, Any],
    ) -> None:
        serialized_data = json.dumps(order_data)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO orders (order_id, data_json)
                VALUES (?, ?)
                ON CONFLICT(order_id)
                DO UPDATE SET data_json = excluded.data_json
                """,
                (order_id, serialized_data),
            )

    def get(
        self,
        order_id: str,
        default: Any = None,
    ) -> dict[str, Any] | Any:
        try:
            return self[order_id]
        except KeyError:
            return default

    def update(
        self,
        order_id: str,
        updates: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Atomically merge updates into an existing order and persist to SQLite."""

        merged_updates: dict[str, Any] = {}
        if updates is not None:
            merged_updates.update(updates)
        if fields:
            merged_updates.update(fields)

        with self._connect(immediate=True) as connection:
            result = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()

            if result is None:
                raise KeyError(order_id)

            order_data = json.loads(result[0])

            if not merged_updates:
                return order_data

            order_data.update(merged_updates)
            serialized_data = json.dumps(order_data)

            connection.execute(
                "UPDATE orders SET data_json = ? WHERE order_id = ?",
                (serialized_data, order_id),
            )

        return json.loads(serialized_data)

    def create_if_absent(
        self,
        order_id: str,
        order_data: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically insert order_data if order_id does not already exist."""

        serialized_data = json.dumps(order_data)

        with self._connect(immediate=True) as connection:
            existing = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()

            if existing is not None:
                return False, json.loads(existing[0])

            connection.execute(
                "INSERT INTO orders (order_id, data_json) VALUES (?, ?)",
                (order_id, serialized_data),
            )

        return True, json.loads(serialized_data)

    def list_orders_by_state(self, state: str) -> list[dict[str, Any]]:
        """List stored orders matching `state` in insertion order."""

        if not isinstance(state, str) or not state.strip():
            raise ValueError("state must be a non-empty string.")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT data_json
                FROM orders
                WHERE json_extract(data_json, '$.state') = ?
                ORDER BY rowid ASC
                """,
                (state,),
            ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def claim_next_queued_order(
        self,
        *,
        claimed_stage: str = "Queued claim",
    ) -> dict[str, Any] | None:
        """Atomically transition the oldest queued order to `building` and return it."""

        if not isinstance(claimed_stage, str) or not claimed_stage.strip():
            raise ValueError("claimed_stage must be a non-empty string.")

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT order_id, data_json
                FROM orders
                WHERE json_extract(data_json, '$.state') = 'queued'
                ORDER BY rowid ASC
                LIMIT 1
                """
            ).fetchone()

            if row is None:
                return None

            order_id, raw_json = row
            order_data = json.loads(raw_json)
            order_data["state"] = "building"
            order_data["stage"] = claimed_stage
            serialized_data = json.dumps(order_data)

            connection.execute(
                """
                UPDATE orders
                SET data_json = ?
                WHERE order_id = ?
                """,
                (serialized_data, order_id),
            )

        return json.loads(serialized_data)

    def get_live_release(self, product_id: str) -> dict[str, Any] | None:
        """Return the active live release record for product_id, if any."""

        with self._connect() as connection:
            result = connection.execute(
                "SELECT data_json FROM products WHERE product_id = ?",
                (product_id,),
            ).fetchone()

        if result is None:
            return None

        return json.loads(result[0])

    def set_live_release(
        self,
        product_id: str,
        release_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist the live release record for product_id without modifying orders."""

        serialized_data = json.dumps(dict(release_data))

        with self._connect(immediate=True) as connection:
            connection.execute(
                """
                INSERT INTO products (product_id, data_json)
                VALUES (?, ?)
                ON CONFLICT(product_id)
                DO UPDATE SET data_json = excluded.data_json
                """,
                (product_id, serialized_data),
            )

        return json.loads(serialized_data)

    def get_delivery(self, request_id: str) -> dict[str, Any] | None:
        """Return the stored delivery record for request_id, if any."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT request_id, fingerprint_json, status, response_json
                FROM deliveries
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()

        if row is None:
            return None

        return {
            "request_id": row[0],
            "fingerprint": json.loads(row[1]),
            "status": row[2],
            "response": json.loads(row[3]) if row[3] is not None else None,
        }

    def claim_delivery(
        self,
        request_id: str,
        fingerprint: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Atomically claim request_id as in_flight or return existing/conflict."""

        serialized_fingerprint = json.dumps(dict(fingerprint), sort_keys=True)
        normalized_fingerprint = json.loads(serialized_fingerprint)

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT request_id, fingerprint_json, status, response_json
                FROM deliveries
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()

            if row is None:
                connection.execute(
                    """
                    INSERT INTO deliveries (
                        request_id,
                        fingerprint_json,
                        status,
                        response_json
                    )
                    VALUES (?, ?, 'in_flight', NULL)
                    """,
                    (request_id, serialized_fingerprint),
                )
                return (
                    "created",
                    {
                        "request_id": request_id,
                        "fingerprint": normalized_fingerprint,
                        "status": "in_flight",
                        "response": None,
                    },
                )

            existing_fingerprint = json.loads(row[1])
            existing_record = {
                "request_id": row[0],
                "fingerprint": existing_fingerprint,
                "status": row[2],
                "response": (
                    json.loads(row[3]) if row[3] is not None else None
                ),
            }

            if row[1] == serialized_fingerprint:
                return "existing", existing_record

            return "conflict", existing_record

    def finalize_delivery(
        self,
        request_id: str,
        response: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Finalize an existing in_flight delivery with its exact response."""

        serialized_response = json.dumps(dict(response))

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT fingerprint_json, status
                FROM deliveries
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()

            if row is None:
                raise KeyError(request_id)

            if row[1] != "in_flight":
                raise ValueError(
                    f"Delivery {request_id!r} is not in_flight "
                    f"(current status: {row[1]!r})."
                )

            connection.execute(
                """
                UPDATE deliveries
                SET status = 'finalized', response_json = ?
                WHERE request_id = ? AND status = 'in_flight'
                """,
                (serialized_response, request_id),
            )

            fingerprint = json.loads(row[0])

        return {
            "request_id": request_id,
            "fingerprint": fingerprint,
            "status": "finalized",
            "response": json.loads(serialized_response),
        }

    @staticmethod
    def _validate_non_empty_id(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        return value

    @staticmethod
    def _validate_mold_version(version: Any) -> int:
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError(
                "version must be an integer >= 1 (booleans are not allowed)."
            )
        return version

    def save_product_mold(
        self,
        mold_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and persist an explicit immutable product mold version."""

        validated = validate_product_mold(mold_data)
        product_id = validated["product_id"]
        version = validated["version"]
        order_id = validated["order_id"]
        serialized_data = json.dumps(validated, sort_keys=True, allow_nan=False)

        with self._connect(immediate=True) as connection:
            existing = connection.execute(
                """
                SELECT 1
                FROM product_molds
                WHERE product_id = ? AND version = ?
                """,
                (product_id, version),
            ).fetchone()

            if existing is not None:
                raise ValueError(
                    f"Product mold for {product_id!r} version {version} "
                    "already exists."
                )

            connection.execute(
                """
                INSERT INTO product_molds (
                    product_id,
                    version,
                    order_id,
                    data_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (product_id, version, order_id, serialized_data),
            )

        return json.loads(serialized_data)

    def append_product_mold_version(
        self,
        product_id: str,
        mold_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Atomically assign the next version and persist an immutable mold."""

        self._validate_non_empty_id(product_id, "product_id")
        if not isinstance(mold_data, Mapping):
            raise MoldValidationError("Product mold must be a mapping.")

        candidate = dict(mold_data)

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT COALESCE(MAX(version), 0)
                FROM product_molds
                WHERE product_id = ?
                """,
                (product_id,),
            ).fetchone()

            next_version = row[0] + 1
            candidate["product_id"] = product_id
            candidate["version"] = next_version

            validated = validate_product_mold(candidate)
            serialized_data = json.dumps(
                validated,
                sort_keys=True,
                allow_nan=False,
            )

            connection.execute(
                """
                INSERT INTO product_molds (
                    product_id,
                    version,
                    order_id,
                    data_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    product_id,
                    next_version,
                    validated["order_id"],
                    serialized_data,
                ),
            )

        return json.loads(serialized_data)

    def accept_change_order_mold(
        self,
        *,
        order_id: str,
        product_id: str,
        draft_mold: Mapping[str, Any],
        live_release_version: str,
        expected_base_version: int,
        stage: str = "Change accepted",
        compared_fields: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically accept a change order: verify/insert mold and update order."""

        self._validate_non_empty_id(order_id, "order_id")
        self._validate_non_empty_id(product_id, "product_id")
        self._validate_non_empty_id(
            live_release_version,
            "live_release_version",
        )
        self._validate_non_empty_id(stage, "stage")
        self._validate_mold_version(expected_base_version)
        if not isinstance(draft_mold, Mapping):
            raise MoldValidationError("Product mold must be a mapping.")

        with self._connect(immediate=True) as connection:
            order_row = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order_row is None:
                raise ValueError(f"Order {order_id!r} was not found.")

            order = json.loads(order_row[0])
            if order.get("kind") != "change":
                raise ValueError(
                    f"Order {order_id!r} has kind {order.get('kind')!r}; "
                    "expected 'change'."
                )
            if order.get("product_id") != product_id:
                raise ValueError(
                    f"Order {order_id!r} product_id ({order.get('product_id')!r}) "
                    f"does not match {product_id!r}."
                )

            product_row = connection.execute(
                "SELECT data_json FROM products WHERE product_id = ?",
                (product_id,),
            ).fetchone()
            if product_row is None:
                raise ValueError(
                    f"Product {product_id!r} has no published live release."
                )
            live_release = json.loads(product_row[0])
            if live_release.get("version") != live_release_version:
                return (
                    "conflict",
                    {
                        "reason": (
                            f"Live release for product {product_id!r} changed "
                            f"to {live_release.get('version')!r}, expected "
                            f"{live_release_version!r}."
                        )
                    },
                )

            existing_row = connection.execute(
                """
                SELECT data_json
                FROM product_molds
                WHERE order_id = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (order_id,),
            ).fetchone()

            if existing_row is not None:
                existing_mold = validate_product_mold(
                    json.loads(existing_row[0])
                )
                if (
                    existing_mold["product_id"] != product_id
                    or existing_mold["order_kind"] != "change"
                    or existing_mold["parent_version"] != expected_base_version
                ):
                    return (
                        "conflict",
                        {
                            "reason": (
                                f"Existing mold for change order {order_id!r} "
                                "conflicts with current product/live-release lineage."
                            )
                        },
                    )

                if order.get("parent_live_version") != live_release_version:
                    return (
                        "conflict",
                        {
                            "reason": (
                                f"Change order {order_id!r} was accepted against "
                                f"live release {order.get('parent_live_version')!r}, "
                                f"not current live release {live_release_version!r}."
                            )
                        },
                    )

                if compared_fields is not None:
                    for key, expected_val in compared_fields.items():
                        if key in {
                            "version",
                            "created_at_virtual",
                            "updated_at_virtual",
                        }:
                            continue
                        if existing_mold.get(key) != expected_val:
                            return (
                                "conflict",
                                {
                                    "reason": (
                                        f"Change order {order_id!r} already has "
                                        f"a conflicting derived mold field {key!r}."
                                    )
                                },
                            )

                return "existing", existing_mold

            max_row = connection.execute(
                """
                SELECT COALESCE(MAX(version), 0)
                FROM product_molds
                WHERE product_id = ?
                """,
                (product_id,),
            ).fetchone()
            next_version = max_row[0] + 1

            candidate = dict(draft_mold)
            candidate["product_id"] = product_id
            candidate["version"] = next_version
            validated = validate_product_mold(candidate)
            if validated["order_kind"] != "change":
                raise MoldValidationError(
                    "accept_change_order_mold requires order_kind='change'."
                )
            if validated["order_id"] != order_id:
                raise MoldValidationError(
                    f"Mold order_id ({validated['order_id']!r}) must match "
                    f"order_id ({order_id!r})."
                )
            if validated["parent_version"] != expected_base_version:
                raise MoldValidationError(
                    f"Mold parent_version ({validated['parent_version']}) "
                    f"must equal expected base version {expected_base_version}."
                )

            serialized_mold = json.dumps(
                validated,
                sort_keys=True,
                allow_nan=False,
            )
            connection.execute(
                """
                INSERT INTO product_molds (
                    product_id,
                    version,
                    order_id,
                    data_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    product_id,
                    next_version,
                    order_id,
                    serialized_mold,
                ),
            )

            order["stage"] = stage
            order["parent_version"] = validated["parent_version"]
            order["parent_live_version"] = live_release_version
            order["mold_version"] = validated["version"]
            serialized_order = json.dumps(order, allow_nan=False)
            connection.execute(
                """
                UPDATE orders
                SET data_json = ?
                WHERE order_id = ?
                """,
                (serialized_order, order_id),
            )

        return "created", json.loads(serialized_mold)

    def get_product_mold(
        self,
        product_id: str,
        version: int | None = None,
    ) -> dict[str, Any] | None:
        """Return the specified mold version, or latest when version is None."""

        self._validate_non_empty_id(product_id, "product_id")

        if version is not None:
            self._validate_mold_version(version)
            query = """
                SELECT data_json
                FROM product_molds
                WHERE product_id = ? AND version = ?
            """
            params: tuple[Any, ...] = (product_id, version)
        else:
            query = """
                SELECT data_json
                FROM product_molds
                WHERE product_id = ?
                ORDER BY version DESC
                LIMIT 1
            """
            params = (product_id,)

        with self._connect() as connection:
            row = connection.execute(query, params).fetchone()

        if row is None:
            return None

        return json.loads(row[0])

    def list_product_mold_versions(
        self,
        product_id: str,
    ) -> list[dict[str, Any]]:
        """Return all persisted mold versions for product_id in ascending order."""

        self._validate_non_empty_id(product_id, "product_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT data_json
                FROM product_molds
                WHERE product_id = ?
                ORDER BY version ASC
                """,
                (product_id,),
            ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def get_product_mold_by_order(
        self,
        order_id: str,
    ) -> dict[str, Any] | None:
        """Return the latest mold version associated with order_id, if any."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT data_json
                FROM product_molds
                WHERE order_id = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (order_id,),
            ).fetchone()

        if row is None:
            return None

        return json.loads(row[0])

    def append_build_record(
        self,
        record: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and append an immutable build-ledger record."""

        validated = validate_build_record(record)
        serialized_data = json.dumps(validated, sort_keys=True, allow_nan=False)

        with self._connect(immediate=True) as connection:
            connection.execute(
                """
                INSERT INTO build_ledger (
                    product_id,
                    order_id,
                    stage,
                    data_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    validated["product"],
                    validated["order_id"],
                    validated["stage"],
                    serialized_data,
                ),
            )

        return json.loads(serialized_data)

    def list_build_records_by_product(
        self,
        product_id: str,
    ) -> list[dict[str, Any]]:
        """Return build records for product_id in insertion order."""

        self._validate_non_empty_id(product_id, "product_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT data_json
                FROM build_ledger
                WHERE product_id = ?
                ORDER BY seq ASC
                """,
                (product_id,),
            ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def list_build_records_by_order(
        self,
        order_id: str,
    ) -> list[dict[str, Any]]:
        """Return build records for order_id in insertion order."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT data_json
                FROM build_ledger
                WHERE order_id = ?
                ORDER BY seq ASC
                """,
                (order_id,),
            ).fetchall()

        return [json.loads(row[0]) for row in rows]

    def register_product_repo(
        self,
        product_id: str,
        repo_path: str,
    ) -> dict[str, Any]:
        """Register a one-to-one product_id to repo_path mapping atomically."""

        self._validate_non_empty_id(product_id, "product_id")
        self._validate_non_empty_id(repo_path, "repo_path")

        repo_record = {
            "product_id": product_id,
            "repo_path": repo_path,
        }
        serialized_data = json.dumps(
            repo_record,
            sort_keys=True,
            allow_nan=False,
        )

        with self._connect(immediate=True) as connection:
            existing_by_product = connection.execute(
                """
                SELECT repo_path, data_json
                FROM product_repos
                WHERE product_id = ?
                """,
                (product_id,),
            ).fetchone()

            if existing_by_product is not None:
                if existing_by_product[0] == repo_path:
                    return json.loads(existing_by_product[1])
                raise ValueError(
                    f"Product {product_id!r} is already registered to "
                    f"{existing_by_product[0]!r}."
                )

            existing_by_path = connection.execute(
                """
                SELECT product_id
                FROM product_repos
                WHERE repo_path = ?
                """,
                (repo_path,),
            ).fetchone()

            if existing_by_path is not None:
                raise ValueError(
                    f"Repository path {repo_path!r} is already registered to "
                    f"product {existing_by_path[0]!r}."
                )

            connection.execute(
                """
                INSERT INTO product_repos (
                    product_id,
                    repo_path,
                    data_json
                )
                VALUES (?, ?, ?)
                """,
                (product_id, repo_path, serialized_data),
            )

        return json.loads(serialized_data)

    def get_product_repo(self, product_id: str) -> dict[str, Any] | None:
        """Return the registered repository mapping for product_id, if any."""

        self._validate_non_empty_id(product_id, "product_id")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT data_json
                FROM product_repos
                WHERE product_id = ?
                """,
                (product_id,),
            ).fetchone()

        if row is None:
            return None

        return json.loads(row[0])

    def get_discovery_question_count(self, order_id: str) -> int:
        """Return the number of discovery questions reserved for order_id."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT question_count
                FROM discovery_usage
                WHERE order_id = ?
                """,
                (order_id,),
            ).fetchone()

        return row[0] if row is not None else 0

    def reserve_discovery_question(
        self,
        order_id: str,
        max_questions: int = 60,
    ) -> int:
        """Atomically reserve one discovery question slot for order_id."""

        self._validate_non_empty_id(order_id, "order_id")
        if (
            isinstance(max_questions, bool)
            or not isinstance(max_questions, int)
            or max_questions < 1
        ):
            raise ValueError("max_questions must be an integer >= 1.")

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT question_count
                FROM discovery_usage
                WHERE order_id = ?
                """,
                (order_id,),
            ).fetchone()

            current = row[0] if row is not None else 0
            if current >= max_questions:
                raise ValueError(
                    f"Discovery question limit ({max_questions}) reached "
                    f"for order {order_id!r}."
                )

            next_count = current + 1
            connection.execute(
                """
                INSERT INTO discovery_usage (order_id, question_count)
                VALUES (?, ?)
                ON CONFLICT(order_id)
                DO UPDATE SET question_count = excluded.question_count
                """,
                (order_id, next_count),
            )

        return next_count

    @staticmethod
    def _validate_attempt_id(attempt_id: Any) -> int:
        if (
            isinstance(attempt_id, bool)
            or not isinstance(attempt_id, int)
            or attempt_id < 1
        ):
            raise ValueError("attempt_id must be a positive integer.")
        return attempt_id

    @staticmethod
    def _validate_optional_note(note: Any) -> str | None:
        if note is not None and not isinstance(note, str):
            raise ValueError("note must be a string or None.")
        return note

    @staticmethod
    def _row_to_release_record(seq: int, data_json: str) -> dict[str, Any]:
        record = json.loads(data_json)
        record["attempt_id"] = seq
        return record

    def create_release_attempt(
        self,
        order_id: str,
        release: Mapping[str, Any],
        *,
        virtual_now: str,
        note: str | None = None,
        release_kind: str = "new_product",
        expected_parent_live_version: str | None = None,
    ) -> dict[str, Any]:
        """Persist a publication_pending release attempt before factory dispatch."""

        self._validate_non_empty_id(order_id, "order_id")
        self._validate_non_empty_id(virtual_now, "virtual_now")
        self._validate_optional_note(note)
        if release_kind not in {"new_product", "change"}:
            raise ValueError(
                f"Unsupported release_kind {release_kind!r}; expected "
                "'new_product' or 'change'."
            )
        if (
            release_kind == "new_product"
            and expected_parent_live_version is not None
        ):
            raise ValueError(
                "expected_parent_live_version is only valid for change releases."
            )

        if release_kind == "change":
            cleaned_release = validate_change_release_payload(
                release,
                parent_live_version=expected_parent_live_version,
            )
        else:
            cleaned_release = validate_internal_release_payload(release)
        product_id = cleaned_release["product_id"]
        version = cleaned_release["version"]

        with self._connect(immediate=True) as connection:
            order_row = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order_row is None:
                raise ValueError(f"Order {order_id!r} not found.")

            order = json.loads(order_row[0])
            order_kind = order.get("kind")
            if release_kind == "change" and order_kind != "change":
                raise ValueError(
                    f"Order {order_id!r} has kind {order_kind!r}; expected 'change'."
                )
            if release_kind == "new_product" and order_kind == "change":
                raise ValueError(
                    f"Order {order_id!r} is a change order and requires release_kind='change'."
                )

            validate_order_product_consistency(
                order_id,
                cleaned_release,
                order=order,
            )

            parent_live_version: str | None = None
            if release_kind == "change":
                live_row = connection.execute(
                    "SELECT data_json FROM products WHERE product_id = ?",
                    (product_id,),
                ).fetchone()
                if live_row is None:
                    raise ValueError(
                        f"Product {product_id!r} has no published live release "
                        f"for change order {order_id!r}."
                    )
                current_live = json.loads(live_row[0])
                live_version = (
                    current_live.get("version")
                    if isinstance(current_live, Mapping)
                    else None
                )
                if not isinstance(live_version, str) or not live_version.strip():
                    raise ValueError(
                        f"Product {product_id!r} live release is missing a valid version."
                    )
                if (
                    expected_parent_live_version is not None
                    and expected_parent_live_version != live_version
                ):
                    raise ValueError(
                        f"Expected parent live version {expected_parent_live_version!r} "
                        f"does not match current live version {live_version!r}."
                    )
                order_parent_live = order.get("parent_live_version")
                if (
                    order_parent_live is not None
                    and order_parent_live != live_version
                ):
                    raise ValueError(
                        f"Order {order_id!r} parent_live_version {order_parent_live!r} "
                        f"does not match current live version {live_version!r}."
                    )
                if version == live_version:
                    raise ValueError(
                        f"Change release version {version!r} must differ from "
                        f"current live version {live_version!r}."
                    )
                parent_live_version = live_version

            existing_statuses = {
                row[0]
                for row in connection.execute(
                    "SELECT status FROM releases WHERE order_id = ?",
                    (order_id,),
                ).fetchall()
            }
            if PUBLICATION_PENDING in existing_statuses:
                raise ValueError(
                    f"Order {order_id!r} already has a pending release attempt."
                )
            if PUBLICATION_UNCERTAIN in existing_statuses:
                raise ValueError(
                    f"Order {order_id!r} has an uncertain release attempt that "
                    "must be reconciled before another attempt."
                )
            if PUBLICATION_PUBLISHED in existing_statuses:
                raise ValueError(
                    f"Order {order_id!r} already has a published release."
                )

            record: dict[str, Any] = {
                "order_id": order_id,
                "product_id": product_id,
                "version": version,
                "status": PUBLICATION_PENDING,
                "release": cleaned_release,
                "factory_response": None,
                "created_at_virtual": virtual_now,
                "updated_at_virtual": virtual_now,
                "published_at_virtual": None,
                "note": note,
            }
            if release_kind == "change":
                record["release_kind"] = "change"
                record["parent_live_version"] = parent_live_version
            serialized = json.dumps(record, allow_nan=False)
            cursor = connection.execute(
                """
                INSERT INTO releases (
                    order_id,
                    product_id,
                    version,
                    status,
                    data_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    product_id,
                    version,
                    PUBLICATION_PENDING,
                    serialized,
                ),
            )
            attempt_id = int(cursor.lastrowid)

        return self._row_to_release_record(attempt_id, serialized)

    def get_release_attempt(self, attempt_id: int) -> dict[str, Any] | None:
        """Return a specific release attempt by attempt_id, if present."""

        self._validate_attempt_id(attempt_id)

        with self._connect() as connection:
            row = connection.execute(
                "SELECT seq, data_json FROM releases WHERE seq = ?",
                (attempt_id,),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_release_record(row[0], row[1])

    def get_release_by_order(self, order_id: str) -> dict[str, Any] | None:
        """Return the latest release record for order_id, if any."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT seq, data_json
                FROM releases
                WHERE order_id = ?
                ORDER BY seq DESC
                LIMIT 1
                """,
                (order_id,),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_release_record(row[0], row[1])

    def list_release_records_by_order(
        self,
        order_id: str,
    ) -> list[dict[str, Any]]:
        """Return all release attempts for order_id in creation order."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT seq, data_json
                FROM releases
                WHERE order_id = ?
                ORDER BY seq ASC
                """,
                (order_id,),
            ).fetchall()

        return [self._row_to_release_record(seq, data) for seq, data in rows]

    def list_release_records_by_product(
        self,
        product_id: str,
    ) -> list[dict[str, Any]]:
        """Return all release records for product_id in creation order."""

        self._validate_non_empty_id(product_id, "product_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT seq, data_json
                FROM releases
                WHERE product_id = ?
                ORDER BY seq ASC
                """,
                (product_id,),
            ).fetchall()

        return [self._row_to_release_record(seq, data) for seq, data in rows]

    def record_release_outcome(
        self,
        attempt_id: int,
        status: str,
        *,
        virtual_now: str,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Transition a publication_pending release attempt to failed or uncertain."""

        self._validate_attempt_id(attempt_id)
        self._validate_non_empty_id(virtual_now, "virtual_now")
        self._validate_optional_note(note)

        if status not in RECORDABLE_OUTCOME_STATUSES:
            raise ValueError(
                f"Invalid outcome status {status!r}; expected one of "
                f"{sorted(RECORDABLE_OUTCOME_STATUSES)}."
            )

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                "SELECT status, data_json FROM releases WHERE seq = ?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Release attempt {attempt_id} not found.")

            current_status, data_json = row
            if current_status != PUBLICATION_PENDING:
                raise ValueError(
                    f"Cannot transition release attempt {attempt_id} from "
                    f"{current_status!r} to {status!r}."
                )

            record = json.loads(data_json)
            record["status"] = status
            record["updated_at_virtual"] = virtual_now
            if note is not None:
                record["note"] = note

            serialized = json.dumps(record, allow_nan=False)
            connection.execute(
                """
                UPDATE releases
                SET status = ?, data_json = ?
                WHERE seq = ?
                """,
                (status, serialized, attempt_id),
            )

        return self._row_to_release_record(attempt_id, serialized)

    def reconcile_release_attempt(
        self,
        attempt_id: int,
        *,
        virtual_now: str,
        note: str,
    ) -> dict[str, Any]:
        """Explicitly resolve an uncertain release attempt to failed."""

        self._validate_attempt_id(attempt_id)
        self._validate_non_empty_id(virtual_now, "virtual_now")
        self._validate_non_empty_id(note, "note")

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                "SELECT status, data_json FROM releases WHERE seq = ?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Release attempt {attempt_id} not found.")

            current_status, data_json = row
            if current_status != PUBLICATION_UNCERTAIN:
                raise ValueError(
                    f"Only {PUBLICATION_UNCERTAIN!r} attempts can be "
                    f"reconciled; current status is {current_status!r}."
                )

            record = json.loads(data_json)
            record["status"] = PUBLICATION_FAILED
            record["updated_at_virtual"] = virtual_now
            record["note"] = note

            serialized = json.dumps(record, allow_nan=False)
            connection.execute(
                """
                UPDATE releases
                SET status = ?, data_json = ?
                WHERE seq = ?
                """,
                (PUBLICATION_FAILED, serialized, attempt_id),
            )

        return self._row_to_release_record(attempt_id, serialized)

    def promote_release(
        self,
        attempt_id: int,
        factory_response: Mapping[str, Any],
        *,
        virtual_now: str,
        stage: str = "Live",
        note: str | None = None,
    ) -> dict[str, Any]:
        """Atomically publish an accepted pending release and set order/product live."""

        self._validate_attempt_id(attempt_id)
        self._validate_non_empty_id(virtual_now, "virtual_now")
        self._validate_non_empty_id(stage, "stage")
        self._validate_optional_note(note)

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                "SELECT status, data_json FROM releases WHERE seq = ?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Release attempt {attempt_id} not found.")

            current_status, data_json = row
            if current_status != PUBLICATION_PENDING:
                raise ValueError(
                    f"Release attempt {attempt_id} cannot be promoted from "
                    f"status {current_status!r}; expected {PUBLICATION_PENDING!r}."
                )

            record = json.loads(data_json)
            release_kind = record.get("release_kind", "new_product")
            order_id = record["order_id"]
            product_id = record["product_id"]
            version = record["version"]

            if release_kind == "change":
                parent_live_version = record.get("parent_live_version")
                if (
                    not isinstance(parent_live_version, str)
                    or not parent_live_version.strip()
                ):
                    raise ValueError(
                        f"Change release attempt {attempt_id} is missing "
                        "parent_live_version."
                    )
                cleaned_release = validate_change_release_payload(
                    record["release"],
                    parent_live_version=parent_live_version,
                )
                validated_response = validate_change_factory_response(
                    factory_response,
                    expected_order_id=order_id,
                    expected_version=version,
                    expected_product_id=product_id,
                )
            elif release_kind == "new_product":
                cleaned_release = validate_internal_release_payload(
                    record["release"]
                )
                validated_response = validate_factory_release_response(
                    factory_response,
                    expected_order_id=order_id,
                    expected_product_id=product_id,
                    expected_version=version,
                )
            else:
                raise ValueError(
                    f"Unsupported release_kind {release_kind!r} on attempt "
                    f"{attempt_id}."
                )

            order_row = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order_row is None:
                raise ValueError(f"Order {order_id!r} not found.")

            order = json.loads(order_row[0])
            order_kind = order.get("kind")
            if release_kind == "change" and order_kind != "change":
                raise ValueError(
                    f"Order {order_id!r} has kind {order_kind!r}; expected 'change'."
                )
            validate_order_product_consistency(
                order_id,
                cleaned_release,
                order=order,
            )

            live_mold_version = order.get("mold_version")
            if release_kind == "change":
                live_row = connection.execute(
                    "SELECT data_json FROM products WHERE product_id = ?",
                    (product_id,),
                ).fetchone()
                if live_row is None:
                    raise ValueError(
                        f"Product {product_id!r} has no published live release "
                        f"to replace for change order {order_id!r}."
                    )
                current_live = json.loads(live_row[0])
                current_live_version = (
                    current_live.get("version")
                    if isinstance(current_live, Mapping)
                    else None
                )
                if current_live_version != parent_live_version:
                    raise ValueError(
                        f"Stale parent live release for product {product_id!r}: "
                        f"expected {parent_live_version!r}, found "
                        f"{current_live_version!r}."
                    )
                order_parent_live = order.get("parent_live_version")
                if (
                    order_parent_live is not None
                    and order_parent_live != parent_live_version
                ):
                    raise ValueError(
                        f"Order {order_id!r} parent_live_version {order_parent_live!r} "
                        f"does not match attempt parent_live_version "
                        f"{parent_live_version!r}."
                    )
                if not isinstance(live_mold_version, int) or isinstance(
                    live_mold_version, bool
                ):
                    mold_row = connection.execute(
                        """
                        SELECT version FROM product_molds
                        WHERE product_id = ? AND order_id = ?
                        ORDER BY version DESC
                        LIMIT 1
                        """,
                        (product_id, order_id),
                    ).fetchone()
                    if mold_row is not None:
                        live_mold_version = int(mold_row[0])

            record["status"] = PUBLICATION_PUBLISHED
            record["factory_response"] = validated_response
            record["updated_at_virtual"] = virtual_now
            record["published_at_virtual"] = virtual_now
            if note is not None:
                record["note"] = note

            serialized_release = json.dumps(record, allow_nan=False)
            live_release = {
                **cleaned_release,
                "order_id": order_id,
                "attempt_id": attempt_id,
                "factory_seq": validated_response["seq"],
                "published_at_virtual": virtual_now,
            }
            if release_kind == "change":
                live_release["parent_live_version"] = parent_live_version
            if isinstance(live_mold_version, int) and not isinstance(
                live_mold_version, bool
            ):
                live_release["mold_version"] = live_mold_version
            serialized_live = json.dumps(live_release, allow_nan=False)

            order["state"] = "live"
            order["stage"] = stage
            order["release"] = version
            if note is not None:
                order["note"] = note
            serialized_order = json.dumps(order, allow_nan=False)

            connection.execute(
                """
                UPDATE releases
                SET status = ?, data_json = ?
                WHERE seq = ?
                """,
                (PUBLICATION_PUBLISHED, serialized_release, attempt_id),
            )
            connection.execute(
                """
                INSERT INTO products (product_id, data_json)
                VALUES (?, ?)
                ON CONFLICT(product_id)
                DO UPDATE SET data_json = excluded.data_json
                """,
                (product_id, serialized_live),
            )
            connection.execute(
                """
                UPDATE orders
                SET data_json = ?
                WHERE order_id = ?
                """,
                (serialized_order, order_id),
            )

        return self._row_to_release_record(attempt_id, serialized_release)

    _WEBHOOK_FORBIDDEN_KEYS = frozenset(
        {
            "webhook_secret",
            "inbound_secret",
            "factory_token",
            "app_token",
            "relay_key",
            "authorization",
            "webhook_signature",
            "webhook-signature",
            "model_gateway",
            "api_key",
            "password",
        }
    )
    _WEBHOOK_FINAL_STATUSES = frozenset(
        {"recorded", "processed", "rejected", "failed"}
    )

    @classmethod
    def _ensure_no_webhook_credentials(
        cls,
        value: Any,
        path: str = "webhook",
    ) -> None:
        if isinstance(value, Mapping):
            for raw_key, nested_val in value.items():
                if (
                    isinstance(raw_key, str)
                    and raw_key.strip().lower() in cls._WEBHOOK_FORBIDDEN_KEYS
                ):
                    raise ValueError(
                        f"Forbidden credential key {raw_key!r} at {path}."
                    )
                cls._ensure_no_webhook_credentials(
                    nested_val,
                    f"{path}.{raw_key}",
                )
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                cls._ensure_no_webhook_credentials(item, f"{path}[{idx}]")

    @staticmethod
    def _row_to_webhook_record(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "seq": row[0],
            "webhook_id": row[1],
            "order_id": row[2],
            "event_type": row[3],
            "payload_sha256": row[4],
            "status": row[5],
            "payload": json.loads(row[6]),
            "result": json.loads(row[7]) if row[7] is not None else None,
            "received_at_virtual": row[8],
        }

    def get_webhook_event(self, webhook_id: str) -> dict[str, Any] | None:
        """Return the stored webhook event record for webhook_id, if any."""

        self._validate_non_empty_id(webhook_id, "webhook_id")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    seq,
                    webhook_id,
                    order_id,
                    event_type,
                    payload_sha256,
                    status,
                    payload_json,
                    result_json,
                    received_at_virtual
                FROM webhook_events
                WHERE webhook_id = ?
                """,
                (webhook_id,),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_webhook_record(row)

    def list_webhook_events_by_order(
        self,
        order_id: str,
    ) -> list[dict[str, Any]]:
        """Return stored webhook events for order_id in insertion order."""

        self._validate_non_empty_id(order_id, "order_id")

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    seq,
                    webhook_id,
                    order_id,
                    event_type,
                    payload_sha256,
                    status,
                    payload_json,
                    result_json,
                    received_at_virtual
                FROM webhook_events
                WHERE order_id = ?
                ORDER BY seq ASC
                """,
                (order_id,),
            ).fetchall()

        return [self._row_to_webhook_record(row) for row in rows]

    def _prepare_webhook_payload(
        self,
        webhook_id: str,
        *,
        event_type: str,
        payload: Mapping[str, Any],
        order_id: str | None = None,
        received_at_virtual: str | None = None,
    ) -> tuple[str, str]:
        self._validate_non_empty_id(webhook_id, "webhook_id")
        self._validate_non_empty_id(event_type, "event_type")
        if order_id is not None:
            self._validate_non_empty_id(order_id, "order_id")
        if received_at_virtual is not None:
            self._validate_non_empty_id(
                received_at_virtual,
                "received_at_virtual",
            )
        if not isinstance(payload, Mapping):
            raise ValueError("Webhook payload must be a mapping.")

        self._ensure_no_webhook_credentials(payload, "payload")
        canonical_payload = json.dumps(
            dict(payload),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        payload_sha256 = hashlib.sha256(
            canonical_payload.encode("utf-8")
        ).hexdigest()
        return canonical_payload, payload_sha256

    def _prepare_webhook_result(
        self,
        result: Mapping[str, Any],
        *,
        status: str,
    ) -> str:
        if status not in self._WEBHOOK_FINAL_STATUSES:
            raise ValueError(
                f"Invalid webhook final status {status!r}; expected one of "
                f"{sorted(self._WEBHOOK_FINAL_STATUSES)}."
            )
        if not isinstance(result, Mapping):
            raise ValueError("Webhook result must be a mapping.")

        try:
            _ensure_no_forbidden_keys(result, "webhook_result")
        except MoldValidationError as exc:
            raise ValueError(str(exc)) from exc
        self._ensure_no_webhook_credentials(result, "webhook_result")

        return json.dumps(
            dict(result),
            sort_keys=True,
            allow_nan=False,
        )

    def record_webhook_event(
        self,
        webhook_id: str,
        *,
        event_type: str,
        payload: Mapping[str, Any],
        result: Mapping[str, Any],
        order_id: str | None = None,
        received_at_virtual: str | None = None,
        status: str = "recorded",
    ) -> tuple[str, dict[str, Any]]:
        """Atomically record a webhook event and its result in one transaction."""

        canonical_payload, payload_sha256 = self._prepare_webhook_payload(
            webhook_id,
            event_type=event_type,
            payload=payload,
            order_id=order_id,
            received_at_virtual=received_at_virtual,
        )
        serialized_result = self._prepare_webhook_result(result, status=status)

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT
                    seq,
                    webhook_id,
                    order_id,
                    event_type,
                    payload_sha256,
                    status,
                    payload_json,
                    result_json,
                    received_at_virtual
                FROM webhook_events
                WHERE webhook_id = ?
                """,
                (webhook_id,),
            ).fetchone()

            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO webhook_events (
                        webhook_id,
                        order_id,
                        event_type,
                        payload_sha256,
                        status,
                        payload_json,
                        result_json,
                        received_at_virtual
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        webhook_id,
                        order_id,
                        event_type,
                        payload_sha256,
                        status,
                        canonical_payload,
                        serialized_result,
                        received_at_virtual,
                    ),
                )
                seq = int(cursor.lastrowid)
                return (
                    "created",
                    {
                        "seq": seq,
                        "webhook_id": webhook_id,
                        "order_id": order_id,
                        "event_type": event_type,
                        "payload_sha256": payload_sha256,
                        "status": status,
                        "payload": json.loads(canonical_payload),
                        "result": json.loads(serialized_result),
                        "received_at_virtual": received_at_virtual,
                    },
                )

            existing = self._row_to_webhook_record(row)
            if (
                row[3] == event_type
                and row[4] == payload_sha256
                and row[6] == canonical_payload
                and row[2] == order_id
            ):
                return "existing", existing

            return "conflict", existing

    def claim_webhook_event(
        self,
        webhook_id: str,
        *,
        event_type: str,
        payload: Mapping[str, Any],
        order_id: str | None = None,
        received_at_virtual: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically claim webhook_id as in_flight or return existing/conflict."""

        canonical_payload, payload_sha256 = self._prepare_webhook_payload(
            webhook_id,
            event_type=event_type,
            payload=payload,
            order_id=order_id,
            received_at_virtual=received_at_virtual,
        )

        with self._connect(immediate=True) as connection:
            row = connection.execute(
                """
                SELECT
                    seq,
                    webhook_id,
                    order_id,
                    event_type,
                    payload_sha256,
                    status,
                    payload_json,
                    result_json,
                    received_at_virtual
                FROM webhook_events
                WHERE webhook_id = ?
                """,
                (webhook_id,),
            ).fetchone()

            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO webhook_events (
                        webhook_id,
                        order_id,
                        event_type,
                        payload_sha256,
                        status,
                        payload_json,
                        result_json,
                        received_at_virtual
                    )
                    VALUES (?, ?, ?, ?, 'in_flight', ?, NULL, ?)
                    """,
                    (
                        webhook_id,
                        order_id,
                        event_type,
                        payload_sha256,
                        canonical_payload,
                        received_at_virtual,
                    ),
                )
                seq = int(cursor.lastrowid)
                return (
                    "created",
                    {
                        "seq": seq,
                        "webhook_id": webhook_id,
                        "order_id": order_id,
                        "event_type": event_type,
                        "payload_sha256": payload_sha256,
                        "status": "in_flight",
                        "payload": json.loads(canonical_payload),
                        "result": None,
                        "received_at_virtual": received_at_virtual,
                    },
                )

            existing = self._row_to_webhook_record(row)
            if (
                row[3] == event_type
                and row[4] == payload_sha256
                and row[6] == canonical_payload
                and row[2] == order_id
            ):
                return "existing", existing

            return "conflict", existing

    def finalize_webhook_event(
        self,
        webhook_id: str,
        result: Mapping[str, Any],
        *,
        status: str = "recorded",
    ) -> dict[str, Any]:
        """Finalize an existing in_flight webhook event with its stored result."""

        self._validate_non_empty_id(webhook_id, "webhook_id")
        serialized_result = self._prepare_webhook_result(result, status=status)

        with self._connect(immediate=True) as connection:
            existing_row = connection.execute(
                """
                SELECT status
                FROM webhook_events
                WHERE webhook_id = ?
                """,
                (webhook_id,),
            ).fetchone()

            if existing_row is None:
                raise KeyError(webhook_id)

            if existing_row[0] != "in_flight":
                raise ValueError(
                    f"Webhook event {webhook_id!r} is not in_flight "
                    f"(current status: {existing_row[0]!r})."
                )

            connection.execute(
                """
                UPDATE webhook_events
                SET status = ?, result_json = ?
                WHERE webhook_id = ?
                """,
                (status, serialized_result, webhook_id),
            )
            updated_row = connection.execute(
                """
                SELECT
                    seq,
                    webhook_id,
                    order_id,
                    event_type,
                    payload_sha256,
                    status,
                    payload_json,
                    result_json,
                    received_at_virtual
                FROM webhook_events
                WHERE webhook_id = ?
                """,
                (webhook_id,),
            ).fetchone()

        return self._row_to_webhook_record(updated_row)

    @staticmethod
    def _row_to_catalog_record(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "order_id": row[0],
            "product_id": row[1],
            "role": row[2],
            "captured_at_virtual": row[3],
            "tools": json.loads(row[4]),
        }

    def save_discovered_tool_catalog(
        self,
        order_id: str,
        tools: Sequence[Mapping[str, Any]],
        *,
        product_id: str | None = None,
        role: str = "app",
        captured_at_virtual: str | None = None,
    ) -> dict[str, Any]:
        """Persist a secret-free discovered MCP tool catalog for an order."""

        self._validate_non_empty_id(order_id, "order_id")
        if role not in {"app", "factory"}:
            raise ValueError(f"Unsupported catalog role {role!r}.")
        if captured_at_virtual is not None:
            self._validate_non_empty_id(
                captured_at_virtual,
                "captured_at_virtual",
            )
        if not isinstance(tools, Sequence) or isinstance(
            tools, (str, bytes, bytearray)
        ):
            raise ValueError("tools must be a sequence of tool descriptor mappings.")

        cleaned_tools: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for idx, raw_tool in enumerate(tools):
            if not isinstance(raw_tool, Mapping):
                raise ValueError(f"tools[{idx}] must be a mapping.")
            try:
                _ensure_no_forbidden_keys(raw_tool, f"tools[{idx}]")
                serialized_tool = json.dumps(
                    dict(raw_tool),
                    allow_nan=False,
                    ensure_ascii=False,
                )
            except (MoldValidationError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"tools[{idx}] failed safety/JSON validation: {exc}"
                ) from exc
            if "\x00" in serialized_tool:
                raise ValueError(f"tools[{idx}] must not contain NUL bytes.")
            self._ensure_no_webhook_credentials(
                json.loads(serialized_tool),
                f"tools[{idx}]",
            )
            entry = json.loads(serialized_tool)
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"tools[{idx}].name must be a non-empty string.")
            if name in seen_names:
                raise ValueError(f"Duplicate tool {name!r} in catalog.")
            seen_names.add(name)
            entry["trusted"] = False
            cleaned_tools.append(entry)

        tools_json = json.dumps(
            cleaned_tools,
            allow_nan=False,
            ensure_ascii=False,
        )

        with self._connect(immediate=True) as connection:
            order_row = connection.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order_row is None:
                raise ValueError(f"Order {order_id!r} not found.")
            order_data = json.loads(order_row[0])
            resolved_product_id = (
                product_id
                if product_id is not None
                else order_data.get("product_id")
            )
            self._validate_non_empty_id(resolved_product_id, "product_id")

            connection.execute(
                """
                INSERT INTO discovered_role_tool_catalogs (
                    order_id,
                    role,
                    product_id,
                    captured_at_virtual,
                    tools_json
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(order_id, role) DO UPDATE SET
                    product_id = excluded.product_id,
                    captured_at_virtual = excluded.captured_at_virtual,
                    tools_json = excluded.tools_json
                """,
                (
                    order_id,
                    role,
                    resolved_product_id,
                    captured_at_virtual,
                    tools_json,
                ),
            )
            if role == "app":
                connection.execute(
                    """
                    INSERT INTO discovered_tool_catalogs (
                        order_id,
                        product_id,
                        role,
                        captured_at_virtual,
                        tools_json
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(order_id) DO UPDATE SET
                        product_id = excluded.product_id,
                        role = excluded.role,
                        captured_at_virtual = excluded.captured_at_virtual,
                        tools_json = excluded.tools_json
                    """,
                    (
                        order_id,
                        resolved_product_id,
                        role,
                        captured_at_virtual,
                        tools_json,
                    ),
                )

        return {
            "order_id": order_id,
            "product_id": resolved_product_id,
            "role": role,
            "captured_at_virtual": captured_at_virtual,
            "tools": json.loads(tools_json),
        }

    def get_discovered_tool_catalog(
        self,
        order_id: str,
        *,
        role: str = "app",
    ) -> dict[str, Any] | None:
        """Return the persisted discovered MCP tool catalog for `(order_id, role)`."""

        self._validate_non_empty_id(order_id, "order_id")
        if role not in {"app", "factory"}:
            raise ValueError(f"Unsupported catalog role {role!r}.")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    order_id,
                    product_id,
                    role,
                    captured_at_virtual,
                    tools_json
                FROM discovered_role_tool_catalogs
                WHERE order_id = ? AND role = ?
                """,
                (order_id, role),
            ).fetchone()
            if row is None and role == "app":
                row = connection.execute(
                    """
                    SELECT
                        order_id,
                        product_id,
                        role,
                        captured_at_virtual,
                        tools_json
                    FROM discovered_tool_catalogs
                    WHERE order_id = ? AND role = ?
                    """,
                    (order_id, role),
                ).fetchone()
        if row is None:
            return None
        return self._row_to_catalog_record(row)

    def get_discovered_tool_catalog_by_product(
        self,
        product_id: str,
        *,
        role: str = "app",
    ) -> dict[str, Any] | None:
        """Return the most recently persisted discovered MCP catalog for `(product_id, role)`."""

        self._validate_non_empty_id(product_id, "product_id")
        if role not in {"app", "factory"}:
            raise ValueError(f"Unsupported catalog role {role!r}.")
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    order_id,
                    product_id,
                    role,
                    captured_at_virtual,
                    tools_json
                FROM discovered_role_tool_catalogs
                WHERE product_id = ? AND role = ?
                ORDER BY rowid DESC
                LIMIT 1
                """,
                (product_id, role),
            ).fetchone()
            if row is None and role == "app":
                row = connection.execute(
                    """
                    SELECT
                        order_id,
                        product_id,
                        role,
                        captured_at_virtual,
                        tools_json
                    FROM discovered_tool_catalogs
                    WHERE product_id = ? AND role = ?
                    ORDER BY rowid DESC
                    LIMIT 1
                    """,
                    (product_id, role),
                ).fetchone()
        if row is None:
            return None
        return self._row_to_catalog_record(row)

    def clear(self) -> None:
        with self._connect(immediate=True) as connection:
            connection.execute("DELETE FROM orders")
            connection.execute("DELETE FROM products")
            connection.execute("DELETE FROM deliveries")
            connection.execute("DELETE FROM product_molds")
            connection.execute("DELETE FROM build_ledger")
            connection.execute("DELETE FROM product_repos")
            connection.execute("DELETE FROM discovery_usage")
            connection.execute("DELETE FROM releases")
            connection.execute("DELETE FROM webhook_events")
            connection.execute("DELETE FROM discovered_tool_catalogs")
            connection.execute("DELETE FROM discovered_role_tool_catalogs")

    def __len__(self) -> int:
        with self._connect() as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM orders"
            ).fetchone()

        return result[0]


_default_store_lock = threading.Lock()
_default_store: OrderStore | None = None


def _resolve_default_store_path(
    env: Mapping[str, str] | None = None,
    *,
    db_path: Path | str | None = None,
) -> Path:
    if db_path is not None:
        return Path(db_path)
    if env is not None:
        return resolve_database_path(env)
    if ENV_DATABASE_PATH in os.environ and os.environ[ENV_DATABASE_PATH] != "":
        return resolve_database_path()
    return Path(DATABASE_PATH)


def configure_default_order_store(
    *,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = False,
    db_path: Path | str | None = None,
) -> OrderStore:
    """Initialize or rebind the shared runtime OrderStore after optional .env load."""

    global _default_store

    if env is None and load_dotenv_file:
        load_runtime_dotenv()

    target_path = _resolve_default_store_path(env, db_path=db_path)

    with _default_store_lock:
        if _default_store is None or _default_store.db_path != target_path:
            _default_store = OrderStore(target_path)
        return _default_store


def get_default_order_store() -> OrderStore:
    """Return the shared runtime OrderStore singleton, creating it lazily on demand."""

    global _default_store

    with _default_store_lock:
        if _default_store is None:
            _default_store = OrderStore(_resolve_default_store_path())
        return _default_store


def reset_default_order_store() -> None:
    """Clear the cached shared runtime OrderStore instance (for tests)."""

    global _default_store

    with _default_store_lock:
        _default_store = None


class _DefaultOrderStoreProxy:
    """Lazy proxy preserving module-level `orders` identity until first use."""

    def __getattr__(self, name: str) -> Any:
        return getattr(get_default_order_store(), name)

    def __getitem__(self, key: str) -> dict[str, Any]:
        return get_default_order_store()[key]

    def __setitem__(self, key: str, value: dict[str, Any]) -> None:
        get_default_order_store()[key] = value

    def __contains__(self, key: object) -> bool:
        return key in get_default_order_store()

    def __len__(self) -> int:
        return len(get_default_order_store())

    def __repr__(self) -> str:
        with _default_store_lock:
            initialized = _default_store is not None
            path = (
                str(_default_store.db_path)
                if _default_store is not None
                else "uninitialized"
            )
        return f"<DefaultOrderStoreProxy initialized={initialized} db_path={path!r}>"


orders: Any = _DefaultOrderStoreProxy()
