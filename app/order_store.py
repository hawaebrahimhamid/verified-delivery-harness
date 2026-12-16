
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


DATABASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "orders.sqlite3"
)


class OrderStore:
    """A small SQLite-backed store with a dictionary-like interface."""

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)

        try:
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

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM orders")

    def __len__(self) -> int:
        with self._connect() as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM orders"
            ).fetchone()

        return result[0]


orders = OrderStore()
