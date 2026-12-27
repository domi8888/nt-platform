"""Generic SQLite WAL persistence store for nt-platform strategies.

Stores key-value strategy state snapshots, idempotent fill records, and
append-only lifecycle events. Zero NautilusTrader dependency.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from nt_platform.runtime.state import utc_now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    price TEXT NOT NULL,
    qty TEXT NOT NULL,
    fee TEXT NOT NULL,
    lot_id TEXT,
    meta_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_fills_strategy ON fills(strategy_id);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_strategy ON events(strategy_id);
"""


class SQLiteStore:
    """SQLite WAL store supporting concurrent read-only observers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def save_state(self, key: str, obj: Any, ts: str | None = None) -> None:
        now = ts or utc_now_iso()
        value_json = json.dumps(obj, default=str, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO kv_state (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (key, value_json, now),
        )
        self._conn.commit()

    def load_state(self, key: str) -> Any | None:
        row = self._conn.execute(
            "SELECT value_json FROM kv_state WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def record_fill(
        self,
        *,
        fill_id: str,
        ts: str,
        strategy_id: str,
        symbol: str,
        side: str,
        price: str,
        qty: str,
        fee: str = "0",
        lot_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> bool:
        """Insert fill idempotently. Returns False if fill_id already existed."""
        meta_json = json.dumps(meta or {}, default=str, ensure_ascii=False)
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO fills
                (fill_id, ts, strategy_id, symbol, side, price, qty, fee, lot_id, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (fill_id, ts, strategy_id, symbol, side, price, qty, fee, lot_id, meta_json),
        )
        self._conn.commit()
        return cur.rowcount == 1

    def load_fill_ids(self, strategy_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT fill_id FROM fills WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchall()
        return {row[0] for row in rows}

    def append_event(
        self,
        *,
        strategy_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        ts: str | None = None,
    ) -> None:
        now = ts or utc_now_iso()
        payload_json = json.dumps(payload or {}, default=str, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO events (ts, strategy_id, event_type, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (now, strategy_id, event_type, payload_json),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
