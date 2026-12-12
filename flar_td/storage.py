"""Two kinds of store, deliberately unable to see each other.

``ParticipantStore`` is one organization's SQLite file: its incident records
and its local model state. Only that organization's participant process opens
it.

``CoordinatorStore`` is the coordinator's SQLite file: enrolled participants,
submitted updates, published models and the round log. It has no table or
column that could hold an incident, a narrative or an indicator, and a test
asserts that. Isolation is a property of the schema, not of good intentions.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flar_td.records import Record


def _now() -> str:
    return datetime.now(UTC).isoformat()


class _Sqlite:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL" if self.path != ":memory:" else "PRAGMA journal_mode=MEMORY")
        self._lock = threading.RLock()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)))

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# Participant side
# ---------------------------------------------------------------------------


class ParticipantStore(_Sqlite):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        with self.tx() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS incidents (
                       id TEXT PRIMARY KEY,
                       detected_at TEXT NOT NULL,
                       status TEXT NOT NULL,
                       record TEXT NOT NULL)"""
            )
            c.execute(
                """CREATE TABLE IF NOT EXISTS local_state (
                       key TEXT PRIMARY KEY,
                       value TEXT NOT NULL)"""
            )

    def load_records(self, records: Iterable[Record]) -> int:
        rows = [
            (r["id"], r["detected_at"], r["status"], json.dumps(r, sort_keys=True))
            for r in records
        ]
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO incidents (id, detected_at, status, record) VALUES (?,?,?,?)",
                rows,
            )
        return len(rows)

    def records(self) -> list[Record]:
        return [
            json.loads(row["record"])
            for row in self.query("SELECT record FROM incidents ORDER BY detected_at")
        ]

    def get_state(self) -> dict[str, Any]:
        return {row["key"]: json.loads(row["value"]) for row in self.query("SELECT key, value FROM local_state")}

    def set_state(self, **values: Any) -> None:
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO local_state (key, value) VALUES (?, ?)",
                [(k, json.dumps(v)) for k, v in values.items()],
            )


# ---------------------------------------------------------------------------
# Coordinator side
# ---------------------------------------------------------------------------

#: The coordinator's complete schema. Nothing here can hold record content.
COORDINATOR_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS participants (
           tenant_id TEXT PRIMARY KEY,
           sector TEXT NOT NULL,
           token_sha256 TEXT NOT NULL UNIQUE,
           enrolled_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS updates (
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           tenant_id TEXT NOT NULL,
           sector TEXT NOT NULL,
           round INTEGER NOT NULL,
           attempt INTEGER NOT NULL,
           delta TEXT NOT NULL,
           sample_count INTEGER NOT NULL,
           clip_norm REAL NOT NULL,
           noise_multiplier REAL NOT NULL,
           status TEXT NOT NULL DEFAULT 'pending',
           submitted_at TEXT NOT NULL,
           UNIQUE (tenant_id, sector, round, attempt))""",
    """CREATE TABLE IF NOT EXISTS models (
           sector TEXT NOT NULL,
           version INTEGER NOT NULL,
           weights TEXT NOT NULL,
           feature_names TEXT NOT NULL,
           contributor_count INTEGER NOT NULL,
           total_samples INTEGER NOT NULL,
           rejected_contributors INTEGER NOT NULL,
           metrics TEXT NOT NULL,
           benchmark_version TEXT,
           source TEXT NOT NULL,
           is_current INTEGER NOT NULL,
           published_at TEXT NOT NULL,
           PRIMARY KEY (sector, version))""",
    """CREATE TABLE IF NOT EXISTS rounds (
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           sector TEXT NOT NULL,
           round INTEGER NOT NULL,
           attempt INTEGER NOT NULL,
           outcome TEXT NOT NULL,
           reason TEXT NOT NULL,
           contributors INTEGER NOT NULL,
           rejected TEXT NOT NULL,
           metrics TEXT NOT NULL,
           at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS round_state (
           sector TEXT PRIMARY KEY,
           attempt INTEGER NOT NULL)""",
)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class CoordinatorStore(_Sqlite):
    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        with self.tx() as c:
            for ddl in COORDINATOR_SCHEMA:
                c.execute(ddl)

    # -- participants --------------------------------------------------------

    def enroll(self, tenant_id: str, sector: str, token: str | None = None) -> str:
        """Enroll a participant and return its bearer token (stored hashed)."""
        token = token or secrets.token_urlsafe(32)
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO participants (tenant_id, sector, token_sha256, enrolled_at) VALUES (?,?,?,?)",
                (tenant_id, sector, hash_token(token), _now()),
            )
        return token

    def participant_for_token(self, token: str) -> sqlite3.Row | None:
        rows = self.query(
            "SELECT tenant_id, sector FROM participants WHERE token_sha256 = ?",
            (hash_token(token),),
        )
        return rows[0] if rows else None

    def sectors(self) -> list[str]:
        return [r["sector"] for r in self.query("SELECT DISTINCT sector FROM participants ORDER BY sector")]

    # -- rounds --------------------------------------------------------------

    def latest_model(self, sector: str) -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM models WHERE sector = ? AND is_current = 1", (sector,)
        )
        return rows[0] if rows else None

    def model(self, sector: str, version: int) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM models WHERE sector = ? AND version = ?", (sector, version))
        return rows[0] if rows else None

    def models(self, sector: str) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM models WHERE sector = ? ORDER BY version", (sector,))

    def max_version(self, sector: str) -> int:
        rows = self.query("SELECT MAX(version) AS v FROM models WHERE sector = ?", (sector,))
        return int(rows[0]["v"] or 0)

    def attempt(self, sector: str) -> int:
        rows = self.query("SELECT attempt FROM round_state WHERE sector = ?", (sector,))
        return int(rows[0]["attempt"]) if rows else 1

    def set_attempt(self, c: sqlite3.Connection, sector: str, attempt: int) -> None:
        c.execute(
            "INSERT OR REPLACE INTO round_state (sector, attempt) VALUES (?, ?)", (sector, attempt)
        )

    def submit(self, *, tenant_id: str, sector: str, round_number: int, attempt: int,
               delta: list[float], sample_count: int, clip_norm: float,
               noise_multiplier: float) -> None:
        """Store one update. A redelivery of the same (tenant, round, attempt)
        replaces the earlier copy rather than counting twice."""
        with self.tx() as c:
            c.execute(
                """INSERT INTO updates (tenant_id, sector, round, attempt, delta, sample_count,
                                        clip_norm, noise_multiplier, status, submitted_at)
                   VALUES (?,?,?,?,?,?,?,?, 'pending', ?)
                   ON CONFLICT (tenant_id, sector, round, attempt) DO UPDATE SET
                       delta = excluded.delta, sample_count = excluded.sample_count,
                       submitted_at = excluded.submitted_at
                   WHERE updates.status = 'pending'""",
                (tenant_id, sector, round_number, attempt, json.dumps(delta), sample_count,
                 clip_norm, noise_multiplier, _now()),
            )

    def pending(self, sector: str, round_number: int, attempt: int) -> list[sqlite3.Row]:
        return self.query(
            """SELECT * FROM updates WHERE sector = ? AND round = ? AND attempt = ?
               AND status = 'pending' ORDER BY tenant_id""",
            (sector, round_number, attempt),
        )

    def log_round(self, c: sqlite3.Connection, *, sector: str, round_number: int, attempt: int,
                  outcome: str, reason: str, contributors: int, rejected: list[str],
                  metrics: dict[str, float]) -> None:
        c.execute(
            """INSERT INTO rounds (sector, round, attempt, outcome, reason, contributors,
                                   rejected, metrics, at) VALUES (?,?,?,?,?,?,?,?,?)""",
            (sector, round_number, attempt, outcome, reason, contributors,
             json.dumps(rejected), json.dumps(metrics), _now()),
        )

    def round_log(self, sector: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM rounds" + (" WHERE sector = ?" if sector else "") + " ORDER BY id"
        rows = self.query(sql, (sector,) if sector else ())
        return [
            {**dict(r), "rejected": json.loads(r["rejected"]), "metrics": json.loads(r["metrics"])}
            for r in rows
        ]
