"""SQLite WAL persistence layer with immediate locking and unwritable path fallback."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_config_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StorageStatus:
    requested_path: str
    effective_path: str
    fallback_active: bool
    fallback_reason: str
    journal_mode: str


class CourseWalDatabase:
    """Thread-safe SQLite WAL connection manager with explicit write-fallback handling."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS regatta_policy_snapshots (
        version_no INTEGER PRIMARY KEY,
        policy_name TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        policy_json TEXT NOT NULL,
        published_by TEXT NOT NULL,
        published_at_utc TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE IF NOT EXISTS regatta_policy_active (
        singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
        active_version INTEGER NOT NULL,
        config_hash TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS policy_invalidation_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        from_version INTEGER NOT NULL,
        to_version INTEGER NOT NULL,
        old_hash TEXT NOT NULL,
        new_hash TEXT NOT NULL,
        targets_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lane_rank_ledger (
        seq_no INTEGER PRIMARY KEY,
        entry_id TEXT NOT NULL UNIQUE,
        prev_hash TEXT NOT NULL,
        entry_hash TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        query_id TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS training_batch_registry (
        batch_id TEXT PRIMARY KEY,
        batch_fingerprint TEXT NOT NULL,
        baseline_version TEXT NOT NULL,
        method TEXT NOT NULL,
        report_json TEXT NOT NULL,
        score_sheet_json TEXT,
        raw_received_count INTEGER NOT NULL DEFAULT 0,
        unique_count INTEGER NOT NULL DEFAULT 0,
        admitted_count INTEGER NOT NULL DEFAULT 0,
        excluded_count INTEGER NOT NULL DEFAULT 0,
        upload_count INTEGER NOT NULL DEFAULT 1,
        first_seen_at_utc TEXT NOT NULL,
        last_seen_at_utc TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS training_observation_dedup (
        content_hash TEXT PRIMARY KEY,
        observation_key TEXT NOT NULL,
        lane_id TEXT NOT NULL,
        first_batch_id TEXT NOT NULL,
        first_seen_at_utc TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS training_batch_upload_log (
        upload_id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT NOT NULL,
        batch_fingerprint TEXT NOT NULL,
        baseline_version TEXT NOT NULL,
        received_rows INTEGER NOT NULL,
        new_observations INTEGER NOT NULL,
        duplicate_observations INTEGER NOT NULL,
        replayed INTEGER NOT NULL,
        uploaded_at_utc TEXT NOT NULL
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.requested_path = str(db_path)
        self._lock = threading.RLock()
        self._fallback_active = False
        self._fallback_reason = ""
        self._effective_path = self.requested_path
        self._conn = self._open_connection(self.requested_path)
        self._journal_mode = self._configure_pragmas(self._conn)
        self._init_schema(self._conn)

    def _open_connection(self, target_path: str) -> sqlite3.Connection:
        if target_path == ":memory:":
            return sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        path_obj = Path(target_path)
        try:
            parent = path_obj.parent
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Parent path is a regular file: {parent}")
            parent.mkdir(parents=True, exist_ok=True)
            if path_obj.exists() and path_obj.is_dir():
                raise IsADirectoryError(f"Database target is a directory: {path_obj}")
            probe_conn = sqlite3.connect(
                str(path_obj),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
            )
            probe_conn.execute("PRAGMA schema_version;")
            return probe_conn
        except (OSError, sqlite3.Error) as exc:
            self._fallback_active = True
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            self._effective_path = ":memory:"
            return sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)

    def _configure_pragmas(self, conn: sqlite3.Connection) -> str:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            row = conn.execute("PRAGMA journal_mode = WAL;").fetchone()
            return str(row[0]) if row else "memory"
        except sqlite3.Error:
            return "memory"

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with self._lock:
            conn.executescript(self.SCHEMA_SQL)

    @property
    def status(self) -> StorageStatus:
        return StorageStatus(
            requested_path=self.requested_path,
            effective_path=self._effective_path,
            fallback_active=self._fallback_active,
            fallback_reason=self._fallback_reason,
            journal_mode=self._journal_mode,
        )

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite BEGIN IMMEDIATE write lock and commit or roll back atomically."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            else:
                self._conn.execute("COMMIT;")

    @contextmanager
    def read_session(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    def reopen_clone(self) -> "CourseWalDatabase":
        """Open a second connection to the same disk file for concurrency conflict tests."""
        if self._effective_path == ":memory:":
            raise RuntimeError("Cannot open secondary connection to :memory: fallback database")
        return CourseWalDatabase(self._effective_path)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
