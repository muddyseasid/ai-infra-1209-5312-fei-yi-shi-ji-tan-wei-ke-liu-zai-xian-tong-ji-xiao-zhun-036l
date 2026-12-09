"""SQLite WAL state store for craft fair quota editions, exposures, and rank journals."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class QuotaVersionConflict(RuntimeError):
    """Raised when optimistic lock version on a quota edition mismatches WAL state."""

    def __init__(self, edition_id: str, expected_version: int, actual_version: int) -> None:
        self.edition_id = edition_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_QUOTA_VERSION: edition={edition_id} expected={expected_version} actual={actual_version}"
        )


def json_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 digest for any JSON-serializable payload."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_fair_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Load craft fair ranking policy configuration with deterministic defaults."""
    target = Path(path) if path else Path(
        os.environ.get("CRAFT_FAIR_POLICY_PATH", Path(__file__).resolve().parents[3] / "configs" / "fair_policy.json")
    )
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))
    return {
        "policy_version": "2026.12.fair-v1",
        "calibration": {
            "default_temperature": 1.25,
            "temp_grid": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
            "ood_energy_cutoff": -1.2,
            "min_confidence": 0.18,
        },
        "closing_urgency": {
            "midpoint_min": 45.0,
            "steepness": 0.10,
            "max_uplift": 0.35,
            "min_browse_buffer_min": 10.0,
        },
        "fatigue": {
            "decay_rate": 0.28,
            "ips_floor": 0.08,
            "max_ips_boost": 2.4,
        },
        "spacing": {
            "sliding_window": 3,
            "max_per_craft_in_window": 1,
            "default_top_k": 8,
            "category_penalty": 0.45,
            "visit_weight": 0.50,
            "urgency_weight": 0.30,
            "debias_weight": 0.20,
        },
        "pipeline": {
            "invariance_full_check_limit": 64,
            "bench_booth_count": 4096,
            "bench_budget_mib": 8.0,
            "bench_chunk_size": 512,
        },
        "batch_dispatch": {
            "policy_version": "2026.12.batch-mix-v1",
            "batch_capacity": 8,
            "min_mix_fill_ratio": 0.75,
            "same_category_target": 8,
            "max_wait_minutes": 5.0,
            "mix_required_categories": 2,
            "deadline_flush": True,
        },
    }


_DDL_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS fair_quota_editions (
        edition_id TEXT PRIMARY KEY,
        fair_date TEXT NOT NULL,
        status TEXT NOT NULL,
        version INTEGER NOT NULL,
        total_slots INTEGER NOT NULL,
        sliding_window INTEGER NOT NULL,
        max_per_craft_in_window INTEGER NOT NULL,
        weights_json TEXT NOT NULL,
        allocated_slots_json TEXT NOT NULL,
        edition_digest TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_fair_quota_status
        ON fair_quota_editions (fair_date, status);
    """,
    """
    CREATE TABLE IF NOT EXISTS booth_exposures (
        visitor_id TEXT NOT NULL,
        booth_id TEXT NOT NULL,
        display_rank INTEGER NOT NULL,
        exposure_count INTEGER NOT NULL,
        clicked INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (visitor_id, booth_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS rank_journal (
        journal_id TEXT PRIMARY KEY,
        visitor_id TEXT NOT NULL,
        edition_id TEXT NOT NULL,
        edition_digest TEXT NOT NULL,
        quota_conserved INTEGER NOT NULL,
        window_valid INTEGER NOT NULL,
        batch_invariant INTEGER NOT NULL,
        metrics_json TEXT NOT NULL,
        itinerary_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS batch_dispatch_audit (
        audit_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        decision_id TEXT NOT NULL,
        decision_type TEXT NOT NULL,
        action TEXT NOT NULL,
        reason_code TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        batch_capacity INTEGER NOT NULL,
        fill_ratio REAL NOT NULL,
        member_order_ids_json TEXT NOT NULL,
        categories_json TEXT NOT NULL,
        member_count INTEGER NOT NULL,
        category_count INTEGER NOT NULL,
        max_wait_minutes REAL NOT NULL,
        waited_minutes_max REAL NOT NULL,
        decision_digest TEXT NOT NULL,
        decision_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_batch_dispatch_created
        ON batch_dispatch_audit (created_at);
    """,
)

# Columns added to rank_journal after the initial snapshot; applied idempotently
# so databases created by older revisions still carry acceptance-time provenance.
_JOURNAL_EXTRA_COLUMNS = (
    ("edition_version", "INTEGER NOT NULL DEFAULT 0"),
    ("accepted_at", "TEXT NOT NULL DEFAULT ''"),
    ("batch_mode", "TEXT NOT NULL DEFAULT 'single'"),
    ("dispatch_decision_id", "TEXT NOT NULL DEFAULT ''"),
)


class FairStateStore:
    """Thread-safe SQLite WAL repository managing fair schedules, exposures, and journals."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._closed = False
        with self.transaction() as conn:
            for ddl in _DDL_STATEMENTS:
                conn.execute(ddl)
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Add acceptance-provenance columns to legacy rank_journal tables."""
        existing = {str(row["name"]) for row in conn.execute("PRAGMA table_info(rank_journal)").fetchall()}
        for column, declaration in _JOURNAL_EXTRA_COLUMNS:
            if column not in existing:
                conn.execute(f"ALTER TABLE rank_journal ADD COLUMN {column} {declaration}")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("FairStateStore is closed")
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    @contextmanager
    def readonly(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("FairStateStore is closed")
            yield self._conn

    def diagnostics(self) -> dict[str, Any]:
        with self.readonly() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()
            q_cnt = conn.execute("SELECT COUNT(*) AS c FROM fair_quota_editions;").fetchone()
            j_cnt = conn.execute("SELECT COUNT(*) AS c FROM rank_journal;").fetchone()
        return {
            "db_path": str(self.db_path),
            "journal_mode": mode[0] if mode else "unknown",
            "quota_editions": int(q_cnt["c"]) if q_cnt else 0,
            "journal_entries": int(j_cnt["c"]) if j_cnt else 0,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
