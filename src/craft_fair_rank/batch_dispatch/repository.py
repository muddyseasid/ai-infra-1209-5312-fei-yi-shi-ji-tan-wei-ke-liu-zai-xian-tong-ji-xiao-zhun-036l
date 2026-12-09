"""WAL append-only repository for batch mixed-category dispatch decisions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from ..core.fair_state_store import FairStateStore
from .contracts import BatchMixDecision


class BatchDispatchAuditRepository:
    """Persists every batch-mix verdict (dispatch or hold) to the WAL store."""

    def __init__(self, store: FairStateStore) -> None:
        self.store = store

    def record(self, decision: BatchMixDecision) -> int:
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload = decision.to_dict()
        with self.store.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO batch_dispatch_audit (
                    decision_id, decision_type, action, reason_code, policy_version,
                    batch_capacity, fill_ratio, member_order_ids_json, categories_json,
                    member_count, category_count, max_wait_minutes, waited_minutes_max,
                    decision_digest, decision_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_id,
                    decision.decision_type,
                    decision.action,
                    decision.reason_code,
                    decision.policy_version,
                    int(decision.batch_capacity),
                    float(decision.fill_ratio),
                    json.dumps(list(decision.member_order_ids), sort_keys=True, ensure_ascii=False),
                    json.dumps(list(decision.categories), sort_keys=True, ensure_ascii=False),
                    int(decision.member_count),
                    int(decision.category_count),
                    float(decision.max_wait_minutes),
                    float(decision.waited_minutes_max),
                    decision.decision_digest,
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    def fetch_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.store.readonly() as conn:
            rows = conn.execute(
                """
                SELECT audit_rowid, decision_id, decision_type, action, reason_code,
                       policy_version, batch_capacity, fill_ratio,
                       member_order_ids_json, categories_json, member_count, category_count,
                       max_wait_minutes, waited_minutes_max, decision_digest,
                       decision_json, created_at
                  FROM batch_dispatch_audit
                 ORDER BY audit_rowid DESC
                 LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        entries: list[dict[str, Any]] = []
        for row in rows:
            entry = {
                "audit_rowid": int(row["audit_rowid"]),
                "decision_id": str(row["decision_id"]),
                "decision_type": str(row["decision_type"]),
                "action": str(row["action"]),
                "reason_code": str(row["reason_code"]),
                "policy_version": str(row["policy_version"]),
                "batch_capacity": int(row["batch_capacity"]),
                "fill_ratio": float(row["fill_ratio"]),
                "member_order_ids": json.loads(str(row["member_order_ids_json"])),
                "categories": json.loads(str(row["categories_json"])),
                "member_count": int(row["member_count"]),
                "category_count": int(row["category_count"]),
                "max_wait_minutes": float(row["max_wait_minutes"]),
                "waited_minutes_max": float(row["waited_minutes_max"]),
                "decision_digest": str(row["decision_digest"]),
                "decision": json.loads(str(row["decision_json"])),
                "created_at": str(row["created_at"]),
            }
            entries.append(entry)
        return entries
