"""Hamilton largest-remainder allocator and CAS WAL quota edition ledger."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone

from ..core.fair_state_store import FairStateStore, QuotaVersionConflict, json_sha256
from .contracts import FairQuotaEdition, HamiltonAllocationResult

ALLOWED_QUOTA_STATUSES = {"DRAFT", "STAGED", "ACTIVE", "ARCHIVED"}


def hamilton_apportion(weights: dict[str, float], total_slots: int) -> HamiltonAllocationResult:
    """Allocate integer slots conserving sum(slots) == total_slots."""
    target = max(0, int(total_slots))
    if not weights or target == 0:
        zeros = {str(k): 0 for k in weights}
        return HamiltonAllocationResult(
            total_slots=target,
            allocated_slots=zeros,
            remainders={str(k): 0.0 for k in weights},
            conserved=(sum(zeros.values()) == target) if weights else (target == 0),
        )

    cleaned = {str(k): max(0.0, float(v)) for k, v in weights.items()}
    weight_sum = math.fsum(cleaned.values())
    if weight_sum <= 1e-12:
        uniform = {k: 1.0 for k in cleaned}
        weight_sum = float(len(cleaned))
        cleaned = uniform

    exact_quotas = {k: (target * w) / weight_sum for k, w in cleaned.items()}
    floors = {k: int(math.floor(q)) for k, q in exact_quotas.items()}
    remainders = {k: round(exact_quotas[k] - floors[k], 12) for k in cleaned}
    leftover = target - sum(floors.values())

    ranked_keys = sorted(cleaned.keys(), key=lambda k: (-remainders[k], k))
    allocated = dict(floors)
    for idx in range(leftover):
        chosen = ranked_keys[idx % len(ranked_keys)]
        allocated[chosen] += 1

    return HamiltonAllocationResult(
        total_slots=target,
        allocated_slots=allocated,
        remainders=remainders,
        conserved=(sum(allocated.values()) == target),
    )


class QuotaEditionRepository:
    """Manages versioned craft quota editions in SQLite WAL with CAS optimistic lock."""

    def __init__(self, store: FairStateStore) -> None:
        self.store = store

    def _decode_row(self, row: object) -> FairQuotaEdition:
        return FairQuotaEdition(
            edition_id=str(row["edition_id"]),  # type: ignore[index]
            fair_date=str(row["fair_date"]),  # type: ignore[index]
            status=str(row["status"]),  # type: ignore[index]
            version=int(row["version"]),  # type: ignore[index]
            total_slots=int(row["total_slots"]),  # type: ignore[index]
            sliding_window=int(row["sliding_window"]),  # type: ignore[index]
            max_per_craft_in_window=int(row["max_per_craft_in_window"]),  # type: ignore[index]
            category_weights={str(k): float(v) for k, v in json.loads(row["weights_json"]).items()},  # type: ignore[index]
            allocated_slots={str(k): int(v) for k, v in json.loads(row["allocated_slots_json"]).items()},  # type: ignore[index]
            edition_digest=str(row["edition_digest"]),  # type: ignore[index]
            updated_at=str(row["updated_at"]),  # type: ignore[index]
        )

    def upsert_edition(
        self,
        edition_id: str,
        fair_date: str,
        status: str,
        total_slots: int,
        sliding_window: int,
        max_per_craft_in_window: int,
        category_weights: dict[str, float],
        expected_version: int | None = None,
    ) -> FairQuotaEdition:
        if status not in ALLOWED_QUOTA_STATUSES:
            raise ValueError(f"Invalid quota status: {status}")
        alloc = hamilton_apportion(category_weights, total_slots)
        if not alloc.conserved:
            raise ValueError("Hamilton quota conservation failed")

        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        digest = json_sha256(
            {
                "edition_id": edition_id,
                "fair_date": fair_date,
                "total_slots": total_slots,
                "sliding_window": sliding_window,
                "max_per_craft_in_window": max_per_craft_in_window,
                "allocated_slots": alloc.allocated_slots,
            }
        )
        w_json = json.dumps(category_weights, sort_keys=True, ensure_ascii=False)
        s_json = json.dumps(alloc.allocated_slots, sort_keys=True, ensure_ascii=False)

        with self.store.transaction() as conn:
            existing = conn.execute(
                "SELECT version FROM fair_quota_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if existing is None:
                if expected_version not in (None, 0):
                    raise QuotaVersionConflict(edition_id, int(expected_version), 0)
                conn.execute(
                    """
                    INSERT INTO fair_quota_editions (
                        edition_id, fair_date, status, version, total_slots,
                        sliding_window, max_per_craft_in_window, weights_json,
                        allocated_slots_json, edition_digest, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edition_id,
                        fair_date,
                        status,
                        1,
                        total_slots,
                        max(1, sliding_window),
                        max(1, max_per_craft_in_window),
                        w_json,
                        s_json,
                        digest,
                        now_iso,
                    ),
                )
            else:
                cur_ver = int(existing["version"])
                if expected_version is not None and expected_version != cur_ver:
                    raise QuotaVersionConflict(edition_id, expected_version, cur_ver)
                res = conn.execute(
                    """
                    UPDATE fair_quota_editions
                       SET fair_date = ?,
                           status = ?,
                           version = version + 1,
                           total_slots = ?,
                           sliding_window = ?,
                           max_per_craft_in_window = ?,
                           weights_json = ?,
                           allocated_slots_json = ?,
                           edition_digest = ?,
                           updated_at = ?
                     WHERE edition_id = ? AND version = ?
                    """,
                    (
                        fair_date,
                        status,
                        total_slots,
                        max(1, sliding_window),
                        max(1, max_per_craft_in_window),
                        w_json,
                        s_json,
                        digest,
                        now_iso,
                        edition_id,
                        cur_ver,
                    ),
                )
                if res.rowcount != 1:
                    raise QuotaVersionConflict(edition_id, expected_version or cur_ver, cur_ver)

        stored = self.get_edition(edition_id)
        assert stored is not None
        return stored

    def promote_edition(self, edition_id: str, target_status: str, expected_version: int) -> FairQuotaEdition:
        """Promote quota edition with CAS expected_version verification."""
        if target_status not in ALLOWED_QUOTA_STATUSES:
            raise ValueError(f"Invalid target status: {target_status}")
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM fair_quota_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown quota edition: {edition_id}")
            cur_ver = int(row["version"])
            if expected_version != cur_ver:
                raise QuotaVersionConflict(edition_id, expected_version, cur_ver)
            if target_status == "ACTIVE":
                conn.execute(
                    """
                    UPDATE fair_quota_editions
                       SET status = 'ARCHIVED',
                           version = version + 1,
                           updated_at = ?
                     WHERE fair_date = ? AND edition_id != ? AND status = 'ACTIVE'
                    """,
                    (now_iso, str(row["fair_date"]), edition_id),
                )
            res = conn.execute(
                """
                UPDATE fair_quota_editions
                   SET status = ?,
                       version = version + 1,
                       updated_at = ?
                 WHERE edition_id = ? AND version = ?
                """,
                (target_status, now_iso, edition_id, expected_version),
            )
            if res.rowcount != 1:
                raise QuotaVersionConflict(edition_id, expected_version, cur_ver)

        updated = self.get_edition(edition_id)
        assert updated is not None
        return updated

    def get_edition(self, edition_id: str) -> FairQuotaEdition | None:
        with self.store.readonly() as conn:
            row = conn.execute(
                "SELECT * FROM fair_quota_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
        return self._decode_row(row) if row is not None else None

    def list_editions(self) -> list[FairQuotaEdition]:
        with self.store.readonly() as conn:
            rows = conn.execute("SELECT * FROM fair_quota_editions ORDER BY fair_date, edition_id").fetchall()
        return [self._decode_row(r) for r in rows]

    def resolve_active(self, fair_date: str | None = None) -> FairQuotaEdition | None:
        with self.store.readonly() as conn:
            if fair_date:
                row = conn.execute(
                    "SELECT * FROM fair_quota_editions WHERE fair_date = ? AND status = 'ACTIVE' ORDER BY version DESC LIMIT 1",
                    (fair_date,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM fair_quota_editions WHERE status = 'ACTIVE' ORDER BY version DESC LIMIT 1"
                ).fetchone()
        return self._decode_row(row) if row is not None else None
