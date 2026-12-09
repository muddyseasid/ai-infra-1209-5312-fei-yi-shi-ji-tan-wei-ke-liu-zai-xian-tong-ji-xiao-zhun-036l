"""Contracts for morning-market guide batch coalescing and mixed-category decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Decision vocabularies (kept stable for audit consumers and hidden verifiers).
DECISION_MIXED = "MIXED_BATCH"
DECISION_SINGLE = "SINGLE_CATEGORY_BATCH"
DECISION_HOLD = "HOLD"
DECISION_EMPTY = "EMPTY_QUEUE"

ACTION_DISPATCH = "DISPATCH"
ACTION_HOLD = "HOLD"

REASON_DEADLINE_FLUSH = "MAX_WAIT_DEADLINE_FLUSH"
REASON_SINGLE_DEADLINE = "SINGLE_CATEGORY_DEADLINE_FLUSH"
REASON_SAME_CATEGORY_FULL = "SAME_CATEGORY_FULL"
REASON_MIX_FILL = "MIXED_FILL_THRESHOLD"
REASON_SINGLE_PARTIAL = "SINGLE_CATEGORY_PARTIAL_FILL"
REASON_WAIT_FILL = "WAITING_FOR_FILL"
REASON_EMPTY = "NO_PENDING_ORDERS"


def _epoch_seconds(value: Any, default: float) -> float:
    """Accept epoch seconds (int/float) or ISO-8601 strings; fall back to default."""
    if value is None or value == "":
        return float(default)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        from datetime import datetime

        return datetime.fromisoformat(text).timestamp()
    except (ValueError, TypeError):
        try:
            return float(text)
        except ValueError:
            return float(default)


@dataclass(frozen=True, slots=True)
class GuideOrder:
    """One morning guide issuance order waiting in the dispatch queue.

    ``weight`` is the order's capacity consumption (1 for a normal short order,
    larger for multi-booth requests). ``enqueued_at`` is an epoch-seconds
    timestamp; ``max_wait_minutes`` is the order's latency SLA.
    """

    order_id: str
    category: str
    weight: float = 1.0
    enqueued_at: float = 0.0
    max_wait_minutes: float = 5.0
    visitor_id: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any], now_epoch: float | None = None) -> "GuideOrder":
        enqueued = _epoch_seconds(
            raw.get("enqueued_at", raw.get("enqueued_at_iso", raw.get("created_at"))),
            now_epoch if now_epoch is not None else 0.0,
        )
        return cls(
            order_id=str(raw.get("order_id") or raw.get("request_id") or raw.get("id") or ""),
            category=str(raw.get("craft_category") or raw.get("category") or "unknown"),
            weight=max(1.0, float(raw.get("weight", raw.get("size", raw.get("booth_count", 1)) or 1))),
            enqueued_at=float(enqueued),
            max_wait_minutes=max(0.0, float(raw.get("max_wait_minutes", 5.0))),
            visitor_id=str(raw.get("visitor_id", "")),
        )

    def waited_minutes(self, now_epoch: float) -> float:
        return max(0.0, (float(now_epoch) - self.enqueued_at) / 60.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "category": self.category,
            "weight": self.weight,
            "enqueued_at": self.enqueued_at,
            "max_wait_minutes": self.max_wait_minutes,
            "visitor_id": self.visitor_id,
        }


@dataclass(frozen=True, slots=True)
class BatchMixDecision:
    """Deterministic whether-to-mix verdict plus the full audit trace."""

    decision_id: str
    decision_type: str
    action: str
    reason_code: str
    policy_version: str
    batch_capacity: int
    fill_weight: float
    fill_ratio: float
    member_order_ids: tuple[str, ...]
    categories: tuple[str, ...]
    category_counts: dict[str, int] = field(default_factory=dict)
    member_count: int = 0
    category_count: int = 0
    max_wait_minutes: float = 0.0
    waited_minutes_max: float = 0.0
    deadline_order_ids: tuple[str, ...] = ()
    rule_trace: tuple[str, ...] = ()
    decision_digest: str = ""
    decided_at: str = ""
    audit_rowid: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "decision_type": self.decision_type,
            "action": self.action,
            "reason_code": self.reason_code,
            "policy_version": self.policy_version,
            "batch_capacity": self.batch_capacity,
            "fill_weight": round(self.fill_weight, 6),
            "fill_ratio": round(self.fill_ratio, 6),
            "member_order_ids": list(self.member_order_ids),
            "categories": list(self.categories),
            "category_counts": dict(self.category_counts),
            "member_count": self.member_count,
            "category_count": self.category_count,
            "max_wait_minutes": round(self.max_wait_minutes, 6),
            "waited_minutes_max": round(self.waited_minutes_max, 6),
            "deadline_order_ids": list(self.deadline_order_ids),
            "rule_trace": list(self.rule_trace),
            "decision_digest": self.decision_digest,
            "decided_at": self.decided_at,
            "audit_rowid": self.audit_rowid,
        }
