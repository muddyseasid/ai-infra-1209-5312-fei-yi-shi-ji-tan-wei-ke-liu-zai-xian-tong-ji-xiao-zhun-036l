"""Deterministic mixed-batch coalescing policy.

Decision precedence (highest priority first), all rules are pure functions of
the queue snapshot and the current epoch:

1. ``MAX_WAIT_DEADLINE_FLUSH`` / ``SINGLE_CATEGORY_DEADLINE_FLUSH`` — an order
   has reached its wait SLA. Latency protection beats fill efficiency: the
   due orders are always included and the batch is flushed immediately, mixing
   categories when the due/FIFO set spans more than one craft.
2. ``SAME_CATEGORY_FULL`` — one craft category already reaches its pure-batch
   target; dispatch a single-category batch (no mixing needed).
3. ``MIXED_FILL_THRESHOLD`` — the FIFO head pack reaches the configured fill
   ratio and spans at least ``mix_required_categories`` crafts; coalesce into
   a mixed batch to keep issuance throughput high.
4. ``WAITING_FOR_FILL`` — otherwise hold; short orders are still bounded by the
   deadline rule, so a hold can never silently exceed an order's max wait.

Every verdict (including HOLD) is handed to the WAL audit repository by the
service layer, so the "why mixed / why not" trace is persisted per decision.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Sequence

from ..core.fair_state_store import json_sha256
from .contracts import (
    ACTION_DISPATCH,
    ACTION_HOLD,
    DECISION_HOLD,
    DECISION_MIXED,
    DECISION_SINGLE,
    REASON_MIX_FILL,
    REASON_SAME_CATEGORY_FULL,
    REASON_SINGLE_DEADLINE,
    REASON_SINGLE_PARTIAL,
    REASON_DEADLINE_FLUSH,
    REASON_WAIT_FILL,
    REASON_EMPTY,
    BatchMixDecision,
    GuideOrder,
)

_EPS = 1e-9


def _iso_from_epoch(now_epoch: float) -> str:
    return datetime.fromtimestamp(float(now_epoch), tz=timezone.utc).isoformat().replace("+00:00", "Z")


class BatchMixPolicy:
    """Configurable, fully deterministic batch mixing decision policy."""

    def __init__(
        self,
        batch_capacity: int = 8,
        min_mix_fill_ratio: float = 0.75,
        same_category_target: int = 8,
        max_wait_minutes: float = 5.0,
        mix_required_categories: int = 2,
        deadline_flush: bool = True,
        policy_version: str = "2026.12.batch-mix-v1",
    ) -> None:
        self.batch_capacity = max(1, int(batch_capacity))
        self.min_mix_fill_ratio = min(1.0, max(0.0, float(min_mix_fill_ratio)))
        self.same_category_target = max(1, int(same_category_target))
        self.max_wait_minutes = max(0.0, float(max_wait_minutes))
        self.mix_required_categories = max(1, int(mix_required_categories))
        self.deadline_flush = bool(deadline_flush)
        self.policy_version = str(policy_version)

    @classmethod
    def from_policy(cls, policy: dict[str, Any] | None) -> "BatchMixPolicy":
        cfg = (policy or {}).get("batch_dispatch", {}) or {}
        return cls(
            batch_capacity=int(cfg.get("batch_capacity", 8)),
            min_mix_fill_ratio=float(cfg.get("min_mix_fill_ratio", 0.75)),
            same_category_target=int(cfg.get("same_category_target", 8)),
            max_wait_minutes=float(cfg.get("max_wait_minutes", 5.0)),
            mix_required_categories=int(cfg.get("mix_required_categories", 2)),
            deadline_flush=bool(cfg.get("deadline_flush", True)),
            policy_version=str(cfg.get("policy_version", "2026.12.batch-mix-v1")),
        )

    @property
    def mix_fill_threshold(self) -> float:
        return self.batch_capacity * self.min_mix_fill_ratio

    def evaluate(
        self,
        orders: Sequence[GuideOrder | dict[str, Any]],
        now: float | None = None,
    ) -> BatchMixDecision:
        now_epoch = time.time() if now is None else float(now)
        queue = [o if isinstance(o, GuideOrder) else GuideOrder.from_dict(o, now_epoch=now_epoch) for o in orders]
        decided_at = _iso_from_epoch(now_epoch)

        if not queue:
            digest = json_sha256(
                {"policy_version": self.policy_version, "reason": REASON_EMPTY, "now": now_epoch}
            )
            return BatchMixDecision(
                decision_id=f"BD-{digest[:12].upper()}",
                decision_type=DECISION_HOLD,
                action=ACTION_HOLD,
                reason_code=REASON_EMPTY,
                policy_version=self.policy_version,
                batch_capacity=self.batch_capacity,
                fill_weight=0.0,
                fill_ratio=0.0,
                member_order_ids=(),
                categories=(),
                category_counts={},
                rule_trace=("queue_empty",),
                decision_digest=digest,
                decided_at=decided_at,
            )

        waits = {o.order_id: o.waited_minutes(now_epoch) for o in queue}
        waited_max = max(waits.values())
        tightest_sla = min(o.max_wait_minutes for o in queue)
        total_weight = math.fsum(o.weight for o in queue)
        cat_weights = Counter()
        for o in queue:
            cat_weights[o.category] += o.weight

        trace: list[str] = [
            f"pending_orders={len(queue)}",
            f"pending_weight={total_weight:.3f}",
            f"oldest_wait_min={waited_max:.3f}",
            f"tightest_sla_min={tightest_sla:.3f}",
            f"mix_fill_threshold={self.mix_fill_threshold:.3f}",
            f"same_category_target={self.same_category_target}",
        ]

        # Rule 1: SLA deadline reached -> mandatory flush, due orders all included.
        due = [o for o in queue if waits[o.order_id] + _EPS >= o.max_wait_minutes]
        if self.deadline_flush and due:
            members = self._pack_deadline_batch(queue, due)
            return self._build_dispatch(
                members=members,
                reason_mixed=REASON_DEADLINE_FLUSH,
                reason_single=REASON_SINGLE_DEADLINE,
                now_epoch=now_epoch,
                decided_at=decided_at,
                waited_max=waited_max,
                sla=tightest_sla,
                due_ids=tuple(o.order_id for o in due),
                trace=trace + [f"deadline_due={len(due)}", "rule=DEADLINE_FLUSH"],
            )

        # Rule 2: a single craft reaches its pure-batch target. Deterministic
        # category choice: largest accumulated weight, tie -> category name.
        target_cat = None
        target_weight = 0.0
        for cat in sorted(cat_weights, key=lambda c: (-cat_weights[c], c)):
            if cat_weights[cat] + _EPS >= self.same_category_target:
                target_cat = cat
                target_weight = cat_weights[cat]
                break
        if target_cat is not None:
            cat_orders = [o for o in queue if o.category == target_cat]
            members = self._pack_fifo(cat_orders, self.batch_capacity, include_head=True)
            return self._build_dispatch(
                members=members,
                reason_mixed=REASON_SAME_CATEGORY_FULL,  # never mixed for this rule
                reason_single=REASON_SAME_CATEGORY_FULL,
                force_single=True,
                now_epoch=now_epoch,
                decided_at=decided_at,
                waited_max=waited_max,
                sla=tightest_sla,
                due_ids=(),
                trace=trace + [f"category={target_cat}", f"category_weight={target_weight:.3f}",
                               "rule=SAME_CATEGORY_FULL"],
            )

        # Rule 3: aggregate fill threshold reached -> FIFO head pack, mix if diverse.
        if total_weight + _EPS >= self.mix_fill_threshold:
            members = self._pack_fifo(queue, self.batch_capacity, include_head=True)
            member_cats = {o.category for o in members}
            if len(member_cats) >= self.mix_required_categories:
                return self._build_dispatch(
                    members=members,
                    reason_mixed=REASON_MIX_FILL,
                    reason_single=REASON_SINGLE_PARTIAL,
                    now_epoch=now_epoch,
                    decided_at=decided_at,
                    waited_max=waited_max,
                    sla=tightest_sla,
                    due_ids=(),
                    trace=trace + [f"packed_categories={sorted(member_cats)}", "rule=MIX_FILL_THRESHOLD"],
                )
            trace.append(f"packed_single_category={next(iter(member_cats))};mix_not_diverse")

        # Rule 4: hold and keep accumulating; the deadline rule caps the wait.
        digest = json_sha256(
            {
                "policy_version": self.policy_version,
                "reason": REASON_WAIT_FILL,
                "now": now_epoch,
                "order_ids": [o.order_id for o in queue],
                "weights": [o.weight for o in queue],
                "waits": [round(waits[o.order_id], 6) for o in queue],
            }
        )
        return BatchMixDecision(
            decision_id=f"BD-{digest[:12].upper()}",
            decision_type=DECISION_HOLD,
            action=ACTION_HOLD,
            reason_code=REASON_WAIT_FILL,
            policy_version=self.policy_version,
            batch_capacity=self.batch_capacity,
            fill_weight=round(total_weight, 6),
            fill_ratio=round(total_weight / self.batch_capacity, 6),
            member_order_ids=(),
            categories=(),
            category_counts={},
            member_count=0,
            category_count=0,
            max_wait_minutes=round(tightest_sla, 6),
            waited_minutes_max=round(waited_max, 6),
            deadline_order_ids=(),
            rule_trace=tuple(trace + ["rule=WAITING_FOR_FILL"]),
            decision_digest=digest,
            decided_at=decided_at,
        )

    # -- packing helpers -----------------------------------------------------

    @staticmethod
    def _pack_fifo(orders: Sequence[GuideOrder], capacity: int, include_head: bool = False) -> list[GuideOrder]:
        """Greedy FIFO pack by weight up to capacity; optionally always keep head."""
        chosen: list[GuideOrder] = []
        fill = 0.0
        for idx, order in enumerate(orders):
            if chosen and fill + order.weight > capacity + _EPS:
                continue
            if not chosen and include_head and order.weight > capacity + _EPS:
                chosen.append(order)
                fill += order.weight
                continue
            if fill + order.weight <= capacity + _EPS or (not chosen and include_head):
                chosen.append(order)
                fill += order.weight
        return chosen

    def _pack_deadline_batch(self, queue: Sequence[GuideOrder], due: Sequence[GuideOrder]) -> list[GuideOrder]:
        """All due orders first (SLA hard constraint), then FIFO fillers to capacity."""
        due_ids = {o.order_id for o in due}
        chosen: list[GuideOrder] = list(due)
        chosen_ids = set(due_ids)
        fill = math.fsum(o.weight for o in chosen)
        for order in queue:
            if order.order_id in chosen_ids:
                continue
            if fill + order.weight <= self.batch_capacity + _EPS:
                chosen.append(order)
                chosen_ids.add(order.order_id)
                fill += order.weight
        # Emit in original FIFO queue order for stable audit/list sequencing.
        rank = {o.order_id: i for i, o in enumerate(queue)}
        return sorted(chosen, key=lambda o: rank[o.order_id])

    def _build_dispatch(
        self,
        members: Sequence[GuideOrder],
        reason_mixed: str,
        reason_single: str,
        now_epoch: float,
        decided_at: str,
        waited_max: float,
        sla: float,
        due_ids: tuple[str, ...],
        trace: Sequence[str],
        force_single: bool = False,
    ) -> BatchMixDecision:
        cats = Counter(o.category for o in members)
        categories = tuple(sorted(cats.keys()))
        is_mixed = (not force_single) and len(cats) >= self.mix_required_categories
        reason = reason_mixed if is_mixed else reason_single
        decision_type = DECISION_MIXED if is_mixed else DECISION_SINGLE
        member_weight = math.fsum(o.weight for o in members)
        member_ids = tuple(o.order_id for o in members)

        content = {
            "policy_version": self.policy_version,
            "decision_type": decision_type,
            "reason_code": reason,
            "now": now_epoch,
            "member_order_ids": list(member_ids),
            "categories": list(categories),
            "category_counts": dict(sorted(cats.items())),
            "deadline_order_ids": list(due_ids),
            "rule_trace": list(trace),
        }
        digest = json_sha256(content)
        return BatchMixDecision(
            decision_id=f"BD-{digest[:12].upper()}",
            decision_type=decision_type,
            action=ACTION_DISPATCH,
            reason_code=reason,
            policy_version=self.policy_version,
            batch_capacity=self.batch_capacity,
            fill_weight=round(member_weight, 6),
            fill_ratio=round(member_weight / self.batch_capacity, 6),
            member_order_ids=member_ids,
            categories=categories,
            category_counts=dict(sorted(cats.items())),
            member_count=len(members),
            category_count=len(categories),
            max_wait_minutes=round(sla, 6),
            waited_minutes_max=round(waited_max, 6),
            deadline_order_ids=due_ids,
            rule_trace=tuple(trace),
            decision_digest=digest,
            decided_at=decided_at,
        )


def decide_mixed_batch(
    orders: Sequence[GuideOrder | dict[str, Any]],
    now: float | None = None,
    policy: dict[str, Any] | None = None,
    **policy_overrides: Any,
) -> BatchMixDecision:
    """Convenience entry point for a one-shot mixing decision."""
    merged: dict[str, Any] = {}
    if policy:
        merged.update(policy.get("batch_dispatch", {}) or {})
    merged.update(policy_overrides)
    engine = BatchMixPolicy(**merged) if merged else BatchMixPolicy.from_policy(policy)
    return engine.evaluate(orders, now=now)
