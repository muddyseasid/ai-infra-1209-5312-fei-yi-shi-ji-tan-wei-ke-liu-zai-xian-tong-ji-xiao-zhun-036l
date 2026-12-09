"""Service facade for the morning-guide batch mixing coordinator and its audit."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any, Sequence

from ..core.fair_state_store import FairStateStore
from .contracts import BatchMixDecision, GuideOrder
from .mix_policy import BatchMixPolicy
from .repository import BatchDispatchAuditRepository


class BatchDispatchService:
    """Decides whether pending guide orders should be mixed into one batch.

    Two usage modes:

    * Stateless :meth:`decide` / :meth:`decide_and_record` — evaluate an explicit
      order snapshot (used by ``POST /api/batch/decide`` and the CLI/fuzz tooling).
    * Stateful :meth:`enqueue` / :meth:`tick` — a thread-safe FIFO queue for the
      live morning dispatch loop (used by ``POST /api/batch/enqueue`` and
      ``POST /api/batch/tick``).

    Every verdict is appended to the WAL ``batch_dispatch_audit`` table, so the
    mixing decision, its reason code, fill ratio, wait bounds and member list are
    auditable alongside the rank journal.
    """

    def __init__(self, store: FairStateStore, policy: dict[str, Any] | None = None) -> None:
        self.store = store
        self.policy = policy if policy is not None else {}
        self.engine = BatchMixPolicy.from_policy(self.policy)
        self.audit = BatchDispatchAuditRepository(store)
        self._queue: list[GuideOrder] = []
        self._lock = threading.RLock()

    def rebuild_engine(self, policy: dict[str, Any] | None = None) -> None:
        if policy is not None:
            self.policy = policy
        self.engine = BatchMixPolicy.from_policy(self.policy)

    # -- stateless evaluation ------------------------------------------------

    def evaluate(
        self,
        orders: Sequence[GuideOrder | dict[str, Any]],
        now: float | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> BatchMixDecision:
        engine = self.engine
        if overrides:
            engine = BatchMixPolicy.from_policy({**self.policy, "batch_dispatch": {
                **(self.policy.get("batch_dispatch", {}) if isinstance(self.policy, dict) else {}),
                **overrides,
            }})
        return engine.evaluate(orders, now=now)

    def decide_and_record(
        self,
        orders: Sequence[GuideOrder | dict[str, Any]],
        now: float | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> BatchMixDecision:
        decision = self.evaluate(orders, now=now, overrides=overrides)
        rowid = self.audit.record(decision)
        return replace(decision, audit_rowid=rowid)

    def fetch_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.audit.fetch_recent(limit=limit)

    # -- stateful FIFO coordinator -------------------------------------------

    def enqueue(self, orders: Sequence[GuideOrder | dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            now_epoch = None
            parsed: list[GuideOrder] = []
            for raw in orders:
                order = raw if isinstance(raw, GuideOrder) else GuideOrder.from_dict(raw)
                if not order.order_id:
                    raise ValueError("batch order requires a non-empty order_id")
                parsed.append(order)
            self._queue.extend(parsed)
            return [o.to_dict() for o in parsed]

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [o.to_dict() for o in self._queue]

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def tick(self, now: float | None = None, record: bool = True) -> BatchMixDecision | None:
        """Evaluate the current queue; on DISPATCH remove the issued members."""
        with self._lock:
            if not self._queue:
                return None
            snapshot = list(self._queue)
            decision = self.engine.evaluate(snapshot, now=now)
            if record:
                rowid = self.audit.record(decision)
                decision = replace(decision, audit_rowid=rowid)
            if decision.action == "DISPATCH":
                members = set(decision.member_order_ids)
                self._queue = [o for o in self._queue if o.order_id not in members]
            return decision

    def drain(self, now: float | None = None, max_ticks: int = 64) -> list[BatchMixDecision]:
        """Repeatedly tick until the queue is empty or no dispatch makes progress."""
        decisions: list[BatchMixDecision] = []
        for _ in range(max(1, int(max_ticks))):
            decision = self.tick(now=now)
            if decision is None:
                break
            decisions.append(decision)
            if decision.action != "DISPATCH":
                # HOLD keeps the queue intact; a drain at a fixed ``now`` would
                # otherwise spin forever, so stop and let later ticks retry.
                break
        return decisions
