"""Service facade for closing-window urgency evaluation and schedule rule arbitration."""

from __future__ import annotations

from typing import Any, Sequence

from ..booth_attr_bundler.contracts import BoothProfile, VisitorStrollContext
from ..core.fair_state_store import FairStateStore
from ..fair_quota_registry.contracts import FairQuotaEdition
from ..fair_quota_registry.service import FairQuotaRegistryService
from .contracts import BoothScheduleRule, ClosingWindowReport
from .urgency_curve import ClosingWindowEvaluator


class ClosingWindowBoostService:
    """Links active quota schedule versions to closing-countdown urgency scoring."""

    def __init__(
        self,
        store: FairStateStore,
        quota_registry: FairQuotaRegistryService,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.quota_registry = quota_registry
        cfg = (policy or {}).get("closing_urgency", {})
        self.evaluator = ClosingWindowEvaluator(
            midpoint_min=float(cfg.get("midpoint_min", 45.0)),
            steepness=float(cfg.get("steepness", 0.10)),
            max_uplift=float(cfg.get("max_uplift", 0.35)),
            min_browse_buffer_min=float(cfg.get("min_browse_buffer_min", 10.0)),
        )

    def evaluate_closing_windows(
        self,
        booths: Sequence[BoothProfile],
        context: VisitorStrollContext,
        fair_date: str | None = None,
        custom_rules: Sequence[BoothScheduleRule] | None = None,
        edition: FairQuotaEdition | None = None,
    ) -> ClosingWindowReport:
        if edition is not None:
            # Pinned acceptance-time snapshot: never re-resolve mid-request.
            edition_id = edition.edition_id
        else:
            active = self.quota_registry.get_active_edition(fair_date=fair_date)
            edition_id = active.edition_id if active is not None else "DEFAULT-SCHEDULE"
        return self.evaluator.evaluate(
            edition_id=edition_id,
            booths=booths,
            context=context,
            rules=custom_rules,
        )
