"""Service facade for craft category sliding-window spacing reranking."""

from __future__ import annotations

from typing import Any

from ..booth_attr_bundler.contracts import BundledFeatureBatch
from ..closing_window_boost.contracts import ClosingWindowReport
from ..fair_quota_registry.contracts import FairQuotaEdition
from ..fair_quota_registry.service import FairQuotaRegistryService
from ..stroll_repeat_guard.contracts import FatigueDebiasSummary
from ..visit_score_calib.contracts import CalibrationBatchOutput
from .contracts import SpacingRankResult
from .window_reranker import CraftSpacingOptimizer


class CraftSpacingOptService:
    """Applies Hamilton quota caps and sliding-window craft category spacing."""

    def __init__(
        self,
        quota_registry: FairQuotaRegistryService,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.quota_registry = quota_registry
        cfg = (policy or {}).get("spacing", {})
        self.optimizer = CraftSpacingOptimizer(
            sliding_window=int(cfg.get("sliding_window", 3)),
            max_per_craft_in_window=int(cfg.get("max_per_craft_in_window", 1)),
            category_penalty=float(cfg.get("category_penalty", 0.45)),
            visit_weight=float(cfg.get("visit_weight", 0.50)),
            urgency_weight=float(cfg.get("urgency_weight", 0.30)),
            debias_weight=float(cfg.get("debias_weight", 0.20)),
        )

    def rerank_categories(
        self,
        calib_batch: CalibrationBatchOutput,
        closing_report: ClosingWindowReport,
        fatigue_summary: FatigueDebiasSummary,
        categories_by_booth: dict[str, str],
        quota_edition: FairQuotaEdition | None,
        top_k: int = 6,
        urgency_scale: float = 1.0,
        accepted_at: str = "",
        batch_mode: str = "single",
    ) -> SpacingRankResult:
        """Run the greedy spacing core with an explicit booth→category map.

        This entry lets the orchestrator release the (large) feature-batch graph
        before the sort phase; the optimizer itself only consumes scores, reports
        and the category map.
        """
        return self.optimizer.rerank(
            calib_batch=calib_batch,
            closing_report=closing_report,
            fatigue_summary=fatigue_summary,
            categories_by_booth=categories_by_booth,
            quota_edition=quota_edition,
            top_k=top_k,
            urgency_scale=urgency_scale,
            accepted_at=accepted_at,
            batch_mode=batch_mode,
        )

    def rerank(
        self,
        bundled_batch: BundledFeatureBatch,
        calib_batch: CalibrationBatchOutput,
        closing_report: ClosingWindowReport,
        fatigue_summary: FatigueDebiasSummary,
        fair_date: str | None = None,
        top_k: int = 6,
        urgency_scale: float = 1.0,
        quota_edition: FairQuotaEdition | None = None,
        accepted_at: str = "",
        batch_mode: str = "single",
    ) -> SpacingRankResult:
        categories = {
            item.booth_id: item.craft_category
            for item in bundled_batch.items
            if item.valid_mask
        }
        # The orchestrator pins the edition effective at request acceptance and
        # passes it explicitly; direct callers keep the historical resolve path.
        active_quota = quota_edition
        if active_quota is None:
            active_quota = self.quota_registry.get_active_edition(fair_date=fair_date)
        return self.rerank_categories(
            calib_batch=calib_batch,
            closing_report=closing_report,
            fatigue_summary=fatigue_summary,
            categories_by_booth=categories,
            quota_edition=active_quota,
            top_k=top_k,
            urgency_scale=urgency_scale,
            accepted_at=accepted_at,
            batch_mode=batch_mode,
        )
