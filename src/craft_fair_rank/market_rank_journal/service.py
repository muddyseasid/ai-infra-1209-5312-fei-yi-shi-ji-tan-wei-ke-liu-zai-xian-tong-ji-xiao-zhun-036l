"""End-to-end service orchestrator for craft_fair_rank."""

from __future__ import annotations

from typing import Any, Sequence

from ..booth_attr_bundler.contracts import BoothProfile, VisitorStrollContext
from ..booth_attr_bundler.service import BoothAttrBundlerService
from ..closing_window_boost.service import ClosingWindowBoostService
from ..core.fair_state_store import FairStateStore, load_fair_policy
from ..craft_spacing_opt.service import CraftSpacingOptService
from ..fair_quota_registry.service import FairQuotaRegistryService
from ..stroll_repeat_guard.contracts import BoothExposureRecord
from ..stroll_repeat_guard.service import StrollRepeatGuardService
from ..visit_score_calib.service import VisitScoreCalibService
from .contracts import MarketRankResult
from .invariant_auditor import RankInvariantAuditor


class MarketRankJournalService:
    """Wires all 7 craft fair ranking subpackages with WAL persistence and batch-invariance checks."""

    def __init__(self, db_path: str, policy: dict[str, Any] | None = None) -> None:
        self.policy = policy if policy is not None else load_fair_policy()
        self.store = FairStateStore(db_path=db_path)
        self.bundler = BoothAttrBundlerService()
        self.calibrator = VisitScoreCalibService(self.policy)
        self.quota_registry = FairQuotaRegistryService(self.store)
        self.closing_boost = ClosingWindowBoostService(self.store, self.quota_registry, self.policy)
        self.repeat_guard = StrollRepeatGuardService(self.store, self.policy)
        self.spacing_opt = CraftSpacingOptService(self.quota_registry, self.policy)
        self.auditor = RankInvariantAuditor(self.store)

    def seed_quota_editions(self, editions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        seeded: list[dict[str, Any]] = []
        for ed in editions:
            existing = self.quota_registry.get_edition(str(ed["edition_id"]))
            if existing is not None:
                seeded.append(existing.to_dict())
            else:
                saved = self.quota_registry.register_from_dict(ed)
                seeded.append(saved.to_dict())
        return seeded

    def rank_itinerary(
        self,
        booth_rows: Sequence[dict[str, Any]],
        context_payload: dict[str, Any],
        exposure_rows: Sequence[dict[str, Any]] | None = None,
        pad_to_batch: int | None = None,
        urgency_scale: float = 1.0,
        temperature_override: float | None = None,
        fair_date: str | None = None,
    ) -> MarketRankResult:
        booths = [BoothProfile.from_dict(r) for r in booth_rows]
        ctx = VisitorStrollContext.from_dict(context_payload)
        history = [BoothExposureRecord.from_dict(h) for h in exposure_rows] if exposure_rows is not None else None

        bundled = self.bundler.bundle_batch(booths, ctx, pad_to=pad_to_batch)
        calib_batch = self.calibrator.calibrate_batch(bundled, temperature=temperature_override)

        # Verify batch=1 vs padded batch=N score invariance
        max_delta = 0.0
        for booth, batch_sc in zip(booths, calib_batch.scores):
            if booth.is_padding:
                continue
            single_feat = self.bundler.bundle_single(booth, ctx)
            single_sc = self.calibrator.calibrate_single(single_feat, temperature=calib_batch.temperature)
            delta = abs(single_sc.calibrated_prob - batch_sc.calibrated_prob)
            if delta > max_delta:
                max_delta = delta
        batch_invariant = max_delta < 1e-6

        closing_report = self.closing_boost.evaluate_closing_windows(booths, ctx, fair_date=fair_date)
        fatigue_summary = self.repeat_guard.evaluate_fatigue(ctx.visitor_id, booths, history=history)
        spacing_res = self.spacing_opt.rerank(
            bundled_batch=bundled,
            calib_batch=calib_batch,
            closing_report=closing_report,
            fatigue_summary=fatigue_summary,
            fair_date=fair_date,
            top_k=ctx.top_k,
            urgency_scale=urgency_scale,
        )

        active_ed = self.quota_registry.get_active_edition(fair_date=fair_date)
        quota_conserved = (
            sum(active_ed.allocated_slots.values()) == active_ed.total_slots
            if active_ed is not None
            else True
        )
        journal_entry = self.auditor.record_itinerary(
            visitor_id=ctx.visitor_id,
            spacing_result=spacing_res,
            relevant_booth_ids=ctx.relevant_booth_ids,
            batch_invariant=batch_invariant,
            quota_conserved=quota_conserved,
        )

        return MarketRankResult(
            journal_id=journal_entry.journal_id,
            visitor_id=ctx.visitor_id,
            edition_id=spacing_res.edition_id,
            edition_digest=spacing_res.edition_digest,
            quota_conserved=journal_entry.quota_conserved,
            window_valid=journal_entry.window_valid,
            batch_invariant=batch_invariant,
            max_batch_score_delta=round(max_delta, 10),
            metrics=journal_entry.metrics,
            ranked_items=tuple(item.to_dict() for item in spacing_res.ranked_items),
            deferred_items=tuple(d.to_dict() for d in spacing_res.deferred_items),
            ood_rejected_ids=calib_batch.ood_rejected_ids,
        )

    def list_journal_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.auditor.fetch_entries(limit=limit)

    def close(self) -> None:
        self.store.close()
