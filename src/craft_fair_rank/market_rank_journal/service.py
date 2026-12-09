"""End-to-end service orchestrator for craft_fair_rank."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from ..batch_dispatch.service import BatchDispatchService
from ..booth_attr_bundler.contracts import BoothProfile, BundledFeatureBatch, VisitorStrollContext
from ..booth_attr_bundler.service import BoothAttrBundlerService
from ..closing_window_boost.service import ClosingWindowBoostService
from ..core.fair_state_store import FairStateStore, load_fair_policy
from ..craft_spacing_opt.service import CraftSpacingOptService
from ..fair_quota_registry.service import FairQuotaRegistryService
from ..stroll_repeat_guard.contracts import BoothExposureRecord
from ..stroll_repeat_guard.service import StrollRepeatGuardService
from ..visit_score_calib.contracts import CalibrationBatchOutput
from ..visit_score_calib.service import VisitScoreCalibService
from .contracts import MarketRankResult
from .invariant_auditor import RankInvariantAuditor


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _effective_temperature(calibrator: VisitScoreCalibService, temperature_override: float | None) -> float:
    if temperature_override is None:
        return float(calibrator.calibrator.default_temperature)
    return max(0.05, float(temperature_override))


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
        self.batch_dispatch = BatchDispatchService(self.store, self.policy)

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

    # -- batch assembly modes -------------------------------------------------

    def _bundle_and_calibrate(
        self,
        booths: Sequence[BoothProfile],
        ctx: VisitorStrollContext,
        pad_to_batch: int | None,
        batch_size: int | None,
        temperature_override: float | None,
    ) -> tuple[BundledFeatureBatch, CalibrationBatchOutput, float, str]:
        """Assemble + calibrate in the requested batching mode.

        Modes are mathematically equivalent because feature extraction and
        calibration are strictly per-sample (padding is masked):

        * default: one bundle/calibrate call over the whole list (+ optional pad);
        * ``batch_size>0``: real booths are processed in fixed chunks and the
          per-slot outputs are merged in original order; padding slots are
          appended afterwards. The merged outputs are identical to the single-batch
          path, while peak working-set of each stage stays chunk-bounded.
        """
        eff_t = _effective_temperature(self.calibrator, temperature_override)
        target_len = max(len(booths), int(pad_to_batch or 0))

        if not batch_size or int(batch_size) <= 0 or len(booths) <= int(batch_size):
            bundled = self.bundler.bundle_batch(booths, ctx, pad_to=pad_to_batch)
            calib_batch = self.calibrator.calibrate_batch(bundled, temperature=eff_t)
            mode = "padded" if pad_to_batch and pad_to_batch > len(booths) else "single"
            return bundled, calib_batch, eff_t, mode

        chunk = max(1, int(batch_size))
        feature_items: list[Any] = []
        score_items: list[Any] = []
        ood_ids: list[str] = []
        for start in range(0, len(booths), chunk):
            part = booths[start : start + chunk]
            part_bundle = self.bundler.bundle_batch(part, ctx)
            part_calib = self.calibrator.calibrate_batch(part_bundle, temperature=eff_t)
            feature_items.extend(part_bundle.items)
            score_items.extend(part_calib.scores)
            ood_ids.extend(part_calib.ood_rejected_ids)

        # Append explicit padding slots up to the requested absolute batch size.
        pad_count = target_len - len(booths)
        if pad_count > 0:
            logit_dim = len(booths[0].logits) if booths else 3
            feat_dim = len(booths[0].feature_vector) if booths else 4
            pad_profiles = [
                BoothProfile.padding_slot(len(booths) + idx, logit_dim=logit_dim, feat_dim=feat_dim)
                for idx in range(pad_count)
            ]
            pad_bundle = self.bundler.bundle_batch(pad_profiles, ctx)
            pad_calib = self.calibrator.calibrate_batch(pad_bundle, temperature=eff_t)
            feature_items.extend(pad_bundle.items)
            score_items.extend(pad_calib.scores)

        bundled = BundledFeatureBatch(
            visitor_id=ctx.visitor_id,
            items=tuple(feature_items),
            valid_count=len(booths),
            padded_count=len(feature_items) - len(booths),
        )
        calib_batch = CalibrationBatchOutput(
            temperature=eff_t,
            ood_energy_cutoff=self.calibrator.calibrator.ood_energy_cutoff,
            scores=tuple(score_items),
            ood_rejected_ids=tuple(ood_ids),
        )
        mode = "chunked_padded" if pad_count > 0 else "chunked"
        return bundled, calib_batch, eff_t, mode

    def _verify_batch_invariance(
        self,
        booths: Sequence[BoothProfile],
        ctx: VisitorStrollContext,
        calib_batch: CalibrationBatchOutput,
        verify_mode: bool | None,
    ) -> tuple[float, bool, str]:
        """Compare batch scores against independent batch=1 recomputation.

        Small requests get an exhaustive per-booth check (the original behavior).
        At scale an exhaustive loop doubles per-request CPU; instead a deterministic
        stratified sample (head/tail + stride) is re-checked. Pass
        ``verify_batch_invariance=True`` to force the exhaustive check — the CLI
        ``fuzz``/``fault-replay`` and ``bench`` tools do exactly that at 4096 scale.
        """
        n = len(booths)
        limit = int(self.policy.get("pipeline", {}).get("invariance_full_check_limit", 64))
        force_full = verify_mode is True
        skip = verify_mode is False
        if skip or n == 0:
            return 0.0, True, "skipped"

        if force_full or n <= limit:
            indices = range(n)
            mode_label = "full"
        else:
            sample_target = 32
            stride = max(1, n // sample_target)
            indices = list(range(0, n, stride))
            for edge in (0, n - 1):
                if edge not in indices:
                    indices.append(edge)
            indices = sorted(set(indices))
            mode_label = "sampled"

        max_delta = 0.0
        for i in indices:
            booth = booths[i]
            batch_sc = calib_batch.scores[i]
            single_feat = self.bundler.bundle_single(booth, ctx)
            single_sc = self.calibrator.calibrate_single(single_feat, temperature=calib_batch.temperature)
            delta = abs(single_sc.calibrated_prob - batch_sc.calibrated_prob)
            if delta > max_delta:
                max_delta = delta
        return max_delta, max_delta < 1e-6, mode_label

    def rank_itinerary(
        self,
        booth_rows: Sequence[dict[str, Any]],
        context_payload: dict[str, Any],
        exposure_rows: Sequence[dict[str, Any]] | None = None,
        pad_to_batch: int | None = None,
        urgency_scale: float = 1.0,
        temperature_override: float | None = None,
        fair_date: str | None = None,
        batch_size: int | None = None,
        verify_batch_invariance: bool | None = None,
        dispatch_decision_id: str = "",
    ) -> MarketRankResult:
        # === Acceptance point =================================================
        # Pin the quota edition that is ACTIVE at request acceptance. Every later
        # stage (closing arbitration, spacing caps/digest, WAL audit) uses this
        # immutable snapshot, so a concurrent publish + CAS rollback cannot make
        # the returned list and its audit row reference different versions.
        accepted_at = _now_iso()
        accepted_edition = self.quota_registry.get_active_edition(fair_date=fair_date)

        booths = [BoothProfile.from_dict(r) for r in booth_rows]
        ctx = VisitorStrollContext.from_dict(context_payload)
        history = [BoothExposureRecord.from_dict(h) for h in exposure_rows] if exposure_rows is not None else None

        bundled, calib_batch, _eff_t, batch_mode = self._bundle_and_calibrate(
            booths, ctx, pad_to_batch, batch_size, temperature_override
        )

        max_delta, batch_invariant, invariance_mode = self._verify_batch_invariance(
            booths, ctx, calib_batch, verify_batch_invariance
        )

        closing_report = self.closing_boost.evaluate_closing_windows(
            booths, ctx, fair_date=fair_date, edition=accepted_edition
        )
        fatigue_summary = self.repeat_guard.evaluate_fatigue(ctx.visitor_id, booths, history=history)
        ood_rejected_ids = calib_batch.ood_rejected_ids

        # Build the category map the spacing core needs, then release the large
        # booth-profile and feature-batch graphs so the sort/journal phases keep
        # a small incremental memory footprint at 4096+4096 scale.
        categories_by_booth = {
            item.booth_id: item.craft_category for item in bundled.items if item.valid_mask
        }
        del booths
        del bundled

        spacing_res = self.spacing_opt.rerank_categories(
            calib_batch=calib_batch,
            closing_report=closing_report,
            fatigue_summary=fatigue_summary,
            categories_by_booth=categories_by_booth,
            quota_edition=accepted_edition,
            top_k=ctx.top_k,
            urgency_scale=urgency_scale,
            accepted_at=accepted_at,
            batch_mode=batch_mode,
        )

        # Stage reports/scores are fully consumed; the audit only needs the result.
        del calib_batch, closing_report, fatigue_summary, categories_by_booth

        quota_conserved = (
            sum(accepted_edition.allocated_slots.values()) == accepted_edition.total_slots
            if accepted_edition is not None
            else True
        )
        journal_entry = self.auditor.record_itinerary(
            visitor_id=ctx.visitor_id,
            spacing_result=spacing_res,
            relevant_booth_ids=ctx.relevant_booth_ids,
            batch_invariant=batch_invariant,
            quota_conserved=quota_conserved,
            dispatch_decision_id=dispatch_decision_id,
        )

        return MarketRankResult(
            journal_id=journal_entry.journal_id,
            visitor_id=ctx.visitor_id,
            edition_id=spacing_res.edition_id,
            edition_digest=spacing_res.edition_digest,
            edition_version=spacing_res.edition_version,
            accepted_at=accepted_at,
            batch_mode=batch_mode,
            batch_invariance_mode=invariance_mode,
            quota_conserved=journal_entry.quota_conserved,
            window_valid=journal_entry.window_valid,
            batch_invariant=batch_invariant,
            max_batch_score_delta=round(max_delta, 10),
            metrics=journal_entry.metrics,
            ranked_items=tuple(item.to_dict() for item in spacing_res.ranked_items),
            deferred_items=tuple(d.to_dict() for d in spacing_res.deferred_items),
            ood_rejected_ids=ood_rejected_ids,
        )

    def list_journal_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.auditor.fetch_entries(limit=limit)

    def get_journal_entry(self, journal_id: str) -> dict[str, Any] | None:
        return self.auditor.fetch_entry_detail(journal_id)

    def list_batch_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.batch_dispatch.fetch_decisions(limit=limit)

    def close(self) -> None:
        self.store.close()
