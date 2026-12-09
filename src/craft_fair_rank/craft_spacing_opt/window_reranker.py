"""Sliding-window craft spacing optimizer with rank-calibrated multi-signal fusion."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from ..closing_window_boost.contracts import ClosingWindowReport
from ..fair_quota_registry.contracts import FairQuotaEdition
from ..stroll_repeat_guard.contracts import FatigueDebiasSummary
from ..visit_score_calib.contracts import CalibratedBoothScore, CalibrationBatchOutput
from .contracts import DeferredBoothEntry, RankedBoothItem, SpacingRankResult


def rank_normalize_map(raw_scores: dict[str, float]) -> dict[str, float]:
    """Convert heterogeneous signal values into scale-invariant [0, 1] rank scores."""
    if not raw_scores:
        return {}
    n = len(raw_scores)
    if n == 1:
        key = next(iter(raw_scores))
        return {key: 1.0}
    ordered = sorted(raw_scores.items(), key=lambda kv: (kv[1], kv[0]))
    normed: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
            j += 1
        val = (0.5 * (i + j)) / (n - 1)
        for idx in range(i, j + 1):
            normed[ordered[idx][0]] = round(val, 8)
        i = j + 1
    return normed


def verify_sliding_window_spacing(
    categories: Sequence[str],
    window_size: int,
    max_per_craft: int,
) -> bool:
    """Return True if every sliding window of length window_size obeys max_per_craft."""
    if not categories or window_size <= 0:
        return True
    for start in range(len(categories)):
        window = categories[start : start + window_size]
        counts = Counter(window)
        if counts and max(counts.values()) > max_per_craft:
            return False
    return True


class CraftSpacingOptimizer:
    """Greedy constraint-enforced reranker balancing visit score, urgency, and fatigue."""

    def __init__(
        self,
        sliding_window: int = 3,
        max_per_craft_in_window: int = 1,
        category_penalty: float = 0.45,
        visit_weight: float = 0.50,
        urgency_weight: float = 0.30,
        debias_weight: float = 0.20,
    ) -> None:
        self.sliding_window = max(1, int(sliding_window))
        self.max_per_craft_in_window = max(1, int(max_per_craft_in_window))
        self.category_penalty = float(category_penalty)
        self.visit_weight = float(visit_weight)
        self.urgency_weight = float(urgency_weight)
        self.debias_weight = float(debias_weight)

    def rerank(
        self,
        calib_batch: CalibrationBatchOutput,
        closing_report: ClosingWindowReport,
        fatigue_summary: FatigueDebiasSummary,
        categories_by_booth: dict[str, str],
        quota_edition: FairQuotaEdition | None,
        top_k: int = 6,
        urgency_scale: float = 1.0,
    ) -> SpacingRankResult:
        win_size = quota_edition.sliding_window if quota_edition else self.sliding_window
        max_in_win = quota_edition.max_per_craft_in_window if quota_edition else self.max_per_craft_in_window
        quota_caps = dict(quota_edition.allocated_slots) if quota_edition else {}
        edition_id = quota_edition.edition_id if quota_edition else closing_report.edition_id
        edition_digest = quota_edition.edition_digest if quota_edition else "default"

        eligible_scores: dict[str, CalibratedBoothScore] = {}
        deferred: list[DeferredBoothEntry] = []

        for sc in calib_batch.scores:
            if not sc.valid_mask:
                continue
            cat = categories_by_booth.get(sc.booth_id, "unknown")
            if sc.is_ood_rejected:
                deferred.append(DeferredBoothEntry(sc.booth_id, cat, sc.rejection_reason))
                continue
            c_dec = closing_report.decisions_by_booth.get(sc.booth_id)
            if c_dec is not None and not c_dec.reachable:
                deferred.append(DeferredBoothEntry(sc.booth_id, cat, c_dec.reason_code))
                continue
            eligible_scores[sc.booth_id] = sc

        if not eligible_scores:
            return SpacingRankResult(
                edition_id=edition_id,
                edition_digest=edition_digest,
                sliding_window=win_size,
                max_per_craft_in_window=max_in_win,
                quota_caps=quota_caps,
                ranked_items=(),
                deferred_items=tuple(deferred),
                window_invariant_ok=True,
                quota_invariant_ok=True,
            )

        u_mult = float(urgency_scale) if urgency_scale > 0.0 else 1.0
        raw_visit = {bid: sc.calibrated_prob for bid, sc in eligible_scores.items()}
        raw_urgency = {
            bid: (closing_report.decisions_by_booth[bid].net_schedule_boost * u_mult)
            if bid in closing_report.decisions_by_booth
            else 0.0
            for bid in eligible_scores
        }
        raw_debias = {
            bid: fatigue_summary.items_by_booth[bid].net_debias_score
            if bid in fatigue_summary.items_by_booth
            else 0.5
            for bid in eligible_scores
        }

        norm_visit = rank_normalize_map(raw_visit)
        norm_urgency = rank_normalize_map(raw_urgency)
        norm_debias = rank_normalize_map(raw_debias)

        base_utility = {
            bid: (
                self.visit_weight * norm_visit[bid]
                + self.urgency_weight * norm_urgency[bid]
                + self.debias_weight * norm_debias[bid]
            )
            for bid in eligible_scores
        }

        remaining = set(eligible_scores.keys())
        selected: list[RankedBoothItem] = []
        cat_counts: Counter[str] = Counter()
        target_k = min(max(1, int(top_k)), len(remaining))

        while remaining and len(selected) < target_k:
            recent_cats = [item.craft_category for item in selected[-(win_size - 1) :]] if win_size > 1 else []
            feasible: list[tuple[float, str, float]] = []
            for bid in sorted(remaining):
                cat = categories_by_booth.get(bid, "unknown")
                if quota_caps and cat in quota_caps and cat_counts[cat] >= quota_caps[cat]:
                    continue
                if win_size > 1 and recent_cats.count(cat) >= max_in_win:
                    continue
                pen = self.category_penalty if cat in recent_cats else 0.0
                feasible.append((base_utility[bid] - pen, bid, pen))

            if not feasible:
                break

            feasible.sort(key=lambda tup: (-tup[0], tup[1]))
            best_score, best_id, pen_used = feasible[0]
            best_cat = categories_by_booth.get(best_id, "unknown")
            remaining.remove(best_id)
            cat_counts[best_cat] += 1

            c_dec = closing_report.decisions_by_booth.get(best_id)
            f_item = fatigue_summary.items_by_booth.get(best_id)
            selected.append(
                RankedBoothItem(
                    booth_id=best_id,
                    craft_category=best_cat,
                    final_rank=len(selected) + 1,
                    composite_score=round(best_score, 8),
                    calibrated_visit_score=round(eligible_scores[best_id].calibrated_prob, 6),
                    closing_urgency_boost=round(c_dec.net_schedule_boost if c_dec else 0.0, 6),
                    debias_fatigue_score=round(f_item.net_debias_score if f_item else 0.5, 6),
                    window_penalty_applied=round(pen_used, 6),
                )
            )

        for bid in sorted(remaining):
            deferred.append(
                DeferredBoothEntry(
                    booth_id=bid,
                    craft_category=categories_by_booth.get(bid, "unknown"),
                    reason_code="QUOTA_CAP_DEFERRED",
                )
            )

        win_ok = verify_sliding_window_spacing(
            [item.craft_category for item in selected],
            win_size,
            max_in_win,
        )
        quota_ok = (
            all(cat_counts[c] <= quota_caps[c] for c in cat_counts if c in quota_caps)
            if quota_caps
            else True
        )
        return SpacingRankResult(
            edition_id=edition_id,
            edition_digest=edition_digest,
            sliding_window=win_size,
            max_per_craft_in_window=max_in_win,
            quota_caps=quota_caps,
            ranked_items=tuple(selected),
            deferred_items=tuple(deferred),
            window_invariant_ok=win_ok,
            quota_invariant_ok=quota_ok,
        )
