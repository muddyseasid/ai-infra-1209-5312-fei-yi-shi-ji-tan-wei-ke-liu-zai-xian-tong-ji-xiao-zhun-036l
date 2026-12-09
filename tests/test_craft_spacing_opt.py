"""Unit tests for craft_spacing_opt sliding-window spacing and quota caps."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from craft_fair_rank.booth_attr_bundler import (
    BoothAttrBundlerService,
    BoothProfile,
    VisitorStrollContext,
)
from craft_fair_rank.closing_window_boost import ClosingWindowBoostService
from craft_fair_rank.core import FairStateStore
from craft_fair_rank.craft_spacing_opt import CraftSpacingOptService
from craft_fair_rank.fair_quota_registry import FairQuotaRegistryService
from craft_fair_rank.stroll_repeat_guard import StrollRepeatGuardService
from craft_fair_rank.visit_score_calib import VisitScoreCalibService


def _booths_clustered_ceramic() -> list[BoothProfile]:
    return [
        BoothProfile("C1", "青瓷一", "ceramic", "EAST", 3.0, 30.0, "national", True, False, (3.2, 0.2, -0.8), (0.9, 0.8, 0.7)),
        BoothProfile("C2", "青瓷二", "ceramic", "EAST", 4.0, 35.0, "national", True, False, (3.1, 0.2, -0.8), (0.9, 0.8, 0.7)),
        BoothProfile("C3", "青瓷三", "ceramic", "EAST", 5.0, 40.0, "provincial", True, False, (3.0, 0.2, -0.8), (0.9, 0.8, 0.7)),
        BoothProfile("L1", "大漆一", "lacquer", "SOUTH", 5.0, 38.0, "national", True, False, (2.2, 0.3, -0.6), (0.8, 0.7, 0.6)),
        BoothProfile("D1", "扎染一", "tie_dye", "WEST", 6.0, 45.0, "provincial", True, False, (2.1, 0.3, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("P1", "剪纸一", "paper_cut", "NORTH", 4.0, 28.0, "national", True, False, (2.0, 0.3, -0.5), (0.7, 0.6, 0.6)),
    ]


class TestCraftSpacingOpt(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FairStateStore(Path(self.tmpdir.name) / "spacing.db")
        self.bundler = BoothAttrBundlerService()
        self.calib = VisitScoreCalibService()
        self.quota = FairQuotaRegistryService(self.store)
        self.quota.register_from_dict(
            {
                "edition_id": "Q-SP-1",
                "fair_date": "2026-12-12",
                "status": "ACTIVE",
                "total_slots": 5,
                "sliding_window": 3,
                "max_per_craft_in_window": 1,
                "category_weights": {"ceramic": 0.4, "lacquer": 0.2, "tie_dye": 0.2, "paper_cut": 0.2},
            }
        )
        self.closing = ClosingWindowBoostService(self.store, self.quota)
        self.guard = StrollRepeatGuardService(self.store)
        self.spacing = CraftSpacingOptService(self.quota)
        self.ctx = VisitorStrollContext("VIS-SP", "EAST", raining=False, top_k=5)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_sliding_window_breaks_consecutive_ceramic_cluster(self) -> None:
        booths = _booths_clustered_ceramic()
        bundled = self.bundler.bundle_batch(booths, self.ctx)
        cal = self.calib.calibrate_batch(bundled)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)
        res = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=5)

        self.assertTrue(res.window_invariant_ok)
        self.assertTrue(res.quota_invariant_ok)
        cats = [item.craft_category for item in res.ranked_items]
        for idx in range(len(cats) - 2):
            self.assertEqual(len(set(cats[idx : idx + 3])), len(cats[idx : idx + 3]))

    def test_urgency_scale_invariance_via_rank_normalization(self) -> None:
        """multiplying urgency scores by 100x does not distort composite ranking."""
        booths = _booths_clustered_ceramic()
        bundled = self.bundler.bundle_batch(booths, self.ctx)
        cal = self.calib.calibrate_batch(bundled)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)

        r1 = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=5, urgency_scale=1.0)
        r100 = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=5, urgency_scale=100.0)
        self.assertEqual([i.booth_id for i in r1.ranked_items], [i.booth_id for i in r100.ranked_items])

    def test_padded_batch_rerank_matches_unpadded_rerank(self) -> None:
        """adding padding slots to batch does not alter reranked itinerary."""
        booths = _booths_clustered_ceramic()
        b_plain = self.bundler.bundle_batch(booths, self.ctx)
        b_pad = self.bundler.bundle_batch(booths, self.ctx, pad_to=14)
        c_plain = self.calib.calibrate_batch(b_plain)
        c_pad = self.calib.calibrate_batch(b_pad)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)

        r_plain = self.spacing.rerank(b_plain, c_plain, cls_rep, fat, fair_date="2026-12-12", top_k=5)
        r_pad = self.spacing.rerank(b_pad, c_pad, cls_rep, fat, fair_date="2026-12-12", top_k=5)
        self.assertEqual([i.booth_id for i in r_plain.ranked_items], [i.booth_id for i in r_pad.ranked_items])
        self.assertEqual([i.composite_score for i in r_plain.ranked_items], [i.composite_score for i in r_pad.ranked_items])

    def test_ood_and_unreachable_booths_placed_in_deferred_list(self) -> None:
        booths = _booths_clustered_ceramic() + [
            BoothProfile("B-OOD", "异常", "lacquer", "GATE", 5.0, 40.0, "municipal", False, False, (0.01, 0.01, 0.01), (0.01, 0.0, 0.0)),
            BoothProfile("B-FAR", "太远", "tie_dye", "NORTH", 20.0, 15.0, "national", True, False, (2.5, 0.4, -0.5), (0.8, 0.7, 0.6)),
        ]
        bundled = self.bundler.bundle_batch(booths, self.ctx)
        cal = self.calib.calibrate_batch(bundled)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)
        res = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=5)
        reasons = {d.booth_id: d.reason_code for d in res.deferred_items}
        self.assertEqual(reasons["B-OOD"], "OOD_BOOTH_REJECTED")
        self.assertEqual(reasons["B-FAR"], "UNREACHABLE_BEFORE_CLOSING")

    def test_empty_eligible_pool_returns_empty_ranked_with_valid_invariants(self) -> None:
        booths = [BoothProfile("B-OOD", "异常", "ceramic", "GATE", 5.0, 40.0, "municipal", False, False, (0.01, 0.01, 0.01), (0.01, 0.0, 0.0))]
        bundled = self.bundler.bundle_batch(booths, self.ctx)
        cal = self.calib.calibrate_batch(bundled)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)
        res = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=5)
        self.assertEqual(res.ranked_items, ())
        self.assertTrue(res.window_invariant_ok)

    def test_quota_cap_defers_excess_ceramic_booths(self) -> None:
        booths = _booths_clustered_ceramic()
        bundled = self.bundler.bundle_batch(booths, self.ctx)
        cal = self.calib.calibrate_batch(bundled)
        cls_rep = self.closing.evaluate_closing_windows(booths, self.ctx, fair_date="2026-12-12")
        fat = self.guard.evaluate_fatigue("VIS-SP", booths, history=[], persist_history=False)
        res = self.spacing.rerank(bundled, cal, cls_rep, fat, fair_date="2026-12-12", top_k=6)
        ceramic_selected = sum(1 for item in res.ranked_items if item.craft_category == "ceramic")
        self.assertLessEqual(ceramic_selected, res.quota_caps["ceramic"])


if __name__ == "__main__":
    unittest.main()
