"""Unit tests for closing_window_boost urgency sigmoid and rule arbitration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from craft_fair_rank.booth_attr_bundler import BoothProfile, VisitorStrollContext
from craft_fair_rank.closing_window_boost import (
    BoothScheduleRule,
    ClosingWindowBoostService,
)
from craft_fair_rank.closing_window_boost.urgency_curve import sigmoid_urgency
from craft_fair_rank.core import FairStateStore
from craft_fair_rank.fair_quota_registry import FairQuotaRegistryService


def _booths() -> list[BoothProfile]:
    return [
        BoothProfile("B-SOON", "临闭摊", "ceramic", "EAST", 4.0, 22.0, "national", True, False, (2.0, 0.2, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("B-LATE", "晚闭摊", "lacquer", "SOUTH", 4.0, 120.0, "municipal", False, False, (2.0, 0.2, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("B-UNREACH", "赶不上摊", "woodblock", "NORTH", 15.0, 18.0, "national", True, False, (2.5, 0.4, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("B-SOLD", "售罄摊", "tie_dye", "WEST", 3.0, 50.0, "national", True, True, (2.5, 0.4, -0.5), (0.8, 0.7, 0.6)),
    ]


class TestClosingWindowBoost(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FairStateStore(Path(self.tmpdir.name) / "closing.db")
        self.quota = FairQuotaRegistryService(self.store)
        self.boost = ClosingWindowBoostService(self.store, self.quota)
        self.ctx = VisitorStrollContext("VIS-1", "EAST", raining=True)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_shuffling_rule_order_yields_identical_decisions(self) -> None:
        """rule evaluation priority is strictly independent of input rule list order."""
        rules_a = [
            BoothScheduleRule("R-SOLDOUT", 5, "BLOCK", "SOLD_OUT", 0.0, "BOOTH_CLOSED_OR_SOLDOUT"),
            BoothScheduleRule("R-UNREACH", 10, "BLOCK", "UNREACHABLE", 0.0, "UNREACHABLE_BEFORE_CLOSING"),
            BoothScheduleRule("R-HERITAGE", 20, "BOOST", "NATIONAL_HERITAGE", 0.14, "HERITAGE_SPOTLIGHT"),
            BoothScheduleRule("R-RAIN", 30, "BOOST", "RAIN_INDOOR", 0.12, "RAIN_SHELTER_PREF"),
        ]
        rules_b = list(reversed(rules_a))
        booths = _booths()
        rep_a = self.boost.evaluate_closing_windows(booths, self.ctx, custom_rules=rules_a)
        rep_b = self.boost.evaluate_closing_windows(booths, self.ctx, custom_rules=rules_b)
        self.assertEqual(rep_a.decisions_by_booth, rep_b.decisions_by_booth)
        self.assertEqual(rep_a.decisions_by_booth["B-SOLD"].winning_rule_id, "R-SOLDOUT")

    def test_sigmoid_urgency_monotonically_higher_when_closing_sooner(self) -> None:
        u_soon = sigmoid_urgency(20.0)
        u_late = sigmoid_urgency(110.0)
        self.assertGreater(u_soon, u_late)
        self.assertGreater(u_soon, 0.5)
        self.assertLess(u_late, 0.1)

    def test_unreachable_and_soldout_booths_blocked(self) -> None:
        rep = self.boost.evaluate_closing_windows(_booths(), self.ctx)
        self.assertFalse(rep.decisions_by_booth["B-UNREACH"].reachable)
        self.assertFalse(rep.decisions_by_booth["B-SOLD"].reachable)
        self.assertIn("B-UNREACH", rep.unreachable_ids)
        self.assertIn("B-SOLD", rep.unreachable_ids)

    def test_closing_soon_reachable_booth_beats_far_closing_booth(self) -> None:
        rep = self.boost.evaluate_closing_windows(_booths(), self.ctx)
        self.assertGreater(
            rep.decisions_by_booth["B-SOON"].net_schedule_boost,
            rep.decisions_by_booth["B-LATE"].net_schedule_boost,
        )

    def test_padding_slots_skipped_without_error(self) -> None:
        booths = _booths() + [BoothProfile.padding_slot(0)]
        rep = self.boost.evaluate_closing_windows(booths, self.ctx)
        self.assertNotIn("PAD-0", rep.decisions_by_booth)

    def test_active_quota_edition_id_propagates_to_closing_report(self) -> None:
        self.quota.register_from_dict(
            {
                "edition_id": "Q-CLOSING-LINK",
                "fair_date": "2026-12-12",
                "status": "ACTIVE",
                "total_slots": 4,
                "category_weights": {"ceramic": 0.5, "lacquer": 0.5},
            }
        )
        rep = self.boost.evaluate_closing_windows(_booths(), self.ctx, fair_date="2026-12-12")
        self.assertEqual(rep.edition_id, "Q-CLOSING-LINK")


if __name__ == "__main__":
    unittest.main()
