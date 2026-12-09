"""Unit tests for stroll_repeat_guard IPS debiasing and exposure fatigue decay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from craft_fair_rank.booth_attr_bundler import BoothProfile
from craft_fair_rank.core import FairStateStore
from craft_fair_rank.stroll_repeat_guard import (
    BoothExposureRecord,
    StrollRepeatGuardService,
)


def _booths() -> list[BoothProfile]:
    return [
        BoothProfile("B-FRONT", "前门摊", "ceramic", "GATE", 2.0, 60.0, "national", True, False, (2.2, 0.4, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("B-ALLEY", "深巷摊", "lacquer", "ALLEY", 6.0, 45.0, "national", True, False, (2.2, 0.4, -0.5), (0.8, 0.7, 0.6)),
        BoothProfile("B-NEW", "新开摊", "paper_cut", "NORTH", 4.0, 50.0, "provincial", True, False, (2.0, 0.3, -0.4), (0.7, 0.6, 0.5)),
    ]


class TestStrollRepeatGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FairStateStore(Path(self.tmpdir.name) / "fatigue.db")
        self.guard = StrollRepeatGuardService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_repeat_exposure_decays_fatigue_factor_monotonically(self) -> None:
        """repeated exposure suppresses over-exposed front-gate booth vs tail booth."""
        history = [
            BoothExposureRecord("B-FRONT", display_rank=1, exposure_count=5, clicked=1),
            BoothExposureRecord("B-ALLEY", display_rank=6, exposure_count=0, clicked=1),
        ]
        summary = self.guard.evaluate_fatigue("VIS-1", _booths(), history=history)
        self.assertEqual(summary.status_code, "OK")
        front = summary.items_by_booth["B-FRONT"]
        alley = summary.items_by_booth["B-ALLEY"]
        self.assertGreater(alley.ips_multiplier, front.ips_multiplier)
        self.assertGreater(alley.fatigue_factor, front.fatigue_factor)
        self.assertGreater(alley.net_debias_score, front.net_debias_score)

    def test_empty_exposure_history_handled_without_error(self) -> None:
        """empty exposure history yields EMPTY_EXPOSURE_HISTORY and exploration boost."""
        summary = self.guard.evaluate_fatigue("VIS-EMPTY", _booths(), history=[], persist_history=False)
        self.assertEqual(summary.status_code, "EMPTY_EXPOSURE_HISTORY")
        self.assertEqual(len(summary.items_by_booth), 3)

    def test_zero_positive_clicks_avoids_zero_division(self) -> None:
        """all-zero click logs return ZERO_POSITIVE_CLICKS with prior IPS."""
        history = [
            BoothExposureRecord("B-FRONT", display_rank=1, exposure_count=2, clicked=0),
            BoothExposureRecord("B-ALLEY", display_rank=5, exposure_count=1, clicked=0),
        ]
        summary = self.guard.evaluate_fatigue("VIS-NOCLICK", _booths(), history=history)
        self.assertEqual(summary.status_code, "ZERO_POSITIVE_CLICKS")
        self.assertGreater(
            summary.items_by_booth["B-ALLEY"].net_debias_score,
            summary.items_by_booth["B-FRONT"].net_debias_score,
        )

    def test_wal_persistence_roundtrip_reloads_visitor_exposures(self) -> None:
        history = [BoothExposureRecord("B-FRONT", display_rank=1, exposure_count=4, clicked=1)]
        self.guard.evaluate_fatigue("VIS-WAL", _booths(), history=history, persist_history=True)
        reloaded = self.guard.evaluate_fatigue("VIS-WAL", _booths(), history=None)
        self.assertEqual(reloaded.items_by_booth["B-FRONT"].exposure_count, 4)

    def test_empty_booth_list_returns_empty_booths_status(self) -> None:
        summary = self.guard.evaluate_fatigue("VIS-NONE", [], history=[])
        self.assertEqual(summary.status_code, "EMPTY_BOOTHS")
        self.assertEqual(summary.items_by_booth, {})

    def test_padding_booths_excluded_from_fatigue_map(self) -> None:
        booths = _booths() + [BoothProfile.padding_slot(0)]
        summary = self.guard.evaluate_fatigue("VIS-PAD", booths, history=[], persist_history=False)
        self.assertNotIn("PAD-0", summary.items_by_booth)


if __name__ == "__main__":
    unittest.main()
