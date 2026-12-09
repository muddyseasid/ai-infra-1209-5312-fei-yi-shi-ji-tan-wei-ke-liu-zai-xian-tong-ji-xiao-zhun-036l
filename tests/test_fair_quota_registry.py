"""Unit tests for fair_quota_registry Hamilton conservation and CAS locking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from craft_fair_rank.core import FairStateStore, QuotaVersionConflict
from craft_fair_rank.fair_quota_registry import FairQuotaRegistryService


class TestFairQuotaRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FairStateStore(Path(self.tmpdir.name) / "quota.db")
        self.svc = FairQuotaRegistryService(self.store)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_hamilton_apportionment_conserves_exact_total_slots(self) -> None:
        """fractional weights apportion into integers summing strictly to total_slots."""
        weights = {"ceramic": 0.333, "lacquer": 0.333, "tie_dye": 0.167, "paper_cut": 0.167}
        for total in (1, 5, 7, 11, 23):
            alloc = self.svc.allocate_hamilton(weights, total)
            self.assertTrue(alloc.conserved)
            self.assertEqual(sum(alloc.allocated_slots.values()), total)

    def test_hamilton_tie_breaking_deterministic_by_category_name(self) -> None:
        """equal remainders assign extra slots deterministically by category name."""
        alloc = self.svc.allocate_hamilton({"lacquer": 0.5, "ceramic": 0.5}, 3)
        self.assertEqual(alloc.allocated_slots["ceramic"], 2)
        self.assertEqual(alloc.allocated_slots["lacquer"], 1)

    def test_cas_optimistic_lock_rejects_stale_promotion(self) -> None:
        """stale expected_version raises QuotaVersionConflict without mutating WAL."""
        ed = self.svc.register_from_dict(
            {
                "edition_id": "Q-V1",
                "fair_date": "2026-12-12",
                "status": "STAGED",
                "total_slots": 6,
                "category_weights": {"ceramic": 0.5, "lacquer": 0.5},
            }
        )
        promoted = self.svc.promote_edition("Q-V1", "ACTIVE", expected_version=ed.version)
        self.assertEqual(promoted.version, 2)
        self.assertEqual(promoted.status, "ACTIVE")

        with self.assertRaises(QuotaVersionConflict):
            self.svc.promote_edition("Q-V1", "ARCHIVED", expected_version=1)
        stored = self.svc.get_edition("Q-V1")
        assert stored is not None
        self.assertEqual(stored.status, "ACTIVE")

    def test_promoting_new_active_edition_archives_previous_active(self) -> None:
        self.svc.register_from_dict(
            {
                "edition_id": "Q-OLD",
                "fair_date": "2026-12-12",
                "status": "ACTIVE",
                "total_slots": 6,
                "category_weights": {"ceramic": 1.0},
            }
        )
        self.svc.register_from_dict(
            {
                "edition_id": "Q-NEW",
                "fair_date": "2026-12-12",
                "status": "STAGED",
                "total_slots": 6,
                "category_weights": {"lacquer": 1.0},
            }
        )
        self.svc.promote_edition("Q-NEW", "ACTIVE", expected_version=1)
        old = self.svc.get_edition("Q-OLD")
        active = self.svc.get_active_edition("2026-12-12")
        assert old is not None and active is not None
        self.assertEqual(old.status, "ARCHIVED")
        self.assertEqual(active.edition_id, "Q-NEW")

    def test_stale_upsert_version_rejected(self) -> None:
        """updating existing quota edition with wrong expected_version fails."""
        self.svc.register_from_dict(
            {
                "edition_id": "Q-UPD",
                "fair_date": "2026-12-12",
                "status": "DRAFT",
                "total_slots": 4,
                "category_weights": {"ceramic": 0.5, "lacquer": 0.5},
            }
        )
        with self.assertRaises(QuotaVersionConflict):
            self.svc.register_from_dict(
                {
                    "edition_id": "Q-UPD",
                    "fair_date": "2026-12-12",
                    "status": "DRAFT",
                    "total_slots": 8,
                    "category_weights": {"ceramic": 0.5, "lacquer": 0.5},
                },
                expected_version=7,
            )

    def test_zero_weights_fall_back_to_uniform_hamilton_split(self) -> None:
        alloc = self.svc.allocate_hamilton({"ceramic": 0.0, "lacquer": 0.0}, 5)
        self.assertTrue(alloc.conserved)
        self.assertEqual(sum(alloc.allocated_slots.values()), 5)


if __name__ == "__main__":
    unittest.main()
