"""Unit tests for market_rank_journal WAL auditing, safe metrics, and invariants."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from craft_fair_rank.market_rank_journal import MarketRankJournalService
from craft_fair_rank.market_rank_journal.invariant_auditor import compute_safe_itinerary_metrics


def _load_fair_samples() -> tuple[list[dict], dict, list[dict], list[dict]]:
    sdir = Path(__file__).resolve().parents[1] / "sample_data"
    booths_data = json.loads((sdir / "craft_fair_booths.json").read_text(encoding="utf-8"))
    sched_data = json.loads((sdir / "craft_quota_schedule.json").read_text(encoding="utf-8"))
    return (
        booths_data["booths"],
        booths_data["visitor_context"],
        booths_data["exposure_history"],
        sched_data["quota_editions"],
    )


class TestMarketRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.svc = MarketRankJournalService(db_path=str(Path(self.tmpdir.name) / "journal.db"))
        self.booths, self.ctx, self.history, self.editions = _load_fair_samples()
        self.svc.seed_quota_editions(self.editions)

    def tearDown(self) -> None:
        self.svc.close()
        self.tmpdir.cleanup()

    def test_end_to_end_itinerary_records_conserved_journal_entry(self) -> None:
        res = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history)
        self.assertTrue(res.quota_conserved)
        self.assertTrue(res.window_valid)
        self.assertTrue(res.batch_invariant)
        self.assertLess(res.max_batch_score_delta, 1e-6)
        self.assertEqual(res.metrics.status_code, "OK")
        entries = self.svc.list_journal_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["journal_id"], res.journal_id)

    def test_empty_relevant_booth_ids_emits_safe_metrics(self) -> None:
        """empty relevant_booth_ids emits EMPTY_RELEVANT_SET with zero NDCG."""
        ctx_empty = dict(self.ctx)
        ctx_empty["relevant_booth_ids"] = []
        res = self.svc.rank_itinerary(self.booths, ctx_empty, exposure_rows=self.history)
        self.assertEqual(res.metrics.status_code, "EMPTY_RELEVANT_SET")
        self.assertEqual(res.metrics.ndcg_at_k, 0.0)
        self.assertGreater(res.metrics.category_entropy, 0.0)

    def test_empty_ranked_itinerary_metric_guard(self) -> None:
        """empty ranked list with non-empty ground truth returns EMPTY_RANKED_ITINERARY."""
        m = compute_safe_itinerary_metrics([], [], ["BTH-CER-01"])
        self.assertEqual(m.status_code, "EMPTY_RANKED_ITINERARY")
        self.assertEqual(m.ndcg_at_k, 0.0)

    def test_padded_batch_16_preserves_batch_invariance_and_ranking(self) -> None:
        """rank_itinerary with pad_to_batch=16 matches unpadded itinerary."""
        r_plain = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history)
        r_pad = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history, pad_to_batch=16)
        self.assertTrue(r_pad.batch_invariant)
        self.assertEqual(
            [item["booth_id"] for item in r_plain.ranked_items],
            [item["booth_id"] for item in r_pad.ranked_items],
        )

    def test_promoting_evening_quota_edition_updates_journal_edition_digest(self) -> None:
        r_day = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history)
        self.svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=1)
        r_eve = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history)
        self.assertEqual(r_day.edition_id, "FAIR-QUOTA-DAY-V1")
        self.assertEqual(r_eve.edition_id, "FAIR-QUOTA-EVE-V2")
        self.assertNotEqual(r_day.edition_digest, r_eve.edition_digest)

    def test_unreachable_booth_woodblock_excluded_from_sample_itinerary(self) -> None:
        res = self.svc.rank_itinerary(self.booths, self.ctx, exposure_rows=self.history)
        deferred_reasons = {d["booth_id"]: d["reason_code"] for d in res.deferred_items}
        self.assertEqual(deferred_reasons["BTH-WOD-08"], "UNREACHABLE_BEFORE_CLOSING")


if __name__ == "__main__":
    unittest.main()
