"""Itinerary metric evaluator, batch-invariance auditor, and WAL journal store."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Sequence

from ..core.fair_state_store import FairStateStore
from ..craft_spacing_opt.contracts import SpacingRankResult
from .contracts import ItineraryJournalEntry, MarketRankMetrics


def compute_safe_itinerary_metrics(
    ranked_booth_ids: Sequence[str],
    ranked_categories: Sequence[str],
    relevant_booth_ids: Sequence[str],
) -> MarketRankMetrics:
    """Compute NDCG, hit-rate, and Shannon entropy safely on empty relevant sets."""
    if ranked_categories:
        counts = Counter(ranked_categories)
        total = len(ranked_categories)
        entropy = -math.fsum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
    else:
        entropy = 0.0

    rel_set = {str(x) for x in relevant_booth_ids if str(x)}
    if not rel_set:
        return MarketRankMetrics(
            ndcg_at_k=0.0,
            hit_rate_at_k=0.0,
            category_entropy=round(entropy, 6),
            relevant_count=0,
            status_code="EMPTY_RELEVANT_SET",
        )
    if not ranked_booth_ids:
        return MarketRankMetrics(
            ndcg_at_k=0.0,
            hit_rate_at_k=0.0,
            category_entropy=0.0,
            relevant_count=len(rel_set),
            status_code="EMPTY_RANKED_ITINERARY",
        )

    hits = sum(1 for bid in ranked_booth_ids if bid in rel_set)
    hit_rate = hits / len(rel_set)
    dcg = math.fsum(
        1.0 / math.log2(idx + 2)
        for idx, bid in enumerate(ranked_booth_ids)
        if bid in rel_set
    )
    idcg = math.fsum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), len(ranked_booth_ids))))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return MarketRankMetrics(
        ndcg_at_k=round(ndcg, 6),
        hit_rate_at_k=round(hit_rate, 6),
        category_entropy=round(entropy, 6),
        relevant_count=len(rel_set),
        status_code="OK",
    )


class RankInvariantAuditor:
    """Audits spacing/quota conservation invariants and stores WAL rank journals."""

    def __init__(self, store: FairStateStore) -> None:
        self.store = store

    def record_itinerary(
        self,
        visitor_id: str,
        spacing_result: SpacingRankResult,
        relevant_booth_ids: Sequence[str],
        batch_invariant: bool,
        quota_conserved: bool,
        dispatch_decision_id: str = "",
    ) -> ItineraryJournalEntry:
        ranked_ids = [item.booth_id for item in spacing_result.ranked_items]
        ranked_cats = [item.craft_category for item in spacing_result.ranked_items]
        metrics = compute_safe_itinerary_metrics(ranked_ids, ranked_cats, relevant_booth_ids)

        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        accepted_at = spacing_result.accepted_at or now_iso
        digest_seed = f"{visitor_id}:{spacing_result.edition_id}:{spacing_result.edition_digest}:{','.join(ranked_ids)}:{now_iso}"
        journal_id = "JRN-" + hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:12].upper()

        with self.store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO rank_journal (
                    journal_id, visitor_id, edition_id, edition_digest,
                    quota_conserved, window_valid, batch_invariant,
                    metrics_json, itinerary_json, created_at,
                    edition_version, accepted_at, batch_mode, dispatch_decision_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    journal_id,
                    visitor_id,
                    spacing_result.edition_id,
                    spacing_result.edition_digest,
                    1 if (quota_conserved and spacing_result.quota_invariant_ok) else 0,
                    1 if spacing_result.window_invariant_ok else 0,
                    1 if batch_invariant else 0,
                    json.dumps(metrics.to_dict(), sort_keys=True, ensure_ascii=False),
                    json.dumps(spacing_result.to_dict(), sort_keys=True, ensure_ascii=False),
                    now_iso,
                    int(spacing_result.edition_version),
                    accepted_at,
                    spacing_result.batch_mode or "single",
                    dispatch_decision_id,
                ),
            )

        return ItineraryJournalEntry(
            journal_id=journal_id,
            visitor_id=visitor_id,
            edition_id=spacing_result.edition_id,
            edition_digest=spacing_result.edition_digest,
            quota_conserved=quota_conserved and spacing_result.quota_invariant_ok,
            window_valid=spacing_result.window_invariant_ok,
            batch_invariant=batch_invariant,
            metrics=metrics,
            created_at=now_iso,
            edition_version=int(spacing_result.edition_version),
            accepted_at=accepted_at,
            batch_mode=spacing_result.batch_mode or "single",
        )

    def fetch_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.store.readonly() as conn:
            rows = conn.execute(
                """
                SELECT journal_id, visitor_id, edition_id, edition_digest,
                       quota_conserved, window_valid, batch_invariant,
                       metrics_json, created_at,
                       edition_version, accepted_at, batch_mode, dispatch_decision_id
                  FROM rank_journal
                 ORDER BY rowid DESC
                 LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "journal_id": str(r["journal_id"]),
                "visitor_id": str(r["visitor_id"]),
                "edition_id": str(r["edition_id"]),
                "edition_digest": str(r["edition_digest"]),
                "edition_version": int(r["edition_version"]),
                "accepted_at": str(r["accepted_at"]),
                "batch_mode": str(r["batch_mode"]),
                "dispatch_decision_id": str(r["dispatch_decision_id"] or ""),
                "quota_conserved": bool(r["quota_conserved"]),
                "window_valid": bool(r["window_valid"]),
                "batch_invariant": bool(r["batch_invariant"]),
                "metrics": json.loads(str(r["metrics_json"])),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def fetch_entry_detail(self, journal_id: str) -> dict[str, Any] | None:
        """Return one audit row including the full serialized itinerary (list↔audit对账)."""
        with self.store.readonly() as conn:
            row = conn.execute(
                "SELECT * FROM rank_journal WHERE journal_id = ?",
                (str(journal_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "journal_id": str(row["journal_id"]),
            "visitor_id": str(row["visitor_id"]),
            "edition_id": str(row["edition_id"]),
            "edition_digest": str(row["edition_digest"]),
            "edition_version": int(row["edition_version"]),
            "accepted_at": str(row["accepted_at"]),
            "batch_mode": str(row["batch_mode"]),
            "dispatch_decision_id": str(row["dispatch_decision_id"] or ""),
            "quota_conserved": bool(row["quota_conserved"]),
            "window_valid": bool(row["window_valid"]),
            "batch_invariant": bool(row["batch_invariant"]),
            "metrics": json.loads(str(row["metrics_json"])),
            "itinerary": json.loads(str(row["itinerary_json"])),
            "created_at": str(row["created_at"]),
        }
