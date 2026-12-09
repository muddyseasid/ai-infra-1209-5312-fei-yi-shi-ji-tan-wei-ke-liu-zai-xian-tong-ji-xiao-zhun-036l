"""Contracts for ranking journal entries, metrics, and batch-invariance reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MarketRankMetrics:
    """Safe evaluation metrics for diversified craft fair itinerary ranking."""

    ndcg_at_k: float
    hit_rate_at_k: float
    category_entropy: float
    relevant_count: int
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ndcg_at_k": self.ndcg_at_k,
            "hit_rate_at_k": self.hit_rate_at_k,
            "category_entropy": self.category_entropy,
            "relevant_count": self.relevant_count,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class ItineraryJournalEntry:
    """Persisted WAL audit row verifying quota conservation, window spacing, and batch invariance."""

    journal_id: str
    visitor_id: str
    edition_id: str
    edition_digest: str
    quota_conserved: bool
    window_valid: bool
    batch_invariant: bool
    metrics: MarketRankMetrics
    created_at: str
    edition_version: int = 0
    accepted_at: str = ""
    batch_mode: str = "single"

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_id": self.journal_id,
            "visitor_id": self.visitor_id,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "edition_version": self.edition_version,
            "accepted_at": self.accepted_at,
            "batch_mode": self.batch_mode,
            "quota_conserved": self.quota_conserved,
            "window_valid": self.window_valid,
            "batch_invariant": self.batch_invariant,
            "metrics": self.metrics.to_dict(),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class MarketRankResult:
    """Full end-to-end itinerary rerank result with invariant verification."""

    journal_id: str
    visitor_id: str
    edition_id: str
    edition_digest: str
    quota_conserved: bool
    window_valid: bool
    batch_invariant: bool
    max_batch_score_delta: float
    metrics: MarketRankMetrics
    ranked_items: tuple[dict[str, Any], ...]
    deferred_items: tuple[dict[str, Any], ...]
    ood_rejected_ids: tuple[str, ...]
    edition_version: int = 0
    accepted_at: str = ""
    batch_mode: str = "single"
    batch_invariance_mode: str = "full"

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_id": self.journal_id,
            "visitor_id": self.visitor_id,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "edition_version": self.edition_version,
            "accepted_at": self.accepted_at,
            "batch_mode": self.batch_mode,
            "batch_invariance_mode": self.batch_invariance_mode,
            "quota_conserved": self.quota_conserved,
            "window_valid": self.window_valid,
            "batch_invariant": self.batch_invariant,
            "max_batch_score_delta": self.max_batch_score_delta,
            "metrics": self.metrics.to_dict(),
            "ranked_items": list(self.ranked_items),
            "deferred_items": list(self.deferred_items),
            "ood_rejected_ids": list(self.ood_rejected_ids),
        }
