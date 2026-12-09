"""Contracts for sliding-window craft category spacing and quota reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RankedBoothItem:
    """Single booth slot in the diversified craft fair itinerary."""

    booth_id: str
    craft_category: str
    final_rank: int
    composite_score: float
    calibrated_visit_score: float
    closing_urgency_boost: float
    debias_fatigue_score: float
    window_penalty_applied: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "craft_category": self.craft_category,
            "final_rank": self.final_rank,
            "composite_score": self.composite_score,
            "calibrated_visit_score": self.calibrated_visit_score,
            "closing_urgency_boost": self.closing_urgency_boost,
            "debias_fatigue_score": self.debias_fatigue_score,
            "window_penalty_applied": self.window_penalty_applied,
        }


@dataclass(frozen=True, slots=True)
class DeferredBoothEntry:
    """Booth excluded or deferred due to OOD, unreachability, or category quota cap."""

    booth_id: str
    craft_category: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "craft_category": self.craft_category,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class SpacingRankResult:
    """Final diversified booth ranking with quota and sliding-window invariant flags."""

    edition_id: str
    edition_digest: str
    sliding_window: int
    max_per_craft_in_window: int
    quota_caps: dict[str, int]
    ranked_items: tuple[RankedBoothItem, ...]
    deferred_items: tuple[DeferredBoothEntry, ...]
    window_invariant_ok: bool
    quota_invariant_ok: bool
    edition_version: int = 0
    accepted_at: str = ""
    batch_mode: str = "single"

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "edition_version": self.edition_version,
            "accepted_at": self.accepted_at,
            "batch_mode": self.batch_mode,
            "sliding_window": self.sliding_window,
            "max_per_craft_in_window": self.max_per_craft_in_window,
            "quota_caps": dict(self.quota_caps),
            "ranked_items": [item.to_dict() for item in self.ranked_items],
            "deferred_items": [d.to_dict() for d in self.deferred_items],
            "window_invariant_ok": self.window_invariant_ok,
            "quota_invariant_ok": self.quota_invariant_ok,
        }
