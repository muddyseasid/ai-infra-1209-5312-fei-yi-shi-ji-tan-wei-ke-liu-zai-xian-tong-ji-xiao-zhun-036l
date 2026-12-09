"""Contracts for Hamilton quota allocation and versioned WAL fair schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HamiltonAllocationResult:
    """Exact integer craft slot allocation conserving total_slots."""

    total_slots: int
    allocated_slots: dict[str, int]
    remainders: dict[str, float]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "allocated_slots": dict(self.allocated_slots),
            "remainders": dict(self.remainders),
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class FairQuotaEdition:
    """Persisted craft category quota schedule and sliding-window parameters."""

    edition_id: str
    fair_date: str
    status: str
    version: int
    total_slots: int
    sliding_window: int
    max_per_craft_in_window: int
    category_weights: dict[str, float]
    allocated_slots: dict[str, int]
    edition_digest: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "fair_date": self.fair_date,
            "status": self.status,
            "version": self.version,
            "total_slots": self.total_slots,
            "sliding_window": self.sliding_window,
            "max_per_craft_in_window": self.max_per_craft_in_window,
            "category_weights": dict(self.category_weights),
            "allocated_slots": dict(self.allocated_slots),
            "edition_digest": self.edition_digest,
            "updated_at": self.updated_at,
        }
