"""Service facade for craft quota registry and Hamilton slot conservation."""

from __future__ import annotations

from typing import Any

from ..core.fair_state_store import FairStateStore
from .contracts import FairQuotaEdition, HamiltonAllocationResult
from .quota_allocator import QuotaEditionRepository, hamilton_apportion


class FairQuotaRegistryService:
    """Manages versioned craft quota schedules and Hamilton slot allocations."""

    def __init__(self, store: FairStateStore) -> None:
        self.repo = QuotaEditionRepository(store)

    def allocate_hamilton(self, weights: dict[str, float], total_slots: int) -> HamiltonAllocationResult:
        return hamilton_apportion(weights, total_slots)

    def register_from_dict(
        self,
        payload: dict[str, Any],
        expected_version: int | None = None,
    ) -> FairQuotaEdition:
        return self.repo.upsert_edition(
            edition_id=str(payload["edition_id"]),
            fair_date=str(payload.get("fair_date", "2026-12-12")),
            status=str(payload.get("status", "DRAFT")),
            total_slots=int(payload.get("total_slots", 6)),
            sliding_window=int(payload.get("sliding_window", 3)),
            max_per_craft_in_window=int(payload.get("max_per_craft_in_window", 1)),
            category_weights={str(k): float(v) for k, v in payload.get("category_weights", {}).items()},
            expected_version=expected_version,
        )

    def promote_edition(self, edition_id: str, target_status: str, expected_version: int) -> FairQuotaEdition:
        return self.repo.promote_edition(edition_id, target_status, expected_version)

    def get_active_edition(self, fair_date: str | None = None) -> FairQuotaEdition | None:
        return self.repo.resolve_active(fair_date=fair_date)

    def get_edition(self, edition_id: str) -> FairQuotaEdition | None:
        return self.repo.get_edition(edition_id)

    def list_editions(self) -> list[FairQuotaEdition]:
        return self.repo.list_editions()
