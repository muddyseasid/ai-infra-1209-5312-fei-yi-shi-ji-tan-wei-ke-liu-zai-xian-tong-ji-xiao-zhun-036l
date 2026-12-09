"""Service facade for visitor exposure fatigue suppression and IPS debiasing."""

from __future__ import annotations

from typing import Any, Sequence

from ..booth_attr_bundler.contracts import BoothProfile
from ..core.fair_state_store import FairStateStore
from .contracts import BoothExposureRecord, FatigueDebiasSummary
from .fatigue_debiaser import (
    ExposureFatigueModel,
    load_exposures_from_wal,
    sync_exposures_to_wal,
)


class StrollRepeatGuardService:
    """Computes repeat-exposure fatigue penalties and IPS debiasing scores."""

    def __init__(self, store: FairStateStore, policy: dict[str, Any] | None = None) -> None:
        self.store = store
        cfg = (policy or {}).get("fatigue", {})
        self.model = ExposureFatigueModel(
            decay_rate=float(cfg.get("decay_rate", 0.28)),
            ips_floor=float(cfg.get("ips_floor", 0.08)),
            max_ips_boost=float(cfg.get("max_ips_boost", 2.4)),
        )

    def evaluate_fatigue(
        self,
        visitor_id: str,
        booths: Sequence[BoothProfile],
        history: Sequence[BoothExposureRecord] | None = None,
        persist_history: bool = True,
    ) -> FatigueDebiasSummary:
        if history is not None:
            records = list(history)
            if persist_history:
                sync_exposures_to_wal(self.store, visitor_id, records)
        else:
            records = load_exposures_from_wal(self.store, visitor_id)
        return self.model.evaluate(visitor_id, booths, records)

    def evaluate_from_dicts(
        self,
        visitor_id: str,
        booth_rows: Sequence[dict[str, Any]],
        history_rows: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        booths = [BoothProfile.from_dict(r) for r in booth_rows]
        hist = [BoothExposureRecord.from_dict(h) for h in history_rows] if history_rows is not None else None
        return self.evaluate_fatigue(visitor_id, booths, hist).to_dict()
