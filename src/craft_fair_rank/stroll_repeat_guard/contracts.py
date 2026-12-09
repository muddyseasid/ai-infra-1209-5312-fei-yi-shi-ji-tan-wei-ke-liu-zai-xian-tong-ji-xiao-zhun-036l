"""Contracts for visitor booth exposure logs and fatigue debiasing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BoothExposureRecord:
    """Recorded impression and repeat-exposure state for a booth."""

    booth_id: str
    display_rank: int
    exposure_count: int
    clicked: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BoothExposureRecord:
        return cls(
            booth_id=str(raw["booth_id"]),
            display_rank=max(1, int(raw.get("display_rank", 1))),
            exposure_count=max(0, int(raw.get("exposure_count", 0))),
            clicked=1 if int(raw.get("clicked", 0)) > 0 else 0,
        )


@dataclass(frozen=True, slots=True)
class FatigueDebiasItem:
    """Combined IPS uplift and repeat-exposure fatigue penalty for one booth."""

    booth_id: str
    exposure_count: int
    ips_multiplier: float
    fatigue_factor: float
    net_debias_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "exposure_count": self.exposure_count,
            "ips_multiplier": self.ips_multiplier,
            "fatigue_factor": self.fatigue_factor,
            "net_debias_score": self.net_debias_score,
        }


@dataclass(frozen=True)
class FatigueDebiasSummary:
    """Batch-level exposure fatigue and IPS calibration result."""

    visitor_id: str
    items_by_booth: dict[str, FatigueDebiasItem]
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "visitor_id": self.visitor_id,
            "items_by_booth": {k: v.to_dict() for k, v in self.items_by_booth.items()},
            "status_code": self.status_code,
        }
