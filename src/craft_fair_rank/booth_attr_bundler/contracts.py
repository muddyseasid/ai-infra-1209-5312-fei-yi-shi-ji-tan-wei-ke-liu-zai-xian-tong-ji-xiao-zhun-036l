"""Data contracts for booth profiles, visitor context, and padded feature batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict


class BoothPayloadDict(TypedDict, total=False):
    """Serialized booth record accepted by HTTP/CLI boundaries."""

    booth_id: str
    booth_name: str
    craft_category: str
    zone_code: str
    walk_minutes: float
    closing_in_minutes: float
    heritage_tier: str
    indoor_shelter: bool
    sold_out: bool
    logits: list[float]
    feature_vector: list[float]
    is_padding: bool


@dataclass(frozen=True, slots=True)
class BoothProfile:
    """Single intangible heritage craft booth snapshot."""

    booth_id: str
    booth_name: str
    craft_category: str
    zone_code: str
    walk_minutes: float
    closing_in_minutes: float
    heritage_tier: str
    indoor_shelter: bool
    sold_out: bool
    logits: tuple[float, ...]
    feature_vector: tuple[float, ...]
    is_padding: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BoothProfile:
        return cls(
            booth_id=str(raw.get("booth_id", "")),
            booth_name=str(raw.get("booth_name", "")),
            craft_category=str(raw.get("craft_category", "unknown")),
            zone_code=str(raw.get("zone_code", "")),
            walk_minutes=float(raw.get("walk_minutes", 5.0)),
            closing_in_minutes=float(raw.get("closing_in_minutes", 60.0)),
            heritage_tier=str(raw.get("heritage_tier", "municipal")),
            indoor_shelter=bool(raw.get("indoor_shelter", False)),
            sold_out=bool(raw.get("sold_out", False)),
            logits=tuple(float(x) for x in raw.get("logits", (0.0, 0.0, 0.0))),
            feature_vector=tuple(float(x) for x in raw.get("feature_vector", (0.5, 0.5, 0.5, 0.5))),
            is_padding=bool(raw.get("is_padding", False)),
        )

    @classmethod
    def padding_slot(cls, slot_index: int, logit_dim: int = 3, feat_dim: int = 4) -> BoothProfile:
        """Create an explicit dummy padding slot for batch-invariance verification."""
        return cls(
            booth_id=f"PAD-{slot_index}",
            booth_name="",
            craft_category="__PAD__",
            zone_code="__PAD__",
            walk_minutes=999.0,
            closing_in_minutes=0.0,
            heritage_tier="pad",
            indoor_shelter=False,
            sold_out=True,
            logits=tuple(-999.0 for _ in range(logit_dim)),
            feature_vector=tuple(1e4 for _ in range(feat_dim)),
            is_padding=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "booth_name": self.booth_name,
            "craft_category": self.craft_category,
            "zone_code": self.zone_code,
            "walk_minutes": self.walk_minutes,
            "closing_in_minutes": self.closing_in_minutes,
            "heritage_tier": self.heritage_tier,
            "indoor_shelter": self.indoor_shelter,
            "sold_out": self.sold_out,
            "logits": list(self.logits),
            "feature_vector": list(self.feature_vector),
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True, slots=True)
class VisitorStrollContext:
    """Visitor location, weather shelter preference, and ranking cutoff."""

    visitor_id: str
    current_zone: str
    raining: bool = False
    top_k: int = 6
    relevant_booth_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VisitorStrollContext:
        return cls(
            visitor_id=str(raw.get("visitor_id", "VIS-ANON")),
            current_zone=str(raw.get("current_zone", "")),
            raining=bool(raw.get("raining", False)),
            top_k=max(1, int(raw.get("top_k", 6))),
            relevant_booth_ids=tuple(str(x) for x in raw.get("relevant_booth_ids", ())),
        )


@dataclass(frozen=True, slots=True)
class BundledBoothFeature:
    """Normalized per-booth feature tuple isolated from peer/padding slots."""

    booth_id: str
    craft_category: str
    valid_mask: bool
    feature_l2_norm: float
    normalized_features: tuple[float, ...]
    heritage_bonus: float
    shelter_match: float
    proximity_score: float
    logits: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "craft_category": self.craft_category,
            "valid_mask": self.valid_mask,
            "feature_l2_norm": self.feature_l2_norm,
            "normalized_features": list(self.normalized_features),
            "heritage_bonus": self.heritage_bonus,
            "shelter_match": self.shelter_match,
            "proximity_score": self.proximity_score,
            "logits": list(self.logits),
        }


@dataclass(frozen=True, slots=True)
class BundledFeatureBatch:
    """Batch container carrying explicit per-slot validity mask."""

    visitor_id: str
    items: tuple[BundledBoothFeature, ...]
    valid_count: int
    padded_count: int

    def active_items(self) -> tuple[BundledBoothFeature, ...]:
        return tuple(item for item in self.items if item.valid_mask)
