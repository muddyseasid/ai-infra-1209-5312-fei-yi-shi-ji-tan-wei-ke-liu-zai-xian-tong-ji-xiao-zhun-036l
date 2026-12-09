"""Batch-invariant craft booth feature extraction with strict padding masking."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    BoothProfile,
    BundledBoothFeature,
    BundledFeatureBatch,
    VisitorStrollContext,
)

_HERITAGE_WEIGHTS = {
    "national": 1.0,
    "provincial": 0.72,
    "municipal": 0.45,
}


def _safe_per_sample_unit_norm(vec: Sequence[float]) -> tuple[tuple[float, ...], float]:
    """Normalize a single booth's feature vector independently of other slots."""
    cleaned = [float(x) if math.isfinite(float(x)) else 0.0 for x in vec]
    if not cleaned:
        return (), 0.0
    sq_sum = math.fsum(v * v for v in cleaned)
    norm = math.sqrt(sq_sum)
    if norm <= 1e-12:
        return tuple(0.0 for _ in cleaned), 0.0
    return tuple(round(v / norm, 8) for v in cleaned), round(norm, 8)


class BoothFeatureAssembler:
    """Extracts per-booth features strictly per sample without cross-batch contamination."""

    def assemble_single(
        self,
        booth: BoothProfile,
        context: VisitorStrollContext,
    ) -> BundledBoothFeature:
        """Assemble features for one booth; padding slots are zeroed and masked."""
        if booth.is_padding:
            return BundledBoothFeature(
                booth_id=booth.booth_id,
                craft_category=booth.craft_category,
                valid_mask=False,
                feature_l2_norm=0.0,
                normalized_features=tuple(0.0 for _ in booth.feature_vector),
                heritage_bonus=0.0,
                shelter_match=0.0,
                proximity_score=0.0,
                logits=tuple(0.0 for _ in booth.logits),
            )

        unit_vec, l2_norm = _safe_per_sample_unit_norm(booth.feature_vector)
        heritage_bonus = _HERITAGE_WEIGHTS.get(booth.heritage_tier.lower(), 0.30)
        if context.raining:
            shelter_match = 1.0 if booth.indoor_shelter else 0.15
        else:
            shelter_match = 0.85 if booth.indoor_shelter else 0.75
        if booth.zone_code == context.current_zone:
            zone_bonus = 0.25
        else:
            zone_bonus = 0.0
        walk = max(0.0, float(booth.walk_minutes))
        proximity_score = round(min(1.0, (1.0 / (1.0 + 0.12 * walk)) + zone_bonus * 0.5), 8)
        clean_logits = tuple(float(z) if math.isfinite(float(z)) else 0.0 for z in booth.logits)

        return BundledBoothFeature(
            booth_id=booth.booth_id,
            craft_category=booth.craft_category,
            valid_mask=True,
            feature_l2_norm=l2_norm,
            normalized_features=unit_vec,
            heritage_bonus=round(heritage_bonus, 6),
            shelter_match=round(shelter_match, 6),
            proximity_score=proximity_score,
            logits=clean_logits,
        )

    def assemble_batch(
        self,
        booths: Sequence[BoothProfile],
        context: VisitorStrollContext,
    ) -> BundledFeatureBatch:
        """Assemble a batch where valid slot outputs equal individual assemble_single() calls."""
        bundled = tuple(self.assemble_single(b, context) for b in booths)
        valid_count = sum(1 for item in bundled if item.valid_mask)
        padded_count = len(bundled) - valid_count
        return BundledFeatureBatch(
            visitor_id=context.visitor_id,
            items=bundled,
            valid_count=valid_count,
            padded_count=padded_count,
        )
