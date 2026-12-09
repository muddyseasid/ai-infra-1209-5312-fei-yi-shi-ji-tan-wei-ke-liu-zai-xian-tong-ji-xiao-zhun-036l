"""Service facade for booth attribute bundling and padding-masked batch assembly."""

from __future__ import annotations

from typing import Any, Sequence

from .contracts import (
    BoothProfile,
    BundledBoothFeature,
    BundledFeatureBatch,
    VisitorStrollContext,
)
from .feature_assembler import BoothFeatureAssembler


class BoothAttrBundlerService:
    """Builds batch-invariant craft booth feature bundles."""

    def __init__(self) -> None:
        self.assembler = BoothFeatureAssembler()

    def bundle_batch(
        self,
        booths: Sequence[BoothProfile],
        context: VisitorStrollContext,
        pad_to: int | None = None,
    ) -> BundledFeatureBatch:
        items = list(booths)
        if pad_to is not None and len(items) < pad_to:
            logit_dim = len(items[0].logits) if items else 3
            feat_dim = len(items[0].feature_vector) if items else 4
            for idx in range(len(items), pad_to):
                items.append(BoothProfile.padding_slot(idx, logit_dim=logit_dim, feat_dim=feat_dim))
        return self.assembler.assemble_batch(items, context)

    def bundle_single(
        self,
        booth: BoothProfile,
        context: VisitorStrollContext,
    ) -> BundledBoothFeature:
        return self.assembler.assemble_single(booth, context)

    def bundle_from_dicts(
        self,
        booth_rows: Sequence[dict[str, Any]],
        context_payload: dict[str, Any],
        pad_to: int | None = None,
    ) -> dict[str, Any]:
        booths = [BoothProfile.from_dict(r) for r in booth_rows]
        ctx = VisitorStrollContext.from_dict(context_payload)
        batch = self.bundle_batch(booths, ctx, pad_to=pad_to)
        return {
            "visitor_id": batch.visitor_id,
            "valid_count": batch.valid_count,
            "padded_count": batch.padded_count,
            "items": [item.to_dict() for item in batch.items],
        }
