"""Unit tests for booth_attr_bundler padding masking and batch invariance."""

from __future__ import annotations

import unittest

from craft_fair_rank.booth_attr_bundler import (
    BoothAttrBundlerService,
    BoothProfile,
    VisitorStrollContext,
)


def _sample_booths() -> list[BoothProfile]:
    return [
        BoothProfile(
            booth_id="B1",
            booth_name="青瓷工坊",
            craft_category="ceramic",
            zone_code="EAST",
            walk_minutes=4.0,
            closing_in_minutes=35.0,
            heritage_tier="national",
            indoor_shelter=True,
            sold_out=False,
            logits=(2.6, 0.5, -0.8),
            feature_vector=(0.9, 0.8, 0.7, 0.6),
        ),
        BoothProfile(
            booth_id="B2",
            booth_name="扎染小摊",
            craft_category="tie_dye",
            zone_code="WEST",
            walk_minutes=8.0,
            closing_in_minutes=70.0,
            heritage_tier="provincial",
            indoor_shelter=False,
            sold_out=False,
            logits=(1.8, 0.4, -0.5),
            feature_vector=(0.6, 0.5, 0.4, 0.3),
        ),
    ]


class TestBoothAttrBundler(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BoothAttrBundlerService()
        self.ctx = VisitorStrollContext(visitor_id="VIS-1", current_zone="EAST", raining=True, top_k=4)

    def test_batch_one_equals_padded_batch_outputs_within_1e6(self) -> None:
        """batch=1 feature assembly matches padded batch=10 exactly."""
        booths = _sample_booths()
        single_b1 = self.svc.bundle_single(booths[0], self.ctx)
        padded = self.svc.bundle_batch(booths, self.ctx, pad_to=10)
        self.assertEqual(padded.valid_count, 2)
        self.assertEqual(padded.padded_count, 8)
        batch_b1 = padded.items[0]
        self.assertTrue(batch_b1.valid_mask)
        self.assertAlmostEqual(single_b1.feature_l2_norm, batch_b1.feature_l2_norm, places=7)
        self.assertAlmostEqual(single_b1.proximity_score, batch_b1.proximity_score, places=7)
        self.assertEqual(single_b1.normalized_features, batch_b1.normalized_features)

    def test_padding_slots_carry_false_valid_mask_and_zero_values(self) -> None:
        """padding slots are explicitly masked out with zeroed feature outputs."""
        booths = _sample_booths()
        padded = self.svc.bundle_batch(booths, self.ctx, pad_to=6)
        for pad_item in padded.items[2:]:
            self.assertFalse(pad_item.valid_mask)
            self.assertEqual(pad_item.feature_l2_norm, 0.0)
            self.assertEqual(pad_item.heritage_bonus, 0.0)
            self.assertTrue(all(v == 0.0 for v in pad_item.normalized_features))

    def test_rain_context_penalizes_outdoor_booth_shelter_match(self) -> None:
        booths = _sample_booths()
        batch = self.svc.bundle_batch(booths, self.ctx)
        self.assertGreater(batch.items[0].shelter_match, batch.items[1].shelter_match)

    def test_non_finite_feature_values_sanitized_to_zero(self) -> None:
        dirty = BoothProfile(
            booth_id="B-DIRTY",
            booth_name="异常特征",
            craft_category="ceramic",
            zone_code="EAST",
            walk_minutes=3.0,
            closing_in_minutes=40.0,
            heritage_tier="municipal",
            indoor_shelter=True,
            sold_out=False,
            logits=(float("nan"), 1.0, 0.0),
            feature_vector=(float("inf"), 3.0, 4.0, 0.0),
        )
        res = self.svc.bundle_single(dirty, self.ctx)
        self.assertAlmostEqual(res.feature_l2_norm, 5.0, places=6)
        self.assertEqual(res.logits[0], 0.0)

    def test_zero_feature_vector_handled_without_division_by_zero(self) -> None:
        zero_b = BoothProfile("B-Z", "Zero", "ceramic", "EAST", 5.0, 40.0, "municipal", True, False, (0.0, 0.0), (0.0, 0.0, 0.0))
        res = self.svc.bundle_single(zero_b, self.ctx)
        self.assertEqual(res.feature_l2_norm, 0.0)
        self.assertEqual(res.normalized_features, (0.0, 0.0, 0.0))

    def test_bundle_from_dicts_returns_serializable_counts(self) -> None:
        raw = [b.to_dict() for b in _sample_booths()]
        out = self.svc.bundle_from_dicts(raw, {"visitor_id": "VIS-D", "current_zone": "EAST"}, pad_to=5)
        self.assertEqual(out["valid_count"], 2)
        self.assertEqual(out["padded_count"], 3)


if __name__ == "__main__":
    unittest.main()
