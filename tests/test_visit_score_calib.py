"""Unit tests for visit_score_calib temperature scaling, OOD rejection, and batch invariance."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, getcontext

from craft_fair_rank.booth_attr_bundler import (
    BoothAttrBundlerService,
    BoothProfile,
    VisitorStrollContext,
)
from craft_fair_rank.visit_score_calib import VisitScoreCalibService
from craft_fair_rank.visit_score_calib.logit_calibrator import logsumexp_shifted, softmax_shifted


class TestVisitScoreCalib(unittest.TestCase):
    def setUp(self) -> None:
        self.bundler = BoothAttrBundlerService()
        self.calib = VisitScoreCalibService()
        self.ctx = VisitorStrollContext("VIS-C", "EAST", raining=False)

    def test_extreme_logits_500_match_decimal_oracle_without_nan(self) -> None:
        """+/-500 logits remain finite and match 50-digit Decimal within 1e-6."""
        logits = [-500.0, -150.0, 0.0, 300.0, 500.0]
        lse = logsumexp_shifted(logits)
        probs = softmax_shifted(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        getcontext().prec = 50
        m = Decimal("500")
        oracle = float(m + sum((Decimal(str(x)) - m).exp() for x in logits).ln())
        self.assertLess(abs(lse - oracle), 1e-6)

    def test_temperature_calibration_reduces_ece_and_rejects_ood(self) -> None:
        """fitted temperature improves ECE and flat/noisy OOD booth triggers rejection."""
        samples = [
            {"logits": [5.0, -1.0, -2.0], "label": 1},
            {"logits": [3.0, 0.2, -0.5], "label": 0},
            {"logits": [2.8, 0.3, -0.6], "label": 0},
            {"logits": [4.5, -0.5, -1.5], "label": 1},
            {"logits": [2.5, 0.4, -0.5], "label": 0},
        ]
        fit = self.calib.fit_temperature(samples)
        self.assertLess(fit.calibrated_ece, fit.uncalibrated_ece)

        in_dist = BoothProfile("B-ID", "青瓷", "ceramic", "EAST", 4.0, 40.0, "national", True, False, (2.9, 0.3, -0.8), (0.9, 0.8, 0.7))
        ood_noise = BoothProfile("B-OOD", "噪声", "unknown", "GATE", 5.0, 40.0, "municipal", False, False, (0.04, 0.03, 0.02), (0.01, -0.01, 0.0))
        batch = self.bundler.bundle_batch([in_dist, ood_noise], self.ctx)
        out = self.calib.calibrate_batch(batch, temperature=fit.best_temperature)
        self.assertFalse(out.scores[0].is_ood_rejected)
        self.assertTrue(out.scores[1].is_ood_rejected)
        self.assertEqual(out.scores[1].rejection_reason, "OOD_BOOTH_REJECTED")
        self.assertIn("B-OOD", out.ood_rejected_ids)

    def test_batch_one_vs_padded_batch_calibration_invariance(self) -> None:
        """calibrating batch=1 equals calibrating padded batch=8 within 1e-6."""
        b = BoothProfile("B-INV", "大漆", "lacquer", "SOUTH", 5.0, 30.0, "national", True, False, (2.4, 0.5, -0.6), (0.85, 0.8, 0.75))
        single_feat = self.bundler.bundle_single(b, self.ctx)
        single_score = self.calib.calibrate_single(single_feat)

        padded_batch = self.bundler.bundle_batch([b], self.ctx, pad_to=8)
        batch_out = self.calib.calibrate_batch(padded_batch)
        self.assertLess(abs(single_score.calibrated_prob - batch_out.scores[0].calibrated_prob), 1e-6)
        self.assertAlmostEqual(single_score.free_energy, batch_out.scores[0].free_energy, places=7)

    def test_padding_slots_ignored_in_ood_rejection_list(self) -> None:
        b = BoothProfile("B-OK", "剪纸", "paper_cut", "NORTH", 3.0, 25.0, "national", True, False, (2.5, 0.2, -0.7), (0.8, 0.7, 0.6))
        padded = self.bundler.bundle_batch([b], self.ctx, pad_to=5)
        out = self.calib.calibrate_batch(padded)
        self.assertEqual(out.ood_rejected_ids, ())
        self.assertEqual(out.scores[3].rejection_reason, "PADDING_MASKED")

    def test_empty_calibration_samples_falls_back_to_default_temperature(self) -> None:
        fit = self.calib.fit_temperature([])
        self.assertEqual(fit.sample_count, 0)
        self.assertEqual(fit.best_temperature, self.calib.calibrator.default_temperature)

    def test_extreme_negative_logits_uniform_softmax(self) -> None:
        """all -500 logits normalize cleanly without zero-division NaN."""
        res = self.calib.extreme_logit_probe([-500.0, -500.0, -500.0])
        self.assertAlmostEqual(sum(res["probs"]), 1.0, places=9)
        self.assertAlmostEqual(res["probs"][0], 1.0 / 3.0, places=9)


if __name__ == "__main__":
    unittest.main()
