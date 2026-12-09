"""Service facade for visit score calibration and OOD energy gating."""

from __future__ import annotations

from typing import Any, Sequence

from ..booth_attr_bundler.contracts import BundledBoothFeature, BundledFeatureBatch
from .contracts import CalibratedBoothScore, CalibrationBatchOutput, CalibrationFitReport
from .logit_calibrator import TemperatureOodCalibrator, logsumexp_shifted, softmax_shifted


class VisitScoreCalibService:
    """Provides temperature fitting, stable softmax calibration, and OOD rejection."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("calibration", {})
        self.calibrator = TemperatureOodCalibrator(
            default_temperature=float(cfg.get("default_temperature", 1.25)),
            temp_grid=cfg.get("temp_grid", (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)),
            ood_energy_cutoff=float(cfg.get("ood_energy_cutoff", -1.2)),
            min_confidence=float(cfg.get("min_confidence", 0.18)),
        )

    def fit_temperature(self, calibration_rows: Sequence[dict[str, Any]]) -> CalibrationFitReport:
        pairs = [(row["logits"], int(row["label"])) for row in calibration_rows]
        return self.calibrator.fit_temperature(pairs)

    def calibrate_batch(
        self,
        batch: BundledFeatureBatch,
        temperature: float | None = None,
    ) -> CalibrationBatchOutput:
        eff_t = self.calibrator.default_temperature if temperature is None else max(0.05, float(temperature))
        scores = tuple(self.calibrator.score_single(item, temperature=eff_t) for item in batch.items)
        rejected = tuple(s.booth_id for s in scores if s.valid_mask and s.is_ood_rejected)
        return CalibrationBatchOutput(
            temperature=eff_t,
            ood_energy_cutoff=self.calibrator.ood_energy_cutoff,
            scores=scores,
            ood_rejected_ids=rejected,
        )

    def calibrate_single(
        self,
        feature: BundledBoothFeature,
        temperature: float | None = None,
    ) -> CalibratedBoothScore:
        return self.calibrator.score_single(feature, temperature=temperature)

    def extreme_logit_probe(self, logits: Sequence[float], temperature: float = 1.0) -> dict[str, Any]:
        return {
            "logsumexp": logsumexp_shifted(logits),
            "probs": list(softmax_shifted(logits, temperature=temperature)),
        }
