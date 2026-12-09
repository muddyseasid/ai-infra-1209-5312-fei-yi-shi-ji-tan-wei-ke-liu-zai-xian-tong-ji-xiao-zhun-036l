"""Contracts for temperature calibration, ECE metrics, and OOD energy rejection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CalibrationFitReport:
    """Grid-fitted temperature scaling diagnostics and Expected Calibration Error."""

    best_temperature: float
    uncalibrated_ece: float
    calibrated_ece: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class CalibratedBoothScore:
    """Calibrated visit probability and OOD energy verdict for a single booth."""

    booth_id: str
    valid_mask: bool
    calibrated_prob: float
    free_energy: float
    is_ood_rejected: bool
    rejection_reason: str
    probs_vector: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "valid_mask": self.valid_mask,
            "calibrated_prob": self.calibrated_prob,
            "free_energy": self.free_energy,
            "is_ood_rejected": self.is_ood_rejected,
            "rejection_reason": self.rejection_reason,
            "probs_vector": list(self.probs_vector),
        }


@dataclass(frozen=True)
class CalibrationBatchOutput:
    """Batch calibration output preserving mask boundaries and OOD rejection counts."""

    temperature: float
    ood_energy_cutoff: float
    scores: tuple[CalibratedBoothScore, ...]
    ood_rejected_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "ood_energy_cutoff": self.ood_energy_cutoff,
            "scores": [s.to_dict() for s in self.scores],
            "ood_rejected_ids": list(self.ood_rejected_ids),
        }
