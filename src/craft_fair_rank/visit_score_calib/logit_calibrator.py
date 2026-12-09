"""Max-shifted LogSumExp/Softmax, ECE temperature fitting, and energy OOD rejection."""

from __future__ import annotations

import math
from typing import Sequence

from ..booth_attr_bundler.contracts import BundledBoothFeature
from .contracts import CalibratedBoothScore, CalibrationFitReport


def logsumexp_shifted(values: Sequence[float]) -> float:
    """Max-shifted LogSumExp preventing overflow/underflow on +/-500 logits."""
    if not values:
        return 0.0
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return 0.0
    peak = max(clean)
    total = math.fsum(math.exp(v - peak) for v in clean)
    return peak + math.log(max(total, 1e-300))


def softmax_shifted(values: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Max-shifted Softmax invariant to extreme +/-500 logits."""
    if not values:
        return ()
    temp = max(float(temperature), 1e-6)
    scaled = [float(v) / temp for v in values]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return tuple(uniform for _ in scaled)
    return tuple(val / denom for val in exps)


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 5) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if not probs or len(probs) != len(labels):
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = math.fsum(probs[i] for i in indices) / len(indices)
        avg_acc = math.fsum(float(labels[i]) for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_conf - avg_acc)
    return round(ece, 8)


class TemperatureOodCalibrator:
    """Calibrates booth visit logits and rejects high-energy OOD booths."""

    def __init__(
        self,
        default_temperature: float = 1.25,
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        ood_energy_cutoff: float = -1.2,
        min_confidence: float = 0.18,
    ) -> None:
        self.default_temperature = max(0.05, float(default_temperature))
        self.temp_grid = tuple(max(0.05, float(t)) for t in temp_grid)
        self.ood_energy_cutoff = float(ood_energy_cutoff)
        self.min_confidence = float(min_confidence)

    def fit_temperature(
        self,
        samples: Sequence[tuple[Sequence[float], int]],
    ) -> CalibrationFitReport:
        """Select temperature minimizing NLL/ECE on calibration holdout pairs."""
        if not samples:
            return CalibrationFitReport(
                best_temperature=self.default_temperature,
                uncalibrated_ece=0.0,
                calibrated_ece=0.0,
                sample_count=0,
            )
        labels = [1 if int(lbl) > 0 else 0 for _, lbl in samples]
        uncal_probs = [softmax_shifted(logits, temperature=1.0)[0] for logits, _ in samples]
        uncal_ece = compute_ece(uncal_probs, labels)

        best_t = self.default_temperature
        best_score = (float("inf"), float("inf"))
        best_ece = uncal_ece
        candidates = sorted(set(self.temp_grid) | {1.0})
        for t in candidates:
            p_pos = [softmax_shifted(logits, temperature=t)[0] for logits, _ in samples]
            nll = -math.fsum(
                lbl * math.log(max(p, 1e-12)) + (1 - lbl) * math.log(max(1.0 - p, 1e-12))
                for p, lbl in zip(p_pos, labels)
            ) / len(samples)
            ece = compute_ece(p_pos, labels)
            objective = (round(ece, 10), round(nll, 10))
            if objective < best_score:
                best_score = objective
                best_t = t
                best_ece = ece

        return CalibrationFitReport(
            best_temperature=best_t,
            uncalibrated_ece=uncal_ece,
            calibrated_ece=best_ece,
            sample_count=len(samples),
        )

    def score_single(
        self,
        feature: BundledBoothFeature,
        temperature: float | None = None,
    ) -> CalibratedBoothScore:
        """Calibrate one booth independently of batch size or padding neighbors."""
        if not feature.valid_mask:
            return CalibratedBoothScore(
                booth_id=feature.booth_id,
                valid_mask=False,
                calibrated_prob=0.0,
                free_energy=0.0,
                is_ood_rejected=False,
                rejection_reason="PADDING_MASKED",
                probs_vector=(),
            )

        temp = self.default_temperature if temperature is None else max(0.05, float(temperature))
        logits = feature.logits if feature.logits else (0.0, 0.0, 0.0)
        probs = softmax_shifted(logits, temperature=temp)
        scaled_logits = [z / temp for z in logits]
        free_energy = -temp * logsumexp_shifted(scaled_logits)
        top_prob = probs[0]

        is_ood = free_energy > self.ood_energy_cutoff or feature.feature_l2_norm < 0.08
        if is_ood:
            reason = "OOD_BOOTH_REJECTED"
        elif top_prob < self.min_confidence:
            reason = "LOW_CONFIDENCE_REJECTED"
        else:
            reason = "OK"

        blended_prob = round(
            0.75 * top_prob + 0.15 * feature.heritage_bonus + 0.10 * feature.shelter_match,
            8,
        )
        return CalibratedBoothScore(
            booth_id=feature.booth_id,
            valid_mask=True,
            calibrated_prob=0.0 if is_ood else blended_prob,
            free_energy=round(free_energy, 8),
            is_ood_rejected=is_ood,
            rejection_reason=reason,
            probs_vector=tuple(round(p, 8) for p in probs),
        )
