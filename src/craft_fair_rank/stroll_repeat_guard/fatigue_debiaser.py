"""IPS position debiasing and exponential exposure fatigue decay with WAL persistence."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Sequence

from ..booth_attr_bundler.contracts import BoothProfile
from ..core.fair_state_store import FairStateStore
from .contracts import BoothExposureRecord, FatigueDebiasItem, FatigueDebiasSummary


class ExposureFatigueModel:
    """Computes clipped IPS uplift and exponential repeat-exposure decay."""

    def __init__(
        self,
        decay_rate: float = 0.28,
        ips_floor: float = 0.08,
        max_ips_boost: float = 2.4,
    ) -> None:
        self.decay_rate = max(0.0, float(decay_rate))
        self.ips_floor = max(1e-3, min(0.5, float(ips_floor)))
        self.max_ips_boost = max(1.0, float(max_ips_boost))

    def evaluate(
        self,
        visitor_id: str,
        booths: Sequence[BoothProfile],
        history: Sequence[BoothExposureRecord],
    ) -> FatigueDebiasSummary:
        valid_booths = [b for b in booths if not b.is_padding]
        if not valid_booths:
            return FatigueDebiasSummary(visitor_id=visitor_id, items_by_booth={}, status_code="EMPTY_BOOTHS")

        rank_buckets: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        by_booth: dict[str, BoothExposureRecord] = {}
        total_clicks = 0
        for rec in history:
            rank_buckets[rec.display_rank][0] += rec.clicked
            rank_buckets[rec.display_rank][1] += 1
            total_clicks += rec.clicked
            by_booth[rec.booth_id] = rec

        r1_clicks, r1_impr = rank_buckets.get(1, [0, 0])
        base_ctr = (r1_clicks / r1_impr) if (r1_impr > 0 and r1_clicks > 0) else 0.0

        results: dict[str, FatigueDebiasItem] = {}
        for booth in valid_booths:
            rec = by_booth.get(booth.booth_id)
            if rec is None:
                exp_count = 0
                ips_mult = 1.18  # Mild exploration boost for unseen alley booths
            else:
                exp_count = rec.exposure_count
                prior_prop = 1.0 / (1.0 + 0.30 * (rec.display_rank - 1))
                if total_clicks > 0 and base_ctr > 0.0:
                    c_cnt, i_cnt = rank_buckets[rec.display_rank]
                    emp = (c_cnt / i_cnt) / base_ctr if (i_cnt > 0 and c_cnt > 0) else prior_prop
                    propensity = max(self.ips_floor, min(1.0, 0.55 * emp + 0.45 * prior_prop))
                else:
                    # Safe fallback when history has zero clicks
                    propensity = max(self.ips_floor, prior_prop)
                ips_mult = min(self.max_ips_boost, max(1.0, 1.0 / propensity))

            fatigue_factor = math.exp(-self.decay_rate * exp_count)
            net_score = (ips_mult / self.max_ips_boost) * fatigue_factor
            results[booth.booth_id] = FatigueDebiasItem(
                booth_id=booth.booth_id,
                exposure_count=exp_count,
                ips_multiplier=round(ips_mult, 6),
                fatigue_factor=round(fatigue_factor, 6),
                net_debias_score=round(net_score, 6),
            )

        if not history:
            status = "EMPTY_EXPOSURE_HISTORY"
        elif total_clicks == 0:
            status = "ZERO_POSITIVE_CLICKS"
        else:
            status = "OK"
        return FatigueDebiasSummary(
            visitor_id=visitor_id,
            items_by_booth=results,
            status_code=status,
        )


def sync_exposures_to_wal(
    store: FairStateStore,
    visitor_id: str,
    records: Sequence[BoothExposureRecord],
) -> None:
    if not records:
        return
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with store.transaction() as conn:
        for rec in records:
            conn.execute(
                """
                INSERT OR REPLACE INTO booth_exposures (
                    visitor_id, booth_id, display_rank, exposure_count, clicked, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (visitor_id, rec.booth_id, rec.display_rank, rec.exposure_count, rec.clicked, now_iso),
            )


def load_exposures_from_wal(store: FairStateStore, visitor_id: str) -> list[BoothExposureRecord]:
    with store.readonly() as conn:
        rows = conn.execute(
            "SELECT booth_id, display_rank, exposure_count, clicked FROM booth_exposures WHERE visitor_id = ?",
            (visitor_id,),
        ).fetchall()
    return [
        BoothExposureRecord(
            booth_id=str(r["booth_id"]),
            display_rank=int(r["display_rank"]),
            exposure_count=int(r["exposure_count"]),
            clicked=int(r["clicked"]),
        )
        for r in rows
    ]
