"""Sigmoid closing-countdown urgency curve and priority-ordered rule arbitration."""

from __future__ import annotations

import math
from typing import Sequence

from ..booth_attr_bundler.contracts import BoothProfile, VisitorStrollContext
from .contracts import BoothScheduleRule, ClosingDecision, ClosingWindowReport

DEFAULT_FAIR_RULES: tuple[BoothScheduleRule, ...] = (
    BoothScheduleRule("RULE-SOLDOUT-DROP", 5, "BLOCK", "SOLD_OUT", 0.0, "BOOTH_CLOSED_OR_SOLDOUT"),
    BoothScheduleRule("RULE-UNREACHABLE-DROP", 10, "BLOCK", "UNREACHABLE", 0.0, "UNREACHABLE_BEFORE_CLOSING"),
    BoothScheduleRule("RULE-NATIONAL-SPOTLIGHT", 20, "BOOST", "NATIONAL_HERITAGE", 0.14, "HERITAGE_SPOTLIGHT"),
    BoothScheduleRule("RULE-RAIN-SHELTER", 30, "BOOST", "RAIN_INDOOR", 0.12, "RAIN_SHELTER_PREF"),
    BoothScheduleRule("RULE-CLOSING-URGENCY", 40, "BOOST", "CLOSING_WITHIN_60", 0.10, "CLOSING_WINDOW_BOOST"),
)


def sigmoid_urgency(closing_in_min: float, midpoint_min: float = 45.0, steepness: float = 0.10) -> float:
    """Compute numerically stable sigmoid closing urgency in (0, 1)."""
    z = steepness * (midpoint_min - float(closing_in_min))
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _rule_matches(
    rule: BoothScheduleRule,
    booth: BoothProfile,
    ctx: VisitorStrollContext,
    buffer_min: float,
) -> bool:
    kind = rule.condition_kind.upper()
    if kind == "SOLD_OUT":
        return booth.sold_out or booth.closing_in_minutes <= 0.0
    if kind == "UNREACHABLE":
        return booth.closing_in_minutes < (booth.walk_minutes + buffer_min)
    if kind == "NATIONAL_HERITAGE":
        return booth.heritage_tier.lower() == "national"
    if kind == "RAIN_INDOOR":
        return ctx.raining and booth.indoor_shelter
    if kind == "CLOSING_WITHIN_60":
        return 0.0 < booth.closing_in_minutes <= 60.0
    return False


class ClosingWindowEvaluator:
    """Evaluates booth reachability and resolves overlapping rules deterministically."""

    def __init__(
        self,
        midpoint_min: float = 45.0,
        steepness: float = 0.10,
        max_uplift: float = 0.35,
        min_browse_buffer_min: float = 10.0,
    ) -> None:
        self.midpoint_min = float(midpoint_min)
        self.steepness = float(steepness)
        self.max_uplift = float(max_uplift)
        self.min_browse_buffer_min = float(min_browse_buffer_min)

    def evaluate(
        self,
        edition_id: str,
        booths: Sequence[BoothProfile],
        context: VisitorStrollContext,
        rules: Sequence[BoothScheduleRule] | None = None,
    ) -> ClosingWindowReport:
        active_rules = sorted(
            rules if rules is not None else DEFAULT_FAIR_RULES,
            key=lambda r: (r.priority, r.rule_id),
        )
        decisions: dict[str, ClosingDecision] = {}
        unreachable: list[str] = []

        for booth in booths:
            if booth.is_padding:
                continue
            matched = [r for r in active_rules if _rule_matches(r, booth, context, self.min_browse_buffer_min)]
            sig = sigmoid_urgency(booth.closing_in_minutes, self.midpoint_min, self.steepness)

            if not matched:
                decisions[booth.booth_id] = ClosingDecision(
                    booth_id=booth.booth_id,
                    reachable=True,
                    sigmoid_urgency=round(sig, 6),
                    net_schedule_boost=round(self.max_uplift * sig, 6),
                    winning_rule_id="NONE",
                    reason_code="OK",
                    matched_rules=(),
                )
                continue

            winner = matched[0]
            if winner.action.upper() == "BLOCK":
                unreachable.append(booth.booth_id)
                decisions[booth.booth_id] = ClosingDecision(
                    booth_id=booth.booth_id,
                    reachable=False,
                    sigmoid_urgency=0.0,
                    net_schedule_boost=0.0,
                    winning_rule_id=winner.rule_id,
                    reason_code=winner.reason_code,
                    matched_rules=tuple(r.rule_id for r in matched),
                )
                continue

            rule_bonus = sum(r.score_delta for r in matched if r.action.upper() == "BOOST")
            total_boost = min(0.75, self.max_uplift * sig + rule_bonus)
            decisions[booth.booth_id] = ClosingDecision(
                booth_id=booth.booth_id,
                reachable=True,
                sigmoid_urgency=round(sig, 6),
                net_schedule_boost=round(total_boost, 6),
                winning_rule_id=winner.rule_id,
                reason_code=winner.reason_code,
                matched_rules=tuple(r.rule_id for r in matched),
            )

        return ClosingWindowReport(
            edition_id=edition_id,
            decisions_by_booth=decisions,
            unreachable_ids=tuple(unreachable),
        )
