"""Contracts for closing-countdown urgency scoring and multi-rule priority arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BoothScheduleRule:
    """Declarative scheduling rule for craft booth eligibility or urgency adjustment."""

    rule_id: str
    priority: int
    action: str
    condition_kind: str
    score_delta: float = 0.0
    reason_code: str = "SCHEDULE_RULE_APPLIED"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BoothScheduleRule:
        return cls(
            rule_id=str(raw["rule_id"]),
            priority=int(raw.get("priority", 100)),
            action=str(raw.get("action", "BOOST")),
            condition_kind=str(raw.get("condition_kind", "CLOSING_SOON")),
            score_delta=float(raw.get("score_delta", 0.0)),
            reason_code=str(raw.get("reason_code", "SCHEDULE_RULE_APPLIED")),
        )


@dataclass(frozen=True, slots=True)
class ClosingDecision:
    """Per-booth reachability verdict, sigmoid urgency boost, and rule conflict trace."""

    booth_id: str
    reachable: bool
    sigmoid_urgency: float
    net_schedule_boost: float
    winning_rule_id: str
    reason_code: str
    matched_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "reachable": self.reachable,
            "sigmoid_urgency": self.sigmoid_urgency,
            "net_schedule_boost": self.net_schedule_boost,
            "winning_rule_id": self.winning_rule_id,
            "reason_code": self.reason_code,
            "matched_rules": list(self.matched_rules),
        }


@dataclass(frozen=True)
class ClosingWindowReport:
    """Aggregated closing-window evaluation tied to active fair quota edition."""

    edition_id: str
    decisions_by_booth: dict[str, ClosingDecision]
    unreachable_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "decisions_by_booth": {k: v.to_dict() for k, v in self.decisions_by_booth.items()},
            "unreachable_ids": list(self.unreachable_ids),
        }
