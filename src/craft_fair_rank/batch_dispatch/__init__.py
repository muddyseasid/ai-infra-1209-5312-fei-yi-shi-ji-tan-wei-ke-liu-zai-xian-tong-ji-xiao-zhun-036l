"""Morning-market guide batch coalescing: deterministic mixed-batch policy + WAL audit."""

from .contracts import (
    ACTION_DISPATCH,
    ACTION_HOLD,
    DECISION_HOLD,
    DECISION_MIXED,
    DECISION_SINGLE,
    REASON_DEADLINE_FLUSH,
    REASON_MIX_FILL,
    REASON_SAME_CATEGORY_FULL,
    REASON_SINGLE_DEADLINE,
    REASON_WAIT_FILL,
    BatchMixDecision,
    GuideOrder,
)
from .mix_policy import BatchMixPolicy, decide_mixed_batch
from .service import BatchDispatchService

__all__ = [
    "BatchDispatchService",
    "BatchMixDecision",
    "BatchMixPolicy",
    "GuideOrder",
    "decide_mixed_batch",
    "ACTION_DISPATCH",
    "ACTION_HOLD",
    "DECISION_HOLD",
    "DECISION_MIXED",
    "DECISION_SINGLE",
    "REASON_DEADLINE_FLUSH",
    "REASON_MIX_FILL",
    "REASON_SAME_CATEGORY_FULL",
    "REASON_SINGLE_DEADLINE",
    "REASON_WAIT_FILL",
]
