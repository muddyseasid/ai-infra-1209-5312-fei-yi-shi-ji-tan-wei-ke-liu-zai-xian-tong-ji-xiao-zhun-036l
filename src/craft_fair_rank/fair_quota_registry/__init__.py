"""Craft quota WAL registry and Hamilton largest-remainder conservation allocator."""

from .contracts import (
    FairQuotaEdition,
    HamiltonAllocationResult,
)
from .service import FairQuotaRegistryService

__all__ = [
    "FairQuotaEdition",
    "FairQuotaRegistryService",
    "HamiltonAllocationResult",
]
