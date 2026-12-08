"""Public contracts for shell-class diversification and Hamilton quota allocation."""

from __future__ import annotations

from dataclasses import dataclass, field


CANONICAL_SHELLS: tuple[str, ...] = ("1x", "2x", "4-", "8+")


class ShellDiversityError(ValueError):
    """Raised when quota ratios or diversification constraints are invalid."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class QuotaAllocationPlan:
    requested_slots: int
    effective_slots: int
    allocated_by_shell: dict[str, int]
    available_by_shell: dict[str, int]
    exact_quotas: dict[str, float]
    remainders: dict[str, float]
    conservation_verified: bool


@dataclass(frozen=True)
class DiversifiedSlotItem:
    rank_position: int
    candidate_id: str
    lane_id: str
    sector: str
    shell_class: str
    crew_code: str
    slot_start_epoch: float
    slot_end_epoch: float
    slot_start_utc: str
    slot_end_utc: str
    base_selection_prob: float
    diversity_adjusted_score: float
    streak_penalty_applied: float
    quota_satisfied: bool
    relevance_label: int = 0


@dataclass(frozen=True)
class ShellMixResult:
    query_id: str
    items: tuple[DiversifiedSlotItem, ...]
    overflow_pool: tuple[DiversifiedSlotItem, ...]
    quota_plan: QuotaAllocationPlan
    max_consecutive_observed: int
    shell_ild: float
    dropped_count: int = 0
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
