"""Public contracts for half-open UTC algae-harvester maintenance exclusion."""

from __future__ import annotations

from dataclasses import dataclass, field


REASON_ALGAE_MAINT_OVERLAP = "ALGAE_MAINT_OVERLAP"
REASON_BUOY_MAINT_OVERLAP = "BUOY_MAINT_OVERLAP"
REASON_INVALID_MAINT_WINDOW = "INVALID_MAINT_WINDOW"


class AlgaeMaintError(ValueError):
    """Raised when maintenance window parsing or reranking encounters fatal input."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class MaintenanceWindowSpec:
    window_id: str
    lane_id: str
    maint_kind: str
    maint_start_epoch: float
    maint_end_epoch: float
    maint_start_utc: str
    maint_end_utc: str
    harvester_vessel: str


@dataclass(frozen=True)
class InvalidMaintenanceWindow:
    window_id: str
    lane_id: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class ExcludedMaintenanceLane:
    candidate_id: str
    lane_id: str
    shell_class: str
    slot_start_utc: str
    slot_end_utc: str
    window_id: str
    maint_kind: str
    maint_start_utc: str
    maint_end_utc: str
    reason_code: str


@dataclass(frozen=True)
class FinalScheduledLane:
    final_rank: int
    candidate_id: str
    lane_id: str
    sector: str
    shell_class: str
    crew_code: str
    slot_start_epoch: float
    slot_end_epoch: float
    slot_start_utc: str
    slot_end_utc: str
    diversity_adjusted_score: float
    base_selection_prob: float
    relevance_label: int = 0


@dataclass(frozen=True)
class AlgaeRerankResult:
    query_id: str
    config_hash: str
    cache_hit: bool
    scheduled_lanes: tuple[FinalScheduledLane, ...]
    excluded_lanes: tuple[ExcludedMaintenanceLane, ...]
    invalid_windows: tuple[InvalidMaintenanceWindow, ...]
    active_window_count: int
    merged_maint_seconds_by_lane: dict[str, float] = field(default_factory=dict)
