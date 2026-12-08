"""Public data contracts and error codes for coxswain context preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


CANONICAL_SHELL_CLASSES: tuple[str, ...] = ("1x", "2x", "4-", "8+")

SHELL_CLASS_ALIASES: dict[str, str] = {
    "1x": "1x",
    "1x_scull": "1x",
    "single": "1x",
    "single_scull": "1x",
    "单人双桨": "1x",
    "2x": "2x",
    "2x_scull": "2x",
    "double": "2x",
    "double_scull": "2x",
    "双人双桨": "2x",
    "4-": "4-",
    "4_minus": "4-",
    "four": "4-",
    "coxless_four": "4-",
    "四人单桨": "4-",
    "四人无舵": "4-",
    "8+": "8+",
    "8_plus": "8+",
    "eight": "8+",
    "coxed_eight": "8+",
    "八人有舵": "8+",
    "八人单桨": "8+",
}

REASON_INVALID_SHELL_CLASS = "INVALID_SHELL_CLASS"
REASON_NON_FINITE_METRIC = "NON_FINITE_METRIC"
REASON_INVALID_BUOY_SPACING = "INVALID_BUOY_SPACING"
REASON_INVALID_TIME_WINDOW = "INVALID_TIME_WINDOW"
REASON_MISSING_REQUIRED_FIELD = "MISSING_REQUIRED_FIELD"
REASON_WIND_OUT_OF_RANGE = "WIND_OUT_OF_RANGE"
REASON_DUPLICATE_CANDIDATE_ID = "DUPLICATE_CANDIDATE_ID"

MIN_BUOY_SPACING_M = 5.0
MAX_BUOY_SPACING_M = 50.0
MAX_ABS_WIND_MPS = 35.0
MAX_WATER_CHOP_MM = 500.0
MAX_BUOY_DRAG_COEFF = 5.0


class ContextPreparationError(ValueError):
    """Raised when a query-level regatta context cannot be parsed."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class PreparedLaneCandidate:
    candidate_id: str
    lane_id: str
    sector: str
    shell_class: str
    crew_code: str
    crosswind_mps: float
    headwind_mps: float
    water_chop_mm: float
    buoy_drag_coeff: float
    buoy_spacing_m: float
    shelter_index: float
    base_affinity: float
    slot_start_epoch: float
    slot_end_epoch: float
    slot_start_utc: str
    slot_end_utc: str
    relevance_label: int = 0


@dataclass(frozen=True)
class RejectedLaneRecord:
    candidate_id: str
    lane_id: str
    reason_code: str
    detail: str
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedRegattaContext:
    query_id: str
    dispatcher_id: str
    session_label: str
    slot_start_epoch: float
    slot_end_epoch: float
    slot_start_utc: str
    slot_end_utc: str
    target_slot_count: int
    candidates: tuple[PreparedLaneCandidate, ...]
    rejected: tuple[RejectedLaneRecord, ...]
    warnings: tuple[str, ...] = ()

    @property
    def accepted_count(self) -> int:
        return len(self.candidates)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)
