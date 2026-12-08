"""Public contracts for temperature-calibrated safety ranking and OOD rejection."""

from __future__ import annotations

from dataclasses import dataclass, field


REASON_OOD_FREE_ENERGY = "OOD_FREE_ENERGY_REJECTED"
REASON_OOD_EXTREME_HYDRO = "OOD_EXTREME_HYDRO_STATE"
REASON_SAFE_ACCEPT = "SAFE_IN_DISTRIBUTION"


class SafetyRankerError(ValueError):
    """Raised when safety ranker receives invalid parameters or empty inputs."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class ClassSensitivityWeight:
    shell_class: str
    crosswind_w: float
    chop_w: float
    drag_w: float


@dataclass(frozen=True)
class SafetyRankConfig:
    config_hash: str
    temperature: float
    ood_energy_threshold: float
    ood_z_norm_limit: float
    class_weights: dict[str, ClassSensitivityWeight] = field(default_factory=dict)


@dataclass(frozen=True)
class SafetyScoreRecord:
    candidate_id: str
    lane_id: str
    sector: str
    shell_class: str
    crew_code: str
    slot_start_epoch: float
    slot_end_epoch: float
    slot_start_utc: str
    slot_end_utc: str
    raw_utility_logit: float
    readiness_logits: tuple[float, float, float, float]
    readiness_probs: tuple[float, float, float, float]
    helmholtz_free_energy: float
    calibrated_confidence: float
    selection_prob: float
    ood_rejected: bool
    ood_reason_code: str
    z_l2_norm: float
    relevance_label: int = 0


@dataclass(frozen=True)
class SafetyRankingOutput:
    query_id: str
    config_hash: str
    cache_hit: bool
    log_partition_z: float
    ranked_candidates: tuple[SafetyScoreRecord, ...]
    ood_rejected_candidates: tuple[SafetyScoreRecord, ...]
    mean_free_energy: float
