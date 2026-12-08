"""Regatta safety ranking, shifted LogSumExp calibration, and OOD free-energy subpackage."""

from rowing_lane_rank.regatta_safety_ranker.contracts import (
    ClassSensitivityWeight,
    REASON_OOD_EXTREME_HYDRO,
    REASON_OOD_FREE_ENERGY,
    REASON_SAFE_ACCEPT,
    SafetyRankConfig,
    SafetyRankerError,
    SafetyRankingOutput,
    SafetyScoreRecord,
)
from rowing_lane_rank.regatta_safety_ranker.service import (
    RegattaSafetyRankerService,
    decimal_reference_softmax,
    decimal_reference_softmax_vec,
    expected_calibration_error,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "ClassSensitivityWeight",
    "REASON_OOD_EXTREME_HYDRO",
    "REASON_OOD_FREE_ENERGY",
    "REASON_SAFE_ACCEPT",
    "RegattaSafetyRankerService",
    "SafetyRankConfig",
    "SafetyRankerError",
    "SafetyRankingOutput",
    "SafetyScoreRecord",
    "decimal_reference_softmax",
    "decimal_reference_softmax_vec",
    "expected_calibration_error",
    "helmholtz_free_energy",
    "shifted_logsumexp",
    "shifted_softmax",
]
