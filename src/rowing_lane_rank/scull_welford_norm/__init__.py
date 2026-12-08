"""Single-pass Welford standardization subpackage for hydro-meteorological features."""

from rowing_lane_rank.scull_welford_norm.contracts import (
    DEFAULT_WELFORD_EPS,
    HYDRO_FEATURE_NAMES,
    NormDiagnosticReport,
    NormalizedHydroSample,
    WelfordFeatureStat,
    WelfordNormError,
    WelfordStatsSnapshot,
)
from rowing_lane_rank.scull_welford_norm.service import (
    ScullWelfordNormService,
    compute_single_feature_stats,
    standardize_scalar,
)

__all__ = [
    "DEFAULT_WELFORD_EPS",
    "HYDRO_FEATURE_NAMES",
    "NormDiagnosticReport",
    "NormalizedHydroSample",
    "ScullWelfordNormService",
    "WelfordFeatureStat",
    "WelfordNormError",
    "WelfordStatsSnapshot",
    "compute_single_feature_stats",
    "standardize_scalar",
]
