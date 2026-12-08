"""Public data contracts for single-pass Welford hydro-meteorological normalization."""

from __future__ import annotations

from dataclasses import dataclass, field


HYDRO_FEATURE_NAMES: tuple[str, ...] = (
    "crosswind_mps",
    "water_chop_mm",
    "buoy_drag_coeff",
)

DEFAULT_WELFORD_EPS = 1e-12


class WelfordNormError(ValueError):
    """Raised when Welford normalization receives invalid configuration or empty stats."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class WelfordFeatureStat:
    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    safe_std: float
    eps: float
    is_constant: bool
    min_value: float
    max_value: float


@dataclass(frozen=True)
class WelfordStatsSnapshot:
    stats_version: str
    ddof: int
    eps: float
    sample_count: int
    features: dict[str, WelfordFeatureStat] = field(default_factory=dict)

    def get_feature(self, name: str) -> WelfordFeatureStat:
        if name not in self.features:
            raise WelfordNormError("MISSING_FEATURE_STAT", f"Unknown feature '{name}'")
        return self.features[name]


@dataclass(frozen=True)
class NormalizedHydroSample:
    candidate_id: str
    raw_features: dict[str, float]
    z_features: dict[str, float]
    z_l2_norm: float
    constant_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormDiagnosticReport:
    sample_count: int
    constant_feature_names: tuple[str, ...]
    max_abs_z: float
    all_finite: bool
    stats_version: str
