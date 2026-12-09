"""Public contracts for training-batch admission rosters and content-addressed baseline versions.

Domain story
------------
After a rain event the whole lake's wind/wave state shifts upward.  A baseline fitted on
calm-season buoy readings would flag every light-boat (``1x``) lane as dangerous.  At the
same time a single shallow-shore light-boat lane carries a *local* anomaly; refitting one
lake-wide mean/variance on the raw day's observations would absorb that anomaly and
"whitewash" the lane.

This subpackage therefore implements a robust, lane-aware batch gate:

* observations are parsed, validated and content-deduplicated (reruns / duplicate re-uploads
  never double count);
* a lake-wide robust consensus (median + Gaussian-consistent MAD, with IQR / mean-absolute
  fallback) tracks the common post-rain shift while resisting any single lane;
* lane-level and observation-level robust z gates isolate local anomalies to their own lane
  and keep them out of the admitted training roster / published baseline;
* the published ``baseline_version`` is content-addressed and deterministic, so rerunning the
  same batch yields the same roster, baseline version and score sheet.

The robust center/scale pair is affine-equivariant, hence every downstream z-score and the
resulting lane ranking are invariant to unit conversion or a global additive translation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rowing_lane_rank.scull_welford_norm.contracts import HYDRO_FEATURE_NAMES


# Algorithm identity (bumped only when the deterministic decision math changes).
METHOD_ROBUST_LANE_CONSENSUS_V1 = "robust_lane_consensus_v1"
ALGORITHM_VERSION = "tba-1.0.0"
BASELINE_VERSION_PREFIX = "BL"
BATCH_ID_PREFIX = "BATCH"

DEFAULT_BATCH_FEATURE_NAMES: tuple[str, ...] = tuple(HYDRO_FEATURE_NAMES)

# Admission / exclusion reason codes.
REASON_ADMITTED = "ADMITTED"
REASON_DUPLICATE_IN_BATCH = "DUPLICATE_OBSERVATION"
REASON_DUPLICATE_UPLOAD = "DUPLICATE_UPLOAD"
REASON_NON_FINITE_FEATURE = "NON_FINITE_FEATURE"
REASON_MISSING_FEATURE = "MISSING_FEATURE"
REASON_INVALID_LANE_ID = "INVALID_LANE_ID"
REASON_INVALID_OBSERVATION_PAYLOAD = "INVALID_OBSERVATION_PAYLOAD"
REASON_OBSERVATION_ANOMALY = "LOCAL_OBSERVATION_ANOMALY"
REASON_LANE_ANOMALY = "LOCAL_LANE_ANOMALY"
REASON_UNKNOWN_BASELINE_VERSION = "UNKNOWN_BASELINE_VERSION"
REASON_INVALID_ADMISSION_CONFIG = "INVALID_ADMISSION_CONFIG"
REASON_MISSING_OBSERVATIONS = "MISSING_OBSERVATIONS"
REASON_NO_ADMITTED_OBSERVATIONS = "NO_ADMITTED_OBSERVATIONS"


class TrainingBatchError(ValueError):
    """Raised when a training batch cannot be admitted or its baseline cannot be resolved."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class BatchAdmissionConfig:
    """Tunable robust gate thresholds.  All z-gates live in robust standardized space."""

    feature_names: tuple[str, ...] = DEFAULT_BATCH_FEATURE_NAMES
    method: str = METHOD_ROBUST_LANE_CONSENSUS_V1
    # L2 robust-z of a lane's median state against the lake consensus above which the
    # whole lane is treated as a local anomaly (default separates a shifted rogue lane
    # from coherent post-rain lanes with a wide margin).
    lane_anomaly_z_limit: float = 4.0
    # L2 robust-z of a single observation above which that row is excluded as a spike.
    observation_anomaly_z_limit: float = 6.0
    mad_gaussian_scale: float = 1.4826  # 1.4826 * MAD ~= Gaussian sigma
    iqr_gaussian_scale: float = 1.349  # IQR / 1.349 ~= Gaussian sigma

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "method": self.method,
            "lane_anomaly_z_limit": self.lane_anomaly_z_limit,
            "observation_anomaly_z_limit": self.observation_anomaly_z_limit,
            "mad_gaussian_scale": self.mad_gaussian_scale,
            "iqr_gaussian_scale": self.iqr_gaussian_scale,
        }

    @classmethod
    def from_mapping(cls, raw: Any) -> "BatchAdmissionConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise TrainingBatchError(
                REASON_INVALID_ADMISSION_CONFIG,
                f"admission_config must be an object, got {type(raw).__name__}",
            )
        feature_raw = raw.get("feature_names", cls.feature_names)
        if isinstance(feature_raw, str):
            feature_names = (feature_raw,)
        elif isinstance(feature_raw, (list, tuple)):
            feature_names = tuple(str(name).strip() for name in feature_raw if str(name).strip())
        else:
            raise TrainingBatchError(
                REASON_INVALID_ADMISSION_CONFIG,
                "feature_names must be a list of feature keys",
            )
        if not feature_names:
            raise TrainingBatchError(
                REASON_INVALID_ADMISSION_CONFIG,
                "at least one feature name is required",
            )

        def _positive_float(key: str, default: float) -> float:
            if key not in raw or raw[key] is None:
                return default
            try:
                value = float(raw[key])
            except (TypeError, ValueError) as exc:
                raise TrainingBatchError(
                    REASON_INVALID_ADMISSION_CONFIG,
                    f"{key} must be numeric, got {raw[key]!r}",
                ) from exc
            import math

            if not math.isfinite(value) or value <= 0.0:
                raise TrainingBatchError(
                    REASON_INVALID_ADMISSION_CONFIG,
                    f"{key} must be a positive finite number, got {value!r}",
                )
            return value

        method = str(raw.get("method") or METHOD_ROBUST_LANE_CONSENSUS_V1).strip()
        return cls(
            feature_names=feature_names,
            method=method,
            lane_anomaly_z_limit=_positive_float("lane_anomaly_z_limit", cls.lane_anomaly_z_limit),
            observation_anomaly_z_limit=_positive_float(
                "observation_anomaly_z_limit", cls.observation_anomaly_z_limit
            ),
            mad_gaussian_scale=_positive_float("mad_gaussian_scale", cls.mad_gaussian_scale),
            iqr_gaussian_scale=_positive_float("iqr_gaussian_scale", cls.iqr_gaussian_scale),
        )


@dataclass(frozen=True)
class AdmissionEntry:
    """One deterministic roster decision for a single observation occurrence."""

    observation_key: str
    observation_id: str
    lane_id: str
    shell_class: str
    observed_at_utc: str
    admitted: bool
    reason_code: str
    anomaly_score: float
    max_feature_z: float
    detail: str = ""
    content_hash: str = ""


@dataclass(frozen=True)
class LaneBaselineProfile:
    """Per-lane robust profile and the local-anomaly verdict for one batch."""

    lane_id: str
    shell_class: str
    observation_count: int
    admitted_observation_count: int
    center: dict[str, float] = field(default_factory=dict)
    scale: dict[str, float] = field(default_factory=dict)
    lane_anomaly_score: float = 0.0
    max_observation_score: float = 0.0
    local_anomaly: bool = False
    reason_code: str = REASON_ADMITTED


@dataclass(frozen=True)
class RobustBaseline:
    """Content-addressed lake-wide robust baseline published for one batch."""

    baseline_version: str
    baseline_fingerprint: str
    batch_id: str
    method: str
    algorithm_version: str
    feature_names: tuple[str, ...]
    sample_count: int
    center: dict[str, float] = field(default_factory=dict)
    scale: dict[str, float] = field(default_factory=dict)
    mad: dict[str, float] = field(default_factory=dict)
    q1: dict[str, float] = field(default_factory=dict)
    q3: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchAdmissionReport:
    """Deterministic admission result for one training batch (no wall-clock fields)."""

    batch_id: str
    batch_fingerprint: str
    baseline_version: str
    baseline_fingerprint: str
    method: str
    algorithm_version: str
    feature_names: tuple[str, ...]
    config: dict[str, Any]
    received_count: int
    invalid_count: int
    duplicate_count: int
    unique_count: int
    admitted_count: int
    excluded_count: int
    lane_count: int
    baseline: RobustBaseline
    admission_list: tuple[AdmissionEntry, ...]
    decision_list: tuple[AdmissionEntry, ...]
    excluded_list: tuple[AdmissionEntry, ...]
    lane_profiles: tuple[LaneBaselineProfile, ...]

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


@dataclass(frozen=True)
class SubmissionReceipt:
    """Persistence / idempotency receipt for a batch submission."""

    batch_id: str
    batch_fingerprint: str
    baseline_version: str
    replayed: bool
    upload_count: int
    raw_received_rows: int
    unique_observation_count: int
    admitted_count: int
    new_dedup_rows: int
    duplicate_dedup_rows: int
    registry_stored: bool


@dataclass(frozen=True)
class BatchSubmissionOutcome:
    """Combined deterministic report and ingestion receipt."""

    report: BatchAdmissionReport
    receipt: SubmissionReceipt


@dataclass(frozen=True)
class LaneScoreRow:
    """One lane/candidate score-sheet row computed against a batch baseline version."""

    candidate_id: str
    lane_id: str
    sector: str
    shell_class: str
    rank: int
    robust_z: dict[str, float]
    z_l2_norm: float
    raw_utility_logit: float
    readiness_logits: tuple[float, ...]
    readiness_probs: tuple[float, ...]
    helmholtz_free_energy: float
    calibrated_confidence: float
    selection_prob: float
    ood_rejected: bool
    ood_reason_code: str
    admission_reason_code: str


@dataclass(frozen=True)
class QueryScoreSheet:
    """Deterministic per-query score sheet under one batch baseline."""

    query_id: str
    baseline_version: str
    policy_version: int | None
    config_hash: str
    ranked_candidate_ids: tuple[str, ...]
    scheduled_style_order: tuple[str, ...]
    ood_rejected_ids: tuple[str, ...]
    rows: tuple[LaneScoreRow, ...]


@dataclass(frozen=True)
class TrainingScoreSheet:
    """Score sheet bundle for all queries embedded in / supplied with a batch."""

    batch_id: str
    baseline_version: str
    method: str
    query_count: int
    queries: tuple[QueryScoreSheet, ...]

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Timing / memory comparison between the lean engine and the reference baseline."""

    observations: int
    lanes: int
    baseline_time_s: float
    optimized_time_s: float
    speedup: float
    time_reduction_ratio: float
    baseline_peak_kb: float
    optimized_peak_kb: float
    memory_ratio: float
    process_max_rss_kb: int
    time_target_speedup: float
    memory_target_ratio: float
    meets_time_target: bool
    meets_memory_target: bool
    passed: bool
    baseline_path: str
    optimized_path: str
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)
