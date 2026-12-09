"""Flat import shortcut for training-batch admission and robust baseline versioning.

The canonical implementation lives in
:mod:`rowing_lane_rank.training_batch_admission`; this module re-exports its public API so
integrations can use either import path::

    from rowing_lane_rank.training_batch import TrainingBatchAdmissionService
    from rowing_lane_rank.training_batch import admit_training_batch
"""

from rowing_lane_rank.training_batch_admission import (
    ALGORITHM_VERSION,
    BASELINE_VERSION_PREFIX,
    DEFAULT_BATCH_FEATURE_NAMES,
    METHOD_ROBUST_LANE_CONSENSUS_V1,
    AdmissionEntry,
    AdmissionKernelResult,
    BatchAdmissionConfig,
    BatchAdmissionReport,
    BatchSubmissionOutcome,
    BenchmarkMetrics,
    LaneBaselineProfile,
    LaneScoreRow,
    QueryScoreSheet,
    RobustBaseline,
    SubmissionReceipt,
    TrainingBatchAdmissionService,
    TrainingBatchError,
    TrainingScoreSheet,
    admit_training_batch,
    build_training_score_sheet,
    compute_report,
    load_batch_document,
    robust_baseline_to_welford_snapshot,
    robust_center_scale,
    robust_z,
    run_admission_kernel,
    score_query_against_baseline,
)
from rowing_lane_rank.training_batch_admission.scenario import build_rain_scenario_payload, run_fault_replay

__all__ = [
    "ALGORITHM_VERSION",
    "BASELINE_VERSION_PREFIX",
    "DEFAULT_BATCH_FEATURE_NAMES",
    "METHOD_ROBUST_LANE_CONSENSUS_V1",
    "AdmissionEntry",
    "AdmissionKernelResult",
    "BatchAdmissionConfig",
    "BatchAdmissionReport",
    "BatchSubmissionOutcome",
    "BenchmarkMetrics",
    "LaneBaselineProfile",
    "LaneScoreRow",
    "QueryScoreSheet",
    "RobustBaseline",
    "SubmissionReceipt",
    "TrainingBatchAdmissionService",
    "TrainingBatchError",
    "TrainingScoreSheet",
    "admit_training_batch",
    "build_rain_scenario_payload",
    "build_training_score_sheet",
    "compute_report",
    "load_batch_document",
    "robust_baseline_to_welford_snapshot",
    "robust_center_scale",
    "robust_z",
    "run_admission_kernel",
    "run_fault_replay",
    "score_query_against_baseline",
]
