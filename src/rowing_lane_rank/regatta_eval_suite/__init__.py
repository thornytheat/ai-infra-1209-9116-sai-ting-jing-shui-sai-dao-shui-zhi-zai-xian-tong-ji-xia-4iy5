"""Offline ranking quality, shell diversity ILD, and maintenance exclusion evaluation."""

from rowing_lane_rank.regatta_eval_suite.contracts import (
    EvalSuiteError,
    EvalSuiteSummary,
    QueryEvalInput,
    QueryEvalMetrics,
    REASON_EVAL_OK,
    REASON_MAINT_VIOLATION,
    REASON_NO_RELEVANT_LABELS,
)
from rowing_lane_rank.regatta_eval_suite.service import (
    RegattaEvalSuiteService,
    compute_dcg_at_k,
    compute_mrr,
    compute_ndcg_at_k,
    compute_shell_ild_and_streak,
    verify_maintenance_exclusion,
)

__all__ = [
    "EvalSuiteError",
    "EvalSuiteSummary",
    "QueryEvalInput",
    "QueryEvalMetrics",
    "REASON_EVAL_OK",
    "REASON_MAINT_VIOLATION",
    "REASON_NO_RELEVANT_LABELS",
    "RegattaEvalSuiteService",
    "compute_dcg_at_k",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_shell_ild_and_streak",
    "verify_maintenance_exclusion",
]
