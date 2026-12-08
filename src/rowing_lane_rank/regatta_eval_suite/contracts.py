"""Public contracts for offline NDCG@k, MRR, shell-class ILD, and maintenance checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


REASON_EVAL_OK = "EVAL_OK"
REASON_NO_RELEVANT_LABELS = "NO_RELEVANT_LABELS"
REASON_MAINT_VIOLATION = "MAINTENANCE_WINDOW_VIOLATION"


class EvalSuiteError(ValueError):
    """Raised when evaluation suite input is structurally invalid."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


@dataclass(frozen=True)
class QueryEvalInput:
    query_id: str
    scheduled_items: tuple[dict[str, Any], ...]
    relevance_map: dict[str, int]
    maintenance_windows: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class QueryEvalMetrics:
    query_id: str
    k: int
    ndcg_at_k: float
    mrr: float
    shell_ild: float
    max_consecutive_shell_streak: int
    maint_violation_count: int
    has_relevant_labels: bool
    status_code: str
    violating_candidate_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalSuiteSummary:
    query_count: int
    evaluated_k: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_shell_ild: float
    worst_shell_streak: int
    total_maint_violations: int
    empty_relevance_queries: int
    zero_maint_violation_pass: bool
    per_query: tuple[QueryEvalMetrics, ...] = field(default_factory=tuple)
