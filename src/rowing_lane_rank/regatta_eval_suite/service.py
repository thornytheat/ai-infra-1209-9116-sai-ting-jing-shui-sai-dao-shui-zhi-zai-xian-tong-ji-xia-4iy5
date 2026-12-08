"""Offline NDCG@k, MRR, shell-class ILD, and half-open maintenance exclusion checks."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping

from rowing_lane_rank.regatta_eval_suite.contracts import (
    EvalSuiteError,
    EvalSuiteSummary,
    QueryEvalInput,
    QueryEvalMetrics,
    REASON_EVAL_OK,
    REASON_MAINT_VIOLATION,
    REASON_NO_RELEVANT_LABELS,
)


def _parse_utc_epoch(raw_ts: Any) -> float:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        val = float(raw_ts)
        if math.isfinite(val):
            return val
        raise EvalSuiteError("INVALID_TIMESTAMP", f"Non-finite timestamp: {raw_ts!r}")
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise EvalSuiteError("INVALID_TIMESTAMP", f"Invalid timestamp: {raw_ts!r}")
    cleaned = raw_ts.strip()
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def compute_dcg_at_k(relevances: Iterable[int | float], k: int) -> float:
    """Compute discounted cumulative gain at cutoff k."""
    if k <= 0:
        raise EvalSuiteError("INVALID_K", f"k must be positive, got {k}")
    total = 0.0
    for idx, rel in enumerate(list(relevances)[:k], start=1):
        gain = (2.0 ** float(rel)) - 1.0 if rel > 0 else 0.0
        total += gain / math.log2(idx + 1.0)
    return total


def compute_ndcg_at_k(
    ranked_ids: Iterable[str],
    relevance_map: Mapping[str, int | float],
    k: int,
) -> tuple[float, bool]:
    """Compute NDCG@k with safe zero-IDCG handling (never raises 0/0)."""
    if k <= 0:
        raise EvalSuiteError("INVALID_K", f"k must be positive, got {k}")
    ids = list(ranked_ids)
    actual_rels = [max(0.0, float(relevance_map.get(cid, 0))) for cid in ids[:k]]
    ideal_rels = sorted((max(0.0, float(v)) for v in relevance_map.values()), reverse=True)[:k]
    idcg = compute_dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0, False
    dcg = compute_dcg_at_k(actual_rels, k)
    return min(1.0, dcg / idcg), True


def compute_mrr(
    ranked_ids: Iterable[str],
    relevance_map: Mapping[str, int | float],
) -> float:
    """Compute Reciprocal Rank of the highest-ranked relevant candidate."""
    for rank, cid in enumerate(ranked_ids, start=1):
        if float(relevance_map.get(cid, 0)) > 0.0:
            return 1.0 / float(rank)
    return 0.0


def compute_shell_ild_and_streak(shell_classes: Iterable[str]) -> tuple[float, int]:
    """Compute pairwise shell-class Intra-List Diversity and max consecutive streak."""
    seq = [str(s) for s in shell_classes]
    n = len(seq)
    if n == 0:
        return 0.0, 0
    if n == 1:
        return 0.0, 1

    max_streak = 1
    cur = 1
    for i in range(1, n):
        if seq[i] == seq[i - 1]:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 1

    diff_pairs = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if seq[i] != seq[j]:
                diff_pairs += 1
    return (diff_pairs / float(total_pairs) if total_pairs > 0 else 0.0), max_streak


def verify_maintenance_exclusion(
    scheduled_items: Iterable[Mapping[str, Any]],
    maintenance_windows: Iterable[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Return candidate IDs whose [slot_start, slot_end) intersects any [maint_start, maint_end)."""
    parsed_windows: list[tuple[str, float, float]] = []
    for win in maintenance_windows:
        lane = str(win.get("lane_id") or "").strip()
        if not lane:
            continue
        try:
            ms = _parse_utc_epoch(win.get("maint_start_utc"))
            me = _parse_utc_epoch(win.get("maint_end_utc"))
        except (EvalSuiteError, ValueError):
            continue
        if me > ms:
            parsed_windows.append((lane, ms, me))

    violations: list[str] = []
    for item in scheduled_items:
        cid = str(item.get("candidate_id") or "")
        lane = str(item.get("lane_id") or "")
        if "slot_start_epoch" in item and "slot_end_epoch" in item:
            ss = float(item["slot_start_epoch"])
            se = float(item["slot_end_epoch"])
        else:
            ss = _parse_utc_epoch(item.get("slot_start_utc"))
            se = _parse_utc_epoch(item.get("slot_end_utc"))

        for w_lane, ms, me in parsed_windows:
            if w_lane != lane and w_lane != "*":
                continue
            if ss < me and ms < se:
                violations.append(cid)
                break
    return tuple(violations)


class RegattaEvalSuiteService:
    """Offline evaluation harness for safety ranking, shell diversity, and window exclusion."""

    def _normalize_item(self, item: Any) -> dict[str, Any]:
        if isinstance(item, Mapping):
            return dict(item)
        return {
            "candidate_id": getattr(item, "candidate_id"),
            "lane_id": getattr(item, "lane_id"),
            "shell_class": getattr(item, "shell_class"),
            "slot_start_utc": getattr(item, "slot_start_utc"),
            "slot_end_utc": getattr(item, "slot_end_utc"),
            "slot_start_epoch": getattr(item, "slot_start_epoch", 0.0),
            "slot_end_epoch": getattr(item, "slot_end_epoch", 0.0),
        }

    def evaluate_query(self, eval_input: QueryEvalInput, k: int = 6) -> QueryEvalMetrics:
        if k <= 0:
            raise EvalSuiteError("INVALID_K", f"k must be positive, got {k}")
        items = [self._normalize_item(it) for it in eval_input.scheduled_items]
        ranked_ids = [str(it["candidate_id"]) for it in items]
        shell_seq = [str(it["shell_class"]) for it in items]

        ndcg, has_rel = compute_ndcg_at_k(ranked_ids, eval_input.relevance_map, k=k)
        mrr = compute_mrr(ranked_ids, eval_input.relevance_map) if has_rel else 0.0
        ild, max_streak = compute_shell_ild_and_streak(shell_seq)
        violating_ids = verify_maintenance_exclusion(items, eval_input.maintenance_windows)

        if violating_ids:
            status = REASON_MAINT_VIOLATION
        elif not has_rel:
            status = REASON_NO_RELEVANT_LABELS
        else:
            status = REASON_EVAL_OK

        return QueryEvalMetrics(
            query_id=eval_input.query_id,
            k=k,
            ndcg_at_k=ndcg,
            mrr=mrr,
            shell_ild=ild,
            max_consecutive_shell_streak=max_streak,
            maint_violation_count=len(violating_ids),
            has_relevant_labels=has_rel,
            status_code=status,
            violating_candidate_ids=violating_ids,
        )

    def evaluate_suite(
        self,
        queries: Iterable[QueryEvalInput],
        k: int = 6,
    ) -> EvalSuiteSummary:
        if k <= 0:
            raise EvalSuiteError("INVALID_K", f"k must be positive, got {k}")
        query_list = list(queries)
        if not query_list:
            return EvalSuiteSummary(
                query_count=0,
                evaluated_k=k,
                mean_ndcg_at_k=0.0,
                mean_mrr=0.0,
                mean_shell_ild=0.0,
                worst_shell_streak=0,
                total_maint_violations=0,
                empty_relevance_queries=0,
                zero_maint_violation_pass=True,
                per_query=(),
            )

        metrics = [self.evaluate_query(q, k=k) for q in query_list]
        n = len(metrics)
        mean_ndcg = sum(m.ndcg_at_k for m in metrics) / float(n)
        mean_mrr = sum(m.mrr for m in metrics) / float(n)
        mean_ild = sum(m.shell_ild for m in metrics) / float(n)
        worst_streak = max(m.max_consecutive_shell_streak for m in metrics)
        total_violations = sum(m.maint_violation_count for m in metrics)
        empty_rel = sum(1 for m in metrics if not m.has_relevant_labels)

        return EvalSuiteSummary(
            query_count=n,
            evaluated_k=k,
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_shell_ild=mean_ild,
            worst_shell_streak=worst_streak,
            total_maint_violations=total_violations,
            empty_relevance_queries=empty_rel,
            zero_maint_violation_pass=(total_violations == 0),
            per_query=tuple(metrics),
        )
