"""Unit tests for regatta_eval_suite offline metrics and maintenance audit."""

from __future__ import annotations

import unittest

from rowing_lane_rank.regatta_eval_suite import (
    EvalSuiteError,
    QueryEvalInput,
    REASON_EVAL_OK,
    REASON_MAINT_VIOLATION,
    REASON_NO_RELEVANT_LABELS,
    RegattaEvalSuiteService,
    compute_mrr,
    compute_ndcg_at_k,
    compute_shell_ild_and_streak,
)


class TestRegattaEvalSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.suite = RegattaEvalSuiteService()

    def test_ndcg_and_mrr_perfect_vs_reversed_ranking(self) -> None:
        rel_map = {"C-1": 3, "C-2": 2, "C-3": 1, "C-4": 0}
        ndcg_ideal, has_rel = compute_ndcg_at_k(["C-1", "C-2", "C-3", "C-4"], rel_map, k=4)
        self.assertTrue(has_rel)
        self.assertAlmostEqual(ndcg_ideal, 1.0, places=9)

        ndcg_rev, _ = compute_ndcg_at_k(["C-4", "C-3", "C-2", "C-1"], rel_map, k=4)
        self.assertLess(ndcg_rev, ndcg_ideal)

        self.assertAlmostEqual(compute_mrr(["C-1", "C-2"], rel_map), 1.0, places=9)
        self.assertAlmostEqual(compute_mrr(["C-4", "C-2", "C-1"], rel_map), 0.5, places=9)

    def test_empty_relevant_labels_returns_safe_zero_without_div_zero(self) -> None:
        ndcg_empty, has_rel = compute_ndcg_at_k(["C-1", "C-2"], {"C-1": 0, "C-2": 0}, k=4)
        self.assertEqual(ndcg_empty, 0.0)
        self.assertFalse(has_rel)

        q_metrics = self.suite.evaluate_query(
            QueryEvalInput(
                query_id="Q-NO-REL",
                scheduled_items=(
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-02",
                        "shell_class": "1x",
                        "slot_start_utc": "2026-05-10T08:00:00Z",
                        "slot_end_utc": "2026-05-10T09:00:00Z",
                    },
                ),
                relevance_map={},
                maintenance_windows=(),
            ),
            k=4,
        )
        self.assertEqual(q_metrics.ndcg_at_k, 0.0)
        self.assertEqual(q_metrics.mrr, 0.0)
        self.assertFalse(q_metrics.has_relevant_labels)
        self.assertEqual(q_metrics.status_code, REASON_NO_RELEVANT_LABELS)

    def test_maintenance_violation_detection_respects_half_open_boundary(self) -> None:
        windows = (
            {
                "window_id": "MW-1",
                "lane_id": "LANE-01",
                "maint_start_utc": "2026-05-10T06:00:00Z",
                "maint_end_utc": "2026-05-10T08:00:00Z",
            },
        )
        clean_res = self.suite.evaluate_query(
            QueryEvalInput(
                query_id="Q-CLEAN",
                scheduled_items=(
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-01",
                        "shell_class": "1x",
                        "slot_start_utc": "2026-05-10T08:00:00Z",
                        "slot_end_utc": "2026-05-10T09:00:00Z",
                    },
                ),
                relevance_map={"C-1": 3},
                maintenance_windows=windows,
            ),
            k=4,
        )
        self.assertEqual(clean_res.maint_violation_count, 0)
        self.assertEqual(clean_res.status_code, REASON_EVAL_OK)

        viol_res = self.suite.evaluate_query(
            QueryEvalInput(
                query_id="Q-VIOL",
                scheduled_items=(
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-01",
                        "shell_class": "1x",
                        "slot_start_utc": "2026-05-10T07:59:00Z",
                        "slot_end_utc": "2026-05-10T09:00:00Z",
                    },
                ),
                relevance_map={"C-1": 3},
                maintenance_windows=windows,
            ),
            k=4,
        )
        self.assertEqual(viol_res.maint_violation_count, 1)
        self.assertEqual(viol_res.violating_candidate_ids, ("C-1",))
        self.assertEqual(viol_res.status_code, REASON_MAINT_VIOLATION)

    def test_shell_ild_diversity_higher_for_interleaved_shells(self) -> None:
        ild_diverse, streak_diverse = compute_shell_ild_and_streak(["1x", "2x", "4-", "8+"])
        ild_mono, streak_mono = compute_shell_ild_and_streak(["1x", "1x", "1x", "1x"])
        self.assertEqual(ild_diverse, 1.0)
        self.assertEqual(streak_diverse, 1)
        self.assertEqual(ild_mono, 0.0)
        self.assertEqual(streak_mono, 4)

    def test_suite_aggregation_counts_empty_and_violations(self) -> None:
        summary = self.suite.evaluate_suite(
            [
                QueryEvalInput(
                    query_id="Q-1",
                    scheduled_items=(
                        {
                            "candidate_id": "A",
                            "lane_id": "LANE-02",
                            "shell_class": "1x",
                            "slot_start_utc": "2026-05-10T08:00:00Z",
                            "slot_end_utc": "2026-05-10T09:00:00Z",
                        },
                        {
                            "candidate_id": "B",
                            "lane_id": "LANE-03",
                            "shell_class": "2x",
                            "slot_start_utc": "2026-05-10T08:00:00Z",
                            "slot_end_utc": "2026-05-10T09:00:00Z",
                        },
                    ),
                    relevance_map={"A": 3, "B": 1},
                    maintenance_windows=(),
                ),
                QueryEvalInput(
                    query_id="Q-2",
                    scheduled_items=(
                        {
                            "candidate_id": "C",
                            "lane_id": "LANE-05",
                            "shell_class": "4-",
                            "slot_start_utc": "2026-05-10T08:00:00Z",
                            "slot_end_utc": "2026-05-10T09:00:00Z",
                        },
                    ),
                    relevance_map={},
                    maintenance_windows=(),
                ),
            ],
            k=2,
        )
        self.assertEqual(summary.query_count, 2)
        self.assertEqual(summary.empty_relevance_queries, 1)
        self.assertTrue(summary.zero_maint_violation_pass)

    def test_invalid_k_raises_eval_error(self) -> None:
        with self.assertRaises(EvalSuiteError):
            compute_ndcg_at_k(["A"], {"A": 1}, k=0)


if __name__ == "__main__":
    unittest.main()
