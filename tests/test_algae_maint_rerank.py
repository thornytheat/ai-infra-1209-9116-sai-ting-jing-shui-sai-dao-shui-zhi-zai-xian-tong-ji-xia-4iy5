"""Unit tests for algae_maint_rerank half-open UTC maintenance exclusion."""

from __future__ import annotations

import unittest

from rowing_lane_rank.algae_maint_rerank import (
    AlgaeMaintError,
    AlgaeMaintRerankService,
    REASON_ALGAE_MAINT_OVERLAP,
    REASON_BUOY_MAINT_OVERLAP,
    REASON_INVALID_MAINT_WINDOW,
    compute_merged_half_open_duration,
    half_open_intervals_overlap,
    point_in_half_open,
)


class TestAlgaeMaintRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = AlgaeMaintRerankService()
        self.windows = [
            {
                "window_id": "ALGAE-01",
                "lane_id": "LANE-01",
                "maint_kind": "algae_harvester",
                "maint_start_utc": "2026-05-10T06:00:00Z",
                "maint_end_utc": "2026-05-10T08:00:00Z",
                "harvester_vessel": "QingZao-01",
            },
            {
                "window_id": "ALGAE-02",
                "lane_id": "LANE-01",
                "maint_kind": "algae_harvester",
                "maint_start_utc": "2026-05-10T08:00:00Z",
                "maint_end_utc": "2026-05-10T10:00:00Z",
                "harvester_vessel": "QingZao-02",
            },
            {
                "window_id": "BUOY-01",
                "lane_id": "LANE-03",
                "maint_kind": "buoy_repair",
                "maint_start_utc": "2026-05-10T16:00:00+08:00",
                "maint_end_utc": "2026-05-10T17:30:00+08:00",
                "harvester_vessel": "BuoyRig-01",
            },
        ]

    def test_half_open_boundary_adjacent_slots(self) -> None:
        # Maintenance window on LANE-04 is [06:00:00Z, 08:00:00Z)
        single_win = [
            {
                "window_id": "ALGAE-BOUNDARY",
                "lane_id": "LANE-04",
                "maint_kind": "algae_harvester",
                "maint_start_utc": "2026-05-10T06:00:00Z",
                "maint_end_utc": "2026-05-10T08:00:00Z",
            }
        ]
        # Slot starting right at maint_end_utc (08:00:00Z) must NOT overlap
        blocked_after, _ = self.service.is_slot_blocked(
            "LANE-04",
            "2026-05-10T08:00:00Z",
            "2026-05-10T09:00:00Z",
            single_win,
            config_hash="cfg-b1",
        )
        self.assertFalse(blocked_after)

        # Slot ending right at maint_start_utc (06:00:00Z) must NOT overlap
        blocked_before, _ = self.service.is_slot_blocked(
            "LANE-04",
            "2026-05-10T05:00:00Z",
            "2026-05-10T06:00:00Z",
            single_win,
            config_hash="cfg-b1",
        )
        self.assertFalse(blocked_before)

        # Slot starting at 07:59:59Z MUST overlap
        blocked_inside, hit = self.service.is_slot_blocked(
            "LANE-04",
            "2026-05-10T07:59:59Z",
            "2026-05-10T09:00:00Z",
            single_win,
            config_hash="cfg-b1",
        )
        self.assertTrue(blocked_inside)
        self.assertIsNotNone(hit)
        self.assertTrue(point_in_half_open(100.0, 100.0, 200.0))
        self.assertFalse(point_in_half_open(200.0, 100.0, 200.0))
        self.assertFalse(half_open_intervals_overlap(100.0, 200.0, 200.0, 300.0))

    def test_adjacent_maintenance_windows_sum_without_double_count(self) -> None:
        # Two adjacent 2-hour windows [06:00, 08:00) and [08:00, 10:00) sum to 14400 seconds
        total = compute_merged_half_open_duration([(0.0, 7200.0), (7200.0, 14400.0)])
        self.assertEqual(total, 14400.0)

        res = self.service.rerank_excluding_maintenance(
            query_id="Q-ADJ",
            diversified_items=[],
            raw_windows=self.windows,
            config_hash="cfg-adj",
        )
        self.assertEqual(res.merged_maint_seconds_by_lane["LANE-01"], 14400.0)

    def test_rerank_excludes_algae_and_buoy_and_reindexes(self) -> None:
        items = [
            {
                "candidate_id": "C-L1",
                "lane_id": "LANE-01",
                "shell_class": "1x",
                "slot_start_epoch": 1778398200.0,  # 2026-05-10T07:30:00Z
                "slot_end_epoch": 1778401800.0,    # 2026-05-10T08:30:00Z
                "slot_start_utc": "2026-05-10T07:30:00Z",
                "slot_end_utc": "2026-05-10T08:30:00Z",
                "diversity_adjusted_score": 0.91,
                "base_selection_prob": 0.45,
            },
            {
                "candidate_id": "C-L2",
                "lane_id": "LANE-02",
                "shell_class": "2x",
                "slot_start_epoch": 1778398200.0,
                "slot_end_epoch": 1778401800.0,
                "slot_start_utc": "2026-05-10T07:30:00Z",
                "slot_end_utc": "2026-05-10T08:30:00Z",
                "diversity_adjusted_score": 0.85,
                "base_selection_prob": 0.30,
            },
            {
                "candidate_id": "C-L3",
                "lane_id": "LANE-03",
                "shell_class": "4-",
                "slot_start_epoch": 1778400000.0,  # 2026-05-10T08:00:00Z
                "slot_end_epoch": 1778403600.0,    # 2026-05-10T09:00:00Z
                "slot_start_utc": "2026-05-10T08:00:00Z",
                "slot_end_utc": "2026-05-10T09:00:00Z",
                "diversity_adjusted_score": 0.80,
                "base_selection_prob": 0.25,
            },
        ]
        res = self.service.rerank_excluding_maintenance(
            query_id="Q-MAINT-1",
            diversified_items=items,
            raw_windows=self.windows,
            config_hash="cfg-m1",
        )
        self.assertEqual([x.candidate_id for x in res.scheduled_lanes], ["C-L2"])
        self.assertEqual(res.scheduled_lanes[0].final_rank, 1)
        reasons = {x.candidate_id: x.reason_code for x in res.excluded_lanes}
        self.assertEqual(reasons["C-L1"], REASON_ALGAE_MAINT_OVERLAP)
        self.assertEqual(reasons["C-L3"], REASON_BUOY_MAINT_OVERLAP)

    def test_invalid_maintenance_window_isolated(self) -> None:
        dirty_windows = [
            {
                "window_id": "BAD-END-BEFORE-START",
                "lane_id": "LANE-05",
                "maint_start_utc": "2026-05-10T10:00:00Z",
                "maint_end_utc": "2026-05-10T09:00:00Z",
            }
        ]
        res = self.service.rerank_excluding_maintenance(
            query_id="Q-DIRTY-WIN",
            diversified_items=[],
            raw_windows=dirty_windows,
            config_hash="cfg-dirty",
        )
        self.assertEqual(len(res.invalid_windows), 1)
        self.assertEqual(res.invalid_windows[0].reason_code, REASON_INVALID_MAINT_WINDOW)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        self.service.rerank_excluding_maintenance("Q-1", [], self.windows, "hash-a")
        res2 = self.service.rerank_excluding_maintenance("Q-2", [], self.windows, "hash-a")
        self.assertTrue(res2.cache_hit)

        self.service.invalidate_cache("hash-b")
        res3 = self.service.rerank_excluding_maintenance("Q-3", [], self.windows, "hash-b")
        self.assertFalse(res3.cache_hit)
        self.assertEqual(self.service.invalidation_count, 1)

    def test_invalid_slot_order_raises(self) -> None:
        with self.assertRaises(AlgaeMaintError):
            self.service.is_slot_blocked(
                "LANE-01",
                "2026-05-10T09:00:00Z",
                "2026-05-10T08:00:00Z",
                self.windows,
                config_hash="cfg-err",
            )


if __name__ == "__main__":
    unittest.main()
