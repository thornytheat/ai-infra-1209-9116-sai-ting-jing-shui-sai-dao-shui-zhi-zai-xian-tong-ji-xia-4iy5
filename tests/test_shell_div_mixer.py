"""Unit tests for shell_div_mixer subpackage."""

from __future__ import annotations

import unittest

from rowing_lane_rank.shell_div_mixer import (
    ShellDivMixerService,
    ShellDiversityError,
    allocate_shell_quotas,
    compute_shell_ild_and_streak,
)


class TestShellDivMixer(unittest.TestCase):
    def test_largest_remainder_quota_conservation(self) -> None:
        # Ratios produce non-integer products where naive round() fails to sum to total_slots
        ratios = {"1x": 0.44, "2x": 0.24, "4-": 0.16, "8+": 0.16}
        # For total_slots=5: [2.20, 1.20, 0.80, 0.80]; naive round -> 2+1+1+1=5,
        # for total_slots=3: [1.32, 0.72, 0.48, 0.48]; naive round -> 1+1+0+0=2 != 3!
        avail = {"1x": 4, "2x": 4, "4-": 4, "8+": 4}
        plan = allocate_shell_quotas(total_slots=3, target_ratios=ratios, available_counts=avail)
        self.assertTrue(plan.conservation_verified)
        self.assertEqual(sum(plan.allocated_by_shell.values()), 3)
        self.assertEqual(plan.allocated_by_shell, {"1x": 1, "2x": 1, "4-": 1, "8+": 0})

        # Verify conservation across multiple slot counts
        for slots in range(0, 13):
            p = allocate_shell_quotas(total_slots=slots, target_ratios=ratios, available_counts=avail)
            self.assertEqual(sum(p.allocated_by_shell.values()), slots)
            self.assertTrue(p.conservation_verified)

    def test_capacity_constrained_water_filling_conserves_total(self) -> None:
        ratios = {"1x": 0.50, "2x": 0.30, "4-": 0.15, "8+": 0.05}
        avail = {"1x": 1, "2x": 1, "4-": 4, "8+": 4}
        plan = allocate_shell_quotas(total_slots=6, target_ratios=ratios, available_counts=avail)
        self.assertTrue(plan.conservation_verified)
        self.assertEqual(sum(plan.allocated_by_shell.values()), 6)
        self.assertEqual(plan.allocated_by_shell["1x"], 1)
        self.assertEqual(plan.allocated_by_shell["2x"], 1)

    def test_sliding_window_prevents_same_shell_streak(self) -> None:
        mixer = ShellDivMixerService()
        # Top-4 raw scores are all 1x single sculls; mixer must break the 1x streak
        candidates = [
            {
                "candidate_id": f"C-1X-{i}",
                "lane_id": f"LANE-0{i + 1}",
                "shell_class": "1x",
                "slot_start_epoch": 1000.0,
                "slot_end_epoch": 2000.0,
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "selection_prob": 0.95 - 0.02 * i,
            }
            for i in range(4)
        ] + [
            {
                "candidate_id": "C-2X-1",
                "lane_id": "LANE-05",
                "shell_class": "2x",
                "slot_start_epoch": 1000.0,
                "slot_end_epoch": 2000.0,
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "selection_prob": 0.55,
            },
            {
                "candidate_id": "C-4M-1",
                "lane_id": "LANE-06",
                "shell_class": "4-",
                "slot_start_epoch": 1000.0,
                "slot_end_epoch": 2000.0,
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "selection_prob": 0.52,
            },
            {
                "candidate_id": "C-8P-1",
                "lane_id": "LANE-07",
                "shell_class": "8+",
                "slot_start_epoch": 1000.0,
                "slot_end_epoch": 2000.0,
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "selection_prob": 0.50,
            },
        ]
        res = mixer.mix_schedule(
            query_id="Q-MIX-1",
            ranked_candidates=candidates,
            target_slot_count=6,
            shell_quotas={"1x": 0.34, "2x": 0.22, "4-": 0.22, "8+": 0.22},
            max_consecutive_same_shell=1,
            sliding_window_size=3,
        )
        self.assertEqual(len(res.items), 6)
        self.assertEqual(res.max_consecutive_observed, 1)
        self.assertGreater(res.shell_ild, 0.70)

    def test_overflow_pool_records_excess_candidates(self) -> None:
        mixer = ShellDivMixerService()
        cands = [
            {
                "candidate_id": f"C-{i}",
                "lane_id": f"LANE-0{i + 1}",
                "shell_class": ("1x", "2x", "4-", "8+")[i % 4],
                "slot_start_epoch": 1000.0,
                "slot_end_epoch": 2000.0,
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "selection_prob": 0.8 - 0.05 * i,
            }
            for i in range(6)
        ]
        res = mixer.mix_schedule(
            query_id="Q-OVF",
            ranked_candidates=cands,
            target_slot_count=4,
            shell_quotas={"1x": 0.25, "2x": 0.25, "4-": 0.25, "8+": 0.25},
        )
        self.assertEqual(len(res.items), 4)
        self.assertEqual(res.dropped_count, 2)
        self.assertEqual(len(res.overflow_pool), 2)

    def test_ild_and_streak_helper_edge_cases(self) -> None:
        self.assertEqual(compute_shell_ild_and_streak([]), (0.0, 0))
        self.assertEqual(compute_shell_ild_and_streak(["1x"]), (0.0, 1))
        ild_all_same, streak_same = compute_shell_ild_and_streak(["2x", "2x", "2x"])
        self.assertEqual(ild_all_same, 0.0)
        self.assertEqual(streak_same, 3)

    def test_invalid_mixer_params_raise_errors(self) -> None:
        mixer = ShellDivMixerService()
        with self.assertRaises(ShellDiversityError):
            mixer.mix_schedule("Q", [], 4, {"1x": 1.0}, max_consecutive_same_shell=0)
        with self.assertRaises(ShellDiversityError):
            allocate_shell_quotas(-1, {"1x": 1.0}, {"1x": 1})


if __name__ == "__main__":
    unittest.main()
