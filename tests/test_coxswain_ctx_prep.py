"""Unit tests for coxswain_ctx_prep subpackage."""

from __future__ import annotations

import math
import unittest

from rowing_lane_rank.coxswain_ctx_prep import (
    ContextPreparationError,
    CoxswainContextPrepService,
    normalize_shell_class,
    parse_utc_half_open_window,
    parse_utc_timestamp,
)


class TestCoxswainCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CoxswainContextPrepService(default_target_slots=6)

    def test_shell_class_alias_normalization(self) -> None:
        self.assertEqual(normalize_shell_class("single_scull"), "1x")
        self.assertEqual(normalize_shell_class("double"), "2x")
        self.assertEqual(normalize_shell_class("四人单桨"), "4-")
        self.assertEqual(normalize_shell_class("eight"), "8+")

    def test_invalid_shell_class_raises_and_isolates(self) -> None:
        with self.assertRaises(ContextPreparationError) as ctx_err:
            normalize_shell_class("kayak_k4")
        self.assertEqual(ctx_err.exception.reason_code, "INVALID_SHELL_CLASS")

        prepared = self.service.prepare_context(
            {
                "query_id": "Q-CTX-1",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "BAD-1",
                        "lane_id": "LANE-01",
                        "shell_class": "dragon_boat",
                        "crosswind_mps": 2.0,
                        "water_chop_mm": 20.0,
                        "buoy_drag_coeff": 0.15,
                    },
                    {
                        "candidate_id": "OK-1",
                        "lane_id": "LANE-02",
                        "shell_class": "1x",
                        "crosswind_mps": 2.0,
                        "water_chop_mm": 20.0,
                        "buoy_drag_coeff": 0.15,
                    },
                ],
            }
        )
        self.assertEqual(prepared.accepted_count, 1)
        self.assertEqual(prepared.rejected_count, 1)
        self.assertEqual(prepared.rejected[0].reason_code, "INVALID_SHELL_CLASS")

    def test_timezone_normalization_equiv_utc_and_plus_08(self) -> None:
        ep_z, iso_z = parse_utc_timestamp("2026-05-10T08:00:00Z")
        ep_local, iso_local = parse_utc_timestamp("2026-05-10T16:00:00+08:00")
        self.assertEqual(ep_z, ep_local)
        self.assertEqual(iso_z, "2026-05-10T08:00:00Z")
        self.assertEqual(iso_local, "2026-05-10T08:00:00Z")

    def test_inverted_time_window_rejected(self) -> None:
        with self.assertRaises(ContextPreparationError) as exc_info:
            parse_utc_half_open_window("2026-05-10T09:00:00Z", "2026-05-10T09:00:00Z")
        self.assertEqual(exc_info.exception.reason_code, "INVALID_TIME_WINDOW")

    def test_non_finite_and_buoy_spacing_guards(self) -> None:
        prepared = self.service.prepare_context(
            {
                "query_id": "Q-CTX-2",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "NAN-WIND",
                        "lane_id": "LANE-01",
                        "shell_class": "1x",
                        "crosswind_mps": math.nan,
                        "water_chop_mm": 20.0,
                        "buoy_drag_coeff": 0.15,
                    },
                    {
                        "candidate_id": "TIGHT-BUOY",
                        "lane_id": "LANE-02",
                        "shell_class": "2x",
                        "crosswind_mps": 2.0,
                        "water_chop_mm": 20.0,
                        "buoy_drag_coeff": 0.15,
                        "buoy_spacing_m": 2.5,
                    },
                ],
            }
        )
        self.assertEqual(prepared.accepted_count, 0)
        self.assertEqual(prepared.rejected_count, 2)
        codes = [r.reason_code for r in prepared.rejected]
        self.assertEqual(codes, ["NON_FINITE_METRIC", "INVALID_BUOY_SPACING"])
        self.assertIn("NO_VALID_CANDIDATES_REMAINING", prepared.warnings)

    def test_duplicate_candidate_id_quarantined(self) -> None:
        prepared = self.service.prepare_context(
            {
                "query_id": "Q-CTX-DUP",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-01",
                        "shell_class": "4-",
                        "crosswind_mps": 1.8,
                        "water_chop_mm": 22.0,
                        "buoy_drag_coeff": 0.16,
                    },
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-02",
                        "shell_class": "4-",
                        "crosswind_mps": 2.1,
                        "water_chop_mm": 24.0,
                        "buoy_drag_coeff": 0.18,
                    },
                ],
            }
        )
        self.assertEqual(prepared.accepted_count, 1)
        self.assertEqual(prepared.rejected[0].reason_code, "DUPLICATE_CANDIDATE_ID")


if __name__ == "__main__":
    unittest.main()
