"""Unit tests for regatta_safety_ranker subpackage."""

from __future__ import annotations

import math
import unittest

from rowing_lane_rank.coxswain_ctx_prep import CoxswainContextPrepService
from rowing_lane_rank.regatta_safety_ranker import (
    REASON_OOD_EXTREME_HYDRO,
    REASON_OOD_FREE_ENERGY,
    RegattaSafetyRankerService,
    SafetyRankerError,
    decimal_reference_softmax_vec,
    expected_calibration_error,
    helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)
from rowing_lane_rank.scull_welford_norm import ScullWelfordNormService


class TestRegattaSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = {
            "temperature": 1.25,
            "ood_energy_threshold": -0.35,
            "ood_z_norm_limit": 4.2,
            "class_sensitivity": {
                "1x": {"crosswind_w": 0.95, "chop_w": 0.85, "drag_w": 0.55},
                "2x": {"crosswind_w": 0.78, "chop_w": 0.72, "drag_w": 0.50},
                "4-": {"crosswind_w": 0.58, "chop_w": 0.52, "drag_w": 0.45},
                "8+": {"crosswind_w": 0.40, "chop_w": 0.35, "drag_w": 0.40},
            },
        }
        self.ctx_prep = CoxswainContextPrepService()
        self.norm_svc = ScullWelfordNormService()
        self.norm_svc.fit(
            [
                {"crosswind_mps": 1.8, "water_chop_mm": 22.0, "buoy_drag_coeff": 0.14},
                {"crosswind_mps": 2.4, "water_chop_mm": 28.0, "buoy_drag_coeff": 0.18},
                {"crosswind_mps": 3.1, "water_chop_mm": 35.0, "buoy_drag_coeff": 0.21},
                {"crosswind_mps": 3.8, "water_chop_mm": 40.0, "buoy_drag_coeff": 0.25},
            ]
        )

    def test_extreme_logits_decimal_parity(self) -> None:
        extreme_vectors = [
            [-500.0, 0.0, 500.0],
            [498.5, 500.0, 497.2, -490.0],
            [-500.0, -499.0, -501.0],
            [-800.0, -799.0, -801.0],
            [800.0, 0.0, -800.0],
        ]
        for vec in extreme_vectors:
            lse = shifted_logsumexp(vec)
            probs = shifted_softmax(vec, temperature=1.0)
            ref_lse, ref_probs = decimal_reference_softmax_vec(vec, temperature=1.0, digits=50)
            self.assertTrue(math.isfinite(lse))
            self.assertLess(abs(lse - ref_lse), 1e-6)
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            for p, rp in zip(probs, ref_probs):
                self.assertTrue(math.isfinite(p))
                self.assertLess(abs(p - rp), 1e-6)

        # Direct proof that naive unshifted exp(x) overflows or underflows to 0/0
        with self.assertRaises(OverflowError):
            math.exp(800.0)
        with self.assertRaises(ZeroDivisionError):
            exps = [math.exp(v) for v in (-800.0, -799.0)]
            _ = exps[0] / sum(exps)

    def test_helmholtz_ood_rejection(self) -> None:
        # Flat negative logits look confident under naive softmax but have high Helmholtz free energy
        ood_logits = [-5.0, -11.0, -13.0, -15.0]
        naive_top_prob = shifted_softmax(ood_logits, temperature=1.0)[0]
        self.assertGreater(naive_top_prob, 0.99)
        energy = helmholtz_free_energy(ood_logits, temperature=1.25)
        self.assertGreater(energy, self.policy["ood_energy_threshold"])

        ctx = self.ctx_prep.prepare_context(
            {
                "query_id": "Q-OOD-CHECK",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "SAFE-L1",
                        "lane_id": "LANE-01",
                        "shell_class": "4-",
                        "crosswind_mps": 2.1,
                        "water_chop_mm": 25.0,
                        "buoy_drag_coeff": 0.16,
                        "shelter_index": 0.90,
                        "base_affinity": 0.88,
                    },
                    {
                        "candidate_id": "WEAK-OOD-L2",
                        "lane_id": "LANE-02",
                        "shell_class": "1x",
                        "crosswind_mps": 4.2,
                        "water_chop_mm": 43.0,
                        "buoy_drag_coeff": 0.27,
                        "buoy_spacing_m": 10.0,
                        "shelter_index": 0.05,
                        "base_affinity": 0.02,
                    },
                    {
                        "candidate_id": "SQUALL-OOD-L3",
                        "lane_id": "LANE-03",
                        "shell_class": "1x",
                        "crosswind_mps": 22.0,
                        "water_chop_mm": 350.0,
                        "buoy_drag_coeff": 2.4,
                        "shelter_index": 0.10,
                        "base_affinity": 0.15,
                    },
                ],
            }
        )
        norms = self.norm_svc.transform_batch(ctx.candidates)
        ranker = RegattaSafetyRankerService()
        out = ranker.rank_single(
            query_id=ctx.query_id,
            candidates_with_norm=list(zip(ctx.candidates, norms)),
            policy=self.policy,
            config_hash="hash-ood-v1",
        )
        accepted_ids = [r.candidate_id for r in out.ranked_candidates]
        rejected_map = {r.candidate_id: r.ood_reason_code for r in out.ood_rejected_candidates}
        self.assertEqual(accepted_ids, ["SAFE-L1"])
        self.assertEqual(rejected_map["WEAK-OOD-L2"], REASON_OOD_FREE_ENERGY)
        self.assertEqual(rejected_map["SQUALL-OOD-L3"], REASON_OOD_EXTREME_HYDRO)

    def test_strict_batch_invariance(self) -> None:
        q_short = self.ctx_prep.prepare_context(
            {
                "query_id": "Q-SHORT",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "S-1",
                        "lane_id": "LANE-01",
                        "shell_class": "1x",
                        "crosswind_mps": 2.0,
                        "water_chop_mm": 24.0,
                        "buoy_drag_coeff": 0.16,
                        "shelter_index": 0.88,
                        "base_affinity": 0.84,
                    },
                    {
                        "candidate_id": "S-2",
                        "lane_id": "LANE-02",
                        "shell_class": "2x",
                        "crosswind_mps": 2.6,
                        "water_chop_mm": 31.0,
                        "buoy_drag_coeff": 0.20,
                        "shelter_index": 0.82,
                        "base_affinity": 0.79,
                    },
                ],
            }
        )
        q_long = self.ctx_prep.prepare_context(
            {
                "query_id": "Q-LONG",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": f"L-{i}",
                        "lane_id": f"LANE-0{i + 1}",
                        "shell_class": ("1x", "2x", "4-", "8+")[i % 4],
                        "crosswind_mps": 1.6 + 0.3 * i,
                        "water_chop_mm": 20.0 + 3.0 * i,
                        "buoy_drag_coeff": 0.14 + 0.02 * i,
                        "shelter_index": 0.90 - 0.03 * i,
                        "base_affinity": 0.85 - 0.02 * i,
                    }
                    for i in range(7)
                ],
            }
        )
        norm_short = self.norm_svc.transform_batch(q_short.candidates)
        norm_long = self.norm_svc.transform_batch(q_long.candidates)

        ranker = RegattaSafetyRankerService()
        single_res = ranker.rank_single(
            "Q-SHORT",
            list(zip(q_short.candidates, norm_short)),
            self.policy,
            "hash-bi-v1",
        )
        batch_res = ranker.rank_batch(
            [
                ("Q-SHORT", list(zip(q_short.candidates, norm_short))),
                ("Q-LONG", list(zip(q_long.candidates, norm_long))),
            ],
            self.policy,
            "hash-bi-v1",
        )[0]

        for a, b in zip(single_res.ranked_candidates, batch_res.ranked_candidates):
            self.assertEqual(a.candidate_id, b.candidate_id)
            self.assertLess(abs(a.raw_utility_logit - b.raw_utility_logit), 1e-6)
            self.assertLess(abs(a.helmholtz_free_energy - b.helmholtz_free_energy), 1e-6)
            self.assertLess(abs(a.selection_prob - b.selection_prob), 1e-6)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        ctx = self.ctx_prep.prepare_context(
            {
                "query_id": "Q-CACHE",
                "slot_start_utc": "2026-05-10T07:00:00Z",
                "slot_end_utc": "2026-05-10T08:00:00Z",
                "candidates": [
                    {
                        "candidate_id": "C-1",
                        "lane_id": "LANE-01",
                        "shell_class": "2x",
                        "crosswind_mps": 2.0,
                        "water_chop_mm": 25.0,
                        "buoy_drag_coeff": 0.16,
                    }
                ],
            }
        )
        norms = self.norm_svc.transform_batch(ctx.candidates)
        ranker = RegattaSafetyRankerService()
        first = ranker.rank_single("Q-CACHE", list(zip(ctx.candidates, norms)), self.policy, "hash-v1")
        second = ranker.rank_single("Q-CACHE", list(zip(ctx.candidates, norms)), self.policy, "hash-v1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        ranker.invalidate_cache("hash-v2")
        third = ranker.rank_single("Q-CACHE", list(zip(ctx.candidates, norms)), self.policy, "hash-v2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(ranker.invalidation_count, 1)

    def test_temperature_calibration_reduces_ece_on_overconfident_logits(self) -> None:
        raw_logits = [2.8, 2.2, 1.9, 1.4, -2.5, -2.1, -1.8, -1.5]
        labels = [1, 0, 1, 0, 0, 0, 1, 0]
        uncal_probs = [1.0 / (1.0 + math.exp(-x)) for x in raw_logits]
        cal_probs = [1.0 / (1.0 + math.exp(-(x / 2.2))) for x in raw_logits]
        ece_before = expected_calibration_error(uncal_probs, labels, num_bins=5)
        ece_after = expected_calibration_error(cal_probs, labels, num_bins=5)
        self.assertLess(ece_after, ece_before)

    def test_invalid_temperature_and_empty_logits_raise(self) -> None:
        with self.assertRaises(SafetyRankerError):
            shifted_logsumexp([])
        with self.assertRaises(SafetyRankerError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
