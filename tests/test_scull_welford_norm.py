"""Unit tests for scull_welford_norm single-pass standardization."""

from __future__ import annotations

import math
import statistics
import unittest

from rowing_lane_rank.scull_welford_norm import (
    ScullWelfordNormService,
    WelfordNormError,
    compute_single_feature_stats,
)


class TestScullWelfordNorm(unittest.TestCase):
    def test_large_offset_and_zero_variance_stability(self) -> None:
        base_offset = 1e5
        perturbations = [1e-4, 2e-4, 3e-4, 4e-4, 5e-4]
        shifted_values = [base_offset + d for d in perturbations]
        stat = compute_single_feature_stats(shifted_values, feature_name="crosswind_mps")

        # Naive two-pass E[x^2] - E[x]^2 can suffer cancellation; Welford tracks true variance
        expected_var = statistics.pvariance(perturbations)
        self.assertTrue(math.isfinite(stat.variance))
        self.assertGreaterEqual(stat.variance, 0.0)
        self.assertAlmostEqual(stat.variance, expected_var, places=14)
        self.assertAlmostEqual(stat.mean, base_offset + 3e-4, places=9)

        # Constant feature must not divide by zero; eps stays inside sqrt(var + eps)
        svc = ScullWelfordNormService()
        samples = [
            {"candidate_id": f"C-{i}", "crosswind_mps": 100000.0, "water_chop_mm": 25.0, "buoy_drag_coeff": 0.2}
            for i in range(4)
        ]
        snap, normed = svc.fit_transform(samples)
        for name in ("crosswind_mps", "water_chop_mm", "buoy_drag_coeff"):
            self.assertTrue(snap.features[name].is_constant)
            self.assertAlmostEqual(snap.features[name].safe_std, math.sqrt(svc.eps), places=15)
        for item in normed:
            self.assertEqual(item.z_l2_norm, 0.0)
            self.assertEqual(len(item.constant_features), 3)

    def test_naive_cancellation_counterexample_vs_welford(self) -> None:
        # Construct series where float(sum(x^2)/n - mean^2) loses precision or goes negative
        series = [1e8 + 1e-4 * i for i in range(1, 6)]
        naive_mean = sum(series) / len(series)
        naive_sq_mean = sum(x * x for x in series) / len(series)
        naive_var = naive_sq_mean - (naive_mean * naive_mean)

        welford_stat = compute_single_feature_stats(series, feature_name="crosswind_mps")
        true_var = 2e-8  # variance of [1e-4, 2e-4, 3e-4, 4e-4, 5e-4]
        self.assertGreater(abs(naive_var - true_var), 1.0)
        self.assertAlmostEqual(welford_stat.variance, true_var, places=11)

    def test_locked_snapshot_inference_is_batch_invariant(self) -> None:
        svc = ScullWelfordNormService()
        train = [
            {"crosswind_mps": 1.5, "water_chop_mm": 20.0, "buoy_drag_coeff": 0.14},
            {"crosswind_mps": 3.5, "water_chop_mm": 40.0, "buoy_drag_coeff": 0.26},
        ]
        snap = svc.fit(train)
        target = {"candidate_id": "T-1", "crosswind_mps": 2.2, "water_chop_mm": 28.0, "buoy_drag_coeff": 0.19}
        single_out = svc.transform_single(target, snapshot=snap)
        batch_out = svc.transform_batch(
            [
                target,
                {"candidate_id": "NOISE", "crosswind_mps": 18.0, "water_chop_mm": 220.0, "buoy_drag_coeff": 1.8},
            ],
            snapshot=snap,
        )[0]
        self.assertEqual(single_out.z_features, batch_out.z_features)
        self.assertEqual(single_out.z_l2_norm, batch_out.z_l2_norm)

    def test_finite_diff_gradient_remains_bounded_on_constant_feature(self) -> None:
        svc = ScullWelfordNormService()
        snap = svc.fit(
            [
                {"crosswind_mps": 2.5, "water_chop_mm": 30.0, "buoy_drag_coeff": 0.2},
                {"crosswind_mps": 2.5, "water_chop_mm": 30.0, "buoy_drag_coeff": 0.2},
            ]
        )
        grad = svc.finite_diff_z_gradient(
            {"crosswind_mps": 2.5, "water_chop_mm": 30.0, "buoy_drag_coeff": 0.2},
            feature_name="crosswind_mps",
            snapshot=snap,
        )
        self.assertTrue(math.isfinite(grad))
        self.assertAlmostEqual(grad, 1.0 / math.sqrt(svc.eps), delta=1.0)

    def test_diagnostic_report_captures_constant_and_z_max(self) -> None:
        svc = ScullWelfordNormService()
        snap, normed = svc.fit_transform(
            [
                {"candidate_id": "A", "crosswind_mps": 1.0, "water_chop_mm": 25.0, "buoy_drag_coeff": 0.1},
                {"candidate_id": "B", "crosswind_mps": 3.0, "water_chop_mm": 25.0, "buoy_drag_coeff": 0.3},
            ]
        )
        diag = svc.build_diagnostic_report(normed, snapshot=snap)
        self.assertEqual(diag.sample_count, 2)
        self.assertEqual(diag.constant_feature_names, ("water_chop_mm",))
        self.assertTrue(diag.all_finite)
        self.assertAlmostEqual(diag.max_abs_z, 1.0, places=5)

    def test_non_finite_and_empty_inputs_raise_explicit_errors(self) -> None:
        svc = ScullWelfordNormService()
        with self.assertRaises(WelfordNormError) as empty_err:
            svc.fit([])
        self.assertEqual(empty_err.exception.reason_code, "EMPTY_FIT_SET")

        with self.assertRaises(WelfordNormError) as nan_err:
            svc.fit([{"crosswind_mps": math.inf, "water_chop_mm": 20.0, "buoy_drag_coeff": 0.1}])
        self.assertEqual(nan_err.exception.reason_code, "NON_FINITE_FEATURE")


if __name__ == "__main__":
    unittest.main()
