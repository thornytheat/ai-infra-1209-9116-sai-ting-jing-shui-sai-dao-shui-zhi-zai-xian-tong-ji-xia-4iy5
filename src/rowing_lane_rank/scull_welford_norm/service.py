"""Welford single-pass standardization immune to large offsets and zero variance."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping

from rowing_lane_rank.scull_welford_norm.contracts import (
    DEFAULT_WELFORD_EPS,
    HYDRO_FEATURE_NAMES,
    NormDiagnosticReport,
    NormalizedHydroSample,
    WelfordFeatureStat,
    WelfordNormError,
    WelfordStatsSnapshot,
)


@dataclass
class _OnlineAccumulator:
    feature_name: str
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_value: float = math.inf
    max_value: float = -math.inf

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise WelfordNormError(
                "NON_FINITE_FEATURE",
                f"Feature '{self.feature_name}' received non-finite value {value!r}",
            )
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def finalize(self, ddof: int, eps: float) -> WelfordFeatureStat:
        if self.count == 0:
            raise WelfordNormError(
                "EMPTY_FEATURE_SERIES",
                f"Feature '{self.feature_name}' has zero observations",
            )
        denom = max(1, self.count - ddof)
        raw_var = 0.0 if self.count <= ddof else (self.m2 / float(denom))
        variance = max(0.0, raw_var)
        is_constant = (self.max_value == self.min_value) or (variance == 0.0)
        safe_std = math.sqrt(variance + eps)
        return WelfordFeatureStat(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=max(0.0, self.m2),
            variance=variance,
            safe_std=safe_std,
            eps=eps,
            is_constant=is_constant,
            min_value=self.min_value,
            max_value=self.max_value,
        )


def compute_single_feature_stats(
    values: Iterable[float],
    feature_name: str = "metric",
    ddof: int = 0,
    eps: float = DEFAULT_WELFORD_EPS,
) -> WelfordFeatureStat:
    """Compute single-pass Welford mean, non-negative variance, and guarded std."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise WelfordNormError("INVALID_EPS", f"eps must be positive finite, got {eps!r}")
    if ddof < 0:
        raise WelfordNormError("INVALID_DDOF", f"ddof must be non-negative, got {ddof}")
    acc = _OnlineAccumulator(feature_name=feature_name)
    for item in values:
        acc.update(float(item))
    return acc.finalize(ddof=ddof, eps=eps)


def standardize_scalar(value: float, stat: WelfordFeatureStat) -> float:
    """Standardize one observation using locked mean and sqrt(var + eps)."""
    if not math.isfinite(value):
        raise WelfordNormError(
            "NON_FINITE_FEATURE",
            f"Cannot standardize non-finite value {value!r} for '{stat.feature_name}'",
        )
    z_val = (value - stat.mean) / stat.safe_std
    if not math.isfinite(z_val):
        raise WelfordNormError(
            "NON_FINITE_Z",
            f"Standardized value became non-finite for '{stat.feature_name}'",
        )
    return z_val


class ScullWelfordNormService:
    """Single-pass Welford feature normalizer for flatwater rowing hydro metrics."""

    def __init__(
        self,
        feature_names: tuple[str, ...] = HYDRO_FEATURE_NAMES,
        ddof: int = 0,
        eps: float = DEFAULT_WELFORD_EPS,
    ) -> None:
        if not feature_names:
            raise WelfordNormError("EMPTY_FEATURE_LIST", "At least one feature name is required")
        if eps <= 0.0 or not math.isfinite(eps):
            raise WelfordNormError("INVALID_EPS", f"eps must be positive finite, got {eps!r}")
        if ddof < 0:
            raise WelfordNormError("INVALID_DDOF", f"ddof must be non-negative, got {ddof}")
        self.feature_names = tuple(feature_names)
        self.ddof = ddof
        self.eps = eps
        self._snapshot: WelfordStatsSnapshot | None = None

    @property
    def snapshot(self) -> WelfordStatsSnapshot | None:
        return self._snapshot

    def _extract_feature_value(self, item: Any, name: str) -> float:
        if isinstance(item, Mapping):
            if name not in item:
                raise WelfordNormError("MISSING_FEATURE", f"Missing feature '{name}' in mapping")
            raw = item[name]
        else:
            if not hasattr(item, name):
                raise WelfordNormError("MISSING_FEATURE", f"Missing attribute '{name}' on sample")
            raw = getattr(item, name)
        if isinstance(raw, bool):
            raise WelfordNormError("INVALID_FEATURE_TYPE", f"Boolean not allowed for '{name}'")
        val = float(raw)
        if not math.isfinite(val):
            raise WelfordNormError("NON_FINITE_FEATURE", f"Feature '{name}' is non-finite: {raw!r}")
        return val

    def _extract_candidate_id(self, item: Any, fallback_idx: int) -> str:
        if isinstance(item, Mapping):
            cid = item.get("candidate_id")
        else:
            cid = getattr(item, "candidate_id", None)
        return str(cid) if cid else f"SAMPLE-{fallback_idx}"

    def fit(self, samples: Iterable[Any]) -> WelfordStatsSnapshot:
        """Fit Welford mean and variance across all configured hydro features in one pass."""
        sample_list = list(samples)
        if not sample_list:
            raise WelfordNormError("EMPTY_FIT_SET", "Cannot fit Welford normalizer on empty samples")

        accumulators = {name: _OnlineAccumulator(feature_name=name) for name in self.feature_names}
        for sample in sample_list:
            for name in self.feature_names:
                val = self._extract_feature_value(sample, name)
                accumulators[name].update(val)

        finalized = {
            name: acc.finalize(ddof=self.ddof, eps=self.eps)
            for name, acc in accumulators.items()
        }
        fingerprint_payload = {
            "ddof": self.ddof,
            "eps": self.eps,
            "count": len(sample_list),
            "features": {
                name: {
                    "mean": round(stat.mean, 12),
                    "variance": round(stat.variance, 12),
                }
                for name, stat in finalized.items()
            },
        }
        stats_version = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        self._snapshot = WelfordStatsSnapshot(
            stats_version=stats_version,
            ddof=self.ddof,
            eps=self.eps,
            sample_count=len(sample_list),
            features=finalized,
        )
        return self._snapshot

    def transform_single(
        self,
        sample: Any,
        snapshot: WelfordStatsSnapshot | None = None,
        sample_idx: int = 0,
    ) -> NormalizedHydroSample:
        """Transform one sample deterministically using locked snapshot statistics."""
        active = snapshot or self._snapshot
        if active is None:
            raise WelfordNormError(
                "UNFITTED_NORMALIZER",
                "Welford normalizer must be fitted or given a snapshot before transform",
            )
        cid = self._extract_candidate_id(sample, sample_idx)
        raw_map: dict[str, float] = {}
        z_map: dict[str, float] = {}
        const_names: list[str] = []
        sq_sum = 0.0

        for name in self.feature_names:
            stat = active.get_feature(name)
            raw_val = self._extract_feature_value(sample, name)
            z_val = standardize_scalar(raw_val, stat)
            raw_map[name] = raw_val
            z_map[name] = z_val
            sq_sum += z_val * z_val
            if stat.is_constant:
                const_names.append(name)

        return NormalizedHydroSample(
            candidate_id=cid,
            raw_features=raw_map,
            z_features=z_map,
            z_l2_norm=math.sqrt(sq_sum),
            constant_features=tuple(const_names),
        )

    def transform_batch(
        self,
        samples: Iterable[Any],
        snapshot: WelfordStatsSnapshot | None = None,
    ) -> tuple[NormalizedHydroSample, ...]:
        """Transform a batch elementwise with zero cross-sample coupling."""
        active = snapshot or self._snapshot
        return tuple(
            self.transform_single(sample, snapshot=active, sample_idx=idx)
            for idx, sample in enumerate(samples)
        )

    def fit_transform(
        self,
        samples: Iterable[Any],
    ) -> tuple[WelfordStatsSnapshot, tuple[NormalizedHydroSample, ...]]:
        """Fit on samples and transform each sample in a deterministic two-stage pass."""
        materialized = list(samples)
        snap = self.fit(materialized)
        transformed = self.transform_batch(materialized, snapshot=snap)
        return snap, transformed

    def build_diagnostic_report(
        self,
        normalized: Iterable[NormalizedHydroSample],
        snapshot: WelfordStatsSnapshot | None = None,
    ) -> NormDiagnosticReport:
        active = snapshot or self._snapshot
        if active is None:
            raise WelfordNormError("UNFITTED_NORMALIZER", "No active Welford snapshot available")
        items = list(normalized)
        const_names = tuple(
            name for name, stat in active.features.items() if stat.is_constant
        )
        max_abs_z = 0.0
        all_finite = True
        for item in items:
            for val in item.z_features.values():
                if not math.isfinite(val):
                    all_finite = False
                else:
                    max_abs_z = max(max_abs_z, abs(val))
        return NormDiagnosticReport(
            sample_count=len(items),
            constant_feature_names=const_names,
            max_abs_z=max_abs_z,
            all_finite=all_finite,
            stats_version=active.stats_version,
        )

    def finite_diff_z_gradient(
        self,
        sample: Any,
        feature_name: str,
        snapshot: WelfordStatsSnapshot | None = None,
        step: float = 1e-5,
    ) -> float:
        """Compute finite-difference sensitivity dz/dx to verify bounded gradients."""
        active = snapshot or self._snapshot
        if active is None:
            raise WelfordNormError("UNFITTED_NORMALIZER", "No active Welford snapshot available")
        stat = active.get_feature(feature_name)
        base_val = self._extract_feature_value(sample, feature_name)
        z_plus = standardize_scalar(base_val + step, stat)
        z_minus = standardize_scalar(base_val - step, stat)
        grad = (z_plus - z_minus) / (2.0 * step)
        if not math.isfinite(grad):
            raise WelfordNormError("NON_FINITE_GRADIENT", f"Gradient overflow on '{feature_name}'")
        return grad
