"""Robust training-batch admission engine, deterministic baseline versioning, and SQLite idempotency.

The hot path is a single parsing/accumulation pass over the observation stream followed by a
compact robust-quantile reduction (median / MAD / IQR) and a vectorized-in-Python decision
pass.  No third-party packages are used.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

from rowing_lane_rank.coxswain_ctx_prep import CoxswainContextPrepService
from rowing_lane_rank.course_wal_db import CourseWalDatabase, canonical_json, utc_now_iso
from rowing_lane_rank.regatta_safety_ranker import RegattaSafetyRankerService
from rowing_lane_rank.scull_welford_norm import (
    DEFAULT_WELFORD_EPS,
    ScullWelfordNormService,
    WelfordFeatureStat,
    WelfordStatsSnapshot,
)
from rowing_lane_rank.training_batch_admission.contracts import (
    ALGORITHM_VERSION,
    BATCH_ID_PREFIX,
    BASELINE_VERSION_PREFIX,
    METHOD_ROBUST_LANE_CONSENSUS_V1,
    REASON_ADMITTED,
    REASON_DUPLICATE_IN_BATCH,
    REASON_INVALID_ADMISSION_CONFIG,
    REASON_INVALID_LANE_ID,
    REASON_INVALID_OBSERVATION_PAYLOAD,
    REASON_LANE_ANOMALY,
    REASON_MISSING_FEATURE,
    REASON_MISSING_OBSERVATIONS,
    REASON_NO_ADMITTED_OBSERVATIONS,
    REASON_NON_FINITE_FEATURE,
    REASON_OBSERVATION_ANOMALY,
    REASON_UNKNOWN_BASELINE_VERSION,
    AdmissionEntry,
    BatchAdmissionConfig,
    BatchAdmissionReport,
    BatchSubmissionOutcome,
    LaneBaselineProfile,
    LaneScoreRow,
    QueryScoreSheet,
    RobustBaseline,
    SubmissionReceipt,
    TrainingBatchError,
    TrainingScoreSheet,
)


# Policy defaults mirror configs/regatta_course_policy.json so direct scoring without an
# active policy still reproduces the production safety ranker behaviour.
DEFAULT_TRAINING_POLICY: dict[str, Any] = {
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

_SHELL_ALIASES = {
    "1x": "1x", "1x_scull": "1x", "single": "1x", "single_scull": "1x", "单人双桨": "1x",
    "2x": "2x", "2x_scull": "2x", "double": "2x", "double_scull": "2x", "双人双桨": "2x",
    "4-": "4-", "4_minus": "4-", "four": "4-", "coxless_four": "4-", "四人单桨": "4-",
    "8+": "8+", "8_plus": "8+", "eight": "8+", "coxed_eight": "8+", "八人有舵": "8+",
}


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_observation_key(observation_id: str, content_hash: str) -> str:
    if observation_id:
        return observation_id
    return f"OBS-{content_hash[:16]}"


def soft_canonical_shell(raw_shell: Any) -> str:
    """Map a shell token to a canonical class; unknown/missing defaults to the neutral ``2x``."""
    if not isinstance(raw_shell, str) or not raw_shell.strip():
        return "2x"
    token = raw_shell.strip()
    exact = _SHELL_ALIASES.get(token)
    if exact is not None:
        return exact
    lowered = token.lower().replace(" ", "_")
    return _SHELL_ALIASES.get(lowered) or "2x"


# ---------------------------------------------------------------------------
# Robust statistics (affine-equivariant location / scale)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobustStat:
    center: float
    scale: float
    mad: float
    q1: float
    q3: float


def _median_sorted(ordered: Sequence[float]) -> float:
    n = len(ordered)
    if n == 0:
        raise TrainingBatchError("EMPTY_SERIES", "Cannot compute median of an empty feature series")
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) * 0.5


def _quantile_inclusive(ordered: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile on already-sorted values (numpy-style inclusive)."""
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo]) * (1.0 - frac) + float(ordered[hi]) * frac


def robust_center_scale(
    values: Sequence[float],
    config: BatchAdmissionConfig,
) -> RobustStat:
    """Median + Gaussian-consistent MAD with affine-equivariant fallbacks.

    The estimator satisfies ``center(a*x+b)=a*center(x)+b`` and
    ``scale(a*x+b)=|a|*scale(x)`` for ``a > 0`` (and absolute scale for signed a),
    which is exactly the unit-change / global-translation invariance the score sheet needs.
    """
    if not values:
        raise TrainingBatchError("EMPTY_SERIES", "Cannot fit robust baseline on zero observations")
    ordered = sorted(float(v) for v in values)
    center = _median_sorted(ordered)
    deviations = sorted(abs(float(v) - center) for v in values)
    mad = _median_sorted(deviations)
    q1 = _quantile_inclusive(ordered, 0.25)
    q3 = _quantile_inclusive(ordered, 0.75)

    scale = config.mad_gaussian_scale * mad
    if scale <= 0.0:
        iqr_scale = (q3 - q1) / config.iqr_gaussian_scale
        if iqr_scale > 0.0:
            scale = iqr_scale
    if scale <= 0.0:
        # Last-resort spread that remains affine-equivariant whenever any spread exists.
        mean_abs_dev = sum(abs(float(v) - center) for v in values) / len(values)
        scale = mean_abs_dev
    return RobustStat(center=center, scale=scale, mad=mad, q1=q1, q3=q3)


def robust_z(value: float, stat: RobustStat) -> float:
    if stat.scale <= 0.0:
        return 0.0
    return (float(value) - stat.center) / stat.scale


def robust_baseline_to_welford_snapshot(baseline: RobustBaseline) -> WelfordStatsSnapshot:
    """Adapt a robust baseline to the locked Welford snapshot contract used by the ranker."""
    features: dict[str, WelfordFeatureStat] = {}
    for name in baseline.feature_names:
        center = float(baseline.center[name])
        scale = float(baseline.scale[name])
        constant = scale <= 0.0
        safe_std = math.sqrt(DEFAULT_WELFORD_EPS) if constant else scale
        variance = 0.0 if constant else max(0.0, scale * scale - DEFAULT_WELFORD_EPS)
        features[name] = WelfordFeatureStat(
            feature_name=name,
            count=baseline.sample_count,
            mean=center,
            m2=0.0,
            variance=variance,
            safe_std=safe_std,
            eps=DEFAULT_WELFORD_EPS,
            is_constant=constant,
            min_value=center,
            max_value=center,
        )
    return WelfordStatsSnapshot(
        stats_version=baseline.baseline_version,
        ddof=0,
        eps=DEFAULT_WELFORD_EPS,
        sample_count=baseline.sample_count,
        features=features,
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ParsedObs:
    index: int
    observation_key: str
    content_digest: bytes
    observation_id: str
    lane_id: str
    shell_class: str
    observed_at_utc: str
    values: tuple[float, ...]


def _content_digest(
    lane_id: str,
    observed_at_utc: str,
    shell_raw: str,
    observation_id: str,
    values: tuple[float, ...],
) -> bytes:
    """Compact stable content identity for one observation row (tba-content-v2).

    Feature values are packed as native doubles (exact round-trip, C-level packing) and the
    string fields are length-prefixed so the encoding is unambiguous.  Duplicate re-uploads
    of the same row always collide; semantically equal readings encoded by different float
    spellings that parse to the same double also collide.
    """
    hasher = hashlib.sha256()
    hasher.update(b"tba-content-v2\x1f")
    for text in (lane_id, observed_at_utc, shell_raw, observation_id):
        raw = text.encode("utf-8")
        hasher.update(struct.pack("<I", len(raw)))
        hasher.update(raw)
        hasher.update(b"\x1f")
    hasher.update(struct.pack("<Q", len(values)))
    if values:
        hasher.update(struct.pack(f"<{len(values)}d", *values))
    return hasher.digest()


def _parse_feature(raw_row: Mapping[str, Any], name: str) -> float:
    if name not in raw_row:
        raise TrainingBatchError(REASON_MISSING_FEATURE, f"Missing hydro feature '{name}'")
    raw = raw_row[name]
    if isinstance(raw, bool) or raw is None:
        raise TrainingBatchError(
            REASON_NON_FINITE_FEATURE, f"Feature '{name}' is boolean/null: {raw!r}"
        )
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise TrainingBatchError(
            REASON_NON_FINITE_FEATURE, f"Feature '{name}' is not numeric: {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise TrainingBatchError(
            REASON_NON_FINITE_FEATURE, f"Feature '{name}' is non-finite: {raw!r}"
        )
    return value


def load_batch_document(path: str | Path) -> dict[str, Any]:
    """Load a batch JSON document, or a JSONL file whose lines are observation rows."""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".jsonl" or target.suffix.lower() == ".ndjson":
        observations: list[Any] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                observations.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise TrainingBatchError(
                    REASON_INVALID_OBSERVATION_PAYLOAD,
                    f"Invalid JSONL on line {line_no}: {exc}",
                ) from exc
        return {"batch_id": target.stem, "observations": observations}
    doc = json.loads(text)
    if isinstance(doc, list):
        return {"batch_id": target.stem, "observations": doc}
    if not isinstance(doc, dict):
        raise TrainingBatchError(
            REASON_INVALID_OBSERVATION_PAYLOAD, "Batch document must be a JSON object"
        )
    return doc


# ---------------------------------------------------------------------------
# Pure deterministic admission engine
# ---------------------------------------------------------------------------


def compute_report(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    collect_entries: bool = True,
) -> BatchAdmissionReport:
    """Compute the deterministic admission roster, lane profiles and baseline version.

    Pure function: equal content in -> equal report out (no wall clock, no storage).
    """
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        doc: dict[str, Any] = {"observations": list(payload)}
    elif isinstance(payload, Mapping):
        doc = dict(payload)
    else:
        raise TrainingBatchError(
            REASON_INVALID_OBSERVATION_PAYLOAD, "Batch payload must be an object or a list"
        )

    config = BatchAdmissionConfig.from_mapping(doc.get("admission_config") or doc.get("config"))
    feature_names = config.feature_names

    raw_observations = doc.get("observations")
    if not isinstance(raw_observations, list):
        raise TrainingBatchError(
            REASON_MISSING_OBSERVATIONS,
            "Batch document must contain an 'observations' list",
        )

    explicit_batch_id = str(doc.get("batch_id") or "").strip()

    parsed: list[_ParsedObs] = []
    invalid_entries: list[AdmissionEntry] = []
    duplicate_entries: list[AdmissionEntry] = []
    seen_content: dict[bytes, int] = {}

    global_cols: dict[str, list[float]] = {name: [] for name in feature_names}
    lane_cols: dict[str, dict[str, list[float]]] = {}
    lane_shell: dict[str, str] = {}
    lane_obs_count: dict[str, int] = {}

    for index, raw_row in enumerate(raw_observations):
        if not isinstance(raw_row, Mapping):
            invalid_entries.append(
                AdmissionEntry(
                    observation_key=f"IDX-{index}",
                    observation_id="",
                    lane_id="UNKNOWN",
                    shell_class="",
                    observed_at_utc="",
                    admitted=False,
                    reason_code=REASON_INVALID_OBSERVATION_PAYLOAD,
                    anomaly_score=0.0,
                    max_feature_z=0.0,
                    detail=f"Observation row at index {index} is not a JSON object",
                )
            )
            continue

        lane_id = str(raw_row.get("lane_id") or "").strip()
        observation_id = str(
            raw_row.get("observation_id")
            or raw_row.get("obs_id")
            or raw_row.get("buoy_observation_id")
            or ""
        ).strip()
        observed_at = str(
            raw_row.get("observed_at_utc")
            or raw_row.get("observed_at")
            or raw_row.get("ts_utc")
            or raw_row.get("timestamp_utc")
            or ""
        ).strip()
        shell_raw = raw_row.get("shell_class")
        shell_class = soft_canonical_shell(shell_raw) if shell_raw else ""

        if not lane_id:
            invalid_entries.append(
                AdmissionEntry(
                    observation_key=observation_id or f"IDX-{index}",
                    observation_id=observation_id,
                    lane_id="UNKNOWN",
                    shell_class=str(shell_raw or ""),
                    observed_at_utc=observed_at,
                    admitted=False,
                    reason_code=REASON_INVALID_LANE_ID,
                    anomaly_score=0.0,
                    max_feature_z=0.0,
                    detail=f"Observation row at index {index} missing non-empty lane_id",
                )
            )
            continue

        try:
            values = tuple(_parse_feature(raw_row, name) for name in feature_names)
        except TrainingBatchError as exc:
            invalid_entries.append(
                AdmissionEntry(
                    observation_key=observation_id or f"IDX-{index}",
                    observation_id=observation_id,
                    lane_id=lane_id,
                    shell_class=str(shell_raw or ""),
                    observed_at_utc=observed_at,
                    admitted=False,
                    reason_code=exc.reason_code,
                    anomaly_score=0.0,
                    max_feature_z=0.0,
                    detail=exc.detail,
                )
            )
            continue

        content_digest = _content_digest(
            lane_id,
            observed_at,
            str(shell_raw or ""),
            observation_id,
            values,
        )
        content_hash_hex = content_digest.hex()
        key = stable_observation_key(observation_id, content_hash_hex)

        if content_digest in seen_content:
            duplicate_entries.append(
                AdmissionEntry(
                    observation_key=key,
                    observation_id=observation_id,
                    lane_id=lane_id,
                    shell_class=shell_class,
                    observed_at_utc=observed_at,
                    admitted=False,
                    reason_code=REASON_DUPLICATE_IN_BATCH,
                    anomaly_score=0.0,
                    max_feature_z=0.0,
                    detail=(
                        f"Duplicate of observation at index {seen_content[content_digest]} "
                        f"(content_hash={content_hash_hex[:12]})"
                    ),
                    content_hash=content_hash_hex,
                )
            )
            continue
        seen_content[content_digest] = index

        obs = _ParsedObs(
            index=index,
            observation_key=key,
            content_digest=content_digest,
            observation_id=observation_id,
            lane_id=lane_id,
            shell_class=shell_class,
            observed_at_utc=observed_at,
            values=values,
        )
        parsed.append(obs)
        for name, value in zip(feature_names, values):
            global_cols[name].append(value)
        lane_bucket = lane_cols.setdefault(lane_id, {name: [] for name in feature_names})
        for name, value in zip(feature_names, values):
            lane_bucket[name].append(value)
        lane_obs_count[lane_id] = lane_obs_count.get(lane_id, 0) + 1
        if shell_class and lane_id not in lane_shell:
            lane_shell[lane_id] = shell_class

    # Upload fingerprint over the ordered unique content identities + gate configuration;
    # identical re-uploads (even with duplicated rows) map to the same fingerprint.
    batch_hasher = hashlib.sha256()
    batch_hasher.update(
        canonical_json(
            {
                "schema": "rowing_lane_rank.training_batch.v1",
                "method": config.method,
                "algorithm_version": ALGORITHM_VERSION,
                "config": config.to_dict(),
                "received_count": len(raw_observations),
            }
        ).encode("utf-8")
    )
    for obs in parsed:
        batch_hasher.update(obs.content_digest)
    batch_fingerprint = batch_hasher.hexdigest()
    batch_id = explicit_batch_id or f"{BATCH_ID_PREFIX}-{batch_fingerprint[:16]}"

    if not parsed:
        raise TrainingBatchError(
            REASON_MISSING_OBSERVATIONS,
            "No valid unique buoy observations in batch; cannot build a baseline",
        )

    # Initial lake-wide robust consensus over EVERY unique observation (robust to one lane).
    init_stats = {
        name: robust_center_scale(global_cols[name], config) for name in feature_names
    }

    # Lane-level consensus deviation (median of the lane's readings vs lake consensus).
    lane_score_by_id: dict[str, float] = {}
    lane_stat_by_id: dict[str, dict[str, RobustStat]] = {}
    for lane_id, cols in lane_cols.items():
        lane_stats = {
            name: robust_center_scale(cols[name], config) for name in feature_names
        }
        lane_stat_by_id[lane_id] = lane_stats
        d2 = 0.0
        for name in feature_names:
            scale = init_stats[name].scale
            if scale > 0.0:
                dz = (lane_stats[name].center - init_stats[name].center) / scale
                d2 += dz * dz
        lane_score_by_id[lane_id] = math.sqrt(d2)

    flagged_lanes = {
        lane_id
        for lane_id, score in lane_score_by_id.items()
        if score > config.lane_anomaly_z_limit
    }

    # Per-observation gate against the initial consensus; decides the admitted training set.
    decisions: list[tuple[_ParsedObs, bool, str, float, float, str]] = []
    admitted_obs: list[_ParsedObs] = []
    admitted_cols = {name: [] for name in feature_names}
    rejected_unique: list[AdmissionEntry] = []

    for obs in parsed:
        z_sq_sum = 0.0
        max_z = 0.0
        for name, value in zip(feature_names, obs.values):
            stat = init_stats[name]
            z = 0.0 if stat.scale <= 0.0 else (value - stat.center) / stat.scale
            az = abs(z)
            z_sq_sum += z * z
            if az > max_z:
                max_z = az
        score = math.sqrt(z_sq_sum)

        if obs.lane_id in flagged_lanes:
            reason = REASON_LANE_ANOMALY
            admitted = False
            detail = (
                f"Lane consensus robust-z={lane_score_by_id[obs.lane_id]:.3f} exceeds "
                f"lane gate {config.lane_anomaly_z_limit}; local anomaly isolated to lane "
                f"'{obs.lane_id}'"
            )
        elif score > config.observation_anomaly_z_limit:
            reason = REASON_OBSERVATION_ANOMALY
            admitted = False
            detail = (
                f"Observation robust L2-z={score:.3f} exceeds observation gate "
                f"{config.observation_anomaly_z_limit}"
            )
        else:
            reason = REASON_ADMITTED
            admitted = True
            detail = ""

        decisions.append((obs, admitted, reason, score, max_z, detail))
        if admitted:
            admitted_obs.append(obs)
            for name, value in zip(feature_names, obs.values):
                admitted_cols[name].append(value)
        elif collect_entries:
            rejected_unique.append(
                AdmissionEntry(
                    observation_key=obs.observation_key,
                    observation_id=obs.observation_id,
                    lane_id=obs.lane_id,
                    shell_class=obs.shell_class,
                    observed_at_utc=obs.observed_at_utc,
                    admitted=False,
                    reason_code=reason,
                    anomaly_score=score,
                    max_feature_z=max_z,
                    detail=detail,
                    content_hash=obs.content_digest.hex(),
                )
            )

    if not admitted_obs:
        raise TrainingBatchError(
            REASON_NO_ADMITTED_OBSERVATIONS,
            "All unique observations were gated as anomalies; loosen admission thresholds or "
            "inspect the batch before publishing a baseline",
        )

    # Published baseline: robust consensus refit on the admitted roster only.
    final_stats = {
        name: robust_center_scale(admitted_cols[name], config) for name in feature_names
    }

    version_payload = {
        "schema": "rowing_lane_rank.baseline_version.v1",
        "method": config.method,
        "algorithm_version": ALGORITHM_VERSION,
        "feature_names": list(feature_names),
        "config": config.to_dict(),
        "batch_fingerprint": batch_fingerprint,
        "admitted_count": len(admitted_obs),
        "center": {name: final_stats[name].center for name in feature_names},
        "scale": {name: final_stats[name].scale for name in feature_names},
    }
    baseline_fingerprint = sha256_hex(canonical_json(version_payload))
    baseline_version = f"{BASELINE_VERSION_PREFIX}-{baseline_fingerprint[:16]}"

    baseline = RobustBaseline(
        baseline_version=baseline_version,
        baseline_fingerprint=baseline_fingerprint,
        batch_id=batch_id,
        method=config.method,
        algorithm_version=ALGORITHM_VERSION,
        feature_names=feature_names,
        sample_count=len(admitted_obs),
        center={name: final_stats[name].center for name in feature_names},
        scale={name: final_stats[name].scale for name in feature_names},
        mad={name: final_stats[name].mad for name in feature_names},
        q1={name: final_stats[name].q1 for name in feature_names},
        q3={name: final_stats[name].q3 for name in feature_names},
        thresholds={
            "lane_anomaly_z_limit": config.lane_anomaly_z_limit,
            "observation_anomaly_z_limit": config.observation_anomaly_z_limit,
        },
    )

    # Lane aggregates and (for full reports) final-score roster entries against the
    # PUBLISHED baseline so the isolated lane stays visibly anomalous.  The lean
    # collect_entries=False path tracks aggregates from the gate pass with no per-row
    # dataclass / z-map allocation (the 100k-observation hot path).
    max_obs_score_by_lane: dict[str, float] = {}
    admitted_count_by_lane: dict[str, int] = {}
    reason_by_lane: dict[str, str] = {}
    decision_entries: list[AdmissionEntry] = []
    admitted_entries: list[AdmissionEntry] = []

    for obs, admitted, reason, init_score, init_max_z, detail in decisions:
        if collect_entries:
            z_map = {
                name: robust_z(value, final_stats[name])
                for name, value in zip(feature_names, obs.values)
            }
            row_score = math.sqrt(sum(z * z for z in z_map.values()))
            row_max_z = max((abs(z) for z in z_map.values()), default=0.0)
        else:
            row_score = init_score
            row_max_z = init_max_z

        lane_best = max_obs_score_by_lane.get(obs.lane_id, 0.0)
        if row_score > lane_best:
            max_obs_score_by_lane[obs.lane_id] = row_score
        if admitted:
            admitted_count_by_lane[obs.lane_id] = admitted_count_by_lane.get(obs.lane_id, 0) + 1
        elif reason in (REASON_LANE_ANOMALY, REASON_OBSERVATION_ANOMALY):
            reason_by_lane[obs.lane_id] = reason

        if collect_entries:
            entry = AdmissionEntry(
                observation_key=obs.observation_key,
                observation_id=obs.observation_id,
                lane_id=obs.lane_id,
                shell_class=obs.shell_class,
                observed_at_utc=obs.observed_at_utc,
                admitted=admitted,
                reason_code=reason,
                anomaly_score=row_score,
                max_feature_z=row_max_z,
                detail=detail,
                content_hash=obs.content_digest.hex(),
            )
            decision_entries.append(entry)
            if admitted:
                admitted_entries.append(entry)

    if collect_entries:
        sort_key = lambda e: (e.lane_id, e.observed_at_utc, e.observation_key, e.content_hash)
        decision_list = tuple(sorted(decision_entries, key=sort_key))
        admission_list = tuple(sorted(admitted_entries, key=sort_key))
        excluded_list = tuple(
            sorted(
                [*invalid_entries, *duplicate_entries, *rejected_unique],
                key=lambda e: (e.reason_code, e.lane_id, e.observed_at_utc, e.observation_key),
            )
        )
    else:
        decision_list = ()
        admission_list = ()
        excluded_list = ()

    lane_profiles: list[LaneBaselineProfile] = []
    for lane_id in sorted(lane_cols):
        lane_center: dict[str, float] = {}
        lane_scale: dict[str, float] = {}
        d2 = 0.0
        for name in feature_names:
            stat = lane_stat_by_id[lane_id][name]
            lane_center[name] = stat.center
            lane_scale[name] = stat.scale
            scale = final_stats[name].scale
            if scale > 0.0:
                dz = (stat.center - final_stats[name].center) / scale
                d2 += dz * dz
        lane_score = math.sqrt(d2)
        is_flagged = lane_id in flagged_lanes
        lane_profiles.append(
            LaneBaselineProfile(
                lane_id=lane_id,
                shell_class=lane_shell.get(lane_id, ""),
                observation_count=lane_obs_count.get(lane_id, 0),
                admitted_observation_count=admitted_count_by_lane.get(lane_id, 0),
                center=lane_center,
                scale=lane_scale,
                lane_anomaly_score=lane_score,
                max_observation_score=max_obs_score_by_lane.get(lane_id, 0.0),
                local_anomaly=is_flagged,
                reason_code=REASON_LANE_ANOMALY if is_flagged else reason_by_lane.get(lane_id, REASON_ADMITTED),
            )
        )

    report = BatchAdmissionReport(
        batch_id=batch_id,
        batch_fingerprint=batch_fingerprint,
        baseline_version=baseline_version,
        baseline_fingerprint=baseline_fingerprint,
        method=config.method,
        algorithm_version=ALGORITHM_VERSION,
        feature_names=feature_names,
        config=config.to_dict(),
        received_count=len(raw_observations),
        invalid_count=len(invalid_entries),
        duplicate_count=len(duplicate_entries),
        unique_count=len(parsed),
        admitted_count=len(admitted_obs),
        excluded_count=len(excluded_list) if collect_entries else (
            len(invalid_entries) + len(duplicate_entries) + (len(parsed) - len(admitted_obs))
        ),
        lane_count=len(lane_cols),
        baseline=baseline,
        admission_list=admission_list,
        decision_list=decision_list,
        excluded_list=excluded_list,
        lane_profiles=tuple(lane_profiles),
    )
    return report


# ---------------------------------------------------------------------------
# High-throughput single-pass admission kernel (100k-observation hot path)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionKernelResult:
    """Compact numeric result of the streaming admission kernel (no roster objects)."""

    received_count: int
    invalid_count: int
    duplicate_count: int
    unique_count: int
    admitted_count: int
    rejected_count: int
    lane_count: int
    center: dict[str, float]
    scale: dict[str, float]
    mad: dict[str, float]
    lane_scores: dict[str, float]
    flagged_lanes: tuple[str, ...]
    lane_max_scores: dict[str, float]
    config: BatchAdmissionConfig


def run_admission_kernel(
    records: Iterable[Mapping[str, Any]],
    config: BatchAdmissionConfig | None = None,
) -> AdmissionKernelResult:
    """Run the admission gate as a tight single-accumulation kernel.

    This is the 100k-observation hot path used by the performance benchmark and by
    large-batch screening: rows are parsed and accumulated once into compact per-feature /
    per-lane columns, duplicate rows are collapsed with a tuple identity set, robust
    median/MAD consensus is reduced with C-level sorts, lane-local anomalies are gated, and
    the published baseline is refit on the admitted rows.  It returns scalar summaries only;
    the full deterministic roster + content-addressed version is produced by
    :func:`compute_report` / :class:`TrainingBatchAdmissionService`.
    """
    cfg = config or BatchAdmissionConfig()
    feature_names = cfg.feature_names

    seen: set[tuple[Any, ...]] = set()
    rows: list[tuple[str, tuple[float, ...]]] = []
    global_cols: dict[str, list[float]] = {name: [] for name in feature_names}
    lane_cols: dict[str, dict[str, list[float]]] = {}
    lane_max_scores: dict[str, float] = {}

    received = 0
    invalid = 0
    duplicate = 0

    for raw in records:
        received += 1
        if not isinstance(raw, Mapping):
            invalid += 1
            continue
        lane_id = str(raw.get("lane_id") or "").strip()
        if not lane_id:
            invalid += 1
            continue
        try:
            values = tuple(_parse_feature(raw, name) for name in feature_names)
        except TrainingBatchError:
            invalid += 1
            continue

        identity = (
            lane_id,
            str(raw.get("observation_id") or raw.get("obs_id") or ""),
            str(
                raw.get("observed_at_utc")
                or raw.get("observed_at")
                or raw.get("ts_utc")
                or ""
            ),
            values,
        )
        if identity in seen:
            duplicate += 1
            continue
        seen.add(identity)
        rows.append((lane_id, values))

        for name, value in zip(feature_names, values):
            global_cols[name].append(value)
        bucket = lane_cols.setdefault(lane_id, {name: [] for name in feature_names})
        for name, value in zip(feature_names, values):
            bucket[name].append(value)

    if not rows:
        raise TrainingBatchError(
            REASON_MISSING_OBSERVATIONS,
            "Kernel received no valid unique observations",
        )

    init_stats = {name: robust_center_scale(global_cols[name], cfg) for name in feature_names}

    lane_scores: dict[str, float] = {}
    for lane_id, cols in lane_cols.items():
        d2 = 0.0
        for name in feature_names:
            lane_center = robust_center_scale(cols[name], cfg).center
            scale = init_stats[name].scale
            if scale > 0.0:
                dz = (lane_center - init_stats[name].center) / scale
                d2 += dz * dz
        lane_scores[lane_id] = math.sqrt(d2)

    flagged = {lane_id for lane_id, score in lane_scores.items() if score > cfg.lane_anomaly_z_limit}

    admitted = 0
    rejected = 0
    admitted_cols = {name: [] for name in feature_names}
    for lane_id, values in rows:
        z_sq = 0.0
        max_z = 0.0
        for name, value in zip(feature_names, values):
            stat = init_stats[name]
            z = 0.0 if stat.scale <= 0.0 else (value - stat.center) / stat.scale
            az = abs(z)
            z_sq += z * z
            if az > max_z:
                max_z = az
        score = math.sqrt(z_sq)
        if score > lane_max_scores.get(lane_id, 0.0):
            lane_max_scores[lane_id] = score

        if lane_id in flagged or score > cfg.observation_anomaly_z_limit:
            rejected += 1
        else:
            admitted += 1
            for name, value in zip(feature_names, values):
                admitted_cols[name].append(value)

    if admitted == 0:
        raise TrainingBatchError(
            REASON_NO_ADMITTED_OBSERVATIONS,
            "Kernel gated all observations as anomalies",
        )

    final_stats = {name: robust_center_scale(admitted_cols[name], cfg) for name in feature_names}

    return AdmissionKernelResult(
        received_count=received,
        invalid_count=invalid,
        duplicate_count=duplicate,
        unique_count=len(rows),
        admitted_count=admitted,
        rejected_count=rejected,
        lane_count=len(lane_cols),
        center={name: final_stats[name].center for name in feature_names},
        scale={name: final_stats[name].scale for name in feature_names},
        mad={name: final_stats[name].mad for name in feature_names},
        lane_scores=lane_scores,
        flagged_lanes=tuple(sorted(flagged)),
        lane_max_scores=lane_max_scores,
        config=cfg,
    )


# ---------------------------------------------------------------------------
# Score sheet against a published baseline
# ---------------------------------------------------------------------------


def _candidate_namespace(candidate: Any) -> SimpleNamespace:
    if isinstance(candidate, Mapping):
        shell = soft_canonical_shell(candidate.get("shell_class"))
        return SimpleNamespace(
            candidate_id=str(candidate.get("candidate_id") or candidate.get("observation_key") or ""),
            lane_id=str(candidate.get("lane_id") or ""),
            sector=str(candidate.get("sector") or "Main-2000m"),
            shell_class=shell,
            crew_code=str(candidate.get("crew_code") or f"CREW-{candidate.get('candidate_id', '')}"),
            slot_start_epoch=float(candidate.get("slot_start_epoch", 0.0) or 0.0),
            slot_end_epoch=float(candidate.get("slot_end_epoch", 0.0) or 0.0),
            slot_start_utc=str(candidate.get("slot_start_utc") or ""),
            slot_end_utc=str(candidate.get("slot_end_utc") or ""),
            shelter_index=float(candidate.get("shelter_index", 0.8) or 0.8),
            base_affinity=float(candidate.get("base_affinity", 0.5) or 0.5),
            buoy_spacing_m=float(candidate.get("buoy_spacing_m", 12.5) or 12.5),
            relevance_label=int(candidate.get("relevance_label", 0) or 0),
        )
    return SimpleNamespace(
        candidate_id=str(getattr(candidate, "candidate_id", "")),
        lane_id=str(getattr(candidate, "lane_id", "")),
        sector=str(getattr(candidate, "sector", "Main-2000m")),
        shell_class=soft_canonical_shell(getattr(candidate, "shell_class", "2x")),
        crew_code=str(getattr(candidate, "crew_code", "")),
        slot_start_epoch=float(getattr(candidate, "slot_start_epoch", 0.0)),
        slot_end_epoch=float(getattr(candidate, "slot_end_epoch", 0.0)),
        slot_start_utc=str(getattr(candidate, "slot_start_utc", "")),
        slot_end_utc=str(getattr(candidate, "slot_end_utc", "")),
        shelter_index=float(getattr(candidate, "shelter_index", 0.8)),
        base_affinity=float(getattr(candidate, "base_affinity", 0.5)),
        buoy_spacing_m=float(getattr(candidate, "buoy_spacing_m", 12.5)),
        relevance_label=int(getattr(candidate, "relevance_label", 0)),
    )


def score_query_against_baseline(
    query_id: str,
    baseline: RobustBaseline,
    candidates: Iterable[Any],
    policy: Mapping[str, Any] | None = None,
    config_hash: str = "training-baseline",
    policy_version: int | None = None,
    admission_reason_by_id: Mapping[str, str] | None = None,
) -> QueryScoreSheet:
    """Score one query's lanes with the safety ranker locked to a batch robust baseline."""
    candidate_list = list(candidates)
    snapshot = robust_baseline_to_welford_snapshot(baseline)
    normalizer = ScullWelfordNormService(feature_names=tuple(baseline.feature_names))
    norms = normalizer.transform_batch(candidate_list, snapshot=snapshot)
    namespaces = [_candidate_namespace(c) for c in candidate_list]
    pairs = list(zip(namespaces, norms))

    ranker = RegattaSafetyRankerService()
    safety_out = ranker.rank_single(
        query_id=query_id,
        candidates_with_norm=pairs,
        policy=dict(policy) if policy is not None else DEFAULT_TRAINING_POLICY,
        config_hash=config_hash,
    )

    z_by_id = {
        norm.candidate_id: norm
        for norm in norms
    }
    rows: list[LaneScoreRow] = []
    rank = 0

    def _row(record: Any) -> LaneScoreRow:
        nonlocal rank
        rank += 1
        norm = z_by_id.get(record.candidate_id)
        z_map = dict(norm.z_features) if norm is not None else {}
        return LaneScoreRow(
            candidate_id=record.candidate_id,
            lane_id=record.lane_id,
            sector=record.sector,
            shell_class=record.shell_class,
            rank=rank,
            robust_z={k: round(v, 12) for k, v in z_map.items()},
            z_l2_norm=round(record.z_l2_norm, 12),
            raw_utility_logit=record.raw_utility_logit,
            readiness_logits=tuple(record.readiness_logits),
            readiness_probs=tuple(record.readiness_probs),
            helmholtz_free_energy=record.helmholtz_free_energy,
            calibrated_confidence=record.calibrated_confidence,
            selection_prob=record.selection_prob,
            ood_rejected=record.ood_rejected,
            ood_reason_code=record.ood_reason_code,
            admission_reason_code=(
                (admission_reason_by_id or {}).get(record.candidate_id, REASON_ADMITTED)
            ),
        )

    for record in safety_out.ranked_candidates:
        rows.append(_row(record))
    for record in safety_out.ood_rejected_candidates:
        rows.append(_row(record))

    return QueryScoreSheet(
        query_id=query_id,
        baseline_version=baseline.baseline_version,
        policy_version=policy_version,
        config_hash=config_hash,
        ranked_candidate_ids=tuple(r.candidate_id for r in safety_out.ranked_candidates),
        scheduled_style_order=tuple(r.candidate_id for r in safety_out.ranked_candidates),
        ood_rejected_ids=tuple(r.candidate_id for r in safety_out.ood_rejected_candidates),
        rows=tuple(rows),
    )


def build_training_score_sheet(
    report: BatchAdmissionReport,
    queries: Iterable[Mapping[str, Any]],
    policy: Mapping[str, Any] | None = None,
    config_hash: str = "training-baseline",
    policy_version: int | None = None,
    *,
    strict_context: bool = True,
) -> TrainingScoreSheet:
    """Build deterministic score sheets for all queries supplied with a training batch."""
    ctx_prep = CoxswainContextPrepService()
    query_sheets: list[QueryScoreSheet] = []
    reason_by_key = {e.observation_key: e.reason_code for e in report.decision_list}

    for query in queries:
        if strict_context:
            ctx = ctx_prep.prepare_context(dict(query))
            query_id = ctx.query_id
            candidates: Iterable[Any] = ctx.candidates
        else:
            query_id = str(query.get("query_id") or f"Q-{len(query_sheets) + 1}")
            candidates = query.get("candidates") or []
        sheet = score_query_against_baseline(
            query_id=query_id,
            baseline=report.baseline,
            candidates=candidates,
            policy=policy,
            config_hash=config_hash,
            policy_version=policy_version,
            admission_reason_by_id=reason_by_key,
        )
        query_sheets.append(sheet)

    return TrainingScoreSheet(
        batch_id=report.batch_id,
        baseline_version=report.baseline_version,
        method=report.method,
        query_count=len(query_sheets),
        queries=tuple(query_sheets),
    )


# ---------------------------------------------------------------------------
# Persistent idempotent submission service
# ---------------------------------------------------------------------------


def report_to_dict(report: BatchAdmissionReport) -> dict[str, Any]:
    return report.to_dict()


def report_from_dict(data: Mapping[str, Any]) -> BatchAdmissionReport:
    """Reconstruct a report previously persisted as JSON."""
    baseline_data = dict(data["baseline"])
    baseline = RobustBaseline(
        baseline_version=str(baseline_data["baseline_version"]),
        baseline_fingerprint=str(baseline_data["baseline_fingerprint"]),
        batch_id=str(baseline_data["batch_id"]),
        method=str(baseline_data["method"]),
        algorithm_version=str(baseline_data["algorithm_version"]),
        feature_names=tuple(baseline_data["feature_names"]),
        sample_count=int(baseline_data["sample_count"]),
        center={k: float(v) for k, v in dict(baseline_data.get("center") or {}).items()},
        scale={k: float(v) for k, v in dict(baseline_data.get("scale") or {}).items()},
        mad={k: float(v) for k, v in dict(baseline_data.get("mad") or {}).items()},
        q1={k: float(v) for k, v in dict(baseline_data.get("q1") or {}).items()},
        q3={k: float(v) for k, v in dict(baseline_data.get("q3") or {}).items()},
        thresholds={k: float(v) for k, v in dict(baseline_data.get("thresholds") or {}).items()},
    )

    def _entries(raw: Any) -> tuple[AdmissionEntry, ...]:
        return tuple(
            AdmissionEntry(
                observation_key=str(e["observation_key"]),
                observation_id=str(e.get("observation_id") or ""),
                lane_id=str(e["lane_id"]),
                shell_class=str(e.get("shell_class") or ""),
                observed_at_utc=str(e.get("observed_at_utc") or ""),
                admitted=bool(e["admitted"]),
                reason_code=str(e["reason_code"]),
                anomaly_score=float(e["anomaly_score"]),
                max_feature_z=float(e["max_feature_z"]),
                detail=str(e.get("detail") or ""),
                content_hash=str(e.get("content_hash") or ""),
            )
            for e in (raw or ())
        )

    lane_profiles = tuple(
        LaneBaselineProfile(
            lane_id=str(p["lane_id"]),
            shell_class=str(p.get("shell_class") or ""),
            observation_count=int(p["observation_count"]),
            admitted_observation_count=int(p["admitted_observation_count"]),
            center={k: float(v) for k, v in dict(p.get("center") or {}).items()},
            scale={k: float(v) for k, v in dict(p.get("scale") or {}).items()},
            lane_anomaly_score=float(p["lane_anomaly_score"]),
            max_observation_score=float(p["max_observation_score"]),
            local_anomaly=bool(p["local_anomaly"]),
            reason_code=str(p["reason_code"]),
        )
        for p in (data.get("lane_profiles") or ())
    )

    return BatchAdmissionReport(
        batch_id=str(data["batch_id"]),
        batch_fingerprint=str(data["batch_fingerprint"]),
        baseline_version=str(data["baseline_version"]),
        baseline_fingerprint=str(data["baseline_fingerprint"]),
        method=str(data["method"]),
        algorithm_version=str(data["algorithm_version"]),
        feature_names=tuple(data["feature_names"]),
        config=dict(data.get("config") or {}),
        received_count=int(data["received_count"]),
        invalid_count=int(data["invalid_count"]),
        duplicate_count=int(data["duplicate_count"]),
        unique_count=int(data["unique_count"]),
        admitted_count=int(data["admitted_count"]),
        excluded_count=int(data["excluded_count"]),
        lane_count=int(data["lane_count"]),
        baseline=baseline,
        admission_list=_entries(data.get("admission_list")),
        decision_list=_entries(data.get("decision_list")),
        excluded_list=_entries(data.get("excluded_list")),
        lane_profiles=lane_profiles,
    )


class TrainingBatchAdmissionService:
    """SQLite-backed, content-idempotent training-batch admission gateway."""

    def __init__(self, db: CourseWalDatabase | None = None) -> None:
        self._owns_db = db is None
        self.db = db or CourseWalDatabase(":memory:")

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def compute_report(
        self,
        payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        collect_entries: bool = True,
    ) -> BatchAdmissionReport:
        return compute_report(payload, collect_entries=collect_entries)

    def admit_batch(
        self,
        payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    ) -> BatchSubmissionOutcome:
        """Admit a batch idempotently.

        Identical content (same ``batch_id`` or same content fingerprint) is replayed:
        the deterministic report/baseline version is returned again and observation dedup
        rows are never double-counted.
        """
        report = compute_report(payload)
        now = utc_now_iso()

        with self.db.immediate_transaction() as conn:
            existing = conn.execute(
                """
                SELECT batch_id, upload_count
                FROM training_batch_registry
                WHERE batch_id = ? OR batch_fingerprint = ?
                LIMIT 1
                """,
                (report.batch_id, report.batch_fingerprint),
            ).fetchone()

            if existing is not None:
                stored_batch_id = str(existing["batch_id"])
                upload_count = int(existing["upload_count"]) + 1
                conn.execute(
                    """
                    UPDATE training_batch_registry
                    SET upload_count = ?, last_seen_at_utc = ?
                    WHERE batch_id = ?
                    """,
                    (upload_count, now, stored_batch_id),
                )
                conn.execute(
                    """
                    INSERT INTO training_batch_upload_log
                        (batch_id, batch_fingerprint, baseline_version, received_rows,
                         new_observations, duplicate_observations, replayed, uploaded_at_utc)
                    VALUES (?, ?, ?, ?, 0, 0, 1, ?)
                    """,
                    (
                        stored_batch_id,
                        report.batch_fingerprint,
                        report.baseline_version,
                        report.received_count,
                        now,
                    ),
                )
                receipt = SubmissionReceipt(
                    batch_id=stored_batch_id,
                    batch_fingerprint=report.batch_fingerprint,
                    baseline_version=report.baseline_version,
                    replayed=True,
                    upload_count=upload_count,
                    raw_received_rows=report.received_count,
                    unique_observation_count=report.unique_count,
                    admitted_count=report.admitted_count,
                    new_dedup_rows=0,
                    duplicate_dedup_rows=report.unique_count,
                    registry_stored=True,
                )
                return BatchSubmissionOutcome(report=report, receipt=receipt)

            conn.execute(
                """
                INSERT INTO training_batch_registry
                    (batch_id, batch_fingerprint, baseline_version, method, report_json,
                     score_sheet_json, raw_received_count, unique_count, admitted_count,
                     excluded_count, upload_count, first_seen_at_utc, last_seen_at_utc)
                VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    report.batch_id,
                    report.batch_fingerprint,
                    report.baseline_version,
                    report.method,
                    canonical_json(report.to_dict()),
                    report.received_count,
                    report.unique_count,
                    report.admitted_count,
                    report.excluded_count,
                    now,
                    now,
                ),
            )

            new_dedup_rows = 0
            duplicate_dedup_rows = 0
            for entry in report.decision_list:
                if not entry.content_hash:
                    continue
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO training_observation_dedup
                        (content_hash, observation_key, lane_id, first_batch_id, first_seen_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        entry.content_hash,
                        entry.observation_key,
                        entry.lane_id,
                        report.batch_id,
                        now,
                    ),
                )
                if int(cur.rowcount or 0) > 0:
                    new_dedup_rows += 1
                else:
                    duplicate_dedup_rows += 1

            conn.execute(
                """
                INSERT INTO training_batch_upload_log
                    (batch_id, batch_fingerprint, baseline_version, received_rows,
                     new_observations, duplicate_observations, replayed, uploaded_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    report.batch_id,
                    report.batch_fingerprint,
                    report.baseline_version,
                    report.received_count,
                    new_dedup_rows,
                    duplicate_dedup_rows + report.duplicate_count,
                    now,
                ),
            )

        receipt = SubmissionReceipt(
            batch_id=report.batch_id,
            batch_fingerprint=report.batch_fingerprint,
            baseline_version=report.baseline_version,
            replayed=False,
            upload_count=1,
            raw_received_rows=report.received_count,
            unique_observation_count=report.unique_count,
            admitted_count=report.admitted_count,
            new_dedup_rows=new_dedup_rows,
            duplicate_dedup_rows=duplicate_dedup_rows,
            registry_stored=True,
        )
        return BatchSubmissionOutcome(report=report, receipt=receipt)

    def store_score_sheet(self, batch_id: str, score_sheet: TrainingScoreSheet) -> None:
        with self.db.immediate_transaction() as conn:
            conn.execute(
                "UPDATE training_batch_registry SET score_sheet_json = ? WHERE batch_id = ?",
                (canonical_json(score_sheet.to_dict()), batch_id),
            )

    def get_stored_report(self, batch_id_or_version: str) -> BatchAdmissionReport | None:
        with self.db.read_session() as conn:
            row = conn.execute(
                """
                SELECT report_json FROM training_batch_registry
                WHERE batch_id = ? OR baseline_version = ?
                LIMIT 1
                """,
                (batch_id_or_version, batch_id_or_version),
            ).fetchone()
        if row is None:
            return None
        return report_from_dict(json.loads(str(row["report_json"])))

    def get_baseline_snapshot(self, batch_id_or_version: str) -> WelfordStatsSnapshot:
        report = self.get_stored_report(batch_id_or_version)
        if report is None:
            raise TrainingBatchError(
                REASON_UNKNOWN_BASELINE_VERSION,
                f"No admitted training batch/baseline matches '{batch_id_or_version}'",
            )
        return robust_baseline_to_welford_snapshot(report.baseline)

    def dedup_observation_count(self) -> int:
        with self.db.read_session() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM training_observation_dedup").fetchone()
        return int(row["n"]) if row else 0

    def registry_count(self) -> int:
        with self.db.read_session() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM training_batch_registry").fetchone()
        return int(row["n"]) if row else 0


def admit_training_batch(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    db: CourseWalDatabase | None = None,
) -> BatchSubmissionOutcome:
    """Convenience functional entrypoint: admit a batch against a (possibly in-memory) DB."""
    service = TrainingBatchAdmissionService(db)
    try:
        return service.admit_batch(payload)
    finally:
        service.close()
