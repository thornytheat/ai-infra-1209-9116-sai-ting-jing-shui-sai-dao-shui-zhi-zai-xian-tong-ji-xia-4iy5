"""Canonical post-rain lake-shift scenario and adversarial invariant replay.

`build_rain_scenario_payload()` is the shared fixture for the sample data file, the CLI
`fuzz` / `fault-replay` command and the unit tests.  `run_fault_replay()` exercises every
acceptance invariant from the task statement end to end and returns a machine-readable
check report.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from rowing_lane_rank.course_wal_db import CourseWalDatabase
from rowing_lane_rank.regatta_safety_ranker.contracts import REASON_OOD_EXTREME_HYDRO
from rowing_lane_rank.scull_welford_norm import ScullWelfordNormService
from rowing_lane_rank.training_batch_admission.contracts import (
    DEFAULT_BATCH_FEATURE_NAMES,
    REASON_LANE_ANOMALY,
    RobustBaseline,
    TrainingBatchError,
)
from rowing_lane_rank.training_batch_admission.service import (
    DEFAULT_TRAINING_POLICY,
    TrainingBatchAdmissionService,
    build_training_score_sheet,
    compute_report,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
RAIN_DAY = "2026-05-10"
SHALLOW_LANE = "LANE-SHALLOW-1"

# Fixed per-timestamp jitter pattern (deterministic, no RNG in the fixture).
_WIND_JITTER = (-0.40, 0.20, -0.10, 0.35, -0.25, 0.10)
_CHOP_JITTER = (-4.0, 3.0, -2.0, 5.0, -3.0, 2.0)
_DRAG_JITTER = (-0.015, 0.010, -0.005, 0.018, -0.010, 0.006)
_TIMES = ("05:30:00", "05:35:00", "05:40:00", "05:45:00", "05:50:00", "05:55:00")

# lane_id -> (sector, shell_class, wind_base, chop_base, drag_base, spacing, shelter, affinity)
_LANE_SPECS: dict[str, tuple[str, str, float, float, float, float, float, float]] = {
    "LANE-01": ("North-2000m", "1x", 5.4, 62.0, 0.29, 12.5, 0.90, 0.88),
    "LANE-02": ("North-2000m", "1x", 5.7, 66.0, 0.30, 12.5, 0.88, 0.85),
    "LANE-03": ("Center-2000m", "2x", 6.0, 70.0, 0.32, 12.5, 0.85, 0.84),
    "LANE-04": ("Center-2000m", "4-", 6.2, 74.0, 0.33, 12.5, 0.82, 0.80),
    "LANE-05": ("Center-2000m", "8+", 6.4, 78.0, 0.34, 12.5, 0.79, 0.82),
    "LANE-06": ("South-2000m", "2x", 6.7, 82.0, 0.36, 12.5, 0.76, 0.77),
    "LANE-07": ("South-2000m", "4-", 7.0, 88.0, 0.38, 10.0, 0.72, 0.73),
    "LANE-08": ("South-2000m", "8+", 7.3, 94.0, 0.40, 12.5, 0.72, 0.75),
    SHALLOW_LANE: (
        "Shallow-Shore-000m",
        "1x",
        12.6,
        210.0,
        0.82,
        10.0,
        0.62,
        0.71,
    ),
}


def _round(value: float, digits: int) -> float:
    return round(value + 0.0, digits)


def build_rain_scenario_payload() -> dict[str, Any]:
    """Construct the post-rain batch: lake-wide shift + one isolated shallow light-boat anomaly."""
    observations: list[dict[str, Any]] = []
    lane_index = 0
    for lane_id, (sector, shell, wind_b, chop_b, drag_b, _sp, _sh, _af) in _LANE_SPECS.items():
        lane_index += 1
        lane_code = f"SH" if lane_id == SHALLOW_LANE else f"{lane_index:02d}"
        for k, clock in enumerate(_TIMES):
            observations.append(
                {
                    "observation_id": f"OBS-RD-{lane_code}-{k + 1:02d}",
                    "batch_id": "TRAIN-20260510-RAIN-LAKE",
                    "lane_id": lane_id,
                    "sector": sector,
                    "shell_class": shell,
                    "lane_tags": (
                        ["shallow_shore", "light_boat", "local_anomaly_hotspot"]
                        if lane_id == SHALLOW_LANE
                        else ["open_water"]
                    ),
                    "observed_at_utc": f"{RAIN_DAY}T{clock}Z",
                    "crosswind_mps": _round(wind_b + _WIND_JITTER[k], 2),
                    "water_chop_mm": _round(chop_b + _CHOP_JITTER[k], 1),
                    "buoy_drag_coeff": _round(drag_b + _DRAG_JITTER[k], 4),
                }
            )

    # Exact duplicate re-upload of the first LANE-01 reading (same observation_id + content).
    observations.append(copy.deepcopy(observations[0]))

    def _candidate(cid: str, lane_id: str, rel: int) -> dict[str, Any]:
        sector, shell, wind_b, chop_b, drag_b, spacing, shelter, affinity = _LANE_SPECS[lane_id]
        return {
            "candidate_id": cid,
            "lane_id": lane_id,
            "sector": sector,
            "shell_class": shell,
            "crew_code": f"CREW-{cid.split('-')[-1]}",
            "crosswind_mps": wind_b,
            "headwind_mps": round(wind_b * 0.35, 1),
            "water_chop_mm": chop_b,
            "buoy_drag_coeff": drag_b,
            "buoy_spacing_m": spacing,
            "shelter_index": shelter,
            "base_affinity": affinity,
            "relevance_label": rel,
        }

    all_lane_ids = list(_LANE_SPECS.keys())
    rain_query = {
        "query_id": "Q-RAIN-TRAIN-01",
        "dispatcher_id": "chief-coxswain-lin",
        "session_label": "Post-Rain-Training-1000",
        "slot_start_utc": f"{RAIN_DAY}T10:00:00Z",
        "slot_end_utc": f"{RAIN_DAY}T11:00:00Z",
        "target_slot_count": 6,
        "candidates": [
            _candidate(f"C-RAIN-{i + 1:02d}", lane_id, rel)
            for i, (lane_id, rel) in enumerate(
                zip(all_lane_ids, [3, 2, 3, 2, 3, 2, 1, 2, 1])
            )
        ],
    }
    light_query = {
        "query_id": "Q-RAIN-LIGHT-02",
        "dispatcher_id": "chief-coxswain-lin",
        "session_label": "Post-Rain-LightBoat-1015",
        "slot_start_utc": f"{RAIN_DAY}T10:15:00Z",
        "slot_end_utc": f"{RAIN_DAY}T10:45:00Z",
        "target_slot_count": 2,
        "candidates": [
            _candidate("C-RAIN-L01", "LANE-01", 3),
            _candidate("C-RAIN-L02", "LANE-02", 2),
            _candidate("C-RAIN-SH1", SHALLOW_LANE, 1),
        ],
    }

    return {
        "schema": "rowing_lane_rank.training_batch.v1",
        "batch_id": "TRAIN-20260510-RAIN-LAKE",
        "course_id": "EastLake-2000m-Flatwater",
        "dataset": "rain_lake_shift_shallow_anomaly_v1",
        "session_label": "Post-Rain-Training-Batch-AM",
        "observed_day_utc": RAIN_DAY,
        "description": (
            "雨后全湖风浪整体抬升：8 条标准航道读数一致上移；浅岸轻艇道 LANE-SHALLOW-1 "
            "另有局部异常。准入基线须跟随全湖新水情，但不得把该浅岸道吸收洗白。"
        ),
        "admission_config": {
            "feature_names": list(DEFAULT_BATCH_FEATURE_NAMES),
            "lane_anomaly_z_limit": 4.0,
            "observation_anomaly_z_limit": 6.0,
        },
        "observations": observations,
        "queries": [rain_query, light_query],
    }


def load_old_seed_baseline() -> RobustBaseline:
    seed_path = REPO_ROOT / "configs" / "rowing_lanes_seed.json"
    doc = json.loads(seed_path.read_text(encoding="utf-8"))
    snap = ScullWelfordNormService().fit(doc.get("baseline_samples") or [])
    return RobustBaseline(
        baseline_version="OLD-SEED-CALM-V1",
        baseline_fingerprint="legacy-seed-baseline",
        batch_id="configs/rowing_lanes_seed.json",
        method="welford_seed_v1",
        algorithm_version="legacy",
        feature_names=tuple(snap.features.keys()),
        sample_count=snap.sample_count,
        center={name: stat.mean for name, stat in snap.features.items()},
        scale={name: stat.safe_std for name, stat in snap.features.items()},
        mad={name: 0.0 for name in snap.features},
        q1={name: 0.0 for name in snap.features},
        q3={name: 0.0 for name in snap.features},
        thresholds={},
    )


def _transform_batch(payload: dict[str, Any], kind: str) -> dict[str, Any]:
    doc = copy.deepcopy(payload)

    def transform_row(row: dict[str, Any]) -> dict[str, Any]:
        if kind == "unit_mps_to_kmh":
            row["crosswind_mps"] = round(float(row["crosswind_mps"]) * 3.6, 6)
        elif kind == "unit_mm_to_cm":
            row["water_chop_mm"] = round(float(row["water_chop_mm"]) * 0.1, 6)
        elif kind == "global_translation":
            row["crosswind_mps"] = float(row["crosswind_mps"]) + 100.0
            row["water_chop_mm"] = float(row["water_chop_mm"]) + 500.0
            row["buoy_drag_coeff"] = float(row["buoy_drag_coeff"]) + 3.0
        elif kind == "uniform_scale_10x":
            for key in DEFAULT_BATCH_FEATURE_NAMES:
                row[key] = float(row[key]) * 10.0
        else:
            raise TrainingBatchError("UNKNOWN_TRANSFORM", f"Unknown transform {kind}")
        return row

    doc["observations"] = [transform_row(dict(r)) for r in doc["observations"]]
    for query in doc.get("queries") or []:
        query["candidates"] = [transform_row(dict(c)) for c in query.get("candidates") or []]
    doc["batch_id"] = f"{payload['batch_id']}-{kind}"
    return doc


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def run_fault_replay(pipeline: Any | None = None) -> dict[str, Any]:
    """Run the full adversarial invariant suite and return a JSON-serializable report."""
    payload = build_rain_scenario_payload()
    checks: list[dict[str, Any]] = []

    # 1) Robust baseline follows the lake-wide post-rain shift.
    report = compute_report(payload)
    wind_center = report.baseline.center["crosswind_mps"]
    chop_center = report.baseline.center["water_chop_mm"]
    checks.append(
        _check(
            "lake_wide_shift_absorbed_by_new_baseline",
            wind_center > 4.5 and chop_center > 50.0,
            f"new robust center wind={wind_center:.3f} m/s chop={chop_center:.1f} mm "
            f"(old calm seed mean wind=2.612 / chop=29.75)",
        )
    )

    # 2) The shallow-shore light-boat lane is isolated and kept out of the roster.
    shallow_profile = next(p for p in report.lane_profiles if p.lane_id == SHALLOW_LANE)
    shallow_admitted = [e for e in report.admission_list if e.lane_id == SHALLOW_LANE]
    shallow_decisions = [e for e in report.decision_list if e.lane_id == SHALLOW_LANE]
    checks.append(
        _check(
            "single_lane_local_anomaly_isolated",
            shallow_profile.local_anomaly
            and shallow_profile.reason_code == REASON_LANE_ANOMALY
            and not shallow_admitted
            and all(not e.admitted and e.reason_code == REASON_LANE_ANOMALY for e in shallow_decisions)
            and shallow_profile.lane_anomaly_score > 8.0,
            f"shallow lane score={shallow_profile.lane_anomaly_score:.2f} "
            f"max_obs_z={shallow_profile.max_observation_score:.2f}; "
            f"other lane scores="
            f"{[round(p.lane_anomaly_score, 2) for p in report.lane_profiles if p.lane_id != SHALLOW_LANE]}",
        )
    )

    # 3) Duplicate row inside the upload is counted once.
    checks.append(
        _check(
            "duplicate_observation_deduped_within_batch",
            report.received_count == 55
            and report.duplicate_count == 1
            and report.unique_count == 54
            and report.admitted_count == 48,
            f"received={report.received_count} duplicate={report.duplicate_count} "
            f"unique={report.unique_count} admitted={report.admitted_count}",
        )
    )

    # 4) New baseline keeps the normal rain light-boat lanes safe but rejects the rogue lane.
    sheet = build_training_score_sheet(
        report,
        payload["queries"],
        policy=DEFAULT_TRAINING_POLICY,
        config_hash="fault-replay-rain",
    )
    light_sheet = sheet.queries[1]
    row_by_id = {r.candidate_id: r for r in light_sheet.rows}
    normal_l1 = row_by_id["C-RAIN-L01"]
    normal_l2 = row_by_id["C-RAIN-L02"]
    rogue = row_by_id["C-RAIN-SH1"]
    checks.append(
        _check(
            "new_baseline_admits_normal_light_boats_and_flags_shallow",
            not normal_l1.ood_rejected
            and not normal_l2.ood_rejected
            and rogue.ood_rejected
            and rogue.ood_reason_code == REASON_OOD_EXTREME_HYDRO
            and rogue.z_l2_norm > 4.2,
            f"new-baseline z-L2 L01={normal_l1.z_l2_norm:.2f} "
            f"L02={normal_l2.z_l2_norm:.2f} SH1={rogue.z_l2_norm:.2f} "
            f"ood={light_sheet.ood_rejected_ids} reason={rogue.ood_reason_code}",
        )
    )

    # 5) The OLD calm baseline indeed rejects the day's normal light boats (the reported fault).
    old_baseline = load_old_seed_baseline()
    old_sheet = build_training_score_sheet(
        # build a throwaway report-like holder is unnecessary: score directly
        _OldBaselineHolder(old_baseline, report),
        payload["queries"],
        policy=DEFAULT_TRAINING_POLICY,
        config_hash="fault-replay-old-seed",
    )
    old_light = old_sheet.queries[1]
    old_rows = {r.candidate_id: r for r in old_light.rows}
    checks.append(
        _check(
            "old_calm_baseline_would_reject_rain_light_boats",
            old_rows["C-RAIN-L01"].ood_rejected
            and old_rows["C-RAIN-L02"].ood_rejected
            and old_rows["C-RAIN-SH1"].ood_rejected,
            f"old-seed z-L2 L01={old_rows['C-RAIN-L01'].z_l2_norm:.2f} "
            f"L02={old_rows['C-RAIN-L02'].z_l2_norm:.2f} "
            f"SH1={old_rows['C-RAIN-SH1'].z_l2_norm:.2f}; "
            f"ood={old_light.ood_rejected_ids}",
        )
    )

    # 6) Affine unit-change / global-translation invariance of the ranking.
    base_order = [r.candidate_id for r in light_sheet.rows]
    base_z = {r.candidate_id: dict(r.robust_z) for r in light_sheet.rows}
    invariance_details = []
    invariance_ok = True
    for kind in ("unit_mps_to_kmh", "unit_mm_to_cm", "global_translation", "uniform_scale_10x"):
        transformed = _transform_batch(payload, kind)
        t_report = compute_report(transformed)
        t_sheet = build_training_score_sheet(
            t_report,
            transformed["queries"],
            policy=DEFAULT_TRAINING_POLICY,
            config_hash=f"fault-replay-{kind}",
            strict_context=False,
        )
        t_light = t_sheet.queries[1]
        t_order = [r.candidate_id for r in t_light.rows]
        t_z = {r.candidate_id: dict(r.robust_z) for r in t_light.rows}
        order_ok = t_order == base_order
        z_max_diff = 0.0
        for cid, zmap in base_z.items():
            for feat, zval in zmap.items():
                z_max_diff = max(z_max_diff, abs(zval - t_z[cid][feat]))
        kind_ok = order_ok and z_max_diff < 1e-8
        invariance_ok = invariance_ok and kind_ok
        invariance_details.append(f"{kind}: order={'same' if order_ok else 'CHANGED'} zmaxdiff={z_max_diff:.2e}")
    checks.append(
        _check(
            "affine_unit_and_translation_ranking_invariant",
            invariance_ok,
            "; ".join(invariance_details),
        )
    )

    # 7) Same-batch rerun / duplicate re-upload: identical report + version, no double count.
    svc = TrainingBatchAdmissionService(CourseWalDatabase(":memory:"))
    try:
        out1 = svc.admit_batch(payload)
        out2 = svc.admit_batch(copy.deepcopy(payload))
        report_equal = out1.report.to_dict() == out2.report.to_dict()
        version_equal = out1.receipt.baseline_version == out2.receipt.baseline_version
        dedup_count = svc.dedup_observation_count()
        registry_count = svc.registry_count()
        checks.append(
            _check(
                "rerun_and_duplicate_upload_idempotent",
                report_equal
                and version_equal
                and out2.receipt.replayed
                and dedup_count == 54
                and registry_count == 1,
                f"version={out1.receipt.baseline_version} equal={version_equal} "
                f"report_equal={report_equal} dedup_rows={dedup_count} registries={registry_count} "
                f"second_replay={out2.receipt.replayed}",
            )
        )
    finally:
        svc.close()

    # 8) Amplifying the rogue lane changes only that lane; normal lane z-scores stay stable.
    amplified = copy.deepcopy(payload)
    for obs in amplified["observations"]:
        if obs["lane_id"] == SHALLOW_LANE:
            obs["crosswind_mps"] = float(obs["crosswind_mps"]) + 4.0
            obs["water_chop_mm"] = float(obs["water_chop_mm"]) + 60.0
            obs["buoy_drag_coeff"] = float(obs["buoy_drag_coeff"]) + 0.2
    # The same local aggravation reaches the day's scored shallow-lane reading.
    for query in amplified["queries"]:
        for cand in query.get("candidates") or []:
            if cand.get("lane_id") == SHALLOW_LANE:
                cand["crosswind_mps"] = float(cand["crosswind_mps"]) + 4.0
                cand["water_chop_mm"] = float(cand["water_chop_mm"]) + 60.0
                cand["buoy_drag_coeff"] = float(cand["buoy_drag_coeff"]) + 0.2
    amp_report = compute_report(amplified)
    amp_sheet = build_training_score_sheet(
        amp_report,
        amplified["queries"],
        policy=DEFAULT_TRAINING_POLICY,
        config_hash="fault-replay-isolation",
    )
    amp_light = {r.candidate_id: r for r in amp_sheet.queries[1].rows}
    base_light = row_by_id
    normal_drift = max(
        abs(base_light[cid].z_l2_norm - amp_light[cid].z_l2_norm)
        for cid in ("C-RAIN-L01", "C-RAIN-L02")
    )
    rogue_grows = amp_light["C-RAIN-SH1"].z_l2_norm > rogue.z_l2_norm + 1.0
    amp_shallow_profile = next(p for p in amp_report.lane_profiles if p.lane_id == SHALLOW_LANE)
    profile_grows = amp_shallow_profile.lane_anomaly_score > shallow_profile.lane_anomaly_score
    checks.append(
        _check(
            "single_lane_anomaly_affects_only_its_lane",
            normal_drift < 0.1 and rogue_grows and profile_grows,
            f"normal-lane z drift after amplifying shallow lane={normal_drift:.4f}; "
            f"shallow query z {rogue.z_l2_norm:.2f} -> {amp_light['C-RAIN-SH1'].z_l2_norm:.2f}; "
            f"lane score {shallow_profile.lane_anomaly_score:.2f} -> "
            f"{amp_shallow_profile.lane_anomaly_score:.2f}",
        )
    )

    all_passed = all(c["passed"] for c in checks)
    return {
        "mode": "fault-replay",
        "scenario": payload["batch_id"],
        "baseline_version": report.baseline_version,
        "all_passed": all_passed,
        "check_count": len(checks),
        "passed_count": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }


class _OldBaselineHolder:
    """Minimal report-shaped holder so build_training_score_sheet can target the old baseline."""

    def __init__(self, old_baseline: RobustBaseline, _report: Any) -> None:
        self.baseline = old_baseline
        self.batch_id = old_baseline.batch_id
        self.baseline_version = old_baseline.baseline_version
        self.method = old_baseline.method
        self.decision_list: tuple[Any, ...] = ()
