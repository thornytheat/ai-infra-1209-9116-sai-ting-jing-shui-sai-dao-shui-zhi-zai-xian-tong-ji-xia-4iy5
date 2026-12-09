"""Deterministic 100k-observation performance benchmark and baseline comparator.

The benchmark compares the production lean admission engine (single streaming accumulation
pass + C-level robust quantile reductions) against a conventional multi-pass/materialized
reference baseline (parse into dicts, per-feature ``statistics`` passes, repeated lane
filtering, per-row decisions).  Both run over the same deterministic observation stream and
produce the same admission counts / robust consensus.

Acceptance ratios from the task:

* optimized single-pass time must be at least 20% below the baseline (``speedup >= 1.20``);
* peak memory must not exceed 1.5x the baseline (``memory_ratio <= 1.5``).

Timing uses ``time.perf_counter`` without an active tracer; allocation peaks are measured
separately with ``tracemalloc`` and end-to-end process peak RSS is reported by isolated
subprocess workers (``/proc/self/status`` VmHWM / ``ru_maxrss``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rowing_lane_rank.training_batch_admission.contracts import (
    DEFAULT_BATCH_FEATURE_NAMES,
    REASON_LANE_ANOMALY,
    REASON_OBSERVATION_ANOMALY,
    BatchAdmissionConfig,
    BenchmarkMetrics,
)
from rowing_lane_rank.training_batch_admission.service import run_admission_kernel


TIME_TARGET_SPEEDUP = 1.20
MEMORY_TARGET_RATIO = 1.5

ANOMALY_LANE_ID = "LANE-SHALLOW-1"


def generate_observation_records(
    n: int = 100_000,
    lanes: int = 12,
    seed: int = 20261208,
    *,
    with_local_anomaly: bool = True,
    feature_names: Sequence[str] = DEFAULT_BATCH_FEATURE_NAMES,
) -> list[dict[str, Any]]:
    """Generate a deterministic rain-shift observation stream (pure stdlib RNG)."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    lane_ids = [f"LANE-{i:02d}" for i in range(1, max(1, lanes) + 1)]
    if with_local_anomaly and ANOMALY_LANE_ID not in lane_ids:
        lane_ids.append(ANOMALY_LANE_ID)
    # Coherent post-rain lake-wide lift with a mild cross-lane gradient.
    lane_baseline = {
        lane: (
            5.2 + 0.28 * idx + rng.uniform(-0.15, 0.15),
            60.0 + 3.4 * idx + rng.uniform(-1.5, 1.5),
            0.28 + 0.011 * idx + rng.uniform(-0.004, 0.004),
        )
        for idx, lane in enumerate(lane_ids)
    }
    records: list[dict[str, Any]] = []
    base_ts = 1778385600  # 2026-05-10T04:00:00Z
    for i in range(n):
        lane = lane_ids[i % len(lane_ids)]
        wind_c, chop_c, drag_c = lane_baseline[lane]
        if lane == ANOMALY_LANE_ID:
            wind = 12.6 + rng.uniform(-0.9, 0.9)
            chop = 205.0 + rng.uniform(-22.0, 22.0)
            drag = 0.82 + rng.uniform(-0.07, 0.07)
            shell = "1x"
        else:
            wind = wind_c + rng.uniform(-0.55, 0.55)
            chop = chop_c + rng.uniform(-5.0, 5.0)
            drag = drag_c + rng.uniform(-0.02, 0.02)
            shell = ("1x", "2x", "4-", "8+")[i % 4]
        records.append(
            {
                "observation_id": f"OBS-BENCH-{i:06d}",
                "lane_id": lane,
                "shell_class": shell,
                "observed_at_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(base_ts + (i % 400) * 30)
                ),
                "crosswind_mps": round(wind, 4),
                "water_chop_mm": round(chop, 3),
                "buoy_drag_coeff": round(drag, 5),
            }
        )
    return records


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _median_plain(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) * 0.5


def _robust_stat_plain(values: Sequence[float], cfg: BatchAdmissionConfig) -> tuple[float, float]:
    """Median + MAD scale in the straightforward baseline style (extra sorted passes)."""
    center = _median_plain(values)
    mad = _median_plain([abs(v - center) for v in values])
    scale = cfg.mad_gaussian_scale * mad
    if scale <= 0.0:
        ordered = sorted(float(v) for v in values)
        q1 = ordered[max(0, int(0.25 * (len(ordered) - 1)))]
        q3 = ordered[int(0.75 * (len(ordered) - 1))]
        scale = (q3 - q1) / cfg.iqr_gaussian_scale
    if scale <= 0.0:
        scale = sum(abs(float(v) - center) for v in values) / len(values)
    return center, scale


def naive_canonical_baseline(
    records: Sequence[Mapping[str, Any]],
    config: BatchAdmissionConfig | None = None,
) -> dict[str, Any]:
    """Conventional baseline implementation of the same admission kernel.

    This is the "基线" the optimized single-pass kernel is measured against, written in the
    obvious materialized style:

    * one roster dict per valid row with per-row canonical-JSON SHA-256 content identity;
    * materialized per-feature columns and per-lane columns;
    * separate robust-statistics passes (median/MAD/quartiles re-sorted per reduction);
    * a second per-row decision pass and a final admitted-baseline refit;
    * a canonical JSON serialization of the resulting roster (the score-sheet output).

    It computes the same gates and counts as :func:`run_admission_kernel` but keeps far more
    transient objects and performs more passes / hashing.
    """
    cfg = config or BatchAdmissionConfig()
    feats = list(cfg.feature_names)

    roster: list[dict[str, Any]] = []
    seen: set[str] = set()
    global_cols: dict[str, list[float]] = {f: [] for f in feats}
    lane_cols: dict[str, dict[str, list[float]]] = {}
    invalid = 0
    duplicate = 0

    for raw in records:
        lane = str(raw.get("lane_id") or "").strip() if isinstance(raw, Mapping) else ""
        if not lane:
            invalid += 1
            continue
        try:
            vals = tuple(float(raw[f]) for f in feats)
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        identity = hashlib.sha256(
            _canonical(
                {
                    "lane": lane,
                    "ts": str(raw.get("observed_at_utc") or ""),
                    "oid": str(raw.get("observation_id") or ""),
                    "values": vals,
                }
            ).encode("utf-8")
        ).hexdigest()
        if identity in seen:
            duplicate += 1
            continue
        seen.add(identity)
        roster.append({"key": identity, "lane": lane, "vals": vals, "decision": "ADMITTED", "score": 0.0})
        for f, v in zip(feats, vals):
            global_cols[f].append(v)
        bucket = lane_cols.setdefault(lane, {f: [] for f in feats})
        for f, v in zip(feats, vals):
            bucket[f].append(v)

    init_stats = {f: _robust_stat_plain(global_cols[f], cfg) for f in feats}

    lane_score: dict[str, float] = {}
    for lane, cols in lane_cols.items():
        d2 = 0.0
        for f in feats:
            lane_center = _robust_stat_plain(cols[f], cfg)[0]
            center, scale = init_stats[f]
            if scale > 0.0:
                dz = (lane_center - center) / scale
                d2 += dz * dz
        lane_score[lane] = math.sqrt(d2)

    flagged = {lane for lane, score in lane_score.items() if score > cfg.lane_anomaly_z_limit}

    admitted = 0
    rejected = 0
    admitted_cols: dict[str, list[float]] = {f: [] for f in feats}
    for rec in roster:
        z2 = 0.0
        for i, f in enumerate(feats):
            center, scale = init_stats[f]
            if scale > 0.0:
                z = (rec["vals"][i] - center) / scale
                z2 += z * z
        score = math.sqrt(z2)
        rec["score"] = score
        if rec["lane"] in flagged:
            rec["decision"] = REASON_LANE_ANOMALY
            rejected += 1
        elif score > cfg.observation_anomaly_z_limit:
            rec["decision"] = REASON_OBSERVATION_ANOMALY
            rejected += 1
        else:
            rec["decision"] = "ADMITTED"
            admitted += 1
            for f, v in zip(feats, rec["vals"]):
                admitted_cols[f].append(v)

    final_centers = {f: _robust_stat_plain(admitted_cols[f], cfg)[0] for f in feats} if admitted else {
        f: init_stats[f][0] for f in feats
    }
    roster_blob = _canonical(
        [
            {"key": r["key"], "lane": r["lane"], "decision": r["decision"], "score": round(r["score"], 6)}
            for r in roster
        ]
    )

    return {
        "received": len(records),
        "invalid": invalid,
        "duplicate": duplicate,
        "unique": len(roster),
        "admitted": admitted,
        "rejected": rejected,
        "lanes": len(lane_cols),
        "centers": {f: init_stats[f][0] for f in feats},
        "final_centers": final_centers,
        "roster_bytes": len(roster_blob.encode("utf-8")),
    }


def _time_call(fn: Callable[[], Any]) -> tuple[float, Any]:
    started = time.perf_counter()
    result = fn()
    return time.perf_counter() - started, result


def _trace_peak(fn: Callable[[], Any]) -> tuple[int, Any]:
    tracemalloc.start()
    try:
        result = fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak), result


def _vm_hwm_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_benchmark(
    observations: int = 100_000,
    lanes: int = 12,
    seed: int = 20261208,
    *,
    lane_z_limit: float = 4.0,
    obs_z_limit: float = 6.0,
    repeats: int = 3,
) -> BenchmarkMetrics:
    """Run baseline-vs-kernel timing and memory comparisons; return spec ratios.

    Timing uses the best of ``repeats`` single-pass runs (the task's "单趟" pass) without an
    active allocator tracer; allocation peaks are measured separately with ``tracemalloc``.
    """
    records = generate_observation_records(observations, lanes=lanes, seed=seed)
    config = BatchAdmissionConfig(
        lane_anomaly_z_limit=lane_z_limit,
        observation_anomaly_z_limit=obs_z_limit,
    )
    kernel_call = lambda: run_admission_kernel(records, config)
    baseline_call = lambda: naive_canonical_baseline(records, config)

    # Best-of-N wall time for each single-pass implementation (noise reduction).
    baseline_time, baseline_stats = _best_of(_time_call, baseline_call, repeats)
    optimized_time, kernel = _best_of(_time_call, kernel_call, repeats)

    # Allocation peaks measured in separate untimed passes.
    baseline_peak, _ = _trace_peak(baseline_call)
    optimized_peak, _kernel_peak = _trace_peak(kernel_call)

    # Informational: the repository's legacy Welford normalization pass over the same stream.
    from rowing_lane_rank.scull_welford_norm import ScullWelfordNormService

    legacy_time, _legacy = _time_call(lambda: ScullWelfordNormService().fit(records))

    speedup = baseline_time / optimized_time if optimized_time > 0 else float("inf")
    memory_ratio = optimized_peak / baseline_peak if baseline_peak > 0 else float("inf")
    time_reduction = 1.0 - (optimized_time / baseline_time) if baseline_time > 0 else 0.0
    meets_time = speedup >= TIME_TARGET_SPEEDUP
    meets_memory = memory_ratio <= MEMORY_TARGET_RATIO

    return BenchmarkMetrics(
        observations=observations,
        lanes=kernel.lane_count,
        baseline_time_s=round(baseline_time, 6),
        optimized_time_s=round(optimized_time, 6),
        speedup=round(speedup, 4),
        time_reduction_ratio=round(time_reduction, 4),
        baseline_peak_kb=round(baseline_peak / 1024.0, 2),
        optimized_peak_kb=round(optimized_peak / 1024.0, 2),
        memory_ratio=round(memory_ratio, 4),
        process_max_rss_kb=_vm_hwm_kb(),
        time_target_speedup=TIME_TARGET_SPEEDUP,
        memory_target_ratio=MEMORY_TARGET_RATIO,
        meets_time_target=bool(meets_time),
        meets_memory_target=bool(meets_memory),
        passed=bool(meets_time and meets_memory),
        baseline_path="training_batch_admission.benchmark.naive_canonical_baseline",
        optimized_path="training_batch_admission.service.run_admission_kernel",
        counts={
            "unique_count": kernel.unique_count,
            "admitted_count": kernel.admitted_count,
            "rejected_count": kernel.rejected_count,
            "duplicate_count": kernel.duplicate_count,
            "invalid_count": kernel.invalid_count,
            "lane_count": kernel.lane_count,
            "baseline_admitted": baseline_stats["admitted"],
            "baseline_rejected": baseline_stats["rejected"],
            "admission_counts_match": kernel.admitted_count == baseline_stats["admitted"]
            and kernel.unique_count == baseline_stats["unique"],
            "kernel_wind_center": round(kernel.center["crosswind_mps"], 4),
            "reference_wind_center": round(baseline_stats["centers"]["crosswind_mps"], 4),
            "baseline_roster_bytes": baseline_stats.get("roster_bytes"),
            "legacy_welford_fit_time_s": round(legacy_time, 6),
            "timing_repeats": repeats,
            "python": platform.python_version(),
            "platform": platform.machine(),
        },
    )


def _best_of(
    measure: Callable[[Callable[[], Any]], tuple[float, Any]],
    call: Callable[[], Any],
    repeats: int,
) -> tuple[float, Any]:
    """Run ``call`` repeats through ``measure`` and return the best time plus last result."""
    best_time = float("inf")
    last_result: Any = None
    for _ in range(max(1, repeats)):
        elapsed, result = measure(call)
        last_result = result
        if elapsed < best_time:
            best_time = elapsed
    return best_time, last_result


def run_subprocess_worker(mode: str, n: int, lanes: int, seed: int) -> dict[str, Any]:
    """Worker entrypoint used by the CLI bench for independent RSS/timing measurement."""
    records = generate_observation_records(n, lanes=lanes, seed=seed)
    config = BatchAdmissionConfig()
    if mode == "baseline":
        elapsed, stats = _time_call(lambda: naive_canonical_baseline(records, config))
        return {
            "mode": mode,
            "time_s": round(elapsed, 6),
            "vm_hwm_kb": _vm_hwm_kb(),
            "ru_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "unique_count": stats["unique"],
            "admitted_count": stats["admitted"],
            "roster_bytes": stats.get("roster_bytes"),
        }
    if mode == "optimized":
        elapsed, kernel = _time_call(lambda: run_admission_kernel(records, config))
        return {
            "mode": mode,
            "time_s": round(elapsed, 6),
            "vm_hwm_kb": _vm_hwm_kb(),
            "ru_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "admitted_count": kernel.admitted_count,
            "rejected_count": kernel.rejected_count,
            "unique_count": kernel.unique_count,
        }
    raise SystemExit(f"unknown worker mode: {mode}")


def build_cli_bench_report(
    observations: int = 100_000,
    lanes: int = 12,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Full CLI bench report: in-process ratios plus isolated-subprocess RSS/timing."""
    metrics = run_benchmark(observations=observations, lanes=lanes, seed=seed)
    doc = metrics.to_dict()

    repo_root = _repo_root()
    worker_cmd = [
        sys.executable,
        "-m",
        "rowing_lane_rank.training_batch_admission.benchmark",
        "--worker",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(repo_root) / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    workers: dict[str, dict[str, Any]] = {}
    for mode in ("baseline", "optimized"):
        proc = subprocess.run(
            worker_cmd + [mode, "--n", str(observations), "--lanes", str(lanes), "--seed", str(seed)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            doc["subprocess_error"] = proc.stderr[-2000:]
            continue
        workers[mode] = json.loads(proc.stdout.strip().splitlines()[-1])

    if {"baseline", "optimized"} <= workers.keys():
        b = workers["baseline"]
        o = workers["optimized"]
        rss_b = b.get("vm_hwm_kb") or b["ru_maxrss_kb"]
        rss_o = o.get("vm_hwm_kb") or o["ru_maxrss_kb"]
        rss_ratio = rss_o / rss_b if rss_b else float("inf")
        sub_speedup = b["time_s"] / o["time_s"] if o["time_s"] > 0 else float("inf")
        doc["subprocess"] = {
            "baseline": b,
            "optimized": o,
            "rss_baseline_kb": rss_b,
            "rss_optimized_kb": rss_o,
            "rss_ratio": round(rss_ratio, 4),
            "subprocess_speedup": round(sub_speedup, 4),
            "meets_time_target": bool(sub_speedup >= TIME_TARGET_SPEEDUP),
            "meets_memory_target": bool(rss_ratio <= MEMORY_TARGET_RATIO),
        }
        doc["passed"] = bool(
            doc["passed"]
            and doc["subprocess"]["meets_time_target"]
            and doc["subprocess"]["meets_memory_target"]
        )
    return doc


def _repo_root() -> str:
    return str(Path(__file__).resolve().parents[3])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Training-batch admission performance benchmark")
    parser.add_argument("--worker", choices=["baseline", "optimized"], default=None)
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--lanes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args(argv)
    if args.worker:
        print(json.dumps(run_subprocess_worker(args.worker, args.n, args.lanes, args.seed)))
        return 0
    report = build_cli_bench_report(args.n, args.lanes, args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
