"""Tests for training-batch admission rosters, content-addressed baseline versions,
affine invariance, single-lane isolation, idempotent re-uploads, and the 100k perf gate."""

from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from rowing_lane_rank.cli import main as cli_main
from rowing_lane_rank.pipeline import RegattaSchedulingPipeline
from rowing_lane_rank.server import create_http_server
from rowing_lane_rank.training_batch_admission import (
    BatchAdmissionConfig,
    TrainingBatchError,
    run_admission_kernel,
)
from rowing_lane_rank.training_batch_admission.benchmark import (
    generate_observation_records,
    naive_canonical_baseline,
    run_benchmark,
)
from rowing_lane_rank.training_batch_admission.scenario import (
    SHALLOW_LANE,
    build_rain_scenario_payload,
    load_old_seed_baseline,
    run_fault_replay,
    _transform_batch,
)
from rowing_lane_rank.training_batch_admission.service import (
    DEFAULT_TRAINING_POLICY,
    build_training_score_sheet,
    compute_report,
    score_query_against_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "sample_data" / "rain_training_batch.json"
STANDARD_LANES = [f"LANE-{i:02d}" for i in range(1, 9)]


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class TestRainBatchAdmission(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "training.sqlite3"
        self.pipeline = RegattaSchedulingPipeline(db_path=self.db_path)
        self.payload = _load_fixture()

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmpdir.cleanup()

    def test_fixture_file_matches_scenario_builder(self) -> None:
        built = build_rain_scenario_payload()
        self.assertEqual(self.payload, built)

    def test_roster_counts_and_content_addressed_version(self) -> None:
        out = self.pipeline.admit_training_batch(self.payload)
        version = out["baseline_version"]
        self.assertTrue(version.startswith("BL-"))
        self.assertEqual(len(version), len("BL-") + 16)
        self.assertEqual(out["batch_id"], "TRAIN-20260510-RAIN-LAKE")

        adm = out["admission"]
        self.assertEqual(adm["received_count"], 55)
        self.assertEqual(adm["invalid_count"], 0)
        self.assertEqual(adm["duplicate_count"], 1)
        self.assertEqual(adm["unique_count"], 54)
        self.assertEqual(adm["admitted_count"], 48)
        self.assertEqual(adm["lane_count"], 9)

        admitted_lanes = {e["lane_id"] for e in adm["admission_list"]}
        self.assertEqual(admitted_lanes, set(STANDARD_LANES))
        self.assertNotIn(SHALLOW_LANE, admitted_lanes)
        self.assertEqual(len(adm["admission_list"]), 48)

        shallow = next(p for p in adm["lane_profiles"] if p["lane_id"] == SHALLOW_LANE)
        self.assertTrue(shallow["local_anomaly"])
        self.assertEqual(shallow["reason_code"], "LOCAL_LANE_ANOMALY")
        self.assertGreater(shallow["lane_anomaly_score"], 8.0)
        self.assertEqual(shallow["admitted_observation_count"], 0)
        shallow_decisions = [e for e in adm["decision_list"] if e["lane_id"] == SHALLOW_LANE]
        self.assertEqual(len(shallow_decisions), 6)
        self.assertTrue(all(not e["admitted"] for e in shallow_decisions))
        self.assertTrue(
            all(e["reason_code"] == "LOCAL_LANE_ANOMALY" for e in shallow_decisions)
        )

        # The published baseline follows the post-rain lake-wide shift, not the calm seed.
        self.assertGreater(adm["baseline"]["center"]["crosswind_mps"], 4.5)
        self.assertGreater(adm["baseline"]["center"]["water_chop_mm"], 50.0)

        receipt = out["receipt"]
        self.assertFalse(receipt["replayed"])
        self.assertEqual(receipt["upload_count"], 1)
        self.assertEqual(receipt["new_dedup_rows"], 54)
        self.assertEqual(self.pipeline.batch_admission.dedup_observation_count(), 54)
        self.assertEqual(self.pipeline.batch_admission.registry_count(), 1)

    def test_new_baseline_accepts_normal_light_boats_but_flags_shallow(self) -> None:
        out = self.pipeline.admit_training_batch(self.payload)
        sheet = out["score_sheet"]
        self.assertEqual(sheet["baseline_version"], out["baseline_version"])
        light = sheet["queries"][1]
        self.assertEqual(light["query_id"], "Q-RAIN-LIGHT-02")
        rows = {r["candidate_id"]: r for r in light["rows"]}

        self.assertFalse(rows["C-RAIN-L01"]["ood_rejected"])
        self.assertFalse(rows["C-RAIN-L02"]["ood_rejected"])
        self.assertLess(rows["C-RAIN-L01"]["z_l2_norm"], 4.2)
        self.assertLess(rows["C-RAIN-L02"]["z_l2_norm"], 4.2)

        rogue = rows["C-RAIN-SH1"]
        self.assertTrue(rogue["ood_rejected"])
        self.assertEqual(rogue["ood_reason_code"], "OOD_EXTREME_HYDRO_STATE")
        self.assertGreater(rogue["z_l2_norm"], 4.2)
        self.assertEqual(light["ood_rejected_ids"], ("C-RAIN-SH1",))
        self.assertEqual(light["ranked_candidate_ids"], ("C-RAIN-L02", "C-RAIN-L01"))

        # The full scheduling pipeline can select the stored batch baseline by version.
        ranked = self.pipeline.rank_query(
            self.payload["queries"][1],
            record_ledger=False,
            baseline_version=out["baseline_version"],
        )
        scheduled_lanes = {item["lane_id"] for item in ranked["scheduled_lanes"]}
        self.assertEqual(scheduled_lanes, {"LANE-01", "LANE-02"})
        ood_ids = {r["candidate_id"] for r in ranked["safety_summary"]["ood_rejected"]}
        self.assertIn("C-RAIN-SH1", ood_ids)

    def test_old_calm_baseline_rejects_the_rain_light_boats(self) -> None:
        light_query = self.payload["queries"][1]
        old_baseline = load_old_seed_baseline()
        old_sheet = score_query_against_baseline(
            "Q-RAIN-LIGHT-02",
            old_baseline,
            light_query["candidates"],
            policy=DEFAULT_TRAINING_POLICY,
            config_hash="old-seed-test",
        )
        rows = {r.candidate_id: r for r in old_sheet.rows}
        self.assertTrue(rows["C-RAIN-L01"].ood_rejected)
        self.assertTrue(rows["C-RAIN-L02"].ood_rejected)
        self.assertTrue(rows["C-RAIN-SH1"].ood_rejected)
        self.assertGreater(rows["C-RAIN-L01"].z_l2_norm, 4.2)

    def test_affine_unit_and_translation_invariance(self) -> None:
        report = compute_report(build_rain_scenario_payload())
        original_sheet = build_training_score_sheet(
            report,
            build_rain_scenario_payload()["queries"],
            policy=DEFAULT_TRAINING_POLICY,
            config_hash="inv-base",
        )
        base_light = original_sheet.queries[1]
        base_order = [r.candidate_id for r in base_light.rows]
        base_z = {r.candidate_id: dict(r.robust_z) for r in base_light.rows}

        for kind in ("unit_mps_to_kmh", "unit_mm_to_cm", "global_translation", "uniform_scale_10x"):
            transformed = _transform_batch(build_rain_scenario_payload(), kind)
            t_report = compute_report(transformed)
            t_sheet = build_training_score_sheet(
                t_report,
                transformed["queries"],
                policy=DEFAULT_TRAINING_POLICY,
                config_hash=f"inv-{kind}",
                strict_context=False,
            )
            t_light = t_sheet.queries[1]
            self.assertEqual(
                [r.candidate_id for r in t_light.rows],
                base_order,
                msg=f"ranking changed under {kind}",
            )
            t_z = {r.candidate_id: dict(r.robust_z) for r in t_light.rows}
            for cid, zmap in base_z.items():
                for feat, zval in zmap.items():
                    self.assertAlmostEqual(
                        zval, t_z[cid][feat], places=9, msg=f"{kind} {cid} {feat}"
                    )

    def test_rerun_and_duplicate_reupload_are_identical_and_not_double_counted(self) -> None:
        out1 = self.pipeline.admit_training_batch(self.payload)
        out2 = self.pipeline.admit_training_batch(copy.deepcopy(self.payload))

        self.assertEqual(out2["baseline_version"], out1["baseline_version"])
        self.assertEqual(out2["admission"], out1["admission"])
        self.assertEqual(out2["score_sheet"], out1["score_sheet"])
        self.assertEqual(out2["schedule_results"], out1["schedule_results"])
        self.assertFalse(out1["receipt"]["replayed"])
        self.assertTrue(out2["receipt"]["replayed"])
        self.assertEqual(out2["receipt"]["upload_count"], 2)
        self.assertEqual(out2["receipt"]["new_dedup_rows"], 0)
        self.assertEqual(self.pipeline.batch_admission.dedup_observation_count(), 54)
        self.assertEqual(self.pipeline.batch_admission.registry_count(), 1)

        # A second pipeline instance against the same WAL file simulates a new process re-upload.
        second = RegattaSchedulingPipeline(db_path=self.db_path)
        try:
            out3 = second.admit_training_batch(copy.deepcopy(self.payload))
            self.assertEqual(out3["baseline_version"], out1["baseline_version"])
            self.assertTrue(out3["receipt"]["replayed"])
            self.assertEqual(second.batch_admission.dedup_observation_count(), 54)
            self.assertEqual(second.batch_admission.registry_count(), 1)
        finally:
            second.close()

    def test_inline_duplicate_rows_collapse(self) -> None:
        observations = []
        for lane in ("LANE-A", "LANE-B"):
            for k in range(3):
                observations.append(
                    {
                        "observation_id": f"OBS-{lane}-{k}",
                        "lane_id": lane,
                        "shell_class": "2x",
                        "observed_at_utc": "2026-05-10T06:00:00Z",
                        "crosswind_mps": 3.0 + k * 0.1,
                        "water_chop_mm": 30.0 + k,
                        "buoy_drag_coeff": 0.2,
                    }
                )
        # Two exact repeat rows (same observation_id and content).
        observations.append(copy.deepcopy(observations[0]))
        observations.append(copy.deepcopy(observations[3]))
        payload = {"batch_id": "BATCH-DUP-UNIT", "observations": observations}

        out1 = self.pipeline.admit_training_batch(payload)
        self.assertEqual(out1["admission"]["received_count"], 8)
        self.assertEqual(out1["admission"]["duplicate_count"], 2)
        self.assertEqual(out1["admission"]["unique_count"], 6)
        self.assertEqual(out1["admission"]["admitted_count"], 6)
        self.assertEqual(self.pipeline.batch_admission.dedup_observation_count(), 6)

        out2 = self.pipeline.admit_training_batch(copy.deepcopy(payload))
        self.assertEqual(out2["baseline_version"], out1["baseline_version"])
        self.assertTrue(out2["receipt"]["replayed"])
        self.assertEqual(self.pipeline.batch_admission.dedup_observation_count(), 6)

    def test_single_lane_anomaly_does_not_move_other_lanes(self) -> None:
        payload = build_rain_scenario_payload()
        config = BatchAdmissionConfig()
        kernel1 = run_admission_kernel(payload["observations"], config)

        amplified = copy.deepcopy(payload)
        for obs in amplified["observations"]:
            if obs["lane_id"] == SHALLOW_LANE:
                obs["crosswind_mps"] += 4.0
                obs["water_chop_mm"] += 60.0
                obs["buoy_drag_coeff"] += 0.2
        kernel2 = run_admission_kernel(amplified["observations"], config)

        self.assertEqual(kernel1.admitted_count, kernel2.admitted_count)
        self.assertIn(SHALLOW_LANE, kernel1.flagged_lanes)
        self.assertIn(SHALLOW_LANE, kernel2.flagged_lanes)
        self.assertGreater(kernel2.lane_scores[SHALLOW_LANE], kernel1.lane_scores[SHALLOW_LANE])
        for lane in STANDARD_LANES:
            drift = abs(kernel1.lane_scores[lane] - kernel2.lane_scores[lane])
            self.assertLess(drift, 0.15, msg=f"normal lane {lane} moved by {drift}")

        # Kernel counts agree with the full deterministic report.
        report = compute_report(payload)
        self.assertEqual(kernel1.unique_count, report.unique_count)
        self.assertEqual(kernel1.admitted_count, report.admitted_count)
        self.assertEqual(kernel1.rejected_count, report.excluded_count - report.invalid_count
                         - report.duplicate_count)

    def test_invalid_and_empty_batches_raise(self) -> None:
        with self.assertRaises(TrainingBatchError) as ctx:
            self.pipeline.admit_training_batch({"batch_id": "EMPTY", "observations": []})
        self.assertEqual(ctx.exception.reason_code, "MISSING_OBSERVATIONS")

        all_bad = {
            "batch_id": "BAD-ROWS",
            "observations": [
                "not-an-object",
                {"lane_id": "", "crosswind_mps": 1.0, "water_chop_mm": 1.0, "buoy_drag_coeff": 0.1},
                {"lane_id": "LANE-X", "crosswind_mps": float("nan"),
                 "water_chop_mm": 1.0, "buoy_drag_coeff": 0.1},
                {"lane_id": "LANE-X", "water_chop_mm": 1.0, "buoy_drag_coeff": 0.1},
            ],
        }
        with self.assertRaises(TrainingBatchError) as ctx_bad:
            compute_report(all_bad)
        self.assertEqual(ctx_bad.exception.reason_code, "MISSING_OBSERVATIONS")

        # Malformed rows are isolated; valid rows still produce a report.
        mixed = {
            "batch_id": "MIXED-ROWS",
            "observations": [
                "not-an-object",
                {"lane_id": "LANE-OK", "observation_id": "OK-1", "crosswind_mps": 3.0,
                 "water_chop_mm": 30.0, "buoy_drag_coeff": 0.2},
                {"lane_id": "LANE-OK", "observation_id": "OK-2", "crosswind_mps": 3.2,
                 "water_chop_mm": 32.0, "buoy_drag_coeff": 0.21},
                {"lane_id": "LANE-BAD", "crosswind_mps": float("inf"),
                 "water_chop_mm": 1.0, "buoy_drag_coeff": 0.1},
            ],
        }
        report = compute_report(mixed)
        self.assertEqual(report.invalid_count, 2)
        self.assertEqual(report.unique_count, 2)
        self.assertEqual(report.admitted_count, 2)

    def test_unknown_baseline_version_rejected_by_rank(self) -> None:
        with self.assertRaises(TrainingBatchError) as ctx:
            self.pipeline.rank_query(
                {
                    "query_id": "Q-NO-BASELINE",
                    "slot_start_utc": "2026-05-10T10:00:00Z",
                    "slot_end_utc": "2026-05-10T11:00:00Z",
                    "candidates": [],
                },
                record_ledger=False,
                baseline_version="BL-DEADBEEFDEADBEEF",
            )
        self.assertEqual(ctx.exception.reason_code, "UNKNOWN_BASELINE_VERSION")

    def test_jsonl_batch_file_loading(self) -> None:
        jsonl_path = Path(self.tmpdir.name) / "batch.jsonl"
        lines = [
            {"observation_id": "J1", "lane_id": "LANE-01", "crosswind_mps": 3.0,
             "water_chop_mm": 30.0, "buoy_drag_coeff": 0.2},
            {"observation_id": "J2", "lane_id": "LANE-02", "crosswind_mps": 3.2,
             "water_chop_mm": 32.0, "buoy_drag_coeff": 0.21},
        ]
        jsonl_path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
        from rowing_lane_rank.training_batch_admission import load_batch_document

        doc = load_batch_document(jsonl_path)
        self.assertEqual(len(doc["observations"]), 2)


class TestPerformanceGate100k(unittest.TestCase):
    def test_100k_kernel_meets_time_and_memory_targets(self) -> None:
        metrics = run_benchmark(observations=100_000, lanes=12, repeats=3)
        self.assertEqual(metrics.observations, 100_000)
        self.assertTrue(metrics.counts["admission_counts_match"])
        self.assertEqual(metrics.counts["admitted_count"], metrics.counts["baseline_admitted"])
        # Spec gates: >=20% faster than the canonical baseline and <=1.5x peak memory.
        self.assertGreaterEqual(metrics.speedup, 1.20, msg=metrics.to_dict())
        self.assertLessEqual(metrics.memory_ratio, 1.5, msg=metrics.to_dict())
        self.assertTrue(metrics.meets_time_target)
        self.assertTrue(metrics.meets_memory_target)
        self.assertTrue(metrics.passed)

    def test_kernel_and_canonical_baseline_agree_on_100k_counts(self) -> None:
        records = generate_observation_records(100_000, lanes=12, seed=4242)
        config = BatchAdmissionConfig()
        kernel = run_admission_kernel(records, config)
        baseline = naive_canonical_baseline(records, config)
        self.assertEqual(kernel.unique_count, baseline["unique"])
        self.assertEqual(kernel.admitted_count, baseline["admitted"])
        self.assertEqual(kernel.rejected_count, baseline["rejected"])
        self.assertEqual(kernel.lane_count, baseline["lanes"])


class TestCliAndHttpTrainingSurface(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "cli_training.sqlite3"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _run_cli(self, *argv: str) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--db-path", str(self.db_path), *argv])
        text = buf.getvalue().strip()
        try:
            return rc, json.loads(text)
        except json.JSONDecodeError:
            return rc, {"_raw": text}

    def test_cli_batch_admit_fuzz_and_bench(self) -> None:
        rc, doc = self._run_cli(
            "batch-admit", "--input", str(FIXTURE_PATH)
        )
        self.assertEqual(rc, 0, msg=doc)
        self.assertTrue(doc["baseline_version"].startswith("BL-"))
        self.assertIn("score_sheet", doc)
        self.assertEqual(doc["admission"]["admitted_count"], 48)

        rc_fuzz, fuzz = self._run_cli("fuzz")
        self.assertEqual(rc_fuzz, 0, msg=fuzz)
        self.assertTrue(fuzz["all_passed"], msg=json.dumps(fuzz, ensure_ascii=False)[:2000])
        self.assertEqual(fuzz["passed_count"], fuzz["check_count"])

        rc_bench, bench = self._run_cli("bench", "-n", "20000", "--lanes", "8")
        self.assertEqual(rc_bench, 0, msg=bench)
        self.assertEqual(bench["observations"], 20_000)
        self.assertIn("speedup", bench)
        self.assertIn("memory_ratio", bench)

    def test_http_training_routes(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            payload = _load_fixture()
            req = urllib.request.Request(
                f"{base}/api/training/batches/admit",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 200)
                admitted = json.loads(resp.read().decode("utf-8"))
            version = admitted["baseline_version"]
            self.assertTrue(version.startswith("BL-"))

            with urllib.request.urlopen(f"{base}/api/training/batches/{version}", timeout=10) as resp:
                stored = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(stored["batch_id"], "TRAIN-20260510-RAIN-LAKE")

            req_fuzz = urllib.request.Request(
                f"{base}/api/training/fuzz",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_fuzz, timeout=60) as resp:
                self.assertEqual(resp.status, 200)
                replay = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(replay["all_passed"])

            with urllib.request.urlopen(f"{base}/routes", timeout=10) as resp:
                routes = json.loads(resp.read().decode("utf-8"))["routes"]
            paths = {r["path"] for r in routes}
            self.assertIn("/api/training/batches/admit", paths)
            self.assertIn("/api/training/fuzz", paths)
            self.assertIn("/api/training/bench", paths)
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()
            thread.join(timeout=2)


class TestFaultReplaySuite(unittest.TestCase):
    def test_fault_replay_all_checks_pass(self) -> None:
        report = run_fault_replay()
        self.assertTrue(report["all_passed"], msg=json.dumps(report, ensure_ascii=False, indent=2))
        self.assertGreaterEqual(report["check_count"], 8)


if __name__ == "__main__":
    unittest.main()
