"""End-to-end integration tests covering pipeline, fallback storage, CLI, and HTTP API."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from rowing_lane_rank.cli import main as cli_main
from rowing_lane_rank.course_wal_db import CourseWalDatabase
from rowing_lane_rank.pipeline import RegattaSchedulingPipeline
from rowing_lane_rank.server import create_http_server


class TestEndToEndRegattaPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e_rowing.sqlite3"
        self.pipeline = RegattaSchedulingPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmpdir.cleanup()

    def test_demo_sample_data_full_pipeline_and_ledger(self) -> None:
        demo_out = self.pipeline.run_demo()
        self.assertEqual(demo_out["mode"], "demo")
        results = demo_out["batch"]["results"]
        self.assertEqual(len(results), 2)

        # Q-MORNING-HEATS-01 runs at 07:00-08:30Z, so LANE-01 ([06:00, 08:00)Z) and LANE-04 ([08:00, 10:00)Z)
        # and LANE-07 ([07:30, 09:00)Z) must be excluded by algae_maint_rerank.
        morning = results[0]
        morning_lanes = {item["lane_id"] for item in morning["scheduled_lanes"]}
        self.assertNotIn("LANE-01", morning_lanes)
        self.assertNotIn("LANE-04", morning_lanes)
        self.assertNotIn("LANE-07", morning_lanes)
        self.assertEqual(morning["eval_metrics"]["maint_violation_count"], 0)
        self.assertTrue(morning["diversity_summary"]["quota_plan"]["conservation_verified"])

        # Q-BOUNDARY-SHIFT-0800 runs at 16:00-17:30+08:00 = 08:00-09:30Z.
        # LANE-01 maintenance is [06:00, 08:00)Z, so LANE-01 MUST be allowed!
        # LANE-04 maintenance is [08:00, 10:00)Z, so LANE-04 MUST be excluded!
        boundary = results[1]
        boundary_lanes = {item["lane_id"] for item in boundary["scheduled_lanes"]}
        self.assertIn("LANE-01", boundary_lanes)
        self.assertNotIn("LANE-04", boundary_lanes)
        self.assertEqual(boundary["eval_metrics"]["maint_violation_count"], 0)

        chain = demo_out["ledger_verification"]
        self.assertTrue(chain["valid"])
        self.assertEqual(chain["checked_entries"], 2)

    def test_degraded_sample_data_isolates_faults_and_ood(self) -> None:
        degraded = self.pipeline.run_degraded_demo()
        self.assertEqual(degraded["mode"], "degraded")
        q_res = degraded["query_results"][0]
        ctx_rej_codes = {r["reason_code"] for r in q_res["context_summary"]["rejected"]}
        self.assertIn("INVALID_SHELL_CLASS", ctx_rej_codes)
        self.assertIn("INVALID_BUOY_SPACING", ctx_rej_codes)

        ood_ids = {r["candidate_id"] for r in q_res["safety_summary"]["ood_rejected"]}
        self.assertIn("OOD-SQUALL-03", ood_ids)

        excl_ids = {r["candidate_id"] for r in q_res["maintenance_summary"]["excluded_lanes"]}
        self.assertIn("MAINT-HIT-L1", excl_ids)

        self.assertTrue(degraded["offset_stress_diagnostics"]["all_finite"])
        self.assertTrue(degraded["constant_feature_diagnostics"]["all_finite"])
        self.assertEqual(
            set(degraded["constant_feature_diagnostics"]["constant_feature_names"]),
            {"crosswind_mps", "water_chop_mm", "buoy_drag_coeff"},
        )

    def test_unwritable_db_parent_file_fallback(self) -> None:
        # Use a regular file as the parent path so mkdir/open deterministically fails even as root
        blocker_file = Path(self.tmpdir.name) / "blocker_file"
        blocker_file.write_text("occupied-by-file", encoding="utf-8")
        unwritable_db_path = blocker_file / "nested.sqlite"

        fallback_db = CourseWalDatabase(unwritable_db_path)
        try:
            self.assertTrue(fallback_db.status.fallback_active)
            self.assertEqual(fallback_db.status.effective_path, ":memory:")
            self.assertIn("NotADirectoryError", fallback_db.status.fallback_reason)
        finally:
            fallback_db.close()

        fallback_pipeline = RegattaSchedulingPipeline(db_path=unwritable_db_path)
        try:
            health = fallback_pipeline.health_snapshot()
            self.assertTrue(health["storage"]["fallback_active"])
            demo = fallback_pipeline.run_demo()
            self.assertTrue(demo["ledger_verification"]["valid"])
        finally:
            fallback_pipeline.close()

    def test_policy_publish_rollback_and_ledger_export_roundtrip(self) -> None:
        active_v1 = self.pipeline.active_policy()
        new_policy = dict(active_v1.policy, temperature=1.6, target_slot_count=4)
        pub_res = self.pipeline.publish_policy(new_policy, expected_version=1, notes="tune temp")
        self.assertEqual(pub_res["snapshot"]["version_no"], 2)
        self.assertEqual(self.pipeline.safety_ranker.invalidation_count, 1)
        self.assertEqual(self.pipeline.algae_rerank.invalidation_count, 1)
        self.assertEqual(self.pipeline.ledger.invalidation_count, 1)

        rb_res = self.pipeline.rollback_policy(target_version=1, expected_version=2)
        self.assertEqual(rb_res["snapshot"]["version_no"], 3)
        self.assertAlmostEqual(rb_res["snapshot"]["policy"]["temperature"], 1.25)

        self.pipeline.run_demo()
        export_path = Path(self.tmpdir.name) / "e2e_ledger.json"
        receipt = self.pipeline.export_ledger(export_path)
        self.assertEqual(receipt["entry_count"], 2)
        self.assertTrue(receipt["chain_valid"])
        exported = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(exported["active_config_hash"], rb_res["snapshot"]["config_hash"])

    def test_cli_demo_and_eval_subcommands(self) -> None:
        cli_db = Path(self.tmpdir.name) / "cli_run.sqlite3"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_demo = cli_main(["--db-path", str(cli_db), "demo"])
            rc_eval = cli_main(["--db-path", str(cli_db), "eval"])
            rc_verify = cli_main(["--db-path", str(cli_db), "ledger-verify"])
        self.assertEqual(rc_demo, 0)
        self.assertEqual(rc_eval, 0)
        self.assertEqual(rc_verify, 0)
        self.assertIn("Q-MORNING-HEATS-01", buf.getvalue())

    def test_http_server_routes_rank_and_optimistic_lock_conflict(self) -> None:
        srv_db = Path(self.tmpdir.name) / "http_srv.sqlite3"
        server = create_http_server(host="127.0.0.1", port=0, db_path=srv_db)
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base_url}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_version"], 1)

            with urllib.request.urlopen(f"{base_url}/routes", timeout=3) as resp:
                routes_doc = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes_doc["routes"]), 10)

            req_rank = urllib.request.Request(
                f"{base_url}/api/lanes/rank",
                data=json.dumps(
                    {
                        "query_id": "HTTP-Q1",
                        "slot_start_utc": "2026-05-10T08:00:00Z",
                        "slot_end_utc": "2026-05-10T09:00:00Z",
                        "target_slot_count": 3,
                        "candidates": [
                            {
                                "candidate_id": "H-1",
                                "lane_id": "LANE-01",
                                "shell_class": "1x",
                                "crosswind_mps": 1.8,
                                "water_chop_mm": 22.0,
                                "buoy_drag_coeff": 0.14,
                            },
                            {
                                "candidate_id": "H-2",
                                "lane_id": "LANE-02",
                                "shell_class": "2x",
                                "crosswind_mps": 2.1,
                                "water_chop_mm": 25.0,
                                "buoy_drag_coeff": 0.16,
                            },
                            {
                                "candidate_id": "H-3",
                                "lane_id": "LANE-04",
                                "shell_class": "4-",
                                "crosswind_mps": 2.4,
                                "water_chop_mm": 28.0,
                                "buoy_drag_coeff": 0.18,
                            },
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_rank, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                ranked = json.loads(resp.read().decode("utf-8"))
                scheduled_ids = [item["lane_id"] for item in ranked["scheduled_lanes"]]
                self.assertIn("LANE-01", scheduled_ids)
                self.assertNotIn("LANE-04", scheduled_ids)

            # Stale expected_version=99 must return HTTP 409 Conflict
            with urllib.request.urlopen(f"{base_url}/api/policy/active", timeout=3) as resp:
                active_doc = json.loads(resp.read().decode("utf-8"))
            req_conflict = urllib.request.Request(
                f"{base_url}/api/policy/publish",
                data=json.dumps({"expected_version": 99, "policy": active_doc["policy"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(req_conflict, timeout=3)
            self.assertEqual(http_err.exception.code, 409)
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
