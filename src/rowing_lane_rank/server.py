"""Pure-stdlib ThreadingHTTPServer JSON API for rowing_lane_rank."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from typing import Any

from rowing_lane_rank.algae_maint_rerank import AlgaeMaintError
from rowing_lane_rank.course_policy_vault import (
    PolicyValidationError,
    StalePolicyVersionError,
    UnknownPolicyVersionError,
)
from rowing_lane_rank.coxswain_ctx_prep import ContextPreparationError
from rowing_lane_rank.pipeline import RegattaSchedulingPipeline
from rowing_lane_rank.regatta_eval_suite import EvalSuiteError
from rowing_lane_rank.regatta_safety_ranker import SafetyRankerError
from rowing_lane_rank.rowing_rank_ledger import LedgerError
from rowing_lane_rank.scull_welford_norm import WelfordNormError
from rowing_lane_rank.shell_div_mixer import ShellDiversityError
from rowing_lane_rank.training_batch_admission import TrainingBatchError
from rowing_lane_rank.training_batch_admission.benchmark import build_cli_bench_report


ROUTE_INVENTORY: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and policy/ledger status"},
    {"method": "GET", "path": "/routes", "summary": "List all supported JSON API endpoints"},
    {"method": "GET", "path": "/api/policy/active", "summary": "Fetch active course policy snapshot"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish policy with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Rollback policy with optimistic lock"},
    {"method": "POST", "path": "/api/context/prepare", "summary": "Parse crew boat class and lane context"},
    {"method": "POST", "path": "/api/features/normalize", "summary": "Run Welford hydro feature normalization"},
    {"method": "POST", "path": "/api/lanes/rank", "summary": "Run full safety ranking, shell mix, and algae exclusion"},
    {"method": "GET", "path": "/api/ledger/verify", "summary": "Verify SHA-256 hash-chain integrity"},
    {"method": "POST", "path": "/api/ledger/export", "summary": "Atomically export ledger JSON"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Run offline regatta_eval_suite benchmark"},
    {"method": "POST", "path": "/api/training/batches/admit", "summary": "Admit a training batch: roster, baseline version, score sheet"},
    {"method": "GET", "path": "/api/training/batches/{batch_id_or_version}", "summary": "Fetch a stored batch admission report"},
    {"method": "POST", "path": "/api/training/fuzz", "summary": "Replay rain-scenario invariant and idempotency checks"},
    {"method": "POST", "path": "/api/training/bench", "summary": "Run 100k-observation admission performance benchmark"},
)


class RowingApiServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared RegattaSchedulingPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: RegattaSchedulingPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, RowingRequestHandler)


class RowingRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler with strict status codes for validation and version conflicts."""

    server: RowingApiServer

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout clean for structured CLI/API harnesses
        return

    def _send_json(self, status_code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        content_len_raw = self.headers.get("Content-Length", "0")
        try:
            content_len = int(content_len_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length: {content_len_raw}") from exc
        if content_len <= 0:
            return {}
        raw_bytes = self.rfile.read(content_len)
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.server.pipeline.health_snapshot())
            elif path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_INVENTORY)})
            elif path == "/api/policy/active":
                snap = self.server.pipeline.active_policy()
                self._send_json(HTTPStatus.OK, asdict(snap))
            elif path == "/api/ledger/verify":
                self._send_json(HTTPStatus.OK, self.server.pipeline.verify_ledger())
            elif path.startswith("/api/training/batches/"):
                batch_ref = path[len("/api/training/batches/"):].strip("/")
                report = self.server.pipeline.batch_admission.get_stored_report(batch_ref)
                if report is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {
                            "error": "UNKNOWN_BASELINE_VERSION",
                            "detail": f"No stored training batch matches '{batch_ref}'",
                        },
                    )
                else:
                    self._send_json(HTTPStatus.OK, report.to_dict())
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "NOT_FOUND", "detail": f"Unknown GET route: {path}"},
                )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": type(exc).__name__, "detail": str(exc)},
            )

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
            if path == "/api/policy/publish":
                if "expected_version" not in body or "policy" not in body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_REQUEST", "detail": "Both 'expected_version' and 'policy' are required"},
                    )
                    return
                res = self.server.pipeline.publish_policy(
                    policy_payload=body["policy"],
                    expected_version=int(body["expected_version"]),
                    published_by=str(body.get("published_by") or "api-dispatcher"),
                    notes=str(body.get("notes") or ""),
                )
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/policy/rollback":
                if "target_version" not in body or "expected_version" not in body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_REQUEST", "detail": "Both 'target_version' and 'expected_version' are required"},
                    )
                    return
                res = self.server.pipeline.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    published_by=str(body.get("published_by") or "api-dispatcher"),
                    notes=str(body.get("notes") or ""),
                )
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/context/prepare":
                self._send_json(HTTPStatus.OK, self.server.pipeline.prepare_context(body))
            elif path == "/api/features/normalize":
                samples = body.get("samples")
                if not isinstance(samples, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_REQUEST", "detail": "'samples' list is required"},
                    )
                    return
                res = self.server.pipeline.normalize_features(
                    samples=samples,
                    refit=bool(body.get("refit", False)),
                )
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/lanes/rank":
                record_ledger = bool(body.get("record_ledger", True))
                if "queries" in body and isinstance(body["queries"], list):
                    res = self.server.pipeline.rank_batch(body["queries"], record_ledger=record_ledger)
                else:
                    res = self.server.pipeline.rank_query(body, record_ledger=record_ledger)
                self._send_json(HTTPStatus.OK, res)
            elif path == "/api/ledger/export":
                export_dir = Path(os.environ.get("ROWING_EXPORT_DIR") or (self.server.pipeline.repo_root / "data" / "exports"))
                out_path = Path(str(body.get("export_path") or (export_dir / "rowing_rank_ledger.json")))
                self._send_json(HTTPStatus.OK, self.server.pipeline.export_ledger(out_path))
            elif path == "/api/eval/run":
                if not body.get("queries"):
                    bench_path = self.server.pipeline.repo_root / "sample_data" / "regatta_eval_bench.json"
                    bench_doc = json.loads(bench_path.read_text(encoding="utf-8"))
                else:
                    bench_doc = body
                self._send_json(HTTPStatus.OK, self.server.pipeline.evaluate_benchmark(bench_doc))
            elif path in ("/api/training/batches/admit", "/api/batches/admit"):
                self._send_json(HTTPStatus.OK, self.server.pipeline.admit_training_batch(body))
            elif path == "/api/training/fuzz":
                replay = self.server.pipeline.run_fault_replay()
                status = HTTPStatus.OK if replay.get("all_passed") else HTTPStatus.UNPROCESSABLE_ENTITY
                self._send_json(status, replay)
            elif path == "/api/training/bench":
                metrics = build_cli_bench_report(
                    observations=int(body.get("observations", 100_000)),
                    lanes=int(body.get("lanes", 12)),
                    seed=int(body.get("seed", 20261208)),
                )
                self._send_json(HTTPStatus.OK, metrics)
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "NOT_FOUND", "detail": f"Unknown POST route: {path}"},
                )
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.reason_code,
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                    "detail": exc.detail,
                },
            )
        except (
            ContextPreparationError,
            PolicyValidationError,
            UnknownPolicyVersionError,
            WelfordNormError,
            SafetyRankerError,
            ShellDiversityError,
            AlgaeMaintError,
            LedgerError,
            EvalSuiteError,
            TrainingBatchError,
        ) as exc:
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": getattr(exc, "reason_code", type(exc).__name__), "detail": str(exc)},
            )
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "BAD_REQUEST", "detail": str(exc)},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": type(exc).__name__, "detail": str(exc)},
            )


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
) -> RowingApiServer:
    pipeline = RegattaSchedulingPipeline(
        db_path=db_path,
        policy_path=policy_path,
        seed_path=seed_path,
    )
    return RowingApiServer((host, port), pipeline=pipeline)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rowing Lane Rank JSON HTTP Server")
    parser.add_argument("--host", default=os.environ.get("ROWING_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ROWING_PORT", "8000")))
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--policy-path", default=None)
    parser.add_argument("--seed-path", default=None)
    args = parser.parse_args(argv)

    server = create_http_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_path=args.seed_path,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.pipeline.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
