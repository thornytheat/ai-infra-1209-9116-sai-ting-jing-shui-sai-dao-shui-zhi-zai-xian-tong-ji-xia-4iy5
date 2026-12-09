"""Command-line interface for rowing_lane_rank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from rowing_lane_rank.course_policy_vault import PolicyVaultError
from rowing_lane_rank.coxswain_ctx_prep import ContextPreparationError
from rowing_lane_rank.pipeline import RegattaSchedulingPipeline
from rowing_lane_rank.training_batch_admission import TrainingBatchError, load_batch_document
from rowing_lane_rank.training_batch_admission.benchmark import build_cli_bench_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rowing_lane_rank",
        description="Flatwater rowing lane safety ranking, diversification, and maintenance reranking CLI",
    )
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL database")
    parser.add_argument("--policy-path", default=None, help="Path to seed policy JSON")
    parser.add_argument("--seed-path", default=None, help="Path to baseline hydro seed JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run clean sample_data regatta lane scheduling demo")
    sub.add_parser("run", help="Alias of demo: run the clean sample scheduling demo")
    sub.add_parser("degraded", help="Run dirty/degenerate edge-case demonstration")

    rank_p = sub.add_parser("rank", help="Rank a lane query JSON file")
    rank_p.add_argument("--input", required=True, help="Path to query JSON file")
    rank_p.add_argument("--no-ledger", action="store_true", help="Skip appending to hash-chain ledger")
    rank_p.add_argument(
        "--baseline-version",
        default=None,
        help="Content-addressed training baseline version (BL-...) or batch_id to score against",
    )

    batch_p = sub.add_parser(
        "batch-admit",
        aliases=["admit-batch", "train-batch", "training-batch", "admit", "train"],
        help="Admit a training buoy-observation batch: roster + deterministic baseline version + score sheet",
    )
    batch_p.add_argument("--input", required=True, help="Path to training batch JSON/JSONL file")

    bench_p = sub.add_parser(
        "bench",
        aliases=["batch-bench", "benchmark"],
        help="Benchmark 100k-observation admission throughput/memory against the reference baseline",
    )
    bench_p.add_argument("-n", "--observations", type=int, default=100_000, help="Observation count")
    bench_p.add_argument("--lanes", type=int, default=12, help="Regular lane count")
    bench_p.add_argument("--seed", type=int, default=20261208, help="Deterministic RNG seed")
    bench_p.add_argument("--strict", action="store_true", help="Exit non-zero when target ratios are missed")

    sub.add_parser(
        "fuzz",
        aliases=["fault-replay", "fault_replay", "replay-faults"],
        help="Replay the post-rain scenario and verify all admission/invariance/idempotency checks",
    )

    pub_p = sub.add_parser("policy-publish", help="Publish a new course policy with optimistic lock")
    pub_p.add_argument("--policy", required=True, help="Path to new policy JSON")
    pub_p.add_argument("--expected-version", required=True, type=int, help="Expected current active version")
    pub_p.add_argument("--published-by", default="cli-dispatcher", help="Publisher identifier")
    pub_p.add_argument("--notes", default="", help="Change notes")

    rb_p = sub.add_parser("policy-rollback", help="Roll back to a prior policy version")
    rb_p.add_argument("--version", required=True, type=int, help="Target version to restore")
    rb_p.add_argument("--expected-version", required=True, type=int, help="Expected current active version")
    rb_p.add_argument("--published-by", default="cli-dispatcher", help="Operator identifier")

    sub.add_parser("ledger-verify", help="Verify SHA-256 hash-chain integrity")

    exp_p = sub.add_parser("ledger-export", help="Atomically export hash-chained ledger to JSON")
    exp_p.add_argument("--out", required=True, help="Output JSON file path")

    eval_p = sub.add_parser("eval", help="Run offline regatta_eval_suite benchmark")
    eval_p.add_argument("--bench", default=None, help="Path to benchmark JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = RegattaSchedulingPipeline(
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_path=args.seed_path,
    )
    try:
        output: Any
        if args.command in ("demo", "run"):
            output = pipeline.run_demo()
        elif args.command == "degraded":
            output = pipeline.run_degraded_demo()
        elif args.command == "rank":
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
            if "queries" in payload and isinstance(payload["queries"], list):
                output = pipeline.rank_batch(
                    payload["queries"],
                    record_ledger=not args.no_ledger,
                    baseline_version=args.baseline_version,
                )
            else:
                output = pipeline.rank_query(
                    payload,
                    record_ledger=not args.no_ledger,
                    baseline_version=args.baseline_version,
                )
        elif args.command in (
            "batch-admit", "admit-batch", "train-batch", "training-batch", "admit", "train",
        ):
            batch_doc = load_batch_document(args.input)
            output = pipeline.admit_training_batch(batch_doc)
        elif args.command in ("bench", "batch-bench", "benchmark"):
            output = build_cli_bench_report(
                observations=args.observations,
                lanes=args.lanes,
                seed=args.seed,
            )
        elif args.command in ("fuzz", "fault-replay", "fault_replay", "replay-faults"):
            output = pipeline.run_fault_replay()
            if not output.get("all_passed", False):
                print(json.dumps(output, indent=2, ensure_ascii=False), file=sys.stdout)
                return 1
        elif args.command == "policy-publish":
            pol = json.loads(Path(args.policy).read_text(encoding="utf-8"))
            output = pipeline.publish_policy(
                policy_payload=pol,
                expected_version=args.expected_version,
                published_by=args.published_by,
                notes=args.notes,
            )
        elif args.command == "policy-rollback":
            output = pipeline.rollback_policy(
                target_version=args.version,
                expected_version=args.expected_version,
                published_by=args.published_by,
            )
        elif args.command == "ledger-verify":
            output = pipeline.verify_ledger()
        elif args.command == "ledger-export":
            output = pipeline.export_ledger(args.out)
        elif args.command == "eval":
            bench_path = (
                Path(args.bench)
                if args.bench
                else (pipeline.repo_root / "sample_data" / "regatta_eval_bench.json")
            )
            bench_doc = json.loads(bench_path.read_text(encoding="utf-8"))
            output = pipeline.evaluate_benchmark(bench_doc)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(output, indent=2, ensure_ascii=False))
        if args.command in ("bench", "batch-bench", "benchmark") and getattr(args, "strict", False):
            return 0 if output.get("passed") else 1
        return 0
    except (ContextPreparationError, PolicyVaultError, TrainingBatchError, OSError, ValueError) as exc:
        err = {"error": type(exc).__name__, "detail": str(exc)}
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
