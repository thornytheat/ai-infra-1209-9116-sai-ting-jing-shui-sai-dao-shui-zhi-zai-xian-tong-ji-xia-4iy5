"""End-to-end orchestration pipeline wiring all eight rowing_lane_rank subpackages."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from rowing_lane_rank.algae_maint_rerank import AlgaeMaintRerankService
from rowing_lane_rank.course_policy_vault import (
    CoursePolicyVaultService,
    PolicyInvalidationEvent,
    PolicySnapshot,
)
from rowing_lane_rank.course_wal_db import CourseWalDatabase
from rowing_lane_rank.coxswain_ctx_prep import (
    CoxswainContextPrepService,
    PreparedLaneCandidate,
)
from rowing_lane_rank.regatta_eval_suite import QueryEvalInput, RegattaEvalSuiteService
from rowing_lane_rank.regatta_safety_ranker import RegattaSafetyRankerService
from rowing_lane_rank.rowing_rank_ledger import RowingRankLedgerService
from rowing_lane_rank.scull_welford_norm import ScullWelfordNormService, WelfordStatsSnapshot
from rowing_lane_rank.shell_div_mixer import ShellDivMixerService
from rowing_lane_rank.training_batch_admission import (
    TrainingBatchAdmissionService,
    build_training_score_sheet,
    robust_baseline_to_welford_snapshot,
)
from rowing_lane_rank.training_batch_admission.scenario import run_fault_replay as _run_fault_replay


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class RegattaSchedulingPipeline:
    """Coordinates context prep, Welford norm, safety rank, shell mix, maintenance exclusion, and ledger."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = _default_repo_root()
        resolved_db = db_path or os.environ.get("ROWING_DB_PATH") or (root / "data" / "rowing_lane_rank.sqlite3")
        resolved_policy = policy_path or os.environ.get("ROWING_POLICY_PATH") or (root / "configs" / "regatta_course_policy.json")
        resolved_seed = seed_path or os.environ.get("ROWING_LANES_SEED_PATH") or (root / "configs" / "rowing_lanes_seed.json")

        self.repo_root = root
        self.db = CourseWalDatabase(resolved_db)
        self.ctx_prep = CoxswainContextPrepService()
        self.welford_norm = ScullWelfordNormService()
        self.safety_ranker = RegattaSafetyRankerService()
        self.shell_mixer = ShellDivMixerService()
        self.algae_rerank = AlgaeMaintRerankService()
        self.policy_vault = CoursePolicyVaultService(self.db)
        self.ledger = RowingRankLedgerService(self.db)
        self.eval_suite = RegattaEvalSuiteService()
        self.batch_admission = TrainingBatchAdmissionService(self.db)

        # Wire config_hash invalidation propagation across downstream subsystems
        self.policy_vault.register_listener(
            "regatta_safety_ranker",
            lambda evt: self.safety_ranker.invalidate_cache(evt.new_hash),
        )
        self.policy_vault.register_listener(
            "algae_maint_rerank",
            lambda evt: self.algae_rerank.invalidate_cache(evt.new_hash),
        )
        self.policy_vault.register_listener(
            "rowing_rank_ledger",
            lambda evt: self.ledger.on_policy_invalidated(evt.new_hash),
        )

        initial_policy = json.loads(Path(resolved_policy).read_text(encoding="utf-8"))
        active_snapshot = self.policy_vault.ensure_seeded(initial_policy)
        self.ledger.bind_active_config_hash(active_snapshot.config_hash)

        seed_doc = json.loads(Path(resolved_seed).read_text(encoding="utf-8"))
        baseline_samples = seed_doc.get("baseline_samples") or []
        self.baseline_stats: WelfordStatsSnapshot = self.welford_norm.fit(baseline_samples)

    def close(self) -> None:
        self.db.close()

    def active_policy(self) -> PolicySnapshot:
        return self.policy_vault.get_active_policy()

    def publish_policy(
        self,
        policy_payload: Mapping[str, Any],
        expected_version: int,
        published_by: str = "dispatcher",
        notes: str = "",
    ) -> dict[str, Any]:
        snap, evt = self.policy_vault.publish_policy(
            policy_payload=policy_payload,
            expected_version=expected_version,
            published_by=published_by,
            notes=notes,
        )
        return {
            "snapshot": asdict(snap),
            "invalidation_event": asdict(evt),
        }

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        published_by: str = "dispatcher",
        notes: str = "",
    ) -> dict[str, Any]:
        snap, evt = self.policy_vault.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            published_by=published_by,
            notes=notes,
        )
        return {
            "snapshot": asdict(snap),
            "invalidation_event": asdict(evt),
        }

    def prepare_context(self, query_payload: dict[str, Any]) -> dict[str, Any]:
        ctx = self.ctx_prep.prepare_context(query_payload)
        return asdict(ctx)

    def normalize_features(
        self,
        samples: Iterable[Mapping[str, Any]],
        refit: bool = False,
    ) -> dict[str, Any]:
        sample_list = list(samples)
        if refit:
            snap, norm_items = self.welford_norm.fit_transform(sample_list)
        else:
            snap = self.baseline_stats
            norm_items = self.welford_norm.transform_batch(sample_list, snapshot=snap)
        diag = self.welford_norm.build_diagnostic_report(norm_items, snapshot=snap)
        return {
            "snapshot": asdict(snap),
            "samples": [asdict(item) for item in norm_items],
            "diagnostics": asdict(diag),
        }

    def _run_single_prepared(
        self,
        query_payload: dict[str, Any],
        active_snap: PolicySnapshot,
        record_ledger: bool = True,
        baseline_snapshot: WelfordStatsSnapshot | None = None,
    ) -> dict[str, Any]:
        ctx = self.ctx_prep.prepare_context(query_payload)
        active_baseline = baseline_snapshot or self.baseline_stats
        norm_samples = self.welford_norm.transform_batch(
            ctx.candidates,
            snapshot=active_baseline,
        )
        pairs: list[tuple[PreparedLaneCandidate, Any]] = list(zip(ctx.candidates, norm_samples))
        safety_out = self.safety_ranker.rank_single(
            query_id=ctx.query_id,
            candidates_with_norm=pairs,
            policy=active_snap.policy,
            config_hash=active_snap.config_hash,
        )

        # Diversify over a broader buffer so post-exclusion target slots stay populated
        pool_target = max(ctx.target_slot_count, len(safety_out.ranked_candidates))
        div_out = self.shell_mixer.mix_schedule(
            query_id=ctx.query_id,
            ranked_candidates=safety_out.ranked_candidates,
            target_slot_count=pool_target,
            shell_quotas=active_snap.policy["shell_quotas"],
            max_consecutive_same_shell=int(active_snap.policy.get("max_consecutive_same_shell", 1)),
            sliding_window_size=int(active_snap.policy.get("sliding_window_size", 3)),
            diversity_penalty=float(active_snap.policy.get("diversity_penalty", 0.65)),
        )

        # Apply half-open maintenance exclusion on the full ranked pool, then trim & re-verify quotas
        maint_windows = active_snap.policy.get("maintenance_windows") or []
        pre_exclusion = self.algae_rerank.rerank_excluding_maintenance(
            query_id=ctx.query_id,
            diversified_items=div_out.items,
            raw_windows=maint_windows,
            config_hash=active_snap.config_hash,
        )
        final_div = self.shell_mixer.mix_schedule(
            query_id=ctx.query_id,
            ranked_candidates=[
                {
                    "candidate_id": item.candidate_id,
                    "lane_id": item.lane_id,
                    "sector": item.sector,
                    "shell_class": item.shell_class,
                    "crew_code": item.crew_code,
                    "slot_start_epoch": item.slot_start_epoch,
                    "slot_end_epoch": item.slot_end_epoch,
                    "slot_start_utc": item.slot_start_utc,
                    "slot_end_utc": item.slot_end_utc,
                    "selection_prob": item.base_selection_prob,
                    "relevance_label": item.relevance_label,
                }
                for item in pre_exclusion.scheduled_lanes
            ],
            target_slot_count=ctx.target_slot_count,
            shell_quotas=active_snap.policy["shell_quotas"],
            max_consecutive_same_shell=int(active_snap.policy.get("max_consecutive_same_shell", 1)),
            sliding_window_size=int(active_snap.policy.get("sliding_window_size", 3)),
            diversity_penalty=float(active_snap.policy.get("diversity_penalty", 0.65)),
        )

        # Final verification pass through algae_rerank ensures zero overlap in final slice
        final_maint = self.algae_rerank.rerank_excluding_maintenance(
            query_id=ctx.query_id,
            diversified_items=final_div.items,
            raw_windows=maint_windows,
            config_hash=active_snap.config_hash,
        )

        rel_map = {c.candidate_id: c.relevance_label for c in ctx.candidates}
        eval_metrics = self.eval_suite.evaluate_query(
            QueryEvalInput(
                query_id=ctx.query_id,
                scheduled_items=tuple(asdict(it) for it in final_maint.scheduled_lanes),
                relevance_map=rel_map,
                maintenance_windows=tuple(maint_windows),
            ),
            k=ctx.target_slot_count,
        )

        ledger_entry = None
        if record_ledger:
            ledger_payload = {
                "policy_version": active_snap.version_no,
                "scheduled_lane_ids": [it.lane_id for it in final_maint.scheduled_lanes],
                "scheduled_candidate_ids": [it.candidate_id for it in final_maint.scheduled_lanes],
                "scheduled_shells": [it.shell_class for it in final_maint.scheduled_lanes],
                "excluded_maintenance_ids": [ex.candidate_id for ex in pre_exclusion.excluded_lanes],
                "ood_rejected_ids": [ood.candidate_id for ood in safety_out.ood_rejected_candidates],
                "context_rejected_ids": [rej.candidate_id for rej in ctx.rejected],
                "quota_allocation": final_div.quota_plan.allocated_by_shell,
                "quota_conservation_verified": final_div.quota_plan.conservation_verified,
                "maint_violation_count": eval_metrics.maint_violation_count,
            }
            rec = self.ledger.record_schedule(
                query_id=ctx.query_id,
                config_hash=active_snap.config_hash,
                payload=ledger_payload,
                enforce_active_hash=True,
            )
            ledger_entry = {
                "seq_no": rec.seq_no,
                "entry_id": rec.entry_id,
                "entry_hash": rec.entry_hash,
                "prev_hash": rec.prev_hash,
                "config_hash": rec.config_hash,
            }

        return {
            "query_id": ctx.query_id,
            "policy_version": active_snap.version_no,
            "config_hash": active_snap.config_hash,
            "baseline_version": active_baseline.stats_version,
            "context_summary": {
                "accepted_count": ctx.accepted_count,
                "rejected_count": ctx.rejected_count,
                "rejected": [asdict(r) for r in ctx.rejected],
                "warnings": list(ctx.warnings),
            },
            "safety_summary": {
                "log_partition_z": safety_out.log_partition_z,
                "mean_free_energy": safety_out.mean_free_energy,
                "cache_hit": safety_out.cache_hit,
                "ood_rejected": [asdict(r) for r in safety_out.ood_rejected_candidates],
            },
            "diversity_summary": {
                "quota_plan": asdict(final_div.quota_plan),
                "max_consecutive_observed": final_div.max_consecutive_observed,
                "shell_ild": final_div.shell_ild,
                "diagnostics": list(final_div.diagnostics),
            },
            "maintenance_summary": {
                "excluded_count": len(pre_exclusion.excluded_lanes),
                "excluded_lanes": [asdict(ex) for ex in pre_exclusion.excluded_lanes],
                "invalid_windows": [asdict(inv) for inv in pre_exclusion.invalid_windows],
                "cache_hit": final_maint.cache_hit,
            },
            "scheduled_lanes": [asdict(it) for it in final_maint.scheduled_lanes],
            "eval_metrics": asdict(eval_metrics),
            "ledger_entry": ledger_entry,
        }

    def _resolve_baseline_snapshot(
        self,
        baseline_version: str | None,
    ) -> WelfordStatsSnapshot | None:
        if not baseline_version:
            return None
        return self.batch_admission.get_baseline_snapshot(baseline_version)

    def rank_query(
        self,
        query_payload: dict[str, Any],
        record_ledger: bool = True,
        baseline_version: str | None = None,
    ) -> dict[str, Any]:
        active_snap = self.policy_vault.get_active_policy()
        baseline_snapshot = self._resolve_baseline_snapshot(baseline_version)
        return self._run_single_prepared(
            query_payload=query_payload,
            active_snap=active_snap,
            record_ledger=record_ledger,
            baseline_snapshot=baseline_snapshot,
        )

    def rank_batch(
        self,
        queries_payload: Iterable[dict[str, Any]],
        record_ledger: bool = True,
        baseline_version: str | None = None,
    ) -> dict[str, Any]:
        active_snap = self.policy_vault.get_active_policy()
        baseline_snapshot = self._resolve_baseline_snapshot(baseline_version)
        results = [
            self._run_single_prepared(
                query_payload=q,
                active_snap=active_snap,
                record_ledger=record_ledger,
                baseline_snapshot=baseline_snapshot,
            )
            for q in queries_payload
        ]
        return {
            "policy_version": active_snap.version_no,
            "config_hash": active_snap.config_hash,
            "baseline_version": baseline_snapshot.stats_version if baseline_snapshot else None,
            "query_count": len(results),
            "results": results,
        }

    def admit_training_batch(self, batch_payload: Mapping[str, Any]) -> dict[str, Any]:
        """Admit a training batch and return the roster, deterministic baseline version and score sheet.

        Submission is idempotent in the shared WAL database: identical content reruns return
        the same ``baseline_version`` / admission roster / score sheet and observation dedup
        rows are never double counted.  When the batch document embeds ``queries``, each is
        scored both as a deterministic safety score sheet against the new robust baseline
        and through the full scheduling pipeline (diversification + maintenance exclusion,
        ledger writes disabled for the batch scoring path).
        """
        active_snap = self.policy_vault.get_active_policy()
        outcome = self.batch_admission.admit_batch(batch_payload)
        report = outcome.report

        score_sheet = None
        schedule_results = None
        embedded_queries = batch_payload.get("queries") if isinstance(batch_payload, Mapping) else None
        if isinstance(embedded_queries, list) and embedded_queries:
            score_sheet_doc = build_training_score_sheet(
                report,
                embedded_queries,
                policy=active_snap.policy,
                config_hash=active_snap.config_hash,
                policy_version=active_snap.version_no,
            )
            self.batch_admission.store_score_sheet(report.batch_id, score_sheet_doc)
            score_sheet = score_sheet_doc.to_dict()

            baseline_snapshot = robust_baseline_to_welford_snapshot(report.baseline)
            schedule_results = [
                self._strip_runtime_telemetry(
                    self._run_single_prepared(
                        query_payload=q,
                        active_snap=active_snap,
                        record_ledger=False,
                        baseline_snapshot=baseline_snapshot,
                    )
                )
                for q in embedded_queries
                if isinstance(q, Mapping)
            ]

        return {
            "batch_id": report.batch_id,
            "baseline_version": report.baseline_version,
            "baseline_fingerprint": report.baseline_fingerprint,
            "method": report.method,
            "admission": report.to_dict(),
            "receipt": asdict(outcome.receipt),
            "score_sheet": score_sheet,
            "schedule_results": schedule_results,
            "policy_version": active_snap.version_no,
            "config_hash": active_snap.config_hash,
        }

    @staticmethod
    def _strip_runtime_telemetry(output: dict[str, Any]) -> dict[str, Any]:
        """Remove per-call cache-hit counters so rerun score sheets are byte-stable."""
        cleaned = dict(output)
        safety = dict(cleaned.get("safety_summary") or {})
        safety.pop("cache_hit", None)
        cleaned["safety_summary"] = safety
        maintenance = dict(cleaned.get("maintenance_summary") or {})
        maintenance.pop("cache_hit", None)
        cleaned["maintenance_summary"] = maintenance
        return cleaned

    def run_fault_replay(self) -> dict[str, Any]:
        """Run the built-in rain-scenario adversarial invariant suite."""
        return _run_fault_replay(pipeline=self)

    def verify_ledger(self) -> dict[str, Any]:
        return asdict(self.ledger.verify_chain())

    def export_ledger(self, export_path: str | Path) -> dict[str, Any]:
        return asdict(self.ledger.export_ledger_atomic(export_path))

    def evaluate_benchmark(self, benchmark_payload: dict[str, Any]) -> dict[str, Any]:
        active_snap = self.policy_vault.get_active_policy()
        maint_windows = tuple(
            benchmark_payload.get("maintenance_windows")
            or active_snap.policy.get("maintenance_windows")
            or []
        )
        k = int(benchmark_payload.get("k", active_snap.policy.get("target_slot_count", 6)))
        eval_inputs: list[QueryEvalInput] = []
        for q in benchmark_payload.get("queries") or []:
            ranked = self.rank_query(q, record_ledger=False)
            rel_map = {
                str(c["candidate_id"]): int(c.get("relevance_label", 0))
                for c in q.get("candidates") or []
                if isinstance(c, Mapping) and c.get("candidate_id")
            }
            eval_inputs.append(
                QueryEvalInput(
                    query_id=ranked["query_id"],
                    scheduled_items=tuple(ranked["scheduled_lanes"]),
                    relevance_map=rel_map,
                    maintenance_windows=maint_windows,
                )
            )
        summary = self.eval_suite.evaluate_suite(eval_inputs, k=k)
        return asdict(summary)

    def run_demo(self) -> dict[str, Any]:
        queries_path = self.repo_root / "sample_data" / "regatta_lane_queries.json"
        doc = json.loads(queries_path.read_text(encoding="utf-8"))
        batch_out = self.rank_batch(doc.get("queries") or [], record_ledger=True)
        chain = self.verify_ledger()
        return {
            "mode": "demo",
            "storage": asdict(self.db.status),
            "batch": batch_out,
            "ledger_verification": chain,
        }

    def run_degraded_demo(self) -> dict[str, Any]:
        dirty_path = self.repo_root / "sample_data" / "algae_dirty_windows.json"
        doc = json.loads(dirty_path.read_text(encoding="utf-8"))
        queries = doc.get("queries") or []
        results = [self.rank_query(q, record_ledger=True) for q in queries]
        offset_norm = self.normalize_features(doc.get("offset_stress_samples") or [], refit=True)
        const_norm = self.normalize_features(doc.get("constant_feature_samples") or [], refit=True)
        return {
            "mode": "degraded",
            "storage": asdict(self.db.status),
            "query_results": results,
            "offset_stress_diagnostics": offset_norm["diagnostics"],
            "constant_feature_diagnostics": const_norm["diagnostics"],
            "ledger_verification": self.verify_ledger(),
        }

    def health_snapshot(self) -> dict[str, Any]:
        active = self.active_policy()
        chain = self.verify_ledger()
        return {
            "status": "ok",
            "service": "rowing-lane-rank",
            "active_version": active.version_no,
            "config_hash": active.config_hash,
            "storage": asdict(self.db.status),
            "ledger_entries": chain["checked_entries"],
            "ledger_valid": chain["valid"],
        }
