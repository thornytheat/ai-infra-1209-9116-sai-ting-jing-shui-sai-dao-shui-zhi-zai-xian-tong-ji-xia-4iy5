"""Unit tests for course_policy_vault optimistic lock and config_hash broadcast."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from rowing_lane_rank.algae_maint_rerank import AlgaeMaintRerankService
from rowing_lane_rank.course_policy_vault import (
    CoursePolicyVaultService,
    PolicyValidationError,
    StalePolicyVersionError,
    UnknownPolicyVersionError,
)
from rowing_lane_rank.course_wal_db import CourseWalDatabase
from rowing_lane_rank.regatta_safety_ranker import RegattaSafetyRankerService
from rowing_lane_rank.rowing_rank_ledger import RowingRankLedgerService


class TestCoursePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "vault_test.sqlite3"
        self.db = CourseWalDatabase(self.db_path)
        self.vault = CoursePolicyVaultService(self.db)
        self.base_policy = {
            "policy_name": "eastlake-v1",
            "temperature": 1.25,
            "ood_energy_threshold": -0.35,
            "ood_z_norm_limit": 4.2,
            "target_slot_count": 6,
            "max_consecutive_same_shell": 1,
            "sliding_window_size": 3,
            "shell_quotas": {"1x": 0.30, "2x": 0.25, "4-": 0.25, "8+": 0.20},
            "maintenance_windows": [],
        }
        self.v1 = self.vault.ensure_seeded(self.base_policy)

    def tearDown(self) -> None:
        self.db.close()
        self.tmpdir.cleanup()

    def test_stale_expected_version_rejected(self) -> None:
        updated_v2 = dict(self.base_policy, temperature=1.50)
        snap_v2, _ = self.vault.publish_policy(updated_v2, expected_version=1, notes="bump temp")
        self.assertEqual(snap_v2.version_no, 2)

        # Simulate a second stale connection holding expected_version=1
        second_db = self.db.reopen_clone()
        try:
            second_vault = CoursePolicyVaultService(second_db)
            stale_payload = dict(self.base_policy, temperature=2.10)
            with self.assertRaises(StalePolicyVersionError) as exc_info:
                second_vault.publish_policy(stale_payload, expected_version=1)
            self.assertEqual(exc_info.exception.expected_version, 1)
            self.assertEqual(exc_info.exception.actual_version, 2)
        finally:
            second_db.close()

        # Active policy must still be v2 untouched
        self.assertEqual(self.vault.get_active_policy().version_no, 2)
        self.assertAlmostEqual(self.vault.get_active_policy().policy["temperature"], 1.50)

    def test_policy_rotation_invalidates_downstream_caches(self) -> None:
        ranker = RegattaSafetyRankerService()
        reranker = AlgaeMaintRerankService()
        ledger = RowingRankLedgerService(self.db)
        ledger.bind_active_config_hash(self.v1.config_hash)

        self.vault.register_listener("regatta_safety_ranker", lambda evt: ranker.invalidate_cache(evt.new_hash))
        self.vault.register_listener("algae_maint_rerank", lambda evt: reranker.invalidate_cache(evt.new_hash))
        self.vault.register_listener("rowing_rank_ledger", lambda evt: ledger.on_policy_invalidated(evt.new_hash))

        # Populate caches under v1 config_hash
        ranker._resolve_config(self.v1.policy, self.v1.config_hash)
        reranker.compile_windows([], self.v1.config_hash)
        self.assertIn(self.v1.config_hash, ranker._profile_cache)
        self.assertIn(self.v1.config_hash, reranker._window_cache)

        # Publish v2 and verify broadcast clears stale cache entries
        v2_policy = dict(self.base_policy, temperature=1.80)
        snap_v2, evt = self.vault.publish_policy(v2_policy, expected_version=1)
        self.assertNotEqual(evt.old_hash, evt.new_hash)
        self.assertEqual(
            set(evt.notified_targets),
            {"algae_maint_rerank", "regatta_safety_ranker", "rowing_rank_ledger"},
        )
        self.assertNotIn(self.v1.config_hash, ranker._profile_cache)
        self.assertNotIn(self.v1.config_hash, reranker._window_cache)
        self.assertEqual(ledger.active_config_hash, snap_v2.config_hash)
        self.assertEqual(ledger.invalidation_count, 1)

    def test_rollback_restores_prior_semantics_with_monotonic_version(self) -> None:
        v2_policy = dict(self.base_policy, target_slot_count=4, temperature=1.9)
        self.vault.publish_policy(v2_policy, expected_version=1)

        snap_v3, evt = self.vault.rollback_policy(target_version=1, expected_version=2)
        self.assertEqual(snap_v3.version_no, 3)
        self.assertEqual(snap_v3.policy["target_slot_count"], 6)
        self.assertAlmostEqual(snap_v3.policy["temperature"], 1.25)
        self.assertEqual(evt.from_version, 2)
        self.assertEqual(evt.to_version, 3)

    def test_rollback_with_stale_expected_version_fails(self) -> None:
        self.vault.publish_policy(dict(self.base_policy, temperature=1.6), expected_version=1)
        with self.assertRaises(StalePolicyVersionError):
            self.vault.rollback_policy(target_version=1, expected_version=1)

    def test_invalid_policy_quotas_and_temperature_rejected(self) -> None:
        bad_temp = dict(self.base_policy, temperature=-0.5)
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad_temp, expected_version=1)

        zero_quotas = dict(self.base_policy, shell_quotas={"1x": 0.0, "2x": 0.0, "4-": 0.0, "8+": 0.0})
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(zero_quotas, expected_version=1)

    def test_unknown_version_lookup_and_event_audit_log(self) -> None:
        with self.assertRaises(UnknownPolicyVersionError):
            self.vault.get_policy_version(999)
        self.vault.publish_policy(dict(self.base_policy, temperature=1.4), expected_version=1)
        events = self.vault.list_invalidation_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].to_version, 2)
        self.assertEqual(len(self.vault.list_versions()), 2)


if __name__ == "__main__":
    unittest.main()
