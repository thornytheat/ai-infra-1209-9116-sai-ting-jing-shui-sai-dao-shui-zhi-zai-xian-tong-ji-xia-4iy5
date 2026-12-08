"""Optimistic-lock SQLite WAL policy vault with config_hash invalidation broadcast."""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Callable, Mapping

from rowing_lane_rank.course_policy_vault.contracts import (
    PolicyInvalidationEvent,
    PolicySnapshot,
    PolicyValidationError,
    StalePolicyVersionError,
    UnknownPolicyVersionError,
)
from rowing_lane_rank.course_wal_db import (
    CourseWalDatabase,
    compute_config_hash,
    utc_now_iso,
)


InvalidationListener = Callable[[PolicyInvalidationEvent], Any]


class CoursePolicyVaultService:
    """Manages versioned course policies with BEGIN IMMEDIATE optimistic concurrency."""

    REQUIRED_SHELLS: tuple[str, ...] = ("1x", "2x", "4-", "8+")

    def __init__(self, db: CourseWalDatabase) -> None:
        self.db = db
        self._listeners: dict[str, InvalidationListener] = {}

    def register_listener(self, target_name: str, callback: InvalidationListener) -> None:
        """Register a downstream module callback for config_hash invalidation broadcasts."""
        if not target_name.strip():
            raise ValueError("target_name must be non-empty")
        self._listeners[target_name] = callback

    def unregister_listener(self, target_name: str) -> None:
        self._listeners.pop(target_name, None)

    def _validate_and_normalize_policy(self, raw_policy: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(raw_policy, Mapping):
            raise PolicyValidationError("Policy payload must be a JSON object")

        normalized = copy.deepcopy(dict(raw_policy))
        policy_name = str(normalized.get("policy_name") or "regatta-course-policy").strip()
        if not policy_name:
            raise PolicyValidationError("policy_name must be non-empty")
        normalized["policy_name"] = policy_name

        temperature = float(normalized.get("temperature", 1.25))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise PolicyValidationError(f"temperature must be finite > 0, got {temperature!r}")
        normalized["temperature"] = temperature

        ood_energy = float(normalized.get("ood_energy_threshold", -0.35))
        if not math.isfinite(ood_energy):
            raise PolicyValidationError("ood_energy_threshold must be finite")
        normalized["ood_energy_threshold"] = ood_energy

        ood_z = float(normalized.get("ood_z_norm_limit", 4.2))
        if not math.isfinite(ood_z) or ood_z <= 0.0:
            raise PolicyValidationError("ood_z_norm_limit must be finite > 0")
        normalized["ood_z_norm_limit"] = ood_z

        target_slots = int(normalized.get("target_slot_count", 6))
        if target_slots <= 0:
            raise PolicyValidationError("target_slot_count must be positive")
        normalized["target_slot_count"] = target_slots

        max_streak = int(normalized.get("max_consecutive_same_shell", 1))
        if max_streak < 1:
            raise PolicyValidationError("max_consecutive_same_shell must be >= 1")
        normalized["max_consecutive_same_shell"] = max_streak

        win_size = int(normalized.get("sliding_window_size", 3))
        if win_size < 1:
            raise PolicyValidationError("sliding_window_size must be >= 1")
        normalized["sliding_window_size"] = win_size

        quotas = normalized.get("shell_quotas")
        if not isinstance(quotas, Mapping):
            raise PolicyValidationError("shell_quotas mapping is required")
        cleaned_quotas: dict[str, float] = {}
        total_ratio = 0.0
        for shell in self.REQUIRED_SHELLS:
            val = float(quotas.get(shell, 0.0))
            if not math.isfinite(val) or val < 0.0:
                raise PolicyValidationError(f"Invalid quota ratio for {shell}: {val!r}")
            cleaned_quotas[shell] = val
            total_ratio += val
        if total_ratio <= 0.0:
            raise PolicyValidationError("Sum of shell_quotas must be positive")
        normalized["shell_quotas"] = cleaned_quotas

        maint_windows = normalized.get("maintenance_windows", [])
        if not isinstance(maint_windows, list):
            raise PolicyValidationError("maintenance_windows must be a list")
        normalized["maintenance_windows"] = maint_windows

        # Strip transient version_no field before hashing so identical semantic specs hash cleanly,
        # while keeping version_no independent in snapshot metadata.
        normalized.pop("version_no", None)
        return normalized

    def compute_policy_hash(self, normalized_policy: Mapping[str, Any], version_no: int) -> str:
        """Compute deterministic SHA-256 config_hash binding semantic policy and version."""
        hash_payload = {
            "version_no": version_no,
            "policy": dict(normalized_policy),
        }
        return compute_config_hash(hash_payload)

    def ensure_seeded(
        self,
        initial_policy: Mapping[str, Any],
        published_by: str = "system-bootstrap",
    ) -> PolicySnapshot:
        """Seed version 1 inside BEGIN IMMEDIATE if the vault has no active policy yet."""
        normalized = self._validate_and_normalize_policy(initial_policy)
        now_iso = utc_now_iso()
        with self.db.immediate_transaction() as conn:
            active_row = conn.execute(
                "SELECT active_version, config_hash FROM regatta_policy_active WHERE singleton_id = 1"
            ).fetchone()
            if active_row is not None:
                return self._load_version_row(conn, int(active_row["active_version"]))

            version_no = 1
            cfg_hash = self.compute_policy_hash(normalized, version_no)
            conn.execute(
                """
                INSERT INTO regatta_policy_snapshots
                (version_no, policy_name, config_hash, policy_json, published_by, published_at_utc, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_no,
                    normalized["policy_name"],
                    cfg_hash,
                    json.dumps(normalized, sort_keys=True, ensure_ascii=False),
                    published_by,
                    now_iso,
                    "initial seed",
                ),
            )
            conn.execute(
                """
                INSERT INTO regatta_policy_active
                (singleton_id, active_version, config_hash, updated_at_utc)
                VALUES (1, ?, ?, ?)
                """,
                (version_no, cfg_hash, now_iso),
            )
            return PolicySnapshot(
                version_no=version_no,
                policy_name=normalized["policy_name"],
                config_hash=cfg_hash,
                policy=normalized,
                published_by=published_by,
                published_at_utc=now_iso,
                notes="initial seed",
            )

    def _load_version_row(self, conn: Any, version_no: int) -> PolicySnapshot:
        row = conn.execute(
            """
            SELECT version_no, policy_name, config_hash, policy_json,
                   published_by, published_at_utc, notes
            FROM regatta_policy_snapshots
            WHERE version_no = ?
            """,
            (version_no,),
        ).fetchone()
        if row is None:
            raise UnknownPolicyVersionError(version_no)
        return PolicySnapshot(
            version_no=int(row["version_no"]),
            policy_name=str(row["policy_name"]),
            config_hash=str(row["config_hash"]),
            policy=json.loads(str(row["policy_json"])),
            published_by=str(row["published_by"]),
            published_at_utc=str(row["published_at_utc"]),
            notes=str(row["notes"]),
        )

    def get_active_policy(self) -> PolicySnapshot:
        """Fetch currently active course policy snapshot."""
        with self.db.read_session() as conn:
            active = conn.execute(
                "SELECT active_version FROM regatta_policy_active WHERE singleton_id = 1"
            ).fetchone()
            if active is None:
                raise PolicyValidationError("Policy vault has not been seeded yet")
            return self._load_version_row(conn, int(active["active_version"]))

    def get_policy_version(self, version_no: int) -> PolicySnapshot:
        with self.db.read_session() as conn:
            return self._load_version_row(conn, version_no)

    def list_versions(self) -> tuple[PolicySnapshot, ...]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                """
                SELECT version_no, policy_name, config_hash, policy_json,
                       published_by, published_at_utc, notes
                FROM regatta_policy_snapshots
                ORDER BY version_no ASC
                """
            ).fetchall()
            return tuple(
                PolicySnapshot(
                    version_no=int(r["version_no"]),
                    policy_name=str(r["policy_name"]),
                    config_hash=str(r["config_hash"]),
                    policy=json.loads(str(r["policy_json"])),
                    published_by=str(r["published_by"]),
                    published_at_utc=str(r["published_at_utc"]),
                    notes=str(r["notes"]),
                )
                for r in rows
            )

    def _broadcast_invalidation(self, event: PolicyInvalidationEvent) -> None:
        for callback in self._listeners.values():
            callback(event)

    def publish_policy(
        self,
        policy_payload: Mapping[str, Any],
        expected_version: int,
        published_by: str = "dispatcher",
        notes: str = "",
    ) -> tuple[PolicySnapshot, PolicyInvalidationEvent]:
        """Atomically publish a new policy version if expected_version matches active_version."""
        normalized = self._validate_and_normalize_policy(policy_payload)
        now_iso = utc_now_iso()
        target_names = tuple(sorted(self._listeners.keys()))

        with self.db.immediate_transaction() as conn:
            active_row = conn.execute(
                "SELECT active_version, config_hash FROM regatta_policy_active WHERE singleton_id = 1"
            ).fetchone()
            if active_row is None:
                raise PolicyValidationError("Policy vault has not been seeded yet")

            current_version = int(active_row["active_version"])
            old_hash = str(active_row["config_hash"])
            if current_version != int(expected_version):
                raise StalePolicyVersionError(
                    expected_version=int(expected_version),
                    actual_version=current_version,
                )

            max_row = conn.execute(
                "SELECT COALESCE(MAX(version_no), 0) AS max_v FROM regatta_policy_snapshots"
            ).fetchone()
            next_version = int(max_row["max_v"]) + 1
            new_hash = self.compute_policy_hash(normalized, next_version)

            conn.execute(
                """
                INSERT INTO regatta_policy_snapshots
                (version_no, policy_name, config_hash, policy_json, published_by, published_at_utc, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_version,
                    normalized["policy_name"],
                    new_hash,
                    json.dumps(normalized, sort_keys=True, ensure_ascii=False),
                    published_by,
                    now_iso,
                    notes,
                ),
            )
            conn.execute(
                """
                UPDATE regatta_policy_active
                SET active_version = ?, config_hash = ?, updated_at_utc = ?
                WHERE singleton_id = 1
                """,
                (next_version, new_hash, now_iso),
            )
            conn.execute(
                """
                INSERT INTO policy_invalidation_events
                (from_version, to_version, old_hash, new_hash, targets_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    current_version,
                    next_version,
                    old_hash,
                    new_hash,
                    json.dumps(list(target_names), ensure_ascii=False),
                    now_iso,
                ),
            )

            snapshot = PolicySnapshot(
                version_no=next_version,
                policy_name=normalized["policy_name"],
                config_hash=new_hash,
                policy=normalized,
                published_by=published_by,
                published_at_utc=now_iso,
                notes=notes,
            )
            event = PolicyInvalidationEvent(
                from_version=current_version,
                to_version=next_version,
                old_hash=old_hash,
                new_hash=new_hash,
                notified_targets=target_names,
                created_at_utc=now_iso,
            )

        self._broadcast_invalidation(event)
        return snapshot, event

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        published_by: str = "dispatcher",
        notes: str = "",
    ) -> tuple[PolicySnapshot, PolicyInvalidationEvent]:
        """Roll back active policy to target_version under BEGIN IMMEDIATE optimistic lock."""
        with self.db.read_session() as conn:
            target_snapshot = self._load_version_row(conn, int(target_version))
        rollback_note = notes or f"rollback to version {target_version}"
        return self.publish_policy(
            policy_payload=target_snapshot.policy,
            expected_version=expected_version,
            published_by=published_by,
            notes=rollback_note,
        )

    def list_invalidation_events(self) -> tuple[PolicyInvalidationEvent, ...]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                """
                SELECT from_version, to_version, old_hash, new_hash, targets_json, created_at_utc
                FROM policy_invalidation_events
                ORDER BY event_id ASC
                """
            ).fetchall()
            return tuple(
                PolicyInvalidationEvent(
                    from_version=int(r["from_version"]),
                    to_version=int(r["to_version"]),
                    old_hash=str(r["old_hash"]),
                    new_hash=str(r["new_hash"]),
                    notified_targets=tuple(json.loads(str(r["targets_json"]))),
                    created_at_utc=str(r["created_at_utc"]),
                )
                for r in rows
            )
