"""SHA-256 hash-chained lane ranking audit ledger with tamper detection and atomic export."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from rowing_lane_rank.course_wal_db import (
    CourseWalDatabase,
    canonical_json,
    utc_now_iso,
)
from rowing_lane_rank.rowing_rank_ledger.contracts import (
    ChainVerificationResult,
    GENESIS_PREV_HASH,
    LedgerError,
    LedgerExportReceipt,
    LedgerRecord,
    REASON_CHAIN_OK,
    REASON_CHAIN_TAMPERED,
    REASON_EXPORT_FAILED,
    REASON_STALE_POLICY_BINDING,
)


def compute_payload_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_entry_hash(
    seq_no: int,
    entry_id: str,
    prev_hash: str,
    config_hash: str,
    query_id: str,
    created_at_utc: str,
    payload_digest: str,
) -> str:
    envelope = {
        "seq_no": seq_no,
        "entry_id": entry_id,
        "prev_hash": prev_hash,
        "config_hash": config_hash,
        "query_id": query_id,
        "created_at_utc": created_at_utc,
        "payload_digest": payload_digest,
    }
    return hashlib.sha256(canonical_json(envelope).encode("utf-8")).hexdigest()


class RowingRankLedgerService:
    """Append-only SHA-256 hash-chained ledger bound to active policy config_hash."""

    def __init__(self, db: CourseWalDatabase) -> None:
        self.db = db
        self.active_config_hash: str | None = None
        self.invalidation_count: int = 0
        self._verification_cache: dict[str, ChainVerificationResult] = {}

    def on_policy_invalidated(self, new_config_hash: str) -> None:
        """Invalidate cached verification state and bind ledger to the new active config_hash."""
        self.active_config_hash = new_config_hash
        self._verification_cache.clear()
        self.invalidation_count += 1

    def bind_active_config_hash(self, config_hash: str) -> None:
        if self.active_config_hash != config_hash:
            self.active_config_hash = config_hash
            self._verification_cache.clear()

    def record_schedule(
        self,
        query_id: str,
        config_hash: str,
        payload: Mapping[str, Any],
        enforce_active_hash: bool = False,
    ) -> LedgerRecord:
        """Append a ranked schedule record linked to the previous SHA-256 entry_hash."""
        if not query_id.strip():
            raise LedgerError("EMPTY_QUERY_ID", "query_id must be non-empty")
        if enforce_active_hash and self.active_config_hash and config_hash != self.active_config_hash:
            raise LedgerError(
                REASON_STALE_POLICY_BINDING,
                f"Cannot append with stale config_hash={config_hash}; active={self.active_config_hash}",
            )

        payload_dict = dict(payload)
        payload_json = canonical_json(payload_dict)
        payload_digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        created_at = utc_now_iso()

        with self.db.immediate_transaction() as conn:
            tail = conn.execute(
                """
                SELECT seq_no, entry_hash
                FROM lane_rank_ledger
                ORDER BY seq_no DESC
                LIMIT 1
                """
            ).fetchone()
            if tail is None:
                seq_no = 1
                prev_hash = GENESIS_PREV_HASH
            else:
                seq_no = int(tail["seq_no"]) + 1
                prev_hash = str(tail["entry_hash"])

            entry_id = f"LEDGER-{seq_no:06d}-{payload_digest[:8]}"
            entry_hash = compute_entry_hash(
                seq_no=seq_no,
                entry_id=entry_id,
                prev_hash=prev_hash,
                config_hash=config_hash,
                query_id=query_id,
                created_at_utc=created_at,
                payload_digest=payload_digest,
            )
            conn.execute(
                """
                INSERT INTO lane_rank_ledger
                (seq_no, entry_id, prev_hash, entry_hash, config_hash, query_id,
                 created_at_utc, payload_digest, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq_no,
                    entry_id,
                    prev_hash,
                    entry_hash,
                    config_hash,
                    query_id,
                    created_at,
                    payload_digest,
                    payload_json,
                ),
            )

        self._verification_cache.clear()
        return LedgerRecord(
            seq_no=seq_no,
            entry_id=entry_id,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            config_hash=config_hash,
            query_id=query_id,
            created_at_utc=created_at,
            payload_digest=payload_digest,
            payload=payload_dict,
        )

    def list_records(self) -> tuple[LedgerRecord, ...]:
        with self.db.read_session() as conn:
            rows = conn.execute(
                """
                SELECT seq_no, entry_id, prev_hash, entry_hash, config_hash,
                       query_id, created_at_utc, payload_digest, payload_json
                FROM lane_rank_ledger
                ORDER BY seq_no ASC
                """
            ).fetchall()
            return tuple(
                LedgerRecord(
                    seq_no=int(r["seq_no"]),
                    entry_id=str(r["entry_id"]),
                    prev_hash=str(r["prev_hash"]),
                    entry_hash=str(r["entry_hash"]),
                    config_hash=str(r["config_hash"]),
                    query_id=str(r["query_id"]),
                    created_at_utc=str(r["created_at_utc"]),
                    payload_digest=str(r["payload_digest"]),
                    payload=json.loads(str(r["payload_json"])),
                )
                for r in rows
            )

    def _verify_records_sequence(self, records: tuple[LedgerRecord, ...]) -> ChainVerificationResult:
        if not records:
            return ChainVerificationResult(
                valid=True,
                checked_entries=0,
                head_hash=GENESIS_PREV_HASH,
                broken_seq=None,
                reason_code=REASON_CHAIN_OK,
                detail="Ledger is empty",
            )

        expected_prev = GENESIS_PREV_HASH
        expected_seq = 1
        head_hash = GENESIS_PREV_HASH

        for rec in records:
            if rec.seq_no != expected_seq:
                return ChainVerificationResult(
                    valid=False,
                    checked_entries=expected_seq - 1,
                    head_hash=head_hash,
                    broken_seq=rec.seq_no,
                    reason_code=REASON_CHAIN_TAMPERED,
                    detail=f"Sequence gap or reorder at seq_no={rec.seq_no}, expected {expected_seq}",
                )
            if rec.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    checked_entries=rec.seq_no - 1,
                    head_hash=head_hash,
                    broken_seq=rec.seq_no,
                    reason_code=REASON_CHAIN_TAMPERED,
                    detail=f"prev_hash mismatch at seq_no={rec.seq_no}",
                )
            recomputed_payload_digest = compute_payload_digest(rec.payload)
            if recomputed_payload_digest != rec.payload_digest:
                return ChainVerificationResult(
                    valid=False,
                    checked_entries=rec.seq_no - 1,
                    head_hash=head_hash,
                    broken_seq=rec.seq_no,
                    reason_code=REASON_CHAIN_TAMPERED,
                    detail=f"payload_digest mismatch at seq_no={rec.seq_no}",
                )
            recomputed_entry_hash = compute_entry_hash(
                seq_no=rec.seq_no,
                entry_id=rec.entry_id,
                prev_hash=rec.prev_hash,
                config_hash=rec.config_hash,
                query_id=rec.query_id,
                created_at_utc=rec.created_at_utc,
                payload_digest=rec.payload_digest,
            )
            if recomputed_entry_hash != rec.entry_hash:
                return ChainVerificationResult(
                    valid=False,
                    checked_entries=rec.seq_no - 1,
                    head_hash=head_hash,
                    broken_seq=rec.seq_no,
                    reason_code=REASON_CHAIN_TAMPERED,
                    detail=f"entry_hash mismatch at seq_no={rec.seq_no}",
                )
            expected_prev = rec.entry_hash
            head_hash = rec.entry_hash
            expected_seq += 1

        return ChainVerificationResult(
            valid=True,
            checked_entries=len(records),
            head_hash=head_hash,
            broken_seq=None,
            reason_code=REASON_CHAIN_OK,
            detail=f"Verified {len(records)} chained ledger entries",
        )

    def verify_chain(self) -> ChainVerificationResult:
        """Verify SHA-256 hash chain linkage and payload integrity across all stored records."""
        records = self.list_records()
        result = self._verify_records_sequence(records)
        if self.active_config_hash and result.valid:
            self._verification_cache[self.active_config_hash] = result
        return result

    def verify_exported_file(self, json_path: str | Path) -> ChainVerificationResult:
        """Verify SHA-256 hash chain integrity of an exported JSON ledger snapshot."""
        raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
        entries = raw.get("entries") or []
        records = tuple(
            LedgerRecord(
                seq_no=int(item["seq_no"]),
                entry_id=str(item["entry_id"]),
                prev_hash=str(item["prev_hash"]),
                entry_hash=str(item["entry_hash"]),
                config_hash=str(item["config_hash"]),
                query_id=str(item["query_id"]),
                created_at_utc=str(item["created_at_utc"]),
                payload_digest=str(item["payload_digest"]),
                payload=dict(item["payload"]),
            )
            for item in entries
        )
        return self._verify_records_sequence(records)

    def export_ledger_atomic(self, export_path: str | Path) -> LedgerExportReceipt:
        """Atomically export the ledger JSON via temp file + fsync + os.replace."""
        target = Path(export_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        records = self.list_records()
        chain_check = self._verify_records_sequence(records)
        exported_at = utc_now_iso()
        active_hash = self.active_config_hash or (records[-1].config_hash if records else "")
        document = {
            "schema": "rowing_lane_rank.ledger.v1",
            "exported_at_utc": exported_at,
            "active_config_hash": active_hash,
            "chain_verification": {
                "valid": chain_check.valid,
                "checked_entries": chain_check.checked_entries,
                "head_hash": chain_check.head_hash,
                "reason_code": chain_check.reason_code,
            },
            "storage": {
                "requested_path": self.db.status.requested_path,
                "effective_path": self.db.status.effective_path,
                "fallback_active": self.db.status.fallback_active,
            },
            "entries": [
                {
                    "seq_no": rec.seq_no,
                    "entry_id": rec.entry_id,
                    "prev_hash": rec.prev_hash,
                    "entry_hash": rec.entry_hash,
                    "config_hash": rec.config_hash,
                    "query_id": rec.query_id,
                    "created_at_utc": rec.created_at_utc,
                    "payload_digest": rec.payload_digest,
                    "payload": rec.payload,
                }
                for rec in records
            ],
        }
        serialized = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        encoded = serialized.encode("utf-8")

        tmp_path: str | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(
                prefix=".ledger_export_",
                suffix=".tmp",
                dir=str(target.parent),
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        except OSError as exc:
            raise LedgerError(REASON_EXPORT_FAILED, f"Atomic export failed for {target}: {exc}") from exc
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return LedgerExportReceipt(
            export_path=str(target),
            entry_count=len(records),
            head_hash=chain_check.head_hash,
            active_config_hash=active_hash,
            exported_at_utc=exported_at,
            bytes_written=len(encoded),
            chain_valid=chain_check.valid,
        )
