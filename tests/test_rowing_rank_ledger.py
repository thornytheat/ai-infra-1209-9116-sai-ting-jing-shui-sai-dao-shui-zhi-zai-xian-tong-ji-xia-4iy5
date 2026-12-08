"""Unit tests for rowing_rank_ledger SHA-256 hash chain and atomic export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rowing_lane_rank.course_wal_db import CourseWalDatabase
from rowing_lane_rank.rowing_rank_ledger import (
    GENESIS_PREV_HASH,
    LedgerError,
    REASON_CHAIN_OK,
    REASON_CHAIN_TAMPERED,
    REASON_STALE_POLICY_BINDING,
    RowingRankLedgerService,
)


class TestRowingRankLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "ledger_test.sqlite3"
        self.db = CourseWalDatabase(self.db_path)
        self.ledger = RowingRankLedgerService(self.db)
        self.ledger.bind_active_config_hash("cfg-hash-001")

    def tearDown(self) -> None:
        self.db.close()
        self.tmpdir.cleanup()

    def test_hash_chain_linkage_and_verification(self) -> None:
        rec1 = self.ledger.record_schedule("Q-1", "cfg-hash-001", {"lanes": ["LANE-01"]})
        rec2 = self.ledger.record_schedule("Q-2", "cfg-hash-001", {"lanes": ["LANE-02"]})
        rec3 = self.ledger.record_schedule("Q-3", "cfg-hash-001", {"lanes": ["LANE-03"]})

        self.assertEqual(rec1.prev_hash, GENESIS_PREV_HASH)
        self.assertEqual(rec2.prev_hash, rec1.entry_hash)
        self.assertEqual(rec3.prev_hash, rec2.entry_hash)

        check = self.ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.checked_entries, 3)
        self.assertEqual(check.head_hash, rec3.entry_hash)
        self.assertEqual(check.reason_code, REASON_CHAIN_OK)

    def test_tampered_sqlite_payload_detected(self) -> None:
        self.ledger.record_schedule("Q-1", "cfg-hash-001", {"lanes": ["LANE-01"]})
        self.ledger.record_schedule("Q-2", "cfg-hash-001", {"lanes": ["LANE-02"]})

        # Direct SQLite tampering on row 1 payload without updating hashes
        with self.db.immediate_transaction() as conn:
            conn.execute(
                "UPDATE lane_rank_ledger SET payload_json = ? WHERE seq_no = 1",
                ('{"lanes":["LANE-99"]}',),
            )

        check = self.ledger.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.broken_seq, 1)
        self.assertEqual(check.reason_code, REASON_CHAIN_TAMPERED)

    def test_tampered_prev_hash_link_detected(self) -> None:
        self.ledger.record_schedule("Q-1", "cfg-hash-001", {"lanes": ["LANE-01"]})
        self.ledger.record_schedule("Q-2", "cfg-hash-001", {"lanes": ["LANE-02"]})

        with self.db.immediate_transaction() as conn:
            conn.execute(
                "UPDATE lane_rank_ledger SET prev_hash = ? WHERE seq_no = 2",
                ("f" * 64,),
            )

        check = self.ledger.verify_chain()
        self.assertFalse(check.valid)
        self.assertEqual(check.broken_seq, 2)
        self.assertEqual(check.reason_code, REASON_CHAIN_TAMPERED)

    def test_atomic_export_and_exported_file_tamper_detection(self) -> None:
        self.ledger.record_schedule("Q-1", "cfg-hash-001", {"lanes": ["LANE-02", "LANE-03"]})
        self.ledger.record_schedule("Q-2", "cfg-hash-001", {"lanes": ["LANE-05"]})

        out_file = Path(self.tmpdir.name) / "exports" / "ledger_snapshot.json"
        receipt = self.ledger.export_ledger_atomic(out_file)
        self.assertTrue(out_file.is_file())
        self.assertEqual(receipt.entry_count, 2)
        self.assertTrue(receipt.chain_valid)
        self.assertGreater(receipt.bytes_written, 100)

        # Ensure no leftover .tmp files remain in export dir
        leftovers = [p.name for p in out_file.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

        # Verify exported JSON passes cleanly, then tamper JSON and confirm detection
        self.assertTrue(self.ledger.verify_exported_file(out_file).valid)
        doc = json.loads(out_file.read_text(encoding="utf-8"))
        doc["entries"][0]["payload"]["lanes"] = ["LANE-08"]
        out_file.write_text(json.dumps(doc), encoding="utf-8")
        tamper_res = self.ledger.verify_exported_file(out_file)
        self.assertFalse(tamper_res.valid)
        self.assertEqual(tamper_res.broken_seq, 1)

    def test_stale_config_hash_rejected_when_enforced(self) -> None:
        self.ledger.on_policy_invalidated("cfg-hash-002")
        with self.assertRaises(LedgerError) as exc_info:
            self.ledger.record_schedule(
                "Q-STALE",
                "cfg-hash-001",
                {"lanes": ["LANE-01"]},
                enforce_active_hash=True,
            )
        self.assertEqual(exc_info.exception.reason_code, REASON_STALE_POLICY_BINDING)

    def test_empty_ledger_verification_and_export(self) -> None:
        check = self.ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.checked_entries, 0)
        self.assertEqual(check.head_hash, GENESIS_PREV_HASH)

        out_file = Path(self.tmpdir.name) / "empty_export.json"
        receipt = self.ledger.export_ledger_atomic(out_file)
        self.assertEqual(receipt.entry_count, 0)
        self.assertTrue(receipt.chain_valid)


if __name__ == "__main__":
    unittest.main()
