"""Public contracts for SHA-256 hash-chained lane ranking ledger and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


GENESIS_PREV_HASH = "0" * 64
REASON_CHAIN_OK = "LEDGER_CHAIN_VALID"
REASON_CHAIN_TAMPERED = "LEDGER_CHAIN_TAMPERED"
REASON_STALE_POLICY_BINDING = "STALE_POLICY_BINDING"
REASON_EXPORT_FAILED = "LEDGER_EXPORT_FAILED"


class LedgerError(ValueError):
    """Base exception for rowing rank ledger errors."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


class LedgerTamperError(LedgerError):
    """Raised when hash-chain verification detects tampering."""


@dataclass(frozen=True)
class LedgerRecord:
    seq_no: int
    entry_id: str
    prev_hash: str
    entry_hash: str
    config_hash: str
    query_id: str
    created_at_utc: str
    payload_digest: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChainVerificationResult:
    valid: bool
    checked_entries: int
    head_hash: str
    broken_seq: int | None
    reason_code: str
    detail: str


@dataclass(frozen=True)
class LedgerExportReceipt:
    export_path: str
    entry_count: int
    head_hash: str
    active_config_hash: str
    exported_at_utc: str
    bytes_written: int
    chain_valid: bool
