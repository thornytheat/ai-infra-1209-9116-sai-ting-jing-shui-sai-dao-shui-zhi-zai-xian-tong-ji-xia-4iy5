"""Public contracts for SQLite WAL optimistic-lock course policy vault."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


REASON_STALE_POLICY_VERSION = "STALE_POLICY_VERSION"
REASON_POLICY_VALIDATION = "POLICY_VALIDATION_FAILED"
REASON_UNKNOWN_POLICY_VERSION = "UNKNOWN_POLICY_VERSION"


class PolicyVaultError(ValueError):
    """Base error for course policy vault operations."""

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


class StalePolicyVersionError(PolicyVaultError):
    """Raised when expected_version does not match the active version inside BEGIN IMMEDIATE."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            REASON_STALE_POLICY_VERSION,
            f"Stale expected_version={expected_version}; active version is {actual_version}",
        )


class PolicyValidationError(PolicyVaultError):
    """Raised when a submitted course policy violates structural constraints."""

    def __init__(self, detail: str) -> None:
        super().__init__(REASON_POLICY_VALIDATION, detail)


class UnknownPolicyVersionError(PolicyVaultError):
    """Raised when rolling back to or reading an unknown version number."""

    def __init__(self, target_version: int) -> None:
        self.target_version = target_version
        super().__init__(
            REASON_UNKNOWN_POLICY_VERSION,
            f"Policy version {target_version} does not exist",
        )


@dataclass(frozen=True)
class PolicySnapshot:
    version_no: int
    policy_name: str
    config_hash: str
    policy: dict[str, Any]
    published_by: str
    published_at_utc: str
    notes: str = ""


@dataclass(frozen=True)
class PolicyInvalidationEvent:
    from_version: int
    to_version: int
    old_hash: str
    new_hash: str
    notified_targets: tuple[str, ...] = field(default_factory=tuple)
    created_at_utc: str = ""
