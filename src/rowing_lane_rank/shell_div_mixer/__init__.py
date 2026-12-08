"""Shell-class diversification and Hamilton Largest Remainder quota mixer."""

from rowing_lane_rank.shell_div_mixer.contracts import (
    CANONICAL_SHELLS,
    DiversifiedSlotItem,
    QuotaAllocationPlan,
    ShellDiversityError,
    ShellMixResult,
)
from rowing_lane_rank.shell_div_mixer.service import (
    ShellDivMixerService,
    allocate_shell_quotas,
    compute_shell_ild_and_streak,
)

__all__ = [
    "CANONICAL_SHELLS",
    "DiversifiedSlotItem",
    "QuotaAllocationPlan",
    "ShellDivMixerService",
    "ShellDiversityError",
    "ShellMixResult",
    "allocate_shell_quotas",
    "compute_shell_ild_and_streak",
]
