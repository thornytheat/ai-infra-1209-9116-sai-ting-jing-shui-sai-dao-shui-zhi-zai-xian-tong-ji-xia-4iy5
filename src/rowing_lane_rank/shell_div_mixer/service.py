"""Sliding-window shell diversification and Largest Remainder quota conservation."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Iterable, Mapping

from rowing_lane_rank.shell_div_mixer.contracts import (
    CANONICAL_SHELLS,
    DiversifiedSlotItem,
    QuotaAllocationPlan,
    ShellDiversityError,
    ShellMixResult,
)


def allocate_shell_quotas(
    total_slots: int,
    target_ratios: Mapping[str, float],
    available_counts: Mapping[str, int],
) -> QuotaAllocationPlan:
    """Allocate integer slots across shell classes via Largest Remainder with capacity caps."""
    if total_slots < 0:
        raise ShellDiversityError("NEGATIVE_SLOTS", f"total_slots must be >= 0, got {total_slots}")

    classes = tuple(dict.fromkeys([*CANONICAL_SHELLS, *target_ratios.keys(), *available_counts.keys()]))
    avail = {cls_name: max(0, int(available_counts.get(cls_name, 0))) for cls_name in classes}
    total_available = sum(avail.values())
    effective_slots = min(total_slots, total_available)

    raw_weights: dict[str, Decimal] = {}
    for cls_name in classes:
        w = Decimal(str(target_ratios.get(cls_name, 0.0)))
        if w < 0:
            raise ShellDiversityError("NEGATIVE_QUOTA_RATIO", f"Negative ratio for '{cls_name}': {w}")
        raw_weights[cls_name] = w

    active_weight_sum = sum(raw_weights[c] for c in classes if avail[c] > 0)
    if effective_slots == 0:
        zeros = {c: 0 for c in classes}
        return QuotaAllocationPlan(
            requested_slots=total_slots,
            effective_slots=0,
            allocated_by_shell=zeros,
            available_by_shell=avail,
            exact_quotas={c: 0.0 for c in classes},
            remainders={c: 0.0 for c in classes},
            conservation_verified=True,
        )

    if active_weight_sum <= 0:
        # Equal fallback weights across classes that have available candidates
        positive_classes = [c for c in classes if avail[c] > 0]
        norm_weights = {
            c: (Decimal(1) / Decimal(len(positive_classes)) if c in positive_classes else Decimal(0))
            for c in classes
        }
    else:
        norm_weights = {
            c: (raw_weights[c] / active_weight_sum if avail[c] > 0 else Decimal(0))
            for c in classes
        }

    allocated = {c: 0 for c in classes}
    exact_quotas: dict[str, float] = {}
    remainders: dict[str, float] = {}
    dec_slots = Decimal(effective_slots)

    for c in classes:
        exact = dec_slots * norm_weights[c]
        exact_quotas[c] = float(exact)
        floored = min(avail[c], int(exact))
        allocated[c] = floored
        remainders[c] = float(exact - Decimal(floored))

    remaining = effective_slots - sum(allocated.values())

    # First distribute remainders by largest fractional part while respecting class capacities
    order_first = sorted(
        classes,
        key=lambda c: (-remainders[c], -raw_weights[c], c),
    )
    for c in order_first:
        if remaining <= 0:
            break
        if allocated[c] < avail[c]:
            allocated[c] += 1
            remaining -= 1

    # If capacity caps prevented full distribution in one pass, water-fill remaining capacity
    while remaining > 0:
        candidates_with_cap = [c for c in classes if allocated[c] < avail[c]]
        if not candidates_with_cap:
            break
        candidates_with_cap.sort(
            key=lambda c: (
                -(float(raw_weights[c]) - (allocated[c] / float(effective_slots))),
                -avail[c],
                c,
            )
        )
        progressed = False
        for c in candidates_with_cap:
            if remaining <= 0:
                break
            if allocated[c] < avail[c]:
                allocated[c] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    conserved = sum(allocated.values()) == effective_slots
    if not conserved:
        raise ShellDiversityError(
            "QUOTA_CONSERVATION_FAILED",
            f"Allocated sum {sum(allocated.values())} != effective_slots {effective_slots}",
        )

    return QuotaAllocationPlan(
        requested_slots=total_slots,
        effective_slots=effective_slots,
        allocated_by_shell=allocated,
        available_by_shell=avail,
        exact_quotas=exact_quotas,
        remainders=remainders,
        conservation_verified=conserved,
    )


def compute_shell_ild_and_streak(shell_sequence: Iterable[str]) -> tuple[float, int]:
    """Compute pairwise Intra-List Diversity (ILD) and max consecutive identical-shell streak."""
    seq = list(shell_sequence)
    n = len(seq)
    if n == 0:
        return 0.0, 0
    if n == 1:
        return 0.0, 1

    max_streak = 1
    cur_streak = 1
    for idx in range(1, n):
        if seq[idx] == seq[idx - 1]:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 1

    diff_pairs = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if seq[i] != seq[j]:
                diff_pairs += 1
    ild = diff_pairs / float(total_pairs) if total_pairs > 0 else 0.0
    return ild, max_streak


class ShellDivMixerService:
    """Sliding-window shell-class anti-streak mixer with Hamilton quota enforcement."""

    def _extract(self, item: Any, attr: str, default: Any = None) -> Any:
        if isinstance(item, Mapping):
            return item.get(attr, default)
        return getattr(item, attr, default)

    def _base_score(self, item: Any) -> float:
        prob = self._extract(item, "selection_prob")
        if prob is not None:
            return float(prob)
        return float(self._extract(item, "raw_utility_logit", 0.0))

    def _trailing_streak(self, selected: list[str], candidate_shell: str) -> int:
        streak = 0
        for s in reversed(selected):
            if s == candidate_shell:
                streak += 1
            else:
                break
        return streak

    def mix_schedule(
        self,
        query_id: str,
        ranked_candidates: Iterable[Any],
        target_slot_count: int,
        shell_quotas: Mapping[str, float],
        max_consecutive_same_shell: int = 1,
        sliding_window_size: int = 3,
        diversity_penalty: float = 0.65,
    ) -> ShellMixResult:
        """Reorder ranked lanes to enforce shell quotas and prevent same-shell streaks."""
        if max_consecutive_same_shell < 1:
            raise ShellDiversityError(
                "INVALID_STREAK_LIMIT",
                f"max_consecutive_same_shell must be >= 1, got {max_consecutive_same_shell}",
            )
        if sliding_window_size < 1:
            raise ShellDiversityError(
                "INVALID_WINDOW_SIZE",
                f"sliding_window_size must be >= 1, got {sliding_window_size}",
            )
        if not math.isfinite(diversity_penalty) or diversity_penalty < 0.0:
            raise ShellDiversityError(
                "INVALID_PENALTY",
                f"diversity_penalty must be non-negative finite, got {diversity_penalty!r}",
            )

        pool = list(ranked_candidates)
        pool.sort(
            key=lambda item: (
                -self._base_score(item),
                str(self._extract(item, "candidate_id", "")),
            )
        )

        avail_counts: dict[str, int] = {}
        for item in pool:
            sh = str(self._extract(item, "shell_class"))
            avail_counts[sh] = avail_counts.get(sh, 0) + 1

        quota_plan = allocate_shell_quotas(
            total_slots=target_slot_count,
            target_ratios=shell_quotas,
            available_counts=avail_counts,
        )

        remaining_quota = dict(quota_plan.allocated_by_shell)
        remaining_items = list(pool)
        chosen: list[DiversifiedSlotItem] = []
        selected_shells: list[str] = []
        diagnostics: list[str] = []

        for slot_idx in range(quota_plan.effective_slots):
            # Prefer candidates whose shell still has positive remaining quota AND obeys streak cap
            within_quota = [
                it for it in remaining_items if remaining_quota.get(str(self._extract(it, "shell_class")), 0) > 0
            ]
            eligible_pool = within_quota if within_quota else remaining_items

            non_streak = [
                it
                for it in eligible_pool
                if self._trailing_streak(selected_shells, str(self._extract(it, "shell_class")))
                < max_consecutive_same_shell
            ]
            active_pool = non_streak if non_streak else eligible_pool
            if not non_streak and eligible_pool:
                diagnostics.append(f"SLOT_{slot_idx + 1}_STREAK_RELAXED")

            recent_window = selected_shells[-sliding_window_size:]
            best_item = None
            best_adjusted = -math.inf
            best_penalty = 0.0

            for cand in active_pool:
                sh = str(self._extract(cand, "shell_class"))
                base_s = self._base_score(cand)
                window_hits = sum(1 for prev in recent_window if prev == sh)
                streak_hits = self._trailing_streak(selected_shells, sh)
                penalty = diversity_penalty * (
                    0.55 * (window_hits / float(sliding_window_size))
                    + 0.45 * streak_hits
                )
                quota_boost = 0.15 if remaining_quota.get(sh, 0) > 0 else 0.0
                adj = base_s + quota_boost - penalty
                cid = str(self._extract(cand, "candidate_id"))
                if (
                    best_item is None
                    or adj > best_adjusted + 1e-12
                    or (abs(adj - best_adjusted) <= 1e-12 and cid < str(self._extract(best_item, "candidate_id")))
                ):
                    best_item = cand
                    best_adjusted = adj
                    best_penalty = penalty

            assert best_item is not None
            remaining_items.remove(best_item)
            chosen_shell = str(self._extract(best_item, "shell_class"))
            quota_ok = remaining_quota.get(chosen_shell, 0) > 0
            if quota_ok:
                remaining_quota[chosen_shell] -= 1
            selected_shells.append(chosen_shell)

            chosen.append(
                DiversifiedSlotItem(
                    rank_position=slot_idx + 1,
                    candidate_id=str(self._extract(best_item, "candidate_id")),
                    lane_id=str(self._extract(best_item, "lane_id")),
                    sector=str(self._extract(best_item, "sector", "Main-2000m")),
                    shell_class=chosen_shell,
                    crew_code=str(self._extract(best_item, "crew_code", "")),
                    slot_start_epoch=float(self._extract(best_item, "slot_start_epoch")),
                    slot_end_epoch=float(self._extract(best_item, "slot_end_epoch")),
                    slot_start_utc=str(self._extract(best_item, "slot_start_utc")),
                    slot_end_utc=str(self._extract(best_item, "slot_end_utc")),
                    base_selection_prob=self._base_score(best_item),
                    diversity_adjusted_score=best_adjusted,
                    streak_penalty_applied=best_penalty,
                    quota_satisfied=quota_ok,
                    relevance_label=int(self._extract(best_item, "relevance_label", 0)),
                )
            )

        overflow: list[DiversifiedSlotItem] = []
        for idx, rem in enumerate(remaining_items):
            overflow.append(
                DiversifiedSlotItem(
                    rank_position=len(chosen) + idx + 1,
                    candidate_id=str(self._extract(rem, "candidate_id")),
                    lane_id=str(self._extract(rem, "lane_id")),
                    sector=str(self._extract(rem, "sector", "Main-2000m")),
                    shell_class=str(self._extract(rem, "shell_class")),
                    crew_code=str(self._extract(rem, "crew_code", "")),
                    slot_start_epoch=float(self._extract(rem, "slot_start_epoch")),
                    slot_end_epoch=float(self._extract(rem, "slot_end_epoch")),
                    slot_start_utc=str(self._extract(rem, "slot_start_utc")),
                    slot_end_utc=str(self._extract(rem, "slot_end_utc")),
                    base_selection_prob=self._base_score(rem),
                    diversity_adjusted_score=self._base_score(rem),
                    streak_penalty_applied=0.0,
                    quota_satisfied=False,
                    relevance_label=int(self._extract(rem, "relevance_label", 0)),
                )
            )

        ild, max_streak = compute_shell_ild_and_streak(selected_shells)
        return ShellMixResult(
            query_id=query_id,
            items=tuple(chosen),
            overflow_pool=tuple(overflow),
            quota_plan=quota_plan,
            max_consecutive_observed=max_streak,
            shell_ild=ild,
            dropped_count=len(overflow),
            diagnostics=tuple(diagnostics),
        )
