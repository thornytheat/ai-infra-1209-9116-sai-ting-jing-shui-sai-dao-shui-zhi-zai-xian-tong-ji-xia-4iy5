"""Half-open UTC [maint_start_utc, maint_end_utc) maintenance exclusion reranker."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Mapping

from rowing_lane_rank.algae_maint_rerank.contracts import (
    AlgaeMaintError,
    AlgaeRerankResult,
    ExcludedMaintenanceLane,
    FinalScheduledLane,
    InvalidMaintenanceWindow,
    MaintenanceWindowSpec,
    REASON_ALGAE_MAINT_OVERLAP,
    REASON_BUOY_MAINT_OVERLAP,
    REASON_INVALID_MAINT_WINDOW,
)


def parse_maint_utc(raw_ts: Any) -> tuple[float, str]:
    """Parse ISO-8601 timestamp or numeric epoch into UTC epoch seconds and Z-string."""
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        val = float(raw_ts)
        if not math.isfinite(val) or val < 0:
            raise AlgaeMaintError(REASON_INVALID_MAINT_WINDOW, f"Invalid numeric epoch: {raw_ts!r}")
        dt = datetime.fromtimestamp(val, tz=timezone.utc)
        return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise AlgaeMaintError(REASON_INVALID_MAINT_WINDOW, f"Missing timestamp: {raw_ts!r}")

    text = raw_ts.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AlgaeMaintError(
            REASON_INVALID_MAINT_WINDOW,
            f"Malformed maintenance timestamp '{raw_ts}': {exc}",
        ) from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def half_open_intervals_overlap(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
) -> bool:
    """Return True iff half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    return (start_a < end_b) and (start_b < end_a)


def point_in_half_open(point: float, start: float, end: float) -> bool:
    """Return True iff point lies in [start, end)."""
    return start <= point < end


def compute_merged_half_open_duration(intervals: Iterable[tuple[float, float]]) -> float:
    """Merge half-open intervals and return exact non-overlapping total seconds."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return 0.0
    total = 0.0
    cur_start, cur_end = valid[0]
    for s, e in valid[1:]:
        if s <= cur_end:
            if e > cur_end:
                cur_end = e
        else:
            total += cur_end - cur_start
            cur_start, cur_end = s, e
    total += cur_end - cur_start
    return total


class AlgaeMaintRerankService:
    """Config-hash-cached maintenance exclusion engine using half-open UTC intervals."""

    def __init__(self) -> None:
        self._window_cache: dict[
            str,
            tuple[tuple[MaintenanceWindowSpec, ...], tuple[InvalidMaintenanceWindow, ...]],
        ] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidation_count = 0

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        """Evict cached maintenance window indices when policy config_hash rotates."""
        if new_config_hash is None:
            removed = len(self._window_cache)
            self._window_cache.clear()
        else:
            stale = [k for k in self._window_cache if k != new_config_hash]
            removed = len(stale)
            for k in stale:
                del self._window_cache[k]
        self.invalidation_count += 1
        return removed

    def compile_windows(
        self,
        raw_windows: Iterable[Mapping[str, Any]],
        config_hash: str,
    ) -> tuple[tuple[MaintenanceWindowSpec, ...], tuple[InvalidMaintenanceWindow, ...], bool]:
        """Parse and cache maintenance windows keyed by active policy config_hash."""
        stale = [k for k in self._window_cache if k != config_hash]
        for k in stale:
            del self._window_cache[k]

        cached = self._window_cache.get(config_hash)
        if cached is not None:
            self.cache_hits += 1
            return cached[0], cached[1], True

        self.cache_misses += 1
        valid_specs: list[MaintenanceWindowSpec] = []
        invalid_specs: list[InvalidMaintenanceWindow] = []

        for idx, item in enumerate(raw_windows):
            win_id = str(item.get("window_id") or f"MW-{idx}").strip()
            lane_id = str(item.get("lane_id") or "").strip()
            maint_kind = str(item.get("maint_kind") or "algae_harvester").strip()
            vessel = str(item.get("harvester_vessel") or "Harvester-Unknown").strip()
            if not lane_id:
                invalid_specs.append(
                    InvalidMaintenanceWindow(
                        window_id=win_id,
                        lane_id="UNKNOWN",
                        reason_code=REASON_INVALID_MAINT_WINDOW,
                        detail="Missing lane_id in maintenance window",
                    )
                )
                continue
            try:
                start_ep, start_iso = parse_maint_utc(item.get("maint_start_utc"))
                end_ep, end_iso = parse_maint_utc(item.get("maint_end_utc"))
                if end_ep <= start_ep:
                    raise AlgaeMaintError(
                        REASON_INVALID_MAINT_WINDOW,
                        f"maint_end_utc ({end_iso}) must be strictly after maint_start_utc ({start_iso})",
                    )
            except AlgaeMaintError as exc:
                invalid_specs.append(
                    InvalidMaintenanceWindow(
                        window_id=win_id,
                        lane_id=lane_id,
                        reason_code=exc.reason_code,
                        detail=exc.detail,
                    )
                )
                continue

            valid_specs.append(
                MaintenanceWindowSpec(
                    window_id=win_id,
                    lane_id=lane_id,
                    maint_kind=maint_kind,
                    maint_start_epoch=start_ep,
                    maint_end_epoch=end_ep,
                    maint_start_utc=start_iso,
                    maint_end_utc=end_iso,
                    harvester_vessel=vessel,
                )
            )

        valid_tuple = tuple(valid_specs)
        invalid_tuple = tuple(invalid_specs)
        self._window_cache[config_hash] = (valid_tuple, invalid_tuple)
        return valid_tuple, invalid_tuple, False

    def _extract(self, item: Any, attr: str, default: Any = None) -> Any:
        if isinstance(item, Mapping):
            return item.get(attr, default)
        return getattr(item, attr, default)

    def _matching_window(
        self,
        lane_id: str,
        slot_start: float,
        slot_end: float,
        windows: tuple[MaintenanceWindowSpec, ...],
    ) -> MaintenanceWindowSpec | None:
        for win in windows:
            if win.lane_id != lane_id and win.lane_id != "*":
                continue
            if half_open_intervals_overlap(
                slot_start,
                slot_end,
                win.maint_start_epoch,
                win.maint_end_epoch,
            ):
                return win
        return None

    def is_slot_blocked(
        self,
        lane_id: str,
        slot_start_utc: Any,
        slot_end_utc: Any,
        raw_windows: Iterable[Mapping[str, Any]],
        config_hash: str,
    ) -> tuple[bool, MaintenanceWindowSpec | None]:
        """Check whether [slot_start_utc, slot_end_utc) hits any active maintenance window."""
        start_ep, _ = parse_maint_utc(slot_start_utc)
        end_ep, _ = parse_maint_utc(slot_end_utc)
        if end_ep <= start_ep:
            raise AlgaeMaintError(REASON_INVALID_MAINT_WINDOW, "Slot end must exceed slot start")
        windows, _, _ = self.compile_windows(raw_windows, config_hash=config_hash)
        hit = self._matching_window(lane_id, start_ep, end_ep, windows)
        return (hit is not None), hit

    def rerank_excluding_maintenance(
        self,
        query_id: str,
        diversified_items: Iterable[Any],
        raw_windows: Iterable[Mapping[str, Any]],
        config_hash: str,
    ) -> AlgaeRerankResult:
        """Exclude candidates intersecting half-open algae/buoy maintenance windows and re-index."""
        windows, invalid_windows, cache_hit = self.compile_windows(
            raw_windows=raw_windows,
            config_hash=config_hash,
        )

        scheduled: list[FinalScheduledLane] = []
        excluded: list[ExcludedMaintenanceLane] = []

        for item in diversified_items:
            cid = str(self._extract(item, "candidate_id"))
            lane_id = str(self._extract(item, "lane_id"))
            shell_class = str(self._extract(item, "shell_class"))
            slot_start_ep = float(self._extract(item, "slot_start_epoch"))
            slot_end_ep = float(self._extract(item, "slot_end_epoch"))
            slot_start_iso = str(self._extract(item, "slot_start_utc"))
            slot_end_iso = str(self._extract(item, "slot_end_utc"))

            hit = self._matching_window(lane_id, slot_start_ep, slot_end_ep, windows)
            if hit is not None:
                reason = (
                    REASON_BUOY_MAINT_OVERLAP
                    if "buoy" in hit.maint_kind.lower()
                    else REASON_ALGAE_MAINT_OVERLAP
                )
                excluded.append(
                    ExcludedMaintenanceLane(
                        candidate_id=cid,
                        lane_id=lane_id,
                        shell_class=shell_class,
                        slot_start_utc=slot_start_iso,
                        slot_end_utc=slot_end_iso,
                        window_id=hit.window_id,
                        maint_kind=hit.maint_kind,
                        maint_start_utc=hit.maint_start_utc,
                        maint_end_utc=hit.maint_end_utc,
                        reason_code=reason,
                    )
                )
                continue

            scheduled.append(
                FinalScheduledLane(
                    final_rank=len(scheduled) + 1,
                    candidate_id=cid,
                    lane_id=lane_id,
                    sector=str(self._extract(item, "sector", "Main-2000m")),
                    shell_class=shell_class,
                    crew_code=str(self._extract(item, "crew_code", "")),
                    slot_start_epoch=slot_start_ep,
                    slot_end_epoch=slot_end_ep,
                    slot_start_utc=slot_start_iso,
                    slot_end_utc=slot_end_iso,
                    diversity_adjusted_score=float(
                        self._extract(item, "diversity_adjusted_score", 0.0)
                    ),
                    base_selection_prob=float(self._extract(item, "base_selection_prob", 0.0)),
                    relevance_label=int(self._extract(item, "relevance_label", 0)),
                )
            )

        by_lane_intervals: dict[str, list[tuple[float, float]]] = {}
        for win in windows:
            by_lane_intervals.setdefault(win.lane_id, []).append(
                (win.maint_start_epoch, win.maint_end_epoch)
            )
        merged_seconds = {
            lane: compute_merged_half_open_duration(ivs)
            for lane, ivs in by_lane_intervals.items()
        }

        return AlgaeRerankResult(
            query_id=query_id,
            config_hash=config_hash,
            cache_hit=cache_hit,
            scheduled_lanes=tuple(scheduled),
            excluded_lanes=tuple(excluded),
            invalid_windows=invalid_windows,
            active_window_count=len(windows),
            merged_maint_seconds_by_lane=merged_seconds,
        )
