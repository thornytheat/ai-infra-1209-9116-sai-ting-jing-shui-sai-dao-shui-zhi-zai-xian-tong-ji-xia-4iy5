"""Regatta context parser and hydro-meteorological candidate validator."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

from rowing_lane_rank.coxswain_ctx_prep.contracts import (
    CANONICAL_SHELL_CLASSES,
    ContextPreparationError,
    MAX_ABS_WIND_MPS,
    MAX_BUOY_DRAG_COEFF,
    MAX_BUOY_SPACING_M,
    MAX_WATER_CHOP_MM,
    MIN_BUOY_SPACING_M,
    PreparedLaneCandidate,
    PreparedRegattaContext,
    REASON_DUPLICATE_CANDIDATE_ID,
    REASON_INVALID_BUOY_SPACING,
    REASON_INVALID_SHELL_CLASS,
    REASON_INVALID_TIME_WINDOW,
    REASON_MISSING_REQUIRED_FIELD,
    REASON_NON_FINITE_METRIC,
    REASON_WIND_OUT_OF_RANGE,
    RejectedLaneRecord,
    SHELL_CLASS_ALIASES,
)


def parse_utc_timestamp(raw_value: Any) -> tuple[float, str]:
    """Normalize an ISO-8601 timestamp string or epoch value to UTC seconds and ISO string."""
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        epoch_val = float(raw_value)
        if not math.isfinite(epoch_val) or epoch_val < 0:
            raise ContextPreparationError(
                REASON_INVALID_TIME_WINDOW,
                f"Invalid numeric epoch timestamp: {raw_value}",
            )
        dt = datetime.fromtimestamp(epoch_val, tz=timezone.utc)
        return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ContextPreparationError(
            REASON_INVALID_TIME_WINDOW,
            f"Empty or non-string timestamp: {raw_value!r}",
        )

    cleaned = raw_value.strip()
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ContextPreparationError(
            REASON_INVALID_TIME_WINDOW,
            f"Malformed ISO-8601 timestamp '{raw_value}': {exc}",
        ) from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_half_open_window(
    start_raw: Any,
    end_raw: Any,
) -> tuple[float, float, str, str]:
    """Parse and validate a half-open UTC interval [start, end) with start < end."""
    start_epoch, start_iso = parse_utc_timestamp(start_raw)
    end_epoch, end_iso = parse_utc_timestamp(end_raw)
    if end_epoch <= start_epoch:
        raise ContextPreparationError(
            REASON_INVALID_TIME_WINDOW,
            f"Half-open window requires end > start: [{start_iso}, {end_iso})",
        )
    return start_epoch, end_epoch, start_iso, end_iso


def normalize_shell_class(raw_shell: Any) -> str:
    """Resolve canonical shell boat class from standard tokens or aliases."""
    if not isinstance(raw_shell, str) or not raw_shell.strip():
        raise ContextPreparationError(
            REASON_INVALID_SHELL_CLASS,
            f"Missing or non-string shell class: {raw_shell!r}",
        )
    token = raw_shell.strip()
    lowered = token.lower().replace(" ", "_")
    canonical = SHELL_CLASS_ALIASES.get(token) or SHELL_CLASS_ALIASES.get(lowered)
    if canonical is None or canonical not in CANONICAL_SHELL_CLASSES:
        raise ContextPreparationError(
            REASON_INVALID_SHELL_CLASS,
            f"Unsupported shell class '{raw_shell}'",
        )
    return canonical


def parse_finite_float(raw_value: Any, field_name: str) -> float:
    """Parse a finite floating-point scalar, rejecting NaN, Inf, bool, and strings."""
    if isinstance(raw_value, bool) or raw_value is None:
        raise ContextPreparationError(
            REASON_NON_FINITE_METRIC,
            f"Field '{field_name}' missing or boolean: {raw_value!r}",
        )
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ContextPreparationError(
            REASON_NON_FINITE_METRIC,
            f"Field '{field_name}' is not numeric: {raw_value!r}",
        ) from exc
    if not math.isfinite(numeric):
        raise ContextPreparationError(
            REASON_NON_FINITE_METRIC,
            f"Field '{field_name}' is non-finite: {raw_value!r}",
        )
    return numeric


class CoxswainContextPrepService:
    """Validates and prepares crew boat class, buoy geometry, wind gust, and slot windows."""

    def __init__(self, default_target_slots: int = 6) -> None:
        if default_target_slots <= 0:
            raise ValueError("default_target_slots must be positive")
        self.default_target_slots = default_target_slots

    def prepare_candidate(
        self,
        raw_item: dict[str, Any],
        default_start_raw: Any,
        default_end_raw: Any,
    ) -> PreparedLaneCandidate:
        candidate_id = str(raw_item.get("candidate_id") or "").strip()
        lane_id = str(raw_item.get("lane_id") or "").strip()
        if not candidate_id or not lane_id:
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                "Both candidate_id and lane_id are required",
            )

        shell_class = normalize_shell_class(raw_item.get("shell_class"))
        crew_code = str(raw_item.get("crew_code") or f"CREW-{candidate_id}").strip()
        sector = str(raw_item.get("sector") or "Main-2000m").strip()

        crosswind = parse_finite_float(raw_item.get("crosswind_mps"), "crosswind_mps")
        headwind = parse_finite_float(raw_item.get("headwind_mps", 0.0), "headwind_mps")
        water_chop = parse_finite_float(raw_item.get("water_chop_mm"), "water_chop_mm")
        buoy_drag = parse_finite_float(raw_item.get("buoy_drag_coeff"), "buoy_drag_coeff")
        buoy_spacing = parse_finite_float(
            raw_item.get("buoy_spacing_m", 12.5),
            "buoy_spacing_m",
        )
        shelter_index = parse_finite_float(
            raw_item.get("shelter_index", 0.8),
            "shelter_index",
        )
        base_affinity = parse_finite_float(
            raw_item.get("base_affinity", 0.5),
            "base_affinity",
        )

        if abs(crosswind) > MAX_ABS_WIND_MPS or abs(headwind) > MAX_ABS_WIND_MPS:
            raise ContextPreparationError(
                REASON_WIND_OUT_OF_RANGE,
                f"Wind speed exceeds +/-{MAX_ABS_WIND_MPS} m/s: cross={crosswind}, head={headwind}",
            )
        if not (MIN_BUOY_SPACING_M <= buoy_spacing <= MAX_BUOY_SPACING_M):
            raise ContextPreparationError(
                REASON_INVALID_BUOY_SPACING,
                f"buoy_spacing_m={buoy_spacing} outside [{MIN_BUOY_SPACING_M}, {MAX_BUOY_SPACING_M}]",
            )
        if water_chop < 0.0 or water_chop > MAX_WATER_CHOP_MM:
            raise ContextPreparationError(
                REASON_NON_FINITE_METRIC,
                f"water_chop_mm={water_chop} outside [0.0, {MAX_WATER_CHOP_MM}]",
            )
        if buoy_drag < 0.0 or buoy_drag > MAX_BUOY_DRAG_COEFF:
            raise ContextPreparationError(
                REASON_NON_FINITE_METRIC,
                f"buoy_drag_coeff={buoy_drag} outside [0.0, {MAX_BUOY_DRAG_COEFF}]",
            )

        start_raw = raw_item.get("slot_start_utc", default_start_raw)
        end_raw = raw_item.get("slot_end_utc", default_end_raw)
        slot_start_ep, slot_end_ep, slot_start_iso, slot_end_iso = parse_utc_half_open_window(
            start_raw,
            end_raw,
        )

        rel_raw = raw_item.get("relevance_label", 0)
        try:
            relevance_label = int(rel_raw)
        except (TypeError, ValueError):
            relevance_label = 0
        if relevance_label < 0:
            relevance_label = 0

        return PreparedLaneCandidate(
            candidate_id=candidate_id,
            lane_id=lane_id,
            sector=sector,
            shell_class=shell_class,
            crew_code=crew_code,
            crosswind_mps=crosswind,
            headwind_mps=headwind,
            water_chop_mm=water_chop,
            buoy_drag_coeff=buoy_drag,
            buoy_spacing_m=buoy_spacing,
            shelter_index=max(0.0, min(1.0, shelter_index)),
            base_affinity=base_affinity,
            slot_start_epoch=slot_start_ep,
            slot_end_epoch=slot_end_ep,
            slot_start_utc=slot_start_iso,
            slot_end_utc=slot_end_iso,
            relevance_label=relevance_label,
        )

    def prepare_context(self, query_payload: dict[str, Any]) -> PreparedRegattaContext:
        """Parse query metadata and isolate malformed lane candidates with reason codes."""
        if not isinstance(query_payload, dict):
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                "Query payload must be a JSON object",
            )

        query_id = str(query_payload.get("query_id") or "").strip()
        if not query_id:
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                "query_id is required",
            )
        dispatcher_id = str(query_payload.get("dispatcher_id") or "dispatcher-default").strip()
        session_label = str(query_payload.get("session_label") or "Morning-Flatwater").strip()

        slot_start_ep, slot_end_ep, slot_start_iso, slot_end_iso = parse_utc_half_open_window(
            query_payload.get("slot_start_utc"),
            query_payload.get("slot_end_utc"),
        )

        target_raw = query_payload.get("target_slot_count", self.default_target_slots)
        try:
            target_slot_count = int(target_raw)
        except (TypeError, ValueError) as exc:
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                f"Invalid target_slot_count: {target_raw!r}",
            ) from exc
        if target_slot_count <= 0:
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                f"target_slot_count must be positive, got {target_slot_count}",
            )

        raw_candidates = query_payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ContextPreparationError(
                REASON_MISSING_REQUIRED_FIELD,
                "candidates must be a list",
            )

        accepted: list[PreparedLaneCandidate] = []
        rejected: list[RejectedLaneRecord] = []
        seen_ids: set[str] = set()
        warnings: list[str] = []

        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, dict):
                rejected.append(
                    RejectedLaneRecord(
                        candidate_id=f"IDX-{idx}",
                        lane_id="UNKNOWN",
                        reason_code=REASON_MISSING_REQUIRED_FIELD,
                        detail="Candidate entry is not a JSON object",
                    )
                )
                continue

            cid = str(item.get("candidate_id") or f"IDX-{idx}").strip()
            lid = str(item.get("lane_id") or "UNKNOWN").strip()
            if cid in seen_ids:
                rejected.append(
                    RejectedLaneRecord(
                        candidate_id=cid,
                        lane_id=lid,
                        reason_code=REASON_DUPLICATE_CANDIDATE_ID,
                        detail=f"Duplicate candidate_id '{cid}'",
                        raw_payload=dict(item),
                    )
                )
                continue

            try:
                prepared = self.prepare_candidate(
                    item,
                    default_start_raw=slot_start_iso,
                    default_end_raw=slot_end_iso,
                )
            except ContextPreparationError as exc:
                rejected.append(
                    RejectedLaneRecord(
                        candidate_id=cid,
                        lane_id=lid,
                        reason_code=exc.reason_code,
                        detail=exc.detail,
                        raw_payload=dict(item),
                    )
                )
                continue

            seen_ids.add(prepared.candidate_id)
            accepted.append(prepared)

        if not accepted:
            warnings.append("NO_VALID_CANDIDATES_REMAINING")

        return PreparedRegattaContext(
            query_id=query_id,
            dispatcher_id=dispatcher_id,
            session_label=session_label,
            slot_start_epoch=slot_start_ep,
            slot_end_epoch=slot_end_ep,
            slot_start_utc=slot_start_iso,
            slot_end_utc=slot_end_iso,
            target_slot_count=target_slot_count,
            candidates=tuple(accepted),
            rejected=tuple(rejected),
            warnings=tuple(warnings),
        )
