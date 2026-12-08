"""Shifted LogSumExp safety ranker with Helmholtz free-energy OOD gate and batch invariance."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
from typing import Any, Iterable, Mapping

from rowing_lane_rank.regatta_safety_ranker.contracts import (
    ClassSensitivityWeight,
    REASON_OOD_EXTREME_HYDRO,
    REASON_OOD_FREE_ENERGY,
    REASON_SAFE_ACCEPT,
    SafetyRankConfig,
    SafetyRankerError,
    SafetyRankingOutput,
    SafetyScoreRecord,
)


def shifted_logsumexp(logits: Iterable[float]) -> float:
    """Compute log(sum(exp(x))) via max-shift to avoid overflow/underflow."""
    values = [float(x) for x in logits]
    if not values:
        raise SafetyRankerError("EMPTY_LOGITS", "shifted_logsumexp requires non-empty logits")
    for x in values:
        if not math.isfinite(x):
            raise SafetyRankerError("NON_FINITE_LOGIT", f"Non-finite logit encountered: {x!r}")
    max_val = max(values)
    acc = 0.0
    for x in values:
        acc += math.exp(x - max_val)
    return max_val + math.log(acc)


def shifted_softmax(logits: Iterable[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise SafetyRankerError("INVALID_TEMPERATURE", f"temperature must be > 0, got {temperature!r}")
    scaled = [float(x) / temperature for x in logits]
    if not scaled:
        raise SafetyRankerError("EMPTY_LOGITS", "shifted_softmax requires non-empty logits")
    lse = shifted_logsumexp(scaled)
    return tuple(math.exp(val - lse) for val in scaled)


def decimal_reference_softmax(
    logits: Iterable[float],
    temperature: float = 1.0,
    digits: int = 50,
) -> tuple[float, float]:
    """High-precision Decimal reference for LogSumExp and first-element softmax check."""
    values = [float(x) for x in logits]
    if not values:
        raise SafetyRankerError("EMPTY_LOGITS", "decimal_reference_softmax requires non-empty logits")
    ctx = getcontext().copy()
    ctx.prec = max(28, digits)
    t_dec = ctx.create_decimal(str(temperature))
    scaled = [ctx.create_decimal(str(v)) / t_dec for v in values]
    max_d = max(scaled)
    exps = [ctx.exp(v - max_d) for v in scaled]
    sum_exp = sum(exps)
    lse_d = max_d + ctx.ln(sum_exp)
    probs = [float(e / sum_exp) for e in exps]
    return float(lse_d), probs[0]


def decimal_reference_softmax_vec(
    logits: Iterable[float],
    temperature: float = 1.0,
    digits: int = 50,
) -> tuple[float, tuple[float, ...]]:
    """Return high-precision Decimal LogSumExp and full probability vector."""
    values = [float(x) for x in logits]
    if not values:
        raise SafetyRankerError("EMPTY_LOGITS", "decimal_reference_softmax_vec requires non-empty logits")
    ctx = getcontext().copy()
    ctx.prec = max(28, digits)
    t_dec = ctx.create_decimal(str(temperature))
    scaled = [ctx.create_decimal(str(v)) / t_dec for v in values]
    max_d = max(scaled)
    exps = [ctx.exp(v - max_d) for v in scaled]
    sum_exp = sum(exps)
    lse_d = max_d + ctx.ln(sum_exp)
    probs = tuple(float(e / sum_exp) for e in exps)
    return float(lse_d), probs


def helmholtz_free_energy(readiness_logits: Iterable[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(logits / T)."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise SafetyRankerError("INVALID_TEMPERATURE", f"temperature must be > 0, got {temperature!r}")
    scaled = [float(x) / temperature for x in readiness_logits]
    return -temperature * shifted_logsumexp(scaled)


def expected_calibration_error(
    confidences: Iterable[float],
    correct_labels: Iterable[int],
    num_bins: int = 10,
) -> float:
    """Compute ECE across equal-width confidence bins in [0, 1]."""
    confs = [float(c) for c in confidences]
    labels = [int(y) for y in correct_labels]
    if len(confs) != len(labels):
        raise SafetyRankerError("LENGTH_MISMATCH", "confidences and labels length mismatch")
    if not confs:
        return 0.0
    total = len(confs)
    ece = 0.0
    for b_idx in range(num_bins):
        low = b_idx / num_bins
        high = (b_idx + 1) / num_bins
        members = [
            (c, y)
            for c, y in zip(confs, labels)
            if (low <= c <= high if b_idx == num_bins - 1 else low <= c < high)
        ]
        if not members:
            continue
        avg_conf = sum(c for c, _ in members) / len(members)
        avg_acc = sum(y for _, y in members) / len(members)
        ece += (len(members) / total) * abs(avg_acc - avg_conf)
    return ece


class RegattaSafetyRankerService:
    """Batch-invariant lane safety scorer with config_hash caching and OOD energy gate."""

    DEFAULT_SENSITIVITY: dict[str, tuple[float, float, float]] = {
        "1x": (0.95, 0.85, 0.55),
        "2x": (0.78, 0.72, 0.50),
        "4-": (0.58, 0.52, 0.45),
        "8+": (0.40, 0.35, 0.40),
    }

    def __init__(self) -> None:
        self._profile_cache: dict[str, SafetyRankConfig] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.invalidation_count = 0

    def invalidate_cache(self, new_config_hash: str | None = None) -> int:
        """Drop stale compiled ranking profiles when active policy config_hash rotates."""
        if new_config_hash is None:
            removed = len(self._profile_cache)
            self._profile_cache.clear()
        else:
            stale_keys = [k for k in self._profile_cache if k != new_config_hash]
            removed = len(stale_keys)
            for key in stale_keys:
                del self._profile_cache[key]
        self.invalidation_count += 1
        return removed

    def _resolve_config(
        self,
        policy: Mapping[str, Any],
        config_hash: str,
    ) -> tuple[SafetyRankConfig, bool]:
        stale_keys = [k for k in self._profile_cache if k != config_hash]
        for key in stale_keys:
            del self._profile_cache[key]

        cached = self._profile_cache.get(config_hash)
        if cached is not None:
            self.cache_hits += 1
            return cached, True

        self.cache_misses += 1
        temperature = float(policy.get("temperature", 1.25))
        ood_energy_threshold = float(policy.get("ood_energy_threshold", -0.35))
        ood_z_norm_limit = float(policy.get("ood_z_norm_limit", 4.2))
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise SafetyRankerError("INVALID_TEMPERATURE", f"Invalid policy temperature: {temperature!r}")

        raw_sens = policy.get("class_sensitivity") or {}
        weights: dict[str, ClassSensitivityWeight] = {}
        for shell, defaults in self.DEFAULT_SENSITIVITY.items():
            entry = raw_sens.get(shell) or {}
            weights[shell] = ClassSensitivityWeight(
                shell_class=shell,
                crosswind_w=float(entry.get("crosswind_w", defaults[0])),
                chop_w=float(entry.get("chop_w", defaults[1])),
                drag_w=float(entry.get("drag_w", defaults[2])),
            )

        compiled = SafetyRankConfig(
            config_hash=config_hash,
            temperature=temperature,
            ood_energy_threshold=ood_energy_threshold,
            ood_z_norm_limit=ood_z_norm_limit,
            class_weights=weights,
        )
        self._profile_cache[config_hash] = compiled
        return compiled, False

    def _compute_readiness_logits(
        self,
        candidate: Any,
        z_features: Mapping[str, float],
        z_l2_norm: float,
        weight: ClassSensitivityWeight,
        cfg: SafetyRankConfig,
    ) -> tuple[float, tuple[float, float, float, float]]:
        z_wind = abs(float(z_features.get("crosswind_mps", 0.0)))
        z_chop = max(0.0, float(z_features.get("water_chop_mm", 0.0)))
        z_drag = max(0.0, float(z_features.get("buoy_drag_coeff", 0.0)))

        shelter = float(getattr(candidate, "shelter_index", 0.8))
        affinity = float(getattr(candidate, "base_affinity", 0.5))
        buoy_spacing = float(getattr(candidate, "buoy_spacing_m", 12.5))
        spacing_bonus = 0.35 if buoy_spacing >= 12.0 else -0.25

        hydro_penalty = (
            weight.crosswind_w * z_wind
            + weight.chop_w * z_chop
            + weight.drag_w * z_drag
        )
        ood_excess = max(0.0, z_l2_norm - cfg.ood_z_norm_limit * 0.65)
        raw_utility = (2.4 * affinity) + (1.6 * shelter) + spacing_bonus - (1.15 * hydro_penalty)

        # Four readiness regimes: [optimal, steady, caution, hazard]
        l0 = raw_utility + 0.9 - 2.6 * ood_excess
        l1 = 0.65 * raw_utility + 0.35 - 2.4 * ood_excess
        l2 = -0.35 * abs(raw_utility) - 0.85 - 2.2 * ood_excess
        l3 = -1.6 - 0.25 * max(0.0, raw_utility) - 2.0 * ood_excess
        return raw_utility, (l0, l1, l2, l3)

    def evaluate_candidate(
        self,
        candidate: Any,
        z_features: Mapping[str, float],
        z_l2_norm: float,
        cfg: SafetyRankConfig,
    ) -> SafetyScoreRecord:
        """Score a single candidate independently of batch neighbors."""
        shell_class = str(getattr(candidate, "shell_class"))
        weight = cfg.class_weights.get(shell_class)
        if weight is None:
            raise SafetyRankerError("UNKNOWN_SHELL_CLASS", f"No sensitivity weight for '{shell_class}'")

        raw_utility, r_logits = self._compute_readiness_logits(
            candidate=candidate,
            z_features=z_features,
            z_l2_norm=z_l2_norm,
            weight=weight,
            cfg=cfg,
        )
        r_probs = shifted_softmax(r_logits, temperature=cfg.temperature)
        free_energy = helmholtz_free_energy(r_logits, temperature=cfg.temperature)
        calibrated_conf = r_probs[0] + r_probs[1]

        ood_rejected = False
        ood_reason = REASON_SAFE_ACCEPT
        if z_l2_norm > cfg.ood_z_norm_limit:
            ood_rejected = True
            ood_reason = REASON_OOD_EXTREME_HYDRO
        elif free_energy > cfg.ood_energy_threshold:
            ood_rejected = True
            ood_reason = REASON_OOD_FREE_ENERGY

        return SafetyScoreRecord(
            candidate_id=str(getattr(candidate, "candidate_id")),
            lane_id=str(getattr(candidate, "lane_id")),
            sector=str(getattr(candidate, "sector", "Main-2000m")),
            shell_class=shell_class,
            crew_code=str(getattr(candidate, "crew_code", "")),
            slot_start_epoch=float(getattr(candidate, "slot_start_epoch")),
            slot_end_epoch=float(getattr(candidate, "slot_end_epoch")),
            slot_start_utc=str(getattr(candidate, "slot_start_utc")),
            slot_end_utc=str(getattr(candidate, "slot_end_utc")),
            raw_utility_logit=raw_utility,
            readiness_logits=r_logits,
            readiness_probs=(r_probs[0], r_probs[1], r_probs[2], r_probs[3]),
            helmholtz_free_energy=free_energy,
            calibrated_confidence=calibrated_conf,
            selection_prob=0.0,
            ood_rejected=ood_rejected,
            ood_reason_code=ood_reason,
            z_l2_norm=float(z_l2_norm),
            relevance_label=int(getattr(candidate, "relevance_label", 0)),
        )

    def rank_single(
        self,
        query_id: str,
        candidates_with_norm: Iterable[tuple[Any, Any]],
        policy: Mapping[str, Any],
        config_hash: str,
    ) -> SafetyRankingOutput:
        """Rank candidates for one query with strict per-query isolation."""
        cfg, cache_hit = self._resolve_config(policy, config_hash)
        items = list(candidates_with_norm)
        if not items:
            return SafetyRankingOutput(
                query_id=query_id,
                config_hash=config_hash,
                cache_hit=cache_hit,
                log_partition_z=0.0,
                ranked_candidates=(),
                ood_rejected_candidates=(),
                mean_free_energy=0.0,
            )

        scored = [
            self.evaluate_candidate(
                candidate=cand,
                z_features=norm.z_features,
                z_l2_norm=norm.z_l2_norm,
                cfg=cfg,
            )
            for cand, norm in items
        ]

        accepted = [rec for rec in scored if not rec.ood_rejected]
        rejected = [rec for rec in scored if rec.ood_rejected]

        if accepted:
            logits = [rec.raw_utility_logit for rec in accepted]
            scaled = [val / cfg.temperature for val in logits]
            log_z = shifted_logsumexp(scaled)
            sel_probs = shifted_softmax(logits, temperature=cfg.temperature)
            enriched_accepted = [
                SafetyScoreRecord(
                    **{
                        **rec.__dict__,
                        "selection_prob": sel_p,
                    }
                )
                for rec, sel_p in zip(accepted, sel_probs)
            ]
            enriched_accepted.sort(
                key=lambda r: (-r.selection_prob, -r.calibrated_confidence, r.candidate_id)
            )
        else:
            log_z = 0.0
            enriched_accepted = []

        rejected.sort(key=lambda r: (r.helmholtz_free_energy, r.candidate_id))
        mean_energy = sum(rec.helmholtz_free_energy for rec in scored) / len(scored)

        return SafetyRankingOutput(
            query_id=query_id,
            config_hash=config_hash,
            cache_hit=cache_hit,
            log_partition_z=log_z,
            ranked_candidates=tuple(enriched_accepted),
            ood_rejected_candidates=tuple(rejected),
            mean_free_energy=mean_energy,
        )

    def rank_batch(
        self,
        batch_queries: Iterable[tuple[str, Iterable[tuple[Any, Any]]]],
        policy: Mapping[str, Any],
        config_hash: str,
    ) -> tuple[SafetyRankingOutput, ...]:
        """Rank heterogeneous-length queries independently to preserve strict batch invariance."""
        return tuple(
            self.rank_single(
                query_id=qid,
                candidates_with_norm=cands,
                policy=policy,
                config_hash=config_hash,
            )
            for qid, cands in batch_queries
        )
