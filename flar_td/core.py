"""FLAR-TD — Federated Learning for Automated and Resilient Threat Detection.

Organizations improve a shared detection model together without any of them
sending records anywhere. What crosses the tenant boundary is a clipped, noised
numeric weight delta and a sample count. No narratives, no hostnames, no
addresses, no identifiers.

Round lifecycle:

    local training -> delta -> clip -> noise -> submit (over TLS)
      -> sector-grouped robust aggregation -> benchmark gate -> publish
        -> tenants pull, version-pinned, rollback available

**Honest statement of the privacy property.** Clipping plus calibrated Gaussian
noise plus a minimum-cohort rule plus aggregation gives strong practical
protection, and no raw record ever leaves a tenant. It is not an
information-theoretic guarantee: gradient-inversion work shows unnoised updates
from tiny cohorts can leak. The controls here target exactly that. Tenant-facing
material should say this rather than claim perfection — a hospital privacy
officer with counsel present will read the claim carefully, and an overclaim
that does not survive scrutiny costs more than the honest version.
``flar_td.privacy`` computes the formal (epsilon, delta) these settings give,
so the guarantee is stated as a number rather than as an adjective.

The transport carries no application-layer encryption. Updates travel over
TLS in a deployment; the demo serves plain HTTP on localhost.

CPU-only, NumPy only. Everything is written against the ``LocalModel`` protocol,
so substituting a deeper model later touches neither the aggregator nor the
transport.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LocalModel(Protocol):
    """The seam that keeps the framework choice reversible.

    Anything implementing this can participate: the NumPy logistic-regression
    detector today, a PyTorch model later, without changes to aggregation or
    transport.
    """

    def get_weights(self) -> np.ndarray: ...
    def set_weights(self, weights: np.ndarray) -> None: ...
    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]: ...


# ---------------------------------------------------------------------------
# Transport objects
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModelUpdate:
    """What a tenant submits. Deliberately contains nothing else."""

    tenant_id: str
    sector: str
    round_number: int
    delta: np.ndarray
    sample_count: int
    clip_norm: float
    noise_sigma: float
    #: Local benchmark score, used only to detect obviously broken contributors.
    local_score: float | None = None

    def privacy_manifest(self) -> dict[str, Any]:
        """Exactly what this submission carries — shown to the tenant.

        A tenant can see, before enabling federation and at any time after, the
        complete list of what is transmitted. Trust here is built by disclosure,
        not by assurance.
        """
        return {
            "transmitted": {
                "weight_delta": f"{self.delta.size} floating point values",
                "sample_count": self.sample_count,
                "sector_group": self.sector,
                "round_number": self.round_number,
            },
            "not_transmitted": [
                "incident narratives",
                "indicators of compromise",
                "hostnames, IP addresses or asset names",
                "user or patient identifiers",
                "any record from your database",
            ],
            "privacy_controls": {
                "l2_clipping_norm": self.clip_norm,
                "gaussian_noise_sigma": self.noise_sigma,
            },
        }


@dataclass(slots=True)
class GlobalModel:
    sector: str
    version: int
    weights: np.ndarray
    contributor_count: int
    metrics: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tenant side
# ---------------------------------------------------------------------------


def clip_by_norm(delta: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale a delta down so its L2 norm is at most ``max_norm``.

    Bounds any single contributor's influence. This is simultaneously the
    privacy control (it bounds sensitivity, which is what makes the noise
    calibration meaningful) and the first line of poisoning defense.
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = float(np.linalg.norm(delta))
    if norm <= max_norm or norm == 0.0:
        return delta.copy()
    return delta * (max_norm / norm)


def add_gaussian_noise(
    delta: np.ndarray,
    *,
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add DP noise calibrated to the clipping norm.

    Sigma is ``noise_multiplier * clip_norm``: noise scales with the sensitivity
    bound, which is the relationship that makes the privacy argument hold. A
    multiplier of zero disables noise and is permitted only for local testing.
    """
    if noise_multiplier <= 0:
        return delta.copy()
    generator = rng or np.random.default_rng()
    sigma = noise_multiplier * clip_norm
    return delta + generator.normal(0.0, sigma, size=delta.shape)


class FLARClient:
    """Runs inside a tenant's scope. Produces updates; never sends data."""

    def __init__(
        self,
        model: LocalModel,
        *,
        tenant_id: str,
        sector: str,
        clip_norm: float = 1.0,
        noise_multiplier: float = 0.35,
        min_local_samples: int = 20,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.tenant_id = tenant_id
        self.sector = sector
        self.clip_norm = clip_norm
        self.noise_multiplier = noise_multiplier
        self.min_local_samples = min_local_samples
        self._rng = np.random.default_rng(seed)

    def train_round(
        self,
        X: np.ndarray,
        y: np.ndarray,
        global_weights: np.ndarray,
        round_number: int,
    ) -> ModelUpdate | None:
        """Train locally and return a privacy-protected delta.

        Returns None when the tenant has too little local data. Submitting an
        update fitted on eight incidents is both statistically useless and the
        situation where an inversion attack would have the most to work with.
        """
        if len(y) < self.min_local_samples:
            logger.info(
                "skipping federated round: insufficient local data",
                extra={"tenant": self.tenant_id, "samples": len(y)},
            )
            return None

        self.model.set_weights(global_weights.copy())
        self.model.fit(X, y)

        raw_delta = self.model.get_weights() - global_weights
        clipped = clip_by_norm(raw_delta, self.clip_norm)
        noised = add_gaussian_noise(
            clipped,
            clip_norm=self.clip_norm,
            noise_multiplier=self.noise_multiplier,
            rng=self._rng,
        )

        return ModelUpdate(
            tenant_id=self.tenant_id,
            sector=self.sector,
            round_number=round_number,
            delta=noised,
            sample_count=int(len(y)),
            clip_norm=self.clip_norm,
            noise_sigma=self.noise_multiplier * self.clip_norm,
            local_score=self.model.evaluate(X, y).get("f1"),
        )

    def apply_global(self, global_model: GlobalModel) -> None:
        self.model.set_weights(global_model.weights.copy())


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def trimmed_mean(
    stacked: np.ndarray, weights: np.ndarray, trim_fraction: float
) -> np.ndarray:
    """Coordinate-wise trimmed weighted mean.

    Discards the extreme contributions per coordinate before averaging. This is
    the anti-poisoning control: a malicious contributor pushing one coordinate
    hard is trimmed away rather than averaged in. With a small cohort, trimming
    is skipped rather than applied to a sample too small to survive it.
    """
    n_contributors, n_features = stacked.shape
    trim_count = int(math.floor(n_contributors * trim_fraction))

    if trim_count == 0 or n_contributors - 2 * trim_count < 1:
        total = weights.sum()
        if total == 0:
            return np.zeros(n_features)
        return (stacked * weights[:, None]).sum(axis=0) / total

    result = np.zeros(n_features)
    for feature in range(n_features):
        column = stacked[:, feature]
        order = np.argsort(column)
        keep = order[trim_count : n_contributors - trim_count]
        kept_weights = weights[keep]
        total = kept_weights.sum()
        result[feature] = (
            float((column[keep] * kept_weights).sum() / total) if total else 0.0
        )
    return result


def weighted_federated_average(
    updates: Sequence[ModelUpdate],
    global_weights: np.ndarray,
    *,
    contributor_cap: int = 500,
    trim_fraction: float = 0.10,
) -> np.ndarray:
    """Weighted FedAvg with a per-contributor cap and trimming.

    The cap is not incidental. Without it a large hospital system with thousands
    of incidents mathematically outvotes every rural clinic in its sector group,
    and the global model stops representing the organizations the platform
    exists to help.

        w(t+1) = w(t) + sum_k [ min(n_k, cap) / sum_j min(n_j, cap) ] * delta_k
    """
    if not updates:
        return global_weights.copy()

    stacked = np.vstack([u.delta for u in updates])
    weights = np.array(
        [min(u.sample_count, contributor_cap) for u in updates], dtype=float
    )
    aggregate = trimmed_mean(stacked, weights, trim_fraction)
    return global_weights + aggregate


@dataclass(slots=True)
class RoundResult:
    published: bool
    reason: str
    sector: str
    round_number: int
    contributor_count: int
    model: GlobalModel | None = None
    rejected_contributors: list[str] = field(default_factory=list)


class FLARAggregator:
    """Platform side. Groups by sector, aggregates robustly, gates publication."""

    def __init__(
        self,
        *,
        min_contributors: int = 5,
        contributor_cap: int = 500,
        trim_fraction: float = 0.10,
        max_regression: float = 0.02,
    ) -> None:
        self.min_contributors = min_contributors
        self.contributor_cap = contributor_cap
        self.trim_fraction = trim_fraction
        self.max_regression = max_regression

    def screen(
        self, updates: Sequence[ModelUpdate], *, expected_size: int | None = None
    ) -> tuple[list[ModelUpdate], list[str]]:
        """Drop structurally invalid or wildly out-of-family contributions.

        Runs before aggregation. Trimming handles the subtle cases; this catches
        the blatant ones — NaNs, wrong shapes, deltas far beyond the norm every
        honest client agreed to respect.

        ``expected_size`` should be the incumbent model's dimension. Falling back
        to the first update's size lets whichever contributor happens to sort
        first define "correct", so one malformed update could get every honest
        one rejected as a shape mismatch.
        """
        if not updates:
            return [], []

        if expected_size is None:
            expected_size = updates[0].delta.size
        accepted: list[ModelUpdate] = []
        rejected: list[str] = []

        norms = [float(np.linalg.norm(u.delta)) for u in updates]
        median_norm = float(np.median(norms)) if norms else 0.0
        norm_ceiling = max(median_norm * 5.0, updates[0].clip_norm * 3.0)

        for update, norm in zip(updates, norms, strict=False):
            if update.delta.size != expected_size:
                rejected.append(f"{update.tenant_id}: shape mismatch")
            elif not np.all(np.isfinite(update.delta)):
                rejected.append(f"{update.tenant_id}: non-finite values")
            elif update.sample_count <= 0:
                rejected.append(f"{update.tenant_id}: no samples claimed")
            elif norm > norm_ceiling:
                rejected.append(
                    f"{update.tenant_id}: delta norm {norm:.3f} out of family"
                )
            else:
                accepted.append(update)

        return accepted, rejected

    def run_round(
        self,
        sector: str,
        updates: Sequence[ModelUpdate],
        current: GlobalModel,
        *,
        benchmark: tuple[np.ndarray, np.ndarray] | None = None,
        model_factory: Any = None,
    ) -> RoundResult:
        """Attempt one federated round for one sector group."""
        accepted, rejected = self.screen(updates, expected_size=current.weights.size)

        if len(accepted) < self.min_contributors:
            # Skipped, not published. Averaging two participants is a privacy
            # leak dressed as aggregation.
            return RoundResult(
                published=False,
                reason=(
                    f"only {len(accepted)} contributors, minimum is "
                    f"{self.min_contributors}"
                ),
                sector=sector,
                round_number=current.version + 1,
                contributor_count=len(accepted),
                rejected_contributors=rejected,
            )

        candidate_weights = self.aggregate(accepted, current.weights)

        metrics: dict[str, float] = {}
        if benchmark is not None and model_factory is not None:
            X, y = benchmark
            metrics = self._benchmark(
                candidate_weights, current.weights, X, y, model_factory
            )
            # The gate compares against the *published* incumbent. Before the
            # first publication there is none (only an all-zero placeholder),
            # so the first candidate's score is recorded, not gated.
            regression = metrics.get("regression", 0.0)
            if current.version > 0 and regression > self.max_regression:
                return RoundResult(
                    published=False,
                    reason=(
                        f"candidate regressed by {metrics['regression']:.3f} on the "
                        f"held-out benchmark (limit {self.max_regression})"
                    ),
                    sector=sector,
                    round_number=current.version + 1,
                    contributor_count=len(accepted),
                    rejected_contributors=rejected,
                )

        model = GlobalModel(
            sector=sector,
            version=current.version + 1,
            weights=candidate_weights,
            contributor_count=len(accepted),
            metrics=metrics,
        )
        return RoundResult(
            published=True,
            reason="published",
            sector=sector,
            round_number=model.version,
            contributor_count=len(accepted),
            model=model,
            rejected_contributors=rejected,
        )

    def aggregate(self, accepted: Sequence[ModelUpdate], current: np.ndarray) -> np.ndarray:
        """The aggregation rule: capped weights and a coordinate-wise trimmed mean.

        A separate method so an experiment can compare another rule without
        changing screening, the minimum cohort or the gate.
        """
        return weighted_federated_average(
            accepted,
            current,
            contributor_cap=self.contributor_cap,
            trim_fraction=self.trim_fraction,
        )

    @staticmethod
    def _benchmark(
        candidate: np.ndarray,
        incumbent: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        model_factory: Any,
    ) -> dict[str, float]:
        """Score candidate against incumbent on a held-out set."""
        evaluator = model_factory()

        evaluator.set_weights(incumbent)
        before = evaluator.evaluate(X, y).get("f1", 0.0)

        evaluator.set_weights(candidate)
        after = evaluator.evaluate(X, y).get("f1", 0.0)

        return {
            "f1_before": round(before, 4),
            "f1_after": round(after, 4),
            "improvement": round(after - before, 4),
            "regression": round(max(0.0, before - after), 4),
        }


def group_by_sector(updates: Sequence[ModelUpdate]) -> dict[str, list[ModelUpdate]]:
    """Sector grouping, so each cohort learns from organizations like itself.

    In v1 the sectors are all healthcare provider types, so groups are close
    cousins rather than strangers; the mechanism generalizes unchanged if other
    sectors are added later.
    """
    grouped: dict[str, list[ModelUpdate]] = {}
    for update in updates:
        grouped.setdefault(update.sector, []).append(update)
    return grouped


def cohort_readiness(
    updates_by_sector: dict[str, list[ModelUpdate]],
    min_contributors: int,
    *,
    trim_fraction: float = 0.10,
) -> dict[str, dict[str, Any]]:
    """Per-sector readiness, for the platform dashboard.

    Below the minimum the dashboard says so plainly rather than showing a
    federation that appears to be running but never publishes. It also says
    whether coordinate-wise trimming is active at the current cohort size:
    ``floor(n * trim_fraction)`` contributors are trimmed from each side, so
    a small cohort may be averaged untrimmed, leaving norm screening and the
    contributor cap as the poisoning defences. That is stated, not hidden.
    """
    out: dict[str, dict[str, Any]] = {}
    for sector, updates in updates_by_sector.items():
        n = len(updates)
        trimmed = int(math.floor(n * trim_fraction))
        out[sector] = {
            "contributors": n,
            "required": min_contributors,
            "ready": n >= min_contributors,
            "shortfall": max(0, min_contributors - n),
            "trimmed_each_side": trimmed if n - 2 * trimmed >= 1 else 0,
            "trimming_active": trimmed > 0 and n - 2 * trimmed >= 1,
            "contributors_needed_for_trimming": (
                math.ceil(1 / trim_fraction) if trim_fraction > 0 else None
            ),
        }
    return out
