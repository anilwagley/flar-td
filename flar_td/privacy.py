"""Formal privacy accounting for FLAR-TD contributions.

What is being protected, and from whom
--------------------------------------
Each participant clips its weight delta to L2 norm ``C`` and adds Gaussian
noise with standard deviation ``z * C`` *before* the update leaves its
premises. The released object is therefore the Gaussian mechanism applied to
the clipped delta.

The neighbouring relation is **replace-one-participant**: two federations are
neighbours if one participant's entire local dataset is replaced by any other.
Under that relation, one participant's clipped delta can move anywhere inside
the ball of radius ``C``, so the L2 sensitivity is ``2C``. Protection at the
participant level implies protection for every incident the participant holds,
because changing one incident is a special case of changing the dataset.
Add/remove adjacency is not used: whether an organization took part in a round
is visible to the coordinator by construction.

Two observers are analysed:

``coordinator``
    Sees every individual update. Each submission is a Gaussian mechanism with
    sensitivity ``2C`` and noise ``zC``. In the Gaussian-DP sense of Dong, Roth
    and Su this is ``mu = 2 / z``. This is the view to quote, because it
    assumes nothing about the coordinator's honesty.

``published``
    Sees only the published global models. With normalised aggregation weights
    ``p_j``, an untrimmed weighted mean has sensitivity ``2C p_k`` to
    participant ``k`` and noise of standard deviation
    ``zC * sqrt(sum_j p_j^2)``, so ``mu_k = 2 p_k / (z sqrt(sum_j p_j^2))``.
    This view assumes an honest coordinator, holds only while trimming is
    inactive (a trimmed mean is not a linear Gaussian mechanism), and treats
    the aggregation weights as public. Because a published model is a
    post-processing of the updates, it can never be *less* private than the
    coordinator view.

Composition
-----------
The Gaussian mechanism composes exactly in Gaussian DP: ``T`` releases at
``mu`` each give ``sqrt(T) * mu`` (Dong, Roth and Su 2019). ``T``
counts *submissions*, not published versions: a round whose candidate is
rejected by the benchmark gate is retried with fresh noise, and that retry is
another release. Conversion to (epsilon, delta) uses the exact duality
``delta(eps) = Phi(-eps/mu + mu/2) - e^eps * Phi(-eps/mu - mu/2)``.

An Rényi-DP bound (Mironov 2017) is provided as an independent,
looser cross-check; the tests assert it never undercuts the exact value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Default target delta, well below 1 / (number of participants).
DEFAULT_DELTA = 1e-5


def _phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def gdp_mu_per_release(noise_multiplier: float) -> float:
    """``mu`` of one submission, coordinator view (sensitivity ``2C``)."""
    if noise_multiplier <= 0:
        return math.inf
    return 2.0 / noise_multiplier


def gdp_mu_published(noise_multiplier: float, weights: Sequence[float], k: int) -> float:
    """``mu`` of one published model with respect to participant ``k``.

    Valid only for an untrimmed weighted mean and an honest coordinator.
    """
    if noise_multiplier <= 0:
        return math.inf
    w = np.asarray(weights, dtype=float)
    p = w / w.sum()
    return 2.0 * float(p[k]) / (noise_multiplier * math.sqrt(float((p**2).sum())))


def compose(mu: float, releases: int) -> float:
    """Exact Gaussian-DP composition of ``releases`` identical mechanisms."""
    return math.sqrt(releases) * mu


def delta_for_epsilon(mu: float, epsilon: float) -> float:
    """The smallest delta at which a mu-GDP mechanism is (epsilon, delta)-DP."""
    if math.isinf(mu):
        return 1.0
    a = -epsilon / mu + mu / 2.0
    b = -epsilon / mu - mu / 2.0
    # e^eps * Phi(b) computed in log space; Phi(b) underflows long before
    # e^eps overflows matters.
    tail = _phi(b)
    second = math.exp(epsilon + math.log(tail)) if tail > 0 else 0.0
    return max(0.0, _phi(a) - second)


def epsilon_for_delta(mu: float, delta: float = DEFAULT_DELTA) -> float:
    """Exact epsilon of a mu-GDP mechanism at the given delta (bisection)."""
    if math.isinf(mu):
        return math.inf
    if mu == 0.0:
        return 0.0
    if delta_for_epsilon(mu, 0.0) <= delta:
        return 0.0
    low, high = 0.0, 1.0
    while delta_for_epsilon(mu, high) > delta:
        high *= 2.0
        if high > 1e6:
            return math.inf
    for _ in range(200):
        mid = (low + high) / 2.0
        if delta_for_epsilon(mu, mid) > delta:
            low = mid
        else:
            high = mid
    return high


def rdp_epsilon(mu: float, delta: float = DEFAULT_DELTA) -> float:
    """Rényi-DP upper bound on epsilon for a Gaussian mechanism with total
    ``mu`` (``rdp(alpha) = alpha * mu^2 / 2``), converted with the improved
    bound of Balle et al. (2020). Always at least the exact value."""
    if math.isinf(mu):
        return math.inf
    best = math.inf
    for alpha in np.concatenate([np.linspace(1.01, 10, 400), np.geomspace(10, 5000, 400)]):
        rdp = alpha * mu * mu / 2.0
        eps = (
            rdp
            + math.log((alpha - 1) / alpha)
            - (math.log(delta) + math.log(alpha)) / (alpha - 1)
        )
        best = min(best, eps)
    return float(max(0.0, best))


def noise_for_epsilon(
    target_epsilon: float, releases: int, delta: float = DEFAULT_DELTA
) -> float:
    """Smallest noise multiplier whose coordinator-view epsilon after
    ``releases`` submissions is at most ``target_epsilon``."""
    low, high = 1e-3, 1.0
    while epsilon_for_delta(compose(gdp_mu_per_release(high), releases), delta) > target_epsilon:
        high *= 2.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if epsilon_for_delta(compose(gdp_mu_per_release(mid), releases), delta) > target_epsilon:
            low = mid
        else:
            high = mid
    return high


@dataclass(frozen=True, slots=True)
class PrivacyReport:
    noise_multiplier: float
    releases: int
    delta: float
    mu_per_release: float
    mu_total: float
    epsilon: float
    epsilon_rdp_bound: float

    def as_dict(self) -> dict[str, float]:
        return {
            "noise_multiplier": self.noise_multiplier,
            "releases": self.releases,
            "delta": self.delta,
            "mu_per_release": self.mu_per_release,
            "mu_total": self.mu_total,
            "epsilon": self.epsilon,
            "epsilon_rdp_bound": self.epsilon_rdp_bound,
        }


def coordinator_view(
    noise_multiplier: float, releases: int, delta: float = DEFAULT_DELTA
) -> PrivacyReport:
    """Participant-level guarantee against the coordinator, after ``releases``
    submissions by that participant."""
    mu = gdp_mu_per_release(noise_multiplier)
    total = compose(mu, releases)
    return PrivacyReport(
        noise_multiplier=noise_multiplier,
        releases=releases,
        delta=delta,
        mu_per_release=mu,
        mu_total=total,
        epsilon=epsilon_for_delta(total, delta),
        epsilon_rdp_bound=rdp_epsilon(total, delta),
    )


def published_view(
    noise_multiplier: float,
    releases: int,
    weights: Sequence[float],
    k: int,
    delta: float = DEFAULT_DELTA,
) -> PrivacyReport:
    """Participant ``k``'s guarantee against a reader of published models only,
    assuming equal aggregation weights across rounds and no trimming."""
    mu = gdp_mu_published(noise_multiplier, weights, k)
    total = compose(mu, releases)
    return PrivacyReport(
        noise_multiplier=noise_multiplier,
        releases=releases,
        delta=delta,
        mu_per_release=mu,
        mu_total=total,
        epsilon=epsilon_for_delta(total, delta),
        epsilon_rdp_bound=rdp_epsilon(total, delta),
    )
