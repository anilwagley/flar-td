"""The privacy accountant is checked against an independent computation, not
against itself."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flar_td import privacy


def _delta_by_integration(mu: float, epsilon: float) -> float:
    """delta(eps) = E[(1 - e^(eps - L))_+] for the privacy loss L ~ N(mu^2/2, mu^2)
    of a mu-GDP Gaussian mechanism, by numerical integration."""
    grid = np.linspace(mu * mu / 2 - 14 * mu, mu * mu / 2 + 14 * mu, 400_001)
    pdf = np.exp(-((grid - mu * mu / 2) ** 2) / (2 * mu * mu)) / (mu * math.sqrt(2 * math.pi))
    return float(np.trapezoid(np.clip(1 - np.exp(epsilon - grid), 0, None) * pdf, grid))


@pytest.mark.parametrize("mu", [0.3, 1.0, 2.5, 6.0])
def test_exact_epsilon_matches_numerical_integration(mu):
    epsilon = privacy.epsilon_for_delta(mu, 1e-5)
    assert _delta_by_integration(mu, epsilon) == pytest.approx(1e-5, rel=1e-3)


def test_rdp_bound_never_undercuts_the_exact_value():
    for z in (0.35, 1.0, 4.0, 16.0):
        for releases in (1, 10, 50):
            report = privacy.coordinator_view(z, releases)
            assert report.epsilon_rdp_bound >= report.epsilon - 1e-9


def test_composition_is_sqrt_of_releases():
    assert privacy.compose(2.0, 9) == pytest.approx(6.0)


def test_sensitivity_is_twice_the_clip_norm():
    """Replace-one adjacency: a clipped delta can move anywhere in the ball."""
    assert privacy.gdp_mu_per_release(1.0) == pytest.approx(2.0)


def test_more_noise_or_fewer_releases_is_more_private():
    assert privacy.coordinator_view(2.0, 10).epsilon < privacy.coordinator_view(1.0, 10).epsilon
    assert privacy.coordinator_view(2.0, 5).epsilon < privacy.coordinator_view(2.0, 10).epsilon


def test_no_noise_means_no_guarantee():
    assert math.isinf(privacy.coordinator_view(0.0, 1).epsilon)


def test_noise_for_epsilon_inverts_the_accountant():
    z = privacy.noise_for_epsilon(3.0, releases=20)
    assert privacy.coordinator_view(z, 20).epsilon == pytest.approx(3.0, rel=1e-3)


def test_published_view_is_never_weaker_than_the_coordinator_view():
    weights = [430, 165, 62, 36, 29]
    for k in range(len(weights)):
        published = privacy.published_view(0.35, 1, weights, k)
        assert published.mu_total <= privacy.coordinator_view(0.35, 1).mu_total + 1e-12
