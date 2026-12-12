"""FLAR-TD privacy controls, robust aggregation and cohort rules.

The tests that matter here are adversarial and equity-related: a poisoned
contribution must not move the global model, and a large hospital system must
not be able to outvote every rural clinic in its sector group.
"""

import numpy as np
import pytest

from flar_td.core import (
    FLARAggregator,
    GlobalModel,
    ModelUpdate,
    add_gaussian_noise,
    clip_by_norm,
    cohort_readiness,
    group_by_sector,
    trimmed_mean,
    weighted_federated_average,
)


def _update(tenant, value, samples=100, sector="hospital", size=4):
    return ModelUpdate(tenant, sector, 1, np.full(size, value), samples, 1.0, 0.35)


class TestPrivacyControls:
    def test_clipping_enforces_norm(self):
        clipped = clip_by_norm(np.array([3.0, 4.0]), 1.0)
        assert np.linalg.norm(clipped) == pytest.approx(1.0)

    def test_clipping_leaves_small_deltas_untouched(self):
        delta = np.array([0.1, 0.1])
        assert np.allclose(clip_by_norm(delta, 1.0), delta)

    def test_noise_scales_with_clip_norm(self):
        rng = np.random.default_rng(0)
        noised = add_gaussian_noise(
            np.zeros(20000), clip_norm=1.0, noise_multiplier=0.35, rng=rng
        )
        assert 0.32 < float(noised.std()) < 0.38

    def test_zero_multiplier_disables_noise(self):
        delta = np.array([1.0, 2.0])
        assert np.allclose(
            add_gaussian_noise(delta, clip_norm=1.0, noise_multiplier=0.0), delta
        )

    def test_privacy_manifest_names_what_is_withheld(self):
        manifest = _update("t1", 0.1).privacy_manifest()
        assert "incident narratives" in manifest["not_transmitted"]
        assert "indicators of compromise" in manifest["not_transmitted"]
        assert manifest["transmitted"]["sample_count"] == 100


class TestAggregation:
    def test_honest_cohort_averages_to_contributions(self):
        updates = [_update(f"t{i}", 0.10) for i in range(6)]
        result = weighted_federated_average(updates, np.zeros(4), trim_fraction=0.0)
        assert np.allclose(result, 0.10, atol=1e-6)

    def test_trimming_limits_subtle_poisoning(self):
        honest = [_update(f"t{i}", 0.10) for i in range(6)]
        subtle = [*honest, _update("sneaky", 0.9)]
        trimmed = weighted_federated_average(subtle, np.zeros(4), trim_fraction=0.20)
        untrimmed = weighted_federated_average(subtle, np.zeros(4), trim_fraction=0.0)
        assert abs(trimmed[0] - 0.10) < abs(untrimmed[0] - 0.10)

    def test_contributor_cap_protects_small_clinics(self):
        """One large system must not mathematically outvote five clinics.

        Without the cap the global model stops representing the organizations
        the platform exists to serve, which defeats the purpose of grouping.
        """
        updates = [_update("giant", 1.0, samples=100_000)] + [
            _update(f"clinic{i}", 0.0, samples=50) for i in range(5)
        ]
        capped = weighted_federated_average(
            updates, np.zeros(4), contributor_cap=500, trim_fraction=0.0
        )
        uncapped = weighted_federated_average(
            updates, np.zeros(4), contributor_cap=10**9, trim_fraction=0.0
        )
        assert capped[0] < uncapped[0]

    def test_trimmed_mean_falls_back_on_tiny_cohorts(self):
        stacked = np.array([[1.0], [2.0], [3.0]])
        weights = np.ones(3)
        assert trimmed_mean(stacked, weights, 0.4)[0] == pytest.approx(2.0)

    def test_empty_updates_return_incumbent(self):
        incumbent = np.array([0.5, 0.5])
        assert np.allclose(weighted_federated_average([], incumbent), incumbent)


class TestScreening:
    def test_blatant_poisoner_rejected(self):
        aggregator = FLARAggregator(min_contributors=5, trim_fraction=0.20)
        updates = [_update(f"t{i}", 0.10) for i in range(6)] + [_update("evil", 50.0)]
        accepted, rejected = aggregator.screen(updates)
        assert len(accepted) == 6
        assert any("evil" in r for r in rejected)

    def test_non_finite_values_rejected(self):
        aggregator = FLARAggregator()
        bad = _update("nan", 0.1)
        bad.delta = np.array([np.nan, 0.1, 0.1, 0.1])
        accepted, rejected = aggregator.screen([_update("ok", 0.1), bad])
        assert len(accepted) == 1 and any("nan" in r for r in rejected)

    def test_shape_mismatch_rejected(self):
        aggregator = FLARAggregator()
        accepted, rejected = aggregator.screen(
            [_update("ok", 0.1, size=4), _update("wrong", 0.1, size=7)]
        )
        assert len(accepted) == 1 and any("shape" in r for r in rejected)


class TestRounds:
    def test_round_skipped_below_minimum_cohort(self):
        """Averaging a handful of participants is a privacy leak, not aggregation."""
        aggregator = FLARAggregator(min_contributors=5)
        current = GlobalModel("hospital", 3, np.zeros(4), 6)
        result = aggregator.run_round(
            "hospital", [_update(f"t{i}", 0.1) for i in range(3)], current
        )
        assert not result.published
        assert "minimum" in result.reason
        assert result.model is None

    def test_round_publishes_at_cohort_size(self):
        aggregator = FLARAggregator(min_contributors=5)
        current = GlobalModel("hospital", 3, np.zeros(4), 6)
        result = aggregator.run_round(
            "hospital", [_update(f"t{i}", 0.1) for i in range(6)], current
        )
        assert result.published and result.model.version == 4

    def test_benchmark_regression_blocks_publication(self):
        class Evaluator:
            def __init__(self):
                self._w = None

            def set_weights(self, w):
                self._w = w

            def evaluate(self, X, y):
                # Incumbent (all zeros) scores well; anything else scores badly.
                return {"f1": 0.9 if np.allclose(self._w, 0.0) else 0.4}

        aggregator = FLARAggregator(min_contributors=5, max_regression=0.02)
        current = GlobalModel("hospital", 1, np.zeros(4), 5)
        result = aggregator.run_round(
            "hospital",
            [_update(f"t{i}", 0.5) for i in range(6)],
            current,
            benchmark=(np.zeros((4, 4)), np.zeros(4)),
            model_factory=Evaluator,
        )
        assert not result.published and "regressed" in result.reason


class TestCohorts:
    def test_grouping_separates_sectors(self):
        updates = [_update("h1", 0.1), _update("r1", 0.1, sector="rural_clinic")]
        assert set(group_by_sector(updates)) == {"hospital", "rural_clinic"}

    def test_readiness_reports_shortfall_honestly(self):
        """With two participants no cohort is ready, and the dashboard must say so
        rather than showing a federation that appears live but never publishes."""
        grouped = group_by_sector([_update("h1", 0.1), _update("h2", 0.1)])
        readiness = cohort_readiness(grouped, min_contributors=5)
        assert readiness["hospital"]["ready"] is False
        assert readiness["hospital"]["shortfall"] == 3
