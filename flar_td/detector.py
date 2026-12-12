"""The detection model.

Implements the ``LocalModel`` protocol in ``flar_td.core``, which constrains
the choice more than it first appears: federated averaging averages *weight
vectors*, so the federated model has to be one that has a weight vector.
Gradient boosting does not — an ensemble of trees cannot be meaningfully
averaged coordinate-wise across organizations. So this is regularised logistic
regression, implemented directly in NumPy.

That is not a compromise made reluctantly. For a tabular feature vector of this
size, with the sample counts a rural clinic actually produces, a linear model is
competitive, trains in milliseconds on a CPU, and has the property that matters
most here: every coefficient is a number someone can read. When the model says
an incident is high risk, `explain()` can say it was the off-hours access and
the PHI-bearing asset, not "the model said so".

The feature vector is deliberately small and behavioral. It contains no
hostnames, no addresses, no free text and nothing tenant-identifying — because
these weights are exactly what crosses the federation boundary, and the only
safe way to keep raw data out of a shared model is for it never to enter the
features in the first place.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

#: Order is part of the wire format. Federated averaging adds coordinate *i* of
#: one organization's weights to coordinate *i* of another's, so if two
#: deployments disagree about what coordinate 7 means, the global model becomes
#: nonsense in a way no error message will reveal. Append only; never reorder,
#: never delete. Retiring a feature means zeroing it and leaving the slot.
FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "indicator_match_count",
    "indicator_max_confidence",
    "kev_exposure",
    "attack_technique_count",
    "off_hours",
    "credential_event",
    "email_vector",
    "encryption_observed",
    "exfiltration_signal",
    "clinical_impact",
    "third_party",
    "device_loss",
    "asset_criticality",
    "phi_bearing_asset",
    "affected_asset_count",
    "ioc_type_diversity",
    "narrative_length_bucket",
    "reporter_is_technical",
    "prior_incidents_30d",
    "similar_incident_30d",
    "weekend",
)

N_FEATURES = len(FEATURE_NAMES)

_CRITICALITY_SCORE = {
    "life_safety": 1.0,
    "critical": 0.75,
    "important": 0.5,
    "standard": 0.25,
}


def build_features(
    *,
    intel_matches: Sequence[dict[str, Any]] = (),
    kev_exposure: bool = False,
    attack_techniques: Sequence[str] = (),
    context_signals: dict[str, bool] | None = None,
    asset_criticality: str = "standard",
    phi_bearing_asset: bool = False,
    affected_asset_count: int = 0,
    ioc_types: Sequence[str] = (),
    narrative_length: int = 0,
    reporter_is_technical: bool = False,
    prior_incidents_30d: int = 0,
    similar_incident_30d: bool = False,
    weekend: bool = False,
) -> np.ndarray:
    """Build one feature row.

    Counts are squashed rather than passed raw. An incident with 400 indicator
    matches is not 200 times more urgent than one with two, and an unsquashed
    count would let a single noisy import dominate every coefficient.
    """
    signals = context_signals or {}
    confidences = [float(m.get("confidence", 0) or 0) for m in intel_matches]

    row = np.zeros(N_FEATURES, dtype=float)
    row[0] = 1.0  # bias
    row[1] = _squash(len(intel_matches))
    row[2] = (max(confidences) / 100.0) if confidences else 0.0
    row[3] = 1.0 if kev_exposure else 0.0
    row[4] = _squash(len(attack_techniques))
    row[5] = 1.0 if signals.get("off_hours") else 0.0
    row[6] = 1.0 if signals.get("credential_event") else 0.0
    row[7] = 1.0 if signals.get("email_vector") else 0.0
    row[8] = 1.0 if signals.get("encryption_observed") else 0.0
    row[9] = 1.0 if signals.get("exfiltration_signal") else 0.0
    row[10] = 1.0 if signals.get("clinical_impact") else 0.0
    row[11] = 1.0 if signals.get("third_party") else 0.0
    row[12] = 1.0 if signals.get("device_loss") else 0.0
    row[13] = _CRITICALITY_SCORE.get(asset_criticality, 0.25)
    row[14] = 1.0 if phi_bearing_asset else 0.0
    row[15] = _squash(affected_asset_count)
    row[16] = _squash(len(set(ioc_types)))
    row[17] = min(1.0, narrative_length / 1200.0)
    row[18] = 1.0 if reporter_is_technical else 0.0
    row[19] = _squash(prior_incidents_30d)
    row[20] = 1.0 if similar_incident_30d else 0.0
    row[21] = 1.0 if weekend else 0.0
    return row


def _squash(count: int) -> float:
    """Diminishing returns on counts: 0 maps to 0 and 20 maps to 1.

    Not bounded: larger counts exceed 1, but only logarithmically (400 -> ~1.97).
    """
    return float(np.log1p(max(0, count)) / np.log1p(20))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TrainingConfig:
    learning_rate: float = 0.15
    epochs: int = 300
    l2: float = 0.01
    #: Positive-class weighting. Serious incidents are the minority class, and
    #: missing one costs incomparably more than a false alarm a human dismisses.
    positive_weight: float = 3.0


class ThreatDetector:
    """Logistic regression over the behavioral feature vector.

    Predicts whether an incident will turn out to be serious — where "serious"
    is defined by the tenant's own recorded outcomes, not by a vendor's idea of
    it. That is what makes the federated version worth having: it learns from
    what actually happened at organizations like yours.
    """

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self._w: np.ndarray = np.zeros(N_FEATURES, dtype=float)
        self.trained_samples = 0

    # -- LocalModel protocol -------------------------------------------------

    def get_weights(self) -> np.ndarray:
        return self._w.copy()

    def set_weights(self, weights: np.ndarray) -> None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (N_FEATURES,):
            raise ValueError(
                f"expected {N_FEATURES} weights, got {weights.shape}. "
                "A shape mismatch across a federation usually means two "
                "deployments are on different FEATURE_NAMES revisions."
            )
        self._w = weights.copy()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Full-batch gradient descent.

        Full batch rather than stochastic because the datasets are small enough
        that the whole thing fits comfortably in memory, and determinism is
        worth more here than speed: two runs on the same data must produce the
        same weights, or a federated round becomes impossible to debug.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or X.shape[1] != N_FEATURES:
            raise ValueError(f"X must be (n, {N_FEATURES})")
        if len(y) != len(X):
            raise ValueError("X and y lengths differ")
        if len(y) == 0:
            return

        weights = np.where(y > 0.5, self.config.positive_weight, 1.0)
        weights = weights / weights.mean()

        for _ in range(self.config.epochs):
            predictions = _sigmoid(X @ self._w)
            error = (predictions - y) * weights
            gradient = (X.T @ error) / len(y)
            gradient[1:] += self.config.l2 * self._w[1:]  # never penalise bias
            self._w -= self.config.learning_rate * gradient

        self.trained_samples = len(y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(X, dtype=float) @ self._w)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Precision, recall and F1.

        Recall is reported first deliberately. In this setting a missed serious
        incident and a false alarm are not comparable costs, and a model tuned
        on accuracy alone would look excellent while quietly missing the events
        the product exists to catch.
        """
        y = np.asarray(y, dtype=float).ravel()
        if len(y) == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

        predicted = self.predict(X)
        true_positive = float(((predicted == 1) & (y == 1)).sum())
        false_positive = float(((predicted == 1) & (y == 0)).sum())
        false_negative = float(((predicted == 0) & (y == 1)).sum())

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive)
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative)
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )

        return {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "accuracy": round(float((predicted == y).mean()), 4),
        }

    # -- Explanation ---------------------------------------------------------

    def explain(
        self, x: np.ndarray, top_k: int = 5, *, baseline: np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        """Per-feature contribution to this prediction's log-odds.

        For a linear model, the Shapley value of feature *i* relative to a
        reference population is exactly ``w_i * (x_i - baseline_i)`` (the
        quantity SHAP's linear explainer computes): exact, not sampled or
        approximated, and needing no SHAP library. ``baseline`` is the mean
        feature row of the reference population — the organization's own
        resolved incidents — so each contribution reads as "compared with a
        typical incident here". Without a baseline it is relative to an
        all-zero row.
        """
        x = np.asarray(x, dtype=float).ravel()
        reference = (
            np.zeros_like(x) if baseline is None else np.asarray(baseline, dtype=float)
        )
        contributions = self._w * (x - reference)

        order = np.argsort(-np.abs(contributions))
        out: list[dict[str, Any]] = []
        for index in order[:top_k]:
            if FEATURE_NAMES[index] == "bias" or contributions[index] == 0:
                continue
            out.append(
                {
                    "feature": FEATURE_NAMES[index],
                    "value": round(float(x[index]), 4),
                    "contribution": round(float(contributions[index]), 4),
                    "direction": "increases" if contributions[index] > 0 else "reduces",
                }
            )
        return out

    def coefficients(self) -> dict[str, float]:
        return {
            name: round(float(weight), 5)
            for name, weight in zip(FEATURE_NAMES, self._w, strict=False)
        }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Clipped so a large activation cannot overflow exp and produce a NaN that
    # then propagates silently into a federated weight update.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def new_detector() -> ThreatDetector:
    """Factory for the aggregator's benchmark evaluator."""
    return ThreatDetector()
