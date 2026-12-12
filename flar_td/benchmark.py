"""The held-out benchmark that gates FLAR-TD publication.

A candidate global model is published only if it does not score materially
worse than the current one on this set (``flar.max_regression``, F1).

**What it is.** A platform-curated, *synthetic* data set: feature rows drawn
from documented distributions and labelled by documented rules about what makes
a healthcare incident serious (encryption, exfiltration, clinical systems,
known-exploited vulnerabilities, life-safety assets), with label noise so a
model cannot score perfectly by memorising the rules. It contains no tenant
data at all — no organization's incidents are ever pooled to build it — which
is what lets the platform hold a benchmark without breaking the rule that
records never leave a tenant.

**What it is not.** It is not a measure of real-world detection accuracy.
It answers one narrow question: "did this round make the model worse at the
patterns everyone agrees are serious?" — a guard against a poisoned or broken
round, not evidence of accuracy. Real accuracy is measured separately, against
held-out resolved incidents inside each tenant, and only that number should
ever be quoted as performance.

Versioned: a change to the generator is a new version, and the version is
recorded with every round's metrics so results stay comparable.
"""

from __future__ import annotations

import numpy as np

from flar_td.detector import build_features

BENCHMARK_VERSION = "synthetic-v1"
_SIGNALS = (
    "off_hours",
    "credential_event",
    "email_vector",
    "encryption_observed",
    "exfiltration_signal",
    "clinical_impact",
    "third_party",
    "device_loss",
)
_CRITICALITY = ("standard", "important", "critical", "life_safety")


def synthetic_benchmark(n: int = 600, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (same ``n`` and ``seed`` -> same set)."""
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for _ in range(n):
        signals = {
            name: bool(rng.random() < p)
            for name, p in zip(
                _SIGNALS, (0.25, 0.30, 0.40, 0.12, 0.08, 0.15, 0.10, 0.06), strict=False
            )
        }
        criticality = _CRITICALITY[int(rng.choice(4, p=[0.5, 0.25, 0.15, 0.10]))]
        kev = bool(rng.random() < 0.08)
        matches = int(rng.poisson(0.7))
        phi_asset = bool(rng.random() < 0.3)

        serious = (
            signals["encryption_observed"]
            or signals["exfiltration_signal"]
            or (signals["clinical_impact"] and criticality in ("critical", "life_safety"))
            or kev
            or (matches >= 2 and phi_asset)
        )
        if rng.random() < 0.08:  # label noise: real outcomes are not rule-perfect
            serious = not serious

        rows.append(
            build_features(
                intel_matches=[
                    {"confidence": int(rng.integers(40, 100))} for _ in range(matches)
                ],
                kev_exposure=kev,
                attack_techniques=["T1566"] * int(rng.integers(0, 3)),
                context_signals=signals,
                asset_criticality=criticality,
                phi_bearing_asset=phi_asset,
                affected_asset_count=int(rng.integers(0, 4)),
                ioc_types=["domain", "ipv4"][: int(rng.integers(0, 3))],
                narrative_length=int(rng.integers(40, 1500)),
                reporter_is_technical=bool(rng.random() < 0.4),
                prior_incidents_30d=int(rng.poisson(1.0)),
                similar_incident_30d=bool(rng.random() < 0.1),
                weekend=bool(rng.random() < 0.28),
            )
        )
        labels.append(1 if serious else 0)
    return np.vstack(rows), np.array(labels, dtype=float)
