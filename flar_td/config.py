"""Federation settings.

The keys, defaults and permitted ranges match the ``flar.*`` entries of the
platform this module was extracted from, so a result produced here describes
the same configuration that runs in production.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

#: (minimum, maximum) for each numeric setting. ``noise_multiplier`` allows up
#: to 64 (the platform caps it at 5) so the privacy/utility sweep can reach the
#: noise levels that a small formal epsilon requires.
_RANGES: dict[str, tuple[float, float]] = {
    "clip_norm": (0.1, 10.0),
    "noise_multiplier": (0.0, 64.0),
    "min_local_samples": (5, 1000),
    "min_contributors": (3, 100),
    "contributor_weight_cap": (10, 10**9),
    "trim_fraction": (0.0, 0.4),
    "max_regression": (0.0, 0.5),
    "model_pull_seconds": (5, 86400),
}


@dataclass(frozen=True, slots=True)
class FlarConfig:
    """One federation's policy. Every participant and the coordinator share it.

    The coordinator refuses an update whose declared ``clip_norm`` or
    ``noise_multiplier`` differs from its own, so a participant cannot quietly
    contribute with weaker privacy than the federation agreed to.
    """

    #: L2 bound on one contribution. Also the sensitivity unit for the noise.
    clip_norm: float = 1.0
    #: Gaussian noise standard deviation as a multiple of ``clip_norm``.
    noise_multiplier: float = 0.35
    #: A participant with fewer resolved incidents does not contribute.
    min_local_samples: int = 20
    #: A round with fewer accepted contributors publishes nothing.
    min_contributors: int = 5
    #: Ceiling on one contributor's aggregation weight (its sample count).
    contributor_weight_cap: int = 500
    #: Fraction trimmed from each end, per coordinate.
    trim_fraction: float = 0.10
    #: Largest F1 drop on the benchmark a candidate may show and still publish.
    max_regression: float = 0.02
    #: How often a participant checks for a newer model.
    model_pull_seconds: int = 300

    def __post_init__(self) -> None:
        for name, (low, high) in _RANGES.items():
            value = getattr(self, name)
            if not low <= value <= high:
                raise ValueError(f"{name}={value} is outside [{low}, {high}]")

    def with_(self, **changes: Any) -> FlarConfig:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlarConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path | None) -> FlarConfig:
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
