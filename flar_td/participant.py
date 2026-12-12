"""One organization's side of the federation.

A participant reads only its own store, trains on its own resolved incidents,
and talks to the coordinator through a ``Transport``. What it sends is built
here and nowhere else, so this file is the complete answer to "what leaves
the organization".
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import numpy as np

from flar_td.config import FlarConfig
from flar_td.core import FLARClient
from flar_td.detector import FEATURE_NAMES, N_FEATURES, ThreatDetector
from flar_td.privacy import coordinator_view
from flar_td.records import Record, feature_row, labelled_count, prior_counts, training_set
from flar_td.storage import ParticipantStore

logger = logging.getLogger(__name__)


class Transport(Protocol):
    """How a participant reaches the coordinator. The identity behind every
    call is the transport's credential; no method takes a tenant id."""

    def open_round(self) -> dict[str, Any]: ...
    def submit(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def latest(self, have_version: int) -> dict[str, Any] | None: ...


class Participant:
    def __init__(
        self,
        name: str,
        store: ParticipantStore,
        transport: Transport,
        config: FlarConfig | None = None,
        *,
        seed: int | None = None,
        detector_factory: Any = ThreatDetector,
    ) -> None:
        self.name = name
        self.store = store
        self.transport = transport
        self.config = config or FlarConfig()
        self._rng_seed = seed
        self._detector_factory = detector_factory
        self._records: list[Record] | None = None
        self._xy: tuple[np.ndarray, np.ndarray] | None = None

    # -- data -------------------------------------------------------------------

    def records(self) -> list[Record]:
        if self._records is None:
            self._records = self.store.records()
        return self._records

    def training_set(self) -> tuple[np.ndarray, np.ndarray]:
        if self._xy is None:
            self._xy = training_set(self.records())
        return self._xy

    def invalidate(self) -> None:
        """Call after new records are loaded."""
        self._records = None
        self._xy = None

    # -- the two things a participant does -------------------------------------

    def sync(self) -> dict[str, Any]:
        """Apply the sector's newest model if it is newer than the applied one."""
        state = self.store.get_state()
        have = int(state.get("applied_version", 0))
        model = self.transport.latest(have)
        if model is None:
            return {"pulled": False, "version": have}
        if list(model["feature_names"]) != list(FEATURE_NAMES):
            raise RuntimeError(
                "the published model uses a different feature set; refusing to apply it"
            )
        weights = np.array(model["weights"], dtype=float)
        X, y = self.training_set()
        metrics: dict[str, float] = {}
        if len(y):
            detector = self._detector_factory()
            detector.set_weights(weights)
            metrics = detector.evaluate(X, y)
        self.store.set_state(
            applied_version=int(model["version"]),
            active_weights=weights.tolist(),
            local_metrics=metrics,
            feature_means=X.mean(axis=0).round(6).tolist() if len(y) else None,
        )
        return {"pulled": True, "version": int(model["version"]), "local_metrics": metrics}

    def contribute(self) -> dict[str, Any]:
        """Train on local resolved incidents and submit to the open round."""
        open_round = self.transport.open_round()
        key = [open_round["round"], open_round["attempt"]]
        state = self.store.get_state()
        if state.get("last_submitted") == key:
            return {"skipped": "already contributed to the open round", "round": key[0]}

        X, y = self.training_set()
        if len(y) < self.config.min_local_samples:
            return self._skip(f"{len(y)} resolved incidents; {self.config.min_local_samples} needed")
        if len(set(y.tolist())) < 2:
            return self._skip("resolved incidents are all one kind; nothing to learn")

        # Train from the model this round builds on. Pull first so it is current.
        self.sync()
        state = self.store.get_state()
        base_version = open_round["round"] - 1
        if int(state.get("applied_version", 0)) == base_version and state.get("active_weights"):
            global_weights = np.array(state["active_weights"], dtype=float)
        elif base_version == 0:
            global_weights = np.zeros(N_FEATURES)
        else:
            return self._skip("could not obtain the model this round builds on")

        releases = int(state.get("releases", 0))
        client = FLARClient(
            self._detector_factory(),
            tenant_id=self.name,
            sector=open_round["sector"],
            clip_norm=self.config.clip_norm,
            noise_multiplier=self.config.noise_multiplier,
            min_local_samples=self.config.min_local_samples,
            seed=None if self._rng_seed is None else self._rng_seed + 7919 * (releases + 1),
        )
        update = client.train_round(X, y, global_weights, open_round["round"])
        if update is None:
            return self._skip("insufficient local data")
        # The ceiling an honest claim cannot exceed. The coordinator cannot
        # check this (it has no records), so the participant enforces it.
        if update.sample_count > labelled_count(self.records()):
            raise RuntimeError("sample count exceeds resolved incidents")

        payload = {
            "round": open_round["round"],
            "attempt": open_round["attempt"],
            "delta": [float(v) for v in update.delta],
            "sample_count": update.sample_count,
            "clip_norm": self.config.clip_norm,
            "noise_multiplier": self.config.noise_multiplier,
        }
        receipt = self.transport.submit(payload)
        self.store.set_state(
            last_submitted=key,
            releases=releases + 1,
            last_skip_reason=None,
        )
        logger.info("contributed", extra={"participant": self.name, "round": key[0], "attempt": key[1]})
        return {"contributed": True, "round": key[0], "attempt": key[1],
                "samples": update.sample_count, "receipt": receipt}

    # -- using the model ----------------------------------------------------------

    def score(self, record: Record, *, top_k: int = 4) -> dict[str, Any] | None:
        """The applied model's view of one incident, with exact linear Shapley
        contributions against this organization's typical resolved incident."""
        state = self.store.get_state()
        if not state.get("active_weights"):
            return None
        detector = self._detector_factory()
        detector.set_weights(np.array(state["active_weights"], dtype=float))
        priors = prior_counts([*self.records(), record])
        row = feature_row(record, prior_incidents_30d=priors[record["id"]])
        baseline = np.array(state["feature_means"]) if state.get("feature_means") else None
        return {
            "probability": round(float(detector.predict_proba(row[None, :])[0]), 4),
            "model_version": int(state.get("applied_version", 0)),
            "top_factors": detector.explain(row, top_k=top_k, baseline=baseline),
        }

    def privacy_report(self, delta: float = 1e-5) -> dict[str, Any]:
        """This participant's cumulative guarantee against the coordinator."""
        releases = int(self.store.get_state().get("releases", 0))
        if releases == 0:
            return {"releases": 0, "epsilon": 0.0, "delta": delta}
        return coordinator_view(self.config.noise_multiplier, releases, delta).as_dict()

    def _skip(self, reason: str) -> dict[str, Any]:
        self.store.set_state(last_skip_reason=reason)
        return {"skipped": reason}
