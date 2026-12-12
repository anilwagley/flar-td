"""The coordinator: enrolment, contribution intake, rounds, publication, rollback.

It never sees a record. It receives ``ModelUpdate`` payloads, which carry a
weight delta, a sample count and the privacy parameters the participant
applied, and it publishes global models.

Round state machine, per sector::

    open round r = (latest version + 1), attempt a
      collect updates for (r, a)
      run_round:
        fewer than min_contributors accepted  -> WAITING   (updates stay pending)
        candidate regresses on the benchmark  -> REJECTED  (updates discarded,
                                                            attempt a + 1 opens)
        otherwise                             -> PUBLISHED (version r, attempt 1)
      rollback to version v                   -> version (latest + 1) re-issues v

A rejected attempt is retried with fresh contributions rather than re-run on
the same ones. Re-running would reproduce the same candidate and the same
rejection, and the round would never advance. Each retry is another release
of every participant's data, which the privacy accounting counts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from flar_td.benchmark import BENCHMARK_VERSION, synthetic_benchmark
from flar_td.config import FlarConfig
from flar_td.core import FLARAggregator, GlobalModel, ModelUpdate, cohort_readiness
from flar_td.detector import FEATURE_NAMES, N_FEATURES, new_detector
from flar_td.storage import CoordinatorStore

#: Exactly the keys an update may carry. Anything else is refused, so a
#: participant cannot add a field and have it stored.
UPDATE_KEYS = frozenset(
    {"round", "attempt", "delta", "sample_count", "clip_norm", "noise_multiplier"}
)


class Refused(Exception):
    """The request was understood and refused. ``status`` is an HTTP code."""

    def __init__(self, reason: str, status: int = 422) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


@dataclass(frozen=True, slots=True)
class Identity:
    """Who is calling, established from the bearer token alone."""

    tenant_id: str
    sector: str


class Coordinator:
    def __init__(
        self,
        store: CoordinatorStore,
        config: FlarConfig | None = None,
        *,
        benchmark: tuple[np.ndarray, np.ndarray] | None = None,
        gate: bool = True,
    ) -> None:
        self.store = store
        self.config = config or FlarConfig()
        self.aggregator = FLARAggregator(
            min_contributors=self.config.min_contributors,
            contributor_cap=self.config.contributor_weight_cap,
            trim_fraction=self.config.trim_fraction,
            max_regression=self.config.max_regression,
        )
        self.benchmark = benchmark if benchmark is not None else synthetic_benchmark()
        self.gate = gate

    # -- identity ------------------------------------------------------------

    def authenticate(self, token: str | None) -> Identity:
        row = self.store.participant_for_token(token) if token else None
        if row is None:
            raise Refused("unknown or missing participant token", status=401)
        return Identity(tenant_id=row["tenant_id"], sector=row["sector"])

    # -- participant-facing --------------------------------------------------

    def open_round(self, who: Identity) -> dict[str, Any]:
        return {
            "sector": who.sector,
            "round": self.store.max_version(who.sector) + 1,
            "attempt": self.store.attempt(who.sector),
            "clip_norm": self.config.clip_norm,
            "noise_multiplier": self.config.noise_multiplier,
            "feature_names": list(FEATURE_NAMES),
        }

    def accept(self, who: Identity, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and store one update.

        Tenant and sector come from the caller's token, never from the
        payload, so one participant cannot contribute as another or to
        another cohort.
        """
        if not isinstance(payload, dict):
            raise Refused("update must be a JSON object")
        extra = set(payload) - UPDATE_KEYS
        missing = UPDATE_KEYS - set(payload)
        if extra:
            raise Refused(f"update carries fields that are not part of the protocol: {sorted(extra)}")
        if missing:
            raise Refused(f"update is missing {sorted(missing)}")

        delta = payload["delta"]
        if not isinstance(delta, list) or len(delta) != N_FEATURES:
            raise Refused(
                f"delta must have {N_FEATURES} values; the participant and coordinator "
                "are on different feature-set revisions"
            )
        try:
            values = [float(v) for v in delta]
        except (TypeError, ValueError) as exc:
            raise Refused("delta must contain numbers") from exc
        if not all(math.isfinite(v) for v in values):
            raise Refused("delta contains non-finite values")

        sample_count = payload["sample_count"]
        if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count <= 0:
            raise Refused("sample_count must be a positive integer")

        if not math.isclose(float(payload["clip_norm"]), self.config.clip_norm) or not math.isclose(
            float(payload["noise_multiplier"]), self.config.noise_multiplier
        ):
            raise Refused(
                "privacy parameters differ from the federation's "
                f"(clip_norm={self.config.clip_norm}, noise_multiplier={self.config.noise_multiplier})"
            )

        open_round = self.open_round(who)
        if payload["round"] != open_round["round"] or payload["attempt"] != open_round["attempt"]:
            raise Refused(
                f"round {payload['round']} attempt {payload['attempt']} is not open; "
                f"the open round is {open_round['round']} attempt {open_round['attempt']}",
                status=409,
            )

        self.store.submit(
            tenant_id=who.tenant_id,
            sector=who.sector,
            round_number=open_round["round"],
            attempt=open_round["attempt"],
            delta=values,
            sample_count=sample_count,
            clip_norm=self.config.clip_norm,
            noise_multiplier=self.config.noise_multiplier,
        )
        return {"accepted": True, "round": open_round["round"], "attempt": open_round["attempt"]}

    def latest(self, who: Identity, have_version: int = 0) -> dict[str, Any] | None:
        """The current model for the caller's sector, if newer than the one it has."""
        row = self.store.latest_model(who.sector)
        if row is None or int(row["version"]) <= have_version:
            return None
        return _model_dict(row)

    # -- operator-facing -----------------------------------------------------

    def run_round(self, sector: str) -> dict[str, Any]:
        round_number = self.store.max_version(sector) + 1
        attempt = self.store.attempt(sector)
        rows = self.store.pending(sector, round_number, attempt)
        updates = [
            ModelUpdate(
                tenant_id=r["tenant_id"],
                sector=r["sector"],
                round_number=r["round"],
                delta=np.array(json.loads(r["delta"]), dtype=float),
                sample_count=int(r["sample_count"]),
                clip_norm=float(r["clip_norm"]),
                noise_sigma=float(r["noise_multiplier"]) * float(r["clip_norm"]),
            )
            for r in rows
        ]
        current = self._current(sector)
        result = self.aggregator.run_round(
            sector,
            updates,
            current,
            benchmark=self.benchmark if self.gate else None,
            model_factory=new_detector if self.gate else None,
        )
        rejected_ids = {r.split(":", 1)[0] for r in result.rejected_contributors}
        ids = [r["id"] for r in rows]

        with self.store.tx() as c:
            if result.published and result.model is not None:
                outcome = "published"
                c.executemany(
                    "UPDATE updates SET status = ? WHERE id = ?",
                    [("rejected" if r["tenant_id"] in rejected_ids else "aggregated", r["id"]) for r in rows],
                )
                c.execute("UPDATE models SET is_current = 0 WHERE sector = ?", (sector,))
                c.execute(
                    """INSERT INTO models (sector, version, weights, feature_names, contributor_count,
                           total_samples, rejected_contributors, metrics, benchmark_version, source,
                           is_current, published_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,1,datetime('now'))""",
                    (
                        sector, result.model.version, json.dumps(result.model.weights.tolist()),
                        json.dumps(list(FEATURE_NAMES)), result.model.contributor_count,
                        sum(u.sample_count for u in updates if u.tenant_id not in rejected_ids),
                        len(result.rejected_contributors), json.dumps(result.model.metrics),
                        BENCHMARK_VERSION if self.gate else None, f"round:{attempt}",
                    ),
                )
                self.store.set_attempt(c, sector, 1)
            elif result.contributor_count < self.aggregator.min_contributors:
                outcome = "waiting"  # contributions accumulate until the cohort is large enough
            else:
                outcome = "rejected"
                c.executemany("UPDATE updates SET status = 'discarded' WHERE id = ?", [(i,) for i in ids])
                self.store.set_attempt(c, sector, attempt + 1)
            self.store.log_round(
                c,
                sector=sector,
                round_number=round_number,
                attempt=attempt,
                outcome=outcome,
                reason=result.reason,
                contributors=result.contributor_count,
                rejected=result.rejected_contributors,
                metrics=result.model.metrics if result.model else {},
            )
        return {
            "sector": sector,
            "round": round_number,
            "attempt": attempt,
            "outcome": outcome,
            "reason": result.reason,
            "contributors": result.contributor_count,
            "rejected": result.rejected_contributors,
            "version": result.model.version if result.model else None,
            "metrics": result.model.metrics if result.model else {},
            "readiness": cohort_readiness(
                {sector: updates}, self.aggregator.min_contributors,
                trim_fraction=self.aggregator.trim_fraction,
            )[sector] if updates else None,
        }

    def run_all(self) -> list[dict[str, Any]]:
        return [self.run_round(sector) for sector in self.store.sectors()]

    def rollback(self, sector: str, to_version: int) -> dict[str, Any]:
        """Re-issue an earlier version as a new one. Participants see a newer
        version number and pull it like any other model, so a rollback reaches
        every participant through the normal path. Open contributions were
        trained against the model being rolled back, so they are discarded."""
        target = self.store.model(sector, to_version)
        if target is None:
            raise Refused(f"{sector} has no version {to_version}", status=404)
        new_version = self.store.max_version(sector) + 1
        attempt = self.store.attempt(sector)
        with self.store.tx() as c:
            c.execute(
                "UPDATE updates SET status = 'discarded' WHERE sector = ? AND status = 'pending'",
                (sector,),
            )
            c.execute("UPDATE models SET is_current = 0 WHERE sector = ?", (sector,))
            c.execute(
                """INSERT INTO models (sector, version, weights, feature_names, contributor_count,
                       total_samples, rejected_contributors, metrics, benchmark_version, source,
                       is_current, published_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,1,datetime('now'))""",
                (
                    sector, new_version, target["weights"], target["feature_names"],
                    target["contributor_count"], target["total_samples"],
                    target["rejected_contributors"], target["metrics"], target["benchmark_version"],
                    f"rollback:v{to_version}",
                ),
            )
            self.store.set_attempt(c, sector, 1)
            self.store.log_round(
                c, sector=sector, round_number=new_version, attempt=attempt,
                outcome="rollback", reason=f"re-issued version {to_version}",
                contributors=int(target["contributor_count"]), rejected=[], metrics={},
            )
        return {"sector": sector, "version": new_version, "reissued": to_version}

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"config": self.config.to_dict(), "sectors": {}}
        for sector in self.store.sectors():
            latest = self.store.latest_model(sector)
            open_round = self.store.max_version(sector) + 1
            attempt = self.store.attempt(sector)
            pending = self.store.pending(sector, open_round, attempt)
            out["sectors"][sector] = {
                "current_version": int(latest["version"]) if latest else 0,
                "open_round": open_round,
                "attempt": attempt,
                "pending_contributions": len(pending),
                "required": self.config.min_contributors,
            }
        return out

    # -- helpers ---------------------------------------------------------------

    def _current(self, sector: str) -> GlobalModel:
        row = self.store.latest_model(sector)
        if row is None:
            return GlobalModel(sector=sector, version=0, weights=np.zeros(N_FEATURES), contributor_count=0)
        return GlobalModel(
            sector=sector,
            # The round being built is max_version + 1. After a rollback the
            # current model's own version is that maximum, so the two agree.
            version=int(row["version"]),
            weights=np.array(json.loads(row["weights"]), dtype=float),
            contributor_count=int(row["contributor_count"]),
        )


def _model_dict(row: Any) -> dict[str, Any]:
    return {
        "sector": row["sector"],
        "version": int(row["version"]),
        "weights": json.loads(row["weights"]),
        "feature_names": json.loads(row["feature_names"]),
        "contributor_count": int(row["contributor_count"]),
        "total_samples": int(row["total_samples"]),
        "metrics": json.loads(row["metrics"]),
        "benchmark_version": row["benchmark_version"],
        "source": row["source"],
    }
