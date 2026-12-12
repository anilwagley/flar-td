"""Incident records, training labels and feature rows.

An incident record is a plain dict, as stored by a participant (see
``docs/data-format.md``). This module turns a participant's records into the
``(X, y)`` it trains on. It is the only place where record content is read,
and it reads declared fields only: the narrative contributes its *length*,
indicators of compromise contribute their *types*, and nothing that identifies
a person, host or address reaches a feature.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from flar_td.detector import N_FEATURES, build_features

Record = dict[str, Any]

#: Statuses that make an incident a resolved, labelled example.
RESOLVED = ("closed", "false_positive")

SEVERITY_ORDER = {"informational": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
#: Clinical impacts that make an incident serious regardless of technical severity.
SERIOUS_CLINICAL_IMPACT = ("degraded", "downtime_procedures", "diversion")
_CRITICALITY_ORDER = ["standard", "important", "critical", "life_safety"]
#: Reporter roles treated as technical staff.
TECHNICAL_ROLES = ("it_staff", "security_analyst", "msp_technician")


def severity_rank(value: str | None) -> int:
    """Unknown severities rank as medium, as on the platform."""
    return SEVERITY_ORDER.get(value or "", SEVERITY_ORDER["medium"])


def detected_at(record: Record) -> datetime:
    return datetime.fromisoformat(record["detected_at"])


def label_for(record: Record) -> int | None:
    """1 = turned out serious, 0 = resolved and not serious, None = not a
    training example (open, or an exercise).

    A label always reflects human judgement or a recorded outcome, never a
    model's earlier score: training on its own predictions would let the
    model confirm itself.
    """
    if record.get("is_exercise") or record.get("status") not in RESOLVED:
        return None
    if record["status"] == "false_positive":
        return 0
    serious = (
        severity_rank(record.get("severity")) >= SEVERITY_ORDER["high"]
        or record.get("clinical_impact") in SERIOUS_CLINICAL_IMPACT
        or bool(record.get("escalated"))
        or record.get("outcome") in ("escalated", "persistent")
    )
    return 1 if serious else 0


def feature_row(record: Record, *, prior_incidents_30d: int) -> np.ndarray:
    """One feature row from one record's declared fields."""
    assets = record.get("affected_assets") or []
    levels = [a.get("criticality", "standard") for a in assets]
    criticality = (
        max(levels, key=lambda lvl: _CRITICALITY_ORDER.index(lvl))
        if levels
        else "standard"
    )
    when = detected_at(record)
    return build_features(
        intel_matches=record.get("intel_matches") or [],
        kev_exposure=bool(record.get("kev_cves")),
        attack_techniques=record.get("attack_techniques") or [],
        context_signals=record.get("context_signals") or {},
        asset_criticality=criticality,
        phi_bearing_asset=any(a.get("is_phi_bearing") for a in assets),
        affected_asset_count=len(assets),
        ioc_types=[i.get("type", "") for i in record.get("iocs") or []],
        narrative_length=len(record.get("narrative") or ""),
        reporter_is_technical=record.get("reporter_role") in TECHNICAL_ROLES,
        prior_incidents_30d=prior_incidents_30d,
        similar_incident_30d=bool(record.get("recurrence_of")),
        weekend=when.weekday() >= 5,
    )


def prior_counts(records: Sequence[Record]) -> dict[str, int]:
    """For each record, how many non-exercise incidents this organization
    detected in the 30 days before it."""
    real = sorted(detected_at(r) for r in records if not r.get("is_exercise"))
    out: dict[str, int] = {}
    for record in records:
        when = detected_at(record)
        start = bisect_left(real, when - timedelta(days=30))
        end = bisect_left(real, when)
        out[record["id"]] = end - start
    return out


def training_set(
    records: Iterable[Record], *, history: Iterable[Record] = ()
) -> tuple[np.ndarray, np.ndarray]:
    """Every resolved, real incident in ``records``, as ``(X, y)``.

    ``history`` holds earlier incidents of the same organization that count
    toward ``prior_incidents_30d`` but are not themselves rows, for example
    the training history when building a later evaluation set.
    """
    records = list(records)
    priors = prior_counts([*history, *records])
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for record in records:
        label = label_for(record)
        if label is None:
            continue
        rows.append(feature_row(record, prior_incidents_30d=priors[record["id"]]))
        labels.append(label)
    if not rows:
        return np.zeros((0, N_FEATURES)), np.zeros(0)
    return np.vstack(rows), np.array(labels, dtype=float)


def labelled_count(records: Iterable[Record]) -> int:
    """The honest ceiling on a contribution's claimed sample count."""
    return sum(1 for r in records if label_for(r) is not None)
