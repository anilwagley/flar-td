"""An in-process federation: one coordinator and N participants, each with its
own store, connected through the JSON transport.

Used by the experiments and the tests. ``flar-td demo`` runs the same
components as separate processes over HTTP.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flar_td.config import FlarConfig
from flar_td.coordinator import Coordinator
from flar_td.participant import Participant
from flar_td.records import Record
from flar_td.storage import CoordinatorStore, ParticipantStore
from flar_td.synth import Profile, generate
from flar_td.transport import LocalTransport


@dataclass
class Federation:
    coordinator: Coordinator
    participants: list[Participant]
    profiles: list[Profile]
    log: list[dict[str, Any]] = field(default_factory=list)

    def round(self) -> dict[str, Any]:
        contributions = {p.name: p.contribute() for p in self.participants}
        results = self.coordinator.run_all()
        pulls = {p.name: p.sync() for p in self.participants}
        entry = {"contributions": contributions, "results": results, "pulls": pulls}
        self.log.append(entry)
        return entry

    def run(self, rounds: int) -> list[dict[str, Any]]:
        return [self.round() for _ in range(rounds)]


def build(
    profiles: Sequence[Profile],
    *,
    config: FlarConfig | None = None,
    seed: int = 2026,
    workdir: str | Path | None = None,
    records: dict[str, list[Record]] | None = None,
    participant_factory: Callable[..., Participant] | None = None,
    gate: bool = True,
) -> Federation:
    """Enrol each profile, load its history into its own store, return the federation.

    ``workdir`` puts each store in its own SQLite file; without it the stores
    are in memory. ``participant_factory`` lets an experiment substitute a
    misbehaving participant for one profile.
    """
    config = config or FlarConfig()

    def path(name: str) -> str:
        return ":memory:" if workdir is None else str(Path(workdir) / f"{name}.sqlite")

    coordinator = Coordinator(CoordinatorStore(path("coordinator")), config, gate=gate)
    participants = []
    for i, profile in enumerate(profiles):
        token = coordinator.store.enroll(profile.slug, profile.sector)
        store = ParticipantStore(path(profile.slug))
        store.load_records(
            records[profile.slug] if records and profile.slug in records else generate(profile, seed=seed)
        )
        factory = participant_factory or Participant
        participants.append(
            factory(
                profile.slug,
                store,
                LocalTransport(coordinator, token),
                config,
                seed=seed * 1000 + i,
            )
        )
    return Federation(coordinator, participants, list(profiles))
