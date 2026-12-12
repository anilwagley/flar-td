"""Round lifecycle: publication, waiting, gate rejection and retry, rollback,
redelivery, version pinning."""

from __future__ import annotations

from flar_td import simulation, synth


def test_five_organizations_publish_and_every_participant_applies_it(federation):
    entry = federation.round()
    assert entry["results"][0]["outcome"] == "published"
    assert all(p["pulled"] and p["version"] == 1 for p in entry["pulls"].values())


def test_four_organizations_publish_nothing_and_say_why():
    federation = simulation.build(synth.CORE_PROFILES[:4])
    for _ in range(3):
        result = federation.round()["results"][0]
        assert result["outcome"] == "waiting"
        assert "minimum is 5" in result["reason"]
    assert federation.coordinator.store.max_version("healthcare") == 0


def test_contributions_accumulate_until_the_cohort_is_large_enough():
    """A participant that joins late completes the cohort for the open round."""
    federation = simulation.build(synth.CORE_PROFILES)
    late = federation.participants.pop()
    assert federation.round()["results"][0]["outcome"] == "waiting"
    late.contribute()
    assert federation.coordinator.run_all()[0]["outcome"] == "published"


def test_a_participant_contributes_once_per_round(federation):
    first = federation.participants[0].contribute()
    second = federation.participants[0].contribute()
    assert first["contributed"] and "already contributed" in second["skipped"]


def test_redelivery_replaces_rather_than_duplicates(federation):
    participant = federation.participants[0]
    open_round = participant.transport.open_round()
    payload = {"round": open_round["round"], "attempt": 1, "delta": [0.0] * 22,
               "sample_count": 30, "clip_norm": 1.0, "noise_multiplier": 0.35}
    participant.transport.submit(payload)
    participant.transport.submit({**payload, "delta": [0.1] * 22})
    rows = federation.coordinator.store.pending("healthcare", 1, 1)
    assert len(rows) == 1


def test_too_little_local_data_does_not_contribute():
    tiny = synth.Profile("tiny-clinic", "Tiny Clinic", "rural_clinic", 12, 0.3, 0.1)
    federation = simulation.build([*synth.CORE_PROFILES, tiny])
    outcome = federation.participants[-1].contribute()
    assert "needed" in outcome["skipped"]


def test_gate_rejection_opens_a_fresh_attempt_and_the_round_advances(federation):
    """A rejected candidate must not be retried on the same contributions,
    or the round would be stuck forever."""
    federation.round()  # version 1 is not gated: there is no incumbent
    coordinator = federation.coordinator
    coordinator.aggregator.max_regression = -1.0  # every candidate now "regresses"
    result = federation.round()["results"][0]
    assert result["outcome"] == "rejected" and "regressed" in result["reason"]
    store = coordinator.store
    assert store.attempt("healthcare") == 2
    assert store.query("SELECT COUNT(*) AS n FROM updates WHERE status = 'discarded'")[0]["n"] == 5

    coordinator.aggregator.max_regression = 1.0
    retried = federation.round()["results"][0]
    assert retried["outcome"] == "published" and retried["version"] == 2
    assert retried["attempt"] == 2 and store.attempt("healthcare") == 1

    # Every submission counts as a release, the discarded attempt included.
    for participant in federation.participants:
        assert participant.privacy_report()["releases"] == 3


def test_rollback_reissues_an_earlier_model_as_a_new_version(federation):
    federation.run(3)
    coordinator = federation.coordinator
    v2 = coordinator.store.model("healthcare", 2)["weights"]
    result = coordinator.rollback("healthcare", 2)
    assert result["version"] == 4
    current = coordinator.store.latest_model("healthcare")
    assert current["version"] == 4 and current["weights"] == v2
    assert current["source"] == "rollback:v2"
    pulls = [p.sync() for p in federation.participants]
    assert all(p["version"] == 4 for p in pulls)
    # The federation continues from the re-issued model.
    assert federation.round()["results"][0]["version"] == 5


def test_exactly_one_current_version(federation):
    federation.run(3)
    federation.coordinator.rollback("healthcare", 1)
    rows = federation.coordinator.store.query(
        "SELECT COUNT(*) AS n FROM models WHERE sector = 'healthcare' AND is_current = 1"
    )
    assert rows[0]["n"] == 1


def test_scoring_is_explained_against_the_local_baseline(federation):
    federation.round()
    participant = federation.participants[3]
    record = synth.generate(synth.CORE_PROFILES[3], window="evaluation", resolved=5)[0]
    scored = participant.score(record)
    assert 0.0 <= scored["probability"] <= 1.0
    assert scored["model_version"] == 1
    assert all(f["feature"] != "bias" for f in scored["top_factors"])
