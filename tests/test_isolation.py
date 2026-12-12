"""Isolation is the central claim. These tests attempt to break it."""

from __future__ import annotations

import json

import pytest

from flar_td.coordinator import UPDATE_KEYS, Refused
from flar_td.storage import COORDINATOR_SCHEMA

_RECORD_FIELDS = {"narrative", "iocs", "ref", "affected_assets", "record", "detected_at",
                  "threat_type", "intel_matches", "kev_cves", "reporter_role"}


def _valid_payload(federation, index=0):
    participant = federation.participants[index]
    open_round = participant.transport.open_round()
    return {
        "round": open_round["round"],
        "attempt": open_round["attempt"],
        "delta": [0.01] * 22,
        "sample_count": 20,
        "clip_norm": 1.0,
        "noise_multiplier": 0.35,
    }


def test_coordinator_schema_cannot_hold_record_content():
    ddl = " ".join(COORDINATOR_SCHEMA).lower()
    for name in _RECORD_FIELDS:
        assert f" {name} " not in ddl.replace("(", " ").replace(",", " ")


def test_coordinator_database_holds_no_record_content_after_a_round(federation):
    federation.run(2)
    dump = "\n".join(federation.coordinator.store._conn.iterdump())
    for participant in federation.participants:
        for record in participant.records()[:50]:
            assert record["narrative"][:40] not in dump
            assert record["ref"] not in dump
            for ioc in record["iocs"]:
                assert ioc["value"] not in dump


def test_update_protocol_is_closed(federation):
    payload = {**_valid_payload(federation), "narrative": "smuggled"}
    with pytest.raises(Refused, match="not part of the protocol"):
        federation.participants[0].transport.submit(payload)
    assert set(UPDATE_KEYS) == {"round", "attempt", "delta", "sample_count", "clip_norm",
                                "noise_multiplier"}


def test_payload_cannot_choose_its_tenant_or_sector(federation):
    payload = {**_valid_payload(federation), "tenant_id": "lakeshore-family"}
    with pytest.raises(Refused):
        federation.participants[0].transport.submit(payload)
    payload = {**_valid_payload(federation), "sector": "finance"}
    with pytest.raises(Refused):
        federation.participants[0].transport.submit(payload)


def test_identity_comes_from_the_token_only(federation):
    federation.participants[0].transport.submit(_valid_payload(federation))
    rows = federation.coordinator.store.query("SELECT tenant_id FROM updates")
    assert [r["tenant_id"] for r in rows] == [federation.participants[0].name]


def test_unknown_token_is_refused(federation):
    with pytest.raises(Refused) as exc:
        federation.coordinator.authenticate("not-a-token")
    assert exc.value.status == 401


def test_weaker_privacy_than_agreed_is_refused(federation):
    payload = {**_valid_payload(federation), "noise_multiplier": 0.0}
    with pytest.raises(Refused, match="privacy parameters"):
        federation.participants[0].transport.submit(payload)


def test_wrong_round_is_refused(federation):
    payload = {**_valid_payload(federation), "round": 7}
    with pytest.raises(Refused) as exc:
        federation.participants[0].transport.submit(payload)
    assert exc.value.status == 409


def test_what_leaves_a_participant_is_exactly_the_update(federation):
    """Capture every payload a participant sends over a full round."""
    sent = []
    participant = federation.participants[0]
    original = participant.transport.submit

    def capture(payload):
        sent.append(json.loads(json.dumps(payload)))
        return original(payload)

    participant.transport.submit = capture
    participant.contribute()
    assert len(sent) == 1 and set(sent[0]) == UPDATE_KEYS
    assert all(isinstance(v, float) for v in sent[0]["delta"])
