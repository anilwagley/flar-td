"""The HTTP path: a real server on a loopback port, participants talking to it
through ``HttpTransport``, and the same refusals as in-process."""

from __future__ import annotations

import json
import threading
import urllib.request

import pytest

from flar_td import synth
from flar_td.coordinator import Coordinator, Refused
from flar_td.participant import Participant
from flar_td.server import make_server
from flar_td.storage import CoordinatorStore, ParticipantStore
from flar_td.transport import HttpTransport


@pytest.fixture
def served(tmp_path):
    coordinator = Coordinator(CoordinatorStore(tmp_path / "coordinator.sqlite"))
    server = make_server(coordinator, "operator-secret", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    participants = []
    for profile in synth.CORE_PROFILES:
        token = coordinator.store.enroll(profile.slug, profile.sector)
        store = ParticipantStore(tmp_path / f"{profile.slug}.sqlite")
        store.load_records(synth.generate(profile))
        participants.append(Participant(profile.slug, store, HttpTransport(base, token), seed=1))
    yield base, participants
    server.shutdown()


def _admin(base, path, body=None, token="operator-secret"):
    request = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def test_a_round_over_http_publishes_and_participants_pull(served):
    base, participants = served
    for p in participants:
        assert p.contribute()["contributed"]
    results = _admin(base, "/v1/admin/round")["results"]
    assert results[0]["outcome"] == "published" and results[0]["version"] == 1
    assert all(p.sync()["version"] == 1 for p in participants)


def test_http_refuses_what_in_process_refuses(served):
    base, participants = served
    transport = participants[0].transport
    with pytest.raises(Refused) as exc:
        transport.submit({"round": 1, "attempt": 1, "delta": [0.0] * 22, "sample_count": 5,
                          "clip_norm": 1.0, "noise_multiplier": 0.35, "narrative": "x"})
    assert exc.value.status == 422
    with pytest.raises(Refused) as exc:
        HttpTransport(base, "wrong-token").open_round()
    assert exc.value.status == 401


def test_operator_endpoints_need_the_operator_token(served):
    base, participants = served
    with pytest.raises(urllib.error.HTTPError) as exc:
        _admin(base, "/v1/admin/round", token="not-it")
    assert exc.value.code == 401
