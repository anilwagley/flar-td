"""Participant-to-coordinator transport: in-process and HTTP.

Both carry the same JSON payloads and both identify the caller by a bearer
token only. The in-process transport exists so the experiments run fast and
deterministically; the HTTP transport and ``server.py`` are what the demo uses
to run each organization as its own operating-system process.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from flar_td.coordinator import Coordinator, Refused


class LocalTransport:
    """Calls the coordinator directly, through the same JSON boundary.

    Payloads are serialised and parsed on the way through, so the
    coordinator receives exactly what an HTTP request would carry and
    nothing that only exists in memory.
    """

    def __init__(self, coordinator: Coordinator, token: str) -> None:
        self._coordinator = coordinator
        self._token = token

    def open_round(self) -> dict[str, Any]:
        who = self._coordinator.authenticate(self._token)
        return _roundtrip(self._coordinator.open_round(who))

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        who = self._coordinator.authenticate(self._token)
        return self._coordinator.accept(who, _roundtrip(payload))

    def latest(self, have_version: int) -> dict[str, Any] | None:
        who = self._coordinator.authenticate(self._token)
        model = self._coordinator.latest(who, have_version)
        return None if model is None else _roundtrip(model)


class HttpTransport:
    def __init__(self, base_url: str, token: str, *, timeout: float = 30.0) -> None:
        self._base = base_url.rstrip("/")
        self._token = token
        self._timeout = timeout

    def open_round(self) -> dict[str, Any]:
        return self._call("GET", "/v1/round")

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/v1/updates", payload)

    def latest(self, have_version: int) -> dict[str, Any] | None:
        result = self._call("GET", f"/v1/model?have={int(have_version)}")
        return result.get("model")

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self._base + path,
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail", exc.reason)
            except (ValueError, AttributeError):
                detail = exc.reason
            raise Refused(str(detail), status=exc.code) from None


def _roundtrip(value: Any) -> Any:
    return json.loads(json.dumps(value))
