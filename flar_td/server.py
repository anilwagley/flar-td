"""A minimal HTTP front for the coordinator, on the standard library only.

Participant endpoints (bearer token = participant identity):

    GET  /v1/round              the open round and the federation's privacy settings
    POST /v1/updates            submit one update
    GET  /v1/model?have=N       the current model if newer than version N

Operator endpoints (bearer token = operator token):

    GET  /v1/admin/status       versions, open rounds, pending contributions
    POST /v1/admin/round        run a round for every sector
    POST /v1/admin/rollback     {"sector": ..., "version": N}
    GET  /v1/admin/log          the round log

Plain HTTP is for localhost demonstration. A deployment terminates TLS in
front of this, as it would for any service.
"""

from __future__ import annotations

import hmac
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from flar_td.coordinator import Coordinator, Refused

logger = logging.getLogger(__name__)

#: Largest request body accepted. An update is under 1 KiB.
MAX_BODY = 64 * 1024


def make_server(coordinator: Coordinator, operator_token: str, host: str = "127.0.0.1",
                port: int = 8765) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "flar-td"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Method, path and status only; bodies are never logged.
            logger.info("%s %s", self.command, self.path.split("?")[0])

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            url = urlparse(self.path)
            try:
                with lock:
                    result = self._route(method, url.path, parse_qs(url.query))
                self._send(200, result)
            except Refused as exc:
                self._send(exc.status, {"detail": exc.reason})
            except Exception:  # pragma: no cover - surfaced as 500, logged without content
                logger.exception("request failed")
                self._send(500, {"detail": "internal error"})

        def _route(self, method: str, path: str, query: dict[str, list[str]]) -> Any:
            token = self._token()
            if path.startswith("/v1/admin/"):
                if not token or not hmac.compare_digest(token, operator_token):
                    raise Refused("operator token required", status=401)
                if (method, path) == ("GET", "/v1/admin/status"):
                    return coordinator.status()
                if (method, path) == ("POST", "/v1/admin/round"):
                    return {"results": coordinator.run_all()}
                if (method, path) == ("POST", "/v1/admin/rollback"):
                    body = self._body()
                    return coordinator.rollback(str(body["sector"]), int(body["version"]))
                if (method, path) == ("GET", "/v1/admin/log"):
                    return {"rounds": coordinator.store.round_log()}
                raise Refused("not found", status=404)

            who = coordinator.authenticate(token)
            if (method, path) == ("GET", "/v1/round"):
                return coordinator.open_round(who)
            if (method, path) == ("POST", "/v1/updates"):
                return coordinator.accept(who, self._body())
            if (method, path) == ("GET", "/v1/model"):
                have = int(query.get("have", ["0"])[0])
                return {"model": coordinator.latest(who, have)}
            raise Refused("not found", status=404)

        def _token(self) -> str | None:
            header = self.headers.get("Authorization", "")
            return header[7:] if header.startswith("Bearer ") else None

        def _body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise Refused("request body too large", status=413)
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                raise Refused("body is not valid JSON", status=400) from exc

        def _send(self, status: int, body: Any) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer((host, port), Handler)
