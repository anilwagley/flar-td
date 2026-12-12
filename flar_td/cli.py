"""``flar-td`` command line.

    flar-td generate     write the synthetic federation (one JSONL file per organization)
    flar-td demo         run a federation as separate processes over HTTP
    flar-td coordinator  init | serve | round | rollback | status | log
    flar-td participant  one participant process: load, sync, contribute, report
    flar-td privacy      epsilon for a noise level and number of releases
    flar-td experiments  run the evaluation (writes results/)
    flar-td figures      plot results/ (needs matplotlib)
    flar-td export       copy results and figures into the paper folder
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from flar_td import __version__


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def cmd_generate(args: argparse.Namespace) -> int:
    from flar_td.synth import write_federation

    summaries = write_federation(args.out, n=args.organizations, seed=args.seed)
    width = max(len(s["name"]) for s in summaries)
    print(f"{'organization':<{width}}  type                      resolved  serious  rate")
    for s in summaries:
        print(f"{s['name']:<{width}}  {s['provider_type']:<24}  {s['resolved']:>8}  "
              f"{s['serious']:>7}  {s['serious_rate']:.2f}")
    print(f"\nwritten to {Path(args.out).resolve()}")
    return 0


# ---------------------------------------------------------------------------
# coordinator
# ---------------------------------------------------------------------------


def cmd_coordinator(args: argparse.Namespace) -> int:
    from flar_td.config import FlarConfig
    from flar_td.coordinator import Coordinator
    from flar_td.storage import CoordinatorStore

    config = FlarConfig.load(args.config)
    store = CoordinatorStore(args.db)
    if args.action == "init":
        manifest = json.loads(Path(args.federation).read_text(encoding="utf-8"))
        tokens_dir = Path(args.tokens)
        tokens_dir.mkdir(parents=True, exist_ok=True)
        for org in manifest["organizations"]:
            token = store.enroll(org["slug"], org["sector"])
            (tokens_dir / f"{org['slug']}.token").write_text(token, encoding="utf-8")
        operator = secrets.token_urlsafe(32)
        (tokens_dir / "operator.token").write_text(operator, encoding="utf-8")
        print(f"enrolled {len(manifest['organizations'])} participants; tokens in {tokens_dir}")
        return 0
    if args.action == "serve":
        from flar_td.server import make_server

        operator = Path(args.operator_token_file).read_text(encoding="utf-8").strip()
        server = make_server(Coordinator(store, config), operator, args.host, args.port)
        print(f"coordinator listening on http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    coordinator = Coordinator(store, config)
    if args.action == "round":
        _print(coordinator.run_all())
    elif args.action == "rollback":
        _print(coordinator.rollback(args.sector, args.version))
    elif args.action == "status":
        _print(coordinator.status())
    elif args.action == "log":
        _print(store.round_log())
    return 0


# ---------------------------------------------------------------------------
# participant
# ---------------------------------------------------------------------------


def cmd_participant(args: argparse.Namespace) -> int:
    from flar_td.config import FlarConfig
    from flar_td.participant import Participant
    from flar_td.storage import ParticipantStore
    from flar_td.synth import read_records
    from flar_td.transport import HttpTransport

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    store = ParticipantStore(args.db)
    if args.data and not store.query("SELECT 1 FROM incidents LIMIT 1"):
        store.load_records(read_records(args.data))
    participant = Participant(
        args.name, store, HttpTransport(args.coordinator, token), FlarConfig.load(args.config),
        seed=args.seed,
    )
    out: dict[str, Any] = {"participant": args.name, "pid": os.getpid()}
    if args.sync:
        out["sync"] = participant.sync()
    if args.contribute:
        out["contribute"] = participant.contribute()
    out["privacy"] = participant.privacy_report()
    state = store.get_state()
    out["applied_version"] = state.get("applied_version", 0)
    out["local_metrics"] = state.get("local_metrics")
    print(json.dumps(out, default=str))
    return 0


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------


def _post(url: str, token: str, body: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        url, data=json.dumps(body or {}).encode(), method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _wait_for(url: str, seconds: float = 15.0) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1)
        except urllib.error.HTTPError:
            return  # the server answered (401 without a token): it is up
        except OSError:
            time.sleep(0.2)
            continue
        return
    raise RuntimeError("coordinator did not start")


def cmd_demo(args: argparse.Namespace) -> int:
    from flar_td.synth import write_federation

    work = Path(args.workdir)
    if work.exists() and any(work.iterdir()) and not args.reuse:
        print(f"{work} is not empty; pass --reuse or choose another --workdir", file=sys.stderr)
        return 2
    data = work / "data"
    if not (data / "federation.json").exists():
        write_federation(data, n=args.organizations, seed=args.seed)
    manifest = json.loads((data / "federation.json").read_text(encoding="utf-8"))
    py = [sys.executable, "-m", "flar_td"]
    base = f"http://127.0.0.1:{args.port}"
    tokens = work / "tokens"
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    subprocess.run([*py, "coordinator", "init", "--db", str(work / "coordinator.sqlite"),
                    "--federation", str(data / "federation.json"), "--tokens", str(tokens)],
                   check=True)
    server_log = (logs / "coordinator.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        [*py, "coordinator", "serve", "--db", str(work / "coordinator.sqlite"),
         "--port", str(args.port), "--operator-token-file", str(tokens / "operator.token")],
        stdout=server_log, stderr=subprocess.STDOUT,
    )
    operator = (tokens / "operator.token").read_text(encoding="utf-8").strip()
    transcript: dict[str, Any] = {"coordinator_pid": server.pid, "rounds": []}
    print(f"coordinator pid {server.pid} on {base}")
    try:
        _wait_for(base + "/v1/round")
        for r in range(1, args.rounds + 1):
            procs = []
            for i, org in enumerate(manifest["organizations"]):
                procs.append((org["slug"], subprocess.Popen(
                    [*py, "participant", "--name", org["slug"],
                     "--data", str(data / org["file"]),
                     "--db", str(work / "participants" / f"{org['slug']}.sqlite"),
                     "--coordinator", base, "--token-file", str(tokens / f"{org['slug']}.token"),
                     "--sync", "--contribute", "--seed", str(args.seed * 1000 + i)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )))
            outputs = {}
            for slug, proc in procs:
                stdout, stderr = proc.communicate(timeout=300)
                if proc.returncode != 0:
                    raise RuntimeError(f"participant {slug} failed:\n{stderr}")
                outputs[slug] = json.loads(stdout.strip().splitlines()[-1])
            result = _post(base + "/v1/admin/round", operator)["results"]
            transcript["rounds"].append({"round": r, "participants": outputs, "coordinator": result})
            for res in result:
                metrics = res.get("metrics") or {}
                f1 = f"benchmark F1 {metrics['f1_before']:.3f} -> {metrics['f1_after']:.3f}" if metrics else ""
                print(f"round {r}: {res['sector']:<11} {res['outcome']:<9} "
                      f"version={res['version'] or '-':<3} contributors={res['contributors']} {f1}")
                if res["outcome"] != "published":
                    print(f"          reason: {res['reason']}")
            pids = ", ".join(f"{s}={o['pid']}" for s, o in outputs.items())
            print(f"          participant processes: {pids}")

        # Final pull, so every participant reports the last published model.
        final = {}
        for org in manifest["organizations"]:
            done = subprocess.run(
                [*py, "participant", "--name", org["slug"],
                 "--db", str(work / "participants" / f"{org['slug']}.sqlite"),
                 "--coordinator", base, "--token-file", str(tokens / f"{org['slug']}.token"),
                 "--sync"],
                capture_output=True, text=True, check=True,
            )
            final[org["slug"]] = json.loads(done.stdout.strip().splitlines()[-1])
        transcript["final"] = final
        print("\nparticipant   applied version   local F1   releases   epsilon (delta=1e-5, vs coordinator)")
        for slug, out in final.items():
            metrics = out.get("local_metrics") or {}
            privacy = out["privacy"]
            print(f"{slug:<24} v{out['applied_version']:<6} {metrics.get('f1', 0):>8.3f}   "
                  f"{privacy['releases']:>8}   {privacy['epsilon']:.1f}")
    finally:
        server.terminate()
        server.wait(timeout=10)
        server_log.close()
    (work / "demo-transcript.json").write_text(json.dumps(transcript, indent=2, default=str), encoding="utf-8")
    print(f"\ntranscript: {(work / 'demo-transcript.json').resolve()}")
    return 0


# ---------------------------------------------------------------------------
# privacy, experiments, figures, export
# ---------------------------------------------------------------------------


def cmd_privacy(args: argparse.Namespace) -> int:
    from flar_td import privacy

    if args.target_epsilon is not None:
        z = privacy.noise_for_epsilon(args.target_epsilon, args.releases, args.delta)
        _print({"target_epsilon": args.target_epsilon, "releases": args.releases,
                "delta": args.delta, "noise_multiplier_required": round(z, 4)})
        return 0
    _print(privacy.coordinator_view(args.noise, args.releases, args.delta).as_dict())
    return 0


def cmd_experiments(args: argparse.Namespace) -> int:
    from flar_td.experiments import run_all

    run_all(Path(args.out), seeds=args.seeds, rounds=args.rounds, only=args.only)
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from flar_td.figures import make_all

    make_all(Path(args.results))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from flar_td.export import export

    export(Path(args.results), Path(args.to))
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flar-td", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"flar-td {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="write the synthetic federation")
    p.add_argument("--out", default="data/sample")
    p.add_argument("--organizations", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("demo", help="run a federation as separate processes over HTTP")
    p.add_argument("--organizations", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--workdir", default="runs/demo")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--reuse", action="store_true", help="continue in an existing workdir")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("coordinator", help="coordinator operations")
    p.add_argument("action", choices=["init", "serve", "round", "rollback", "status", "log"])
    p.add_argument("--db", required=True)
    p.add_argument("--config", help="JSON file of FlarConfig settings")
    p.add_argument("--federation", help="federation.json (init)")
    p.add_argument("--tokens", default="tokens", help="directory for issued tokens (init)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--operator-token-file", help="(serve)")
    p.add_argument("--sector", default="healthcare", help="(rollback)")
    p.add_argument("--version", type=int, help="(rollback)")
    p.set_defaults(func=cmd_coordinator)

    p = sub.add_parser("participant", help="one participant process")
    p.add_argument("--name", required=True)
    p.add_argument("--db", required=True, help="this participant's own SQLite file")
    p.add_argument("--data", help="JSONL records to load on first run")
    p.add_argument("--coordinator", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--config")
    p.add_argument("--sync", action="store_true")
    p.add_argument("--contribute", action="store_true")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_participant)

    p = sub.add_parser("privacy", help="epsilon for a noise level and number of releases")
    p.add_argument("--noise", type=float, default=0.35)
    p.add_argument("--releases", type=int, default=1)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--target-epsilon", type=float)
    p.set_defaults(func=cmd_privacy)

    p = sub.add_parser("experiments", help="run the evaluation")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--only", nargs="*", help="experiment ids, e.g. E1 E3")
    p.set_defaults(func=cmd_experiments)

    p = sub.add_parser("figures", help="plot results")
    p.add_argument("--results", default="results")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("export", help="copy results and figures into the paper folder")
    p.add_argument("--results", default="results")
    p.add_argument("--to", required=True)
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
