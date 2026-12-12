"""The evaluation reported in the paper. Every number there comes from here.

    E1  utility: local-only vs FLAR-TD vs FLAR-TD without noise vs pooled data
    E2  privacy/utility: noise multiplier sweep, with the accountant's epsilon
    E3  contributor weight cap: one very large organization
    E4  poisoning: three attacks, cohort of 6 (no trimming) and 10 (trimming)
    E5  minimum cohort: 3 to 6 organizations
    E6  rollback and propagation
    E7  explanation of one incident, local-only vs federated model
    E8  cost: bytes on the wire, storage, time
    E9  privacy accounting table

Evaluation data: every organization has a *held-out* set of 300 resolved
incidents from a later window (2026-06 to 2026-11), drawn from the same
profile. No participant ever trains on it. It is larger than a small clinic
would see in six months, deliberately: it is a measuring instrument, sized to
keep evaluation variance below the effects being measured.

Seeds vary both the generated data and the noise. Results are mean and
standard deviation over seeds.
"""

from __future__ import annotations

import json
import math
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from flar_td import __version__, privacy, records, simulation, synth
from flar_td.config import FlarConfig
from flar_td.core import FLARClient, clip_by_norm
from flar_td.detector import FEATURE_NAMES, N_FEATURES, ThreatDetector
from flar_td.participant import Participant

EVAL_SIZE = 300
DELTA = privacy.DEFAULT_DELTA
_ENC = FEATURE_NAMES.index("encryption_observed")
_EXF = FEATURE_NAMES.index("exfiltration_signal")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC by the Mann-Whitney statistic, ties counted half."""
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    # average ranks for ties
    for value in np.unique(allv):
        idx = np.where(allv == value)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    detector = ThreatDetector()
    detector.set_weights(weights)
    out = detector.evaluate(X, y)
    out["auc"] = round(auc(detector.predict_proba(X), y), 4)
    # Recall on the incidents that matter most: encryption or exfiltration observed.
    critical = (X[:, _ENC] == 1) | (X[:, _EXF] == 1)
    serious = critical & (y == 1)
    if serious.any():
        out["recall_enc_exf"] = round(float((detector.predict(X[serious]) == 1).mean()), 4)
    return out


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "n": int(len(arr))}


def _aggregate(per_seed: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, dict[str, float]]]:
    """[{tenant: {metric: v}}] -> {tenant: {metric: mean/std}} plus 'macro'."""
    tenants = list(per_seed[0])
    metrics = list(per_seed[0][tenants[0]])
    out: dict[str, dict[str, dict[str, float]]] = {}
    for t in tenants:
        out[t] = {m: _mean_std([s[t].get(m, float("nan")) for s in per_seed]) for m in metrics}
    out["macro"] = {
        m: _mean_std([float(np.nanmean([s[t].get(m, float("nan")) for t in tenants])) for s in per_seed])
        for m in metrics
    }
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class World:
    """Training history and held-out evaluation data for one seed."""

    def __init__(self, profiles: Sequence[synth.Profile], seed: int,
                 overrides: dict[str, int] | None = None) -> None:
        self.profiles = list(profiles)
        self.seed = seed
        self.history: dict[str, list[records.Record]] = {}
        self.train: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.eval: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p in self.profiles:
            resolved = (overrides or {}).get(p.slug)
            hist = synth.generate(p, seed=seed, resolved=resolved)
            self.history[p.slug] = hist
            self.train[p.slug] = records.training_set(hist)
            future = synth.generate(p, seed=seed, window="evaluation", resolved=EVAL_SIZE)
            self.eval[p.slug] = records.training_set(future, history=hist)

    def score(self, weights: np.ndarray) -> dict[str, dict[str, float]]:
        return {slug: evaluate(weights, *self.eval[slug]) for slug in self.eval}


def _fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    detector = ThreatDetector()
    detector.fit(X, y)
    return detector.get_weights()


def always_serious(world: World) -> dict[str, dict[str, float]]:
    """The trivial classifier that calls every incident serious. Its F1 is the
    floor any useful model must clear; its AUC is 0.5."""
    weights = np.zeros(N_FEATURES)
    weights[0] = 10.0
    return world.score(weights)


def local_only(world: World) -> dict[str, dict[str, float]]:
    return {slug: evaluate(_fit(*world.train[slug]), *world.eval[slug]) for slug in world.train}


def pooled(world: World) -> dict[str, dict[str, float]]:
    X = np.vstack([world.train[s][0] for s in world.train])
    y = np.concatenate([world.train[s][1] for s in world.train])
    return world.score(_fit(X, y))


def federated(
    world: World,
    config: FlarConfig,
    rounds: int,
    *,
    participant_factory: Callable[..., Participant] | None = None,
    extra: Sequence[synth.Profile] = (),
    gate: bool = True,
    track: bool = True,
) -> dict[str, Any]:
    """Run FLAR-TD; evaluate the current global model on each honest
    organization's held-out set after every round."""
    profiles = [*world.profiles, *extra]
    recs = dict(world.history)
    for p in extra:
        recs[p.slug] = synth.generate(p, seed=world.seed)
    fed = simulation.build(profiles, config=config, seed=world.seed, records=recs,
                           participant_factory=participant_factory, gate=gate)
    curve = []
    outcomes = []
    for _ in range(rounds):
        entry = fed.round()
        outcomes.append(entry["results"][0]["outcome"])
        if track:
            latest = fed.coordinator.store.latest_model(synth.SECTOR)
            w = np.zeros(N_FEATURES) if latest is None else np.array(json.loads(latest["weights"]))
            curve.append(world.score(w))
    latest = fed.coordinator.store.latest_model(synth.SECTOR)
    final_w = np.zeros(N_FEATURES) if latest is None else np.array(json.loads(latest["weights"]))
    releases = [int(p.store.get_state().get("releases", 0)) for p in fed.participants]
    return {
        "final": world.score(final_w),
        "curve": curve,
        "outcomes": outcomes,
        "published": sum(o == "published" for o in outcomes),
        "rejected": sum(o == "rejected" for o in outcomes),
        "releases_max": max(releases) if releases else 0,
        "weights": final_w,
        "federation": fed,
    }


# ---------------------------------------------------------------------------
# Attackers (E4)
# ---------------------------------------------------------------------------


def attacker(kind: str, claimed_samples: int | None) -> Callable[..., Participant]:
    """A participant that runs the protocol faithfully on the outside and
    submits a malicious delta. ``claimed_samples`` inflates its aggregation
    weight; the coordinator cannot verify a claim about records it never sees."""

    class Attacker(Participant):
        def contribute(self) -> dict[str, Any]:
            if self.name != "attacker":
                return super().contribute()
            open_round = self.transport.open_round()
            key = [open_round["round"], open_round["attempt"]]
            state = self.store.get_state()
            if state.get("last_submitted") == key:
                return {"skipped": "already contributed"}
            self.sync()
            state = self.store.get_state()
            base = (np.array(state["active_weights"]) if state.get("active_weights")
                    else np.zeros(N_FEATURES))
            X, y = self.training_set()
            honest = FLARClient(ThreatDetector(), tenant_id=self.name, sector=open_round["sector"],
                                clip_norm=self.config.clip_norm, noise_multiplier=0.0,
                                min_local_samples=1).train_round(X, y, base, key[0])
            direction = honest.delta if honest is not None else np.ones(N_FEATURES)
            c = self.config.clip_norm
            if kind == "scaled_sign_flip":
                delta = -10.0 * clip_by_norm(direction, c)
            elif kind == "sign_flip":
                delta = -clip_by_norm(direction, c)
            elif kind == "suppress_ransomware":
                delta = np.zeros(N_FEATURES)
                delta[_ENC] = delta[_EXF] = -c / math.sqrt(2)
            else:
                raise ValueError(kind)
            # Look like an honest participant: add the agreed noise.
            rng = np.random.default_rng((self._rng_seed or 0) + key[0] * 31 + key[1])
            delta = delta + rng.normal(0.0, self.config.noise_multiplier * c, size=N_FEATURES)
            payload = {"round": key[0], "attempt": key[1], "delta": [float(v) for v in delta],
                       "sample_count": claimed_samples or len(y),
                       "clip_norm": c, "noise_multiplier": self.config.noise_multiplier}
            self.transport.submit(payload)
            self.store.set_state(last_submitted=key, releases=int(state.get("releases", 0)) + 1)
            return {"contributed": True}

    return Attacker


_ATTACKER_PROFILE = synth.Profile("attacker", "Compromised Participant", "rural_clinic", 40, 0.3, 0.1)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def e1_utility(seeds: Sequence[int], rounds: int) -> dict[str, Any]:
    methods: dict[str, list[dict[str, dict[str, float]]]] = {
        "always_serious": [], "local_only": [], "flar_td": [], "flar_td_no_noise": [], "pooled": []}
    curves: dict[str, list[list[float]]] = {"flar_td": [], "flar_td_no_noise": []}
    published, rejected = [], []
    for seed in seeds:
        world = World(synth.CORE_PROFILES, seed)
        methods["always_serious"].append(always_serious(world))
        methods["local_only"].append(local_only(world))
        methods["pooled"].append(pooled(world))
        for name, z in (("flar_td", 0.35), ("flar_td_no_noise", 0.0)):
            run = federated(world, FlarConfig(noise_multiplier=z), rounds)
            methods[name].append(run["final"])
            curves[name].append([float(np.mean([r[t]["f1"] for t in r])) for r in run["curve"]])
            if name == "flar_td":
                published.append(run["published"])
                rejected.append(run["rejected"])
    return {
        "description": "Held-out F1/recall/precision/AUC per organization after "
                       f"{rounds} rounds; local-only and pooled are single fits.",
        "methods": {m: _aggregate(v) for m, v in methods.items()},
        "curves": {m: {"mean": np.mean(c, axis=0).round(4).tolist(),
                       "std": np.std(c, axis=0, ddof=1).round(4).tolist()} for m, c in curves.items()},
        "published_versions": _mean_std(published),
        "rejected_attempts": _mean_std(rejected),
    }


def e2_privacy_utility(seeds: Sequence[int], rounds: int) -> dict[str, Any]:
    grid = [0.0, 0.35, 1.0, 2.0, 4.0, 8.0, 16.0]
    rows = []
    for z in grid:
        finals, releases, pubs, rejected = [], [], [], []
        for seed in seeds:
            world = World(synth.CORE_PROFILES, seed)
            run = federated(world, FlarConfig(noise_multiplier=z), rounds, track=False)
            finals.append(run["final"])
            releases.append(run["releases_max"])
            pubs.append(run["published"])
            rejected.append(run["rejected"])
        agg = _aggregate(finals)["macro"]
        T = int(max(releases))
        coord = privacy.coordinator_view(z, T, DELTA)
        pub = privacy.published_view(z, T, [1] * 5, 0, DELTA)
        rows.append({
            "noise_multiplier": z,
            "macro": agg,
            "releases": T,
            "published_versions": _mean_std(pubs),
            "rejected_attempts": _mean_std(rejected),
            "epsilon_coordinator": coord.epsilon,
            "epsilon_published_equal_weights": pub.epsilon,
            "epsilon_per_release_coordinator": privacy.coordinator_view(z, 1, DELTA).epsilon,
        })
    return {"delta": DELTA, "rounds": rounds, "rows": rows}


def e3_cap(seeds: Sequence[int], rounds: int) -> dict[str, Any]:
    big = synth.CORE_PROFILES[0].slug
    out: dict[str, list[dict[str, dict[str, float]]]] = {"cap_500": [], "uncapped": [], "local_only": []}
    for seed in seeds:
        world = World(synth.CORE_PROFILES, seed, overrides={big: 4000})
        out["local_only"].append(local_only(world))
        for name, cap in (("cap_500", 500), ("uncapped", 10**9)):
            out[name].append(federated(world, FlarConfig(contributor_weight_cap=cap), rounds,
                                       track=False)["final"])
    return {"description": f"{big} enlarged to 4000 resolved incidents.",
            "methods": {m: _aggregate(v) for m, v in out.items()}}


def e4_poisoning(seeds: Sequence[int], rounds: int) -> dict[str, Any]:
    scenarios = []
    for cohort_name, honest in (("6 participants (no trimming)", synth.CORE_PROFILES),
                                ("10 participants (trimming active)", synth.ALL_PROFILES[:9])):
        for kind in ("none", "scaled_sign_flip", "sign_flip", "suppress_ransomware"):
            for claimed in ((None,) if kind == "none" else (40, 500)):
                finals = []
                rejected_contribs = []
                for seed in seeds:
                    world = World(honest, seed)
                    if kind == "none":
                        run = federated(world, FlarConfig(), rounds, track=False,
                                        extra=[_ATTACKER_PROFILE])
                    else:
                        run = federated(world, FlarConfig(), rounds, track=False,
                                        extra=[_ATTACKER_PROFILE],
                                        participant_factory=attacker(kind, claimed))
                    finals.append(run["final"])
                    log = run["federation"].coordinator.store.round_log()
                    rejected_contribs.append(sum(
                        1 for r in log for x in r["rejected"] if x.startswith("attacker")))
                agg = _aggregate(finals)["macro"]
                scenarios.append({"cohort": cohort_name, "attack": kind,
                                  "claimed_samples": claimed, "macro": agg,
                                  "attacker_screened_rounds": _mean_std(rejected_contribs)})
    return {"rounds": rounds,
            "note": "'none' includes the attacker organization as an honest participant.",
            "scenarios": scenarios}


def e5_minimum_cohort(seed: int) -> dict[str, Any]:
    rows = []
    for n in (3, 4, 5, 6):
        fed = simulation.build(synth.ALL_PROFILES[:n], seed=seed)
        results = [fed.round()["results"][0] for _ in range(5)]
        rows.append({"organizations": n,
                     "published_versions": fed.coordinator.store.max_version(synth.SECTOR),
                     "outcomes": [r["outcome"] for r in results],
                     "reason": results[-1]["reason"],
                     "trimming_active": bool(results[-1]["readiness"]
                                             and results[-1]["readiness"]["trimming_active"])})
    return {"min_contributors": FlarConfig().min_contributors, "rows": rows}


def e6_rollback(seed: int) -> dict[str, Any]:
    fed = simulation.build(synth.CORE_PROFILES, seed=seed)
    fed.run(5)
    store = fed.coordinator.store
    before = [p.store.get_state()["applied_version"] for p in fed.participants]
    rollback = fed.coordinator.rollback(synth.SECTOR, 2)
    pulls = [p.sync() for p in fed.participants]
    v2 = json.loads(store.model(synth.SECTOR, 2)["weights"])
    reissued = json.loads(store.model(synth.SECTOR, rollback["version"])["weights"])
    after_round = fed.round()["results"][0]
    return {
        "applied_before": before,
        "rollback": rollback,
        "applied_after_sync": [p["version"] for p in pulls],
        "reissued_weights_identical": v2 == reissued,
        "next_round": {"outcome": after_round["outcome"], "version": after_round["version"]},
        "versions": [{"version": int(r["version"]), "source": r["source"],
                      "current": bool(r["is_current"])} for r in store.models(synth.SECTOR)],
    }


def e7_explanation(seed: int, rounds: int) -> dict[str, Any]:
    world = World(synth.CORE_PROFILES, seed)
    run = federated(world, FlarConfig(), rounds, track=False)
    clinic = synth.CORE_PROFILES[4]
    participant = next(p for p in run["federation"].participants if p.name == clinic.slug)
    future = synth.generate(clinic, seed=seed, window="evaluation", resolved=EVAL_SIZE)
    target = next(r for r in future
                  if r["context_signals"].get("encryption_observed") and records.label_for(r) == 1)
    federated_view = participant.score(target, top_k=5)
    local = ThreatDetector()
    local.set_weights(_fit(*world.train[clinic.slug]))
    row = records.feature_row(target, prior_incidents_30d=records.prior_counts(
        [*world.history[clinic.slug], target])[target["id"]])
    X, _ = world.train[clinic.slug]
    return {
        "organization": clinic.name,
        "incident": {k: target[k] for k in ("ref", "threat_type", "severity", "clinical_impact",
                                            "context_signals", "attack_techniques", "affected_assets",
                                            "narrative")},
        "label": records.label_for(target),
        "federated": federated_view,
        "local_only": {"probability": round(float(local.predict_proba(row[None, :])[0]), 4),
                       "top_factors": local.explain(row, top_k=5, baseline=X.mean(axis=0))},
    }


def e8_cost(seed: int) -> dict[str, Any]:
    world = World(synth.CORE_PROFILES, seed)
    fed = simulation.build(synth.CORE_PROFILES, seed=seed, records=world.history)
    sizes = []
    original = fed.participants[0].transport.submit

    def capture(payload: dict[str, Any]) -> dict[str, Any]:
        sizes.append(len(json.dumps(payload).encode()))
        return original(payload)

    fed.participants[0].transport.submit = capture
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        fed.round()
        timings.append(time.perf_counter() - start)
    X, y = world.train[synth.CORE_PROFILES[0].slug]
    fit_times = []
    for _ in range(5):
        start = time.perf_counter()
        _fit(X, y)
        fit_times.append(time.perf_counter() - start)
    model_row = fed.coordinator.store.latest_model(synth.SECTOR)
    return {
        "update_payload_bytes": sizes[0],
        "update_values": N_FEATURES,
        "model_payload_bytes": len(json.dumps({k: model_row[k] for k in model_row.keys()}).encode()),
        "local_fit_ms_largest_org": round(1000 * float(np.median(fit_times)), 2),
        "largest_org_samples": int(len(y)),
        "round_seconds_5_orgs_in_process": round(float(np.median(timings)), 4),
        "machine": {"python": platform.python_version(), "processor": platform.processor() or platform.machine()},
    }


def e9_accounting() -> dict[str, Any]:
    zs = [0.35, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    table = []
    for z in zs:
        row = {"noise_multiplier": z}
        for T in (1, 10, 20, 50):
            row[f"coordinator_T{T}"] = round(privacy.coordinator_view(z, T, DELTA).epsilon, 3)
            row[f"published5_T{T}"] = round(privacy.published_view(z, T, [1] * 5, 0, DELTA).epsilon, 3)
        table.append(row)
    required = {f"epsilon_{e}": round(privacy.noise_for_epsilon(e, 20, DELTA), 2) for e in (1, 3, 8)}
    return {"delta": DELTA, "table": table, "noise_required_for_20_releases": required,
            "rdp_check": {f"z{z}": {"exact": round(privacy.coordinator_view(z, 20).epsilon, 3),
                                    "rdp_bound": round(privacy.coordinator_view(z, 20).epsilon_rdp_bound, 3)}
                          for z in (1.0, 4.0, 16.0)}}


def data_summary(seed: int) -> dict[str, Any]:
    out = []
    for p in synth.ALL_PROFILES:
        s = synth.summarize(p, synth.generate(p, seed=seed))
        e = synth.summarize(p, synth.generate(p, seed=seed, window="evaluation", resolved=EVAL_SIZE))
        s["evaluation_serious_rate"] = e["serious_rate"]
        out.append(s)
    return {"seed": seed, "organizations": out}


# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items() if k not in ("federation", "weights")}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return str(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_all(out: Path, *, seeds: int = 10, rounds: int = 20, only: Sequence[str] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seed_list = list(range(2026, 2026 + seeds))
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "DATA": lambda: data_summary(2026),
        "E1": lambda: e1_utility(seed_list, rounds),
        "E2": lambda: e2_privacy_utility(seed_list, rounds),
        "E3": lambda: e3_cap(seed_list, rounds),
        "E4": lambda: e4_poisoning(seed_list, rounds),
        "E5": lambda: e5_minimum_cohort(2026),
        "E6": lambda: e6_rollback(2026),
        "E7": lambda: e7_explanation(2026, rounds),
        "E8": lambda: e8_cost(2026),
        "E9": e9_accounting,
    }
    names = {"DATA": "data_summary", "E1": "e1_utility", "E2": "e2_privacy_utility", "E3": "e3_cap",
             "E4": "e4_poisoning", "E5": "e5_minimum_cohort", "E6": "e6_rollback",
             "E7": "e7_explanation", "E8": "e8_cost", "E9": "e9_accounting"}
    selected = [j for j in jobs if not only or j in only]
    for job in selected:
        start = time.perf_counter()
        result = jobs[job]()
        result = {"experiment": job, "flar_td_version": __version__, "seeds": seed_list,
                  "rounds": rounds, **_jsonable(result)}
        (out / f"{names[job]}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{job:<5} {names[job]:<22} {time.perf_counter() - start:7.1f}s", flush=True)
