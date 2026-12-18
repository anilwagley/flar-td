# FLAR-TD

**Federated Learning for Automated and Resilient Threat Detection.** This is a reference
implementation of cross-organization federated learning for cyber-incident severity prediction.
It is written for healthcare: hospitals, critical access hospitals and rural clinics. No incident
record ever leaves the organization that holds it.

Each organization trains a small, readable model on its own resolved incidents. It sends only
three things:

- a clipped, noise-protected weight delta (22 numbers);
- a sample count;
- the round number.

A coordinator screens the contributions, combines them with a capped, trimmed weighted average,
refuses to publish for fewer than five organizations, and gates every new version on a benchmark.
The resulting model scores new incidents, and every score is explained by exact per-feature
contributions.

FLAR-TD is the federated-learning module of CIRA, a multi-tenant cyber-incident platform for
healthcare providers. This repository contains FLAR-TD alone, with:

- a minimal coordinator and participant;
- a synthetic multi-organization dataset;
- a formal privacy accountant;
- the full evaluation.

It runs on a laptop with Python and NumPy.

## What crosses the organization boundary

| Sent to the coordinator | Never sent |
|---|---|
| 22 floating-point weight deltas, after L2 clipping and Gaussian noise | incident narratives |
| the number of resolved incidents trained on | indicators of compromise (IPs, domains, hashes) |
| round and attempt numbers | host, asset or user names |
| the clip norm and noise multiplier the participant applied | patient or staff identifiers |
| | any record, in any form |

The coordinator's database schema has no table or column that can hold record content. The test
suite dumps the coordinator database after a federation run and searches it for every
participant's narratives, references and indicator values.

## Quick start

```bash
git clone <this repository> flar-td && cd flar-td
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

pytest                                  # the test suite (about 15 s)
flar-td demo --rounds 5                 # a 5-organization federation, one OS process each, over HTTP
flar-td privacy --noise 0.35 --releases 20
```

`flar-td demo` writes sample data, enrols five fictional organizations, and starts the coordinator
as a separate process. In each round it then starts one process per organization. Each of these
processes opens only its own SQLite file, pulls the current model, trains, and submits over HTTP.
The demo prints each round's outcome, the participant process ids, and every organization's local
F1 and cumulative ε. A JSON transcript is written to `runs/demo/`.

To reproduce the evaluation (about 15 minutes on a laptop):

```bash
flar-td experiments --out results --seeds 10 --rounds 20
flar-td figures --results results
flar-td export --results results --to <paper folder>
```

`results/` holds one JSON file per experiment, and `results/figures/` holds the plots. The seeds
run consecutively from 2026, so `--seeds 10` uses 2026 to 2035; each seed changes both the
synthetic data and the noise.

`flar-td export` copies the figures into `<paper folder>/figures/` and writes LaTeX tables to
`<paper folder>/tables/`. Every number quoted in the technical report is written there too, as a
macro in `tables/numbers.tex`, so none is typed by hand. It also writes tables the report leaves
out for space: per-organization F1 and recall, the full noise sweep, and the cap, poisoning and
minimum-cohort experiments.

## How it works

```mermaid
flowchart LR
  subgraph ORG["Each organization (own process, own data store)"]
    S[("Resolved incidents")] --> F["22 behavioural features<br/>+ recorded-outcome label"]
    F --> T["Train from global w"] --> C["Clip to C"] --> N["Add N(0, z²C²)"]
    A["Apply model; explain each score"]
  end
  subgraph CO["Coordinator (no record content in its schema)"]
    V["Validate"] --> SC["Screen norms"] --> AG["Capped, trimmed<br/>weighted mean"] --> MC{"≥ 5 orgs?"}
    MC -- yes --> G{"Benchmark gate"} -- pass --> P["Publish vN"]
  end
  N -- "Δ (22 values), n, round" --> V
  P -- "pull if newer" --> A
```

- **Local model.** Regularised logistic regression in NumPy. Federated averaging needs a weight
  vector, and a linear model gives exact Shapley explanations: `wᵢ · (xᵢ − baselineᵢ)`.
- **Privacy.** Clip each update to L2 norm C, then add Gaussian noise with σ = z·C on the
  participant's side. `flar_td/privacy.py` computes the exact participant-level (ε, δ) under
  Gaussian differential privacy.
- **Robustness.** The coordinator applies five controls:
  - adaptive norm screening;
  - a per-participant weight cap, so that one large system cannot outvote the clinics;
  - a coordinate-wise trimmed mean;
  - a minimum cohort of five;
  - a benchmark gate against the published incumbent.
- **Operations.** Versions are pinned, rollback re-issues an earlier version, and redelivery is
  idempotent. A rejected round is retried with fresh contributions, not re-run.

See [docs/protocol.md](docs/protocol.md) for the API, the round state machine and configuration.
See [docs/data-format.md](docs/data-format.md) for the record format, the label rule and the
synthetic data.

## Honest limits

- **The formal guarantee at the default noise is weak.** At `noise_multiplier = 0.35`, the
  participant-level ε against the coordinator is large: run `flar-td privacy` to see it. The
  default favours utility, and its protection is practical, not formal:
  - clipping bounds what any single update can reveal;
  - noise blunts the reconstruction attacks that target small cohorts;
  - only aggregates of five or more organizations are published.

  The evaluation reports the full privacy/utility curve and the noise each target ε needs.
- **The coordinator sees individual noised updates.** There is no secure aggregation. The
  "published-model" privacy view assumes an honest coordinator.
- **`sample_count` is self-reported.** It sets a participant's aggregation weight, up to the cap,
  and a coordinator that never sees records cannot verify it. The evaluation measures what an
  attacker gains by inflating it.
- **The data is synthetic.** It is realistic in shape, but no result here measures real-world
  detection accuracy.
- **No encryption at the application layer.** The demo serves plain HTTP on localhost. A
  deployment puts TLS in front of the coordinator.

## Repository layout

```
flar_td/
  core.py          clipping, noise, screening, capped trimmed aggregation, rounds
  detector.py      the 22-feature logistic-regression detector and its explanations
  benchmark.py     the synthetic benchmark behind the publication gate
  records.py       incident records -> labels and feature rows
  privacy.py       Gaussian-DP accountant (exact), with a Rényi-DP cross-check
  participant.py   one organization's side
  coordinator.py   enrolment, intake, rounds, publication, rollback
  storage.py       participant and coordinator SQLite stores
  transport.py     in-process and HTTP transports
  server.py        the coordinator's HTTP API (standard library only)
  synth.py         the synthetic multi-organization incident generator
  simulation.py    an in-process federation for experiments and tests
  experiments.py   E1–E9; every reported number comes from here
  figures.py       plots from results/
  export.py        copies results into the paper folder as LaTeX tables and macros
  cli.py           the flar-td command
data/sample/       ten synthetic organizations (JSON Lines) with a manifest and a summary
docs/              protocol and data-format documentation
results/           experiment outputs and figures
tests/             unit, isolation, round-lifecycle, HTTP and privacy tests
```

## Citing

See [CITATION.cff](CITATION.cff). If you use FLAR-TD in research, please cite the accompanying
technical report.

## License

MIT. See [LICENSE](LICENSE).
