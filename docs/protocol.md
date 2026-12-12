# Protocol and operation

## Roles

- **Participant.** One per organization. It reads only its own data store, trains locally, and
  sends a `ModelUpdate`. It authenticates with a bearer token issued at enrolment. The token is
  the participant's identity: no request carries a tenant id or a sector.
- **Coordinator.** Receives updates, runs rounds, and publishes versioned global models per
  sector. Its schema (`flar_td/storage.py`, `COORDINATOR_SCHEMA`) has no table or column that can
  hold an incident, a narrative or an indicator.
- **Operator.** Triggers rounds (on a schedule in a deployment) and rollbacks. Uses a separate
  operator token.

## Endpoints

| Method | Path | Caller | Purpose |
|---|---|---|---|
| GET | `/v1/round` | participant | open round `r`, attempt `a`, `clip_norm`, `noise_multiplier`, feature names |
| POST | `/v1/updates` | participant | submit one update |
| GET | `/v1/model?have=N` | participant | current model if newer than version `N`, else `null` |
| GET | `/v1/admin/status` | operator | versions, open rounds, pending contributions |
| POST | `/v1/admin/round` | operator | run a round for every sector |
| POST | `/v1/admin/rollback` | operator | `{"sector": "...", "version": N}` |
| GET | `/v1/admin/log` | operator | the round log |

### The update

```json
{
  "round": 4,
  "attempt": 1,
  "delta": [0.0132, -0.0841, "... 22 values in FEATURE_NAMES order ..."],
  "sample_count": 165,
  "clip_norm": 1.0,
  "noise_multiplier": 0.35
}
```

The coordinator refuses an update that:

- carries any field other than these six (422);
- has a `delta` of the wrong length, or one that contains non-numbers or non-finite values (422);
- has a `sample_count` that is not a positive integer (422);
- declares a `clip_norm` or `noise_multiplier` different from the federation's (422). A
  participant cannot contribute with weaker privacy than agreed;
- is for a round or attempt that is not open (409).

A redelivery of the same `(participant, round, attempt)` replaces the earlier copy. It is never
counted twice.

## Rounds

For each sector the open round is `latest version + 1`. Running a round:

1. **Screen** each pending update for the open `(round, attempt)`: wrong shape, non-finite values,
   `sample_count <= 0`, or `‖Δ‖₂ > max(5 × median norm, 3C)`. Screened-out updates are marked
   rejected and the reason is logged.
2. **Minimum cohort.** With fewer than `min_contributors` accepted, nothing happens. The updates
   stay pending and the round reports **waiting**, with the shortfall. A late participant can
   still complete the cohort.
3. **Aggregate.** `w ← w + Σₖ pₖ Δₖ` where `pₖ ∝ min(nₖ, cap)`, computed as a coordinate-wise
   trimmed weighted mean. `floor(K × trim_fraction)` values are trimmed from each end per
   coordinate. At `K = 5` and `trim_fraction = 0.10` nothing is trimmed, and the coordinator says so
   (`readiness.trimming_active = false`).
4. **Benchmark gate** (from version 2 on). The candidate's F1 on the synthetic benchmark
   `synthetic-v1` is compared with the published incumbent's. A drop greater than
   `max_regression` **rejects** the attempt: its updates are discarded and attempt `a + 1` opens.
   Participants then contribute again, with fresh noise. Re-running the same updates would
   reproduce the same rejection forever.
5. **Publish** version `r`. Attempt resets to 1.

**Rollback** re-issues an earlier version `v` as version `max + 1`. Participants pull it like any
other new version. Open updates, which were trained against the model being replaced, are
discarded.

## Configuration

All settings are in `FlarConfig` (`flar_td/config.py`). Load them from a JSON file with
`--config`. Every participant and the coordinator must agree on `clip_norm` and
`noise_multiplier`.

| Setting | Default | Range | Meaning |
|---|---|---|---|
| `clip_norm` (C) | 1.0 | 0.1 – 10 | L2 bound on one update; the sensitivity unit |
| `noise_multiplier` (z) | 0.35 | 0 – 64 | Gaussian noise σ = z·C, added by the participant |
| `min_local_samples` | 20 | 5 – 1000 | a participant with fewer resolved incidents does not contribute |
| `min_contributors` | 5 | 3 – 100 | a round with fewer accepted updates publishes nothing |
| `contributor_weight_cap` | 500 | 10 – 10⁹ | ceiling on one participant's aggregation weight |
| `trim_fraction` | 0.10 | 0 – 0.4 | trimmed from each end, per coordinate |
| `max_regression` | 0.02 | 0 – 0.5 | largest benchmark F1 drop a candidate may show |
| `model_pull_seconds` | 300 | 5 – 86400 | participant poll interval (deployment) |

## Privacy accounting

`flar-td privacy --noise 0.35 --releases 20` prints the participant-level (ε, δ) against the
coordinator. The analysis is in `flar_td/privacy.py`:

- the neighbouring relation is "replace one participant's entire dataset", so the sensitivity
  is 2C;
- each submission is a Gaussian mechanism with μ = 2/z;
- T submissions compose to √T·μ exactly in Gaussian DP;
- conversion to (ε, δ) is exact.

Every submission counts as a release, including a retry after a gate rejection. A participant
reports its own running total (`Participant.privacy_report()`).

## Running the processes yourself

```bash
flar-td generate --out data/sample
flar-td coordinator init  --db run/coordinator.sqlite --federation data/sample/federation.json --tokens run/tokens
flar-td coordinator serve --db run/coordinator.sqlite --operator-token-file run/tokens/operator.token &

# in one shell per organization
flar-td participant --name lakeshore-family --db run/lakeshore-family.sqlite \
    --data data/sample/lakeshore-family.jsonl --coordinator http://127.0.0.1:8765 \
    --token-file run/tokens/lakeshore-family.token --sync --contribute

# operator
curl -X POST -H "Authorization: Bearer $(cat run/tokens/operator.token)" http://127.0.0.1:8765/v1/admin/round
```

`flar-td demo` does exactly this. It starts the coordinator as one process and each organization
as its own process per round, and writes a transcript to `runs/demo/demo-transcript.json`.
