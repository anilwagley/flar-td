# Incident record format

A participant's data store holds one JSON object per incident. The sample
files in `data/sample/` are JSON Lines: one record per line. Everything in
them is synthetic (see [Synthetic data](#synthetic-data)).

| Field | Type | Used by the model as |
|---|---|---|
| `id` | string | identifier only (never a feature) |
| `ref` | string, e.g. `INC-2025-0042` | identifier only |
| `detected_at` | ISO 8601 timestamp | `weekend`; `off_hours` arrives as a context signal; window for `prior_incidents_30d` |
| `threat_type` | string | not a feature (the model learns from signals, not from the analyst's category) |
| `status` | `closed`, `false_positive`, or an open status (`triage`, `contained`, `recovering`) | decides whether the record is a training example |
| `is_exercise` | bool | exercises are never training examples |
| `severity` | `informational` … `critical`, recorded by a person | label input |
| `clinical_impact` | `none`, `minimal`, `degraded`, `downtime_procedures`, `diversion` | label input |
| `escalated` | bool | label input |
| `outcome` | `resolved`, `escalated`, `persistent` or null | label input |
| `attack_techniques` | MITRE ATT&CK technique ids | `attack_technique_count` |
| `context_signals` | object of booleans: `off_hours`, `credential_event`, `email_vector`, `encryption_observed`, `exfiltration_signal`, `clinical_impact`, `third_party`, `device_loss` | one feature each |
| `affected_assets` | list of `{asset_id, kind, criticality, is_phi_bearing}` | `asset_criticality` (highest), `phi_bearing_asset`, `affected_asset_count` |
| `iocs` | list of `{type, value}` | `ioc_type_diversity` (types only; values are never read) |
| `intel_matches` | list of `{source, confidence}` | `indicator_match_count`, `indicator_max_confidence` |
| `kev_cves` | list of CVE ids | `kev_exposure` |
| `reporter_role` | `security_analyst`, `it_staff`, `msp_technician`, `clinician`, `front_desk`, `administrator`, `vendor` | `reporter_is_technical` |
| `narrative` | free text | `narrative_length_bucket` (length only; the text is never read) |
| `recurrence_of` | `ref` of an earlier incident or null | `similar_incident_30d` |

## The label

An incident is a training example only when it is resolved (`closed` or
`false_positive`) and is not an exercise. The label is 1 ("turned out
serious") when a person recorded any of:

- severity `high` or `critical`;
- clinical impact `degraded`, `downtime_procedures` or `diversion`;
- escalation;
- outcome `escalated` or `persistent`.

A false positive is always 0. The label is never a model's earlier score.

## The feature vector

22 values, in this order, which is part of the wire format: `bias`,
`indicator_match_count`, `indicator_max_confidence`, `kev_exposure`,
`attack_technique_count`, `off_hours`, `credential_event`, `email_vector`,
`encryption_observed`, `exfiltration_signal`, `clinical_impact`,
`third_party`, `device_loss`, `asset_criticality`, `phi_bearing_asset`,
`affected_asset_count`, `ioc_type_diversity`, `narrative_length_bucket`,
`reporter_is_technical`, `prior_incidents_30d`, `similar_incident_30d`,
`weekend`. Counts are squashed with `log1p(n) / log1p(20)`. New features are
appended, never reordered.

## Synthetic data

`flar_td/synth.py` generates every record. Organizations, narratives, assets
and indicators are invented. Indicator values use only ranges reserved for
documentation: IPv4 addresses from 192.0.2.0/24, 198.51.100.0/24 and
203.0.113.0/24 (RFC 5737), and domains under `.example` (RFC 2606). CVE ids
are real entries in the CISA Known Exploited Vulnerabilities catalog. A test
(`tests/test_data.py`) enforces the address and domain rules.

Each organization has a profile: provider type, incident volume, threat mix,
reporter mix, asset inventory and a resilience shift. A hidden seriousness
score combines observable signals with an unobserved term; an analyst then
records severity, clinical impact, escalation and outcome from that hidden
truth, with occasional under- and over-calls; and the label is derived from
those recorded fields. The generator never writes a label.

The training history covers 2025-01-01 to 2026-05-31. The evaluation window
(2026-06-01 to 2026-11-30) is generated separately and is never trained on.

To regenerate: `flar-td generate --out data/sample --organizations 10 --seed 2026`.
