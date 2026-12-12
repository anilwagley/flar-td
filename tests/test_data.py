"""The synthetic federation: deterministic, safe to publish, and genuinely
different from one organization to the next."""

from __future__ import annotations

import ipaddress
import re

import numpy as np

from flar_td import records, synth
from flar_td.detector import N_FEATURES

_DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def test_generation_is_deterministic():
    profile = synth.CORE_PROFILES[2]
    assert synth.generate(profile, seed=7) == synth.generate(profile, seed=7)
    assert synth.generate(profile, seed=7) != synth.generate(profile, seed=8)


def test_resolved_counts_match_the_profiles():
    for profile in synth.ALL_PROFILES:
        assert records.labelled_count(synth.generate(profile)) == profile.resolved


def test_indicators_use_only_documentation_ranges():
    for profile in synth.CORE_PROFILES:
        for record in synth.generate(profile):
            for ioc in record["iocs"]:
                value = ioc["value"]
                if ioc["type"] == "ipv4":
                    assert any(ipaddress.ip_address(value) in net for net in _DOC_NETS)
                elif ioc["type"] in ("domain", "url", "email_address"):
                    host = re.sub(r"^https?://", "", value).split("/")[0].split("@")[-1]
                    assert host.endswith(".example")


def test_exercises_and_open_incidents_are_not_training_examples():
    rows = synth.generate(synth.CORE_PROFILES[0])
    assert any(r["is_exercise"] for r in rows)
    assert any(r["status"] not in records.RESOLVED for r in rows)
    for r in rows:
        if r["is_exercise"] or r["status"] not in records.RESOLVED:
            assert records.label_for(r) is None


def test_organizations_are_not_identically_distributed():
    """Clinics and the hospital system differ in threat mix and reporters,
    which is what makes federation worth studying here."""
    big = synth.summarize(synth.CORE_PROFILES[0], synth.generate(synth.CORE_PROFILES[0]))
    clinic_rows = synth.generate(synth.CORE_PROFILES[3]) + synth.generate(synth.CORE_PROFILES[4])
    clinic_mix = {}
    for r in clinic_rows:
        clinic_mix[r["threat_type"]] = clinic_mix.get(r["threat_type"], 0) + 1
    big_share = big["threat_mix"].get("lost_or_stolen_device", 0) / big["records"]
    clinic_share = clinic_mix.get("lost_or_stolen_device", 0) / len(clinic_rows)
    assert clinic_share > big_share
    big_tech = np.mean([r["reporter_role"] in records.TECHNICAL_ROLES for r in synth.generate(synth.CORE_PROFILES[0])])
    clinic_tech = np.mean([r["reporter_role"] in records.TECHNICAL_ROLES for r in clinic_rows])
    assert big_tech > clinic_tech


def test_labels_are_learnable_but_not_a_rule():
    X, y = records.training_set(synth.generate(synth.CORE_PROFILES[0]))
    assert X.shape == (len(y), N_FEATURES)
    serious_rate = y.mean()
    assert 0.15 < serious_rate < 0.45
    # Encryption is strongly but not perfectly associated with seriousness.
    enc = X[:, 8] == 1.0
    assert y[enc].mean() > y[~enc].mean()


def test_label_rule_matches_the_platform():
    base = {"status": "closed", "is_exercise": False, "severity": "low", "clinical_impact": "none",
            "escalated": False, "outcome": "resolved"}
    assert records.label_for(base) == 0
    assert records.label_for({**base, "severity": "high"}) == 1
    assert records.label_for({**base, "clinical_impact": "downtime_procedures"}) == 1
    assert records.label_for({**base, "escalated": True}) == 1
    assert records.label_for({**base, "outcome": "persistent"}) == 1
    assert records.label_for({**base, "status": "false_positive", "severity": "critical"}) == 0
    assert records.label_for({**base, "is_exercise": True, "severity": "critical"}) is None
    assert records.label_for({**base, "status": "contained"}) is None


def test_features_never_read_identifying_content():
    """Changing the narrative text (same length), indicator values, asset ids
    or the reference must not change the feature row."""
    record = synth.generate(synth.CORE_PROFILES[1])[10]
    altered = {
        **record,
        "narrative": "x" * len(record["narrative"]),
        "ref": "INC-0000-0000",
        "iocs": [{**i, "value": "redacted"} for i in record["iocs"]],
        "affected_assets": [{**a, "asset_id": "AST-999"} for a in record["affected_assets"]],
    }
    assert np.array_equal(
        records.feature_row(record, prior_incidents_30d=2),
        records.feature_row(altered, prior_incidents_30d=2),
    )
