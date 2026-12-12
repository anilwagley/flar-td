"""Synthetic healthcare incident data for a federation of fictional organizations.

Every organization, person-free narrative, asset and indicator here is
invented. Indicator values use only ranges reserved for documentation
(RFC 5737 addresses, RFC 2606 ``.example`` domains), so no generated value
points at a real system. CVE identifiers are real entries in the CISA Known
Exploited Vulnerabilities catalog, used as they would appear in a report.

How a record is produced
------------------------
1. Each organization has a *profile*: provider type, incident volume, threat
   mix, reporter mix, asset inventory and an operational-resilience shift.
   Profiles differ, so the federation is not identically distributed: clinics
   see mostly phishing, lost devices and misdirected disclosures and have
   little redundancy; a hospital system sees more ransomware and third-party
   events and has a security team that reports early.
2. For each incident a threat type, a time, signals, assets and indicators are
   drawn from that threat's catalogue entry.
3. A hidden seriousness score combines the observable signals with an
   unobserved term, so that the label is learnable but not a rule. This
   stands in for everything an analyst knows that never reaches a feature.
4. An analyst *records* severity, clinical impact, escalation and outcome from
   that hidden truth, with occasional under- and over-calls.
5. The training label is then derived from the recorded fields by the same
   ``label_for`` rule the platform uses. The generator never writes a label.

The generator is deterministic for a given profile and seed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from flar_td.records import Record, label_for

SECTOR = "healthcare"

HISTORY_START = datetime(2025, 1, 1, tzinfo=UTC)
HISTORY_END = datetime(2026, 6, 1, tzinfo=UTC)
EVAL_START = HISTORY_END
EVAL_END = datetime(2026, 12, 1, tzinfo=UTC)

# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

_MIX = {
    "hospital_system": {
        "phishing": 0.24, "business_email_compromise": 0.09, "ransomware": 0.07,
        "malware": 0.12, "credential_compromise": 0.10, "lost_or_stolen_device": 0.06,
        "unauthorized_access": 0.09, "third_party_breach": 0.08,
        "vulnerability_exploitation": 0.07, "ddos": 0.03, "misdirected_disclosure": 0.05,
    },
    "hospital": {
        "phishing": 0.29, "business_email_compromise": 0.09, "ransomware": 0.06,
        "malware": 0.12, "credential_compromise": 0.09, "lost_or_stolen_device": 0.08,
        "unauthorized_access": 0.08, "third_party_breach": 0.06,
        "vulnerability_exploitation": 0.05, "ddos": 0.02, "misdirected_disclosure": 0.06,
    },
    "critical_access_hospital": {
        "phishing": 0.32, "business_email_compromise": 0.10, "ransomware": 0.06,
        "malware": 0.10, "credential_compromise": 0.08, "lost_or_stolen_device": 0.10,
        "unauthorized_access": 0.06, "third_party_breach": 0.07,
        "vulnerability_exploitation": 0.04, "ddos": 0.01, "misdirected_disclosure": 0.06,
    },
    "rural_clinic": {
        "phishing": 0.35, "business_email_compromise": 0.12, "ransomware": 0.05,
        "malware": 0.08, "credential_compromise": 0.07, "lost_or_stolen_device": 0.13,
        "unauthorized_access": 0.04, "third_party_breach": 0.08,
        "vulnerability_exploitation": 0.02, "ddos": 0.0, "misdirected_disclosure": 0.06,
    },
}

_REPORTERS = {
    "hospital_system": {
        "security_analyst": 0.38, "it_staff": 0.22, "clinician": 0.18,
        "front_desk": 0.06, "administrator": 0.10, "vendor": 0.06,
    },
    "hospital": {
        "security_analyst": 0.12, "it_staff": 0.34, "clinician": 0.24,
        "front_desk": 0.10, "administrator": 0.12, "vendor": 0.08,
    },
    "critical_access_hospital": {
        "it_staff": 0.34, "clinician": 0.26, "front_desk": 0.14,
        "administrator": 0.16, "vendor": 0.10,
    },
    "rural_clinic": {
        "msp_technician": 0.20, "clinician": 0.24, "front_desk": 0.30,
        "administrator": 0.18, "vendor": 0.08,
    },
}

#: (kind, criticality, is_phi_bearing) per provider type.
_INVENTORY = {
    "hospital_system": [
        ("ehr_application", "critical", True), ("ehr_database", "critical", True),
        ("pacs_imaging", "critical", True), ("laboratory_system", "critical", True),
        ("pharmacy_system", "critical", True), ("infusion_pump_fleet", "life_safety", False),
        ("patient_monitoring", "life_safety", False), ("nurse_workstation", "important", True),
        ("revenue_cycle", "important", True), ("domain_controller", "critical", False),
        ("vpn_gateway", "important", False), ("file_server", "important", True),
        ("email_service", "standard", True), ("hr_payroll", "important", False),
        ("backup_appliance", "critical", False), ("staff_workstation", "standard", False),
        ("staff_laptop", "standard", True), ("guest_network", "standard", False),
    ],
    "hospital": [
        ("ehr_application", "critical", True), ("pacs_imaging", "critical", True),
        ("laboratory_system", "critical", True), ("infusion_pump_fleet", "life_safety", False),
        ("nurse_workstation", "important", True), ("revenue_cycle", "important", True),
        ("domain_controller", "critical", False), ("vpn_gateway", "important", False),
        ("file_server", "important", True), ("email_service", "standard", True),
        ("staff_workstation", "standard", False), ("staff_laptop", "standard", True),
    ],
    "critical_access_hospital": [
        ("ehr_application", "critical", True), ("laboratory_system", "critical", True),
        ("patient_monitoring", "life_safety", False), ("nurse_workstation", "important", True),
        ("billing_system", "important", True), ("domain_controller", "critical", False),
        ("email_service", "standard", True), ("staff_workstation", "standard", False),
        ("staff_laptop", "standard", True),
    ],
    "rural_clinic": [
        ("cloud_ehr", "critical", True), ("front_desk_pc", "important", True),
        ("exam_room_laptop", "standard", True), ("e_fax", "important", True),
        ("email_service", "standard", True), ("firewall_router", "important", False),
    ],
}


@dataclass(frozen=True, slots=True)
class Profile:
    slug: str
    name: str
    provider_type: str
    #: Resolved incidents in the training history window.
    resolved: int
    #: Shift on the hidden seriousness log-odds. Negative = more resilient
    #: (redundancy, early detection); positive = an event hurts more.
    resilience_shift: float
    #: Share of reported events that turn out to be false positives.
    false_positive_rate: float
    sector: str = SECTOR

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: The five-organization federation used throughout the documentation.
CORE_PROFILES: tuple[Profile, ...] = (
    Profile("cedar-valley-health", "Cedar Valley Health System", "hospital_system", 430, -0.35, 0.22),
    Profile("riverbend-community", "Riverbend Community Hospital", "hospital", 165, -0.10, 0.17),
    Profile("pine-hollow-cah", "Pine Hollow Critical Access Hospital", "critical_access_hospital", 62, 0.15, 0.12),
    Profile("mesa-ridge-clinic", "Mesa Ridge Rural Health Clinic", "rural_clinic", 36, 0.35, 0.10),
    Profile("lakeshore-family", "Lakeshore Family Clinic", "rural_clinic", 29, 0.40, 0.09),
)

#: Further organizations, for experiments that need a larger cohort.
EXTRA_PROFILES: tuple[Profile, ...] = (
    Profile("willow-creek-medical", "Willow Creek Medical Center", "hospital", 140, -0.05, 0.16),
    Profile("sandhill-regional", "Sandhill Regional Hospital", "critical_access_hospital", 55, 0.20, 0.12),
    Profile("granite-falls-practice", "Granite Falls Family Practice", "rural_clinic", 31, 0.30, 0.10),
    Profile("blue-spruce-clinic", "Blue Spruce Community Clinic", "rural_clinic", 26, 0.45, 0.08),
    Profile("copper-basin-health", "Copper Basin Health Center", "rural_clinic", 40, 0.25, 0.10),
)

ALL_PROFILES: tuple[Profile, ...] = CORE_PROFILES + EXTRA_PROFILES


def profiles(n: int) -> tuple[Profile, ...]:
    if not 1 <= n <= len(ALL_PROFILES):
        raise ValueError(f"between 1 and {len(ALL_PROFILES)} organizations")
    return ALL_PROFILES[:n]


# ---------------------------------------------------------------------------
# Threat catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Threat:
    techniques: tuple[str, ...]
    #: Probability of each context signal.
    signals: dict[str, float]
    #: Indicator types and the chance each appears.
    iocs: dict[str, float]
    #: Base hidden seriousness log-odds.
    base: float
    #: Probability the event occurs outside 07:00-19:00.
    off_hours: float
    #: Asset kinds this threat tends to touch (others are possible).
    targets: tuple[str, ...]
    #: Probability an indicator matches a threat-intelligence feed.
    intel: float
    #: Probability the report cites a known-exploited vulnerability.
    kev: float
    #: Typical number of affected assets (Poisson mean, plus one).
    spread: float
    narratives: tuple[str, ...] = field(default_factory=tuple)


_CATALOGUE: dict[str, Threat] = {
    "phishing": Threat(
        ("T1566", "T1566.001", "T1566.002", "T1204.001", "T1204.002"),
        {"email_vector": 0.95, "credential_event": 0.25, "off_hours": 0.0, "third_party": 0.05},
        {"url": 0.8, "domain": 0.7, "email_address": 0.8, "ipv4": 0.2, "sha256": 0.15},
        -2.4, 0.15, ("email_service", "staff_workstation", "front_desk_pc", "nurse_workstation"),
        0.45, 0.0, 0.3,
        (
            "{reporter} reported an email impersonating {lure}. {clicks} The message was "
            "removed from {mailboxes} mailboxes and the sender domain was blocked.",
            "Email gateway flagged a message with a link to a credential page styled as "
            "{lure}. {clicks} Passwords were reset as a precaution.",
            "{reporter} forwarded a suspicious attachment claiming to be {lure}. It was not "
            "opened. Sender blocked; similar messages purged.",
        ),
    ),
    "business_email_compromise": Threat(
        ("T1114.002", "T1534", "T1078", "T1566.002"),
        {"email_vector": 0.9, "credential_event": 0.7, "third_party": 0.35, "exfiltration_signal": 0.08},
        {"email_address": 0.95, "domain": 0.6, "ipv4": 0.4},
        -1.2, 0.35, ("email_service", "revenue_cycle", "billing_system", "hr_payroll"),
        0.3, 0.0, 0.4,
        (
            "A request to change {vendor} remittance details arrived from a look-alike "
            "domain. {payment} Mailbox rules forwarding finance mail were found and removed.",
            "An internal mailbox was used to send payroll-change requests after a "
            "credential reuse. {payment} Sessions revoked and MFA re-enrolled.",
        ),
    ),
    "ransomware": Threat(
        ("T1486", "T1490", "T1021.001", "T1059.001", "T1133", "T1078", "T1567.002"),
        {"encryption_observed": 0.85, "exfiltration_signal": 0.45, "off_hours": 0.0,
         "clinical_impact": 0.5, "credential_event": 0.4},
        {"sha256": 0.9, "ipv4": 0.7, "domain": 0.5, "url": 0.2},
        1.0, 0.7, ("file_server", "ehr_application", "pacs_imaging", "staff_workstation",
                   "domain_controller", "backup_appliance", "cloud_ehr", "front_desk_pc"),
        0.65, 0.35, 2.5,
        (
            "Files on {asset} were renamed with an unfamiliar extension and a ransom note "
            "appeared overnight. {impact} Affected hosts isolated; backups being verified.",
            "Endpoint protection alerted on mass file modification on {asset}. {impact} "
            "Remote access disabled pending investigation.",
            "Staff could not open documents on {asset}; a note demanding payment was found. "
            "{impact} Network segment disconnected.",
        ),
    ),
    "malware": Threat(
        ("T1204.002", "T1059.001", "T1105", "T1071.001", "T1547.001"),
        {"email_vector": 0.35, "off_hours": 0.0, "exfiltration_signal": 0.06},
        {"sha256": 0.85, "domain": 0.5, "ipv4": 0.5, "url": 0.3},
        -1.5, 0.3, ("staff_workstation", "nurse_workstation", "staff_laptop", "front_desk_pc",
                    "exam_room_laptop"),
        0.5, 0.04, 0.6,
        (
            "Antivirus quarantined a downloader on {asset}. {spread} Host reimaged.",
            "Beaconing to an unfamiliar domain was observed from {asset}. {spread} "
            "Host isolated and scanned.",
        ),
    ),
    "credential_compromise": Threat(
        ("T1078", "T1110.003", "T1110.004", "T1556", "T1133"),
        {"credential_event": 0.95, "off_hours": 0.0, "third_party": 0.1, "exfiltration_signal": 0.08},
        {"ipv4": 0.85, "domain": 0.2},
        -1.0, 0.5, ("vpn_gateway", "email_service", "ehr_application", "cloud_ehr",
                    "domain_controller"),
        0.4, 0.08, 0.5,
        (
            "Sign-ins to {asset} from an unexpected country followed repeated failures. "
            "{account} Password reset and sessions revoked.",
            "An MFA prompt was approved by a user who had not signed in. {account} "
            "Account disabled and reviewed.",
        ),
    ),
    "lost_or_stolen_device": Threat(
        ("T1005",),
        {"device_loss": 0.98, "off_hours": 0.0},
        {},
        -2.2, 0.45, ("staff_laptop", "exam_room_laptop"),
        0.0, 0.0, 0.05,
        (
            "{reporter} reported a {device} missing after {where}. {encryption}",
            "A {device} was left in a vehicle that was broken into. {encryption}",
        ),
    ),
    "unauthorized_access": Threat(
        ("T1078", "T1213"),
        {"credential_event": 0.2, "off_hours": 0.0},
        {},
        -1.5, 0.3, ("ehr_application", "cloud_ehr", "laboratory_system"),
        0.0, 0.0, 0.1,
        (
            "Access monitoring flagged a staff account viewing records with no care "
            "relationship. {scope} Referred to the privacy officer.",
            "A user accessed a chart outside their department. {scope} Access reviewed "
            "with the manager.",
        ),
    ),
    "third_party_breach": Threat(
        ("T1199", "T1195.002"),
        {"third_party": 0.98, "exfiltration_signal": 0.4, "off_hours": 0.0},
        {"domain": 0.3},
        -0.4, 0.3, ("revenue_cycle", "billing_system", "laboratory_system", "cloud_ehr"),
        0.2, 0.15, 0.2,
        (
            "{vendor} notified us of an intrusion in their environment that may include "
            "data they process for us. {scope} Contract and notification obligations under review.",
            "A clearinghouse outage at {vendor} interrupted claims and eligibility checks. "
            "{scope} Manual workarounds in place.",
        ),
    ),
    "vulnerability_exploitation": Threat(
        ("T1190", "T1133", "T1505.003", "T1059.004"),
        {"off_hours": 0.0, "credential_event": 0.3, "exfiltration_signal": 0.25,
         "encryption_observed": 0.08},
        {"ipv4": 0.9, "url": 0.4, "sha256": 0.4},
        -0.3, 0.6, ("vpn_gateway", "firewall_router", "file_server", "domain_controller"),
        0.7, 0.85, 0.9,
        (
            "Scanning of {asset} matched exploitation of {cve}. {patch}",
            "A web shell was found on {asset} after the vendor advisory for {cve}. {patch}",
        ),
    ),
    "ddos": Threat(
        ("T1498", "T1499"),
        {"off_hours": 0.0, "clinical_impact": 0.15},
        {"ipv4": 0.95},
        -1.6, 0.5, ("vpn_gateway", "email_service", "guest_network"),
        0.5, 0.0, 0.3,
        (
            "Traffic flood against {asset} slowed the patient portal for {minutes} minutes. "
            "Upstream filtering engaged.",
        ),
    ),
    "misdirected_disclosure": Threat(
        ("T1048",),
        {"email_vector": 0.5, "off_hours": 0.0},
        {"email_address": 0.4},
        -2.0, 0.1, ("e_fax", "email_service"),
        0.0, 0.0, 0.0,
        (
            "A referral was faxed to the wrong number. {scope} The recipient confirmed "
            "destruction.",
            "A results email went to a similarly named external address. {scope} Recall "
            "requested and recipient contacted.",
        ),
    ),
}

_LURES = ("a parcel carrier", "the payroll portal", "a shared document service",
          "the health plan", "an e-signature request", "IT support", "a voicemail service")
_VENDORS = ("a billing vendor", "the clearinghouse", "a transcription service",
            "the laboratory partner", "a staffing agency", "the EHR hosting provider")
_DEVICES = ("laptop", "tablet", "encrypted USB drive", "workstation-on-wheels laptop")
_KEV_CVES = ("CVE-2023-4966", "CVE-2024-3400", "CVE-2023-34362", "CVE-2021-44228",
             "CVE-2024-1709", "CVE-2023-20198", "CVE-2023-3519", "CVE-2024-21762",
             "CVE-2023-27997", "CVE-2022-47966")
_FEEDS = ("sector-isac", "community-feed", "commercial-feed", "government-advisory")
_SUSPICIOUS_WORDS = ("secure", "verify", "docs", "portal", "billing", "update", "account",
                     "invoice", "benefits", "signin")

#: Weights on the hidden seriousness log-odds for observable signals.
_HIDDEN_WEIGHTS = {
    "encryption_observed": 2.4,
    "exfiltration_signal": 1.9,
    "clinical_signal_on_critical": 1.7,
    "kev": 1.1,
    "credential_event": 0.5,
    "phi_bearing": 0.55,
    "many_assets": 0.6,
    "off_hours": 0.35,
    "intel_match": 0.4,
    "device_unencrypted": 1.6,
}
#: Standard deviation of the unobserved component of seriousness.
_UNOBSERVED_SD = 0.9
#: Calibrates the overall serious share of resolved incidents to roughly a
#: quarter, in line with the share recorded as High or Critical in practice.
_BASE_OFFSET = -1.0


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _seed_for(profile: Profile, seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"{profile.slug}|{seed}|{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _ioc_value(rng: np.random.Generator, kind: str) -> str:
    if kind == "ipv4":
        net = ("192.0.2", "198.51.100", "203.0.113")[int(rng.integers(3))]
        return f"{net}.{int(rng.integers(1, 255))}"
    word = _SUSPICIOUS_WORDS[int(rng.integers(len(_SUSPICIOUS_WORDS)))]
    other = _SUSPICIOUS_WORDS[int(rng.integers(len(_SUSPICIOUS_WORDS)))]
    domain = f"{word}-{other}{int(rng.integers(2, 99))}.example"
    if kind == "domain":
        return domain
    if kind == "url":
        return f"https://{domain}/{other}/login"
    if kind == "email_address":
        return f"{word}@{domain}"
    if kind == "sha256":
        return rng.bytes(32).hex()
    raise ValueError(kind)


def _event_time(rng: np.random.Generator, start: datetime, end: datetime, off_hours_p: float) -> datetime:
    span_days = (end - start).days
    day = start + timedelta(days=int(rng.integers(span_days)))
    if rng.random() < off_hours_p:
        hour = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 19, 20, 21, 22, 23]))
    else:
        hour = int(rng.choice(range(7, 19), p=_BUSINESS_HOURS))
    # Attackers favour weekends for disruptive events; user-reported events
    # cluster on weekdays. Nudge the day accordingly.
    if off_hours_p >= 0.5 and day.weekday() < 5 and rng.random() < 0.25:
        day += timedelta(days=5 - day.weekday())
    if off_hours_p < 0.3 and day.weekday() >= 5 and rng.random() < 0.7:
        day -= timedelta(days=day.weekday() - 4)
    when = day.replace(hour=hour, minute=int(rng.integers(60)), second=int(rng.integers(60)))
    return min(when, end - timedelta(seconds=1))


_BUSINESS_HOURS = np.array([5, 9, 11, 11, 10, 7, 8, 10, 10, 9, 6, 4], dtype=float)
_BUSINESS_HOURS /= _BUSINESS_HOURS.sum()


def _narrative(rng: np.random.Generator, threat: str, spec: Threat, ctx: dict[str, Any]) -> str:
    template = spec.narratives[int(rng.integers(len(spec.narratives)))]
    # Narrative details agree with the recorded outcome, as an analyst's write-up would.
    clicks = int(rng.choice([1, 2, 3, 4])) if ctx["serious"] else int(rng.choice([0, 0, 0, 1]))
    fills = {
        "reporter": ctx["reporter_phrase"],
        "lure": _LURES[int(rng.integers(len(_LURES)))],
        "clicks": (
            "No one entered credentials." if clicks == 0
            else f"{clicks} user{'s' if clicks > 1 else ''} opened the link before it was reported."
        ),
        "mailboxes": int(rng.integers(3, 160)),
        "vendor": _VENDORS[int(rng.integers(len(_VENDORS)))],
        "payment": (
            "A payment was released before the change was questioned."
            if ctx["serious"] else "Finance verified by phone; no payment was made."
        ),
        "asset": ctx["asset_phrase"],
        "impact": (
            "Clinical staff moved to downtime procedures." if ctx["clinical"]
            else "No clinical systems were affected."
        ),
        "spread": "Two further hosts showed the same file." if ctx["many"] else "No other host affected.",
        "account": (
            "Mailbox rules and data access by the session are under review."
            if ctx["serious"] else "No data access was found in the session logs."
        ),
        "device": _DEVICES[int(rng.integers(len(_DEVICES)))],
        "where": ("a home visit", "a conference", "a shift change", "a vehicle stop")[int(rng.integers(4))],
        "encryption": (
            "The device was not confirmed as encrypted."
            if ctx["device_unencrypted"] or ctx["serious"]
            else "Full-disk encryption was confirmed; remote wipe issued."
        ),
        "scope": (
            "Records for multiple patients were involved." if ctx["serious"]
            else "A single record was involved."
        ),
        "cve": ctx["cve"] or "a published advisory",
        "patch": (
            "Evidence of follow-on activity was found; the appliance was rebuilt."
            if ctx["serious"] else "Patched the same day; no follow-on activity found."
        ),
        "minutes": int(rng.integers(10, 180)),
    }
    text = template.format(**fills)
    if ctx["false_positive"]:
        text += " " + (
            "On review the activity was legitimate; closed as a false positive.",
            "The alert was traced to an approved change; no compromise.",
            "The sender was a known vendor using a new domain; no action needed.",
        )[int(rng.integers(3))]
    if rng.random() < 0.35:
        text += " " + (
            "Timeline and actions recorded in the incident log.",
            "Leadership was briefed.",
            "Users were reminded of the reporting procedure.",
            "Logs were preserved for review.",
        )[int(rng.integers(4))]
    return text


_REPORTER_PHRASES = {
    "security_analyst": "The security team",
    "it_staff": "IT staff",
    "msp_technician": "The managed service provider",
    "clinician": "A nurse",
    "front_desk": "Front desk staff",
    "administrator": "The practice administrator",
    "vendor": "A vendor contact",
}


def _incident(
    rng: np.random.Generator,
    profile: Profile,
    inventory: list[dict[str, Any]],
    when: datetime,
    threat: str,
    index: int,
    exercise: bool,
) -> tuple[Record, float]:
    spec = _CATALOGUE[threat]
    signals = {
        name: bool(rng.random() < p) for name, p in spec.signals.items() if name != "off_hours"
    }
    signals["off_hours"] = when.hour < 7 or when.hour >= 19

    # Assets: one likely target, plus spread.
    targets = [a for a in inventory if a["kind"] in spec.targets] or inventory
    count = 1 + int(rng.poisson(spec.spread))
    chosen = [targets[int(rng.integers(len(targets)))]]
    for _ in range(count - 1):
        pool = targets if rng.random() < 0.6 else inventory
        candidate = pool[int(rng.integers(len(pool)))]
        if candidate not in chosen:
            chosen.append(candidate)
    if threat in ("unauthorized_access", "misdirected_disclosure", "lost_or_stolen_device") and rng.random() < 0.6:
        chosen = chosen[:1]

    iocs = [
        {"type": kind, "value": _ioc_value(rng, kind)}
        for kind, p in spec.iocs.items()
        if rng.random() < p
    ]
    for _ in range(int(rng.poisson(0.6)) if iocs else 0):
        kind = iocs[int(rng.integers(len(iocs)))]["type"]
        iocs.append({"type": kind, "value": _ioc_value(rng, kind)})

    intel_matches = []
    if iocs:
        for _ in range(int(rng.binomial(len(iocs), spec.intel))):
            intel_matches.append(
                {"source": _FEEDS[int(rng.integers(len(_FEEDS)))],
                 "confidence": int(rng.integers(35, 100))}
            )
    kev = [_KEV_CVES[int(rng.integers(len(_KEV_CVES)))]] if rng.random() < spec.kev else []
    device_unencrypted = threat == "lost_or_stolen_device" and rng.random() < (
        0.12 if profile.provider_type == "hospital_system" else 0.3
    )
    critical_touched = any(a["criticality"] in ("critical", "life_safety") for a in chosen)
    phi = any(a["is_phi_bearing"] for a in chosen)

    # Hidden seriousness: observable drivers + organization + unobserved.
    w = _HIDDEN_WEIGHTS
    z = spec.base + _BASE_OFFSET + profile.resilience_shift
    z += w["encryption_observed"] * signals.get("encryption_observed", False)
    z += w["exfiltration_signal"] * signals.get("exfiltration_signal", False)
    z += w["clinical_signal_on_critical"] * (signals.get("clinical_impact", False) and critical_touched)
    z += w["kev"] * bool(kev)
    z += w["credential_event"] * signals.get("credential_event", False)
    z += w["phi_bearing"] * phi
    z += w["many_assets"] * (len(chosen) >= 3)
    z += w["off_hours"] * signals["off_hours"]
    z += w["intel_match"] * bool(intel_matches)
    z += w["device_unencrypted"] * device_unencrypted
    z += float(rng.normal(0.0, _UNOBSERVED_SD))
    serious = bool(rng.random() < _sigmoid(z))

    false_positive = (not serious) and rng.random() < profile.false_positive_rate / 0.6
    if false_positive:
        # A benign event: most alarming signals were misread.
        for name in ("encryption_observed", "exfiltration_signal", "clinical_impact"):
            signals[name] = signals.get(name, False) and rng.random() < 0.15

    reporter = _choice(rng, _REPORTERS[profile.provider_type])

    # The analyst's record.
    clinical = "none"
    if serious and signals.get("clinical_impact") and critical_touched:
        resilience = profile.resilience_shift
        clinical = _choice(rng, {
            "degraded": 0.45 - 0.2 * resilience,
            "downtime_procedures": 0.40 + 0.25 * resilience,
            "diversion": 0.10 + 0.05 * max(0.0, -resilience) if profile.provider_type != "rural_clinic" else 0.0,
        })
    elif not serious and signals.get("clinical_impact") and rng.random() < 0.3:
        clinical = "minimal"

    if serious:
        severity = _choice(rng, {"high": 0.55, "critical": 0.45 if clinical != "none" else 0.25})
        if rng.random() < 0.07:  # under-called: a serious event recorded as routine
            severity, clinical = "medium", "none"
    else:
        severity = _choice(rng, {"informational": 0.15, "low": 0.5, "medium": 0.35})
        if rng.random() < 0.04:  # over-called
            severity = "high"
    escalated = serious and severity != "medium" and rng.random() < 0.3
    outcome = None
    if serious and severity != "medium":
        outcome = _choice(rng, {"resolved": 0.8, "escalated": 0.12, "persistent": 0.08})
    elif not false_positive:
        outcome = "resolved"

    if exercise:
        status = "closed"
    elif false_positive:
        status = "false_positive"
    else:
        status = "closed"

    cve = kev[0] if kev else None
    asset_phrase = chosen[0]["kind"].replace("_", " ")
    ctx = {
        "serious": serious, "clinical": clinical not in ("none", "minimal"),
        "false_positive": false_positive,
        "many": len(chosen) >= 3, "device_unencrypted": device_unencrypted,
        "cve": cve, "asset_phrase": f"the {asset_phrase}",
        "reporter_phrase": _REPORTER_PHRASES[reporter],
    }
    record: Record = {
        "id": f"{profile.slug}:{index:05d}",
        "ref": f"INC-{when.year}-{index:04d}",
        "detected_at": when.isoformat(),
        "threat_type": threat,
        "status": status,
        "is_exercise": exercise,
        "severity": severity,
        "clinical_impact": clinical,
        "escalated": escalated,
        "outcome": outcome,
        "attack_techniques": sorted(
            set(rng.choice(spec.techniques, size=min(len(spec.techniques), 1 + int(rng.poisson(1.2))), replace=False).tolist())
        ),
        "context_signals": {k: v for k, v in signals.items() if v},
        "affected_assets": [
            {"asset_id": a["asset_id"], "kind": a["kind"], "criticality": a["criticality"],
             "is_phi_bearing": a["is_phi_bearing"]}
            for a in chosen
        ],
        "iocs": iocs,
        "intel_matches": intel_matches,
        "kev_cves": kev,
        "reporter_role": reporter,
        "narrative": _narrative(rng, threat, spec, ctx),
        "recurrence_of": None,
    }
    return record, z


def _inventory(profile: Profile) -> list[dict[str, Any]]:
    return [
        {"asset_id": f"AST-{i + 1:03d}", "kind": kind, "criticality": crit, "is_phi_bearing": phi}
        for i, (kind, crit, phi) in enumerate(_INVENTORY[profile.provider_type])
    ]


def generate(
    profile: Profile,
    *,
    seed: int = 2026,
    window: str = "history",
    resolved: int | None = None,
    open_fraction: float = 0.04,
    exercise_fraction: float = 0.03,
    index_offset: int | None = None,
) -> list[Record]:
    """Incidents for one organization, sorted by detection time.

    ``window="history"`` covers 2025-01 to 2026-05 and is what the organization
    trains on. ``window="evaluation"`` covers 2026-06 to 2026-11 and is held out:
    it is only used to measure how well a model does on incidents it has not seen.
    ``resolved`` sets how many resolved, non-exercise incidents to produce.
    Open incidents and tabletop exercises are added on top, as a real incident
    log has them; neither is a training example.
    """
    if window not in ("history", "evaluation"):
        raise ValueError("window is 'history' or 'evaluation'")
    start, end = (HISTORY_START, HISTORY_END) if window == "history" else (EVAL_START, EVAL_END)
    if index_offset is None:
        index_offset = 0 if window == "history" else 50_000
    target = profile.resolved if resolved is None else resolved
    rng = np.random.default_rng(_seed_for(profile, seed, window))
    inventory = _inventory(profile)
    mix = _MIX[profile.provider_type]

    n_open = int(round(target * open_fraction)) if window == "history" else 0
    n_exercise = int(round(target * exercise_fraction)) if window == "history" else 0
    plan: list[tuple[str, bool, bool]] = (
        [("resolved", False, False)] * target
        + [("open", False, True)] * n_open
        + [("exercise", True, False)] * n_exercise
    )
    events = []
    for _kind, exercise, still_open in plan:
        threat = _choice(rng, mix)
        when = _event_time(rng, start, end, _CATALOGUE[threat].off_hours)
        if still_open:
            when = end - timedelta(days=int(rng.integers(1, 20)), hours=int(rng.integers(24)))
        events.append((when, threat, exercise, still_open))
    events.sort(key=lambda e: e[0])

    records: list[Record] = []
    last_by_threat: dict[str, Record] = {}
    for i, (when, threat, exercise, still_open) in enumerate(events):
        record, _ = _incident(rng, profile, inventory, when, threat, index_offset + i + 1, exercise)
        if exercise:
            record["narrative"] = "Tabletop exercise: " + record["narrative"]
        if still_open:
            record["status"] = _choice(rng, {"triage": 0.3, "contained": 0.4, "recovering": 0.3})
            record["outcome"] = None
        previous = last_by_threat.get(threat)
        if (
            previous is not None
            and not exercise
            and when - datetime.fromisoformat(previous["detected_at"]) <= timedelta(days=30)
            and rng.random() < 0.5
        ):
            record["recurrence_of"] = previous["ref"]
        if not exercise:
            last_by_threat[threat] = record
        records.append(record)
    return records


def summarize(profile: Profile, records: Sequence[Record]) -> dict[str, Any]:
    labels = [label_for(r) for r in records]
    resolved = [lbl for lbl in labels if lbl is not None]
    threats: dict[str, int] = {}
    for r in records:
        threats[r["threat_type"]] = threats.get(r["threat_type"], 0) + 1
    return {
        "slug": profile.slug,
        "name": profile.name,
        "provider_type": profile.provider_type,
        "sector": profile.sector,
        "records": len(records),
        "resolved": len(resolved),
        "serious": int(sum(resolved)),
        "serious_rate": round(sum(resolved) / len(resolved), 4) if resolved else 0.0,
        "false_positive": sum(1 for r in records if r["status"] == "false_positive"),
        "open": sum(1 for r in records if r["status"] not in ("closed", "false_positive")),
        "exercises": sum(1 for r in records if r["is_exercise"]),
        "threat_mix": dict(sorted(threats.items(), key=lambda kv: -kv[1])),
    }


def write_federation(out: str | Path, n: int = 5, seed: int = 2026) -> list[dict[str, Any]]:
    """Write one JSONL file per organization plus a manifest and a summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    manifest = {"seed": seed, "sector": SECTOR, "organizations": []}
    for profile in profiles(n):
        records = generate(profile, seed=seed)
        path = out / f"{profile.slug}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for record in records:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        manifest["organizations"].append({**profile.to_dict(), "file": path.name})
        summaries.append(summarize(profile, records))
    (out / "federation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries


def read_records(path: str | Path) -> list[Record]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
