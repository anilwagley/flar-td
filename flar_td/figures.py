"""Figures from ``results/*.json``. Requires matplotlib (``pip install flar-td[figures]``).

Colour follows the method, never its position: FLAR-TD is always blue,
local-only orange, FLAR-TD without noise aqua, pooled yellow. Every figure
is written as PDF (for LaTeX) and PNG (for the README and screenshots).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# Moonrise3 (Wes Anderson palette, karthik/wesanderson): #85D4E3 #F4B5BD #9C964A #CDC08C #FAD77B.
# Its hues are kept, but deepened in OKLCH for marks on white paper: as published, four of the
# five are too light for a line on white, and the khaki and yellow are indistinguishable.
# The four series below pass lightness, chroma, colour-vision-deficiency and normal-vision
# separation checks; the rose and the gold are below 3:1 against white, so every figure keeps a
# legend and the paper keeps tables of the same numbers.
METHOD_COLORS = {
    "flar_td": "#0b79a0",           # sky blue  (#85D4E3, deepened)
    "local_only": "#e28597",        # rose      (#F4B5BD, deepened)
    "flar_td_no_noise": "#857d28",  # olive     (#9C964A, deepened)
    "pooled": "#e3a939",            # gold      (#FAD77B / #CDC08C, deepened)
    "always_serious": "#8c8c8c",
}
METHOD_LABELS = {
    "flar_td": "FLAR-TD (z = 0.35)",
    "local_only": "Local only",
    "flar_td_no_noise": "FLAR-TD, no noise",
    "pooled": "Pooled data (not deployable)",
    "always_serious": "Always 'serious'",
}
# Moonrise3 has three hue families (blue, pink, olive-to-yellow), so a fifth series needs a hue
# it lacks: a russet in the same earthy register, used only by the five-group stacked bar.
SERIES = ["#0b79a0", "#e28597", "#857d28", "#e3a939", "#833f27"]
SHORT = {
    "cedar-valley-health": "Health system\n(430)",
    "riverbend-community": "Community hosp.\n(165)",
    "pine-hollow-cah": "Critical access\n(62)",
    "mesa-ridge-clinic": "Rural clinic A\n(36)",
    "lakeshore-family": "Rural clinic B\n(29)",
}
#: Narrower labels for the two-panel bar chart.
STACKED = {
    "cedar-valley-health": "Health\nsystem\n(430)",
    "riverbend-community": "Comm.\nhospital\n(165)",
    "pine-hollow-cah": "Critical\naccess\n(62)",
    "mesa-ridge-clinic": "Rural\nclinic A\n(36)",
    "lakeshore-family": "Rural\nclinic B\n(29)",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })


def _save(fig: Any, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)


def _load(results: Path, name: str) -> dict[str, Any] | None:
    path = results / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------------------


def fig_data(results: Path, out: Path) -> None:
    data = _load(results, "data_summary")
    if not data:
        return
    groups = {
        "Email-borne (phishing, BEC)": ("phishing", "business_email_compromise"),
        "Malware and ransomware": ("malware", "ransomware"),
        "Account and access misuse": ("credential_compromise", "unauthorized_access"),
        "Device loss, misdirected disclosure": ("lost_or_stolen_device", "misdirected_disclosure"),
        "Third party, exploitation, DDoS": ("third_party_breach", "vulnerability_exploitation", "ddos"),
    }
    orgs = [o for o in data["organizations"] if o["slug"] in SHORT]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [3, 1.3]})
    ys = range(len(orgs))
    left = [0.0] * len(orgs)
    for (label, keys), color in zip(groups.items(), SERIES, strict=True):
        shares = [sum(o["threat_mix"].get(k, 0) for k in keys) / o["records"] for o in orgs]
        ax.barh(list(ys), shares, left=left, color=color, height=0.62, label=label,
                edgecolor="white", linewidth=1.0)
        left = [a + b for a, b in zip(left, shares, strict=True)]
    ax.set_yticks(list(ys), [SHORT[o["slug"]].replace("\n", " ") for o in orgs])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of incidents in the training history")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.62, -0.22), ncol=3, fontsize=7)

    rates = [o["serious_rate"] for o in orgs]
    ax2.barh(list(ys), rates, color=METHOD_COLORS["flar_td"], height=0.62)
    for y, o in zip(ys, orgs, strict=True):
        ax2.text(o["serious_rate"] + 0.01, y, f"{o['serious']}/{o['resolved']}", va="center",
                 fontsize=7, color=TEXT)
    ax2.set_yticks(list(ys), [""] * len(orgs))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.6)
    ax2.set_xlabel("Serious share of resolved")
    ax2.grid(axis="x", color=GRID)
    ax2.grid(axis="y", visible=False)
    _save(fig, out, "fig_data_overview")


def fig_utility(results: Path, out: Path) -> None:
    e1 = _load(results, "e1_utility")
    if not e1:
        return
    methods = ["local_only", "flar_td", "flar_td_no_noise", "pooled"]
    orgs = list(SHORT)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    width = 0.2
    for ax, metric, title in ((axes[0], "f1", "F1"), (axes[1], "recall", "Recall")):
        for i, m in enumerate(methods):
            vals = [e1["methods"][m][o][metric]["mean"] for o in orgs]
            errs = [e1["methods"][m][o][metric]["std"] for o in orgs]
            xs = [j + (i - 1.5) * width for j in range(len(orgs))]
            ax.bar(xs, vals, width=width * 0.9, color=METHOD_COLORS[m], label=METHOD_LABELS[m],
                   yerr=errs, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": MUTED})
        if metric == "f1":
            # The text compares F1 with calling every incident serious; mark that level for
            # each organization. (Its recall is trivially 1, so the recall panel has no marker.)
            for j, o in enumerate(orgs):
                level = e1["methods"]["always_serious"][o]["f1"]["mean"]
                ax.hlines(level, j - 2 * width, j + 2 * width, colors=METHOD_COLORS["always_serious"],
                          linestyles=(0, (1, 1.5)), linewidth=1.5, zorder=4,
                          label=METHOD_LABELS["always_serious"] if j == 0 else None)
        ax.set_xticks(range(len(orgs)), [STACKED[o] for o in orgs], fontsize=6.6)
        ax.set_title(f"Held-out {title}", fontsize=9, color=TEXT, loc="left")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean over seeds (bars: ±1 SD)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
    _save(fig, out, "fig_e1_utility")


def fig_curve(results: Path, out: Path) -> None:
    e1 = _load(results, "e1_utility")
    if not e1:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in ("flar_td", "flar_td_no_noise"):
        mean = e1["curves"][m]["mean"]
        std = e1["curves"][m]["std"]
        xs = list(range(1, len(mean) + 1))
        ax.plot(xs, mean, color=METHOD_COLORS[m], linewidth=2, label=METHOD_LABELS[m])
        ax.fill_between(xs, [a - b for a, b in zip(mean, std, strict=True)],
                        [a + b for a, b in zip(mean, std, strict=True)],
                        color=METHOD_COLORS[m], alpha=0.12, linewidth=0)
    for m in ("local_only", "pooled", "always_serious"):
        value = e1["methods"][m]["macro"]["f1"]["mean"]
        ax.axhline(value, color=METHOD_COLORS[m], linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(len(mean) + 0.3, value, METHOD_LABELS[m].split(" (")[0], va="center", fontsize=7,
                color=TEXT)
    ax.set_xlabel("Attempt")
    ax.set_ylabel("Macro F1, held-out")
    ax.set_xlim(1, len(mean))
    ax.legend(loc="lower right", fontsize=7)
    _save(fig, out, "fig_e1_rounds")


def fig_tradeoff(results: Path, out: Path) -> None:
    e2 = _load(results, "e2_privacy_utility")
    e1 = _load(results, "e1_utility")
    if not e2:
        return
    rows = [r for r in e2["rows"] if r["noise_multiplier"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, metric, label in ((axes[0], "auc", "Macro AUC"), (axes[1], "f1", "Macro F1")):
        xs = [float(r["epsilon_coordinator"]) for r in rows]
        ys = [r["macro"][metric]["mean"] for r in rows]
        es = [r["macro"][metric]["std"] for r in rows]
        ax.errorbar(xs, ys, yerr=es, color=METHOD_COLORS["flar_td"], marker="o", markersize=4,
                    linewidth=2, elinewidth=0.6, capsize=1.5)
        ax.set_xscale("log")
        # Name each point's noise multiplier on a top axis rather than beside the point: the
        # points sit close together and their error bars are tall, so inline labels collide.
        top = ax.secondary_xaxis("top")
        top.set_xticks(xs, [f"{r['noise_multiplier']:g}" for r in rows], fontsize=6.5, color=MUTED)
        top.minorticks_off()
        top.tick_params(length=2, color=GRID)
        top.set_xlabel("noise multiplier z", fontsize=7, color=MUTED, labelpad=2)
        ax.set_xlabel(f"coordinator-view ε after {e2['rounds']} releases")
        ax.set_ylabel(label)
        ax.grid(axis="x", color=GRID)
        no_noise = next(r for r in e2["rows"] if r["noise_multiplier"] == 0)
        ax.axhline(no_noise["macro"][metric]["mean"], color=METHOD_COLORS["flar_td_no_noise"],
                   linestyle=(0, (4, 3)), linewidth=1.2, label="FLAR-TD, no noise (ε = ∞)")
        if e1:
            local = e1["methods"]["local_only"]["macro"][metric]["mean"]
            ax.axhline(local, color=METHOD_COLORS["local_only"], linestyle=(0, (4, 3)), linewidth=1.2,
                       label="Local only")
            trivial = e1["methods"]["always_serious"]["macro"][metric]["mean"]
            ax.axhline(trivial, color=METHOD_COLORS["always_serious"], linestyle=(0, (1, 2)), linewidth=1.2,
                       label="Always 'serious' (chance-level AUC)")
    # One shared legend below both panels: inside an axis it covers the tall error bars.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), fontsize=7)
    _save(fig, out, "fig_e2_privacy_utility")


def fig_poisoning(results: Path, out: Path) -> None:
    e4 = _load(results, "e4_poisoning")
    if not e4:
        return
    # The trimming-off arm is reported in the table; the figure keeps the two main cohorts.
    cohorts = [c for c in dict.fromkeys(s["cohort"] for s in e4["scenarios"])
               if "trimming off" not in c and "(median)" not in c]
    attacks = ["scaled_sign_flip", "sign_flip", "suppress_ransomware"]
    names = {"scaled_sign_flip": "Sign flip ×10", "sign_flip": "Sign flip\nwithin\nclip norm",
             "suppress_ransomware": "Suppress\nencryption,\nexfiltration"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, cohort in zip(axes, cohorts, strict=True):
        base = next(s for s in e4["scenarios"] if s["cohort"] == cohort and s["attack"] == "none")
        for i, claimed in enumerate((40, 500)):
            vals, errs = [], []
            for a in attacks:
                s = next(x for x in e4["scenarios"] if x["cohort"] == cohort and x["attack"] == a
                         and x["claimed_samples"] == claimed)
                vals.append(s["macro"]["recall_enc_exf"]["mean"])
                errs.append(s["macro"]["recall_enc_exf"]["std"])
            xs = [j + (i - 0.5) * 0.36 for j in range(len(attacks))]
            ax.bar(xs, vals, width=0.32, color=(SERIES[0], SERIES[1])[i], yerr=errs,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": MUTED},
                   label=f"attacker claims {claimed} samples")
        ref = base["macro"]["recall_enc_exf"]["mean"]
        ax.axhline(ref, color=TEXT, linestyle=(0, (4, 3)), linewidth=1.0,
                   label="no attack (attacker's organization honest)")
        ax.set_xticks(range(len(attacks)), [names[a] for a in attacks], fontsize=7)
        ax.set_title(cohort, fontsize=9, color=TEXT, loc="left")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall on serious incidents\nwith encryption or exfiltration")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
    _save(fig, out, "fig_e4_poisoning")


def fig_cap(results: Path, out: Path) -> None:
    e3 = _load(results, "e3_cap")
    if not e3:
        return
    orgs = list(SHORT)
    methods = [("local_only", METHOD_COLORS["local_only"], "Local only"),
               ("uncapped", SERIES[2], "FLAR-TD, no weight cap"),
               ("cap_500", METHOD_COLORS["flar_td"], "FLAR-TD, cap 500")]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    for i, (m, color, label) in enumerate(methods):
        vals = [e3["methods"][m][o]["f1"]["mean"] for o in orgs]
        errs = [e3["methods"][m][o]["f1"]["std"] for o in orgs]
        xs = [j + (i - 1) * 0.26 for j in range(len(orgs))]
        ax.bar(xs, vals, width=0.24, color=color, label=label, yerr=errs,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": MUTED})
    labels = [SHORT[o].replace("(430)", "(4000)") for o in orgs]
    ax.set_xticks(range(len(orgs)), labels, fontsize=7)
    ax.set_ylabel("Held-out F1")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", ncol=3, fontsize=7)
    _save(fig, out, "fig_e3_cap")


def make_all(results: Path) -> None:
    _style()
    out = results / "figures"
    for fn in (fig_data, fig_utility, fig_curve, fig_tradeoff, fig_poisoning, fig_cap):
        fn(results, out)
    print(f"figures written to {out.resolve()}")
