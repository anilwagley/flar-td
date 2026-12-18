"""Copy results into the paper folder and generate LaTeX tables and macros.

``flar-td export --to ../flar-td-arxiv`` writes:

    results/*.json            the raw results, unchanged
    figures/*.pdf, *.png      the result figures
    tables/*.tex              tables built from the JSON
    tables/numbers.tex        \\newcommand macros for numbers quoted in the text

The paper never contains a typed-in result: change the code, re-run the
experiments, re-export, and every table and quoted number follows.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

SHORT = {
    "cedar-valley-health": "Health system (430)",
    "riverbend-community": "Community hospital (165)",
    "pine-hollow-cah": "Critical access hospital (62)",
    "mesa-ridge-clinic": "Rural clinic A (36)",
    "lakeshore-family": "Rural clinic B (29)",
}
# Short headers keep the tables at the text width; each table's caption explains them.
METHODS = [("always_serious", "Always serious"), ("local_only", "Local only"), ("flar_td", "FLAR-TD"),
           ("flar_td_no_noise", "No noise"), ("pooled", "Pooled")]


def _ms(cell: dict[str, Any], digits: int = 3) -> str:
    mean, std = cell["mean"], cell["std"]
    if isinstance(mean, str) or (isinstance(mean, float) and math.isnan(mean)):
        return "--"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def _num(value: Any, digits: int = 1) -> str:
    if isinstance(value, str):
        return "$\\infty$" if value == "inf" else value
    if math.isinf(value):
        return "$\\infty$"
    if value >= 1000:
        return f"{value:,.0f}".replace(",", "{,}")
    return f"{value:.{digits}f}"


def _macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _load(results: Path, name: str) -> dict[str, Any]:
    return json.loads((results / f"{name}.json").read_text(encoding="utf-8"))


TYPE_SHORT = {"hospital_system": "health system", "hospital": "hospital",
              "critical_access_hospital": "critical access", "rural_clinic": "rural clinic"}


def table_data(d: dict[str, Any]) -> str:
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Organization & Type & Resolved & Serious & Rate & False pos. & Open & Exerc. \\",
             r"\midrule"]
    for o in d["organizations"]:
        lines.append(f"{o['name']} & {TYPE_SHORT[o['provider_type']]} & {o['resolved']} & "
                     f"{o['serious']} & {o['serious_rate']:.2f} & {o['false_positive']} & {o['open']} & "
                     f"{o['exercises']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e1(e1: dict[str, Any], metric: str, *, skip: tuple[str, ...] = ()) -> str:
    methods = [(m, label) for m, label in METHODS if m not in skip]
    lines = [r"\begin{tabular}{l" + "c" * len(methods) + "}", r"\toprule",
             "Organization & " + " & ".join(label for _, label in methods) + r" \\", r"\midrule"]
    for slug, label in [*SHORT.items(), ("macro", r"\textit{Macro average}")]:
        cells = [_ms(e1["methods"][m][slug][metric]) for m, _ in methods]
        if slug == "macro":
            lines.append(r"\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e2(e2: dict[str, Any]) -> str:
    lines = [r"\begin{tabular}{rccccrr}", r"\toprule",
             r"$z$ & Macro F1 & Macro recall & Macro AUC & Published & $\varepsilon$ per release & "
             r"$\varepsilon$ after $T$ \\", r"\midrule"]
    for r in e2["rows"]:
        lines.append(
            f"{r['noise_multiplier']:g} & {_ms(r['macro']['f1'])} & {_ms(r['macro']['recall'])} & "
            f"{_ms(r['macro']['auc'])} & {r['published_versions']['mean']:.1f} & "
            f"{_num(r['epsilon_per_release_coordinator'])} & {_num(r['epsilon_coordinator'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e3(e3: dict[str, Any]) -> str:
    methods = [("local_only", "Local only"), ("uncapped", "FLAR-TD, no cap"), ("cap_500", "FLAR-TD, cap 500")]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             "Organization & " + " & ".join(label for _, label in methods) + r" \\", r"\midrule"]
    for slug, label in [*SHORT.items(), ("macro", r"\textit{Macro average}")]:
        if slug == "macro":
            lines.append(r"\midrule")
        name = label.replace("(430)", "(4000)")
        lines.append(f"{name} & " + " & ".join(_ms(e3["methods"][m][slug]["f1"]) for m, _ in methods) + r" \\")
    lines.append(r"\textit{Macro recall} & " + " & ".join(_ms(e3["methods"][m]["macro"]["recall"])
                                                          for m, _ in methods) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


COHORTS = {"6 participants (no trimming)": ("Six", "6"),
           "10 participants (trimming active)": ("Ten", "10"),
           "10 participants (trimming off)": ("TenNoTrim", "10, no trim"),
           "6 participants (median)": ("SixMedian", "6, median")}


def table_e4(e4: dict[str, Any]) -> str:
    names = {"none": "No attack", "scaled_sign_flip": r"Sign flip $\times 10$",
             "sign_flip": "Sign flip", "suppress_ransomware": "Suppression"}
    lines = [r"\begin{tabular}{llrccr}", r"\toprule",
             r"Cohort & Attack & Claim & Macro F1 & Enc./exf. recall & Screened \\",
             r"\midrule"]
    previous = None
    for s in e4["scenarios"]:
        cohort = COHORTS[s["cohort"]][1] if s["cohort"] != previous else ""
        if s["cohort"] != previous and previous is not None:
            lines.append(r"\midrule")
        previous = s["cohort"]
        claimed = "--" if s["claimed_samples"] is None else str(s["claimed_samples"])
        screened = "--" if s["attack"] == "none" else f"{s['attacker_screened_rounds']['mean']:.1f}"
        lines.append(f"{cohort} & {names[s['attack']]} & {claimed} & {_ms(s['macro']['f1'])} & "
                     f"{_ms(s['macro']['recall_enc_exf'])} & {screened} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e5(e5: dict[str, Any]) -> str:
    lines = [r"\begin{tabular}{rrl}", r"\toprule",
             r"Organizations & Versions published (5 attempts) & Coordinator's stated reason (last attempt) \\",
             r"\midrule"]
    for r in e5["rows"]:
        lines.append(f"{r['organizations']} & {r['published_versions']} & \\texttt{{{r['reason']}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_e9(e9: dict[str, Any]) -> str:
    """Coordinator view over T releases, then the published-model view after 20
    releases for each organization, using the reference federation's actual weights."""
    orgs = list(e9["sample_counts"])
    heads = " & ".join(f"$n={e9['sample_counts'][s]}$" for s in orgs)
    lines = [r"\begin{tabular}{r" + "r" * 4 + "r" * len(orgs) + "}", r"\toprule",
             r" & \multicolumn{4}{c}{Coordinator view} & "
             rf"\multicolumn{{{len(orgs)}}}{{c}}{{Published-model view, $T=20$}} \\",
             rf"\cmidrule(lr){{2-5}}\cmidrule(lr){{6-{5 + len(orgs)}}}",
             r"$z$ & $T=1$ & $T=10$ & $T=20$ & $T=50$ & " + heads + r" \\", r"\midrule"]
    for row in e9["table"]:
        cells = [_num(row[f"coordinator_T{t}"], 2) for t in (1, 10, 20, 50)]
        cells += [_num(row["published_T20_by_org"][s], 2) for s in orgs]
        lines.append(f"{row['noise_multiplier']:g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers(results: Path) -> str:
    e1 = _load(results, "e1_utility")
    e2 = _load(results, "e2_privacy_utility")
    e8 = _load(results, "e8_cost")
    e9 = _load(results, "e9_accounting")
    m = e1["methods"]
    out = []

    def mean(method: str, slug: str, metric: str) -> float:
        return m[method][slug][metric]["mean"]

    metric_names = (("f1", "F"), ("recall", "Recall"), ("auc", "Auc"), ("precision", "Precision"))
    for key, method in (("Trivial", "always_serious"), ("Local", "local_only"), ("Flar", "flar_td"),
                        ("FlarNoNoise", "flar_td_no_noise"), ("Pooled", "pooled")):
        for metric, mname in metric_names:
            out.append(_macro(f"res{key}Macro{mname}", f"{mean(method, 'macro', metric):.3f}"))
            clinics = (mean(method, "mesa-ridge-clinic", metric) + mean(method, "lakeshore-family", metric)) / 2
            out.append(_macro(f"res{key}Clinic{mname}", f"{clinics:.3f}"))
            out.append(_macro(f"res{key}Big{mname}", f"{mean(method, 'cedar-valley-health', metric):.3f}"))
    out.append(_macro("resCurveFirst", f"{e1['curves']['flar_td']['mean'][0]:.3f}"))
    out.append(_macro("resCurveLast", f"{e1['curves']['flar_td']['mean'][-1]:.3f}"))

    def clinic_mean(block: dict[str, Any], metric: str) -> float:
        return (block["mesa-ridge-clinic"][metric]["mean"] + block["lakeshore-family"][metric]["mean"]) / 2

    # Recall with both models flagging the same share (local-only's share at threshold 0.5).
    mfr = e1["matched_flag_rate"]
    for metric, mname in (("local_flagged", "LocalFlagged"), ("flar_flagged", "FlarFlagged"),
                          ("local_recall", "LocalRecallMatched"), ("flar_recall_matched", "FlarRecallMatched")):
        out.append(_macro(f"resClinic{mname}", f"{clinic_mean(mfr, metric):.3f}"))
        out.append(_macro(f"resMacro{mname}", f"{mfr['macro'][metric]['mean']:.3f}"))
    out.append(_macro("resClinicLocalFlaggedPct", f"{100 * clinic_mean(mfr, 'local_flagged'):.0f}"))
    out.append(_macro("resClinicFlarFlaggedPct", f"{100 * clinic_mean(mfr, 'flar_flagged'):.0f}"))
    # Local-only under stronger regularization: the best clinic AUC over the l2 grid.
    sweep = e1["local_only_l2_sweep"]
    best_l2 = max(sweep, key=lambda k: clinic_mean(sweep[k], "auc"))
    out.append(_macro("resLocalTunedClinicAuc", f"{clinic_mean(sweep[best_l2], 'auc'):.3f}"))
    out.append(_macro("resLocalTunedLambda", best_l2))
    out.append(_macro("resLambdaGridMax", max(sweep, key=float)))

    rows = {r["noise_multiplier"]: r for r in e2["rows"]}
    out.append(_macro("resEpsDefaultPerRelease", _num(rows[0.35]["epsilon_per_release_coordinator"], 0)))
    out.append(_macro("resEpsDefaultTotal", _num(rows[0.35]["epsilon_coordinator"], 0)))
    out.append(_macro("resRounds", str(e2["rounds"])))
    words = {1.0: "One", 2.0: "Two", 4.0: "Four", 8.0: "Eight", 16.0: "Sixteen"}
    for z, word in words.items():
        r = rows[z]
        out.append(_macro(f"resAucZ{word}", f"{r['macro']['auc']['mean']:.3f}"))
        out.append(_macro(f"resFZ{word}", f"{r['macro']['f1']['mean']:.3f}"))
        out.append(_macro(f"resRecallZ{word}", f"{r['macro']['recall']['mean']:.3f}"))
        out.append(_macro(f"resEpsZ{word}", _num(r["epsilon_coordinator"])))
        by_org = r["epsilon_published_by_org"]
        out.append(_macro(f"resEpsPubBigZ{word}", _num(by_org["cedar-valley-health"])))
        out.append(_macro(f"resEpsPubSmallZ{word}", _num(by_org["lakeshore-family"])))
        out.append(_macro(f"resPublishedZ{word}", f"{r['published_versions']['mean']:.1f}"))
        out.append(_macro(f"resFlaggedPctZ{word}", f"{100 * r['flagged_share']['mean']:.0f}"))
    off = e2["gate_off"][0]
    out.append(_macro("resRecallZSixteenNoGate", f"{off['macro']['recall']['mean']:.3f}"))
    out.append(_macro("resFZSixteenNoGate", f"{off['macro']['f1']['mean']:.3f}"))
    out.append(_macro("resFlaggedPctZSixteenNoGate", f"{100 * off['flagged_share']['mean']:.0f}"))

    e3_all = _load(results, "e3_cap")
    out.append(_macro("resEnlargedSharePct", f"{100 * e3_all['enlarged_share']:.0f}"))
    e3 = e3_all["methods"]
    for key, method in (("Capped", "cap_500"), ("Uncapped", "uncapped"), ("CapLocal", "local_only")):
        out.append(_macro(f"res{key}MacroF", f"{e3[method]['macro']['f1']['mean']:.3f}"))
        out.append(_macro(f"res{key}MacroRecall", f"{e3[method]['macro']['recall']['mean']:.3f}"))
        clinics = (e3[method]["mesa-ridge-clinic"]["f1"]["mean"] + e3[method]["lakeshore-family"]["f1"]["mean"]) / 2
        out.append(_macro(f"res{key}ClinicF", f"{clinics:.3f}"))

    e4 = _load(results, "e4_poisoning")["scenarios"]
    names = {"none": "None", "scaled_sign_flip": "Scaled", "sign_flip": "Flip", "suppress_ransomware": "Suppress"}
    for s in e4:
        cohort = COHORTS[s["cohort"]][0]
        claimed = {None: "", 40: "Honest", 500: "Inflated"}[s["claimed_samples"]]
        stem = f"resPoison{cohort}{names[s['attack']]}{claimed}"
        out.append(_macro(f"{stem}F", f"{s['macro']['f1']['mean']:.3f}"))
        out.append(_macro(f"{stem}Rec", f"{s['macro']['recall_enc_exf']['mean']:.3f}"))
        out.append(_macro(f"{stem}Screened", f"{s['attacker_screened_rounds']['mean']:.1f}"))

    # The attacker's share of the total aggregation weight when it claims 500 samples,
    # in the cohort of six (five honest) and of ten (nine honest). Inputs, not results.
    data = _load(results, "data_summary")["organizations"]
    for cohort, honest in (("Six", 5), ("Ten", 9)):
        honest_weight = sum(min(o["resolved"], 500) for o in data[:honest])
        out.append(_macro(f"resAttackerSharePct{cohort}", f"{100 * 500 / (500 + honest_weight):.0f}"))
    # Published-model mu as a fraction of the coordinator view's 2/z: p_k / sqrt(sum_j p_j^2).
    counts = list(e9["sample_counts"].values())
    norm = math.sqrt(sum(c * c for c in counts))
    out.append(_macro("resPubRatioBig", f"{max(counts) / norm:.2f}"))
    out.append(_macro("resPubRatioSmall", f"{min(counts) / norm:.2f}"))

    e7 = _load(results, "e7_explanation")
    out.append(_macro("resExplainFedProb", f"{e7['federated']['probability']:.2f}"))
    out.append(_macro("resExplainLocalProb", f"{e7['local_only']['probability']:.2f}"))
    req = e9["noise_required_for_20_releases"]
    for e in (1, 3, 8):
        out.append(_macro(f"resNoiseForEps{['', 'One', '', 'Three', '', '', '', '', 'Eight'][e]}",
                          f"{req[f'epsilon_{e}']:.1f}"))
    out.append(_macro("resUpdateBytes", str(e8["update_payload_bytes"])))
    out.append(_macro("resFitMs", f"{e8['local_fit_ms_largest_org']:.1f}"))
    out.append(_macro("resRoundSeconds", f"{e8['round_seconds_5_orgs_in_process']:.2f}"))
    out.append(_macro("resSeeds", str(len(e1["seeds"]))))
    out.append(_macro("resPublishedDefault", f"{e1['published_versions']['mean']:.1f}"))
    out.append(_macro("resRejectedDefault", f"{e1['rejected_attempts']['mean']:.1f}"))
    return "% Generated by `flar-td export`. Do not edit.\n" + "\n".join(out) + "\n"


def export(results: Path, to: Path) -> None:
    (to / "results").mkdir(parents=True, exist_ok=True)
    (to / "figures").mkdir(parents=True, exist_ok=True)
    (to / "tables").mkdir(parents=True, exist_ok=True)
    for path in results.glob("*.json"):
        shutil.copy2(path, to / "results" / path.name)
    figures = results / "figures"
    if figures.exists():
        for path in figures.iterdir():
            shutil.copy2(path, to / "figures" / path.name)
    tables = {
        "data_summary": table_data(_load(results, "data_summary")),
        "e1_f1": table_e1(_load(results, "e1_utility"), "f1"),
        "e1_recall": table_e1(_load(results, "e1_utility"), "recall"),
        "e1_auc": table_e1(_load(results, "e1_utility"), "auc", skip=("always_serious",)),
        "e2_privacy_utility": table_e2(_load(results, "e2_privacy_utility")),
        "e3_cap": table_e3(_load(results, "e3_cap")),
        "e4_poisoning": table_e4(_load(results, "e4_poisoning")),
        "e5_minimum_cohort": table_e5(_load(results, "e5_minimum_cohort")),
        "e9_accounting": table_e9(_load(results, "e9_accounting")),
    }
    for name, body in tables.items():
        (to / "tables" / f"{name}.tex").write_text(
            "% Generated by `flar-td export`. Do not edit.\n" + body + "\n", encoding="utf-8")
    (to / "tables" / "numbers.tex").write_text(numbers(results), encoding="utf-8")
    print(f"exported results, figures and {len(tables) + 1} table files to {to.resolve()}")
