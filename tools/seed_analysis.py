"""Apply the pre-declared decision rules of CHANGES.md 13, 15 and 16 to result JSON files.

Standard library only (no torch). Example, from paper_publication/:
    python3 camoxpert/tools/seed_analysis.py --mode single_logitup \
        --group R0=runs/R0_zoomnext_b5_s0,runs/R0_zoomnext_b5_s1,runs/R0_zoomnext_b5_s2 \
        --group R7=runs/R7_camoxpert_ual_s0,runs/R7_camoxpert_ual_s1,runs/R7_camoxpert_ual_s2 \
        --group R8=runs/R8_zoomnext_asw_brm_s0 --group R9=runs/R9_camoxpert_r8loss_s0 --group R5=runs/R5_camoxpert_s0 \
        --out _workspace/gate_a_single_logitup.json --md _workspace/gate_a_single_logitup.md

Rules (copied from CHANGES.md; the code below is the only place they are computed):
* verdict(a, b): gap = mean(a) - mean(b) (sign flipped for MAE, lower is better).
  "a" if gap > noise, "b" if -gap > noise, else "tie". Strictly greater: a gap equal to the noise is a tie.
* Noise = seed range (max - min over seeds) per set and metric:
  R7 vs R0 -> larger of the two ranges (13); R9 vs R8 -> R0's range (15); ablation X vs R7 -> R7's range (15).
* "R7 > R0 overall": for Sm or for wFm, R7 wins on >= 3 of 4 sets (16). Same for R0.
* Decoder credited: R9 beats R8 on Sm AND wFm on >= 3 of 4 sets (13, 15).
* Ablation X (= R7 minus one part) "helps" on a set/metric if R7 beats X; helps overall if that holds for Sm or
  for wFm on >= 3 of 4 sets (15).
* Branch (16): T if R7 not > R0 overall; else M if decoder credited; else N.
* R5 vs R0 (14), only if an R5 group is given: section-13 rule, noise = larger of the two seed ranges.
* R10 (17), only if an R10 group is given: R10 vs R0 (noise = R0 range), R7 vs R10 (noise = max of R7, R0
  ranges), each "overall" by the 3-of-4 rule; outcome from r10_outcome().
* With R10 seeds 0-2 (21): noise = larger seed range of the two compared models. "mixed" (21): both models meet
  the 3-of-4 condition, so neither is better overall.
"""

import argparse
import json
import os
import statistics

DATASETS = ["CAMO", "CHAMELEON", "COD10K", "NC4K"]
METRICS = ["Sm", "wFm", "MAE", "meanEm", "maxEm", "adpEm", "meanFm", "maxFm", "adpFm"]
LOWER_IS_BETTER = {"MAE"}
KEY_METRICS = ("Sm", "wFm")
ABLATIONS = {  # name -> what was removed from R7 (CHANGES 15)
    "R5": "UAL loss",
    "R9": "IoU + SSIM losses",
    "R11": "GRU scans",
    "R12": "MoE (router + aux loss)",
    "R13": "ASW",
    "R14": "BRM (+ edge head and loss)",
}


def load(run_dir, mode):
    with open(os.path.join(run_dir, f"eval_{mode}.json"), encoding="utf-8") as f:
        return json.load(f)["results"]


def stats(vals):
    vals = list(vals)
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else None,
        "min": min(vals),
        "max": max(vals),
        "range": max(vals) - min(vals),
        "n": len(vals),
        "values": vals,
    }


def verdict(a, b, metric, noise):
    gap = statistics.mean(a) - statistics.mean(b)
    if metric in LOWER_IS_BETTER:
        gap = -gap
    if gap > noise:
        return "a"
    if -gap > noise:
        return "b"
    return "tie"


def _values(results, ds, m):
    return [r[ds][m] for r in results]


def compare(a_res, b_res, noise_res_list):
    """Per set/metric comparison. noise = max seed range over the groups in noise_res_list."""
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for m in METRICS:
            a, b = _values(a_res, ds, m), _values(b_res, ds, m)
            noise = max(stats(_values(g, ds, m))["range"] for g in noise_res_list)
            gap = statistics.mean(a) - statistics.mean(b)
            out[ds][m] = {
                "a": stats(a),
                "b": stats(b),
                "gap": gap,                     # a - b, raw sign (for MAE: negative = a better)
                "noise": noise,
                "verdict": verdict(a, b, m, noise),
            }
    return out


def sets_won(cmp, who, metric):
    return sum(cmp[ds][metric]["verdict"] == who for ds in DATASETS)


def overall(cmp, a_name, b_name):
    """a_name / b_name if only that model wins Sm or wFm on >= 3 of 4 sets (CHANGES 16); "mixed" if both do
    (CHANGES 21), else "tie"."""
    won = [name for name, who in ((a_name, "a"), (b_name, "b"))
           if any(sets_won(cmp, who, m) >= 3 for m in KEY_METRICS)]
    return "mixed" if len(won) == 2 else won[0] if won else "tie"


def r10_outcome(r10_vs_r0, r7_vs_r10):
    """CHANGES 17 outcome table ("mixed": CHANGES 21). Inputs are overall() results."""
    if "mixed" in (r10_vs_r0, r7_vs_r10):
        return "mixed"
    if r10_vs_r0 == "R0":
        return "hurts"
    if r10_vs_r0 == "R10":
        return "both" if r7_vs_r10 == "R7" else "transfers"
    return "needs_both" if r7_vs_r10 == "R7" else "inconclusive"


def analyse(groups, mode):
    """groups: {name: [run_dir, ...]} with at least R0, R7, R8, R9."""
    res = {k: [load(d, mode) for d in v] for k, v in groups.items()}
    rep = {"mode": mode, "groups": groups}

    c = compare(res["R7"], res["R0"], [res["R7"], res["R0"]])
    won = {name: {m: sets_won(c, who, m) for m in METRICS} for name, who in (("R7", "a"), ("R0", "b"))}
    rep["r7_vs_r0"] = {"table": c, "sets_won": won, "overall": overall(c, "R7", "R0"),
                       "noise_rule": "max(seed range R7, seed range R0)"}

    if "R5" in res:   # CHANGES 14: same seed rule as section 13 (noise = larger of the two seed ranges)
        c = compare(res["R5"], res["R0"], [res["R5"], res["R0"]])
        won = {name: {m: sets_won(c, who, m) for m in METRICS} for name, who in (("R5", "a"), ("R0", "b"))}
        rep["r5_vs_r0"] = {"table": c, "sets_won": won, "overall": overall(c, "R5", "R0"),
                           "noise_rule": "max(seed range R5, seed range R0)"}

    c = compare(res["R9"], res["R8"], [res["R0"]])
    both = {who: sum(all(c[ds][m]["verdict"] == who for m in KEY_METRICS) for ds in DATASETS) for who in ("a", "b")}
    rep["r9_vs_r8"] = {"table": c, "sets_r9_better_sm_and_wfm": both["a"],
                       "sets_r8_better_sm_and_wfm": both["b"],
                       "decoder_credited": both["a"] >= 3, "noise_rule": "seed range R0"}

    rep["ablations"] = {}
    for name, removed in ABLATIONS.items():
        if name not in res:
            continue
        c = compare(res["R7"], res[name], [res["R7"]])
        helps = {m: sets_won(c, "a", m) for m in METRICS}
        hurts = {m: sets_won(c, "b", m) for m in METRICS}
        rep["ablations"][name] = {"removed": removed, "table": c, "sets_removal_lowers": helps,
                                  "sets_removal_raises": hurts,
                                  "helps_overall": any(helps[m] >= 3 for m in KEY_METRICS),
                                  "noise_rule": "seed range R7"}

    if "R10" in res:
        seeds = len(res["R10"]) > 1   # CHANGES 21: with its own seeds, R10 no longer borrows R0's range
        a = compare(res["R10"], res["R0"], [res["R10"], res["R0"]] if seeds else [res["R0"]])
        b = compare(res["R7"], res["R10"], [res["R7"], res["R10"] if seeds else res["R0"]])
        rep["r10"] = {
            "r10_vs_r0": {"table": a, "overall": overall(a, "R10", "R0"), "noise_rule": "max(seed range R10, seed range R0)" if seeds else "seed range R0"},
            "r7_vs_r10": {"table": b, "overall": overall(b, "R7", "R10"),
                          "noise_rule": f"max(seed range R7, seed range {'R10' if seeds else 'R0'})"},
        }
        rep["r10"]["outcome"] = r10_outcome(rep["r10"]["r10_vs_r0"]["overall"], rep["r10"]["r7_vs_r10"]["overall"])

    if rep["r7_vs_r0"]["overall"] != "R7":
        rep["branch"] = "T"
    elif rep["r9_vs_r8"]["decoder_credited"]:
        rep["branch"] = "M"
    else:
        rep["branch"] = "N"
    return rep


def _fmt(s, digits=4):
    if s["n"] > 1:
        return f"{s['mean']:.{digits}f} ±{s['std']:.{digits}f} [{s['min']:.{digits}f}–{s['max']:.{digits}f}]"
    return f"{s['mean']:.{digits}f}"


def _table(cmp, a_name, b_name, metrics=("Sm", "wFm", "MAE", "meanEm", "maxEm")):
    lines = [f"| set | metric | {a_name} | {b_name} | gap ({a_name}−{b_name}) | noise | verdict |",
             "|---|---|---|---|---|---|---|"]
    names = {"a": a_name, "b": b_name, "tie": "tie"}
    for ds in DATASETS:
        for m in metrics:
            e = cmp[ds][m]
            lines.append(f"| {ds} | {m} | {_fmt(e['a'])} | {_fmt(e['b'])} | {e['gap']:+.4f} | {e['noise']:.4f} "
                         f"| {names[e['verdict']]} |")
    return "\n".join(lines)


def to_markdown(rep):
    r, d = rep["r7_vs_r0"], rep["r9_vs_r8"]
    out = [f"# Gate A analysis — protocol `{rep['mode']}`", "",
           "Generated by camoxpert/tools/seed_analysis.py (rules: CHANGES.md 13, 15, 16). Do not edit by hand.", "",
           f"Branch: **{rep['branch']}**", "",
           "Runs: " + "; ".join(f"{k} = {', '.join(os.path.basename(x) for x in v)}" for k, v in rep["groups"].items()),
           "", "## R7 vs R0 (seeds 0–2; mean ±std [min–max]; noise = larger seed range)", "",
           f"Sets won — R7: Sm {r['sets_won']['R7']['Sm']}, wFm {r['sets_won']['R7']['wFm']}; "
           f"R0: Sm {r['sets_won']['R0']['Sm']}, wFm {r['sets_won']['R0']['wFm']}. Overall: **{r['overall']}**", "",
           _table(r["table"], "R7", "R0"), "",
           "## R9 vs R8 (single seed; noise = R0 seed range)", "",
           f"Sets where R9 beats R8 on Sm AND wFm: {d['sets_r9_better_sm_and_wfm']}; "
           f"R8 beats R9 on both: {d['sets_r8_better_sm_and_wfm']}. Decoder credited: **{d['decoder_credited']}**", "",
           _table(d["table"], "R9", "R8"), ""]
    if "r5_vs_r0" in rep:
        q = rep["r5_vs_r0"]
        out += [f"## R5 vs R0 (R5 seeds: {len(rep['groups']['R5'])}; noise = larger seed range; CHANGES 14)", "",
                f"Sets won — R5: Sm {q['sets_won']['R5']['Sm']}, wFm {q['sets_won']['R5']['wFm']}; "
                f"R0: Sm {q['sets_won']['R0']['Sm']}, wFm {q['sets_won']['R0']['wFm']}. Overall: **{q['overall']}**", "",
                _table(q["table"], "R5", "R0"), ""]
    if "r10" in rep:
        t = rep["r10"]
        out += ["## R10: ZoomNeXt-B5 + IoU/SSIM (CHANGES 17)", "",
                f"R10 vs R0 overall: **{t['r10_vs_r0']['overall']}**; R7 vs R10 overall: **{t['r7_vs_r10']['overall']}**. "
                f"Outcome: **{t['outcome']}**", "",
                f"### R10 vs R0 (noise = {t['r10_vs_r0']['noise_rule']})", "", _table(t["r10_vs_r0"]["table"], "R10", "R0"), "",
                f"### R7 vs R10 (noise = {t['r7_vs_r10']['noise_rule']})", "", _table(t["r7_vs_r10"]["table"], "R7", "R10"), ""]
    if rep["ablations"]:
        out += ["## Leave-one-out vs R7 (single-seed ablations; noise = R7 seed range)", "",
                "| run | removed | sets where removal lowers Sm / wFm | raises Sm / wFm | helps overall |",
                "|---|---|---|---|---|"]
        for name, a in rep["ablations"].items():
            out.append(f"| {name} | {a['removed']} | {a['sets_removal_lowers']['Sm']} / {a['sets_removal_lowers']['wFm']} "
                       f"| {a['sets_removal_raises']['Sm']} / {a['sets_removal_raises']['wFm']} | {a['helps_overall']} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, help="NAME=dir1,dir2,...")
    ap.add_argument("--mode", default="single_logitup", choices=["single", "single_logitup", "tta"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    a = ap.parse_args()
    groups = {}
    for g in a.group:
        name, dirs = g.split("=", 1)
        groups[name] = dirs.split(",")
    rep = analyse(groups, a.mode)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    md = to_markdown(rep)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(md)
    print(md.split("## R7 vs R0")[0])
    print(f"R7 vs R0 overall: {rep['r7_vs_r0']['overall']} | decoder credited: {rep['r9_vs_r8']['decoder_credited']}")
    if "r10" in rep:
        print(f"R10 outcome: {rep['r10']['outcome']}")


if __name__ == "__main__":
    main()
