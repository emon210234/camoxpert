"""Build LaTeX tables from result JSON files. Numbers are never typed into the manuscript by hand.

    uv run python tools/make_tables.py --spec tables/main_table.json --out ../paper/tables/main.tex

Spec file (JSON):
{
  "caption_note": "single-pass, PySODMetrics",
  "mode": "single_logitup",                           # reads eval_<mode>.json; one of MODES below
  "datasets": ["CAMO", "CHAMELEON", "COD10K", "NC4K"],
  "metrics":  ["Sm", "meanEm", "wFm", "MAE"],
  "digits": 3,
  "rows": [
    {"label": "ZoomNeXt-B5 (reported)", "external": "tables/external_results.json", "key": "ZoomNeXt-B5"},
    {"label": "ZoomNeXt-B5 (our pipeline)", "runs": ["C:/runs/R0_zoomnext_b5_s0"]},
    {"label": "CamoXpert", "runs": ["C:/runs/R5_camoxpert_s0", "C:/runs/R5_camoxpert_s1", "C:/runs/R5_camoxpert_s2"]}
  ]
}
* "runs": several run directories = several seeds -> the mean is shown, plus "(range)" if "show_range": true
  (range = max - min over the seeds, the noise yardstick of CHANGES 13; "range_digits" sets its decimals, default
  "digits") or "+-std" if "show_std": true. "marks": false turns off bold best / underlined second (use it where
  the pre-declared seed rule, not the column maximum, decides what is better).
  A row may set its own "mode" (e.g. "single" next to "single_logitup" rows for the protocol table).
  The number of runs and the mode are written to a comment in the .tex file.
* "layout": "wide" (default: one row per method, sets x metrics as columns) or "by_dataset" (one block of rows
  per set, metrics as columns; narrow enough for one text column).
* "external": numbers published by other papers, entered ONCE in a JSON file together with
  the citation key and the table/page they come from, e.g.
  {"ZoomNeXt-B5": {"cite": "pang2024zoomnext", "where": "GitHub README, PVTv2-B5 row",
                   "results": {"CAMO": {"Sm": 0.889, "wFm": 0.857, "MAE": 0.041}, ...}}}
  Missing values print as "--". Never mix in numbers measured under a different metric variant.
* Best value per column is bold, second best underlined (MAE: lower is better).
* "layout": "profile" (efficiency table T5; no "mode", "datasets" or "metrics"): rows {"label", "profiles": [profile
  JSON files of tools/profile_model.py, one per repeated measurement of the same model]} -> params (M), decoder params
  (M), GFLOPs, and the median fp32 batch-1 time in ms with (min--max) over the repeats. Params and GFLOPs must be equal
  in every repeat (they do not depend on the machine).
"""

import argparse
import json
import os
import statistics

LOWER_IS_BETTER = {"MAE"}
# eval_<mode>.json files written by tools/eval.py: probability upsampling (single), logit upsampling
# (single_logitup), test-time augmentation (tta).
MODES = ("single", "single_logitup", "tta")
# "wide": one row per method, sets x metrics as columns; "by_dataset": one block of rows per set, metrics as columns;
# "profile": efficiency table from profile_model.py JSONs (build_profile_table)
LAYOUTS = ("wide", "by_dataset", "profile")
HEADERS = {
    "Sm": r"$S_\alpha\uparrow$",
    "wFm": r"$F_\beta^w\uparrow$",
    "MAE": r"$M\downarrow$",
    "meanEm": r"$E_\phi^{m}\uparrow$",
    "maxEm": r"$E_\phi^{x}\uparrow$",
    "adpEm": r"$E_\phi^{ad}\uparrow$",
    "meanFm": r"$F_\beta^{m}\uparrow$",
    "maxFm": r"$F_\beta^{x}\uparrow$",
    "adpFm": r"$F_\beta^{ad}\uparrow$",
}


def row_mode(row, spec):
    mode = row.get("mode", spec["mode"])
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    return mode


def load_row(row, spec, base_dir):
    """-> {dataset: {metric: (mean, std or None, n, range or None)}}"""
    out = {}
    if "runs" in row:
        mode = row_mode(row, spec)
        reports = []
        for r in row["runs"]:
            with open(os.path.join(r, f"eval_{mode}.json"), encoding="utf-8") as f:
                reports.append(json.load(f))
        for ds in spec["datasets"]:
            out[ds] = {}
            for m in spec["metrics"]:
                vals = [rep["results"][ds][m] for rep in reports]
                multi = len(vals) > 1
                std = statistics.stdev(vals) if multi else None
                rng = (max(vals) - min(vals)) if multi else None
                out[ds][m] = (statistics.mean(vals), std, len(vals), rng)
    else:
        path = row["external"] if os.path.isabs(row["external"]) else os.path.join(base_dir, row["external"])
        with open(path, encoding="utf-8") as f:
            ext = json.load(f)[row["key"]]["results"]
        for ds in spec["datasets"]:
            out[ds] = {m: ((ext.get(ds, {}).get(m)), None, 1, None) for m in spec["metrics"]}
    return out


def load_profile_row(row):
    """-> {params_M, decoder_M, gflops, ms_median, ms_min, ms_max, n} from repeated profile_model.py JSONs."""
    reps = []
    for p in row["profiles"]:
        with open(p, encoding="utf-8") as f:
            reps.append(json.load(f))
    if len({(r["params_total"], r["params_decoder"], r["gflops"]) for r in reps}) != 1:
        raise ValueError(f"{row['label']}: params/GFLOPs differ between repeats; not the same model")
    ms = [r["speed_fp32"]["ms_per_image"] for r in reps]
    return dict(params_M=reps[0]["params_total"] / 1e6, decoder_M=reps[0]["params_decoder"] / 1e6,
                gflops=reps[0]["gflops"], ms_median=statistics.median(ms), ms_min=min(ms), ms_max=max(ms), n=len(ms))


def build_profile_table(spec, spec_path=None):
    lines = [f"% generated by tools/make_tables.py from {spec_path or 'a spec dict'} -- do not edit by hand",
             f"% layout: profile; {spec.get('caption_note', '')}"]
    for r in spec["rows"]:
        lines.append(f"% {r['label']}: {len(r['profiles'])} profile(s): {r['profiles']}")
    lines += [r"\begin{tabular}{lcccc}", r"\toprule",
              r"Method & Params (M) & Decoder (M) & GFLOPs & Time (ms) \\", r"\midrule"]
    for r in spec["rows"]:
        v = load_profile_row(r)
        lines.append(f"{r['label']} & {v['params_M']:.2f} & {v['decoder_M']:.2f} & {v['gflops']:.1f} & "
                     f"{v['ms_median']:.1f}{{\\scriptsize\\,({v['ms_min']:.1f}--{v['ms_max']:.1f})}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def rank_marks(values, lower_better):
    """values: list of float or None -> list of '', 'best', 'second' (ties share the mark)."""
    present = sorted({v for v in values if v is not None}, reverse=not lower_better)
    marks = []
    for v in values:
        if v is None or not present:
            marks.append("")
        elif v == present[0]:
            marks.append("best")
        elif len(present) > 1 and v == present[1]:
            marks.append("second")
        else:
            marks.append("")
    return marks


def build_table(spec, base_dir, spec_path=None):
    """spec (dict) -> LaTeX tabular as a string. base_dir resolves relative "external" paths."""
    if spec.get("layout") == "profile":
        return build_profile_table(spec, spec_path)
    row_mode({}, spec)  # validates the spec-level mode even if every row overrides it
    digits = spec.get("digits", 3)
    rows = [load_row(r, spec, base_dir) for r in spec["rows"]]

    cols = [(ds, m) for ds in spec["datasets"] for m in spec["metrics"]]
    cells = [[""] * len(cols) for _ in rows]
    for j, (ds, m) in enumerate(cols):
        means = [None if r[ds][m][0] is None else round(r[ds][m][0], digits) for r in rows]
        marks = rank_marks(means, m in LOWER_IS_BETTER) if spec.get("marks", True) else [""] * len(rows)
        for i, r in enumerate(rows):
            mean, std, _, rng = r[ds][m]
            if mean is None:
                cells[i][j] = "--"
                continue
            txt = f"{mean:.{digits}f}"
            if spec.get("show_range") and rng is not None:
                rd = spec.get("range_digits", digits)
                txt += rf"{{\scriptsize\,({rng:.{rd}f})}}"
            if spec.get("show_std") and std is not None:
                txt += rf"{{\scriptsize$\pm${std:.{digits}f}}}"
            if marks[i] == "best":
                txt = rf"\textbf{{{txt}}}"
            elif marks[i] == "second":
                txt = rf"\underline{{{txt}}}"
            cells[i][j] = txt

    layout = spec.get("layout", "wide")
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")
    nm = len(spec["metrics"])
    lines = [
        f"% generated by tools/make_tables.py from {spec_path or 'a spec dict'} -- do not edit by hand",
        f"% mode: {spec['mode']}; {spec.get('caption_note', '')}",
    ]
    for r, row in zip(spec["rows"], rows):
        n = next(iter(row.values()))[spec["metrics"][0]][2]
        src = f"{n} run(s), mode {row_mode(r, spec)}: {r['runs']}" if "runs" in r else f"external {r['key']}"
        lines.append(f"% {r['label']}: " + src)
    if layout == "by_dataset":
        # one block of rows per test set, metrics as columns (narrow enough for one text column)
        nr = len(spec["rows"])
        lines.append(r"\begin{tabular}{ll" + "c" * nm + "}")
        lines.append(r"\toprule")
        lines.append("Set & Method & " + " & ".join(HEADERS[m] for m in spec["metrics"]) + r" \\")
        for d, ds in enumerate(spec["datasets"]):
            lines.append(r"\midrule")
            for i, r in enumerate(spec["rows"]):
                first = rf"\multirow{{{nr}}}{{*}}{{{ds}}}" if i == 0 else ""
                vals = [cells[i][cols.index((ds, m))] for m in spec["metrics"]]
                lines.append(f"{first} & {r['label']} & " + " & ".join(vals) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        return "\n".join(lines) + "\n"
    lines.append(r"\begin{tabular}{l" + ("c" * nm + "|") * (len(spec["datasets"]) - 1) + "c" * nm + "}")
    lines.append(r"\toprule")
    lines.append(" & " + " & ".join(rf"\multicolumn{{{nm}}}{{c}}{{{ds}}}" for ds in spec["datasets"]) + r" \\")
    lines.append("Method & " + " & ".join(HEADERS[m] for _, m in cols) + r" \\")
    lines.append(r"\midrule")
    for r, c in zip(spec["rows"], cells):
        lines.append(f"{r['label']} & " + " & ".join(c) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(args.spec))
    tex = build_table(spec, base_dir, spec_path=os.path.abspath(args.spec))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
