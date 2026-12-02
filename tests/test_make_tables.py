"""Tests for tools/make_tables.py (standard library only, no torch):  python -m pytest -q tests/test_make_tables.py"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import make_tables as MT  # noqa: E402

SETS = ["CAMO", "CHAMELEON", "COD10K", "NC4K"]


def make_run(tmp, name, mode, sm, wfm=0.7, mae=0.05):
    d = tmp / name
    d.mkdir(exist_ok=True)
    res = {ds: {"Sm": sm, "wFm": wfm, "MAE": mae, "meanEm": 0.9} for ds in SETS}
    (d / f"eval_{mode}.json").write_text(json.dumps({"mode": mode, "results": res}))
    return str(d)


def spec_for(rows, mode="single_logitup", **extra):
    s = {"mode": mode, "datasets": SETS, "metrics": ["Sm", "MAE"], "digits": 3, "rows": rows}
    s.update(extra)
    return s


def test_make_tables_logitup_mode(tmp_path):
    run = make_run(tmp_path, "r", "single", sm=0.80)
    make_run(tmp_path, "r", "single_logitup", sm=0.90)
    tex = MT.build_table(spec_for([{"label": "A", "runs": [run]}]), str(tmp_path))
    assert "0.900" in tex
    assert "0.800" not in tex


def test_unknown_mode_is_rejected(tmp_path):
    run = make_run(tmp_path, "r", "single", sm=0.80)
    with pytest.raises(ValueError, match="mode"):
        MT.build_table(spec_for([{"label": "A", "runs": [run]}], mode="logits"), str(tmp_path))


def test_row_mode_overrides_spec_mode(tmp_path):
    run = make_run(tmp_path, "r", "single", sm=0.80)
    make_run(tmp_path, "r", "single_logitup", sm=0.90)
    rows = [{"label": "probs", "runs": [run], "mode": "single"}, {"label": "logits", "runs": [run]}]
    tex = MT.build_table(spec_for(rows), str(tmp_path))
    line_p = next(ln for ln in tex.splitlines() if ln.startswith("probs &"))
    line_l = next(ln for ln in tex.splitlines() if ln.startswith("logits &"))
    assert "0.800" in line_p and "0.900" not in line_p
    assert "0.900" in line_l


def test_show_range_prints_seed_range_not_std(tmp_path):
    runs = [make_run(tmp_path, f"s{i}", "single_logitup", sm=v) for i, v in enumerate([0.80, 0.82, 0.81])]
    tex = MT.build_table(spec_for([{"label": "A", "runs": runs}], show_range=True), str(tmp_path))
    line = next(ln for ln in tex.splitlines() if ln.startswith("A &"))
    assert "0.810" in line
    assert "(0.020)" in line  # range = max - min = 0.020; std would be 0.010
    assert "0.010" not in line


def test_show_range_single_run_prints_no_range(tmp_path):
    run = make_run(tmp_path, "s0", "single_logitup", sm=0.80)
    tex = MT.build_table(spec_for([{"label": "A", "runs": [run]}], show_range=True), str(tmp_path))
    line = next(ln for ln in tex.splitlines() if ln.startswith("A &"))
    assert "(" not in line


def test_best_mae_is_lowest(tmp_path):
    a = make_run(tmp_path, "a", "single_logitup", sm=0.8, mae=0.040)
    b = make_run(tmp_path, "b", "single_logitup", sm=0.8, mae=0.050)
    tex = MT.build_table(spec_for([{"label": "A", "runs": [a]}, {"label": "B", "runs": [b]}]), str(tmp_path))
    assert r"\textbf{0.040}" in tex
    assert r"\underline{0.050}" in tex


def test_range_digits_can_exceed_mean_digits(tmp_path):
    runs = [make_run(tmp_path, f"s{i}", "single_logitup", sm=0.8, mae=v) for i, v in enumerate([0.0421, 0.0423, 0.0424])]
    spec = spec_for([{"label": "A", "runs": runs}], show_range=True, range_digits=4)
    line = next(ln for ln in MT.build_table(spec, str(tmp_path)).splitlines() if ln.startswith("A &"))
    assert "0.042" in line and "(0.0003)" in line


def test_marks_off_removes_bold_and_underline(tmp_path):
    a = make_run(tmp_path, "a", "single_logitup", sm=0.8, mae=0.040)
    b = make_run(tmp_path, "b", "single_logitup", sm=0.7, mae=0.050)
    spec = spec_for([{"label": "A", "runs": [a]}, {"label": "B", "runs": [b]}], marks=False)
    tex = MT.build_table(spec, str(tmp_path))
    assert r"\textbf" not in tex and r"\underline" not in tex


def test_layout_by_dataset_puts_sets_in_row_blocks(tmp_path):
    a = make_run(tmp_path, "a", "single_logitup", sm=0.80, mae=0.040)
    b = make_run(tmp_path, "b", "single_logitup", sm=0.90, mae=0.050)
    spec = spec_for([{"label": "A", "runs": [a]}, {"label": "B", "runs": [b]}], layout="by_dataset", marks=False)
    lines = MT.build_table(spec, str(tmp_path)).splitlines()
    assert r"\begin{tabular}{llcc}" in lines
    header = next(ln for ln in lines if ln.startswith("Set & Method"))
    assert r"$S_\alpha\uparrow$" in header and r"$M\downarrow$" in header
    body = [ln for ln in lines if " & A & " in ln or " & B & " in ln]
    assert len(body) == 2 * len(SETS)
    first_camo = next(ln for ln in lines if ln.startswith(r"\multirow{2}{*}{CAMO}"))
    assert "& A & 0.800 & 0.040" in first_camo


def test_unknown_layout_is_rejected(tmp_path):
    a = make_run(tmp_path, "a", "single_logitup", sm=0.80)
    with pytest.raises(ValueError, match="layout"):
        MT.build_table(spec_for([{"label": "A", "runs": [a]}], layout="sideways"), str(tmp_path))
