"""Tests for tools/seed_analysis.py (standard library only, no torch):  python -m pytest -q tests/test_seed_analysis.py"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import seed_analysis as S  # noqa: E402

SETS = ["CAMO", "CHAMELEON", "COD10K", "NC4K"]


def make_run(tmp, name, sm, wfm, mae=0.05, mode="single_logitup"):
    """sm, wfm: one float (all sets) or a list of 4 floats."""
    d = tmp / name
    d.mkdir()
    sm = sm if isinstance(sm, list) else [sm] * 4
    wfm = wfm if isinstance(wfm, list) else [wfm] * 4
    res = {ds: {m: 0.5 for m in S.METRICS} for ds in SETS}
    for i, ds in enumerate(SETS):
        res[ds].update(Sm=sm[i], wFm=wfm[i], MAE=mae)
    (d / f"eval_{mode}.json").write_text(json.dumps({"mode": mode, "results": res}))
    return str(d)


def test_stats_range():
    s = S.stats([0.80, 0.82, 0.81])
    assert s["mean"] == pytest.approx(0.81)
    assert s["range"] == pytest.approx(0.02)
    assert s["n"] == 3


def test_stats_single_value_has_zero_range_and_no_std():
    s = S.stats([0.7])
    assert s["range"] == 0.0 and s["std"] is None


def test_verdict_tie_within_noise():
    assert S.verdict([0.801], [0.800], "Sm", noise=0.002) == "tie"


def test_verdict_gap_must_exceed_noise_strictly():
    assert S.verdict([0.75], [0.5], "Sm", noise=0.25) == "tie"


def test_verdict_higher_wins_beyond_noise():
    assert S.verdict([0.80], [0.85], "wFm", noise=0.01) == "b"


def test_verdict_mae_lower_wins():
    assert S.verdict([0.030], [0.040], "MAE", noise=0.001) == "a"


def test_branch_T_when_r7_gain_within_seed_noise(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.80 + 0.01 * i, 0.80) for i in range(3)],   # Sm range .02
        "R7": [make_run(tmp_path, f"r7s{i}", 0.81 + 0.01 * i, 0.80) for i in range(3)],   # gap .01 < .02
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.90, 0.90)],
    }
    rep = S.analyse(g, "single_logitup")
    assert rep["r7_vs_r0"]["overall"] == "tie"
    assert rep["branch"] == "T"


def test_branch_M_when_r7_wins_and_r9_beats_r8(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.800 + 0.001 * i, 0.80) for i in range(3)],  # range .002
        "R7": [make_run(tmp_path, f"r7s{i}", 0.820 + 0.001 * i, 0.80) for i in range(3)],
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.81, 0.81)],
    }
    rep = S.analyse(g, "single_logitup")
    assert rep["r7_vs_r0"]["overall"] == "R7"
    assert rep["r9_vs_r8"]["sets_r9_better_sm_and_wfm"] == 4
    assert rep["branch"] == "M"


def test_branch_N_when_r9_only_better_on_sm(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.800 + 0.001 * i, 0.80) for i in range(3)],
        "R7": [make_run(tmp_path, f"r7s{i}", 0.820 + 0.001 * i, 0.80) for i in range(3)],
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.81, 0.80)],   # Sm better, wFm tie -> not credited
    }
    rep = S.analyse(g, "single_logitup")
    assert rep["branch"] == "N"


def test_overall_needs_three_of_four_sets(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.800 + 0.001 * i, 0.80) for i in range(3)],
        "R7": [make_run(tmp_path, f"r7s{i}", [0.82 + 0.001 * i, 0.82 + 0.001 * i, 0.80, 0.80], 0.80) for i in range(3)],
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.80, 0.80)],
    }
    rep = S.analyse(g, "single_logitup")
    assert rep["r7_vs_r0"]["sets_won"]["R7"]["Sm"] == 2
    assert rep["r7_vs_r0"]["overall"] == "tie"


def test_ablation_helps_only_beyond_r7_range_on_three_sets(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.80, 0.80) for i in range(3)],
        "R7": [make_run(tmp_path, f"r7s{i}", 0.800 + 0.002 * i, 0.80) for i in range(3)],  # range .004, mean .802
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.80, 0.80)],
        "R11": [make_run(tmp_path, "r11", [0.79, 0.79, 0.79, 0.80], 0.80)],   # drop .012 on 3 sets
        "R12": [make_run(tmp_path, "r12", 0.799, 0.80)],                       # drop .003 < .004
    }
    rep = S.analyse(g, "single_logitup")
    abl = rep["ablations"]
    assert abl["R11"]["helps_overall"] is True
    assert abl["R12"]["helps_overall"] is False
    assert "R13" not in abl          # missing runs are skipped, not invented


def test_markdown_mentions_branch(tmp_path):
    g = {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.80, 0.80) for i in range(3)],
        "R7": [make_run(tmp_path, f"r7s{i}", 0.80, 0.80) for i in range(3)],
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.80, 0.80)],
    }
    md = S.to_markdown(S.analyse(g, "single_logitup"))
    assert "Branch: **T**" in md


# ------------------------------------------------------------------ R10 (CHANGES.md 17)
@pytest.mark.parametrize("r10_vs_r0, r7_vs_r10, expected", [
    ("R0", "R7", "hurts"),            # checked first
    ("R0", "tie", "hurts"),
    ("R10", "tie", "transfers"),
    ("R10", "R10", "transfers"),
    ("R10", "R7", "both"),
    ("tie", "R7", "needs_both"),
    ("tie", "tie", "inconclusive"),
    ("tie", "R10", "inconclusive"),
])
def test_r10_outcome_table(r10_vs_r0, r7_vs_r10, expected):
    assert S.r10_outcome(r10_vs_r0, r7_vs_r10) == expected


def _gate_a_groups(tmp_path):
    return {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.800 + 0.001 * i, 0.80) for i in range(3)],   # range .002
        "R7": [make_run(tmp_path, f"r7s{i}", 0.820 + 0.001 * i, 0.80) for i in range(3)],   # mean .821
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.80, 0.80)],
    }


def test_r10_section_absent_without_group(tmp_path):
    rep = S.analyse(_gate_a_groups(tmp_path), "single_logitup")
    assert "r10" not in rep
    assert "## R10" not in S.to_markdown(rep)


def test_r10_transfers_end_to_end(tmp_path):
    g = _gate_a_groups(tmp_path)
    g["R10"] = [make_run(tmp_path, "r10", 0.821, 0.80)]
    rep = S.analyse(g, "single_logitup")
    assert rep["r10"]["r10_vs_r0"]["overall"] == "R10"
    assert rep["r10"]["r7_vs_r10"]["overall"] == "tie"
    assert rep["r10"]["outcome"] == "transfers"
    assert "Outcome: **transfers**" in S.to_markdown(rep)


def _base_groups(tmp_path):
    return {
        "R0": [make_run(tmp_path, f"r0s{i}", 0.80 + 0.001 * i, 0.80) for i in range(3)],   # Sm range .002
        "R7": [make_run(tmp_path, f"r7s{i}", 0.80, 0.80) for i in range(3)],
        "R8": [make_run(tmp_path, "r8", 0.80, 0.80)],
        "R9": [make_run(tmp_path, "r9", 0.80, 0.80)],
    }


def test_r5_vs_r0_uses_larger_seed_range_and_overall_rule(tmp_path):
    """CHANGES 14: R5 vs R0 follows the section-13 rule (noise = larger of the two seed ranges)."""
    g = _base_groups(tmp_path)
    # R5 Sm range .010 (> R0 .002). Gap on sets 0-2 = .812 - .801 = .011 > .010 -> R5; set 3 gap .008 -> tie.
    sm = [[0.807, 0.807, 0.807, 0.804], [0.812, 0.812, 0.812, 0.809], [0.817, 0.817, 0.817, 0.814]]
    g["R5"] = [make_run(tmp_path, f"r5s{i}", sm[i], 0.80) for i in range(3)]
    rep = S.analyse(g, "single_logitup")
    r = rep["r5_vs_r0"]
    assert r["table"]["CAMO"]["Sm"]["noise"] == pytest.approx(0.010)
    assert [r["table"][ds]["Sm"]["verdict"] for ds in SETS] == ["a", "a", "a", "tie"]
    assert r["sets_won"]["R5"]["Sm"] == 3 and r["overall"] == "R5"
    assert "R5 vs R0" in S.to_markdown(rep)


def test_r5_vs_r0_absent_without_r5(tmp_path):
    assert "r5_vs_r0" not in S.analyse(_base_groups(tmp_path), "single_logitup")


def test_overall_is_mixed_when_both_models_meet_the_condition(tmp_path):
    """CHANGES 21: a wins Sm on 4 sets and b wins wFm on 4 sets -> neither is better overall."""
    g = _base_groups(tmp_path)
    g["R5"] = [make_run(tmp_path, f"r5s{i}", 0.85, 0.75) for i in range(3)]
    assert S.analyse(g, "single_logitup")["r5_vs_r0"]["overall"] == "mixed"


def test_r10_outcome_is_mixed_when_a_comparison_is_mixed():
    assert S.r10_outcome("mixed", "tie") == "mixed"
    assert S.r10_outcome("R10", "mixed") == "mixed"


def test_r10_with_three_seeds_uses_its_own_range_too(tmp_path):
    """CHANGES 21: noise = larger seed range of the two compared models (R0 range .002, R10 range .030)."""
    g = _gate_a_groups(tmp_path)
    g["R10"] = [make_run(tmp_path, f"r10s{i}", 0.80 + 0.015 * i, 0.80) for i in range(3)]
    rep = S.analyse(g, "single_logitup")["r10"]
    assert rep["r10_vs_r0"]["table"]["CAMO"]["Sm"]["noise"] == pytest.approx(0.030)
    assert rep["r7_vs_r10"]["table"]["CAMO"]["Sm"]["noise"] == pytest.approx(0.030)
    assert rep["r10_vs_r0"]["overall"] == "tie"
