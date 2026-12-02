"""Tests for tools/check_manuscript.py (standard library only, no torch):
    python -m pytest -q tests/test_check_manuscript.py
Each test builds a tiny paper folder (main.tex, sections/, highlights.txt, references_v2.bib), a run folder with an
eval JSON, and a REFS_CHECK.md, then checks that exactly the planted problem is reported."""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import check_manuscript as CM  # noqa: E402

MAIN = r"""\documentclass{elsarticle}
\begin{document}
\begin{frontmatter}
\title{T}
\begin{abstract}
%s
\end{abstract}
\begin{keyword}
%s
\end{keyword}
\end{frontmatter}
\input{sections/intro}
\end{document}
"""
GOOD_HIGHLIGHTS = "First highlight line.\nSecond highlight line.\nThird highlight line.\n"
REFS = """# REFS_CHECK
| key | reference | evidence | status |
|---|---|---|---|
| goodkey | A. Paper. 2020 | doi | VERIFIED |
| badkey | B. Paper. 2021 | doi | REJECTED: wrong year |
"""
BIB = "@article{goodkey,\n title={A}, year={2020}\n}\n"


def make_paper(tmp, body="Plain text.", abstract="Short abstract.", keywords=r"camouflage \sep detection",
               highlights=GOOD_HIGHLIGHTS, bib=BIB, allow=None):
    paper = tmp / "paper"
    (paper / "sections").mkdir(parents=True)
    (paper / "main.tex").write_text(MAIN % (abstract, keywords), encoding="utf-8")
    (paper / "sections" / "intro.tex").write_text(body, encoding="utf-8")
    (paper / "highlights.txt").write_text(highlights, encoding="utf-8")
    (paper / "references_v2.bib").write_text(bib, encoding="utf-8")
    if allow is not None:
        (paper / "numbers_allow.txt").write_text(allow, encoding="utf-8")
    run = tmp / "runs" / "R0_s0"
    run.mkdir(parents=True)
    (run / "eval_single_logitup.json").write_text(
        json.dumps({"results": {"CAMO": {"Sm": 0.88004, "wFm": 0.84779, "MAE": 0.043006}}}), encoding="utf-8")
    refs = tmp / "REFS_CHECK.md"
    refs.write_text(REFS, encoding="utf-8")
    return str(paper), [str(run)], str(refs)


def problems(tmp, **kw):
    paper, runs, refs = make_paper(tmp, **kw)
    return CM.check(paper, runs, refs)


def test_clean_paper_has_no_problems(tmp_path):
    assert problems(tmp_path, body="We cite~\\cite{goodkey}. Sm is 0.880 and 0.8800 on CAMO.") == []


def test_check_flags_unbacked_number(tmp_path):
    out = problems(tmp_path, body="Line one.\nOur Sm is 0.891 on CAMO.\n")
    assert len(out) == 1
    assert "intro.tex:2" in out[0] and "0.891" in out[0]


def test_leading_dot_number_is_checked(tmp_path):
    assert problems(tmp_path, body="MAE .043 is backed.") == []
    assert len(problems(tmp_path / "b", body="MAE .044 is not.")) == 1


def test_signed_difference_uses_absolute_value(tmp_path):
    paper, runs, refs = make_paper(tmp_path, body="The gap is -.0123 on CAMO.")
    extra = tmp_path / "analysis.json"
    extra.write_text(json.dumps({"CAMO": {"Sm": {"diff": -0.01231}}}), encoding="utf-8")
    assert CM.check(paper, runs, refs, extra_json=[str(extra)]) == []


def test_version_numbers_and_comments_are_ignored(tmp_path):
    body = "PyTorch 2.7.1 and PySODMetrics 1.4.2 and 0.9.12.\n% a comment with 0.777\nText 50\\% done.\n"
    assert problems(tmp_path, body=body, allow="50%\n") == []


def test_allow_list_accepts_hyperparameters(tmp_path):
    body = "The IoU weight is 0.5 and the threshold 0.1."
    assert len(problems(tmp_path, body=body)) == 2
    assert problems(tmp_path / "b", body=body, allow="0.5  # IoU weight\n0.1\n") == []


def test_percentage_matches_fraction(tmp_path):
    # 0.84779 -> 84.78 % (2 decimals) and 84.8 % (1 decimal)
    assert problems(tmp_path, body="wFm is 84.78\\% and 84.8\\%.") == []
    out = problems(tmp_path / "b", body="wFm is 84.90\\%.")
    assert len(out) == 1 and "84.90" in out[0]


def test_check_banned_terms(tmp_path):
    body = "A Mamba block.\nA state-space model.\nSpectral router.\nState of the art.\nOur SOTA.\nSSM and selective scan.\n"
    out = problems(tmp_path, body=body)
    found = " ".join(out).lower()
    for term in ["mamba", "state space", "spectral", "state of the art", "sota", "ssm", "selective scan"]:
        assert term in found, term
    assert problems(tmp_path / "b", body="% Mamba in a comment only\nclean text\n") == []


def test_check_highlight_length(tmp_path):
    hl = "a" * 86 + "\nSecond.\nThird.\n"
    out = problems(tmp_path, highlights=hl)
    assert len(out) == 1 and "86" in out[0]


def test_highlight_count(tmp_path):
    assert len(problems(tmp_path, highlights="One.\nTwo.\n")) == 1
    assert len(problems(tmp_path / "b", highlights="1\n2\n3\n4\n5\n6\n")) == 1


def test_check_abstract_250(tmp_path):
    assert problems(tmp_path, abstract=" ".join(["word"] * 250)) == []
    out = problems(tmp_path / "b", abstract=" ".join(["word"] * 251))
    assert len(out) == 1 and "251" in out[0]


def test_keywords_count(tmp_path):
    assert len(problems(tmp_path, keywords="")) == 1
    eight = r" \sep ".join(f"k{i}" for i in range(8))
    assert len(problems(tmp_path / "b", keywords=eight)) == 1


def test_check_unverified_cite(tmp_path):
    out = problems(tmp_path, body="See~\\cite{goodkey,badkey} and \\citep{nokey}.")
    joined = " ".join(out)
    assert len(out) == 2
    assert "badkey" in joined and "nokey" in joined


def test_bib_entry_must_be_verified(tmp_path):
    bib = BIB + "@misc{badkey,\n title={B}\n}\n"
    out = problems(tmp_path, bib=bib)
    assert len(out) == 1 and "badkey" in out[0] and "references_v2.bib" in out[0]


def test_cli_exit_code(tmp_path):
    paper, runs, refs = make_paper(tmp_path, body="Sm 0.999.")
    assert CM.main(["--paper", paper, "--runs", *runs, "--refs", refs]) == 1
    paper2, runs2, refs2 = make_paper(tmp_path / "b", body="Sm 0.880.")
    assert CM.main(["--paper", paper2, "--runs", *runs2, "--refs", refs2]) == 0


# ---------------------------------------------------------------- fix pass after the branch review (CHANGES 18)
def test_pool_uses_only_eval_results_and_extra_json(tmp_path):
    paper, runs, refs = make_paper(tmp_path, body="A value 0.123 from the config.")
    (tmp_path / "runs" / "R0_s0" / "config.json").write_text(json.dumps({"lr": 0.123}), encoding="utf-8")
    assert len(CM.check(paper, runs, refs)) == 1


def test_src_annotation_checks_the_named_value(tmp_path):
    ok = "Sm is 0.8800. % src: R0_s0/eval_single_logitup.json:results.CAMO.Sm\n"
    assert problems(tmp_path, body=ok) == []
    # 0.8478 is a real value (wFm) but not the one the annotation names -> flagged
    bad = "Sm is 0.8478. % src: R0_s0/eval_single_logitup.json:results.CAMO.Sm\n"
    out = problems(tmp_path / "b", body=bad)
    assert len(out) == 1 and "0.8478" in out[0]


def test_src_annotation_unknown_path_is_a_problem(tmp_path):
    out = problems(tmp_path, body="Sm is 0.8800. % src: R0_s0/eval_single_logitup.json:results.CAMO.Nope\n")
    assert len(out) == 1 and "src" in out[0]


def test_strict_requires_src_for_every_result_number(tmp_path):
    paper, runs, refs = make_paper(tmp_path, body="Sm is 0.8800 on CAMO.\nWeight 0.5.\n", allow="0.5\n")
    assert CM.check(paper, runs, refs) == []
    out = CM.check(paper, runs, refs, strict=True)
    assert len(out) == 1 and "intro.tex:1" in out[0]


def test_highlights_checked_raw_with_bare_percent(tmp_path):
    hl = "Gains 9.9% over state-of-the-art.\nTwo.\nThree.\n"
    out = " ".join(problems(tmp_path, highlights=hl)).lower()
    assert "9.9" in out and "state of the art" in out


def test_highlights_bom_is_not_a_character(tmp_path):
    hl = "\ufeff" + "a" * 85 + "\nTwo.\nThree.\n"
    assert problems(tmp_path, highlights=hl) == []


def test_percentage_forms(tmp_path):
    for i, form in enumerate([r"84.9~\%", r"84.9\,\%", r"$84.9$\%", r"\num{84.9}\%", r"84.9{\%}", r".5\%",
                              "84.9 percent"]):
        out = problems(tmp_path / str(i), body=f"wFm rose {form} here.")
        assert len(out) == 1, form


def test_decimals_at_least_one_are_checked(tmp_path):
    out = problems(tmp_path, body="It runs at 25.3 FPS with 88.5M parameters, +1.2 points.")
    assert len(out) == 3
    # 100 x a result value written as points is backed: wFm 0.84779 -> 84.78 / 84.8
    assert problems(tmp_path / "b", body="wFm is 84.78 points.") == []
    assert problems(tmp_path / "c", body="PyTorch 2.7.1, Python 3.11.", allow="3.11\n") == []


def test_cite_and_banned_term_across_lines(tmp_path):
    out = problems(tmp_path, body=r"See \cite{goodkey," + "\n nokey}. The state of the\nart and selective\nscan.\n")
    joined = " ".join(out)
    assert "nokey" in joined and "state of the art" in joined and "selective scan" in joined
    assert any("intro.tex:1" in p and "nokey" in p for p in out)


def test_nocite_and_spaced_cite(tmp_path):
    out = problems(tmp_path, body=r"\nocite{nokey} and \cite {otherkey}.")
    assert len(out) == 2


def test_status_must_start_with_verified(tmp_path):
    paper, runs, refs = make_paper(tmp_path, body=r"\cite{k1} \cite{k2} \cite{k3} \cite{k4}")
    with open(refs, "a", encoding="utf-8") as f:
        f.write("| k1 | x | VERIFIED somewhere | NOT VERIFIED |\n| k2 | x | y | UNVERIFIED |\n"
                "| k3 | x | y | pending: to be VERIFIED |\n| k4 | x | y | VERIFIED (preprint) |\n")
    out = " ".join(CM.check(paper, runs, refs))
    assert "'k1'" in out and "'k2'" in out and "'k3'" in out and "'k4'" not in out


def test_missing_abstract_and_bib_are_reported(tmp_path):
    paper, runs, refs = make_paper(tmp_path)
    main = os.path.join(paper, "main.tex")
    with open(main, encoding="utf-8") as f:
        txt = f.read()
    with open(main, "w", encoding="utf-8") as f:
        f.write(txt.replace(r"\begin{abstract}", "").replace(r"\end{abstract}", ""))
    os.remove(os.path.join(paper, "references_v2.bib"))
    out = " ".join(CM.check(paper, runs, refs))
    assert "abstract not found" in out and "references_v2.bib missing" in out


def _table_setup(tmp_path):
    paper, runs, refs = make_paper(tmp_path)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import make_tables as MT
    specs = os.path.join(paper, "tables", "specs")
    os.makedirs(specs)
    spec = {"mode": "single_logitup", "datasets": ["CAMO"], "metrics": ["Sm"], "digits": 3,
            "rows": [{"label": "A", "runs": runs}]}
    with open(os.path.join(specs, "t.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f)
    tex = MT.build_table(spec, specs, spec_path="x")
    return paper, runs, refs, os.path.join(paper, "tables", "t.tex"), tex


def test_generated_table_matches_regeneration(tmp_path):
    paper, runs, refs, path, tex = _table_setup(tmp_path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    assert CM.check(paper, runs, refs) == []
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex.replace("0.880", "0.890"))
    out = CM.check(paper, runs, refs)
    assert len(out) == 1 and "t.tex" in out[0]


def test_table_without_spec_or_header_is_a_problem(tmp_path):
    paper, runs, refs, path, tex = _table_setup(tmp_path)
    with open(os.path.join(paper, "tables", "typed.tex"), "w", encoding="utf-8") as f:
        f.write(r"\begin{tabular}{l}0.880\end{tabular}" + "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    out = CM.check(paper, runs, refs)
    assert len(out) == 1 and "typed.tex" in out[0]
