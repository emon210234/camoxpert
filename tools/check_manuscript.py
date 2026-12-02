"""Check the manuscript against the project rules before it leaves the laptop (plan task C3, CHANGES 18).

    python tools/check_manuscript.py --paper ../paper_v2 --runs ../runs/R0_zoomnext_b5_s0 ... \
        [--extra-json ../_workspace/seed_analysis.json ...] --refs ../_workspace/REFS_CHECK.md

Prints one line per problem and exits with 1 if there is any (0 = clean). Standard library only.
Checked text = main.tex, sections/*.tex, highlights.txt (LaTeX comments are ignored; generated tables/ are not
read, because make_tables.py writes them from the JSON files directly).

(a) Numbers. Every decimal below 1 written in prose (0.881, .0031, -0.012) must equal a value found in the result
    JSON files (all *.json directly inside each --runs folder, plus every --extra-json file), rounded to the same
    number of decimals, 3 or 4 (signs are ignored, so differences can be backed by signed values). Every
    percentage with 1 or 2 decimals (84.8\\%) must equal 100 x such a value, rounded the same way. Anything else
    (hyper-parameters such as 0.5, integer percentages such as 1\\%) must be listed in <paper>/numbers_allow.txt,
    one token per line ("0.5", "1%"; text after # is a comment).
(b) Banned terms: Mamba, state space, spectral, state of the art, SOTA, SSM, selective scan (case-insensitive;
    also in figures/src/*.tex, where diagram labels live).
(c) JVCI limits: abstract <= 250 words; 1-7 keywords; highlights.txt has 3-5 non-empty lines of <= 85 characters.
(d) Every \\cite key must be marked VERIFIED (and not REJECTED) in REFS_CHECK.md (first column of a table row).
(e) Every entry of references_v2.bib must be VERIFIED in REFS_CHECK.md too (only verified references may be listed).
"""

import argparse
import glob
import json
import os
import re
import sys

BANNED = [
    ("mamba", r"mamba"),
    ("state space", r"state[\s-]+space"),
    ("spectral", r"spectral"),
    ("state of the art", r"state[\s-]+of[\s-]+the[\s-]+art"),
    ("SOTA", r"\bsota\b"),
    ("SSM", r"\bssms?\b"),
    ("selective scan", r"selective[\s-]+scan"),
]
# A decimal below 1 that is not part of a version string such as 1.4.2 (no digit or dot right before it,
# no ".digit" or letter right after it; a sentence-ending full stop is fine).
DECIMAL = re.compile(r"(?<![\d.\w])[+-]?(0?\.(\d+))(?!\.?\d)(?![A-Za-z_])(?!\s*\\%)")
PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.(\d+))?)\s*\\%")
CITE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
BIBKEY = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
ABSTRACT_WORDS, KEYWORDS_MAX, HL_MIN, HL_MAX, HL_CHARS = 250, 7, 3, 5, 85


def strip_comment(line):
    """Remove a LaTeX comment (an unescaped %) from one line."""
    return re.sub(r"(?<!\\)%.*$", "", line)


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [strip_comment(ln.rstrip("\n")) for ln in f]


def json_values(paths):
    """All numbers (not bools) anywhere inside the given JSON files."""
    out = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for p in paths:
        with open(p, encoding="utf-8") as f:
            walk(json.load(f))
    return out


def backed_tokens(values):
    """Strings a backed number may take: |v| with 3 or 4 decimals, 100|v| with 1 or 2 decimals (+ '%')."""
    toks = set()
    for v in values:
        a = abs(v)
        for k in (3, 4):
            toks.add(f"{a:.{k}f}")
        for k in (1, 2):
            toks.add(f"{100 * a:.{k}f}%")
    return toks


def load_allow(paper_dir):
    path = os.path.join(paper_dir, "numbers_allow.txt")
    allow = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                tok = ln.split("#", 1)[0].strip().replace("\\%", "%")
                if tok:
                    allow.add("0" + tok if tok.startswith(".") else tok)
    return allow


def verified_keys(refs_check):
    """Keys in the first column of REFS_CHECK.md table rows whose last column says VERIFIED (not REJECTED)."""
    keys = set()
    with open(refs_check, encoding="utf-8") as f:
        for ln in f:
            if not ln.lstrip().startswith("|"):
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            status = cells[-1].upper()
            if "VERIFIED" in status and "REJECTED" not in status:
                keys.add(cells[0])
    return keys


def env_body(text, env):
    m = re.search(r"\\begin\{" + env + r"\}(.*?)\\end\{" + env + r"\}", text, re.S)
    return m.group(1) if m else None


def count_words(tex):
    tex = re.sub(r"\\cite[a-zA-Z]*\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\[a-zA-Z]+\*?", " ", tex)
    tex = re.sub(r"[{}$~]", " ", tex)
    return sum(1 for w in tex.split() if re.search(r"[A-Za-z0-9]", w))


def check(paper_dir, results_dirs, refs_check, extra_json=()):
    """-> list of problems (strings); empty list = the manuscript passes."""
    problems = []
    main = os.path.join(paper_dir, "main.tex")
    sections = sorted(glob.glob(os.path.join(paper_dir, "sections", "*.tex")))
    highlights = os.path.join(paper_dir, "highlights.txt")
    figures = sorted(glob.glob(os.path.join(paper_dir, "figures", "src", "*.tex")))
    prose = [main] + sections + ([highlights] if os.path.exists(highlights) else [])

    json_files = [p for d in results_dirs for p in sorted(glob.glob(os.path.join(d, "*.json")))] + list(extra_json)
    backed = backed_tokens(json_values(json_files))
    allow = load_allow(paper_dir)
    verified = verified_keys(refs_check)

    def rel(p):
        return os.path.relpath(p, paper_dir)

    for path in prose:
        for i, line in enumerate(read_lines(path), 1):
            for m in DECIMAL.finditer(line):
                tok, digits = "0" + m.group(1).lstrip("0"), m.group(2)
                ok = tok in allow or (len(digits) in (3, 4) and tok in backed)
                if not ok:
                    problems.append(f"{rel(path)}:{i}: number {m.group(0).strip()} not found in the result JSON "
                                    f"(3-4 decimals) or numbers_allow.txt")
            for m in PERCENT.finditer(line):
                tok, digits = m.group(1) + "%", m.group(2) or ""
                ok = tok in allow or (len(digits) in (1, 2) and tok in backed)
                if not ok:
                    problems.append(f"{rel(path)}:{i}: percentage {m.group(1)}% not backed by a result JSON value "
                                    f"(1-2 decimals) or numbers_allow.txt")

    for path in prose + figures:
        for i, line in enumerate(read_lines(path), 1):
            for label, pat in BANNED:
                if re.search(pat, line, re.I):
                    problems.append(f"{rel(path)}:{i}: banned term '{label}'")

    main_text = "\n".join(read_lines(main))
    abstract = env_body(main_text, "abstract")
    if abstract is not None and count_words(abstract) > ABSTRACT_WORDS:
        problems.append(f"main.tex: abstract has {count_words(abstract)} words (max {ABSTRACT_WORDS})")
    kw_body = env_body(main_text, "keyword")
    n_kw = len([k for k in re.split(r"\\sep", kw_body or "") if k.strip()])
    if not 1 <= n_kw <= KEYWORDS_MAX:
        problems.append(f"main.tex: {n_kw} keywords (need 1-{KEYWORDS_MAX})")
    if os.path.exists(highlights):
        with open(highlights, encoding="utf-8") as f:
            hl = [ln.rstrip("\n") for ln in f]
        lines = [(i, ln.strip()) for i, ln in enumerate(hl, 1) if ln.strip()]
        if not HL_MIN <= len(lines) <= HL_MAX:
            problems.append(f"highlights.txt: {len(lines)} highlights (need {HL_MIN}-{HL_MAX})")
        for i, ln in lines:
            if len(ln) > HL_CHARS:
                problems.append(f"highlights.txt:{i}: {len(ln)} characters (max {HL_CHARS})")
    else:
        problems.append("highlights.txt missing")

    for path in [main] + sections:
        for i, line in enumerate(read_lines(path), 1):
            for m in CITE.finditer(line):
                for key in (k.strip() for k in m.group(1).split(",")):
                    if key and key not in verified:
                        problems.append(f"{rel(path)}:{i}: \\cite key '{key}' is not VERIFIED in REFS_CHECK.md")

    bib = os.path.join(paper_dir, "references_v2.bib")
    if os.path.exists(bib):
        with open(bib, encoding="utf-8") as f:
            for key in BIBKEY.findall(f.read()):
                if key not in verified:
                    problems.append(f"references_v2.bib: entry '{key}' is not VERIFIED in REFS_CHECK.md")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", required=True, help="paper folder (main.tex, sections/, highlights.txt)")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders whose *.json files back the numbers")
    ap.add_argument("--extra-json", nargs="*", default=[], help="analysis JSON files (seed_analysis, diag, profile)")
    ap.add_argument("--refs", required=True, help="_workspace/REFS_CHECK.md")
    args = ap.parse_args(argv)
    found = check(args.paper, args.runs, args.refs, extra_json=args.extra_json)
    for p in found:
        print(p)
    print(f"{len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
