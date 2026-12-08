"""Qualitative figure F4: one PNG strip per row (input image, ground truth, one row per model) from saved maps.

The picks come from _workspace/QUAL_PICKS.md (fixed by a seeded draw before any map was viewed). Every cell is
the original file, resized to fit a fixed cell with its aspect ratio kept and white padding (no cropping, no
thresholding, no other change of the prediction values). The LaTeX figure puts the strips under each other and
adds the row and column labels, so the text stays vector.

    python tools/make_qual_grid.py --picks ../_workspace/QUAL_PICKS.md --src ../runs/_qual_F4 \
        --gt ../data/TestGT --models R0_zoomnext_b5_s1 R7_camoxpert_ual_s1 --out ../paper_v2/figures/f4
"""

import argparse
import glob
import os
import re

import cv2
import numpy as np


def parse_picks(md_path):
    """[(set, gt_name), ...] in table order (image 1 then image 2 per set)."""
    picks = []
    with open(md_path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^\|\s*([A-Za-z0-9]+)\s*\|\s*(\S+\.png)\s*\|\s*(\S+\.png)\s*\|\s*$", line)
            if m:
                picks += [(m.group(1), m.group(2)), (m.group(1), m.group(3))]
    return picks


def letterbox(img, w, h, pad=255):
    """Fit img into a w x h cell, aspect kept, centred, padded with `pad`. No resize if it already fits exactly."""
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img.copy()
    s = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.full((h, w) + img.shape[2:], pad, img.dtype)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = r
    return out


def row_strip(cells, gap=4, gap_value=255):
    """Concatenate equally sized cells left to right with a gap between them."""
    h = cells[0].shape[0]
    sep = np.full((h, gap) + cells[0].shape[2:], gap_value, cells[0].dtype)
    parts = []
    for i, c in enumerate(cells):
        if i:
            parts.append(sep)
        parts.append(c)
    return np.concatenate(parts, axis=1)


def _read(path, color):
    im = cv2.imread(path, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im if color else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)


def _image_path(src, ds, name):
    stem = os.path.splitext(name)[0]
    hits = sorted(glob.glob(os.path.join(src, "Imgs", ds, stem + ".*")))
    if not hits:
        raise FileNotFoundError(os.path.join(src, "Imgs", ds, stem + ".*"))
    return hits[0]


def build_rows(picks, src, gt_root, models, out_dir, cell=(240, 180), gap=4):
    """Writes f4_row_image.png, f4_row_gt.png, f4_row_<model>.png; returns their paths in this order."""
    w, h = cell
    rows = {"image": [], "gt": []}
    rows.update({m: [] for m in models})
    for ds, name in picks:
        rows["image"].append(letterbox(_read(_image_path(src, ds, name), True), w, h))
        rows["gt"].append(letterbox(_read(os.path.join(gt_root, ds, "GT", name), False), w, h))
        for m in models:
            rows[m].append(letterbox(_read(os.path.join(src, m, ds, name), False), w, h))
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for key, cells in rows.items():
        p = os.path.join(out_dir, f"f4_row_{key}.png")
        cv2.imwrite(p, row_strip(cells, gap=gap))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--src", required=True, help="folder with Imgs/<set>/ and <model>/<set>/ maps")
    ap.add_argument("--gt", required=True, help="folder with <set>/GT/")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", nargs=2, type=int, default=[240, 180], metavar=("W", "H"))
    ap.add_argument("--gap", type=int, default=4)
    a = ap.parse_args()
    picks = parse_picks(a.picks)
    for p in build_rows(picks, a.src, a.gt, a.models, a.out, cell=tuple(a.cell), gap=a.gap):
        print("wrote", p)


if __name__ == "__main__":
    main()
