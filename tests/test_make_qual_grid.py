"""Tests for tools/make_qual_grid.py (torch-free: numpy + opencv):  python -m pytest -q tests/test_make_qual_grid.py"""

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import make_qual_grid as Q  # noqa: E402

PICKS_MD = """# Qualitative figure F4
| set | image 1 | image 2 |
|---|---|---|
| CAMO | a.png | b.png |
| NC4K | 2317.png | 3424.png |

Laptop destination: ...
"""


def test_parse_picks_reads_table_in_order(tmp_path):
    p = tmp_path / "QUAL_PICKS.md"
    p.write_text(PICKS_MD)
    assert Q.parse_picks(str(p)) == [("CAMO", "a.png"), ("CAMO", "b.png"), ("NC4K", "2317.png"), ("NC4K", "3424.png")]


def test_letterbox_exact_size_and_keeps_aspect():
    img = np.zeros((100, 200), np.uint8) + 255          # 2:1 white image
    out = Q.letterbox(img, 120, 120, pad=0)
    assert out.shape == (120, 120)
    rows = np.where(out.max(axis=1) > 0)[0]
    assert rows.max() - rows.min() + 1 == 60           # 120 x 60 content, centred, aspect 2:1 kept
    assert out[:, 0].max() == 255 and out[0].max() == 0


def test_letterbox_does_not_change_values_when_no_resize_needed():
    img = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    out = Q.letterbox(img, 64, 64, pad=0)
    assert np.array_equal(out, img)


def test_row_strip_size_and_gaps():
    cells = [np.full((10, 10, 3), v, np.uint8) for v in (50, 100, 150)]
    strip = Q.row_strip(cells, gap=2, gap_value=255)
    assert strip.shape == (10, 34, 3)
    assert (strip[:, 10:12] == 255).all() and (strip[:, 12:22] == 100).all()


def test_build_rows_reads_files_and_writes_strips(tmp_path):
    src = tmp_path / "qual"
    gt_root = tmp_path / "TestGT"
    (src / "Imgs" / "CAMO").mkdir(parents=True)
    (gt_root / "CAMO" / "GT").mkdir(parents=True)
    for m in ("R0", "R7"):
        (src / m / "CAMO").mkdir(parents=True)
    img = np.full((40, 80, 3), 128, np.uint8)
    cv2.imwrite(str(src / "Imgs" / "CAMO" / "a.jpg"), img)
    cv2.imwrite(str(gt_root / "CAMO" / "GT" / "a.png"), np.full((40, 80), 255, np.uint8))
    cv2.imwrite(str(src / "R0" / "CAMO" / "a.png"), np.full((40, 80), 10, np.uint8))
    cv2.imwrite(str(src / "R7" / "CAMO" / "a.png"), np.full((40, 80), 20, np.uint8))
    out = tmp_path / "out"
    paths = Q.build_rows([("CAMO", "a.png")], str(src), str(gt_root), ["R0", "R7"], str(out), cell=(60, 30), gap=0)
    assert [os.path.basename(p) for p in paths] == ["f4_row_image.png", "f4_row_gt.png", "f4_row_R0.png", "f4_row_R7.png"]
    r7 = cv2.imread(paths[3], cv2.IMREAD_UNCHANGED)
    assert r7.shape[:2] == (30, 60) and r7[15, 30].tolist() == [20, 20, 20]


def test_build_rows_fails_loudly_on_missing_map(tmp_path):
    with pytest.raises(FileNotFoundError):
        Q.build_rows([("CAMO", "x.png")], str(tmp_path), str(tmp_path), ["R0"], str(tmp_path / "o"), cell=(10, 10))
