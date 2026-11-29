"""Where do the errors come from? Diagnostics on SAVED prediction maps (no GPU, no training).

Reads maps_single/<SET>/<name>.png of several runs and the GT masks, and writes one JSON with:

 0. sanity   : dataset means of Sm, wFm, MAE recomputed here (must match each run's eval_single.json).
 1. failures : per-image IoU at threshold 0.5. "Failure" = IoU < 0.5 (object missed or mostly wrong).
               Reports the share of failure images and the share of the TOTAL Sm deficit (sum of 1-Sm)
               and of the total absolute error (sum of MAE) that they cause.
               -> If a few failure images cause most of the error, the bottleneck is FINDING the
                  object (semantics: encoder, resolution, context), not refining it (decoder, edges).
 2. regions  : the absolute error |p - g| split by where it occurs: boundary band (pixels within
               r = max(2, 1% of the image diagonal) of the GT contour), object interior, background.
 3. oracles  : how much each metric would improve if ONE kind of error were fixed (upper bounds):
               a. binarise   p -> 1[p >= 0.5]             (removes all softness/calibration error)
               b. band       p := g inside the boundary band   (perfect boundaries)
               c. outside    p := g outside the band          (perfect detection, keep boundaries)
 4. size     : mean Sm per bin of object size (GT area / image area): <1%, 1-5%, 5-15%, 15-35%, >35%.
 6. upsample : simulation of "logit-space" upsampling. Training computes p = sigmoid(up(z)) (losses.py
               upsamples the LOGITS), but eval.py computes p = up(sigmoid(z)) (it upsamples the
               PROBABILITIES). The saved map is up(sigmoid(z)) from the model's output grid (G x G:
               112 for CamoXpert, 336 for ZoomNeXt at S = 448). We sample the saved map back at the G x G
               grid centres, invert the sigmoid (z = log(p / (1 - p)), p clipped to [0.5/255, 254.5/255]
               because the maps are uint8, so |z| <= 6.2: this UNDER-states the effect), then
               upsample z to the GT size and apply the sigmoid. Control: the same samples upsampled in
               probability space must reproduce the original metrics (checks the reconstruction).
               Needs --grid NAME=G for each run; runs without a grid are skipped.
 5. pairs    : per-image Sm correlation between runs, and two ensembles of every pair:
               mean map (a real, deployable ensemble) and per-image best (oracle upper bound).
               -> High correlation = both models fail on the same images = shared bottleneck.

Metrics: PySODMetrics (same library and protocol as tools/eval.py: GT > 128, per-image min-max of the
prediction). Usage:
  python tools/diagnose_maps.py --gt-root <dir with <SET>/GT/*.png> --runs R0=<run dir> R5=<run dir> ...
        --out diagnostics.json
"""

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import py_sod_metrics as M

SETS = ("CAMO", "CHAMELEON", "COD10K", "NC4K")
SIZE_BINS = [0.0, 0.01, 0.05, 0.15, 0.35, 1.01]


def metrics(pred_u8, gt_u8):
    """Sm, wFm, MAE of one image, exactly as PySODMetrics computes them."""
    sm, wf, mae = M.Smeasure(), M.WeightedFmeasure(), M.MAE()
    sm.step(pred_u8, gt_u8)
    wf.step(pred_u8, gt_u8)
    mae.step(pred_u8, gt_u8)
    return float(sm.sms[0]), float(wf.weighted_fms[0]), float(mae.maes[0])


def boundary_band(g):
    """Pixels within r of the GT contour (r = max(2, 1% of the diagonal))."""
    h, w = g.shape
    r = max(2, int(round(0.01 * np.hypot(h, w))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    gb = g.astype(np.uint8)
    return (cv2.dilate(gb, k) - cv2.erode(gb, k)) > 0


def resample(pm_u8, grid):
    """(control map, logit-upsampled map), both uint8 at the map's size. See docstring, item 6."""
    h, w = pm_u8.shape
    p = np.clip(pm_u8.astype(np.float32) / 255.0, 0.5 / 255, 254.5 / 255)
    ys = (np.arange(grid, dtype=np.float32) + 0.5) * h / grid - 0.5
    xs = (np.arange(grid, dtype=np.float32) + 0.5) * w / grid - 0.5
    mx, my = np.meshgrid(xs, ys)
    src = cv2.remap(p, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ctrl = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
    z = np.log(src / (1 - src))
    up = 1 / (1 + np.exp(-cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)))
    to_u8 = lambda a: (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    return to_u8(ctrl), to_u8(up)


def one_image(args):
    set_name, name, gt_path, map_paths, grids = args
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    g = gt > 128
    band = boundary_band(g)
    rec = dict(set=set_name, name=name, area=float(g.mean()), runs={})
    probs = {}
    for run, mp in map_paths.items():
        pm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if pm.shape != gt.shape:
            raise ValueError(f"{mp}: map {pm.shape} vs GT {gt.shape}")
        p = pm.astype(np.float32) / 255.0
        probs[run] = p
        b = p >= 0.5
        inter, union = np.logical_and(b, g).sum(), np.logical_or(b, g).sum()
        iou = float(inter / union) if union > 0 else 1.0
        err = np.abs(p - g.astype(np.float32))
        r = dict(iou=iou, soft=float(((p > 0.1) & (p < 0.9)).mean()))
        r["sm"], r["wfm"], r["mae"] = metrics(pm, gt)
        r["err_band"] = float(err[band].sum())
        r["err_obj"] = float(err[g & ~band].sum())
        r["err_bg"] = float(err[~g & ~band].sum())
        r["n_px"] = int(g.size)
        gu8 = g.astype(np.uint8) * 255
        r["bin"] = metrics(b.astype(np.uint8) * 255, gt)
        o = pm.copy(); o[band] = gu8[band]
        r["band"] = metrics(o, gt)
        o = pm.copy(); o[~band] = gu8[~band]
        r["outside"] = metrics(o, gt)
        if run in grids:
            ctrl, up = resample(pm, grids[run])
            r["ctrl"] = metrics(ctrl, gt)
            r["logit_up"] = metrics(up, gt)
            r["logit_up_soft"] = float(((up > 25) & (up < 230)).mean())
        rec["runs"][run] = r
    pairs = {}
    for a, c in itertools.combinations(sorted(probs), 2):
        mean = ((probs[a] + probs[c]) / 2 * 255).round().astype(np.uint8)
        pairs[f"{a}+{c}"] = metrics(mean, gt)
    rec["pairs_mean"] = pairs
    return rec


def summarise(recs, runs):
    out = {}
    for s in SETS + ("ALL",):
        rs = [r for r in recs if s == "ALL" or r["set"] == s]
        if not rs:
            continue
        d = dict(n=len(rs))
        for run in runs:
            v = [r["runs"][run] for r in rs]
            arr = lambda k: np.array([x[k] for x in v])
            sm, wfm, mae, iou = arr("sm"), arr("wfm"), arr("mae"), arr("iou")
            fail = iou < 0.5
            eb, eo, eg = arr("err_band").sum(), arr("err_obj").sum(), arr("err_bg").sum()
            et = eb + eo + eg
            o = lambda key, i: float(np.mean([x[key][i] for x in v]))
            dr = dict(
                sm=float(sm.mean()), wfm=float(wfm.mean()), mae=float(mae.mean()),
                soft_px=float(arr("soft").mean()),
                fail_share=float(fail.mean()),
                fail_share_of_sm_deficit=float((1 - sm)[fail].sum() / (1 - sm).sum()),
                fail_share_of_abs_error=float(mae[fail].sum() / mae.sum()),
                sm_without_failures=float(sm[~fail].mean()),
                err_share=dict(band=float(eb / et), object=float(eo / et), background=float(eg / et)),
                oracle_binarise=dict(sm=o("bin", 0), wfm=o("bin", 1), mae=o("bin", 2)),
                oracle_band=dict(sm=o("band", 0), wfm=o("band", 1), mae=o("band", 2)),
                oracle_outside=dict(sm=o("outside", 0), wfm=o("outside", 1), mae=o("outside", 2)),
                size_bins={},
            )
            if "logit_up" in v[0]:
                dr["upsample_sim"] = dict(control=dict(sm=o("ctrl", 0), wfm=o("ctrl", 1), mae=o("ctrl", 2)),
                                          logit_up=dict(sm=o("logit_up", 0), wfm=o("logit_up", 1), mae=o("logit_up", 2)),
                                          logit_up_soft_px=float(arr("logit_up_soft").mean()))
            area = np.array([r["area"] for r in rs])
            for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
                m = (area >= lo) & (area < hi)
                dr["size_bins"][f"{lo:.2f}-{min(hi,1):.2f}"] = dict(n=int(m.sum()), sm=float(sm[m].mean()) if m.any() else None,
                                                               fail=float(fail[m].mean()) if m.any() else None)
            d[run] = dr
        pr = {}
        for a, c in itertools.combinations(sorted(runs), 2):
            sa = np.array([r["runs"][a]["sm"] for r in rs]); sc = np.array([r["runs"][c]["sm"] for r in rs])
            fa = np.array([r["runs"][a]["iou"] < 0.5 for r in rs]); fc = np.array([r["runs"][c]["iou"] < 0.5 for r in rs])
            k = f"{a}+{c}"
            mm = np.array([r["pairs_mean"][k] for r in rs])
            pr[k] = dict(
                sm_corr=float(np.corrcoef(sa, sc)[0, 1]),
                fail_both=int((fa & fc).sum()), fail_only_first=int((fa & ~fc).sum()), fail_only_second=int((~fa & fc).sum()),
                mean_ensemble=dict(sm=float(mm[:, 0].mean()), wfm=float(mm[:, 1].mean()), mae=float(mm[:, 2].mean())),
                best_of_two_sm=float(np.maximum(sa, sc).mean()),
            )
        d["pairs"] = pr
        out[s] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir (needs run_dir/maps_single)")
    ap.add_argument("--grid", nargs="*", default=[], help="NAME=G output grid of each run (R5=112 R0=336)")
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="first N images per set (0 = all; for testing)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = dict(x.split("=", 1) for x in a.runs)
    grids = {k: int(v) for k, v in (x.split("=", 1) for x in a.grid)}
    jobs = []
    for s in a.sets:
        gdir = os.path.join(a.gt_root, s, "GT")
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(gdir) if f.endswith(".png") and not f.startswith("."))
        if a.limit:
            names = names[: a.limit]
        for n in names:
            mp = {r: os.path.join(d, "maps_single", s, n + ".png") for r, d in runs.items()}
            missing = [p for p in mp.values() if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(missing[0])
            jobs.append((s, n, os.path.join(gdir, n + ".png"), mp, grids))
    with Pool(a.workers) as pool:
        recs = pool.map(one_image, jobs, chunksize=16)
    res = dict(runs=runs, n_images=len(recs), summary=summarise(recs, list(runs)))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.splitext(a.out)[0] + "_per_image.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print("wrote", a.out, len(recs), "images")


if __name__ == "__main__":
    main()
