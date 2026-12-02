"""R10 - ZoomNeXt-B5 (R0 network, unchanged) trained with R0's loss PLUS CamoXpert's IoU 0.5 + SSIM 0.3 terms.
Edge and MoE aux terms are NOT added: ZoomNeXt has no edge head and no router.

Question: does the training objective that lifts CamoXpert (R7) also lift ZoomNeXt?
    R10 vs R0 : differs ONLY in iou 0 -> 0.5 and ssim 0 -> 0.3       (effect of IoU + SSIM on ZoomNeXt)
    R7 vs R10 : CamoXpert network (+ edge, aux) vs ZoomNeXt, both with IoU + SSIM
Declared 2026-12-02 BEFORE training (CHANGES.md 17, _workspace/DESIGN_ADDENDUM_B.md), after Gate A results were
seen. Reported whatever it shows. Outcome table in CHANGES.md 17; computed by tools/seed_analysis.py.
"""
from _base import base_config, merge

CFG = merge(base_config(), dict(run_name="R10_zoomnext_iou_ssim"))
CFG["model"] = dict(name="zoomnext_b5", scales=[1.0, 0.75, 0.5], use_checkpoint=False)
CFG["loss"] = dict(bce=1.0, iou=0.5, ssim=0.3, edge=0.0, ual=1.0, aux=0.0)
