"""R9 - CamoXpert (R5 network, unchanged) trained with R8's pixel loss: BCE 1.0 + UAL 1.0 (same cosine
ramp) + edge 0.2. IoU and SSIM are switched OFF. The MoE load-balancing term stays at 0.1 (it acts on
the router weights, not on pixels).

Question: are CamoXpert's soft maps (R5, R7) caused by the decoder or by the IoU/SSIM terms?
    R9 vs R7 : differs ONLY in iou 0.5 -> 0 and ssim 0.3 -> 0         (effect of IoU + SSIM)
    R9 vs R8 : same pixel loss; CamoXpert decoder vs ZoomNeXt + ASW/BRM (effect of the decoder)
    R9 vs R0 : the method question (CamoXpert network + simple loss vs ZoomNeXt-B5)
Declared 2026-11-29 BEFORE training (CHANGES.md 11), after R0/R5/R7/R8 test results were seen; its
result is reported whatever it is, together with R5, R7 and R8. Pre-declared rule: R9 counts as a win
only if Sm >= R0 AND wFm and MAE within 0.003 of R0 (or better) on at least 3 of the 4 test sets,
and the win must survive seeds 1 and 2.
"""
from _base import base_config, merge

CFG = merge(
    base_config(),
    dict(
        run_name="R9_camoxpert_r8loss",
        loss=dict(bce=1.0, iou=0.0, ssim=0.0, edge=0.2, ual=1.0, aux=0.1),
    ),
)
