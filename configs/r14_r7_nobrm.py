"""R14 - R7 without the Boundary Refinement Module; edge=0 because the edge head lives in the BRM.
Leave-one-out ablation of R7 (the declared method entry, CHANGES.md 13/15). Everything else = R7.
Declared 2026-11-29 BEFORE training; reported whatever the result.
"""
from _base import base_config, merge

CFG = merge(
    base_config(),
    dict(
        run_name="R14_r7_nobrm",
        model=dict(brm=False),
        loss=dict(bce=1.0, iou=0.5, ssim=0.3, edge=0.0, ual=1.0, aux=0.1),
    ),
)
