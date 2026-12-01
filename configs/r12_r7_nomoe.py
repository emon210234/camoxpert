"""R12 - R7 with a single conv expert instead of the 2-expert routed mixture (as R1b); aux=0 because there is no router.
Leave-one-out ablation of R7 (the declared method entry, CHANGES.md 13/15). Everything else = R7.
Declared 2026-11-29 BEFORE training; reported whatever the result.
"""
from _base import base_config, merge

CFG = merge(
    base_config(),
    dict(
        run_name="R12_r7_nomoe",
        model=dict(use_moe=False),
        loss=dict(bce=1.0, iou=0.5, ssim=0.3, edge=0.2, ual=1.0, aux=0.0),
    ),
)
