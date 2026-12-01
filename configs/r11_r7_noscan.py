"""R11 - R7 without the GRU scans in the fusion (fusion = 1x1 conv over concat[l, m, s], as R1a).
Leave-one-out ablation of R7 (the declared method entry, CHANGES.md 13/15). Everything else = R7.
Declared 2026-11-29 BEFORE training; reported whatever the result.
"""
from _base import base_config, merge

CFG = merge(
    base_config(),
    dict(
        run_name="R11_r7_noscan",
        model=dict(use_scan=False),
        loss=dict(bce=1.0, iou=0.5, ssim=0.3, edge=0.2, ual=1.0, aux=0.1),
    ),
)
