# Third-party code in this repository

| File(s) here | Origin | Licence (as found) |
|---|---|---|
| `src/camoxpert/models/backbone/pvt_v2_eff.py` | ZoomNeXt, `methods/backbone/pvt_v2_eff.py` (commit `614af43`), itself adapted from PVTv2 | PVTv2: Apache-2.0 ([whai362/PVT](https://github.com/whai362/PVT), LICENSE checked at `57e2dfa`; copy in `LICENSES/PVTv2-Apache-2.0.txt`). ZoomNeXt: MIT |
| `src/camoxpert/models/ops.py` | ZoomNeXt `methods/zoomnext/ops.py`, verbatim | MIT (ZoomNeXt) |
| `src/camoxpert/models/zoomnext_layers.py` | ZoomNeXt `methods/zoomnext/layers.py`, verbatim | MIT (ZoomNeXt) |
| `src/camoxpert/models/zoomnext.py` (`_UpstreamPvtV2ZoomNeXt`) | ZoomNeXt `methods/zoomnext/zoomnext.py`, class `PvtV2B2_ZoomNeXt` | MIT (ZoomNeXt) |
| UAL term in `src/camoxpert/losses.py` | ZoomNeXt `_ZoomNeXt_Base.forward` / `get_coef` | MIT (ZoomNeXt) |
| Metrics (dependency, not copied) | [PySODMetrics](https://github.com/lartpang/PySODMetrics) | MIT (package metadata) |

CamoXpert's own decoder (`camoxpert_layers.py`, `camoxpert.py`) was written on top of the
ZoomNeXt code base: it keeps ZoomNeXt's overall layout (shared encoder on a three-scale input
pyramid, top-down decoder over stages 5 to 2) and the PVT/ops files, and replaces the decoder
blocks.

**Original work**

- ZoomNeXt: Y. Pang, X. Zhao, T.-Z. Xiang, L. Zhang, H. Lu, "ZoomNeXt: A Unified Collaborative
  Pyramid Network for Camouflaged Object Detection", IEEE TPAMI, 2024,
  doi:10.1109/TPAMI.2024.3417329. Code: https://github.com/lartpang/ZoomNeXt
- PVTv2: W. Wang et al., "PVT v2: Improved Baselines with Pyramid Vision Transformer",
  Computational Visual Media, 2022. Code: https://github.com/whai362/PVT

**ZoomNeXt licence.** The ZoomNeXt repository had no LICENSE file at commit `614af43` (checked
2026-11-26). We asked the authors for permission on 2026-12-02. Y. Pang replied the same day that he
had added an MIT License to the repository, that we may use, modify and redistribute the code under
its terms, and that the original copyright and licence notices must be kept. The licence text,
fetched unchanged from `lartpang/ZoomNeXt` (branch `main`) on 2026-12-08, is in
`LICENSES/ZoomNeXt-MIT.txt` ("Copyright (c) 2022 Pang"). It applies to every file marked
"MIT (ZoomNeXt)" above. Keep this notice, the licence files and the per-file headers in every copy.

**PVTv2 licence.** Apache-2.0; the full text is in `LICENSES/PVTv2-Apache-2.0.txt`. Our changes to
`pvt_v2_eff.py` are listed below and marked in the file, as section 4(b) of that licence requires.

**Modifications to third-party files**

- `pvt_v2_eff.py`: two blocks marked `[CamoXpert patch]`: (1) the GPU query in `Attention.__init__`
  only runs when CUDA is available, so the model can be built on a CPU; (2) the deprecated
  `torch.backends.cuda.sdp_kernel(...)` is replaced by `torch.nn.attention.sdpa_kernel(...)` with
  the same list of attention kernels. Neither changes the computed values on a GPU.
- Everything else listed above is unchanged apart from added provenance comments.
