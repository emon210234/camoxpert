# CHANGES — P2 code rework (2026-11-26)

This file explains every change from the pre-P2 code (archived unchanged in
`../_archive/camoxpert_pre_P2/`) to this version, so that you can defend each one to a reviewer.
Read it next to the code: every module's docstring states its maths.

## 0. The one-paragraph summary

The network is unchanged. The new `CamoXpert` class, with switches, reproduces the legacy
`CamoXpertV11`, `CamoXpertV12_Base` and `CamoXpertV12_Progressive` **bit for bit** (same weights,
same input → difference 0.0 in logits and in the training loss; `tools/verify/against_legacy.py`).
What changed is everything around the network: the data protocol, input normalisation,
learning-rate schedule, mixed precision, checkpointing, logging, evaluation and reporting. The
"ZoomNeXt" class in the old repo was not ZoomNeXt; the real upstream network is now ported and
verified bit for bit against the upstream repo (`tools/verify/zoomnext_port.py`).

## 1. How the equivalence was verified

`tools/verify/against_legacy.py` builds each legacy class with random weights, copies the weights
into the new class, feeds both the same 224×224 input (CPU, float32) and compares:

| Legacy class → new config | params legacy | params new | max \|Δ logits\| | loss legacy = new |
|---|---|---|---|---|
| CamoXpertV11 → CamoXpert(asw=False, brm=False) | 82,648,775 | 82,636,103 | 0.0 | 0.893838 = 0.893838 |
| CamoXpertV12_Base → CamoXpert(asw, brm) | 82,827,073 | 82,814,401 | 0.0 | 1.675030 = 1.675030 |
| CamoXpertV12_Progressive → CamoXpert(…, progressive_iters=2) | 83,050,307 | 83,037,058 | 0.0 | 3.119442 = 3.119442 |

(Loss values are for random weights and a random mask: they only show the two codes agree.)
The parameter difference is exactly the dead weights removed (C15). The same check for ZoomNeXt:
84,773,821 parameters in both, Δ logits 0.0, loss identical at training progress 0, 0.3, 0.7, 1.0.
Both scripts were run with PyTorch 2.15 and with 2.7.1 (the version pinned for the VM).

Two more checks: `tests/test_units.py` (29 CPU tests: losses, LR schedule, configs, every model
forwards and backwards, metrics on a perfect prediction) and `tests/e2e_smoke.py` (fake data:
train → same seed gives an identical loss curve → resume → eval single/TTA → profile → table).

## 2. Findings in the legacy code (C1–C8 from PLAN.md, C9–C18 new)

**C1 Training data.** Legacy trained on COD10K-v3 `Train/Image` (6,000 images incl.
non-camouflaged ones with empty masks) + CAMO. Now: the standard 3,040 + 1,000 = 4,040 set;
`train.py` refuses to start with a different count.

**C2 Metrics.** `test_v12.py` computed only S-measure and MAE. Now `eval.py` stores S_α,
F_β^w, MAE, and the mean / max / adaptive variants of E_φ and F_β, so the paper can name the
variant it reports (M3).

**C3 Test-time augmentation.** Legacy evaluation averaged 6 passes (3 scales × flip). Now
single-pass is the default; `--tta` reproduces the legacy TTA and writes a separate file.

**C4 Per-image min-max (correction of the Round-0 review).** PySODMetrics already min-max
normalises every prediction and binarises the GT at 128 before computing anything, like the MATLAB
toolbox used by SINet-V2 and most COD papers. The extra normalisation in `test_v12.py` was
therefore redundant and harmless. Not a protocol problem.

**C5 Training bookkeeping.** Legacy: no seed, weights saved every epoch, no log file, no
optimizer/scheduler state. Now: seeded (Python, NumPy, PyTorch, DataLoader shuffle, per-worker
seeds), `last.pth` with the full state for `--resume`, `model_final.pth` for evaluation,
`train_log.jsonl`, `config.json`, `run_meta.json` (git commit, versions, GPU, data fingerprint).

**C6 Ablation switches.** Now `asw`, `brm`, `progressive_iters`, `use_scan`, `use_moe` and
the loss weights are config values, so every ablation is a config file, never a code edit.

**C7 Dead code.** CamoXpertV2–V10 placeholders, moe_v3/v4/v5, apply_fixes.py, duplicate utils,
video scripts, LaTeX build files: all archived, none needed for the paper.

**C8 The legacy `PvtV2B5_ZoomNeXt` was not ZoomNeXt.** Its `body()` was `pass` (it returned
`None`, so it could not even be trained), and its `MHSIU`, `RGPU`, `SimpleASPP` were simplified
blocks that only share names with ZoomNeXt's. The real network is now in
`models/zoomnext.py`, copied from upstream and verified (section 1).

**C9 The committed v12 config cannot be parsed.** `configs/camoxpert_v12.py` (commit 83cabb8)
contains `datasets[` instead of `datasets=[` → `SyntaxError: positional argument follows keyword
argument`. Whatever produced the old v12 numbers was not this file as committed. One more reason
the old numbers are void.

**C10 Double input normalisation.** The legacy loader applied `A.Normalize()` (ImageNet mean/std)
and the model applied `PixelNormalizer` (the same mean/std) again:
x' = ((x − μ)/σ − μ)/σ. With μ, σ of the red channel (0.485, 0.229), a pixel in [0, 1] became a
value in [−11.4, 7.7] instead of [−2.12, 2.25] (all channels: about [−11.4, 9.9]). The pretrained
PVTv2 was trained on the once-normalised range, so its first layers received inputs about 4–5×
too large. Training still works (the network adapts), but it wastes the pretraining. Now the
loader returns [0, 1] and only the model normalises. (This changes training, so it is one of the
reasons all runs are new.)

**C11 Learning-rate schedule.** Two bugs in `utils/scheduler.py`: (a) the cosine phase decayed
to `gamma` (default 0.1), ignoring the config's `min_coef=0.01`, so the lr ended at 10 %, not
1 %; (b) the scheduler was called *after* `optimizer.step()`, so iteration 0 used the full lr
instead of the warm-up start and every later iteration used the previous iteration's value. Now
`engine.lr_factor` (formula in its docstring) is applied before every step and ends at
`sched.min_factor` (0.01).

**C12 "AMP" was never on.** `use_amp=True` created a GradScaler but nothing ever entered
`autocast`, so legacy training ran in float32. Now `train.amp="bf16"` really uses bf16 autocast
(RTX 4090 supports it; no loss scaling needed). Losses are always computed in float32 outside
autocast, and the GRU scan runs in float32 inside autocast (rounding would accumulate along
the 42-step recurrence). `train.amp="none"` gives plain float32 if you prefer.

**C13 Train/test resize mismatch.** The legacy training built the input pyramid with
`align_corners=True`, the test script with `align_corners=False`. Now one function
(`models.camoxpert.make_pyramid`, `align_corners=False`) does both.

**C14 Missing masks became empty masks.** The legacy loader silently used an all-zero mask when
a GT file was missing. Now `data.list_pairs` raises an error naming the files.

**C15 Dead parameters.** Legacy `SimpleASPP` built `conv1x1_2` but never used it
(3 × 4,224 = 12,672 parameters), and progressive mode built an unused `proj` head (577). They
inflated the parameter count; now removed.

**C16 The upstream PVT file cannot be built without a GPU.** It calls
`torch.cuda.get_device_properties` in `Attention.__init__`, and uses the deprecated
`torch.backends.cuda.sdp_kernel`. Two marked patches fix this without changing GPU results
(THIRD_PARTY_NOTICES.md).

**C17 Edge loss under autocast.** The edge loss is a BCE on probabilities
(`F.binary_cross_entropy`), which PyTorch refuses inside autocast. It worked in legacy only
because autocast was never on (C12). Now it runs in float32 outside autocast, with the legacy
order of operations kept: sigmoid at the edge-head resolution → bilinear upsampling → BCE
(upsampling logits first would give a different number, because sigmoid is nonlinear).

**C18 ZoomNeXt has no licence file.** See THIRD_PARTY_NOTICES.md: ask the authors before the
repo is made public; credit them in the paper (F5).

## 3. Names: old → new

| Legacy | New | Why |
|---|---|---|
| `CamoXpertV11` | `CamoXpert(asw=False, brm=False)` = **CamoXpert-Base** | version numbers are lab history (m3) |
| `CamoXpertV12` / `_Base` | `CamoXpert()` = **CamoXpert** | |
| `CamoXpertV12_Progressive` | `CamoXpert(progressive_iters=2)` = **CamoXpert-PR** | |
| `MambaMoE` | `ScanMoEFusion` | no Mamba/SSM inside (F2) |
| `CrossScaleSelectiveScan` | `RecurrentScanFusion` | it is two GRUCells, not a selective scan |
| `SimpleASPP` (CamoXpert's) | `DilatedContextBlock` | differs from ZoomNeXt's SimpleASPP (no global branch) |
| `RGPU` (CamoXpert's) | `LowLevelGuidance` | unrelated to ZoomNeXt's RGPU |
| `SpectralRouter`, `ConvExpert`, `AdaptiveScaleWeighting`, `BoundaryRefinementModule`, `ProgressiveRefinement` | same names | |

Attribute names inside the model (`siu_5`, `hmu_4`, `rgpu`, …) are kept, which is what lets the
legacy weights load directly into the new classes.

What the code really does, for the methodology section (all from the docstrings):
- **Fusion** (`ScanMoEFusion`): l and s resized to m; 1×1 conv over the concatenation; one GRU scan
  down every column and one along every row (2 directions only, F3); sum, sigmoid gate, 1×1 conv,
  residual; then a soft mixture of 2 conv experts weighted by an *image-level* router fed with
  global-average-pooled features and pooled |Laplacian| responses; load-balancing loss
  0.1 × 10 × mean_e(d_e − 1/2)².
- **ASW**: per-image softmax weight per scale from pooled features (a scalar per scale).
- **BRM**: edge head → sigmoid → concatenated back → 3 convs; edge supervised with Sobel edges of
  the GT (threshold 0.1), not with the dataset's Edge folders.
- **PR**: 2 heads in sequence, each re-reads the same decoder features plus the detached previous
  prediction; loss weights 1.0 and 1.2.
- **Output** at stride 4 (112×112 for a 448 input), upsampled bilinearly for loss and evaluation.

## 4. The protocol now fixed for every run (`configs/_base.py`)

| Item | Value | Legacy |
|---|---|---|
| Train set | TrainDataset, 4,040 pairs (3,040 COD10K + 1,000 CAMO) | COD10K-v3 Train/Image (6,000, incl. non-camouflaged) + CAMO-V.1.0 Train (count not recorded) |
| Test sets | CAMO 250, CHAMELEON 76, COD10K 2,026, NC4K 4,121 | same names, other copies |
| Input | 448 (pyramid 448/336/224); masks supervised at 448 | same |
| Augmentation | resize, h-flip, v-flip, rotate ±15°, ColorJitter p=0.3 | same |
| Normalisation | once, in the model | twice (C10) |
| Optimiser | AdamW, lr 5e-5 decoder / 5e-6 backbone, wd 1e-4 | same |
| Schedule | 1,000-iter linear warm-up from 1 %, cosine to 1 % | cosine to 10 %, off by one (C11) |
| Batch / epochs | 8 / 120 (epochs PROVISIONAL until the P3 timing run) | 8 / 120 |
| Precision | bf16 autocast (scan + losses in fp32) | fp32 (C12) |
| Seed | 0 (R5b: 1, 2) | none |
| Model selection | none: last epoch only, no test data during training | unknown |
| Evaluation | single pass, sigmoid, bilinear to GT size, PySODMetrics | 6-pass TTA, S/MAE only |

`tests/test_units.py::test_protocol_identical_across_runs` fails if any config changes
anything other than the model, the loss, or R0's input size.

## 5. Decisions taken in P2 that you should confirm (all are one config line)

1. **bf16 vs float32.** bf16 autocast is usually faster on an RTX 4090 and usually changes
   results only at noise level, but neither is measured yet for this model. The P3 timing run
   measures both (`--set train.amp=none` for float32); then one setting is fixed in `_base.py`
   before the first paper run and kept for all runs.
2. **ZoomNeXt (R0) input size — decided 2026-11-27: same pyramid as CamoXpert (448/336/224).**
   Then data, recipe and input are identical and only the decoder and loss differ, so R0
   isolates the decoder. ZoomNeXt's native 576/384/192 setting is covered by citing its published
   numbers; it can be run as an extra (command in the r0 config docstring).
3. **Cosine floor** 1 % (`sched.min_factor=0.01`), as the legacy config intended.
4. **Ablations R1a (no GRU scans) and R1b (single expert, no router) — decided 2026-11-27: run
   both.** They test whether the scan and the mixture of experts contribute anything.
5. **GT for metrics**: raw GT into PySODMetrics (binarised at 128 inside). ZoomNeXt's own
   evaluator first set every GT pixel > 0 to 255; the two differ only on GT pixels with gray
   values 1–128 (`tools/check_data.py` counts masks that have such values).

## 6. File map

| New | Replaces |
|---|---|
| `src/camoxpert/models/camoxpert.py`, `camoxpert_layers.py` | `methods/zoomnext/zoomnext.py` (V11 part), `camoxpert_v12.py`, `improved_modules.py`, `layers.py` |
| `src/camoxpert/models/zoomnext.py`, `zoomnext_layers.py` | the broken `PvtV2*_ZoomNeXt` classes |
| `src/camoxpert/models/backbone/pvt_v2_eff.py`, `ops.py` | same files (upstream) |
| `src/camoxpert/losses.py` | `CamouflageDetectionLoss` + losses inside `forward()` |
| `src/camoxpert/data.py` | `KaggleCODDataset` in `main_for_image.py` |
| `src/camoxpert/metrics.py`, `tools/eval.py` | `test_v11.py`, `test_v12.py` |
| `src/camoxpert/engine.py`, `config.py`, `tools/train.py` | `main_for_image.py`, `utils/*`, mmengine configs |
| `tools/profile_model.py` | none (M2) |
| `tools/check_data.py`, `tools/make_tables.py` | none |
| `configs/r*.py` | `configs/camoxpert_v*.py`, `rtx4090_train.py`, `icod_*.py`, `vcod_*.py` |

## 7. Reading order (to learn the code)

1. `models/camoxpert.py` — the forward pass, top to bottom.
2. `models/camoxpert_layers.py` — each block, with its equations.
3. `losses.py` — what is minimised.
4. `engine.py` — `lr_factor` and the optimizer groups.
5. `tools/train.py` — the loop: set lr → forward (autocast) → loss (fp32) → backward → step.
6. `metrics.py`, `tools/eval.py` — how a number in the paper is produced.

## 8. P3 addendum (2026-11-27): first timing run crashed on the lab VM

`tools/train.py` died on the first forward pass with `RuntimeError: CUDA error: unknown error`
(inside a PVTv2 depthwise conv). The legacy code did train on this VM, and differs in three
GPU-side settings: float32 (no autocast), cuDNN benchmark off, no pinned memory.
- New config keys `train.cudnn_benchmark` and `train.pin_memory` (defaults True = unchanged
  behaviour), so each setting can be switched off without a code edit.
- New `tools/diag_gpu.py`: tests each setting in a separate process and reports which crashes.
The fix chosen from its output is recorded here before any paper run.

Result (2026-11-27, lab VM, driver 610.88, torch 2.7.1+cu126):
- `diag_gpu.py`: all 11 cases passed, including 3 bf16 and 3 fp32 training steps with
  cudnn.benchmark on (random weights and random data, no DataLoader).
- Real R5 timing run (bf16, benchmark ON, pin_memory ON): crashed again in the first forward pass,
  same error, same PVTv2 dwconv. That makes 2 crashes out of 2 real runs with benchmark on.
- Same run with `--set train.cudnn_benchmark=False` (bf16, pin_memory ON): 300 iterations
  without error, 0.562 s/it, peak 11.6 GB (C:/runs/timing_R5_bf16_nobench/timing.json).
- The Windows System log has no nvlddmkm or Display events for the day, so a TDR driver reset
  is NOT confirmed. Why benchmark mode crashes only in real training is still unknown.
Decision: `train.cudnn_benchmark=False` in configs/_base.py for every run. This is the legacy
setting and does not change the maths of training: cuDNN only chooses its conv algorithm by a
fixed rule instead of timing them. pin_memory stays on (it worked).

Bug found by the fp32 timing run (2026-11-27): `--set train.amp=none` crashed with `KeyError: None`.
The override parser turns the text "none" into Python `None`, but `autocast_ctx` in tools/train.py
only tested for the string "none". The CPU smoke test never reached that line (on CPU autocast is
skipped first), so the tests did not catch it. Fix: `autocast_ctx` accepts both `None` and "none",
and rejects any other unknown value with a clear message. No effect on bf16 runs.

Training protocol frozen (2026-11-27), from the P3 timing runs (300 iterations, first 50 not timed,
batch 8, benchmark off; files C:/runs/timing_*/timing.json on the VM):
- Precision: `train.amp="none"` (float32). R5: fp32 0.507 s/it vs bf16 0.562 s/it in training;
  batch-1 forward 131.8 ms fp32 vs 165.0 ms bf16 (tools/profile_model.py). Peak 18.1 GB fits 24 GB.
  The code sets no TF32 flag, so PyTorch defaults apply: cuDNN convolutions may use TF32,
  matmuls use full float32. The paper must state precision this way.
- Epochs: 120 (legacy), the same for every run, last checkpoint, chosen before any test result.
- num_workers: 2. With 4 workers, free RAM on the 8 GB VM fell from 4.88 GB to 0.70 GB at the
  first iteration; the run was stopped by hand (C:/runs/timing_R5_fp32_w4, not used).
- With 2 workers GPU-Util averaged 69% (R5 fp32), so data loading partly limits speed. Accepted.


## 9. After R5 and R0 (2026-11-28): R7 = CamoXpert + UAL
Same protocol, single pass, R5 minus R0 (4 decimals from eval output):
| set | Sm | wFm | MAE (lower better) | meanEm | maxEm | adpEm |
|---|---|---|---|---|---|---|
| CAMO | +0.0035 | -0.0109 | +0.0031 | -0.0027 | +0.0013 | -0.0063 |
| CHAMELEON | +0.0046 | -0.0106 | +0.0033 | -0.0013 | +0.0051 | -0.0078 |
| COD10K | +0.0039 | -0.0137 | +0.0022 | -0.0029 | +0.0044 | -0.0071 |
| NC4K | +0.0035 | -0.0103 | +0.0026 | -0.0047 | +0.0004 | -0.0065 |
Pattern on all 4 sets: CamoXpert wins the structure metric (Sm) and the best-threshold metric (maxEm);
ZoomNeXt wins every metric that uses the raw grey values (wFm, MAE) or a fixed adaptive threshold (adpEm).
Map check (saved uint8 maps, share of pixels with value 26..229, i.e. probability 0.1..0.9):
CAMO R5 4.80% vs R0 2.05%; CHAMELEON 4.00% vs 1.55%; COD10K (first 810 of 2026 maps) 3.12% vs 1.41%.
So CamoXpert's maps are less confident. ZoomNeXt's UAL term, c(t) * mean(1 - |2p-1|^2), is largest at
p = 0.5 and zero at p = 0 or 1, so it pushes pixels toward a confident answer; R5 had ual = 0.
R7 adds it with R0's weight (1.0) and ramp; no value was tuned. Disclosure for the paper: this change was
motivated by test-set results, it is one declared variant, and R5, R0 and R7 are all reported.

## 10. R8 = ZoomNeXt-B5 + ASW + BRM (2026-11-28, declared before training)
Question: do CamoXpert's two own modules improve a strong baseline? (R8 vs R0, same protocol.)
Code: `models/zoomnext.py` class `ZoomNeXtB5Plus` (registry name `zoomnext_b5_plus`), config
`configs/r8_zoomnext_asw_brm.py`. Forward pass, per decoder stage k = 5, 4, 3, 2 (deep to shallow):
    l, m, s = tra_k(features of each scale)            # 64 channels each (ZoomNeXt, unchanged)
    [ASW]   l, m, s = w_l*l, w_m*m, w_s*s             # w = softmax(MLP(GAP(l), GAP(m), GAP(s)))
    x = RGPU_k( MHSIU_k(l, m, s) + upsample(x) )       # ZoomNeXt's fusion + refinement, unchanged
then [BRM] x, edge = BRM(x); logits = predictor(tra_1(x)).
Placement choices (state them in the paper):
* ASW before every multi-scale fusion. ZoomNeXt fuses at 4 stages (CamoXpert at 3), so 4 ASW blocks.
* BRM at the same place in the decoder as in CamoXpert (just before the prediction head). ZoomNeXt
  fuses at the medium scale's resolution, so BRM runs at 84 x 84 for S = 448 (CamoXpert: 112 x 112).
  ZoomNeXt's logits are at 0.75 S (336 x 336), same as R0; loss and evaluation resize them.
* Loss = R0's (BCE 1.0 + UAL 1.0) + edge 0.2 (R5's weight; BRM's edge head needs supervision).
  No IoU/SSIM, so R8 - R0 measures the modules (+ their edge supervision), nothing else.
* Nothing tuned. Params: R0 84,773,821, R8 84,966,650 (+192,829).
Checks (CPU, PyTorch 2.15): 35 unit tests pass, incl. `test_zoomnext_plus_without_modules_equals_zoomnext`
(asw=False, brm=False gives bit-identical logits to ZoomNeXtB5 for the same seed) and output shapes.
Not yet measured: GPU memory and speed on the VM (R0 peaked at 19.5 GB; the extra modules are small,
but watch the first log lines).

## 11. R9 = CamoXpert network + R8's pixel loss (2026-11-29, declared before training)
Config `configs/r9_camoxpert_r8loss.py`. Network = R5 exactly. Loss: bce 1.0, ual 1.0 (cosine ramp),
edge 0.2, aux 0.1, iou 0, ssim 0.
Why: R5/R7 maps are ~2x "softer" than R0/R8 (share of pixels with p in 0.1-0.9). R7 showed UAL alone
removes only part of it. The two remaining suspects are the decoder and the IoU+SSIM terms.
* R9 - R7 isolates IoU + SSIM (only those two weights differ).
* R9 - R8 isolates the decoder (same pixel loss; R8 has no MoE, so its aux term is irrelevant).
Why IoU/SSIM can soften maps (hypothesis, to be tested): soft IoU = sum(p g) / (sum p + sum g - sum(p g))
is a ratio over the whole image, so its gradient on one pixel is small once the region is mostly right,
and it does not care whether a pixel is 0.6 or 0.99 as much as BCE does near the boundary; SSIM compares
local means/variances, which a blurred map can match well. Neither term pushes p toward 0 or 1.
Aux kept at 0.1: it is the MoE load-balancing term, 10 * mean_e (d_e - 1/E)^2 on batch-mean router
weights; it never sees pixels, so it cannot change map softness. Removing it would add a confound.
Pre-declared decision rule: see the config docstring.

## 12. Train/eval mismatch in the upsampling order + diagnostics tool (2026-11-29)
FOUND while reading the code (not a guess):
* Training (`losses.py`, `_upsample`): logits z (G x G) are bilinearly upsampled to S x S FIRST, then
  sigmoid:  p_train = sigmoid(up(z)).
* Evaluation (`tools/eval.py`): sigmoid FIRST, then the probabilities are upsampled to the GT size:
  p_eval = up(sigmoid(z)).
These are different functions. Between two grid points with logits z1 = -6 and z2 = +6, up(sigmoid)
is a straight ramp from 0.0025 to 0.9975, so ~80% of the gap has 0.1 < p < 0.9; sigmoid(up) is an S-curve
with 0.1 < p < 0.9 only where |z| < 2.2, i.e. ~37% of the gap. The effect grows with the grid spacing:
CamoXpert predicts on a 112 x 112 grid (stride 4 of the 448 input), ZoomNeXt on 336 x 336. So the eval
protocol blurs CamoXpert's boundaries ~3x more than ZoomNeXt's. Hypothesis H1: this explains part or
all of CamoXpert's "soft maps" and its wFm/MAE deficit (Sm is less sensitive to boundary blur).
NEW: `tools/eval.py --upsample logits` resizes the logits to the GT size and THEN applies the sigmoid
(the same order as the loss). Default stays `probs`, so every existing result is unchanged. Output files
get the suffix `_logitup` (eval_single_logitup.json, maps_single_logitup/). e2e smoke test covers it.
Reporting rule: if used in the paper, BOTH protocols are reported for EVERY model; the argument for the
logits order is consistency with training, not the test score.
NEW: `tools/diagnose_maps.py` (CPU only, reads saved maps + GT): sanity re-computation, failure share
(IoU < 0.5) and their share of the error, error split boundary band / object / background, oracles
(binarise, perfect band, perfect outside-band), Sm by object size, pairwise correlation + mean-map
ensemble, and an offline SIMULATION of logit-space upsampling (approximate; uint8 maps cap |z| at 6.2).

## 13. H1 confirmed: logit-space upsampling, and what it changes (2026-11-29)
Data: tools/eval.py --upsample logits on R0, R5, R7, R8 (commit 5b10799, clean; checkpoint sha256 and
test-set fingerprints identical to the eval_single.json runs). Files: <run>/eval_single_logitup.json.
Effect of logits-then-sigmoid vs sigmoid-then-resize (logitup minus probs), wFm:
  ZoomNeXt family (336 grid):  R0 +.0010/+.0015/+.0027/+.0015, R8 identical to R0's deltas.
  CamoXpert family (112 grid): R5 +.0083/+.0144/+.0242/+.0131, R7 +.0090/+.0143/+.0250/+.0139.
  (CAMO/CHAMELEON/COD10K/NC4K). MAE improves ~.002 for R5/R7, ~.0002 for R0/R8. Sm changes < .002.
=> ~10x larger for the 112-grid models, as predicted from the grid spacing in section 12. H1 holds: most of
CamoXpert's wFm/MAE deficit under the default protocol came from blurring at evaluation time, not from the model.
Under logitup, vs R0 (single seed):
  R7  Sm +.0013/-.0001/+.0042/+.0028   wFm +.0012/+.0022/+.0113/+.0054   MAE +.0010/+.0007/-.0003/-.0001
      meanEm and maxEm higher on 4/4.  -> meets the R9 rule of section 11 (Sm >= R0 and wFm, MAE within .003)
      on 3 of 4 sets (CHAMELEON Sm is -.0001).
  R5  Sm higher on 4/4, wFm 3/4 (CAMO -.0036), MAE worse on 4/4 by <= .0017.
  R8  = R0 within .0034 everywhere (module transplant still null).
NOT yet established: (a) single seed, differences of .001-.011; (b) R7 and R0 differ in the decoder AND the loss
(R7 adds IoU .5, SSIM .3, edge .2, MoE aux .1), so the gain cannot yet be credited to the decoder;
(c) the protocol: under the default (published) convention R0 still leads on wFm/MAE. Section 12's reporting
rule stands: both protocols, every model. Justification for logitup = same order as the training loss.

Declared 2026-11-29, BEFORE any further training:
* Primary protocol for decisions and the main table from now on: --upsample logits (probs reported as well).
* The method entry is R7 (CamoXpert + UAL), fixed now. R9 is NOT a candidate method; it is the attribution
  control. This avoids choosing the method after seeing R9 or the seeds.
* R9 (config unchanged, section 11) answers "decoder or loss?": R9 vs R8 have the same pixel loss.
  - R9 >= R8 on Sm AND wFm on >= 3 of 4 sets (logitup) -> the gain is credited to the CamoXpert decoder.
  - otherwise -> the gain may come from IoU/SSIM; the paper may then claim only "network + objective", and a
    ZoomNeXt + IoU/SSIM control (R10) is needed before any decoder claim.
* Seeds 1 and 2 for R0 and R7. "R7 > R0" is claimed on a set/metric only if the mean over seeds 0-2 is higher
  AND the gap is larger than the larger of the two seed ranges (max - min); otherwise reported as a tie.
* Run order (one script, tools/run_chain_p4.ps1): R9 s0, R0 s1, R7 s1, R0 s2, R7 s2 (~41 h GPU).
  Each run is evaluated with BOTH protocols and --save-maps.

## 14. R5 in the paper; optional R5 seeds (2026-11-29, before any P4 result)
R5 (CamoXpert, no UAL) vs R0 has the largest and most stable Sm lead: logitup +.0031/+.0058/+.0061/+.0045,
probs +.0035/+.0046/+.0039/+.0035 (it holds under BOTH protocols; R7's Sm lead does not survive on CHAMELEON).
R5 also passes the section-11 rule on 3 of 4 sets under logitup (fails CAMO: wFm -.0036). R7 vs R5 (logitup):
Sm lower on 4/4 (-.0017..-.0059), wFm higher on 3/4, MAE better on 4/4 -> UAL trades Sm for sharper maps.
Declared: the main table reports BOTH R5 ("CamoXpert") and R7 ("CamoXpert + UAL"); neither is dropped after
seeing seeds. R7 stays the entry for the decoder-vs-loss argument (it shares UAL with R0 and R8/R9).
Optional tools/run_chain_p4b.ps1 = R5 seeds 1, 2 (~17 h), run after P4; same seed rule as section 13.
Without it, R5's Sm lead is reported as single-seed.

## 15. Audit after starting P4 (2026-11-29 12:40, before any P4 result)
Checked: train.py (seed -> init, shuffle order, augmentation workers; --resume refuses a changed config;
a crashed run resumes from the last finished epoch), losses.py, config overrides, eval.py, both chain scripts.
CPU smoke test (PyTorch 2.15, pretrained=False, 224 px): r5, r7, r9, r11-r14, r0 build, run forward + loss +
backward, every parameter gets a gradient (R0/R8: 12 tensors = ~100 weights of ZoomNeXt's video branch,
unused in image mode, same as upstream). 45 unit tests pass.
GAP FOUND: no component ablation of CamoXpert was planned after the matrix was trimmed (R1-R4, R1a, R1b not
run). A method paper needs one. ADDED leave-one-out ablations of R7 (the method entry), declared before training:
  R11 = R7 - GRU scans (use_scan=False)          R12 = R7 - MoE (use_moe=False, aux=0, no router)
  R13 = R7 - ASW (asw=False)                     R14 = R7 - BRM (brm=False, edge=0, no edge head)
  together with existing runs: R5 = R7 - UAL, R9 = R7 - IoU/SSIM.  -> one leave-one-out table, 6 rows.
tools/run_chain_p4b.ps1 now = R11, R12, R13, R14, then R5 seeds 1, 2 (R5 seeds last: optional, can be stopped).
Rules (declared now):
* Noise yardstick = seed range (max - min over seeds 0-2) of R7 and of R0, per set and metric.
* Ablation: a component "helps" on a set/metric only if removing it lowers the score by MORE than R7's seed range;
  it is reported as helping overall only if that holds for Sm or wFm on >= 3 of 4 sets. Else "no measurable effect"
  (single-seed ablations; stated in the paper).
* R9 vs R8 (section 13) is single-seed too: a set counts as "R9 better" only if the gap exceeds R0's seed range.
  If neither direction clears the noise on >= 3 sets -> "decoder and loss effects cannot be separated at this noise
  level"; the paper then claims only "network + training objective", without running R10.
* Literature comparison table: published numbers use each paper's own protocol; ours are shown under BOTH protocols
  and labelled. No mixing without a label.
TODO after both chains (GPU idle): tools/profile_model.py for r0, r7, r8 (params, GFLOPs, FPS table; R5 done).
TODO (docs only, after the chains): engine.seed_everything docstring still says cudnn.benchmark stays on; it is off
(_base.py, section 8). Paper text: runs with the same seed are close but not bit-identical.
Do NOT git pull on the VM while a chain runs (the later runs in a chain import the code fresh).

## 16. Gate A: aggregate rule + tools/seed_analysis.py (2026-12-02, BEFORE reading the P4 seed results)
P4 copied to the laptop (R9 s0, R0 s1/s2, R7 s1/s2: JSON + logs only). Integrity checked: 60,600 iterations each,
eval checkpoint sha256 = train_summary sha256, same train fingerprint (9b3af388) and test fingerprints as all
earlier runs, configs differ from their s0 twin only in "seed". Code between the s0 commits (1c37007, a226344)
and the seed commit 4a7ef07 differs only by the added R8 class -> R0/R7 seeds ran on identical training code.
R7 s2 train_summary "hours" = 0.71 counts only the part after the reboot resume (section HANDOFF 2026-12-01);
use R7 s0/s1 for training time.
Sections 13/15 decide per set and metric. Missing until now: when is R7 better than R0 OVERALL? Declared now,
copying the ablation rule of section 15:
* "R7 > R0 overall" iff, for Sm or for wFm, R7 wins (section-13 rule: seed-mean higher by more than the larger
  seed range) on >= 3 of 4 sets. Same rule with roles swapped for "R0 > R7 overall".
* Branch (PAPER_WRITING_DESIGN 3): R7 not > R0 overall -> T (controlled analysis). R7 > R0 overall AND R9 better
  than R8 beyond R0's seed range on Sm AND wFm on >= 3 of 4 sets -> M (decoder credited). Otherwise -> N
  ("network + training objective"; no R10, section 15).
* Primary protocol: logits (section 13). The same analysis is run on probs and reported, not used to decide.
tools/seed_analysis.py applies these rules (standard library only; tests in tests/test_seed_analysis.py).
Note: Claude saw R9's logits-protocol numbers while checking the JSON format, before writing this section;
the R0/R7 seed results were not read.

## 17. Accuracy-led framing + R10 (2026-12-02, declared BEFORE R10 is trained)
User decision (design: _workspace/DESIGN_ADDENDUM_B.md): the paper is accuracy-led, not the "branch T" analysis
framing of section 16 (section 16 stays as the record). Headline claim, per set by the section-13 rule, logits
protocol: CamoXpert (network + training objective) beats its ZoomNeXt-B5 baseline in the identical pipeline on
COD10K and NC4K beyond seed variation, ties on CAMO and CHAMELEON. Sm wins hold under both protocols; wFm wins only
under logits; probs results reported in full. Not allowed: "state of the art", "all benchmarks", module/decoder credit
unless R10 gives it.
R10 = configs/r10_zoomnext_iou_ssim.py = R0 + loss iou 0.5, ssim 0.3 (edge 0, aux 0: ZoomNeXt has no edge head or
router), seed 0. Runs AFTER the P4b chain finishes (nothing interrupts P4b).
Rules ("wins" = Sm or wFm beyond noise on >= 3 of 4 sets, as section 16):
  noise R10 vs R0 = R0 seed range; noise R7 vs R10 = max(R7 range, R0 range).
  R0 wins over R10                          -> "hurts": IoU/SSIM hurt ZoomNeXt; gain is CamoXpert-specific.
  R10 wins over R0, R7 not over R10         -> "transfers": the objective is the contribution; lifts two networks.
  R10 wins over R0, R7 wins over R10        -> "both": network and objective both contribute.
  R10 not over R0, R7 wins over R10         -> "needs_both": gain needs CamoXpert network + objective together.
  R10 not over R0, R7 not over R10          -> "inconclusive" at this noise level.
("hurts" is checked first.) Reported whatever it shows; seed_analysis.py computes it (tests: test_seed_analysis.py).

## 18. Paper tools on the laptop (2026-12-02, Claude Code; no training/eval code touched)
These changes do not affect any trained model or any eval JSON; they only read result files.
* `tools/make_tables.py`: the table logic moved into `build_table(spec, base_dir)` so it can be tested without
  the CLI (CLI unchanged). New: `MODES = (single, single_logitup, tta)` with a clear error for any other mode
  (a typo used to fail later with a missing-file error); a row may set its own `"mode"` (needed for the protocol
  table T2, which shows probability- and logit-upsampling rows side by side); `"show_range": true` prints the seed
  range (max - min) after the mean, because CHANGES 13 judges differences by the range, not the standard
  deviation. Each row's mode is written into the .tex comment header. Tests: `tests/test_make_tables.py`
  (torch-free, 6 tests). Note: `"mode": "single_logitup"` already worked before (the file name is built from the
  mode); the test now pins it.
* `.gitignore`: `.venv-laptop/` (torch-free test environment on the laptop).
* `tools/check_manuscript.py` (NEW, plan task C3): `check(paper_dir, results_dirs, refs_check, extra_json=())`
  -> list of problems; CLI exits 1 if any. Checks (a) every decimal below 1 and every percentage with 1-2 decimals
  in main.tex / sections / highlights against the result JSON files (3-4 decimals; |value|, so signed differences
  from analysis JSONs count), else it must be in paper_v2/numbers_allow.txt with its source; (b) banned terms
  (also in figures/src); (c) JVCI limits (abstract <= 250 words, 1-7 keywords, 3-5 highlights <= 85 chars);
  (d) every \cite key and (e) every references_v2.bib entry VERIFIED in _workspace/REFS_CHECK.md. LaTeX comments
  are ignored. Known limit: a hyper-parameter with 3-4 decimals (e.g. beta2 = 0.999) passes if some JSON value
  happens to round to it; that is harmless (it is a true number either way) but the check cannot tell results
  from settings. Tests: `tests/test_check_manuscript.py` (torch-free, 15 tests).
  First run on paper_v2 (2026-12-02): 10 hyper-parameter tokens (about 25 occurrences) -> numbers_allow.txt (each with its code source);
  remaining: keywords and highlights still empty (task C21).
* `tools/make_tables.py` (2nd change, same day): `"range_digits"` (ranges below 0.0005 printed as "(0.000)" with 3
  decimals, which hides the real spread) and `"marks": false` (bold "best" would highlight gaps that the seed rule
  calls ties). Tests: 2 more in tests/test_make_tables.py. Paper table specs: paper_v2/tables/specs/*.json.
* `tools/check_manuscript.py` (3rd change, same day, after a fresh-context review of this branch). The review
  showed that the first version was too weak as a gate: it pooled EVERY number of every run JSON (configs too),
  and that pool accepted 56% of all 3-decimal values in [0.700, 0.950), so about 4 in 5 typed typos of a real
  result passed. Changes:
  - Pool = only the "results" of eval_*.json + the --extra-json files (config numbers no longer back prose; beta2
    0.999 etc. are now in numbers_allow.txt with their source). The CLI prints the pool's coverage.
  - Source annotations: a LaTeX comment "% src: <run>/<file>:<dotted.path>" (";" for several) binds the numbers
    of that line to the named values; an unknown path is a problem. --strict requires one on every number that is
    not allow-listed. Result numbers in the paper are written with annotations from now on.
  - Decimals >= 1 are checked too (FPS, params, "points" = 100 x value); version strings x.y.z are skipped;
    two-part versions (Python 3.11, CUDA 12.6) are in the allow-list.
  - Percentages: "84.9~\%", "84.9\,\%", "$84.9$\%", "
um{84.9}\%", "84.9{\%}", ".5\%", "84.9 percent".
  - highlights.txt is read raw (a bare "%" is a percent sign there, not a comment) and checked for numbers and
    banned terms; a byte-order mark is not counted as a character.
  - \cite keys and banned terms are searched in the joined file, so a split over two lines is found; 
ocite and
    "\cite {key}" count.
  - A REFS_CHECK status must START with VERIFIED ("NOT VERIFIED", "pending: to be VERIFIED" no longer pass);
    REFS_CHECK row skurowski2017chameleon reworded to "VERIFIED (NOTE: ...)".
  - Missing abstract and missing references_v2.bib are problems.
  - (f) NEW: every tables/*.tex must carry make_tables' header, have tables/specs/<name>.json, and equal what
    build_table() makes from that spec now (catches hand-edited or stale tables). Run the checker from camoxpert/.
  Known limits kept: signs are ignored (a difference may be written either way round); a number with a unit glued
  to it ("0.891ms") is not read. Tests: 14 more in tests/test_check_manuscript.py (29 in the file; suite 60).
* `tools/make_tables.py` (3rd change, same day): `"layout": "by_dataset"` (one block of rows per test set, metrics
  as columns). The 16-column "wide" layout had to be shrunk to about half size to fit one text column and was not
  readable. Default stays "wide"; an unknown layout is an error. Tests: 2 more in tests/test_make_tables.py (10).
  Paper specs now use by_dataset, 4 decimals (prose gaps are quoted at 4 decimals) and short row labels.

## 19. After P4b (2026-12-08, Claude Code; no training/eval code touched)
P4b copied to the laptop (R11-R14 s0, R5 s1/s2: JSON + logs). Integrity (_workspace/scripts/integrity_p4b.py):
60,600 iterations each; eval checkpoint sha256 = train_summary sha256 for both protocols; train fingerprint and the
four test fingerprints equal R7 s0's; all six at commit 39292a7 (clean), whose training code equals 4a7ef07 (only
configs r11-r14 added). Configs differ from their twin only in the intended keys: R11 use_scan; R12 use_moe + aux 0;
R13 asw; R14 brm + edge 0; R5 s1/s2 seed. Resumes: R14 only, after epoch 65 (stopped 2026-12-03 01:26 in epoch 66,
resumed 2026-12-07 02:11; train.log line 1728), so R14 "hours" 5.10 covers only the part after the resume.
R5 s1/s2 took 11.39 / 12.40 h against 8.53 h for R5 s0 (same config): do not use them for training time.
* `tools/seed_analysis.py`: adds R5 vs R0 when an R5 group is given (section 14: "same seed rule as section 13",
  noise = larger of the two seed ranges); per-set verdicts as declared. Its "overall" label uses the section-16
  count, which was declared for R7 vs R0 only; the paper says so. R7 vs R0 and R9 vs R8 outputs are unchanged
  (identical to gate_a_*.json). Tests: 2 more in tests/test_seed_analysis.py.
* `tools/make_qual_grid.py` (NEW): F4 strips from the saved maps of the picks in _workspace/QUAL_PICKS.md
  (picks re-drawn with random.Random(20261202) and equal the declared list). Each cell = original file, resized to
  fit with aspect kept, white padding; no crop, threshold or value change. Tests: tests/test_make_qual_grid.py (6).
* Results by the declared rules (logits; _workspace/gate_b_pre_r10_single_logitup.md):
  R5 vs R0: R5 wins Sm on CHAMELEON/COD10K/NC4K, wFm on COD10K/NC4K; R0 wins wFm CAMO and MAE on CAMO/CHAMELEON/NC4K.
  Ablations (noise = R7 range): helps overall only IoU+SSIM (R9). Scans, MoE, ASW: no set/metric beyond noise.
  BRM: wFm COD10K only. UAL (R5, 3 seeds): wFm and MAE COD10K/NC4K; Sm rises beyond noise on CHAMELEON only
  (with seed 0 alone it was 3 sets: the single-seed claim in the draft was corrected).
* Licence: ZoomNeXt now MIT (Y. Pang, email 2026-12-02). THIRD_PARTY_NOTICES.md updated; LICENSES/ZoomNeXt-MIT.txt
  and LICENSES/PVTv2-Apache-2.0.txt added (fetched unchanged 2026-12-08). Our own top-level licence: author decision.

## 20. After R10 (2026-12-19, Claude Code; no training/eval code touched)
* R10 integrity (_workspace/scripts/integrity_r10.py): 60,600 iterations, commit d9a638d clean (training code equal
  to 39292a7: only configs/r10 added), train and test fingerprints equal R7 s0's, eval checkpoint sha256 = sha256 of
  model_final.pth for both protocols, config differs from R0 only in loss.iou, loss.ssim, run_name.
* R10 history (train.log): a first start on 2026-12-08 stalled in epoch 1 (iteration 380; 5.6 h and 2.5 h gaps) and
  was stopped without a checkpoint; a fresh start from iteration 1, same seed, ran 2026-12-09 12:10-19:48 (7.63 h)
  without interruption. On 2026-12-18 a `--resume` of the finished run did 0 iterations, re-saved model_final.pth
  from last.pth (VM check: torch.equal) and overwrote train_summary.json. That file is kept as
  train_summary_resume0.json; train_summary.json was rebuilt on the laptop (hours from train.log line 3174, peak =
  max gpu_gb of the 2nd start in train_log.jsonl, sha256 from the VM; key "rebuilt" says so).
* Outcome by section 17 (_workspace/gate_b_single_logitup.md): R10 > R0 overall (wFm on 4/4 sets, Sm COD10K/NC4K);
  R7 vs R10 tie (no Sm/wFm gap beyond noise) -> "transfers". Probs: R10 > R0 and R10 > R7 (wFm 4/4) -> also
  "transfers". Pre-R10 parts of the analysis are identical to gate_b_pre_r10_*.json (only the path prefix differs).
* Profiling (2026-12-18): params and GFLOPs are usable; speed is not yet: R7 measured 267 ms/image while R5 (same
  network) measured 132 ms on 2026-11-27 with the same tool (unchanged since 9632084). Speed is re-measured on an
  idle VM before it enters the paper.
* LICENSE (MIT, author decision 2026-12-19) for our own code; third-party files keep their licences (README note).
* `tools/make_tables.py` (same day): new `"layout": "profile"` for the efficiency table T5 (rows list the repeated
  profile_model.py JSONs of one model; prints params, decoder params, GFLOPs and the median fp32 time with min--max;
  refuses repeats whose params/GFLOPs differ). `load_profile_row()` is also used by _workspace/scripts/efficiency.py
  for the numbers in the prose, so table and text come from one computation. Tests: 3 more in tests/test_make_tables.py.
* Speed (profile_rep1-3, idle VM after reboot, 2026-12-19): median fp32 ms R0 101.1, R8 134.0, R7 134.8, R5 126.6;
  ranges up to 54.4 ms (R8). R7 slower than R0 in each repeat. The paper reports the times with ranges and claims only
  that direction. Earlier sets (2026-12-18 evening: about 2x slower; profile_rerun) are kept but not used.

## 21. R10 seeds 1 and 2; "mixed" in the overall rule (2026-12-19, declared BEFORE R10 s1/s2 are trained)
Why: an independent review of the manuscript (_workspace/FINAL_REVIEW.md) showed that the main conclusion rests on one
R10 seed, and that comparing one run with a seed mean is a loose test. Seed 0 against seed 0, R10's wFm gains over R0
exceed R0's seed range on all four sets, but its Sm gains on COD10K and NC4K do not.
Known when this is written: every result of R0, R5, R7 (seeds 0-2), R8, R9, R10, R11-R14 (seed 0), both protocols.
* Runs: configs/r10_zoomnext_iou_ssim.py unchanged, seeds 1 and 2 (tools/run_chain_r10.ps1), both protocols.
* Rule with three seeds = section 13: noise = larger seed range of the TWO COMPARED models (R10 vs R0: R10, R0; R7 vs
  R10: R7, R10). R10 no longer borrows R0's range. Overall = 3 of 4 sets on Sm or wFm (section 16); outcome table of
  section 17. Primary protocol: logits. The new result replaces the single-seed one in the main text whatever it shows;
  the single-seed outcome ("transfers") stays recorded in section 20. No further R10 seeds are added afterwards.
* Clarification of section 16: if BOTH models meet the 3-of-4 condition (one on Sm, the other on wFm), the overall
  verdict is "mixed". Before, the code returned the first model it checked. This is added after the results are known.
  It changes one verdict: R5 vs R0 under probability upsampling, from "R5" to "mixed".
* seed_analysis.py implements both points (3 new tests). No training or evaluation code is touched.
* README: the model table now uses the paper's names (CamoXpert = R7, not R5) and says that R1-R4 and R6 were not trained.

## 22. After R10 seeds 1 and 2: the outcome is "inconclusive" (2026-12-21, Claude Code; no training/eval code touched)
* Integrity (_workspace/scripts/integrity_r10.py, now for seeds 0-2): s1 and s2 have 60,600 iterations, commit 4133b7f clean
  (src, configs, train.py and eval.py equal to d9a638d, the commit of s0), train and test fingerprints equal to R7 s0's, eval
  sha256 = model_final sha256 in both protocols; configs differ from R0's twin seed only in loss.iou, loss.ssim, run_name.
* s2 stalled in epoch 105 (last line 2026-12-20 16:12) and was resumed at 23:04 from the epoch-104 checkpoint. The paper
  lists it with the other resumed runs. `hours` in its train_summary.json (1.03) covers only the part after the resume.
* Outcome by sections 17 and 21 (_workspace/gate_b_single_logitup.md): R10 vs R0 tie (Sm and wFm on COD10K and NC4K, 2 of 4
  sets); R7 vs R10 tie (R7 ahead only in Sm on COD10K, .0023 > .0016) -> "inconclusive". Probs: R10 vs R0 tie (same two
  sets), R10 better than R7 (wFm 4/4) -> "inconclusive". This replaces "transfers" (section 20) in the paper, as declared.
* Why it changed: R10's own seed range on CAMO (.0040) and CHAMELEON (.0132) in wFm is larger than R0's (.0027, .0034).
* review_numbers.py: R5 vs R10 now uses the larger of the R5 and R10 ranges (before: R5 and R0) -> "mixed" by section 21.
