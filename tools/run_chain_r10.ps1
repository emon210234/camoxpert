# R10 seeds 1 and 2 (CHANGES.md 21): ZoomNeXt-B5 + IoU/SSIM. About 7.6 h each, one after the other.
# Usage on the VM:  cd C:\work\camoxpert ; powershell -ExecutionPolicy Bypass -File tools\run_chain_r10.ps1
# Safe to restart after a crash or reboot: finished runs are skipped, an interrupted run resumes from last.pth.
$runs = @(
  @{cfg="configs/r10_zoomnext_iou_ssim.py"; out="C:/runs/R10_zoomnext_iou_ssim_s1"; seed=1},
  @{cfg="configs/r10_zoomnext_iou_ssim.py"; out="C:/runs/R10_zoomnext_iou_ssim_s2"; seed=2}
)
foreach ($r in $runs) {
  $out = $r.out
  if (-not (Test-Path "$out/train_summary.json")) {
    $extra = @()
    if (Test-Path "$out/last.pth") { $extra = @("--resume") }
    Write-Host "=== TRAIN $out (seed $($r.seed)) $(Get-Date)"
    uv run python tools/train.py --config $r.cfg --out $out --set "seed=$($r.seed)" @extra
    if ($LASTEXITCODE -ne 0) { Write-Host "TRAIN FAILED: $out - chain stopped. Rerun this script to resume."; exit 1 }
  } else { Write-Host "=== SKIP TRAIN $out (train_summary.json exists)" }
  if (-not (Test-Path "$out/eval_single.json")) {
    uv run python tools/eval.py --run $out
    if ($LASTEXITCODE -ne 0) { Write-Host "EVAL FAILED: $out"; exit 1 }
  }
  if (-not (Test-Path "$out/eval_single_logitup.json")) {
    uv run python tools/eval.py --run $out --upsample logits
    if ($LASTEXITCODE -ne 0) { Write-Host "EVAL (logits) FAILED: $out"; exit 1 }
  }
}
Write-Host "=== CHAIN DONE $(Get-Date)"
# Small result files for the laptop (no weights)
$zip = "C:/runs/R10_seeds_to_laptop.zip"
foreach ($r in $runs) {
  $dst = "C:/runs/_to_laptop_r10_seeds/" + (Split-Path $r.out -Leaf)
  New-Item -ItemType Directory -Force $dst | Out-Null
  Get-ChildItem $r.out -File | Where-Object { $_.Extension -ne ".pth" } | Copy-Item -Destination $dst -Force
}
Compress-Archive -Path "C:/runs/_to_laptop_r10_seeds/*" -DestinationPath $zip -Force
Write-Host "=== COPY THIS FILE TO THE LAPTOP: $zip"
