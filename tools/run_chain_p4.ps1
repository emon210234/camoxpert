# P4 chain (CHANGES.md 13): R9 s0, R0 s1, R7 s1, R0 s2, R7 s2. Runs one after another.
# Usage on the VM:  cd C:\work\camoxpert ; powershell -ExecutionPolicy Bypass -File tools\run_chain_p4.ps1
# Safe to restart after a crash or reboot: finished runs are skipped, an interrupted run resumes from last.pth.
$runs = @(
  @{cfg="configs/r9_camoxpert_r8loss.py"; out="C:/runs/R9_camoxpert_r8loss_s0"; seed=0},
  @{cfg="configs/r0_zoomnext_b5.py";      out="C:/runs/R0_zoomnext_b5_s1";      seed=1},
  @{cfg="configs/r7_camoxpert_ual.py";    out="C:/runs/R7_camoxpert_ual_s1";    seed=1},
  @{cfg="configs/r0_zoomnext_b5.py";      out="C:/runs/R0_zoomnext_b5_s2";      seed=2},
  @{cfg="configs/r7_camoxpert_ual.py";    out="C:/runs/R7_camoxpert_ual_s2";    seed=2}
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
    uv run python tools/eval.py --run $out --save-maps
    if ($LASTEXITCODE -ne 0) { Write-Host "EVAL FAILED: $out"; exit 1 }
  }
  if (-not (Test-Path "$out/eval_single_logitup.json")) {
    uv run python tools/eval.py --run $out --upsample logits --save-maps
    if ($LASTEXITCODE -ne 0) { Write-Host "EVAL (logits) FAILED: $out"; exit 1 }
  }
}
Write-Host "=== CHAIN DONE $(Get-Date)"
