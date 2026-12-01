# P4b chain (CHANGES.md 15): R7 leave-one-out ablations R11-R14, then R5 seeds 1, 2.
# Run ONLY after run_chain_p4.ps1 has printed CHAIN DONE (then git pull first).
# Usage on the VM:  cd C:\work\camoxpert ; powershell -ExecutionPolicy Bypass -File tools\run_chain_p4b.ps1
# Safe to restart after a crash or reboot: finished runs are skipped, an interrupted run resumes from last.pth.
$runs = @(
  @{cfg="configs/r11_r7_noscan.py"; out="C:/runs/R11_r7_noscan_s0"; seed=0},
  @{cfg="configs/r12_r7_nomoe.py";  out="C:/runs/R12_r7_nomoe_s0";  seed=0},
  @{cfg="configs/r13_r7_noasw.py";  out="C:/runs/R13_r7_noasw_s0";  seed=0},
  @{cfg="configs/r14_r7_nobrm.py";  out="C:/runs/R14_r7_nobrm_s0";  seed=0},
  @{cfg="configs/r5_camoxpert.py";  out="C:/runs/R5_camoxpert_s1";  seed=1},
  @{cfg="configs/r5_camoxpert.py";  out="C:/runs/R5_camoxpert_s2";  seed=2}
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
