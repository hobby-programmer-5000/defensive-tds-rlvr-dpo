<#
.SYNOPSIS
  Defensive TDS v3.0 Local PowerShell Experiment Runner (Resume-Safe, UTF-8 Hardened).

.DESCRIPTION
  Runs each v3.0 stage cleanly in local Windows PowerShell 5.1 with:
    - PYTHONUTF8=1 (zero cp949 subprocess warnings)
    - Safe 8 GB RTX 2070 VRAM batch sizes (Qwen GQA batch=8, DeepSeek MHA batch=4/2)
    - Incremental JSONL resume support (safe to Ctrl+C and re-run)

.EXAMPLE
  # Stage 1 ($0, ~2 min): Re-score all 19 saved exec16 JSONLs under hardened 90s UTF-8 harness
  .\paper_study\run_v3_powershell.ps1 -Stage rescore

  # Stage 2 (~$1.00 API, ~3 min): Run gemini-4-neon on 50 real GitHub OSS repos (requires $env:GEMINI_API_KEY)
  $env:GEMINI_API_KEY = "YOUR_KEY"
  .\paper_study\run_v3_powershell.ps1 -Stage neon_oss50

  # Stage 3 ($0 API, ~30 min 8GB GPU): Qwen 1.5B Multi-Task SFT + Dual-Exec Self-Play RPO (seed 42)
  .\paper_study\run_v3_powershell.ps1 -Stage qwen_m6

  # Stage 4 ($0 API, ~50 min 8GB GPU): Qwen 1.5B Multi-Task 3-Seed Replication (seeds 1337 & 2026)
  .\paper_study\run_v3_powershell.ps1 -Stage qwen_m6_seeds

  # Stage 5 ($0 API, ~40 min 8GB GPU): DeepSeek-Coder-1.3B Multi-Task SFT + Dual-Exec Self-Play RPO (D6)
  .\paper_study\run_v3_powershell.ps1 -Stage deepseek_d6

  # Stage 6 ($0 API, ~15-20 min 8GB GPU): Dual-LoRA Specialized Patch-Only SFT + Live-Exec RPO (P1/P2 Qwen + DP1/DP2 DeepSeek)
  .\paper_study\run_v3_powershell.ps1 -Stage patch_lora

  # Stage 7 ($0 API, ~15 min 8GB GPU): Dual-LoRA Patch 3-Seed Replication (Qwen seeds 1337 & 2026)
  .\paper_study\run_v3_powershell.ps1 -Stage patch_lora_seeds
#>

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("status", "rescore", "neon_oss50", "qwen_m6", "qwen_m6_seeds", "deepseek_d6", "patch_lora", "patch_lora_seeds", "all_gpu")]
    [string]$Stage,
    [string]$BudgetUsd = "8.00"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PyApi = Join-Path $Root ".venv\Scripts\python.exe"
$PyGpu = Join-Path $Root ".venv-dpo\Scripts\python.exe"
if (-not (Test-Path $PyApi)) {
    throw "API virtualenv Python not found at $PyApi"
}
if (-not (Test-Path $PyGpu)) {
    throw "GPU virtualenv Python not found at $PyGpu"
}

function Invoke-Step {
    param([string]$Label, [string[]]$ArgsList, [switch]$Gpu)
    $Exe = if ($Gpu) { $PyGpu } else { $PyApi }
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "[v3.0] $Label" -ForegroundColor Cyan
    Write-Host "CMD: $Exe $($ArgsList -join ' ')" -ForegroundColor DarkGray
    Write-Host "============================================================" -ForegroundColor Cyan
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit=$LASTEXITCODE): $Label"
    }
}

function Run-QwenM6Seed {
    param([int]$Seed)
    $sfx = if ($Seed -eq 42) { "" } else { "_s$Seed" }
    $sftName = "M6_multitask_sft_15b$sfx"
    $rpoName = "M6_multitask_rpo_15b$sfx"
    $dsTag   = "m6_qwen_s$Seed"

    if (-not (Test-Path "paper_study\data\ds_sft_multitask_v3.jsonl")) {
        Invoke-Step "Build multi-task SFT dataset ($dsTag)" @("paper_study\build_v3_multitask_sft.py")
    } else {
        Write-Host "[CACHE] Multi-task SFT dataset ready: ds_sft_multitask_v3.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$sftName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Stage-1 Multi-Task SFT ($sftName, seed=$Seed)" @(
            "paper_study\train_v2_models.py",
            "--kind", "sft",
            "--run-name", $sftName,
            "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "--dataset", "ds_sft_multitask_v3.jsonl",
            "--epochs", "2", "--lr", "2e-4", "--seed", "$Seed"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $sftName" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\data\ds_v3_dual_${dsTag}_meta.json")) {
        Invoke-Step -Gpu "Build Dual-Execution Self-Play Pairs ($dsTag, `$0 API, resumable)" @(
            "paper_study\build_v3_dual_selfplay.py",
            "--tag", $dsTag,
            "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "--sft-adapter", $sftName,
            "--k-review", "3", "--k-patch", "4", "--batch-prompts", "4", "--seed", "$Seed"
        )
    } else {
        Write-Host "[CACHE] Dual self-play dataset already cached: ds_v3_dual_$dsTag.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$rpoName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Stage-2 Dual-Exec Self-Play RPO ($rpoName, seed=$Seed)" @(
            "paper_study\train_v2_models.py",
            "--kind", "rpo_dpo",
            "--run-name", $rpoName,
            "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "--dataset", "ds_v3_dual_$dsTag.jsonl",
            "--init-adapter", $sftName,
            "--epochs", "2", "--lr", "5e-5", "--beta", "0.1", "--sft-weight", "0.1", "--seed", "$Seed"
        )
    } else {
        Write-Host "[SKIP] Adapter already exists: $rpoName" -ForegroundColor Yellow
    }

    # Eval SFT + RPO on oss50 (640 & 1024) + exec16
    Invoke-Step -Gpu "Eval $sftName (640-tok oss50 + exec16)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $sftName,
        "--suites", "oss50", "exec16", "--batch-size", "8", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $sftName (1024-tok oss50)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $sftName,
        "--suites", "oss50", "--batch-size", "8", "--max-new-tokens", "1024", "--suffix", "_1024"
    )
    Invoke-Step -Gpu "Eval $rpoName (640-tok oss50 + exec16)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $rpoName,
        "--suites", "oss50", "exec16", "--batch-size", "8", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $rpoName (1024-tok oss50)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $rpoName,
        "--suites", "oss50", "--batch-size", "8", "--max-new-tokens", "1024", "--suffix", "_1024"
    )
}

function Run-DeepSeekD6 {
    $base    = "deepseek-ai/deepseek-coder-1.3b-instruct"
    $sftName = "D6_deepseek_multitask_sft"
    $rpoName = "D6_deepseek_multitask_rpo"
    $dsTag   = "d6_deepseek_s42"

    if (-not (Test-Path "paper_study\data\ds_sft_multitask_v3.jsonl")) {
        Invoke-Step "Build multi-task SFT dataset ($dsTag)" @("paper_study\build_v3_multitask_sft.py")
    } else {
        Write-Host "[CACHE] Multi-task SFT dataset ready: ds_sft_multitask_v3.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$sftName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train DeepSeek Stage-1 Multi-Task SFT ($sftName)" @(
            "paper_study\train_v2_models.py",
            "--kind", "sft",
            "--run-name", $sftName,
            "--base-model", $base,
            "--dataset", "ds_sft_multitask_v3.jsonl",
            "--epochs", "2", "--lr", "2e-4", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $sftName" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\data\ds_v3_dual_${dsTag}_meta.json")) {
        Invoke-Step -Gpu "Build DeepSeek Dual-Exec Self-Play Pairs ($dsTag, batch-prompts=2 for MHA 8GB VRAM)" @(
            "paper_study\build_v3_dual_selfplay.py",
            "--tag", $dsTag,
            "--base-model", $base,
            "--sft-adapter", $sftName,
            "--k-review", "3", "--k-patch", "4", "--batch-prompts", "2", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Dual self-play dataset already cached: ds_v3_dual_$dsTag.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$rpoName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train DeepSeek Stage-2 Dual-Exec Self-Play RPO ($rpoName)" @(
            "paper_study\train_v2_models.py",
            "--kind", "rpo_dpo",
            "--run-name", $rpoName,
            "--base-model", $base,
            "--dataset", "ds_v3_dual_$dsTag.jsonl",
            "--init-adapter", $sftName,
            "--epochs", "2", "--lr", "5e-5", "--beta", "0.1", "--sft-weight", "0.1", "--seed", "42"
        )
    } else {
        Write-Host "[SKIP] Adapter already exists: $rpoName" -ForegroundColor Yellow
    }

    Invoke-Step -Gpu "Eval $sftName (640-tok oss50 + exec16, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", $base, "--adapter", $sftName,
        "--suites", "oss50", "exec16", "--batch-size", "4", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $sftName (1024-tok oss50, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", $base, "--adapter", $sftName,
        "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024"
    )
    Invoke-Step -Gpu "Eval $rpoName (640-tok oss50 + exec16, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", $base, "--adapter", $rpoName,
        "--suites", "oss50", "exec16", "--batch-size", "4", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $rpoName (1024-tok oss50, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", $base, "--adapter", $rpoName,
        "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024"
    )
}

function Run-QwenPatchLora {
    param([int]$Seed)
    $sfx = if ($Seed -eq 42) { "" } else { "_s$Seed" }
    $base    = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    $sftName = "P1_patch_sft_15b$sfx"
    $rpoName = "P2_patch_exec_rpo_15b$sfx"
    $dsTag   = "p2_qwen_s$Seed"

    if (-not (Test-Path "paper_study\data\ds_sft_patch_only_v3.jsonl")) {
        Invoke-Step "Build 100% standalone-patch SFT dataset ($dsTag, 0% overlap with exec16)" @(
            "paper_study\build_v3_patch_only.py", "--mode", "sft_ds", "--patch-repeat", "2", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Patch-only SFT dataset ready: ds_sft_patch_only_v3.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$sftName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Dual-LoRA Stage-1 Patch-Only SFT ($sftName, seed=$Seed)" @(
            "paper_study\train_v2_models.py",
            "--kind", "sft",
            "--run-name", $sftName,
            "--base-model", $base,
            "--dataset", "ds_sft_patch_only_v3.jsonl",
            "--epochs", "3", "--lr", "1e-4", "--seed", "$Seed"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $sftName" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\data\ds_v3_patch_rpo_${dsTag}_meta.json")) {
        Invoke-Step -Gpu "Build Patch-Only Live-Exec Self-Play Pairs ($dsTag, K=8, `$0 API, resumable)" @(
            "paper_study\build_v3_patch_only.py",
            "--mode", "rpo_ds",
            "--tag", $dsTag,
            "--base-model", $base,
            "--sft-adapter", $sftName,
            "--k-patch", "8", "--batch-prompts", "2", "--max-pairs-per-task", "2", "--seed", "$Seed"
        )
    } else {
        Write-Host "[CACHE] Patch-only RPO dataset already cached: ds_v3_patch_rpo_$dsTag.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$rpoName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Dual-LoRA Stage-2 Patch-Only Live-Exec RPO ($rpoName, seed=$Seed)" @(
            "paper_study\train_v2_models.py",
            "--kind", "rpo_dpo",
            "--run-name", $rpoName,
            "--base-model", $base,
            "--dataset", "ds_v3_patch_rpo_$dsTag.jsonl",
            "--init-adapter", $sftName,
            "--epochs", "3", "--lr", "5e-5", "--beta", "0.1", "--sft-weight", "0.2", "--seed", "$Seed"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $rpoName" -ForegroundColor Yellow
    }

    Invoke-Step -Gpu "Eval $sftName (exec16 live unit tests)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", $base, "--adapter", $sftName,
        "--suites", "exec16", "--batch-size", "8", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $rpoName (exec16 live unit tests)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", $base, "--adapter", $rpoName,
        "--suites", "exec16", "--batch-size", "8", "--max-new-tokens", "640"
    )
}

function Run-DeepSeekPatchLora {
    $base    = "deepseek-ai/deepseek-coder-1.3b-instruct"
    $sftName = "DP1_deepseek_patch_sft"
    $rpoName = "DP2_deepseek_patch_exec_rpo"
    $dsTag   = "dp2_deepseek_s42"

    if (-not (Test-Path "paper_study\data\ds_sft_patch_only_v3.jsonl")) {
        Invoke-Step "Build 100% standalone-patch SFT dataset ($dsTag, 0% overlap with exec16)" @(
            "paper_study\build_v3_patch_only.py", "--mode", "sft_ds", "--patch-repeat", "2", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Patch-only SFT dataset ready: ds_sft_patch_only_v3.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$sftName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train DeepSeek Dual-LoRA Stage-1 Patch-Only SFT ($sftName)" @(
            "paper_study\train_v2_models.py",
            "--kind", "sft",
            "--run-name", $sftName,
            "--base-model", $base,
            "--dataset", "ds_sft_patch_only_v3.jsonl",
            "--epochs", "3", "--lr", "1e-4", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $sftName" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\data\ds_v3_patch_rpo_${dsTag}_meta.json")) {
        Invoke-Step -Gpu "Build DeepSeek Patch-Only Live-Exec Self-Play Pairs ($dsTag, K=8, batch-prompts=1 for MHA 8GB VRAM)" @(
            "paper_study\build_v3_patch_only.py",
            "--mode", "rpo_ds",
            "--tag", $dsTag,
            "--base-model", $base,
            "--sft-adapter", $sftName,
            "--k-patch", "8", "--batch-prompts", "1", "--max-pairs-per-task", "2", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Patch-only RPO dataset already cached: ds_v3_patch_rpo_$dsTag.jsonl" -ForegroundColor Yellow
    }

    if (-not (Test-Path "paper_study\models\$rpoName\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train DeepSeek Dual-LoRA Stage-2 Patch-Only Live-Exec RPO ($rpoName)" @(
            "paper_study\train_v2_models.py",
            "--kind", "rpo_dpo",
            "--run-name", $rpoName,
            "--base-model", $base,
            "--dataset", "ds_v3_patch_rpo_$dsTag.jsonl",
            "--init-adapter", $sftName,
            "--epochs", "3", "--lr", "5e-5", "--beta", "0.1", "--sft-weight", "0.2", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Adapter already exists: $rpoName" -ForegroundColor Yellow
    }

    Invoke-Step -Gpu "Eval $sftName (exec16 live unit tests, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sftName,
        "--base-model", $base, "--adapter", $sftName,
        "--suites", "exec16", "--batch-size", "4", "--max-new-tokens", "640"
    )
    Invoke-Step -Gpu "Eval $rpoName (exec16 live unit tests, batch=4)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpoName,
        "--base-model", $base, "--adapter", $rpoName,
        "--suites", "exec16", "--batch-size", "4", "--max-new-tokens", "640"
    )
}

switch ($Stage) {
    "status" {
        Invoke-Step "Inspect v3.0 on-disk cache state" @("paper_study\v3_status.py")
    }
    "rescore" {
        Invoke-Step "Re-score ALL saved exec16 JSONLs under hardened v3.0 UTF-8 90s harness ($0)" @("paper_study\rescore_exec16_clean.py")
    }
    "neon_oss50" {
        if (-not $env:GEMINI_API_KEY) {
            throw "Please set `$env:GEMINI_API_KEY before running -Stage neon_oss50"
        }
        Invoke-Step "Evaluate gemini-4-neon on 50 real GitHub OSS repos (oss50)" @(
            "paper_study\eval_v2_all.py",
            "--kind", "gemini",
            "--tag", "A3_gemini4_neon",
            "--gemini-profile", "gemini_neon",
            "--suites", "oss50",
            "--budget-usd", $BudgetUsd,
            "--workers", "3"
        )
    }
    "qwen_m6" {
        Run-QwenM6Seed -Seed 42
    }
    "qwen_m6_seeds" {
        Run-QwenM6Seed -Seed 1337
        Run-QwenM6Seed -Seed 2026
    }
    "deepseek_d6" {
        Run-DeepSeekD6
    }
    "patch_lora" {
        Run-QwenPatchLora -Seed 42
        Run-DeepSeekPatchLora
    }
    "patch_lora_seeds" {
        Run-QwenPatchLora -Seed 1337
        Run-QwenPatchLora -Seed 2026
    }
    "all_gpu" {
        Run-QwenM6Seed -Seed 42
        Run-QwenM6Seed -Seed 1337
        Run-QwenM6Seed -Seed 2026
        Run-DeepSeekD6
        Run-QwenPatchLora -Seed 42
        Run-DeepSeekPatchLora
    }
}

Write-Host "`n[v3.0] Stage '$Stage' COMPLETED cleanly!" -ForegroundColor Green
