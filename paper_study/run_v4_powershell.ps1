<#
.SYNOPSIS
  Defensive TDS v4.0.0 Local PowerShell Experiment Runner (Option 2 + Plan C Full Spec).

.DESCRIPTION
  Runs all v4.0.0 experiments sequentially on a single 8 GB consumer GPU (NVIDIA RTX 2070 Max-Q)
  with strict hardware consistency, UTF-8 hardening, incremental JSONL resume, and exact USD budget cap:
    - Stage `status`:       Live dashboard (`v4_status.py`)
    - Stage `invariants`:   Verify `exec80` 0/80 vulnerable & 80/80 reference + 0% train32 overlap ($0)
    - Stage `exec80_local`: Evaluate 8 core local models (`M0, M1, M5, M6, D0, D5, D6, B1`) on `exec80` ($0, ~57m)
    - Stage `egr2_local`:   Run EGR-2 2-Turn Compiler Self-Repair on `M0, M6, D0, D6, B1` ($0, ~25m)
    - Stage `m7_d7`:        Train & eval Token-Normalized KL-Anchored RPO (`M7` 3-seed + `D7`) on `oss50`+`exec80`+`EGR-2` ($0, ~2.1h)
    - Stage `qwen3b`:       Train & eval 3B 4-bit QLoRA (`Q3`: `Qwen2.5-Coder-3B-Instruct`) Base/SFT/RPO on `oss50`+`exec80`+`EGR-2` ($0, ~2.0h)
    - Stage `exec80_cloud`: Evaluate all 4 cloud tiers (`A1, A2, U1, A3`) on `exec80` (~$2.58, ~89m, needs $env:GEMINI_API_KEY)
    - Stage `judge_v4`:     Run 6 v4.0 blind LLM-as-a-Judge matchups (~$0.28, ~2m, needs $env:GEMINI_API_KEY)
    - Stage `all_local`:    Sequential overnight GPU run (`invariants -> exec80_local -> egr2_local -> m7_d7 -> qwen3b`, $0 API)
    - Stage `all_cloud`:    Sequential cloud run (`exec80_cloud -> judge_v4`, ~$2.86 API)

.EXAMPLE
  .\paper_study\run_v4_powershell.ps1 -Stage status
  .\paper_study\run_v4_powershell.ps1 -Stage all_local
  $env:GEMINI_API_KEY = "YOUR_PROGCONS_KEY"
  .\paper_study\run_v4_powershell.ps1 -Stage all_cloud -BudgetUsd "12.00"
#>

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("status", "invariants", "exec80_local", "egr2_local", "m7_d7", "qwen3b", "exec80_cloud", "judge_v4", "all_local", "all_cloud")]
    [string]$Stage,
    [string]$BudgetUsd = "12.00"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_XET = "1"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PyApi = Join-Path $Root ".venv\Scripts\python.exe"
$PyGpu = Join-Path $Root ".venv-dpo\Scripts\python.exe"
if (-not (Test-Path $PyApi)) { throw "API venv Python not found: $PyApi" }
if (-not (Test-Path $PyGpu)) { throw "GPU venv Python not found: $PyGpu" }

# Load GEMINI_API_KEY from local .env if present (overrides stale system env var without echoing secret)
$DotEnv = Join-Path $Root ".env"
if (Test-Path $DotEnv) {
    foreach ($line in Get-Content $DotEnv -Encoding UTF8) {
        if ($line -match '^\s*GEMINI_API_KEY\s*=\s*(.+?)\s*$') {
            $val = $Matches[1].Trim().Trim('"').Trim("'")
            if ($val) {
                $env:GEMINI_API_KEY = $val
                Write-Host "[v4.0] Loaded GEMINI_API_KEY from .env (suffix=...$($val.Substring([Math]::Max(0, $val.Length - 4))))" -ForegroundColor Yellow
            }
        }
    }
}

$script:OllamaProc = $null
function Ensure-OllamaRunning {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
        return
    } catch { }
    $ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
    if (-not $ollamaExe) { throw "Ollama executable not found on PATH." }
    Write-Host "[v4.0] Starting local Ollama daemon for B1_ollama_7b..." -ForegroundColor Yellow
    $script:OllamaProc = Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
            Write-Host "[v4.0] Ollama daemon ready." -ForegroundColor Green
            return
        } catch { }
    }
    throw "Ollama daemon did not respond on 127.0.0.1:11434 within 10s."
}

function Stop-OllamaIfStarted {
    if ($script:OllamaProc -and -not $script:OllamaProc.HasExited) {
        Write-Host "[v4.0] Stopping temporary Ollama daemon to free GPU VRAM..." -ForegroundColor Yellow
        Stop-Process -Id $script:OllamaProc.Id -Force -ErrorAction SilentlyContinue
        $script:OllamaProc = $null
        Start-Sleep -Seconds 2
    }
}

function Invoke-Step {
    param([string]$Label, [string[]]$ArgsList, [switch]$Gpu)
    $Exe = if ($Gpu) { $PyGpu } else { $PyApi }
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "[v4.0] $Label" -ForegroundColor Cyan
    Write-Host "CMD: $Exe $($ArgsList -join ' ')" -ForegroundColor DarkGray
    Write-Host "============================================================" -ForegroundColor Cyan
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit=$LASTEXITCODE): $Label"
    }
}

function Run-Invariants {
    Invoke-Step "Verify exec80 invariants (0/80 vuln, 80/80 ref, 0% overlap)" @("paper_study\exec80_bench.py")
}

function Test-OllamaModelInstalled {
    param([string]$ModelName)
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
        foreach ($m in $resp.models) {
            if ($m.name -eq $ModelName) { return $true }
        }
    } catch { }
    return $false
}

function Run-Exec80Local {
    $qwenModels = @(
        @{ tag = "M0_base_15b"; adapter = "" },
        @{ tag = "M1_sft_15b"; adapter = "M1_sft_15b" },
        @{ tag = "M5_selfplay_exec_dpo_15b"; adapter = "M5_selfplay_exec_dpo_15b" },
        @{ tag = "M6_multitask_rpo_15b"; adapter = "M6_multitask_rpo_15b" }
    )
    foreach ($m in $qwenModels) {
        $args = @("paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $m.tag, "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--batch-size", "8")
        if ($m.adapter) { $args += @("--adapter", $m.adapter) }
        Invoke-Step -Gpu "exec80 local: $($m.tag)" $args
    }

    $dsModels = @(
        @{ tag = "D0_deepseek_base"; adapter = "" },
        @{ tag = "D5_deepseek_iter_exec_dpo"; adapter = "D5_deepseek_iter_exec_dpo" },
        @{ tag = "D6_deepseek_multitask_rpo"; adapter = "D6_deepseek_multitask_rpo" }
    )
    foreach ($m in $dsModels) {
        $args = @("paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $m.tag, "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct", "--batch-size", "4")
        if ($m.adapter) { $args += @("--adapter", $m.adapter) }
        Invoke-Step -Gpu "exec80 local: $($m.tag)" $args
    }

    Ensure-OllamaRunning
    try {
        if (Test-OllamaModelInstalled "qwen2.5:7b-instruct") {
            Invoke-Step "exec80 Ollama 7B: B1_ollama_7b" @(
                "paper_study\eval_v4_exec80.py", "--kind", "ollama", "--tag", "B1_ollama_7b", "--ollama-model", "qwen2.5:7b-instruct"
            )
        } else {
            Write-Host "[SKIP] Ollama model qwen2.5:7b-instruct not installed locally; run 'ollama pull qwen2.5:7b-instruct' outside sandbox to include B1." -ForegroundColor Yellow
        }
    } finally {
        Stop-OllamaIfStarted
    }
}

function Run-Egr2Local {
    Invoke-Step -Gpu "EGR-2 on exec80: M0_base_15b" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", "M0_base_15b",
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--batch-size", "8", "--egr2"
    )
    Invoke-Step -Gpu "EGR-2 on exec80: M6_multitask_rpo_15b" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", "M6_multitask_rpo_15b",
        "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", "M6_multitask_rpo_15b", "--batch-size", "8", "--egr2"
    )
    Invoke-Step -Gpu "EGR-2 on exec80: D0_deepseek_base" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", "D0_deepseek_base",
        "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct", "--batch-size", "4", "--egr2"
    )
    Invoke-Step -Gpu "EGR-2 on exec80: D6_deepseek_multitask_rpo" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", "D6_deepseek_multitask_rpo",
        "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct", "--adapter", "D6_deepseek_multitask_rpo", "--batch-size", "4", "--egr2"
    )
    Ensure-OllamaRunning
    try {
        if (Test-OllamaModelInstalled "qwen2.5:7b-instruct") {
            Invoke-Step "EGR-2 on exec80: B1_ollama_7b" @(
                "paper_study\eval_v4_exec80.py", "--kind", "ollama", "--tag", "B1_ollama_7b", "--ollama-model", "qwen2.5:7b-instruct", "--egr2"
            )
        } else {
            Write-Host "[SKIP] Ollama model qwen2.5:7b-instruct not installed locally; skipping B1 EGR-2." -ForegroundColor Yellow
        }
    } finally {
        Stop-OllamaIfStarted
    }
}

function Run-M7D7 {
    # Controlled ablation: exact same Stage-1 M6_sft* & ds_v3_dual_m6_qwen_s* pairs, switching ONLY RPO loss -> sigmoid_norm (beta=2.0, sft_weight=0.2)
    foreach ($Seed in @(42, 1337, 2026)) {
        $sfx = if ($Seed -eq 42) { "" } else { "_s$Seed" }
        $sftName = "M6_multitask_sft_15b$sfx"
        $m7Name  = "M7_toknorm_rpo_15b$sfx"
        $dsFile  = "ds_v3_dual_m6_qwen_s$Seed.jsonl"

        if (-not (Test-Path "paper_study\models\$m7Name\adapter_model.safetensors")) {
            Invoke-Step -Gpu "Train M7 Token-Normalized KL-Anchored RPO ($m7Name, seed=$Seed)" @(
                "paper_study\train_v2_models.py",
                "--kind", "rpo_dpo", "--run-name", $m7Name,
                "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                "--dataset", $dsFile, "--init-adapter", $sftName,
                "--epochs", "2", "--lr", "5e-5", "--beta", "2.0", "--sft-weight", "0.2",
                "--loss-mode", "sigmoid_norm", "--seed", "$Seed"
            )
        } else {
            Write-Host "[CACHE] Adapter exists: $m7Name" -ForegroundColor Yellow
        }

        Invoke-Step -Gpu "Eval $m7Name on oss50 (1024-tok)" @(
            "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $m7Name,
            "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $m7Name,
            "--suites", "oss50", "--batch-size", "8", "--max-new-tokens", "1024", "--suffix", "_1024"
        )
        $eArgs = @("paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $m7Name,
                   "--base-model", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "--adapter", $m7Name, "--batch-size", "8")
        if ($Seed -eq 42) { $eArgs += "--egr2" }
        Invoke-Step -Gpu "Eval $m7Name on exec80$(if ($Seed -eq 42) { ' + EGR-2' })" $eArgs
    }

    # DeepSeek D7 Token-Normalized KL-Anchored RPO
    $d7Name = "D7_deepseek_toknorm_rpo"
    if (-not (Test-Path "paper_study\models\$d7Name\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train D7 DeepSeek Token-Normalized KL-Anchored RPO" @(
            "paper_study\train_v2_models.py",
            "--kind", "rpo_dpo", "--run-name", $d7Name,
            "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct",
            "--dataset", "ds_v3_dual_d6_deepseek_s42.jsonl", "--init-adapter", "D6_deepseek_multitask_sft",
            "--epochs", "2", "--lr", "5e-5", "--beta", "2.0", "--sft-weight", "0.2",
            "--loss-mode", "sigmoid_norm", "--seed", "42"
        )
    } else {
        Write-Host "[CACHE] Adapter exists: $d7Name" -ForegroundColor Yellow
    }
    Invoke-Step -Gpu "Eval $d7Name on oss50 (1024-tok)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $d7Name,
        "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct", "--adapter", $d7Name,
        "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024"
    )
    Invoke-Step -Gpu "Eval $d7Name on exec80 + EGR-2" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $d7Name,
        "--base-model", "deepseek-ai/deepseek-coder-1.3b-instruct", "--adapter", $d7Name, "--batch-size", "4", "--egr2"
    )
}

function Run-Qwen3B {
    $base3b = "Qwen/Qwen2.5-Coder-3B-Instruct"
    $sft3b  = "Q3_qwen3b_sft"
    $rpo3b  = "Q3_qwen3b_toknorm_rpo"

    # Base 3B eval (4-bit NF4 on 8 GB GPU)
    Invoke-Step -Gpu "Eval Q3_qwen3b_base on oss50 (1024-tok, 4-bit)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", "Q3_qwen3b_base",
        "--base-model", $base3b, "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024", "--qlora-4bit"
    )
    Invoke-Step -Gpu "Eval Q3_qwen3b_base on exec80 + EGR-2 (4-bit)" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", "Q3_qwen3b_base",
        "--base-model", $base3b, "--batch-size", "4", "--qlora-4bit", "--egr2"
    )

    # Stage-1 Multi-Task QLoRA SFT
    if (-not (Test-Path "paper_study\models\$sft3b\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Q3_qwen3b_sft (4-bit QLoRA)" @(
            "paper_study\train_v2_models.py", "--kind", "sft", "--run-name", $sft3b,
            "--base-model", $base3b, "--dataset", "ds_sft_multitask_v3.jsonl",
            "--epochs", "2", "--lr", "2e-4", "--seed", "42", "--qlora-4bit"
        )
    } else {
        Write-Host "[CACHE] Adapter exists: $sft3b" -ForegroundColor Yellow
    }

    Invoke-Step -Gpu "Eval Q3_qwen3b_sft on oss50 (1024-tok, 4-bit)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $sft3b,
        "--base-model", $base3b, "--adapter", $sft3b, "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024", "--qlora-4bit"
    )
    Invoke-Step -Gpu "Eval Q3_qwen3b_sft on exec80 (4-bit)" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $sft3b,
        "--base-model", $base3b, "--adapter", $sft3b, "--batch-size", "4", "--qlora-4bit"
    )

    # On-policy dual self-play rollouts from Q3_sft (4-bit)
    if (-not (Test-Path "paper_study\data\ds_v3_dual_q3_s42_meta.json")) {
        Invoke-Step -Gpu "Build Dual-Exec Self-Play Rollouts for Q3 3B (4-bit, `$0 API)" @(
            "paper_study\build_v3_dual_selfplay.py", "--tag", "q3_s42",
            "--base-model", $base3b, "--sft-adapter", $sft3b,
            "--k-review", "3", "--k-patch", "4", "--batch-prompts", "2", "--seed", "42", "--qlora-4bit"
        )
    } else {
        Write-Host "[CACHE] Self-play dataset ready: ds_v3_dual_q3_s42.jsonl" -ForegroundColor Yellow
    }

    # Stage-2 Token-Normalized KL-Anchored RPO (4-bit QLoRA)
    if (-not (Test-Path "paper_study\models\$rpo3b\adapter_model.safetensors")) {
        Invoke-Step -Gpu "Train Q3_qwen3b_toknorm_rpo (4-bit QLoRA)" @(
            "paper_study\train_v2_models.py", "--kind", "rpo_dpo", "--run-name", $rpo3b,
            "--base-model", $base3b, "--dataset", "ds_v3_dual_q3_s42.jsonl", "--init-adapter", $sft3b,
            "--epochs", "2", "--lr", "5e-5", "--beta", "2.0", "--sft-weight", "0.2",
            "--loss-mode", "sigmoid_norm", "--seed", "42", "--qlora-4bit"
        )
    } else {
        Write-Host "[CACHE] Adapter exists: $rpo3b" -ForegroundColor Yellow
    }

    Invoke-Step -Gpu "Eval Q3_qwen3b_toknorm_rpo on oss50 (1024-tok, 4-bit)" @(
        "paper_study\eval_v2_all.py", "--kind", "local", "--tag", $rpo3b,
        "--base-model", $base3b, "--adapter", $rpo3b, "--suites", "oss50", "--batch-size", "4", "--max-new-tokens", "1024", "--suffix", "_1024", "--qlora-4bit"
    )
    Invoke-Step -Gpu "Eval Q3_qwen3b_toknorm_rpo on exec80 + EGR-2 (4-bit)" @(
        "paper_study\eval_v4_exec80.py", "--kind", "local", "--tag", $rpo3b,
        "--base-model", $base3b, "--adapter", $rpo3b, "--batch-size", "4", "--qlora-4bit", "--egr2"
    )
}

function Run-Exec80Cloud {
    if (-not $env:GEMINI_API_KEY) { throw "Set `$env:GEMINI_API_KEY before running exec80_cloud!" }
    $tiers = @(
        @{ tag = "A2_gemini38_flash"; profile = "gemini_38_flash" },
        @{ tag = "U1_frontier_hydrogen"; profile = "gemini_hydrogen" },
        @{ tag = "A3_gemini4_neon"; profile = "gemini_neon" },
        @{ tag = "A1_gemma4_26b_free"; profile = "gemma4_26b_free" }
    )
    foreach ($t in $tiers) {
        Invoke-Step "exec80 Cloud: $($t.tag) ($($t.profile))" @(
            "paper_study\eval_v4_exec80.py", "--kind", "gemini", "--tag", $t.tag,
            "--gemini-profile", $t.profile, "--budget-usd", $BudgetUsd
        )
    }
}

function Run-JudgeV4 {
    if (-not $env:GEMINI_API_KEY) { throw "Set `$env:GEMINI_API_KEY before running judge_v4!" }
    Invoke-Step "Blind LLM Judge v4.0 (6 matchups, ~`$0.28)" @(
        "paper_study\blind_judge_v2.py",
        "--budget-usd", $BudgetUsd, "--workers", "4",
        "--pairs",
        "M7_toknorm_rpo_15b_1024:M6_multitask_rpo_15b_1024",
        "M7_toknorm_rpo_15b_1024:M5_selfplay_exec_dpo_15b_1024",
        "M7_toknorm_rpo_15b_1024:B1_ollama_7b",
        "D7_deepseek_toknorm_rpo_1024:D6_deepseek_multitask_rpo_1024",
        "Q3_qwen3b_toknorm_rpo_1024:M6_multitask_rpo_15b_1024",
        "Q3_qwen3b_toknorm_rpo_1024:B1_ollama_7b"
    )
}

switch ($Stage) {
    "status"       { Invoke-Step "v4.0.0 Status Dashboard" @("paper_study\v4_status.py") }
    "invariants"   { Run-Invariants }
    "exec80_local" { Run-Exec80Local }
    "egr2_local"   { Run-Egr2Local }
    "m7_d7"        { Run-M7D7 }
    "qwen3b"       { Run-Qwen3B }
    "exec80_cloud" { Run-Exec80Cloud }
    "judge_v4"     { Run-JudgeV4 }
    "all_local"    { Run-Invariants; Run-Exec80Local; Run-Egr2Local; Run-M7D7; Run-Qwen3B; Invoke-Step "Final Local Status" @("paper_study\v4_status.py") }
    "all_cloud"    { Run-Exec80Cloud; Run-JudgeV4; Invoke-Step "Final Cloud Status" @("paper_study\v4_status.py") }
}
