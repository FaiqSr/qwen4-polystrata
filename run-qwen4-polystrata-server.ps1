# PolyStrata (strata-poly) Windows launcher for Qwen4-35B-A3B-Uncensored v6 + Repair-LoRA
# Mirrors run-qwen4-polystrata-server.sh (modes, contexts, efforts, flags, env overrides).
#
# Usage (PowerShell, arguments can be in any order):
#   .\run-qwen4-polystrata-server.ps1                       # lossless 64k low
#   .\run-qwen4-polystrata-server.ps1 sweet 64k medium      # Q2 daily driver (6G RAM)
#   .\run-qwen4-polystrata-server.ps1 sweetacc 64k medium   # Q2 Exact QSA nvfp4 KV + denseq40
#   .\run-qwen4-polystrata-server.ps1 xs 64k medium         # Q2_XS (6G RAM)
#   .\run-qwen4-polystrata-server.ps1 xsfast 64k medium     # Q2_XS (7.5G RAM)
#   .\run-qwen4-polystrata-server.ps1 xsacc 64k medium      # Q2_XS Exact QSA nvfp4 KV + denseq40 (agentic)
#   .\run-qwen4-polystrata-server.ps1 q3ram6g 64k medium    # Q3 hemat RAM (6G)
#   .\run-qwen4-polystrata-server.ps1 q3fast 64k medium     # Q3 tuned (8G RAM, q4_0)
#   .\run-qwen4-polystrata-server.ps1 q3acc 64k medium      # Q3 Exact QSA nvfp4 KV (blk=1024)
#   $env:DRY_RUN='1'; .\run-qwen4-polystrata-server.ps1 xsacc 64k medium
#
# Optional env overrides:
#   PORT, HOST, MTP_WINDOW, PROMPT_BATCH, RAM_EXPERTS_MIB, THINK_BUDGET,
#   THINK_MAX_CODEBLOCKS, DENSE_REQUANT, CACHE_BIAS, DRAFT_BOOST,
#   DEFAULT_TEMP, DEFAULT_TOP_P, REP_PENALTY, PRESERVE_THINKING,
#   SHARED_PREFIX_MIB, SHARED_PREFIX_DIR, STRATA_IO_THREADS,
#   STRATA_CACHE_MESSAGE_BOUNDARY, STRATA_NATIVE_THINK_BUDGET_TAIL_MAX,
#   STRATA_THINK_BUDGET_GRACE_TOKENS, PY_BIN, CUDA_LIB_DIR, DRY_RUN

[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$LauncherArgs
)

$ErrorActionPreference = "Stop"

$RootDir = $PSScriptRoot
$PolyDir = Join-Path $RootDir "PolyStrata\terminal"
$BaseCfg = Join-Path $PolyDir "strata-qwen4-uncensored.json"

function Get-EnvOrDefault([string]$Name, [string]$DefaultVal) {
    $val = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrEmpty($val)) { return $DefaultVal }
    return $val
}

# Locate Python 3 (override with $env:PY_BIN)
$PyBin = Get-EnvOrDefault "PY_BIN" ""
if (-not $PyBin) {
    $pyCandidates = @(
        (Join-Path $env:LOCALAPPDATA "strata\terminal\current\python\python.exe"),
        (Join-Path $env:USERPROFILE ".local\share\strata\terminal\current\python\python.exe")
    )
    foreach ($c in $pyCandidates) {
        if ($c -and (Test-Path $c)) { $PyBin = $c; break }
    }
    if (-not $PyBin) {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $cmd) { $cmd = Get-Command python3 -ErrorAction SilentlyContinue }
        if ($cmd) { $PyBin = $cmd.Source }
    }
}
if (-not $PyBin) {
    throw "Python 3 tidak ditemukan. Set `$env:PY_BIN ke path python.exe."
}

# Locate CUDA 13 DLL directory (optional override with $env:CUDA_LIB_DIR)
$CudaLibDir = Get-EnvOrDefault "CUDA_LIB_DIR" ""
if (-not $CudaLibDir) {
    $cudaRoot = Join-Path $env:LOCALAPPDATA "strata\components\shapes\q4_lite\engine"
    if (Test-Path $cudaRoot) {
        $found = Get-ChildItem -Path $cudaRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($found) { $CudaLibDir = $found.FullName }
    }
}

$Port               = Get-EnvOrDefault "PORT" "8080"
$HostAddr           = Get-EnvOrDefault "HOST" "127.0.0.1"
$MtpWindow          = Get-EnvOrDefault "MTP_WINDOW" ""
$PromptBatch        = Get-EnvOrDefault "PROMPT_BATCH" ""
$RamExpertsMib      = Get-EnvOrDefault "RAM_EXPERTS_MIB" ""
$ThinkBudget        = Get-EnvOrDefault "THINK_BUDGET" ""
$ThinkMaxCodeblocks = Get-EnvOrDefault "THINK_MAX_CODEBLOCKS" ""
$DenseRequant       = Get-EnvOrDefault "DENSE_REQUANT" ""
$CacheBias          = Get-EnvOrDefault "CACHE_BIAS" ""
$DraftBoost         = Get-EnvOrDefault "DRAFT_BOOST" ""
$DefaultTemp        = Get-EnvOrDefault "DEFAULT_TEMP" "0.2"
$DefaultTopP        = Get-EnvOrDefault "DEFAULT_TOP_P" "0.9"
$RepPenalty         = Get-EnvOrDefault "REP_PENALTY" "1.05"
$PreserveThinking   = Get-EnvOrDefault "PRESERVE_THINKING" "0"
$SharedPrefixMib    = Get-EnvOrDefault "SHARED_PREFIX_MIB" "512"
$SharedPrefixDir    = Get-EnvOrDefault "SHARED_PREFIX_DIR" (Join-Path $env:LOCALAPPDATA "polystrata\shared-prefix")
$DryRun             = Get-EnvOrDefault "DRY_RUN" "0"

$Mode      = "lossless"
$CtxTokens = 65536
$CtxLabel  = "64k"
$Effort    = "low"
$OptFlags  = New-Object System.Collections.Generic.List[string]

$ValidModes = @("turbo","nodraft","lossless","sweet","sweetacc","xs","xsfast","xsacc","q3ram6g","q3fast","q3acc","max")
$ValidFlags = @("uncached","ram6g","dboost","prefetch","radix","latin","nocjk","hotq8","kvacc","nvfp4kv","pbias","denseq5","denseq4","denseq40","cbias","q2xs","q3")

foreach ($arg in $LauncherArgs) {
    $lower = $arg.ToLowerInvariant()
    if ($ValidModes -contains $lower) {
        $Mode = $lower
    } elseif ($ValidFlags -contains $lower) {
        $OptFlags.Add($lower)
    } elseif ($lower -in @("off","nothink","none")) {
        $Effort = "off"
    } elseif ($lower -in @("low","med","medium","high","xhigh")) {
        $Effort = if ($lower -eq "med") { "medium" } else { $lower }
    } elseif ($lower -match '^([0-9]+)k$') {
        $num = [int]$Matches[1]
        if ($num -ge 4 -and $num -le 256) {
            $CtxTokens = $num * 1024
            $CtxLabel  = "${num}k"
        } else {
            throw "Invalid context size: $arg (use e.g. 32k, 64k, 96k, 128k)"
        }
    } elseif ($lower -match '^[0-9]+$') {
        $num = [int]$lower
        if ($num -ge 4096 -and $num -le 262144) {
            $CtxTokens = $num
            $CtxLabel  = "$num"
        } else {
            throw "Invalid context token count: $arg (4096..262144)"
        }
    } else {
        throw "Unknown argument: $arg"
    }
}

$RunCfg = Join-Path $env:TEMP "strata-qwen4-uncensored-$Mode-$CtxLabel-$Effort.json"
if ([int]$SharedPrefixMib -gt 0) {
    New-Item -ItemType Directory -Force -Path $SharedPrefixDir | Out-Null
}

$OptFlagsStr = ($OptFlags -join ",")

$PyScript = @'
import json, os, sys

(src, dst, root_dir, mode, ctx_tokens, port, mtp_win, effort, think_budget, think_max_cb,
 prompt_batch, ram_experts_mib, dense_requant, cache_bias, draft_boost, opt_flags_str,
 default_temp, default_top_p, rep_penalty, preserve_thinking, shared_prefix_mib, shared_prefix_dir) = sys.argv[1:]

opt_flags = {f for f in opt_flags_str.split(",") if f}
cfg = json.load(open(src, encoding="utf-8"))
cfg["port"] = int(port)
args = list(cfg.get("args", []))

def set_opt(flag, val):
    if flag in args:
        args[args.index(flag) + 1] = str(val)
    else:
        args.extend([flag, str(val)])

def set_flag(flag):
    if flag not in args:
        args.append(flag)

def del_opt(flag, has_val=True):
    if flag in args:
        i = args.index(flag)
        del args[i : i + (2 if has_val else 1)]

set_opt("--max-context", int(ctx_tokens))
set_opt("--snap-dtype", "bf16")
set_opt("--checkpoint-dtype", "bf16")

if prompt_batch:
    set_opt("--prompt-batch", int(prompt_batch))
elif int(ctx_tokens) > 131072:
    set_opt("--prompt-batch", 768)

if mtp_win:
    set_opt("--mtp-window", int(mtp_win))

if mode == "turbo":
    set_opt("--defer-rank", "4")
elif mode == "sweet":
    opt_flags.update({"uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "sweetacc":
    opt_flags.update({"nvfp4kv", "denseq40", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "xs":
    opt_flags.update({"q2xs", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "xsfast":
    opt_flags.update({"q2xs", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 7680)
elif mode == "xsacc":
    opt_flags.update({"q2xs", "nvfp4kv", "denseq40", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 7680)
elif mode == "q3ram6g":
    opt_flags.update({"q3", "denseq40", "hotq8", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--vram-reserve-mib", 384)
    set_opt("--stage-ahead", 256)
    if not prompt_batch:
        set_opt("--prompt-batch", 512)
elif mode == "q3fast":
    opt_flags.update({"q3", "denseq40", "hotq8", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 8192)
    set_opt("--vram-reserve-mib", 384)
    set_opt("--stage-ahead", 256)
    if not prompt_batch:
        set_opt("--prompt-batch", 512)
elif mode == "q3acc":
    opt_flags.update({"q3", "denseq40", "nvfp4kv", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 8192)
    set_opt("--vram-reserve-mib", 384)
    set_opt("--stage-ahead", 256)
    if not prompt_batch:
        set_opt("--prompt-batch", 512)
elif mode == "max":
    set_opt("--defer-rank", "4")
    opt_flags.update({"hotq8", "denseq4", "dboost", "cbias", "prefetch", "uncached", "ram6g", "nocjk"})
elif mode == "nodraft":
    del_opt("--draft-head-q4", has_val=False)
    del_opt("--draft-vocab-file", has_val=True)
    del_opt("--mtp-window", has_val=True)
    args.extend(["--no-draft", "--lookup", "0", "--window", "1"])
    cfg["drafting"] = "off"

models_dir = os.path.join(root_dir, "models")
ple_path = os.path.join(models_dir, "qwen4-v6-q2", "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf")
latin_vocab = os.path.join(root_dir, "PolyStrata", "terminal", "data", "draft_vocab_latin.bin")

if "q2xs" in opt_flags:
    set_opt("--model", os.path.join(models_dir, "qwen4-v6-xs", "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"))
    set_opt("--ple-gguf", ple_path)
    cfg["model_name"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"
if "q3" in opt_flags:
    set_opt("--model", os.path.join(models_dir, "qwen4-v6-q3", "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"))
    set_opt("--ple-gguf", ple_path)
    cfg["model_name"] = "Qwen4-35B-A3B-Uncensored-AD-IQ3_S"
if "uncached" in opt_flags:
    set_flag("--pool-uncached")
if "ram6g" in opt_flags:
    set_opt("--ram-experts-mib", 6144)
if ram_experts_mib:
    set_opt("--ram-experts-mib", int(ram_experts_mib))
if "dboost" in opt_flags:
    set_opt("--draft-cache-boost", "2.0")
if draft_boost:
    set_opt("--draft-cache-boost", str(draft_boost))
if "prefetch" in opt_flags:
    set_flag("--prefill-prefetch")
if "radix" in opt_flags:
    set_flag("--radix-prefix")
if "latin" in opt_flags and "--draft-vocab-file" in args:
    set_opt("--draft-vocab-file", latin_vocab)
if "nocjk" in opt_flags:
    cfg["script_filter"] = "ban-cjk"
if "hotq8" in opt_flags:
    set_opt("--basinkv-hot-quant", "q8_0")
if "kvacc" in opt_flags:
    set_opt("--basinkv-kv-quant", "int8")
    set_opt("--basinkv-index", "quest")
    set_opt("--basinkv-resident", "4096")
    set_opt("--basinkv-cap", "16")
    set_opt("--basinkv-hot-quant", "q8_0")
if "nvfp4kv" in opt_flags:
    del_opt("--basinkv", has_val=False)
    for bk in ("--basinkv-index", "--basinkv-kv-quant", "--basinkv-resident", "--basinkv-cap", "--basinkv-hot-quant"):
        del_opt(bk, has_val=True)
    blk_n = "1024" if "q3" in opt_flags else "2048"
    set_opt("--kv", "nvfp4")
    set_opt("--kv-block-cache", blk_n)
    set_opt("--kv-block-stage-above", "0")
if "pbias" in opt_flags:
    set_opt("--prefill-cache-bias", "0.5")
    set_opt("--prefill-cache-bias-max", "256")

if int(shared_prefix_mib) > 0:
    set_opt("--shared-prefix-mib", int(shared_prefix_mib))
    set_opt("--shared-prefix-dir", shared_prefix_dir)
    cfg["warm_start"] = True
    if "--basinkv" in args:
        set_flag("--basinkv-paged")

if "denseq5" in opt_flags:
    set_opt("--dense-requant", "q5_k")
if "denseq4" in opt_flags:
    set_opt("--dense-requant", "q4_k")
if "denseq40" in opt_flags:
    set_opt("--dense-requant", "q4_0")
if dense_requant:
    set_opt("--dense-requant", str(dense_requant))
if "cbias" in opt_flags:
    set_opt("--cache-bias", "0.3")
    set_opt("--cache-bias-from-rank", "2")
if cache_bias:
    set_opt("--cache-bias", str(cache_bias))
    if "--cache-bias-from-rank" not in args:
        set_opt("--cache-bias-from-rank", "2")

effort_map = {
    "off":    ("off",   "off", 0,    "on_request"),
    "low":    ("low",   "on",  1024, "model"),
    "medium": ("high",  "on",  2048, "model"),
    "high":   ("high",  "on",  4096, "model"),
    "xhigh":  ("xhigh", "on",  0,    "model"),
}
eff_val, think_val, default_budget, anth_mode = effort_map[effort]
cfg["effort"] = eff_val
cfg["reasoning_effort"] = eff_val
cfg["thinking"] = think_val
cfg["anthropic_thinking"] = anth_mode
cfg["reasoning_budget_tokens"] = int(think_budget) if think_budget else default_budget
cfg["thinking_max_codeblocks"] = int(think_max_cb) if think_max_cb else 0
cfg["preserve_thinking"] = (preserve_thinking == "1")

sampling = {}
if default_temp and float(default_temp) > 0:
    sampling["temperature"] = float(default_temp)
    if default_top_p:
        sampling["top_p"] = float(default_top_p)
if rep_penalty and float(rep_penalty) > 1.0:
    sampling["repetition_penalty"] = float(rep_penalty)
    sampling["penalty_last_n"] = 128
if sampling:
    cfg["sampling"] = sampling

cfg["args"] = args
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=2)
'@

$PyScript | & $PyBin - `
    $BaseCfg $RunCfg $RootDir $Mode $CtxTokens $Port $MtpWindow $Effort $ThinkBudget $ThinkMaxCodeblocks `
    $PromptBatch $RamExpertsMib $DenseRequant $CacheBias $DraftBoost $OptFlagsStr `
    $DefaultTemp $DefaultTopP $RepPenalty $PreserveThinking $SharedPrefixMib $SharedPrefixDir

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($DryRun -eq "1") {
    Write-Host "DRY_RUN config written to ${RunCfg}:"
    Get-Content $RunCfg
    exit 0
}

if ($CudaLibDir) {
    $env:PATH = "$CudaLibDir;$env:PATH"
}
$env:STRATA_IO_THREADS = Get-EnvOrDefault "STRATA_IO_THREADS" "32"
$env:STRATA_CACHE_MESSAGE_BOUNDARY = Get-EnvOrDefault "STRATA_CACHE_MESSAGE_BOUNDARY" "1"
$env:STRATA_NATIVE_THINK_BUDGET_TAIL_MAX = Get-EnvOrDefault "STRATA_NATIVE_THINK_BUDGET_TAIL_MAX" "256"
$env:STRATA_THINK_BUDGET_GRACE_TOKENS = Get-EnvOrDefault "STRATA_THINK_BUDGET_GRACE_TOKENS" "200"

Write-Host "Starting PolyStrata server ($Mode, context=$CtxLabel/$CtxTokens, effort=$Effort) on http://${HostAddr}:${Port} ..."
Push-Location $PolyDir
try {
    & $PyBin -m serve.server --engine strata --config $RunCfg --host $HostAddr --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
