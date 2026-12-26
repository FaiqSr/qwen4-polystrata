#!/usr/bin/env bash
set -euo pipefail

# PolyStrata (strata-poly) server launcher for Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS v6 + Repair-LoRA
# Flexible usage (mode, context size, effort, and optional speed flags can be in any order):
#   ./run-qwen4-polystrata-server.sh                     # lossless 64k low (budget 1024)
#   ./run-qwen4-polystrata-server.sh sweet 64k medium    # BEST balance: near-max speed + full accuracy + no CJK leak
#   ./run-qwen4-polystrata-server.sh xs 64k medium       # Q2 AD-IQ2_XS (mid-tier between XXS and IQ3_S, reuses Shard 2)
#   ./run-qwen4-polystrata-server.sh q3fast 64k medium   # BEST Q3 preset (10x faster load 4.6s, +48% decode, +64% prefill)
#   ./run-qwen4-polystrata-server.sh lossless 64k medium # recommended for coding/tool-calling
#   ./run-qwen4-polystrata-server.sh lossless 128k low   # long context, 100% lossless
#   ./run-qwen4-polystrata-server.sh turbo 64k low       # faster (defer-rank 4, slightly lossy)
#   ./run-qwen4-polystrata-server.sh max 64k low         # max t/s (turbo + denseq4 + hotq8 + dboost + cbias + uncached + ram6g)
#   ./run-qwen4-polystrata-server.sh nodraft 128k off    # no MTP, 128k, thinking OFF
#
# Optional toggle flags (combine with any mode):
#   uncached   bypass OS page cache (--pool-uncached, reduces swap pressure)
#   ram6g      cap CPU expert RAM pool at 6144 MiB (leaves more RAM for desktop/browser)
#   dboost     prioritize MTP draft experts in VRAM (--draft-cache-boost 2.0)
#   prefetch   async page prefetch for prefill (--prefill-prefetch)
#   radix      dynamic Radix prefix checkpointing (--radix-prefix)
#   latin      use Latin-only draft vocab (smaller/faster draft head, reduces CJK drafts)
#   nocjk      strictly block CJK characters via script_filter="ban-cjk"
#   q2xs       use AD-IQ2_XS v6 + Repair-LoRA (reuses Q2 Shard 2 PLE via --ple-gguf)
#   q3         use AD-IQ3_S v6 + Repair-LoRA (reuses Q2 Shard 2 PLE via --ple-gguf)
#   hotq8      compress BasinKV GPU hot-slab to q8_0 (--basinkv-hot-quant q8_0)
#   kvacc      high-accuracy BasinKV (int8 KV, quest idx, resident 4096, cap 16, hotq8)
#   nvfp4kv    EXACT QSA KV in RAM via --kv nvfp4 --kv-block-cache (replaces BasinKV; best 40K+ accuracy + speed)
#   pbias      short-delta prefill cache bias (--prefill-cache-bias 0.5 --prefill-cache-bias-max 256)
#   denseq5    requant dense weights to q5_k (--dense-requant q5_k)
#   denseq4    requant dense weights to q4_k (--dense-requant q4_k)
#   denseq40   requant dense weights to q4_0 (--dense-requant q4_0, 10x faster load)
#   cbias      bias tail slots k>=2 toward VRAM experts (--cache-bias 0.3 --cache-bias-from-rank 2)
#
# Optional env overrides:
#   PORT=8080 HOST=127.0.0.1 MTP_WINDOW=4 PROMPT_BATCH=1024 RAM_EXPERTS_MIB=6144
#   THINK_BUDGET=512 THINK_MAX_CODEBLOCKS=0 DENSE_REQUANT=q4_0 CACHE_BIAS=0.3 DRAFT_BOOST=2.0
#   DEFAULT_TEMP=0.2 PRESERVE_THINKING=0 SHARED_PREFIX_MIB=512 STRATA_IO_THREADS=32

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
MTP_WINDOW="${MTP_WINDOW:-}"
PROMPT_BATCH="${PROMPT_BATCH:-}"
RAM_EXPERTS_MIB="${RAM_EXPERTS_MIB:-}"
THINK_BUDGET="${THINK_BUDGET:-}"
THINK_MAX_CODEBLOCKS="${THINK_MAX_CODEBLOCKS:-}"
DENSE_REQUANT="${DENSE_REQUANT:-}"
CACHE_BIAS="${CACHE_BIAS:-}"
DRAFT_BOOST="${DRAFT_BOOST:-}"
DEFAULT_TEMP="${DEFAULT_TEMP:-0.2}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.9}"
REP_PENALTY="${REP_PENALTY:-1.05}"
PRESERVE_THINKING="${PRESERVE_THINKING:-0}"
SHARED_PREFIX_MIB="${SHARED_PREFIX_MIB:-512}"
SHARED_PREFIX_DIR="${SHARED_PREFIX_DIR:-${HOME}/.cache/polystrata/shared-prefix}"
DRY_RUN="${DRY_RUN:-0}"

MODE="lossless"
CTX_TOKENS="65536"
CTX_LABEL="64k"
EFFORT="low"
OPT_FLAGS=()

for arg in "$@"; do
  lower="${arg,,}"
  case "${lower}" in
    turbo|nodraft|lossless|sweet|sweetacc|xs|xsfast|xsacc|q3ram6g|q3fast|q3acc|max)
      MODE="${lower}"
      ;;
    uncached|ram6g|dboost|prefetch|radix|latin|nocjk|hotq8|kvacc|nvfp4kv|pbias|denseq5|denseq4|denseq40|cbias|q2xs|q3)
      OPT_FLAGS+=("${lower}")
      ;;
    off|nothink|none)
      EFFORT="off"
      ;;
    low|med|medium|high|xhigh|max)
      case "${lower}" in
        med) EFFORT="medium" ;;
        max) EFFORT="xhigh" ;;
        *) EFFORT="${lower}" ;;
      esac
      ;;
    *k)
      num="${lower%k}"
      if [[ "${num}" =~ ^[0-9]+$ ]] && (( num >= 4 && num <= 256 )); then
        CTX_TOKENS="$(( num * 1024 ))"
        CTX_LABEL="${num}k"
      else
        echo "Invalid context size: ${arg} (use e.g. 32k, 64k, 96k, 128k)" >&2
        exit 2
      fi
      ;;
    *)
      if [[ "${lower}" =~ ^[0-9]+$ ]] && (( lower >= 4096 && lower <= 262144 )); then
        CTX_TOKENS="${lower}"
        CTX_LABEL="${lower}"
      else
        echo "Unknown argument: ${arg}" >&2
        echo "Usage: $0 [lossless|turbo|nodraft] [32k|64k|96k|128k|<tokens>] [off|low|medium|high|xhigh]" >&2
        exit 2
      fi
      ;;
  esac
done

POLY_DIR="/home/faiqsr/Documents/LLM/PolyStrata/terminal"
PY_BIN="/home/faiqsr/.local/share/strata/terminal/current/python/bin/python3"
CUDA_LIB_DIR="/home/faiqsr/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13"
BASE_CFG="${POLY_DIR}/strata-qwen4-uncensored.json"
RUN_CFG="/tmp/strata-qwen4-uncensored-${MODE}-${CTX_LABEL}-${EFFORT}.json"

OPT_FLAGS_STR="$(IFS=,; echo "${OPT_FLAGS[*]}")"
mkdir -p "${SHARED_PREFIX_DIR}"
"${PY_BIN}" - "${BASE_CFG}" "${RUN_CFG}" "${MODE}" "${CTX_TOKENS}" "${PORT}" "${MTP_WINDOW}" "${EFFORT}" "${THINK_BUDGET}" "${THINK_MAX_CODEBLOCKS}" "${PROMPT_BATCH}" "${RAM_EXPERTS_MIB}" "${DENSE_REQUANT}" "${CACHE_BIAS}" "${DRAFT_BOOST}" "${OPT_FLAGS_STR}" "${DEFAULT_TEMP}" "${DEFAULT_TOP_P}" "${REP_PENALTY}" "${PRESERVE_THINKING}" "${SHARED_PREFIX_MIB}" "${SHARED_PREFIX_DIR}" <<'PY'
import json, sys
(src, dst, mode, ctx_tokens, port, mtp_win, effort, think_budget, think_max_cb,
 prompt_batch, ram_experts_mib, dense_requant, cache_bias, draft_boost, opt_flags_str,
 default_temp, default_top_p, rep_penalty, preserve_thinking, shared_prefix_mib, shared_prefix_dir) = sys.argv[1:]
opt_flags = {f for f in opt_flags_str.split(",") if f}
cfg = json.load(open(src))
cfg["port"] = int(port)
args = list(cfg["args"])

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
# Measured zero-loss VRAM & RAM efficiency wins on RTX 2050 4 GB + 15 GiB RAM:
# --snap-dtype bf16 frees ~63 MiB VRAM (+21..38 experts); --checkpoint-dtype bf16 halves checkpoint RAM.
set_opt("--snap-dtype", "bf16")
set_opt("--checkpoint-dtype", "bf16")

if prompt_batch:
    set_opt("--prompt-batch", int(prompt_batch))
elif int(ctx_tokens) > 131072:
    # Above 128k on 4 GB VRAM, step down prompt-batch to avoid prompt-buffer OOM
    set_opt("--prompt-batch", 768)

if mtp_win:
    set_opt("--mtp-window", int(mtp_win))

if mode == "turbo":
    set_opt("--defer-rank", "4")
elif mode == "sweet":
    # Pure lossless accuracy + all zero-loss speed/anti-swap/anti-CJK boosters
    opt_flags.update({"uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "sweetacc":
    # Q2 + Exact QSA KV (nvfp4 block-cache 2048) + denseq40 (+325 VRAM experts, +23% decode, 40K+ accuracy)
    opt_flags.update({"nvfp4kv", "denseq40", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "xs":
    # Mid-tier Q2 (AD-IQ2_XS) + all zero-loss speed/anti-swap/anti-CJK boosters (6G RAM cap)
    opt_flags.update({"q2xs", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
elif mode == "xsfast":
    # Mid-tier Q2 (AD-IQ2_XS) with 7.5G RAM pool to minimize O_DIRECT SSD spill
    opt_flags.update({"q2xs", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 7680)
elif mode == "xsacc":
    # Mid-tier Q2 (AD-IQ2_XS) + Exact QSA KV (nvfp4 block-cache 2048) + denseq40 (39 t/s @12K, 0 RAM pressure)
    opt_flags.update({"q2xs", "nvfp4kv", "denseq40", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 7680)
elif mode == "q3ram6g":
    # Tuned Q3 (AD-IQ3_S) capped at 6G RAM for desktop/browser headroom
    opt_flags.update({"q3", "denseq40", "hotq8", "uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--vram-reserve-mib", 384)
    set_opt("--stage-ahead", 256)
    if not prompt_batch:
        set_opt("--prompt-batch", 512)
elif mode == "q3fast":
    # Tuned Q3 (AD-IQ3_S): 4.6s load (q4_0), +64% prefill, +48% decode, no defer-rank
    opt_flags.update({"q3", "denseq40", "hotq8", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"})
    set_opt("--ram-experts-mib", 8192)
    set_opt("--vram-reserve-mib", 384)
    set_opt("--stage-ahead", 256)
    if not prompt_batch:
        set_opt("--prompt-batch", 512)
elif mode == "q3acc":
    # Tuned Q3 (AD-IQ3_S) + Exact QSA KV (nvfp4 block-cache 1024) for 40K+ debugging & tool-calling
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

# Optional poly.18 speed / memory toggles (all opt-in)
if "q2xs" in opt_flags:
    set_opt("--model", "/home/faiqsr/Documents/LLM/models/qwen4-v6-xs/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf")
    set_opt("--ple-gguf", "/home/faiqsr/Documents/LLM/models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf")
    cfg["model_name"] = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"
if "q3" in opt_flags:
    set_opt("--model", "/home/faiqsr/Documents/LLM/models/qwen4-v6-q3/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf")
    set_opt("--ple-gguf", "/home/faiqsr/Documents/LLM/models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf")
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
    set_opt("--draft-vocab-file", "/home/faiqsr/Documents/LLM/PolyStrata/terminal/data/draft_vocab_latin.bin")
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
    # Exact QSA KV in pinned RAM (5.8 KB/tok) with GPU block cache; mutually exclusive with --basinkv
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

# Persistent shared-prefix cache + warm_start (persists static system prompt across new sessions/restarts)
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

# Effort + hard reasoning_budget_tokens mapping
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
json.dump(cfg, open(dst, "w"), indent=2)
PY

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN config written to ${RUN_CFG}:"
  cat "${RUN_CFG}"
  exit 0
fi

export LD_LIBRARY_PATH="${CUDA_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export STRATA_IO_THREADS="${STRATA_IO_THREADS:-32}"
export STRATA_CACHE_MESSAGE_BOUNDARY="${STRATA_CACHE_MESSAGE_BOUNDARY:-1}"
export STRATA_NATIVE_THINK_BUDGET_TAIL_MAX="${STRATA_NATIVE_THINK_BUDGET_TAIL_MAX:-256}"
export STRATA_THINK_BUDGET_GRACE_TOKENS="${STRATA_THINK_BUDGET_GRACE_TOKENS:-200}"
cd "${POLY_DIR}"
echo "Starting PolyStrata server (${MODE}${OPT_FLAGS_STR:+ +${OPT_FLAGS_STR}}, context=${CTX_LABEL}/${CTX_TOKENS}, effort=${EFFORT}) on http://${HOST}:${PORT} ..."
exec "${PY_BIN}" -m serve.server --engine strata --config "${RUN_CFG}" --host "${HOST}" --port "${PORT}"
