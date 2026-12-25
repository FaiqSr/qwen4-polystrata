# AGENTS.md

## Project Overview

Local LLM inference workspace hosting **`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6)** with the **Repair-LoRA permanently merged into `output.weight`**, served through **`simplexai-labs/PolyStrata` (`strata-poly v0.2.20-poly.18`, CUDA 13.0)**.

Target hardware:
- **GPU**: NVIDIA GeForce RTX 2050 Laptop (`GA107`, `sm_86`, 4096 MiB VRAM, ~3786 MiB free, 35W TGP, PCIe ~6.2–6.3 GB/s)
- **CPU**: Intel Core i5-12450H (4 P-cores + 4 E-cores; thermal throttling around ~56s sustained load)
- **RAM**: 14.9 GiB physical + zram/swap

## Directory Structure

| Path | Purpose |
|---|---|
| `run-qwen4-polystrata-server.sh` | Main CLI launcher with presets, context/effort controls, and opt-in tuning flags |
| `polystrata-tui.py` | Zero-dependency Python `curses` TUI launcher with live VRAM/RAM/Swap/port status |
| `PolyStrata/` | Cloned `simplexai-labs/PolyStrata` repo (`terminal/serve/server.py`, `terminal/strata-qwen4-uncensored.json`) |
| `PolyStrata/engine-poly/strata-poly` | Prebuilt CUDA 13 inference binary (`v0.2.20-poly.18`) |
| `PolyStrata/terminal/qwen4-uncensored-v6-tokenizer/tokenizer/` | Extracted Qwen4 v6 tokenizer (`vocab 248320`, `merges 247587`, `pre qwen4`) |
| `PolyStrata/terminal/qwen4-uncensored.prof` | Writable expert profile for VRAM cache selection |
| `Qwen4-35B-A3B-Uncensored-v6/` | **Q2 (`AD-IQ2_XXS`)**: Shard 1 (11 GB, LoRA merged `Q6_K`), **Shard 2 PLE (11 GB — shared with Q3!)**, `Repair-LoRA.gguf` (3.9 MB) |
| `Qwen4-35B-A3B-Uncensored-v6-Q3/` | **Q3 (`AD-IQ3_S`)**: Shard 1 only (19 GB, LoRA merged `Q8_0`); reuses Q2 Shard 2 via `--ple-gguf` |
| `llama-bin-cuda/llama-b13046/` | Holds `libggml-base.so` used for exact C `dequantize`/`quantize` during LoRA merge |

**External runtime dependencies (do not delete):**
- Python 3.12: `/home/faiqsr/.local/share/strata/terminal/current/python/bin/python3`
- CUDA 13 libs: `/home/faiqsr/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13`

## Common Commands

### Start the Server

```bash
# Recommended daily driver (Q2 lossless + anti-CJK + anti-swap boosters)
./run-qwen4-polystrata-server.sh sweet 64k medium

# Interactive TUI launcher
./polystrata-tui.py

# Pure default lossless Q2 (coding / tool calling)
./run-qwen4-polystrata-server.sh lossless 64k medium

# Long-context lossless Q2
./run-qwen4-polystrata-server.sh lossless 128k low

# Best tuned Q3 (AD-IQ3_S, ~5s load, 24.6-28.2 tok/s, tighter RAM)
./run-qwen4-polystrata-server.sh q3fast 64k medium

# Q3 with more desktop RAM headroom (caps experts RAM pool at 6144 MiB)
./run-qwen4-polystrata-server.sh q3fast 64k medium ram6g

# Faster Q2 (slightly lossy via --defer-rank 4)
./run-qwen4-polystrata-server.sh turbo 64k low
```

Server endpoints:
- OpenAI API: `http://127.0.0.1:8080/v1/chat/completions`
- Anthropic API: `http://127.0.0.1:8080/v1/messages`
- Models / health check: `http://127.0.0.1:8080/v1/models`
- Web Monitor: `http://127.0.0.1:8080/`

### Optional Flags & Env Overrides (`run-qwen4-polystrata-server.sh`)

Flags can be passed in any order alongside `[mode] [context] [effort]`:
- **Zero-loss toggles**: `uncached` (`--pool-uncached` / `O_DIRECT`), `ram6g` (`--ram-experts-mib 6144`), `dboost` (`--draft-cache-boost 2.0`), `prefetch` (`--prefill-prefetch`), `radix` (`--radix-prefix`), `latin` (`draft_vocab_latin.bin`), `nocjk` (`script_filter="ban-cjk"`)
- **Lossy / VRAM-saving toggles**: `hotq8` (`--basinkv-hot-quant q8_0`), `denseq40` (`--dense-requant q4_0`, ~10× faster load than `q4_k`), `denseq4` (`q4_k`), `denseq5` (`q5_k`), `cbias` (`--cache-bias 0.3 --cache-bias-from-rank 2`)
- **Model toggle**: `q3` (switches to `AD-IQ3_S` + `--ple-gguf` pointing to Q2 Shard 2)
- **Env overrides**: `PORT`, `HOST`, `MTP_WINDOW`, `PROMPT_BATCH`, `RAM_EXPERTS_MIB`, `THINK_BUDGET`, `THINK_MAX_CODEBLOCKS`, `DENSE_REQUANT`, `CACHE_BIAS`, `DRAFT_BOOST`, `DRY_RUN=1`

## Verification & Testing Commands

Always validate launcher/TUI changes without disrupting an active server on port `8080`:

```bash
# Shell syntax + generated config dry-run
bash -n ./run-qwen4-polystrata-server.sh
DRY_RUN=1 ./run-qwen4-polystrata-server.sh sweet 64k medium
DRY_RUN=1 ./run-qwen4-polystrata-server.sh q3fast 64k medium

# TUI syntax + command builder smoke check
python3 -m py_compile ./polystrata-tui.py
python3 ./polystrata-tui.py --print-default

# Check if port 8080/8081 is occupied and inspect VRAM/RAM
ss -tlnp | grep -E ':8080|:8081' || echo "ports_free"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
free -m | head -n 3
```

When running live tests against a second instance, use `PORT=8081` and stop it on exit. Do **not** kill a user's running server on port `8080` without confirming first.

## Code Style & Constraints

- **Shell scripts**: `#!/usr/bin/env bash` with `set -euo pipefail`, keep arguments order-independent, and keep default `lossless` path safe on 4 GB VRAM.
- **Python**: Use stdlib only in `polystrata-tui.py` (no pip dependencies required). Prefer `/home/faiqsr/.local/share/strata/terminal/current/python/bin/python3` when importing `PolyStrata/terminal` modules (`tools.strata_tokenizer`, `tools.gguf_reader`, `numpy`).
- **Config edits**: Base config lives at `PolyStrata/terminal/strata-qwen4-uncensored.json`. Generated runtime configs go to `/tmp/strata-qwen4-uncensored-*.json`.
- **Keep `script_filter`**: Default config sets `"script_filter": "auto"`; `sweet`/`q3fast`/`max` enforce `"ban-cjk"` via `nocjk` to prevent Mandarin token leakage.

## Critical Gotchas & Troubleshooting

1. **Do NOT delete Q2 Shard 2**: `Qwen4-35B-A3B-Uncensored-v6/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf` (11 GB PLE table) is bit-identical to Q3 Shard 2 and is **shared via `--ple-gguf`**.
2. **Q3 requires `--dense-requant` on 4 GB VRAM**: Without `denseq40`/`denseq4` + `hotq8`, `AD-IQ3_S` fails during inference with `no VRAM for a prompt's buffers (2 MiB more)`. Use `q3fast` (`q4_0`), which loads in ~5s (vs ~46s for `q4_k`).
3. **Avoid stacking lossy flags on Q2**: Combining `denseq4` + `cbias` + `--defer-rank 4` + `low` (`max 64k low`) noticeably degrades coding, instruction following, and hallucination resistance. Prefer `sweet 64k medium`.
4. **Long-context tool-calling limit**: For 2-bit `AD-IQ2_XXS` agentic/edit loops, keep sessions ≤ 25K–35K tokens and prefer `lossless`/`sweet` (above 60K–72K tokens, sparse KV + 2-bit quantization increases edit errors and drops decode to ~11–14 tok/s).
5. **Incompatible tools/quants on this hardware**:
   - `prompt-batch 1536/2048` on Q2 64K: OOM on 4 GB VRAM (`1024` is the safe peak for ≤128K; launcher auto-drops to `768` above 128K).
   - `--leviathan --stochastic-mtp` and `--mtp-window 6` tested slower than `--mtp-window 4` on this setup.
   - `jesdga95/basalt` requires Blackwell (`sm_120+`), not Ampere (`sm_86`).
   - `zagitta/gpu-unlock` does not support `GA107` (`10de:25ad`) and offers negligible benefit on quantized GGUF / PCIe-bound MoE.
6. **Logs**: Engine logs are written to `PolyStrata/terminal/strata-qwen4-uncensored.log`.
7. **Known benchmark baselines** (RTX 2050 4 GB, i5-12450H, 14.9 GiB RAM):
   - **Q2 (`sweet 64k medium`)**: load 6s, prefill 408–502 tok/s, decode 25–39 tok/s, 6-test accuracy **4.33/5** (0 CJK leaks, 100% coding pass)
   - **Q3 (`q3fast 64k medium`)**: load 5–11s, prefill ~144 tok/s (PCIe-bound on 14.3 GiB experts), decode 24.6–28.2 tok/s, 6-test accuracy **4.50/5** (0 CJK leaks, stronger anti-hallucination, 100% coding pass)
