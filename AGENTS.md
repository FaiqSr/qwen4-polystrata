# AGENTS.md

## Project Overview

Local **Linux-only** LLM inference workspace hosting **`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6)** with the **Repair-LoRA permanently merged into `output.weight`**, served through **`simplexai-labs/PolyStrata` (`strata-poly v0.2.20-poly.18`, CUDA 13.0)**.

Target hardware:
- **GPU**: NVIDIA GeForce RTX 2050 Laptop (`GA107`, `sm_86`, 4096 MiB VRAM, ~3786 MiB free, 35–55W power limit, PCIe ~6.1–6.3 GB/s)
- **CPU**: Intel Core i5-12450H (4 P-cores + 4 E-cores; thermal throttling around ~56s sustained load)
- **RAM**: 14.9 GiB physical + zram/swap

## Directory Structure

| Path | Purpose |
|---|---|
| `Makefile` | Build, install symlink (`~/.local/bin/polystrata-tui`), and run launcher/TUI checks (`make check`) |
| `run-qwen4-polystrata-server.sh` | Main Linux CLI launcher (12 presets, context/effort controls, sampling & cache defaults) |
| `src/polystrata-tui.c` | Zero-dependency native C TUI + live monitor + categorized download manager with order-independent LoRA auto-merge |
| `scripts/merge-repair-lora.py` | Standalone exact C `Q6_K`/`Q8_0` Repair-LoRA merger using `libggml-base.so` (writes `.lora-merged` markers) |
| `doc/SETUP.md` | Full step-by-step Linux setup guide from scratch |
| `doc/BENCHMARKS.md` | Hardware profile, A/B tuning matrices (Q2/XS/Q3 + Exact QSA `nvfp4` KV), and accuracy results |
| `PolyStrata/` | Cloned `simplexai-labs/PolyStrata` repo (`terminal/serve/server.py`, `terminal/strata-qwen4-uncensored.json`) |
| `PolyStrata/engine-poly/strata-poly` | Prebuilt CUDA 13 inference binary (`v0.2.20-poly.18`) |
| `PolyStrata/terminal/qwen4-uncensored-v6-tokenizer/tokenizer/` | Extracted Qwen4 v6 tokenizer (`vocab 248320`, `merges 247587`, `pre qwen4`) |
| `PolyStrata/terminal/qwen4-uncensored.prof` | Writable expert profile for VRAM cache selection (auto-saved on serve/exit) |
| `models/qwen4-v6-q2/` | **Q2 (`AD-IQ2_XXS`)**: Shard 1 (11 GB, LoRA merged `Q6_K` + `.lora-merged`), **Shard 2 PLE (11 GB — shared with XS & Q3!)**, `Repair-LoRA.gguf` (3.9 MB) |
| `models/qwen4-v6-xs/` | **Q2_XS (`AD-IQ2_XS`)**: Shard 1 only (12 GB, LoRA merged `Q6_K` + `.lora-merged`); reuses Q2 Shard 2 via `--ple-gguf` |
| `models/qwen4-v6-q3/` | **Q3 (`AD-IQ3_S`)**: Shard 1 only (19 GB, LoRA merged `Q8_0` + `.lora-merged`); reuses Q2 Shard 2 via `--ple-gguf` |
| `llama-bin-cuda/llama-b13046/` | Holds `libggml-base.so` used for exact C `dequantize`/`quantize` during LoRA merge |

**External runtime dependencies (do not delete):**
- Python 3.12: `/home/faiqsr/.local/share/strata/terminal/current/python/bin/python3`
- CUDA 13 libs: `/home/faiqsr/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13`

## Common Commands

### Start the Server

```bash
# Recommended for agentic coding (Q2_XS + Exact QSA nvfp4 KV + denseq40)
./run-qwen4-polystrata-server.sh xsacc 64k medium

# Interactive TUI launcher
polystrata-tui

# Fastest Q2 with Exact QSA nvfp4 KV + denseq40
./run-qwen4-polystrata-server.sh sweetacc 64k medium

# Daily lossless Q2 (6G RAM pool, safe for browser)
./run-qwen4-polystrata-server.sh sweet 64k medium

# Highest accuracy Q3 for heavy 40K+ debugging (Exact QSA nvfp4 KV blk=1024)
./run-qwen4-polystrata-server.sh q3acc 64k medium

# Q3 with more desktop RAM headroom (6G RAM pool)
./run-qwen4-polystrata-server.sh q3ram6g 64k medium

# Tuned Q3 with BasinKV (8G RAM pool)
./run-qwen4-polystrata-server.sh q3fast 64k medium
```

Server endpoints:
- OpenAI API: `http://127.0.0.1:8080/v1/chat/completions`
- Anthropic API: `http://127.0.0.1:8080/v1/messages`
- Models / health check: `http://127.0.0.1:8080/v1/models`
- Web Monitor: `http://127.0.0.1:8080/`

### Presets, Flags & Env Overrides (`run-qwen4-polystrata-server.sh`)

- **12 Presets**: `sweet`, `sweetacc`, `xs`, `xsfast`, `xsacc`, `q3ram6g`, `q3fast`, `q3acc`, `lossless`, `turbo`, `max`, `nodraft`
- **Zero-loss toggles**: `uncached`, `ram6g`, `dboost`, `prefetch`, `radix`, `latin`, `nocjk`
- **KV / accuracy toggles**: `hotq8` (`--basinkv-hot-quant q8_0`), `kvacc` (BasinKV `int8` + `quest` + `res=4096` + `cap=16`), `nvfp4kv` (Exact QSA `nvfp4` block-cache; replaces BasinKV)
- **Lossy / VRAM-saving toggles**: `denseq40` (`q4_0`), `denseq4` (`q4_k`), `denseq5` (`q5_k`), `pbias` (`--prefill-cache-bias 0.5 --prefill-cache-bias-max 256`), `cbias` (`--cache-bias 0.3 --cache-bias-from-rank 2`)
- **Model toggles**: `q2xs` (`AD-IQ2_XS`), `q3` (`AD-IQ3_S`)
- **Automatic defaults** (applied by launcher): `--snap-dtype bf16`, `--checkpoint-dtype bf16`, `--shared-prefix-mib 512` + `warm_start: true`, `preserve_thinking: false`, `thinking_max_codeblocks: 0`, `sampling: {temperature: 0.2, top_p: 0.9, repetition_penalty: 1.05, penalty_last_n: 128}`, `STRATA_IO_THREADS=32`, `STRATA_CACHE_MESSAGE_BOUNDARY=1`, `STRATA_NATIVE_THINK_BUDGET_TAIL_MAX=256`, `STRATA_THINK_BUDGET_GRACE_TOKENS=200`.
- **Env overrides**: `PORT`, `HOST`, `MTP_WINDOW`, `PROMPT_BATCH`, `RAM_EXPERTS_MIB`, `THINK_BUDGET`, `THINK_MAX_CODEBLOCKS`, `DENSE_REQUANT`, `CACHE_BIAS`, `DRAFT_BOOST`, `DEFAULT_TEMP`, `DEFAULT_TOP_P`, `REP_PENALTY`, `PRESERVE_THINKING`, `SHARED_PREFIX_MIB`, `SHARED_PREFIX_DIR`, `DRY_RUN=1`.

## Verification & Testing Commands

Always validate launcher/TUI changes without disrupting an active server on port `8080`:

```bash
# Build/install TUI + run all dry-run and smoke checks
make install && make check

# Check if port 8080/8081 is occupied and inspect VRAM/RAM
ss -tlnp | grep -E ':8080|:8081' || echo "ports_free"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
free -m | head -n 3
```

When running live tests against a second instance, use `PORT=8081` and stop it on exit. Do **not** kill a user's running server on port `8080` without confirming first.

## Code Style & Constraints

- **Shell scripts**: `#!/usr/bin/env bash` with `set -euo pipefail`, keep arguments order-independent, and keep default `lossless` path safe on 4 GB VRAM.
- **C TUI**: Use POSIX `termios` + ANSI escape codes only in `src/polystrata-tui.c` (no `ncurses` or external library dependencies). Rebuild atomically (`gcc ... -o polystrata-tui.new && mv -f polystrata-tui.new polystrata-tui`) if a server TUI instance is currently running.
- **Config edits**: Base config lives at `PolyStrata/terminal/strata-qwen4-uncensored.json`. Generated runtime configs go to `/tmp/strata-qwen4-uncensored-*.json`.
- **Keep `script_filter`**: Default config sets `"script_filter": "auto"`; tuned presets enforce `"ban-cjk"` via `nocjk`.
- **LoRA merge guard**: Never re-merge a Shard 1 file that already has a `.lora-merged` sidecar marker; `scripts/merge-repair-lora.py` enforces this automatically.

## Critical Gotchas & Troubleshooting

1. **Do NOT delete Q2 Shard 2**: `models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf` (10.73 GiB PLE table) is bit-identical across tiers and **shared by Q2, Q2_XS, and Q3 via `--ple-gguf`**.
2. **Q3 requires `--dense-requant` on 4 GB VRAM**: Without `denseq40`/`denseq4`, `AD-IQ3_S` fails during inference with `no VRAM for a prompt's buffers`. Use `q3ram6g`, `q3fast`, or `q3acc` (`q4_0`, ~4–5s load).
3. **Avoid stacking lossy flags on Q2**: Combining `denseq4` + `cbias` + `--defer-rank 4` + `low` (`max 64k low`) degrades coding and hallucination resistance.
4. **BasinKV vs Exact QSA `nvfp4` KV**: Aggressive `BasinKV` (`wht_int4`/`sphere`/`res=2048`/`cap=8`) degrades 40K+ tool-calling on 2-bit models. Prefer `sweetacc` / `xsacc` / `q3acc` (`--kv nvfp4 --kv-block-cache`). Note `--kv nvfp4` is mutually exclusive with `--basinkv`.
5. **Local patch in nested `PolyStrata/` repo**: `PolyStrata/terminal/serve/server.py` has a local thinking-budget grace-window patch (`STRATA_THINK_BUDGET_GRACE_TOKENS`), which lives in the nested `PolyStrata` git repo (not tracked in the root repo).
6. **Rejected flags/tools on this hardware**:
   - `prompt-batch 1536/2048` on Q2 64K: OOM on 4 GB VRAM (`1024` is the safe peak for ≤128K; auto-drops to `768` above 128K).
   - `--kv q8_0 --kv-block-cache 1024` without `denseq40`: OOM on 4 GB VRAM.
   - `--kv nvfp4 --kv-block-cache 4096`: slower than `2048` (loses 95 VRAM experts).
   - `STRATA_POLY_WARM_PIN_MIB=512`: severe decode regression on `AD-IQ2_XS` (`22.6 → 10.62 tok/s`).
   - `STRATA_IO_THREADS=64`: slower than `32` (`25.70` vs `27.26 tok/s`).
   - `--leviathan --stochastic-mtp` and `--mtp-window 6`: slower than `--mtp-window 4`.
   - `jesdga95/basalt` (Blackwell `sm_120+` only) and `zagitta/gpu-unlock` (`GA107` unsupported).
7. **Logs**: Engine logs are written to `PolyStrata/terminal/strata-qwen4-uncensored.log`.
8. **Known benchmark baselines** (RTX 2050 4 GB, i5-12450H, 14.9 GiB RAM):
   - **Q2 (`sweet` / `sweetacc`)**: `sweet` load 1.1–6s, prefill 400–502 tok/s, decode 26–39 tok/s (4.33/5); `sweetacc` (`nvfp4` + `q4_0`) load 3.5s, prefill 413 tok/s, decode 29.3 tok/s (+23% vs baseline, 1,179 VRAM experts).
   - **Q2_XS (`xsacc 64k medium`)**: load 4.0s (live serve ready 10.5s), prefill 285–367 tok/s, decode 35.9–39.5 tok/s, 1,064 VRAM experts, 0 RAM pressure @12K, coding & tool-call live PASS 100%.
   - **Q3 (`q3fast` / `q3acc`)**: load 3.8–11s, prefill ~136–156 tok/s, decode 21.0–28.2 tok/s, 4.50/5 accuracy, 0 CJK leaks.
