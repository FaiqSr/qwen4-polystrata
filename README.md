# Qwen4-35B-A3B Uncensored on PolyStrata

Local Linux inference workspace for running **`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6)** with the **Repair-LoRA permanently merged into `output.weight`**, served via **`simplexai-labs/PolyStrata` (`strata-poly v0.2.20-poly.18`, CUDA 13.0)**.

Tuned for an **NVIDIA GeForce RTX 2050 Laptop (4 GB VRAM, PCIe ~6.3 GB/s)**, **Intel Core i5-12450H**, and **14.9 GiB RAM**—running a 35B MoE model locally with zero cloud dependency.

## Highlights

- **Three ready-to-run quantizations** (`AD-IQ2_XXS`, `AD-IQ2_XS`, and `AD-IQ3_S`), all with `Repair-LoRA.gguf` merged permanently (zero runtime VRAM or speed overhead).
- **Shared PLE table** — `Q2_XS` and `Q3` reuse `Q2`'s 10.73 GiB Shard 2 via `--ple-gguf`, saving ~21.5 GiB of disk space.
- **Exact QSA `nvfp4` KV block-cache** (`sweetacc`, `xsacc`, `q3acc`) — replaces approximate `BasinKV` with the model's native QSA indexer in pinned RAM (`5.8 KB/tok`), pairing with `--dense-requant q4_0` for more VRAM experts and stronger 40K+ tool-calling accuracy.
- **Zero-loss defaults across all presets** — `--snap-dtype bf16`, `--checkpoint-dtype bf16`, `STRATA_IO_THREADS=32`, `STRATA_CACHE_MESSAGE_BOUNDARY=1`, persistent `--shared-prefix-dir` + `warm_start`, `preserve_thinking: false`, default sampling fallback (`temp=0.2`, `top_p=0.9`, `repetition_penalty=1.05`), and thinking grace window (`STRATA_THINK_BUDGET_GRACE_TOKENS=200`).
- **Native C TUI with live monitor & auto-merge** — `polystrata-tui` shows live sparklines (Prefill delta, Decode, Input, Output), dynamic preset details, categorized model downloads (`m`), and order-independent automatic `Repair-LoRA` merging (`scripts/merge-repair-lora.py`).
- **OpenAI & Anthropic compatible API** with built-in web monitor and XGrammar constrained decoding.

## Benchmarks

Measured on RTX 2050 4 GB · i5-12450H · 14.9 GiB RAM (see [doc/BENCHMARKS.md](doc/BENCHMARKS.md) for full A/B matrices):

| Preset | Quant | Load | Prefill | Decode | Notes |
|---|---|---:|---:|---:|---|
| **`xsacc 64k medium`** | `AD-IQ2_XS` (`nvfp4` + `q4_0`) | **4.0 s** | **285–367 tok/s** | **35.9–39.5 tok/s** | **Recommended for agentic coding** (1,064 VRAM experts, 0 RAM pressure @12K) |
| **`sweetacc 64k medium`** | `AD-IQ2_XXS` (`nvfp4` + `q4_0`) | **3.5 s** | **413 tok/s** | **29.3 tok/s** | Fastest Q2 with Exact QSA KV (1,179 VRAM experts, 44.4% hit) |
| `sweet 64k medium` | `AD-IQ2_XXS` (lossless) | **1.1–6 s** | **400–502 tok/s** | **26–39 tok/s** | Daily chat/coding, 4.33/5 accuracy, 0/6 CJK leaks |
| `q3fast 64k medium` | `AD-IQ3_S` (`q4_0` + `hotq8`) | **4.9–11 s** | ~138–156 tok/s | **24.6–28.2 tok/s** | 4.50/5 accuracy, stronger anti-hallucination, 0/6 CJK leaks |
| **`q3acc 64k medium`** | `AD-IQ3_S` (`nvfp4 blk=1024`) | **3.8 s** | ~136 tok/s | ~21.0 tok/s | Highest accuracy for heavy 40K+ debugging |

## Quick Start

> [!TIP]
> Setting up on a fresh Linux machine? Follow the complete step-by-step guide in [doc/SETUP.md](doc/SETUP.md).

### Setup with an AI Agent

Paste this prompt into your coding agent (OpenCode, Claude Code, Codex, Hermes, etc.) after cloning this repo:

```text
Read AGENTS.md and doc/SETUP.md in this repository, then set up the full Linux Qwen4-35B-A3B PolyStrata environment step by step:

1. Check prerequisites: Linux x86_64, NVIDIA GPU with CUDA 13 driver (`nvidia-smi`), free disk space, RAM, and system tools (`git`, `gcc`, `make`, `curl`, `aria2c`, `python3`). Tell me what is missing before installing.
2. Check if the repo path differs from `/home/faiqsr/Documents/LLM`. If so, update `LLM_ROOT` in `src/polystrata-tui.c` and the hardcoded paths in `run-qwen4-polystrata-server.sh` (and `scripts/merge-repair-lora.py` if needed) to match the current directory.
3. Ensure `PolyStrata/` (`strata-poly` CUDA 13, Qwen4 v6 tokenizer, `strata-qwen4-uncensored.json`, writable `qwen4-uncensored.prof`), the Strata Python/CUDA runtime under `~/.local/share/strata/`, and `llama-bin-cuda/llama-b13046/libggml-base.so` are installed.
4. Build and verify the TUI and launcher with `make install && make check`.
5. Ask me which model tier(s) to download (`Q2 AD-IQ2_XXS`, `Q2 AD-IQ2_XS`, and/or `Q3 AD-IQ3_S`), then download the required shared files (`AD-IQ2_XXS-00002-of-00002.gguf` PLE table + `Repair-LoRA.gguf`) and the chosen Shard 1 file(s) using `aria2c -x 16 -s 16 -c` (or `curl -C -`).
6. Merge `Repair-LoRA.gguf` permanently into each downloaded Shard 1 via `scripts/merge-repair-lora.py` (never double-merge if a `.lora-merged` marker already exists).
7. Verify with `polystrata-tui --list-models` and a `DRY_RUN=1 ./run-qwen4-polystrata-server.sh xsacc 64k medium` (or `sweet` / `q3acc` matching what I chose), then start the server on a free port and confirm `http://127.0.0.1:8080/v1/models` responds cleanly.
8. Summarize what was installed, disk space used, and the exact command to launch the server or `polystrata-tui`.
```

### Interactive TUI

```bash
polystrata-tui
```

Built from `src/polystrata-tui.c` (`make install`) with zero external dependencies and symlinked to `~/.local/bin/polystrata-tui`.
- Shows live VRAM, RAM, swap, and port `8080` status plus a live **Info** description for the highlighted preset.
- Press **`m`** to open the categorized **Download Model Manager** (`Enter` downloads + auto-merges `Repair-LoRA` regardless of download order; **`g`** triggers manual merge; shows `[LoRA✓]` / `[LoRA?]`).
- Live monitor tracks real delta prefill speed, decode speed, input/output tokens, expert cache hit %, and recent server events (`[l]` toggle raw/compact log, `[r]` refresh hardware, `[q]` stop server).

### CLI Launcher

Arguments can be passed in **any order**:

```bash
# Recommended for OpenCode / Hermes agentic coding (Q2_XS + Exact QSA nvfp4 KV + denseq40)
./run-qwen4-polystrata-server.sh xsacc 64k medium

# Fastest Q2 with Exact QSA nvfp4 KV + denseq40
./run-qwen4-polystrata-server.sh sweetacc 64k medium

# Daily lossless Q2 (6G RAM pool, safe for browser)
./run-qwen4-polystrata-server.sh sweet 64k medium

# Highest accuracy for heavy 40K+ debugging (Q3 + Exact QSA nvfp4 KV)
./run-qwen4-polystrata-server.sh q3acc 64k medium

# Q3 with extra browser RAM headroom (6G RAM pool)
./run-qwen4-polystrata-server.sh q3ram6g 64k medium

# Pure default lossless Q2
./run-qwen4-polystrata-server.sh lossless 64k medium
```

Once ready, the server exposes:

| Service | URL |
|---|---|
| OpenAI Chat Completions | `http://127.0.0.1:8080/v1/chat/completions` |
| Anthropic Messages | `http://127.0.0.1:8080/v1/messages` |
| Models / Health Check | `http://127.0.0.1:8080/v1/models` |
| Web Monitor | `http://127.0.0.1:8080/` |

## Presets & Options

### Presets (12)

| Model | Hemat RAM (`6G`) | Kencang | Akurasi 40K+ (`Exact QSA nvfp4`) |
|---|---|---|---|
| **Q2 `AD-IQ2_XXS`** | `sweet` | `sweet` / `turbo` / `max` | `sweetacc` (`6144 MiB`, `blk=2048`) |
| **Q2 `AD-IQ2_XS`** | `xs` | `xsfast` (`7680 MiB`) | `xsacc` (`7680 MiB`, `blk=2048`) |
| **Q3 `AD-IQ3_S`** | `q3ram6g` | `q3fast` (`8192 MiB`) | `q3acc` (`8192 MiB`, `blk=1024`) |

Classic Q2 presets: `lossless` (base defaults), `turbo` (`--defer-rank 4`), `max` (lossy speed preset), `nodraft` (disables MTP draft head).

### Optional Toggle Flags

Combine with any mode, context (`32k`–`200k`), and effort (`off`, `low`, `medium`, `high`, `xhigh`):

- **Zero-loss**: `uncached`, `ram6g`, `dboost`, `prefetch`, `radix`, `latin`, `nocjk`
- **KV / accuracy**: `hotq8` (`--basinkv-hot-quant q8_0`), `kvacc` (BasinKV `int8` + `quest` + `res=4096` + `cap=16`), `nvfp4kv` (Exact QSA `nvfp4` block-cache; replaces BasinKV)
- **VRAM-saving / lossy**: `denseq40` (`q4_0`), `denseq4` (`q4_k`), `denseq5` (`q5_k`), `pbias` (`--prefill-cache-bias 0.5 --prefill-cache-bias-max 256`), `cbias` (`--cache-bias 0.3 --cache-bias-from-rank 2`)
- **Model selectors**: `q2xs` (`AD-IQ2_XS`), `q3` (`AD-IQ3_S`)

### Environment Overrides

```bash
PORT=8081 DRY_RUN=1 ./run-qwen4-polystrata-server.sh xsacc 64k medium
```

Supported variables: `PORT`, `HOST`, `MTP_WINDOW`, `PROMPT_BATCH`, `RAM_EXPERTS_MIB`, `THINK_BUDGET`, `THINK_MAX_CODEBLOCKS`, `DENSE_REQUANT`, `CACHE_BIAS`, `DRAFT_BOOST`, `DEFAULT_TEMP` (default `0.2`), `DEFAULT_TOP_P` (default `0.9`), `REP_PENALTY` (default `1.05`), `PRESERVE_THINKING` (default `0`), `SHARED_PREFIX_MIB` (default `512`), `SHARED_PREFIX_DIR`, `STRATA_IO_THREADS` (default `32`), `STRATA_CACHE_MESSAGE_BOUNDARY` (default `1`), `STRATA_NATIVE_THINK_BUDGET_TAIL_MAX` (default `256`), `STRATA_THINK_BUDGET_GRACE_TOKENS` (default `200`), `DRY_RUN`.

## Workspace Layout

```text
.
├── Makefile                            # Build, install symlink, and smoke-check targets
├── run-qwen4-polystrata-server.sh      # Main Linux CLI launcher
├── polystrata-tui                      # Built native C binary (gitignored)
├── src/
│   └── polystrata-tui.c                # Zero-dependency native C TUI + live monitor
├── scripts/
│   └── merge-repair-lora.py            # Exact C Q6_K/Q8_0 Repair-LoRA merger (.lora-merged guard)
├── doc/
│   ├── SETUP.md                        # Full Linux setup guide from scratch
│   └── BENCHMARKS.md                   # Hardware profile, A/B matrices, and accuracy results
├── models/                             # (gitignored)
│   ├── qwen4-v6-q2/                    # Q2 Shard 1, shared Shard 2 PLE, Repair-LoRA.gguf
│   ├── qwen4-v6-xs/                    # Q2_XS Shard 1 (shares qwen4-v6-q2 Shard 2)
│   └── qwen4-v6-q3/                    # Q3 Shard 1 (shares qwen4-v6-q2 Shard 2)
├── PolyStrata/                         # Engine binary (strata-poly), server, tokenizer, profile
├── llama-bin-cuda/llama-b13046/        # libggml-base.so used for exact Q6_K/Q8_0 LoRA merge
├── README.md                           # Project overview and quick start
└── AGENTS.md                           # Context and verification guide for coding agents
```

## Notes & Troubleshooting

> [!WARNING]
> **Do not delete Q2 Shard 2** (`models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf`). It is bit-identical across all tiers and shared via `--ple-gguf`.

> [!NOTE]
> - **Context sizing on 15 GiB RAM**: Prefer **`64k`** for `xsacc` / `q3acc`. Keep 2-bit agentic sessions concise; trim unused MCP servers in client configs (e.g. OpenCode) to lower initial prompt bloat.
> - **Q3 VRAM requirement**: `AD-IQ3_S` requires `--dense-requant` on 4 GB VRAM (`q3ram6g` / `q3fast` / `q3acc` use `q4_0` for a ~4–5s load).
> - **Logs**: Runtime engine logs are written to `PolyStrata/terminal/strata-qwen4-uncensored.log`.
> - **External dependencies**: Python 3.12 and CUDA 13 libraries live under `~/.local/share/strata/` — keep that directory intact.
