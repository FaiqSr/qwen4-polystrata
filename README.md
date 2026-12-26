# Qwen4-35B-A3B Uncensored on PolyStrata

Local inference workspace for running **`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6)** with the **Repair-LoRA permanently merged into `output.weight`**, served via **`simplexai-labs/PolyStrata` (`strata-poly v0.2.20-poly.18`, CUDA 13.0)**.

Tuned for an **NVIDIA GeForce RTX 2050 Laptop (4 GB VRAM, PCIe ~6.3 GB/s)**, **Intel Core i5-12450H**, and **14.9 GiB RAM**—running a 35B MoE model locally with zero cloud dependency.

## Highlights

- **Two ready-to-run quantizations** (`AD-IQ2_XXS` and `AD-IQ3_S`), both with Repair-LoRA merged permanently (zero runtime VRAM or speed overhead).
- **Shared PLE table** — Q3 reuses Q2's 11 GB Shard 2 via `--ple-gguf`, saving ~10.7 GiB of disk space.
- **Anti-CJK leakage & swap control** — built-in `script_filter` (`ban-cjk`), Latin draft vocab, and `O_DIRECT` cold-expert pool (`--pool-uncached`).
- **Interactive TUI & flexible CLI** — launch with `polystrata-tui` (27 KB native C binary) or pass mode, context, effort, and toggle flags in any order.
- **OpenAI & Anthropic compatible API** with built-in web monitor and XGrammar constrained decoding.

## Benchmarks

Measured on RTX 2050 4 GB · i5-12450H · 14.9 GiB RAM (6-category test suite at `temperature=0.2`):

| Preset | Quant | Load Time | Prefill | Decode | Accuracy | CJK Leaks |
|---|---|---:|---:|---:|---:|---:|
| `sweet 64k medium` | `AD-IQ2_XXS` (Q2) | **6 s** | **408–502 tok/s** | **25–39 tok/s** | 4.33 / 5 | 0 / 6 |
| `q3fast 64k medium` | `AD-IQ3_S` (Q3) | **5–11 s** | ~144 tok/s | **24.6–28.2 tok/s** | **4.50 / 5** | 0 / 6 |

> [!TIP]
> Use **`sweet 64k medium`** for daily coding, agentic tool-calling, and multitasking. Switch to **`q3fast 64k medium`** when you want stronger anti-hallucination and have fewer heavy browser tabs open.

## Quick Start

### Interactive TUI

```bash
polystrata-tui
```

Built from `src/polystrata-tui.c` (`make install`) with zero external dependencies and symlinked to `~/.local/bin/polystrata-tui`. Shows live VRAM, RAM, swap, and port `8080` status, lets you choose presets/context/effort, toggle optional flags with `Space`, press `m` to open the Download Model Manager, and previews the exact launch command before running.

### CLI Launcher

Arguments can be passed in **any order**:

```bash
# Recommended daily driver (Q2 lossless + anti-CJK + anti-swap boosters)
./run-qwen4-polystrata-server.sh sweet 64k medium

# Pure default lossless Q2 (coding & tool-calling)
./run-qwen4-polystrata-server.sh lossless 64k medium

# Long-context lossless Q2
./run-qwen4-polystrata-server.sh lossless 128k low

# Tuned Q3 (AD-IQ3_S, faster load via denseq40, tighter RAM)
./run-qwen4-polystrata-server.sh q3fast 64k medium

# Q3 with extra desktop RAM headroom
./run-qwen4-polystrata-server.sh q3fast 64k medium ram6g

# Faster Q2 (slightly lossy via --defer-rank 4)
./run-qwen4-polystrata-server.sh turbo 64k low
```

### Windows Launcher (`PowerShell` / `.bat`)

```powershell
# Recommended agentic preset (Q2_XS + Exact QSA nvfp4 KV + denseq40)
.\run-qwen4-polystrata-server.ps1 xsacc 64k medium

# Or via CMD wrapper
run-qwen4-polystrata-server.bat sweet 64k medium

# Dry-run config preview
$env:DRY_RUN = "1"; .\run-qwen4-polystrata-server.ps1 xsacc 64k medium
```

Supports the same presets (`sweet`, `sweetacc`, `xs`, `xsfast`, `xsacc`, `q3ram6g`, `q3fast`, `q3acc`, `lossless`, `turbo`, `max`, `nodraft`), toggle flags, and environment overrides (plus `PY_BIN` and `CUDA_LIB_DIR` if auto-detection misses your Strata install).

Once ready, the server exposes:

| Service | URL |
|---|---|
| OpenAI Chat Completions | `http://127.0.0.1:8080/v1/chat/completions` |
| Anthropic Messages | `http://127.0.0.1:8080/v1/messages` |
| Models / Health Check | `http://127.0.0.1:8080/v1/models` |
| Web Monitor | `http://127.0.0.1:8080/` |

## Presets & Options

### Presets

| Mode | Model | Description |
|---|---|---|
| `sweet` | Q2 | Lossless accuracy + `uncached`, `ram6g`, `dboost`, `prefetch`, `radix`, `latin`, `nocjk` |
| `q3fast` | Q3 | `AD-IQ3_S` + `denseq40`, `hotq8`, `uncached`, `dboost`, `prefetch`, `radix`, `latin`, `nocjk` |
| `lossless` | Q2 | Base config with zero lossy optimizations (purest tool-calling) |
| `turbo` | Q2 | Adds `--defer-rank 4` for slightly higher decode speed |
| `max` | Q2 | Aggressive speed preset (lossy; not recommended for coding or strict formatting) |
| `nodraft` | Q2 | Disables MTP speculative decoding to minimize VRAM usage |

### Optional Toggle Flags

Combine with any mode, context (`32k`–`200k`), and effort (`off`, `low`, `medium`, `high`, `xhigh`):

- **Zero-loss**: `uncached` (`--pool-uncached` / `O_DIRECT`), `ram6g` (`--ram-experts-mib 6144`), `dboost` (`--draft-cache-boost 2.0`), `prefetch` (`--prefill-prefetch`), `radix` (`--radix-prefix`), `latin` (`draft_vocab_latin.bin`), `nocjk` (`script_filter="ban-cjk"`)
- **VRAM-saving / lossy**: `hotq8` (`--basinkv-hot-quant q8_0`), `denseq40` (`--dense-requant q4_0`), `denseq4` (`q4_k`), `denseq5` (`q5_k`), `cbias` (`--cache-bias 0.3 --cache-bias-from-rank 2`)
- **Model selector**: `q3` (switches to `AD-IQ3_S` with shared Q2 Shard 2 via `--ple-gguf`)

### Environment Overrides

```bash
PORT=8081 DRY_RUN=1 ./run-qwen4-polystrata-server.sh sweet 64k medium
```

Supported variables: `PORT`, `HOST`, `MTP_WINDOW`, `PROMPT_BATCH`, `RAM_EXPERTS_MIB`, `THINK_BUDGET`, `THINK_MAX_CODEBLOCKS`, `DENSE_REQUANT`, `CACHE_BIAS`, `DRAFT_BOOST`, `DRY_RUN`.

## Workspace Layout

```text
.
├── Makefile                            # Build, install symlink, and smoke-check targets
├── run-qwen4-polystrata-server.sh      # Main CLI launcher
├── polystrata-tui                      # Built 27 KB native C binary (gitignored)
├── src/
│   └── polystrata-tui.c                # Zero-dependency native C TUI launcher source
├── models/
│   ├── qwen4-v6-q2/                    # Q2 Shard 1 (11 GB), shared Shard 2 PLE (11 GB), Repair-LoRA
│   └── qwen4-v6-q3/                    # Q3 Shard 1 (19 GB; shares qwen4-v6-q2 Shard 2 via --ple-gguf)
├── PolyStrata/                         # Engine binary (strata-poly), server, tokenizer, profile
├── llama-bin-cuda/llama-b13046/        # libggml-base.so used for exact Q6_K/Q8_0 LoRA merge
├── README.md                           # Human documentation
└── AGENTS.md                           # Context and verification guide for coding agents
```

## Notes & Troubleshooting

> [!WARNING]
> **Do not delete Q2 Shard 2** (`models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf`). It is bit-identical to Q3 Shard 2 and is shared by both models via `--ple-gguf`.

> [!NOTE]
> - **Long-context tool-calling**: Keep 2-bit `AD-IQ2_XXS` agentic sessions under ~25K–35K tokens. Above 60K–72K tokens, sparse KV + 2-bit quantization degrades edit accuracy and lowers decode to ~11–14 tok/s.
> - **Q3 VRAM requirement**: `AD-IQ3_S` requires `--dense-requant` on 4 GB VRAM (`q3fast` uses `q4_0` for a ~5s load instead of ~46s with `q4_k`).
> - **Logs**: Runtime engine logs are written to `PolyStrata/terminal/strata-qwen4-uncensored.log`.
> - **External dependencies**: Python 3.12 and CUDA 13 libraries live under `~/.local/share/strata/` — keep that directory intact.
