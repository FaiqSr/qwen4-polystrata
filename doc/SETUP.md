# Full Linux Setup Guide — Qwen4-35B-A3B Uncensored on PolyStrata

Step-by-step setup guide from scratch on a fresh Linux machine (tested on Ubuntu/Debian x86_64 with an **NVIDIA RTX 2050 4 GB VRAM**, **Intel i5-12450H**, and **15 GiB RAM**).

---

## 1. Prerequisites

- **OS**: Linux x86_64 (POSIX terminal for `polystrata-tui`)
- **GPU**: NVIDIA with a driver supporting **CUDA 13.0** (`nvidia-smi` working)
- **Disk**: at least **~55–65 GiB** free (Q2 `11G` + Shared PLE `11G` + Q2_XS `12G` + Q3 `19G` + PolyStrata & cache)
- **RAM**: at least **16 GiB** + active swap/zram
- **System tools**:

```bash
sudo apt update
sudo apt install -y git gcc make curl aria2 python3
```

---

## 2. Clone Repository & Build `polystrata-tui`

```bash
git clone https://github.com/FaiqSr/qwen4-polystrata.git ~/Documents/LLM
cd ~/Documents/LLM

# Build zero-dependency C binary & symlink to ~/.local/bin/polystrata-tui
make install && make check
```

Make sure `~/.local/bin` is in `PATH`:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

*(Note: `src/polystrata-tui.c` and `run-qwen4-polystrata-server.sh` currently use `/home/faiqsr/Documents/LLM` as the default path. If your clone location or username differs, update `LLM_ROOT` in `src/polystrata-tui.c` as well as `POLY_DIR`, `PY_BIN`, `CUDA_LIB_DIR`, and the `--model`/`--ple-gguf` paths in `run-qwen4-polystrata-server.sh`.)*

---

## 3. Setup `PolyStrata` (`strata-poly` CUDA 13)

Clone `simplexai-labs/PolyStrata` inside the workspace directory:

```bash
cd ~/Documents/LLM
git clone https://github.com/simplexai-labs/PolyStrata.git PolyStrata
```

Install the `strata-poly` engine (`v0.2.20-poly.18`, CUDA 13) along with the Python 3.12 runtime & CUDA libraries via the PolyStrata installer (installed under `~/.local/share/strata/` by default):

```bash
# Example using the official PolyStrata setup (adjust if using a release archive)
cd PolyStrata
./setup.sh --family qwen4 --yes --no-start
```

Verify the following artifacts exist:
- `PolyStrata/engine-poly/strata-poly` (CUDA 13 executable)
- `PolyStrata/terminal/qwen4-uncensored-v6-tokenizer/tokenizer/` (`vocab 248320`, `merges 247587`, `pre qwen4`)
- `PolyStrata/terminal/strata-qwen4-uncensored.json` (base config)
- `PolyStrata/terminal/qwen4-uncensored.prof` (writable expert profile; automatically updated by the engine at runtime and exit)
- `~/.local/share/strata/terminal/current/python/bin/python3`
- `~/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13`

---

## 4. Download Models (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`)

Easiest method: run `polystrata-tui`, press **`m`** to open the **Download Model Manager** (organized into two categories: **Main Models** and **Required Support Files**). Download order is **completely flexible**:
- **Download `Repair-LoRA` first → Shard 1**: automatically merges `Repair-LoRA` when Shard 1 finishes.
- **Download Shard 1 first → `Repair-LoRA`**: automatically scans and merges every Shard 1 missing a `.lora-merged` marker.
- Press **`[g]`** to trigger a manual merge; the **`[LoRA✓]`** badge indicates a model is already merged.

(Automatically uses `aria2c -x 16 -s 16 -c` if installed, or falls back to `curl -C -`.)

Or download manually:

```bash
HF_BASE="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"
mkdir -p models/qwen4-v6-q2 models/qwen4-v6-xs models/qwen4-v6-q3

# Required: Shared PLE Table (Shard 2, 10.73 GiB — shared by Q2, Q2_XS, and Q3)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"

# Required to repair output.weight: Repair-LoRA (3.9 MiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"

# Q2 AD-IQ2_XXS (Shard 1, 10.82 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"

# Optional: Q2 AD-IQ2_XS (Shard 1, 11.84 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-xs \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"

# Optional: Q3 AD-IQ3_S (Shard 1, 18.22 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q3 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"
```

> **Important**: do not delete `models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf`. This PLE file is bit-identical across all tiers and reused via `--ple-gguf` (saving ~10.73 GiB per model).

Check installed file status:

```bash
polystrata-tui --list-models
```

---

## 5. Permanently Merge `Repair-LoRA.gguf` into `output.weight`

To restore output quality with zero runtime VRAM or speed overhead, permanently merge `Repair-LoRA.gguf` (`rank=8`, `alpha=8.0`, `scale=1.0`) into the `output.weight` tensor of each Shard 1 using **`libggml-base.so`** (exact C `dequantize` / `quantize`):

- `Q2 AD-IQ2_XXS`: `Q6_K` format (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04693`, `requant_max_err ≈ 0.00311`
- `Q2 AD-IQ2_XS`: `Q6_K` format (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04636`, `requant_max_err ≈ 0.00353`
- `Q3 AD-IQ3_S`: `Q8_0` format (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04693`, `requant_max_err ≈ 0.00135`

Place `libggml-base.so` from a `llama.cpp` release at `llama-bin-cuda/llama-b13046/libggml-base.so`, then run the merge script (or let it run automatically after downloading via `m` in `polystrata-tui`, or press `g` on Shard 1):

```bash
python3 scripts/merge-repair-lora.py models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf
python3 scripts/merge-repair-lora.py models/qwen4-v6-xs/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf
python3 scripts/merge-repair-lora.py models/qwen4-v6-q3/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf
```

The script automatically writes a `<model>.lora-merged` sidecar marker so it will never double-merge. *(See Section 2 of [BENCHMARKS.md](BENCHMARKS.md) for verified merge results.)*

---

## 6. Run & Verify the Server

### Via TUI (recommended)

```bash
polystrata-tui
```

Select a preset (`xsacc`, `sweetacc`, `sweet`, `q3acc`, etc.), context (`64k` recommended on 15 GiB RAM), and effort (`medium`), then press **`Enter`**.

### Via CLI

```bash
# Primary recommendation for coding & OpenCode/Hermes agents (Exact QSA nvfp4 KV + denseq40)
./run-qwen4-polystrata-server.sh xsacc 64k medium

# Fastest Q2 with Exact QSA nvfp4 KV
./run-qwen4-polystrata-server.sh sweetacc 64k medium

# Highest anti-hallucination accuracy (Q3)
./run-qwen4-polystrata-server.sh q3acc 64k medium
```

Check server health & endpoints:

```bash
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool
```

Web monitor is available at `http://127.0.0.1:8080/`.

---

## 7. Client Integration (OpenCode / Hermes)

- **OpenAI API**: `http://127.0.0.1:8080/v1`
- **Anthropic API**: `http://127.0.0.1:8080/v1/messages`
- **Default server sampling fallback** is configured automatically by the launcher whenever a client omits `temperature`:
  `temperature: 0.2`, `top_p: 0.9`, `repetition_penalty: 1.05`, `penalty_last_n: 128`.
- **Anti-bloat & thinking grace window** are enabled automatically by the launcher: `preserve_thinking: false`, `thinking_max_codeblocks: 0`, `STRATA_THINK_BUDGET_GRACE_TOKENS=200`, `STRATA_NATIVE_THINK_BUDGET_TAIL_MAX=256`, `STRATA_IO_THREADS=32`, `STRATA_CACHE_MESSAGE_BOUNDARY=1`, `--snap-dtype bf16`, `--checkpoint-dtype bf16`, and `--shared-prefix-mib 512` + `warm_start: true`.
- **Initial context tip**: in OpenCode (`~/.config/opencode/opencode.json`), disable unused MCP servers to avoid initial prompt bloat (~19K tokens) and keep sessions responsive.

---

## 8. Quick Troubleshooting

- **Check ports / VRAM / RAM**:
  ```bash
  ss -tlnp | grep -E ':8080|:8081' || echo "ports_free"
  nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
  free -m | head -n 3
  ```
- **Engine log**: `PolyStrata/terminal/strata-qwen4-uncensored.log`
- **Q3 OOM**: make sure to use a preset with `denseq40` (`q3ram6g`, `q3fast`, `q3acc`) — do not run `AD-IQ3_S` without `--dense-requant` on a 4 GB GPU.
- **RAM pressure at `128k`**: use **`64k`** for `xsacc` / `q3acc` on 15 GiB RAM, or switch to a `6G` preset (`sweet`, `xs`, `q3ram6g`).
