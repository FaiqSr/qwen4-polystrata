# Full Linux Setup Guide — Qwen4-35B-A3B Uncensored on PolyStrata

Panduan setup dari nol di mesin Linux baru (diuji pada Ubuntu/Debian x86_64 dengan **NVIDIA RTX 2050 4 GB VRAM**, **Intel i5-12450H**, dan **15 GiB RAM**).

---

## 1. Prasyarat

- **OS**: Linux x86_64 (POSIX terminal untuk `polystrata-tui`)
- **GPU**: NVIDIA dengan driver yang mendukung **CUDA 13.0** (`nvidia-smi` aktif)
- **Disk**: minimal **~55–65 GiB** kosong (Q2 `11G` + Shared PLE `11G` + Q2_XS `12G` + Q3 `19G` + PolyStrata & cache)
- **RAM**: minimal **16 GiB** + swap/zram aktif
- **Tool sistem**:

```bash
sudo apt update
sudo apt install -y git gcc make curl aria2 python3
```

---

## 2. Clone Repository & Build `polystrata-tui`

```bash
git clone https://github.com/FaiqSr/qwen4-polystrata.git ~/Documents/LLM
cd ~/Documents/LLM

# Build binary C zero-dependency & symlink ke ~/.local/bin/polystrata-tui
make install && make check
```

Pastikan `~/.local/bin` ada di `PATH`:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

*(Catatan: `src/polystrata-tui.c` dan `run-qwen4-polystrata-server.sh` saat ini memakai path default `/home/faiqsr/Documents/LLM`. Jika lokasi clone atau username berbeda, sesuaikan `LLM_ROOT` di `src/polystrata-tui.c` serta `POLY_DIR`, `PY_BIN`, `CUDA_LIB_DIR`, dan path `--model`/`--ple-gguf` di `run-qwen4-polystrata-server.sh`.)*

---

## 3. Setup `PolyStrata` (`strata-poly` CUDA 13)

Clone `simplexai-labs/PolyStrata` di dalam folder workspace:

```bash
cd ~/Documents/LLM
git clone https://github.com/simplexai-labs/PolyStrata.git PolyStrata
```

Pasang engine `strata-poly` (`v0.2.20-poly.18`, CUDA 13) serta runtime Python 3.12 & CUDA libs via installer PolyStrata (default tersimpan di `~/.local/share/strata/`):

```bash
# Contoh via setup resmi PolyStrata (sesuaikan jika memakai release archive)
cd PolyStrata
./setup.sh --family qwen4 --yes --no-start
```

Pastikan artefak berikut tersedia:
- `PolyStrata/engine-poly/strata-poly` (executable CUDA 13)
- `PolyStrata/terminal/qwen4-uncensored-v6-tokenizer/tokenizer/` (`vocab 248320`, `merges 247587`, `pre qwen4`)
- `PolyStrata/terminal/strata-qwen4-uncensored.json` (config dasar)
- `PolyStrata/terminal/qwen4-uncensored.prof` (writable expert profile; otomatis di-update engine saat jalan & exit)
- `~/.local/share/strata/terminal/current/python/bin/python3`
- `~/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13`

---

## 4. Download Model (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`)

Cara termudah: jalankan `polystrata-tui`, tekan **`m`** untuk membuka **Download Model Manager** (sudah dipisah per kategori: **Model Utama** dan **File Pendukung**). Urutan download **bebas**:
- **Download `Repair-LoRA` dulu → Shard 1**: otomatis merge `Repair-LoRA` saat Shard 1 selesai.
- **Download Shard 1 dulu → `Repair-LoRA`**: otomatis menyapu & merge semua Shard 1 yang belum punya marker `.lora-merged`.
- Tombol **`[g]`** tersedia untuk trigger merge manual; badge **`[LoRA✓]`** menandakan model sudah ter-merge.

(Otomatis memakai `aria2c -x 16 -s 16 -c` jika terpasang, atau fallback `curl -C -`.)

Atau download manual:

```bash
HF_BASE="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"
mkdir -p models/qwen4-v6-q2 models/qwen4-v6-xs models/qwen4-v6-q3

# Wajib: Shared PLE Table (Shard 2, 10.73 GiB — dipakai bersama oleh Q2, Q2_XS, dan Q3)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"

# Wajib untuk perbaikan output.weight: Repair-LoRA (3.9 MiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"

# Q2 AD-IQ2_XXS (Shard 1, 10.82 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q2 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"

# Opsional: Q2 AD-IQ2_XS (Shard 1, 11.84 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-xs \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"

# Opsional: Q3 AD-IQ3_S (Shard 1, 18.22 GiB)
aria2c -x 16 -s 16 -c -d models/qwen4-v6-q3 \
  -o Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf \
  "$HF_BASE/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"
```

> **Penting**: jangan hapus `models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf`. File PLE ini identik untuk semua tier dan dipakai ulang lewat `--ple-gguf` (hemat ~10.73 GiB per model).

Verifikasi status file terpasang:

```bash
polystrata-tui --list-models
```

---

## 5. Merge Permanen `Repair-LoRA.gguf` ke `output.weight`

Agar kualitas setara tanpa overhead VRAM runtime, merge `Repair-LoRA.gguf` (`rank=8`, `alpha=8.0`, `scale=1.0`) secara permanen ke tensor `output.weight` pada tiap Shard 1 memakai **`libggml-base.so`** (exact C `dequantize` / `quantize`):

- `Q2 AD-IQ2_XXS`: format `Q6_K` (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04693`, `requant_max_err ≈ 0.00311`
- `Q2 AD-IQ2_XS`: format `Q6_K` (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04636`, `requant_max_err ≈ 0.00353`
- `Q3 AD-IQ3_S`: format `Q8_0` (`[2048, 248320]`) — target `max|delta| ≈ 0.01147`, `rel_L2 ≈ 0.04693`, `requant_max_err ≈ 0.00135`

Simpan `libggml-base.so` dari rilis `llama.cpp` di `llama-bin-cuda/llama-b13046/libggml-base.so`, lalu jalankan script merge otomatis (atau otomatis berjalan setelah download lewat menu `m` di `polystrata-tui`, atau tekan `g` pada Shard 1):

```bash
python3 scripts/merge-repair-lora.py models/qwen4-v6-q2/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf
python3 scripts/merge-repair-lora.py models/qwen4-v6-xs/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf
python3 scripts/merge-repair-lora.py models/qwen4-v6-q3/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf
```

Script otomatis membuat marker `<model>.lora-merged` agar tidak pernah double-merge. *(Lihat bagian 2 di [BENCHMARKS.md](BENCHMARKS.md) untuk tabel hasil merge yang sudah terverifikasi.)*

---

## 6. Menjalankan & Memverifikasi Server

### Via TUI (rekomendasi)

```bash
polystrata-tui
```

Pilih preset (`xsacc`, `sweetacc`, `sweet`, `q3acc`, dll.), context (`64k` direkomendasikan pada 15 GiB RAM), dan effort (`medium`), lalu tekan **`Enter`**.

### Via CLI

```bash
# Rekomendasi utama untuk coding & agentic OpenCode/Hermes (Exact QSA nvfp4 KV + denseq40)
./run-qwen4-polystrata-server.sh xsacc 64k medium

# Paling cepat (Q2)
./run-qwen4-polystrata-server.sh sweetacc 64k medium

# Anti-halusinasi tertinggi (Q3)
./run-qwen4-polystrata-server.sh q3acc 64k medium
```

Cek kesehatan server & endpoint:

```bash
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool
```

Web monitor tersedia di `http://127.0.0.1:8080/`.

---

## 7. Integrasi Client (OpenCode / Hermes)

- **API OpenAI**: `http://127.0.0.1:8080/v1`
- **API Anthropic**: `http://127.0.0.1:8080/v1/messages`
- **Sampling default server** sudah diset otomatis di launcher sebagai fallback jika client tidak mengirim `temperature`:
  `temperature: 0.2`, `top_p: 0.9`, `repetition_penalty: 1.05`, `penalty_last_n: 128`.
- **Anti-bloat & thinking grace window** otomatis aktif di launcher: `preserve_thinking: false`, `thinking_max_codeblocks: 0`, `STRATA_THINK_BUDGET_GRACE_TOKENS=200`, `STRATA_NATIVE_THINK_BUDGET_TAIL_MAX=256`, `STRATA_IO_THREADS=32`, `STRATA_CACHE_MESSAGE_BOUNDARY=1`, `--snap-dtype bf16`, `--checkpoint-dtype bf16`, dan `--shared-prefix-mib 512` + `warm_start: true`.
- **Tips konteks awal**: di OpenCode (`~/.config/opencode/opencode.json`), nonaktifkan MCP server yang tidak dipakai untuk mencegah context awal membengkak (~19K token) dan menjaga sesi tetap cepat.

---

## 8. Troubleshooting Singkat

- **Cek port / VRAM / RAM**:
  ```bash
  ss -tlnp | grep -E ':8080|:8081' || echo "ports_free"
  nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
  free -m | head -n 3
  ```
- **Log engine**: `PolyStrata/terminal/strata-qwen4-uncensored.log`
- **OOM pada Q3**: pastikan memakai preset dengan `denseq40` (`q3ram6g`, `q3fast`, `q3acc`) — jangan jalankan `AD-IQ3_S` tanpa `--dense-requant` di GPU 4 GB.
- **Pressure RAM di `128k`**: gunakan **`64k`** untuk `xsacc` / `q3acc` di RAM 15 GiB, atau pakai preset `6G` (`sweet`, `xs`, `q3ram6g`).
