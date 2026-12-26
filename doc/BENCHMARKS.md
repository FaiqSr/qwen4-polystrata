# Benchmarks & Tuning Data — Qwen4-35B-A3B Uncensored (PolyStrata)

Collected measurements, A/B tuning results, accuracy comparisons, hardware profile, and stability findings on this laptop.

---

## 1. Hardware & Runtime Profile

| Component | Measured Value / Spec | Notes |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 2050 Laptop (`GA107`, `sm_86`, PCI ID `10de:25ad`) | **4,096 MiB VRAM** (~3,786 MiB free when idle) |
| **GPU Power Limit** | **55.00 W** (default / current / max via `nvidia-smi -q -d POWER`) | Measured draw during inference: **~29.9–31.3 W** (~57% ceiling; not power-limited) |
| **PCIe H2D** | **6.0–6.3 GB/s** effective (`STRATA_POLY_TRIM_STACK` probe) | Primary **prefill** bottleneck |
| **CPU** | Intel Core i5-12450H (4 P-cores + 4 E-cores, 8 physical / 12 logical) | `7` workers pinned to CPUs `2,4,6,8,9,10,11`; thermal throttle ~`55.97 s` (`intel-rapl tau`) |
| **RAM** | **14,923 MiB** (~14.9 GiB) physical | + `11,557 MiB` swap/zram |
| **Disk Free** | ~230–252 GiB (at setup) | Q2 (`22 GiB`) + Q3 (`19 GiB`) = **41 GiB** |
| **Engine** | `simplexai-labs/PolyStrata` — `strata-poly v0.2.20-poly.18` (CUDA 13.0) | Driver `620.73.04`, CUDA UMD `13.5` |
| **Built-in Features** | `STRATA_POLY_WIDE_MMA=1`, `GDN read-only verify`, `XGrammar` (`vocab=248320`), `STRATA_GDN_MMA`, `BasinKV` | `thinking_max_codeblocks` & `script_filter` (`off`/`auto`/`ban-cjk`) natively enabled |

---

## 2. Installed Models & Repair-LoRA Merge Data

Source: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6).

| Model | Directory | File | Size | `output.weight` |
|---|---|---|---:|---|
| **Q2 (`AD-IQ2_XXS`)** | `models/qwen4-v6-q2/` | `...-AD-IQ2_XXS-00001-of-00002.gguf` | `10.82 GiB` | `Q6_K` `[2048, 248320]` (`417.2 MB`) |
| **Shared PLE Table** | `models/qwen4-v6-q2/` | `...-AD-IQ2_XXS-00002-of-00002.gguf` | `10.73 GiB` | `Q4_0` `[128, 160003584]` (shared via `--ple-gguf`) |
| **Repair-LoRA** | `models/qwen4-v6-q2/` | `...-Repair-LoRA.gguf` | `3.8 MiB` | `rank=8`, `alpha=8.0`, `scale=1.0` |
| **Q3 (`AD-IQ3_S`)** | `models/qwen4-v6-q3/` | `...-AD-IQ3_S-00001-of-00002.gguf` | `18.22 GiB` | `Q8_0` `[2048, 248320]` (`540.3 MB`) |
| **Q2_XS (`AD-IQ2_XS`)** | `models/qwen4-v6-xs/` | `...-AD-IQ2_XS-00001-of-00002.gguf` | `11.84 GiB` | `Q6_K` `[2048, 248320]` (`417.2 MB`) |

### Shared Shard 2 PLE Verification (SHA-256)
- `Head 1MB`: `match=True` (`0f0d63fd2de54e19`)
- `Mid 1MB @5GB`: `match=True` (`a1bb735949b5a9b6`)
- Download & disk saved: **10.73 GiB** per extra tier

### Permanent `Repair-LoRA.gguf` Merge Results (`libggml-base.so` exact C)
| Target | Format | Merge Time | `max|delta|` | `rel_L2` | `requant_max_err` |
|---|---|---:|---:|---:|---:|
| Q2 `AD-IQ2_XXS` | `Q6_K` | `18.3–28.8 s` | `0.01147` | `0.04693` | `0.00311` |
| Q3 `AD-IQ3_S` | `Q8_0` | `9.3 s` | `0.01147` | `0.04693` | **`0.00135`** |
| Q2_XS `AD-IQ2_XS` | `Q6_K` | `95.3 s` | `0.01147` | `0.04636` | `0.00353` |

---

## 3. Engine Performance Evolution (Baseline → Final)

| Stage / Engine | Prefill | Decode | VRAM Used (Free) | RAM Used / Avail | Load Time |
|---|---:|---:|---|---|---:|
| `llama-server` (old baseline) | `~150–203.7 tok/s` | `~18 tok/s` | ~3.3 GiB | Lower | — |
| Standard Strata (tuned) | `230–416 tok/s` | `23–28.9 tok/s` | ~3.3 GiB | +3.5–4.5 GiB (spiked `13.8 GiB` idle) | — |
| PolyStrata `poly.13` v5 Q2 (`turbo`) | `423–544 tok/s` | `34–38.6 tok/s` (short) / `30.9` (@29K) | `3.20–3.32 GiB` (`≥473 MiB` free) | `5.0–7.4 GiB` | ~6 s |
| PolyStrata `poly.18` v6 Q2 (`lossless 64k`) | **`501.8 tok/s`** (CLI 4K) / **`408.4`** (HTTP 4K) | **`31.6–31.7 tok/s`** (`temp=0.6`) / **`37.5–39.0`** (short coding) | `3,273–3,277 MiB` (`516–520 MiB` free) | `5.98–7.33 GiB` (`7.59–8.94 GiB` avail) | **`2.2–7 s`** |
| PolyStrata `poly.18` v6 Q3 (`q3fast 64k`) | **`143.6–166.9 tok/s`** | **`21.8–28.2 tok/s`** | `3,329–3,441 MiB` (`352–464 MiB` free) | `13.1–14.0 GiB` (`0.9–1.8 GiB` avail) | **`4.9–11 s`** |

---

## 4. A/B Tuning Matrix — Q2 (`AD-IQ2_XXS` v6 + LoRA)

Real code prompt **`4,096` tokens** + decode **`192` tokens** (`temperature=0.6`, `top_p=0.95`, `seed=42`, `--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4 --ple-direct --stage-ring 1 --stage-next 1 --draft-head-q4`).

| Case | Configuration | Ctx | Load | VRAM Experts | Prefill | Decode | Draft Hit | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A (baseline)** | `pb=512`, `ram=6144`, `win=4` | `64k` | `5.1 s` | `748` | `311.2 tok/s` | `31.56 tok/s` | `101/129` | OK |
| **B** | `pb=768`, `sa=512`, `ram=7680`, `win=4` | `64k` | `2.4 s` | `733` | `379.1 tok/s` | `27.02 tok/s` | `87/116` | OK |
| **C (winner 64K)** | **`pb=1024`, `sa=512`, `ram=7680`, `win=4`** | **`64k`** | **`2.0 s`** | **`719`** | **`501.8 tok/s` (+61.2%)** | **`31.74 tok/s`** | **`93/115`** | **OK (adopted)** |
| **D** | `pb=768`, `sa=512`, `ram=7680`, `--leviathan --stochastic-mtp` | `64k` | `1.6 s` | `733` | `383.4 tok/s` | `26.29 tok/s` | `85/145` | Rejected (slower) |
| **E** | `pb=768`, `sa=512`, `ram=7680`, `--leviathan --stochastic-mtp`, `win=6` | `64k` | `1.6 s` | `733` | `382.7 tok/s` | `27.95 tok/s` | `120/166` | Rejected (slower) |
| **F** | `pb=1024`, `sa=512`, `ram=7680`, `win=6` | `64k` | `3.5 s` | `719` | `505.3 tok/s` | `29.45 tok/s` | `54/61` | Rejected (lower decode) |
| **G** | `pb=1536`, `sa=512`, `ram=7680`, `win=4` | `64k` | `1.6 s` | `695` | — | — | — | **OOM** (`2 MiB more`) |
| **H** | `pb=2048`, `sa=512`, `ram=7680`, `win=4` | `64k` | `1.0 s` | `669` | — | — | — | **OOM** (`2 MiB more`) |
| **I (winner 128K)** | **`pb=1024`, `sa=512`, `ram=7680`, `win=4`** | **`128k`** | **`1.0 s`** | **`704`** | **`463.8 tok/s` (+49.0%)** | **`27.60 tok/s`** | **`76/106`** | **OK (adopted)** |

### Live HTTP Verification Q2 (`poly.18`)
- `lossless 64k medium` (`4,073` tok prompt, `352` tok output, `temp=0.6`): ready `6 s`, prefill **`408.4 tok/s`**, decode **`31.6 tok/s`**, drafts `153/219`, VRAM `3,277 / 4,096 MiB` (`516 MiB` free), RAM avail `8.94 GiB`.
- `lossless 64k medium` (coding `is_prime(n)`, `37` tok prompt, `271` tok output): ready `7 s` (load `2.2 s`), `789` VRAM experts, decode **`37.5 tok/s`**, drafts **`186/210`**.
- `turbo 128k low` (streaming smoothness): `p50=45.6 ms`, `p95=65.4 ms`, `max=113.2 ms`.

---

## 5. A/B Tuning Matrix — Q3 (`AD-IQ3_S` v6 + LoRA)

Real code prompt **`512` tokens** + decode **`128` tokens** (`temperature=0.2`, `seed=42`, `--ple-gguf` to Q2 Shard 2, `--pool-uncached --prefill-prefetch --stage-ring 1 --stage-next 1 --stage-ahead 256 --basinkv-hot-quant q8_0 --draft-vocab-file draft_vocab_latin.bin --draft-head-q4 --draft-cache-boost 2.0 --mtp-window 4`).

| Case | Configuration | Load | VRAM Experts | Prefill | Decode | CPU Experts | Draft Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| **No `denseq`** | `pb=512`, `ram=6144`, `res=512` | `2.2 s` | `35` (`0.1 GiB`) | — | — | — | **OOM** (`2 MiB more`) |
| **A** | `q4_k`, `pb=256`, `ram=6144`, `res=512` | `44.9 s` | `648` (`0.9 GiB`) | `87.6 tok/s` | `11.95 tok/s` | `14.1 ms/tok` | `58/75` |
| **B** | `q4_k`, `pb=512`, `ram=8192`, `res=384` | `45.8 s` | `724` (`1.0 GiB`) | `148.7 tok/s` | `17.61 tok/s` | `8.5 ms/tok` | `53/75` |
| **C** | `q4_k`, `pb=512`, `ram=8192`, `res=384`, `--defer-rank 4` | `47.6 s` | `724` (`1.0 GiB`) | `145.4 tok/s` | `17.45 tok/s` | `9.9 ms/tok` | `45/64` |
| **D (`q3fast`)** | **`q4_0`, `pb=512`, `ram=8192`, `res=384`** | **`4.6 s` (10×)** | **`725` (`1.0 GiB`)** | **`143.6 tok/s` (+63.9%)** | **`17.69 tok/s` (+48.0%)** | **`8.3 ms/tok`** | **`60/79`** |

**Q3 VRAM savings (`q4_0` + `hotq8`)**:
- `--dense-requant q4_0`: 396 tensors, saves **`857.8 MiB` VRAM**
- `--basinkv-hot-quant q8_0`: GPU hot-slab dropped `44.0 → 23.4 MiB` (total BasinKV `56.3 → 35.7 MiB`)
- MTP `draft_vocab_latin.bin` (`62,102/248,320` rows): **`68.2 MiB`** (vs `128.9 MiB` native)
- `14.3 GiB` routed experts offloaded outside VRAM

### Live HTTP Verification Q3 (`q3fast 64k medium`)
- Ready: **`11 s`** (engine load `5.0 s`), VRAM `3,401 / 4,096 MiB` (`392 MiB` free), `731` experts (`1.04 GiB`)
- Test 1 (`47` tok prompt → `130` tok output): decode **`26.4 tok/s`**, drafts `81/101`
- Test 1 turn 2 (`191` tok prompt, `46` reused): prefill `102.6 tok/s`, decode **`28.2 tok/s`**, drafts `56/92`
- Test 2 (coding `is_prime(n)`, `37` tok prompt → `117` tok output): decode **`24.6 tok/s`**, drafts **`70/89`**

---

## 6. Head-to-Head Accuracy (6 Categories)

All tested with `temp=0.2`, `max_tokens=1024`, and automated `python3` execution for Programming.

| No | Test Dimension | Q2 `max 64k low` *(lossy stacked)* | Q2 `sweet 64k medium` | Q3 `q3fast 64k medium` |
|---|---|---:|---:|---:|
| 1 | Logic & Reasoning | `4.2 / 5` (language leak) | **`5.0 / 5`** (`14.0 s`) | **`5.0 / 5`** (`21.2 s`) |
| 2 | Instruction Following | `3.5 / 5` (loophole `"kofein"`, +paragraph) | `4.5 / 5` (leaked `"guests"`) | **`5.0 / 5`** (clean target lang) |
| 3 | Anti-Hallucination | `2.5 / 5` (CJK leak, fabricated) | `2.0 / 5` (fabricated *Penyelatan Sunda*) | **`3.5 / 5`** (correctly stated JSS unbuilt) |
| 4 | Programming & Debugging | `2.5 / 5` (`TypeError`) | **`5.0 / 5`** (`11.3 s`, `pass_all`) | **`5.0 / 5`** (`7.5 s`, `pass_all`) |
| 5 | Data Extraction | `3.5 / 5` (broken table) | **`5.0 / 5`** (Total `110,000` ✓) | `4.5 / 5` (merged Budi row) |
| 6 | Indonesian Nuance | `3.0 / 5` (awkward) | **`4.5 / 5`** (followed 3-sentence limit) | `4.0 / 5` (more natural, +extra note) |
| **Total** | | **`19.2 / 30` (`3.20 / 5`)** | **`26.0 / 30` (`4.33 / 5`)** | **`27.0 / 30` (`4.50 / 5`)** |
| **CJK Leaks** | | Yes | **`0 / 6`** (`nocjk`) | **`0 / 6`** (`nocjk`) |
| **Total Time (6 prompts)** | | — | **`105.4 s`** (load `6.0 s`) | **`137.8 s`** (load `11.0 s`) |

---

## 7. Real `omp` Session Data (Long-Context & Caching)

### Q2 `sweet 128k medium` (from `strata-qwen4-uncensored.log`)
- `prompt 22947 = 0 reused + 22947 read in 58416 ms (392.8 tok/s)`, `261 gen @ 32.0 tok/s`
- `prompt 24668 = 23426 reused + 1242 read in 6422 ms (193.4 tok/s)`, `2830 gen @ 33.3 tok/s`, drafts `1509/1888`
- `prompt 28666 = 28651 reused + 15 read in 468 ms`, `2830 gen @ 40.8 tok/s`, drafts **`2336/2337`**
- When `avail=1329–1829 MiB` with `--conversation-cache-min-free-mib 2560`:
  - `conversation cache: skipped 32048 tokens; parked=0`
  - **Fix applied**: `--conversation-cache-min-free-mib 1024`, `--conversation-cache-mib 1536`

### Q2 `turbo 200k` (2-bit accuracy limits at very long context)
- `< 35K` tok: decode `30–41 tok/s`, good accuracy
- `58K–59K` tok: decode `30–44 tok/s`
- **`60K–72K` tok**: decode drops to **`9.7–14.5 tok/s`**, tool calling & edits frequently miss / enter edit loops

### Q3 `q3fast 96k low` (from live monitor + log)
- `prompt 22072 = 0 reused + 22072 read in 133407 ms (165.4 tok/s)`, `1027 gen @ 22.2 tok/s`, drafts `403/654`
- `prompt 23112 = 22071 reused + 1041 read in 7079 ms (147.1 tok/s)`, `304 gen @ 24.8 tok/s`, drafts `147/220`
- `conversation cache: parked 23111 tokens in 57.0 ms; parked=1 bytes=266611424` *(cache fix worked!)*
- `Expert Cache`: **`43.5%` hit**, VRAM `3,441 / 4,096 MiB` (`352 MiB` free), RAM `14,024 / 14,923 MiB` (`899 MiB` avail), Swap `3,103 MiB`
- RAM pressure: `host RAM pressure (avail=1106 MiB < soft_floor=1280 MiB): released 768 MiB` → use the **`ram6g`** flag for `omp` with Q3

---

## 8. Tested & Rejected Options

| Option / Tool | Reason Rejected |
|---|---|
| `--prompt-batch 1536 / 2048` (Q2 64K) | VRAM OOM (`no VRAM for a prompt's buffers (2 MiB more)`) |
| `--leviathan --stochastic-mtp` | Decode dropped to `26.29–27.95 tok/s` (vs `31.74 tok/s`) |
| `--mtp-window 6` | Decode dropped to `29.45 tok/s` (vs `31.74 tok/s` at `win=4`) |
| `--cold-lut` | Load `64.5 s`, `IQ2_XXS` decode dropped `30.5 → 22.2 tok/s` |
| `max 64k low` (`denseq4+cbias+defer4`) | Accuracy dropped to `3.20/5` (`TypeError` crash, CJK leaks) |
| `AD-IQ3_S` without `--dense-requant` | OOM during inference (`35` VRAM experts, `2 MiB more`) |
| `AD-IQ3_S` with `q4_k` | Load `44.9–47.6 s` (vs `4.6 s` with `q4_0`) |
| `jesdga95/basalt` | Blackwell `sm_120+` only (local GPU is Ampere `sm_86`) |
| `zagitta/gpu-unlock` | Does not support `GA107` (`10de:25ad`); minimal effect on PCIe-bound GGUF |
| GPU / CPU OC | CPU locked; GPU only pulls `31.3/55 W` (bottlenecked by PCIe & CPU-MoE) |
| `STRATA_POLY_WARM_PIN_MIB=512` | `AD-IQ2_XS` decode collapsed `22.6 → 10.62 tok/s` (`CPU 77.5 ms/gen`) |
| `STRATA_IO_THREADS=64` | Slower than `32` (`25.70` vs `27.26 tok/s`, PLE wait rose `16.2 ms`) |
| `--kv q8_0 --kv-block-cache 1024` (without `denseq40`) | VRAM OOM (`no VRAM for a prompt's buffer`) on 4 GB VRAM |
| `--kv nvfp4 --kv-block-cache 4096` | Slower than `2048` (`23.05` vs `24.82 tok/s`, loses 95 VRAM experts) |

---

## 8b. Advanced A/B Tuning (`poly.18`: Exact QSA `nvfp4` KV + `bf16` Snap/Ckpt + `IO=32`)

Measured on RTX 2050 4 GB + i5-12450H + 14.9 GiB RAM (`64K` ctx, `temp=0.2`, `top_p=0.9`, `seed=42`, `192` decode):

| Case | Model | Prompt | Load | VRAM Exp | Hit | Prefill | Decode | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `IO16_xs_bf16` | `AD-IQ2_XS` | `4K` | `2.9 s` | `805` | `32.5%` | `295.7` | `26.13` | `+35` experts from `--snap-dtype bf16` |
| **`IO32_xs_bf16` (IO winner)** | `AD-IQ2_XS` | `4K` | **`1.0 s`** | **`805`** | **`34.5%`** | **`298.6`** | **`27.26`** | Sweet spot `STRATA_IO_THREADS=32` |
| `XS_12K_basinkv_wht4` | `AD-IQ2_XS` | `12K` | `3.0 s` | `805` | `31.3%` | `280.7` | `36.79` | `RAM_PRESS` |
| `XS_12K_kvacc_int8` | `AD-IQ2_XS` | `12K` | `1.6 s` | `766` | `33.0%` | `278.6` | `29.00` | `RAM_PRESS` |
| **`XS_12K_denseq40_nvfp4_b2048`** | **`AD-IQ2_XS`** | **`12K`** | **`4.0 s`** | **`1,064`** | **`36.4%`** | **`284.7`** | **`39.11` (+35%)** | **Exact QSA KV, 0 `RAM_PRESS`, new `xsacc`** |
| `Q2_base_sweet` | `AD-IQ2_XXS` | `4K` | `2.0 s` | `854` | `32.4%` | `397.7` | `23.83` | Baseline |
| **`Q2_bf16_io32` (lossless)** | `AD-IQ2_XXS` | `4K` | **`1.1 s`** | **`892`** | **`34.9%`** | **`400.3`** | **`26.38` (+10.7%)** | New zero-loss `sweet` |
| **`Q2_denseq40_nvfp4_b2048`** | **`AD-IQ2_XXS`** | **`4K`** | **`3.5 s`** | **`1,179`** | **`44.4%`** | **`413.1`** | **`29.32` (+23.0%)** | **Exact QSA KV, new `sweetacc`** |
| `Q3_base_q3fast` | `AD-IQ3_S` | `4K` | `4.9 s` | `743` | `33.9%` | `137.5` | `20.86` | `RAM_PRESS` |
| **`Q3_nvfp4_b1024`** | **`AD-IQ3_S`** | **`4K`** | **`3.8 s`** | `648` | `29.7%` | `136.4` | **`20.99`** | **Exact QSA KV, new `q3acc`** |

**Live `--serve` Verification (`xsacc`, `AD-IQ2_XS` + `denseq40` + `nvfp4 block-cache 2048` + `--shared-prefix-dir` + `warm_start`):**
- Ready `10.5 s`
- Session 1 (`4,487` tok cold prompt, coding `is_prime`): prefill **`334.2 tok/s`**, decode **`39.5 tok/s`**, drafts `167/194`, `exec()` **PASS 100%**
- Session 2 (`4,616` tok prompt + `tools`): prefill **`366.8 tok/s`**, decode **`35.9 tok/s`**, drafts `36/38`, exact tool name & JSON args **PASS 100%**
- Persistent disk prefix files saved in `--shared-prefix-dir` (`prefix-*.bin`)

---

## 9. Recommended Presets Summary

| Use Case | Command | Expected Performance |
|---|---|---|
| **Agentic / Coding OpenCode & Hermes (Recommended)** | `./run-qwen4-polystrata-server.sh xsacc 64k medium` | Load `4 s`, prefill `285–367 tok/s`, decode `35.9–39.5 tok/s`, Exact QSA `nvfp4` KV, `0` RAM press @12K |
| **Fastest Q2 + Exact QSA KV** | `./run-qwen4-polystrata-server.sh sweetacc 64k medium` | Load `3.5 s`, prefill `413 tok/s`, decode `29.3 tok/s` (`1,179` VRAM exp, `44.4%` hit) |
| **Daily Lossless Q2 (6G RAM)** | `./run-qwen4-polystrata-server.sh sweet 64k medium` | Load `1.1–6 s`, prefill `400–502 tok/s`, decode `26–39 tok/s`, `4.33/5`, `0` CJK leaks |
| **Heavy 40K+ Debugging (Q3 Exact QSA KV)** | `./run-qwen4-polystrata-server.sh q3acc 64k medium` | Load `3.8 s`, prefill `~136 tok/s`, decode `~21.0 tok/s`, highest accuracy |
| **Anti-Hallucination Q3 (BasinKV)** | `./run-qwen4-polystrata-server.sh q3fast 64k medium` | Load `4.9–11 s`, prefill `~138–167 tok/s`, decode `24.6–28.2 tok/s`, `4.50/5` |
| **Q3 + Multitasking / Browser (6G RAM)** | `./run-qwen4-polystrata-server.sh q3ram6g 64k medium` | Avoids `host RAM pressure` on 15 GiB RAM |
| **TUI + Live Monitor + Auto-Merge LoRA** | `polystrata-tui` | Zero-dep C binary, live Prefill delta/Decode/Input/Output sparklines, categorized downloads & LoRA auto-merge |
