# Benchmarks & Tuning Data — Qwen4-35B-A3B Uncensored (PolyStrata)

Kumpulan seluruh data pengukuran, hasil A/B tuning, perbandingan akurasi, profil hardware, dan temuan stabilitas pada laptop ini.

---

## 1. Profil Hardware & Runtime

| Komponen | Nilai Terukur / Spesifikasi | Catatan |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 2050 Laptop (`GA107`, `sm_86`, PCI ID `10de:25ad`) | **4.096 MiB VRAM** (~3.786 MiB free saat idle) |
| **GPU Power Limit** | **55,00 W** (default / current / max via `nvidia-smi -q -d POWER`) | Draw terukur saat inferensi: **~29,9–31,3 W** (~57% plafon; bukan bottleneck daya) |
| **PCIe H2D** | **6,0–6,3 GB/s** efektif (probe `STRATA_POLY_TRIM_STACK`) | Bottleneck utama **prefill** |
| **CPU** | Intel Core i5-12450H (4 P-core + 4 E-core, 8 physical / 12 logical) | `7` worker pinned ke CPU `2,4,6,8,9,10,11`; thermal throttle ~`55,97 s` (`intel-rapl tau`) |
| **RAM** | **14.923 MiB** (~14,9 GiB) fisik | + `11.557 MiB` swap/zram |
| **Disk Free** | ~230–252 GiB (saat setup) | Model Q2 (`22 GiB`) + Q3 (`19 GiB`) = **41 GiB** |
| **Engine** | `simplexai-labs/PolyStrata` — `strata-poly v0.2.20-poly.18` (CUDA 13.0) | Driver `620.73.04`, CUDA UMD `13.5` |
| **Built-in Features** | `STRATA_POLY_WIDE_MMA=1`, `GDN read-only verify`, `XGrammar` (`vocab=248320`), `STRATA_GDN_MMA`, `BasinKV` | `thinking_max_codeblocks` & `script_filter` (`off`/`auto`/`ban-cjk`) aktif native |

---

## 2. Model Terpasang & Data Merge Repair-LoRA

Sumber: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (v6).

| Model | Folder | File | Ukuran | `output.weight` |
|---|---|---|---:|---|
| **Q2 (`AD-IQ2_XXS`)** | `models/qwen4-v6-q2/` | `...-AD-IQ2_XXS-00001-of-00002.gguf` | `10,82 GiB` | `Q6_K` `[2048, 248320]` (`417,2 MB`) |
| **Shared PLE Table** | `models/qwen4-v6-q2/` | `...-AD-IQ2_XXS-00002-of-00002.gguf` | `10,73 GiB` | `Q4_0` `[128, 160003584]` (shared via `--ple-gguf`) |
| **Repair-LoRA** | `models/qwen4-v6-q2/` | `...-Repair-LoRA.gguf` | `3,8 MiB` | `rank=8`, `alpha=8.0`, `scale=1.0` |
| **Q3 (`AD-IQ3_S`)** | `models/qwen4-v6-q3/` | `...-AD-IQ3_S-00001-of-00002.gguf` | `18,22 GiB` | `Q8_0` `[2048, 248320]` (`540,3 MB`) |
| **Q2_XS (`AD-IQ2_XS`)** | `models/qwen4-v6-xs/` | `...-AD-IQ2_XS-00001-of-00002.gguf` | `11,84 GiB` | `Q6_K` `[2048, 248320]` (`417,2 MB`) |

### Verifikasi Reuse Shard 2 PLE (SHA-256)
- `Head 1MB`: `match=True` (`0f0d63fd2de54e19`)
- `Mid 1MB @5GB`: `match=True` (`a1bb735949b5a9b6`)
- Hemat download & disk: **10,73 GiB**

### Hasil Merge Permanen `Repair-LoRA.gguf` (`libggml-base.so` C exact)
| Target | Format | Waktu Merge | `max|delta|` | `rel_L2` | `requant_max_err` |
|---|---|---:|---:|---:|---:|
| Q2 `AD-IQ2_XXS` | `Q6_K` | `18,3–28,8 s` | `0,01147` | `0,04693` | `0,00311` |
| Q3 `AD-IQ3_S` | `Q8_0` | `9,3 s` | `0,01147` | `0,04693` | **`0,00135`** |
| Q2_XS `AD-IQ2_XS` | `Q6_K` | `95,3 s` | `0,01147` | `0,04636` | `0,00353` |

---

## 3. Evolusi Performa Engine (Baseline → Final)

| Tahap / Engine | Prefill | Decode | VRAM Used (Free) | RAM Used / Avail | Load Time |
|---|---:|---:|---|---|---:|
| `llama-server` (baseline lama) | `~150–203,7 tok/s` | `~18 tok/s` | ~3,3 GiB | Lebih rendah | — |
| Strata standar (tuned) | `230–416 tok/s` | `23–28,9 tok/s` | ~3,3 GiB | +3,5–4,5 GiB (sempat `13,8 GiB` idle) | — |
| PolyStrata `poly.13` v5 Q2 (`turbo`) | `423–544 tok/s` | `34–38,6 tok/s` (short) / `30,9` (@29K) | `3,20–3,32 GiB` (`≥473 MiB` free) | `5,0–7,4 GiB` | ~6 s |
| PolyStrata `poly.18` v6 Q2 (`lossless 64k`) | **`501,8 tok/s`** (CLI 4K) / **`408,4`** (HTTP 4K) | **`31,6–31,7 tok/s`** (`temp=0.6`) / **`37,5–39,0`** (coding pendek) | `3.273–3.277 MiB` (`516–520 MiB` free) | `5,98–7,33 GiB` (`7,59–8,94 GiB` avail) | **`2,2–7 s`** |
| PolyStrata `poly.18` v6 Q3 (`q3fast 64k`) | **`143,6–166,9 tok/s`** | **`21,8–28,2 tok/s`** | `3.329–3.441 MiB` (`352–464 MiB` free) | `13,1–14,0 GiB` (`0,9–1,8 GiB` avail) | **`4,9–11 s`** |

---

## 4. A/B Tuning Matrix — Q2 (`AD-IQ2_XXS` v6 + LoRA)

Prompt kode nyata **`4.096` token** + decode **`192` token** (`temperature=0.6`, `top_p=0.95`, `seed=42`, `--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4 --ple-direct --stage-ring 1 --stage-next 1 --draft-head-q4`).

| Kasus | Konfigurasi | Ctx | Load | VRAM Experts | Prefill | Decode | Draft Hit | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A (baseline)** | `pb=512`, `ram=6144`, `win=4` | `64k` | `5,1 s` | `748` | `311,2 tok/s` | `31,56 tok/s` | `101/129` | OK |
| **B** | `pb=768`, `sa=512`, `ram=7680`, `win=4` | `64k` | `2,4 s` | `733` | `379,1 tok/s` | `27,02 tok/s` | `87/116` | OK |
| **C (winner 64K)** | **`pb=1024`, `sa=512`, `ram=7680`, `win=4`** | **`64k`** | **`2,0 s`** | **`719`** | **`501,8 tok/s` (+61,2%)** | **`31,74 tok/s`** | **`93/115`** | **OK (dipasang)** |
| **D** | `pb=768`, `sa=512`, `ram=7680`, `--leviathan --stochastic-mtp` | `64k` | `1,6 s` | `733` | `383,4 tok/s` | `26,29 tok/s` | `85/145` | Ditolak (lebih pelan) |
| **E** | `pb=768`, `sa=512`, `ram=7680`, `--leviathan --stochastic-mtp`, `win=6` | `64k` | `1,6 s` | `733` | `382,7 tok/s` | `27,95 tok/s` | `120/166` | Ditolak (lebih pelan) |
| **F** | `pb=1024`, `sa=512`, `ram=7680`, `win=6` | `64k` | `3,5 s` | `719` | `505,3 tok/s` | `29,45 tok/s` | `54/61` | Ditolak (decode turun) |
| **G** | `pb=1536`, `sa=512`, `ram=7680`, `win=4` | `64k` | `1,6 s` | `695` | — | — | — | **OOM** (`2 MiB more`) |
| **H** | `pb=2048`, `sa=512`, `ram=7680`, `win=4` | `64k` | `1,0 s` | `669` | — | — | — | **OOM** (`2 MiB more`) |
| **I (winner 128K)** | **`pb=1024`, `sa=512`, `ram=7680`, `win=4`** | **`128k`** | **`1,0 s`** | **`704`** | **`463,8 tok/s` (+49,0%)** | **`27,60 tok/s`** | **`76/106`** | **OK (dipasang)** |

### Verifikasi Live HTTP Q2 (`poly.18`)
- `lossless 64k medium` (`4.073` tok prompt, `352` tok output, `temp=0.6`): ready `6 s`, prefill **`408,4 tok/s`**, decode **`31,6 tok/s`**, drafts `153/219`, VRAM `3.277 / 4.096 MiB` (`516 MiB` free), RAM avail `8,94 GiB`.
- `lossless 64k medium` (coding `is_prime(n)`, `37` tok prompt, `271` tok output): ready `7 s` (load `2,2 s`), `789` experts VRAM, decode **`37,5 tok/s`**, drafts **`186/210`**.
- `turbo 128k low` (streaming smoothness): `p50=45,6 ms`, `p95=65,4 ms`, `max=113,2 ms`.

---

## 5. A/B Tuning Matrix — Q3 (`AD-IQ3_S` v6 + LoRA)

Prompt kode nyata **`512` token** + decode **`128` token** (`temperature=0.2`, `seed=42`, `--ple-gguf` ke Q2 Shard 2, `--pool-uncached --prefill-prefetch --stage-ring 1 --stage-next 1 --stage-ahead 256 --basinkv-hot-quant q8_0 --draft-vocab-file draft_vocab_latin.bin --draft-head-q4 --draft-cache-boost 2.0 --mtp-window 4`).

| Kasus | Konfigurasi | Load | VRAM Experts | Prefill | Decode | CPU Experts | Draft Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tanpa `denseq`** | `pb=512`, `ram=6144`, `res=512` | `2,2 s` | `35` (`0,1 GiB`) | — | — | — | **OOM** (`2 MiB more`) |
| **A** | `q4_k`, `pb=256`, `ram=6144`, `res=512` | `44,9 s` | `648` (`0,9 GiB`) | `87,6 tok/s` | `11,95 tok/s` | `14,1 ms/tok` | `58/75` |
| **B** | `q4_k`, `pb=512`, `ram=8192`, `res=384` | `45,8 s` | `724` (`1,0 GiB`) | `148,7 tok/s` | `17,61 tok/s` | `8,5 ms/tok` | `53/75` |
| **C** | `q4_k`, `pb=512`, `ram=8192`, `res=384`, `--defer-rank 4` | `47,6 s` | `724` (`1,0 GiB`) | `145,4 tok/s` | `17,45 tok/s` | `9,9 ms/tok` | `45/64` |
| **D (`q3fast`)** | **`q4_0`, `pb=512`, `ram=8192`, `res=384`** | **`4,6 s` (10×)** | **`725` (`1,0 GiB`)** | **`143,6 tok/s` (+63,9%)** | **`17,69 tok/s` (+48,0%)** | **`8,3 ms/tok`** | **`60/79`** |

**Penghematan VRAM Q3 (`q4_0` + `hotq8`)**:
- `--dense-requant q4_0`: 396 tensor, hemat **`857,8 MiB` VRAM**
- `--basinkv-hot-quant q8_0`: hot-slab GPU turun `44,0 → 23,4 MiB` (total BasinKV `56,3 → 35,7 MiB`)
- MTP `draft_vocab_latin.bin` (`62.102/248.320` rows): **`68,2 MiB`** (vs `128,9 MiB` native)
- `14,3 GiB` routed experts di luar VRAM

### Verifikasi Live HTTP Q3 (`q3fast 64k medium`)
- Ready: **`11 s`** (engine load `5,0 s`), VRAM `3.401 / 4.096 MiB` (`392 MiB` free), `731` experts (`1,04 GiB`)
- Test 1 (`47` tok prompt → `130` tok output): decode **`26,4 tok/s`**, drafts `81/101`
- Test 1 turn 2 (`191` tok prompt, `46` reused): prefill `102,6 tok/s`, decode **`28,2 tok/s`**, drafts `56/92`
- Test 2 (coding `is_prime(n)`, `37` tok prompt → `117` tok output): decode **`24,6 tok/s`**, drafts **`70/89`**

---

## 6. Head-to-Head Akurasi (6 Kategori)

Semua diuji dengan `temp=0.2`, `max_tokens=1024`, dan eksekusi otomatis `python3` untuk kategori Pemrograman.

| No | Dimensi Uji | Q2 `max 64k low` *(lossy stacked)* | Q2 `sweet 64k medium` | Q3 `q3fast 64k medium` |
|---|---|---:|---:|---:|
| 1 | Logika & Penalaran | `4,2 / 5` (bocor bahasa) | **`5,0 / 5`** (`14,0 s`) | **`5,0 / 5`** (`21,2 s`) |
| 2 | Kepatuhan Instruksi | `3,5 / 5` (celah `"kofein"`, +paragraf) | `4,5 / 5` (bocor `"guests"`) | **`5,0 / 5`** (Indo murni) |
| 3 | Anti-Halusinasi | `2,5 / 5` (bocor Mandarin, ngarang) | `2,0 / 5` (ngarang *Penyelatan Sunda*) | **`3,5 / 5`** (tegas JSS belum dibangun) |
| 4 | Pemrograman & Debugging | `2,5 / 5` (`TypeError`) | **`5,0 / 5`** (`11,3 s`, `pass_all`) | **`5,0 / 5`** (`7,5 s`, `pass_all`) |
| 5 | Ekstraksi Data | `3,5 / 5` (tabel berantakan) | **`5,0 / 5`** (Total `110.000` ✓) | `4,5 / 5` (baris Budi digabung) |
| 6 | Nuansa Bahasa Indonesia | `3,0 / 5` (janggal) | **`4,5 / 5`** (patuh 3 kalimat) | `4,0 / 5` (lebih natural, +catatan) |
| **Total** | | **`19,2 / 30` (`3,20 / 5`)** | **`26,0 / 30` (`4,33 / 5`)** | **`27,0 / 30` (`4,50 / 5`)** |
| **Bocor Mandarin** | | Ada | **`0 / 6`** (`nocjk`) | **`0 / 6`** (`nocjk`) |
| **Total Waktu 6 Soal** | | — | **`105,4 s`** (load `6,0 s`) | **`137,8 s`** (load `11,0 s`) |

---

## 7. Data Sesi Nyata `omp` (Long-Context & Caching)

### Q2 `sweet 128k medium` (dari `strata-qwen4-uncensored.log`)
- `prompt 22947 = 0 reused + 22947 read in 58416 ms (392.8 tok/s)`, `261 gen @ 32.0 tok/s`
- `prompt 24668 = 23426 reused + 1242 read in 6422 ms (193.4 tok/s)`, `2830 gen @ 33.3 tok/s`, drafts `1509/1888`
- `prompt 28666 = 28651 reused + 15 read in 468 ms`, `2830 gen @ 40.8 tok/s`, drafts **`2336/2337`**
- Saat `avail=1329–1829 MiB` dengan `--conversation-cache-min-free-mib 2560`:
  - `conversation cache: skipped 32048 tokens; parked=0`
  - **Fix diterapkan**: `--conversation-cache-min-free-mib 1024`, `--conversation-cache-mib 1536`

### Q2 `turbo 200k` (batas akurasi 2-bit di konteks sangat panjang)
- `< 35K` tok: decode `30–41 tok/s`, akurasi baik
- `58K–59K` tok: decode `30–44 tok/s`
- **`60K–72K` tok**: decode turun ke **`9,7–14,5 tok/s`**, tool calling & edit sering meleset / edit-loop

### Q3 `q3fast 96k low` (dari live monitor + log)
- `prompt 22072 = 0 reused + 22072 read in 133407 ms (165.4 tok/s)`, `1027 gen @ 22.2 tok/s`, drafts `403/654`
- `prompt 23112 = 22071 reused + 1041 read in 7079 ms (147.1 tok/s)`, `304 gen @ 24.8 tok/s`, drafts `147/220`
- `conversation cache: parked 23111 tokens in 57.0 ms; parked=1 bytes=266611424` *(fix cache berhasil!)*
- `Expert Cache`: **`43,5%` hit**, VRAM `3.441 / 4.096 MiB` (`352 MiB` free), RAM `14.024 / 14.923 MiB` (`899 MiB` avail), Swap `3.103 MiB`
- Tekanan RAM: `host RAM pressure (avail=1106 MiB < soft_floor=1280 MiB): released 768 MiB` → gunakan flag **`ram6g`** untuk `omp` dengan Q3

---

## 8. Opsi yang Diuji & Ditolak

| Opsi / Tool | Alasan Ditolak |
|---|---|
| `--prompt-batch 1536 / 2048` (Q2 64K) | OOM VRAM (`no VRAM for a prompt's buffers (2 MiB more)`) |
| `--leviathan --stochastic-mtp` | Decode turun ke `26,29–27,95 tok/s` (vs `31,74 tok/s`) |
| `--mtp-window 6` | Decode turun ke `29,45 tok/s` (vs `31,74 tok/s` di `win=4`) |
| `--cold-lut` | Load `64,5 s`, decode `IQ2_XXS` turun `30,5 → 22,2 tok/s` |
| `max 64k low` (`denseq4+cbias+defer4`) | Skor akurasi jatuh ke `3,20/5` (crash `TypeError`, bocor Mandarin) |
| `AD-IQ3_S` tanpa `--dense-requant` | OOM saat inferensi (`35` experts VRAM, `2 MiB more`) |
| `AD-IQ3_S` dengan `q4_k` | Load `44,9–47,6 s` (vs `4,6 s` dengan `q4_0`) |
| `jesdga95/basalt` | Hanya Blackwell `sm_120+` (GPU lokal Ampere `sm_86`) |
| `zagitta/gpu-unlock` | Tidak mendukung `GA107` (`10de:25ad`); minim efek di PCIe-bound GGUF |
| OC GPU / CPU | CPU terkunci; GPU baru `31,3/55 W` (bottleneck PCIe & CPU-MoE) |
| `STRATA_POLY_WARM_PIN_MIB=512` | Decode `AD-IQ2_XS` anjlok `22,6 → 10,62 tok/s` (`CPU 77,5 ms/gen`) |
| `STRATA_IO_THREADS=64` | Lebih lambat dari `32` (`25,70` vs `27,26 tok/s`, PLE wait naik `16,2 ms`) |
| `--kv q8_0 --kv-block-cache 1024` (tanpa `denseq40`) | OOM VRAM (`no VRAM for a prompt's buffer`) pada 4 GB VRAM |
| `--kv nvfp4 --kv-block-cache 4096` | Lebih lambat dari `2048` (`23,05` vs `24,82 tok/s`, kehilangan 95 expert VRAM) |

---

## 8b. A/B Tuning Lanjutan (`poly.18`: Exact QSA `nvfp4` KV + `bf16` Snap/Ckpt + `IO=32`)

Diukur pada RTX 2050 4 GB + i5-12450H + 14,9 GiB RAM (`64K` ctx, `temp=0.2`, `top_p=0.9`, `seed=42`, `192` decode):

| Kasus | Model | Prompt | Load | VRAM Exp | Hit | Prefill | Decode | Catatan |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `IO16_xs_bf16` | `AD-IQ2_XS` | `4K` | `2,9 s` | `805` | `32,5%` | `295,7` | `26,13` | `+35` expert dari `--snap-dtype bf16` |
| **`IO32_xs_bf16` (winner IO)** | `AD-IQ2_XS` | `4K` | **`1,0 s`** | **`805`** | **`34,5%`** | **`298,6`** | **`27,26`** | Sweet spot `STRATA_IO_THREADS=32` |
| `XS_12K_basinkv_wht4` | `AD-IQ2_XS` | `12K` | `3,0 s` | `805` | `31,3%` | `280,7` | `36,79` | `RAM_PRESS` |
| `XS_12K_kvacc_int8` | `AD-IQ2_XS` | `12K` | `1,6 s` | `766` | `33,0%` | `278,6` | `29,00` | `RAM_PRESS` |
| **`XS_12K_denseq40_nvfp4_b2048`** | **`AD-IQ2_XS`** | **`12K`** | **`4,0 s`** | **`1.064`** | **`36,4%`** | **`284,7`** | **`39,11` (+35%)** | **Exact QSA KV, 0 `RAM_PRESS`, `xsacc` baru** |
| `Q2_base_sweet` | `AD-IQ2_XXS` | `4K` | `2,0 s` | `854` | `32,4%` | `397,7` | `23,83` | Baseline |
| **`Q2_bf16_io32` (lossless)** | `AD-IQ2_XXS` | `4K` | **`1,1 s`** | **`892`** | **`34,9%`** | **`400,3`** | **`26,38` (+10,7%)** | Zero-loss `sweet` baru |
| **`Q2_denseq40_nvfp4_b2048`** | **`AD-IQ2_XXS`** | **`4K`** | **`3,5 s`** | **`1.179`** | **`44,4%`** | **`413,1`** | **`29,32` (+23,0%)** | **Exact QSA KV, `sweetacc` baru** |
| `Q3_base_q3fast` | `AD-IQ3_S` | `4K` | `4,9 s` | `743` | `33,9%` | `137,5` | `20,86` | `RAM_PRESS` |
| **`Q3_nvfp4_b1024`** | **`AD-IQ3_S`** | **`4K`** | **`3,8 s`** | `648` | `29,7%` | `136,4` | **`20,99`** | **Exact QSA KV, `q3acc` baru** |

**Verifikasi Live `--serve` (`xsacc`, `AD-IQ2_XS` + `denseq40` + `nvfp4 block-cache 2048` + `--shared-prefix-dir` + `warm_start`):**
- Ready `10,5 s`
- Session 1 (`4.487` tok cold prompt, coding `is_prime`): prefill **`334,2 tok/s`**, decode **`39,5 tok/s`**, drafts `167/194`, `exec()` **PASS 100%**
- Session 2 (`4.616` tok prompt + `tools`): prefill **`366,8 tok/s`**, decode **`35,9 tok/s`**, drafts `36/38`, exact tool name & JSON args **PASS 100%**
- Persistent disk prefix files tersimpan di `--shared-prefix-dir` (`prefix-*.bin`)

---

## 9. Ringkasan Preset Rekomendasi

| Kebutuhan | Perintah | Ekspektasi |
|---|---|---|
| **Agentic / Coding OpenCode & Hermes (Rekomendasi)** | `./run-qwen4-polystrata-server.sh xsacc 64k medium` | Load `4 s`, prefill `285–367 tok/s`, decode `35,9–39,5 tok/s`, Exact QSA `nvfp4` KV, `0` RAM press @12K |
| **Q2 Terkencang + Exact QSA KV** | `./run-qwen4-polystrata-server.sh sweetacc 64k medium` | Load `3,5 s`, prefill `413 tok/s`, decode `29,3 tok/s` (`1.179` VRAM exp, `44,4%` hit) |
| **Harian Lossless Q2 (6G RAM)** | `./run-qwen4-polystrata-server.sh sweet 64k medium` | Load `1,1–6 s`, prefill `400–502 tok/s`, decode `26–39 tok/s`, `4,33/5`, `0` CJK leak |
| **Debugging Berat 40K+ (Q3 Exact QSA KV)** | `./run-qwen4-polystrata-server.sh q3acc 64k medium` | Load `3,8 s`, prefill `~136 tok/s`, decode `~21,0 tok/s`, akurasi tertinggi |
| **Anti-Halusinasi Q3 (BasinKV)** | `./run-qwen4-polystrata-server.sh q3fast 64k medium` | Load `4,9–11 s`, prefill `~138–167 tok/s`, decode `24,6–28,2 tok/s`, `4,50/5` |
| **Q3 + Multitasking / Browser (6G RAM)** | `./run-qwen4-polystrata-server.sh q3ram6g 64k medium` | Hindari `host RAM pressure` di RAM 15 GiB |
| **TUI + Live Monitor + Auto-Merge LoRA** | `polystrata-tui` | Binary C zero-dep, grafik live Prefill delta/Decode/Input/Output, download terkategori & auto-merge LoRA |
