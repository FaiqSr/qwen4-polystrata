#!/usr/bin/env python3
"""Permanently merge Repair-LoRA.gguf into output.weight of a Qwen4 v6 Shard 1 GGUF.

Uses libggml-base.so for exact C dequantize/quantize (supports Q6_K and Q8_0).
Creates a `<model>.lora-merged` sidecar marker to prevent accidental double-merging.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LORA = REPO_ROOT / "models" / "qwen4-v6-q2" / "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
DEFAULT_GGML = REPO_ROOT / "llama-bin-cuda" / "llama-b13046" / "libggml-base.so"

TYPE_INFO = {
    8: ("Q8_0", "dequantize_row_q8_0", "quantize_row_q8_0_ref"),
    14: ("Q6_K", "dequantize_row_q6_K", "quantize_row_q6_K_ref"),
}


def parse_gguf(path: Path) -> tuple[int, dict, dict]:
    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8")

    def skip_val(f, t: int):
        fmts = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h",
            4: "<I", 5: "<i", 6: "<f", 7: "<?",
            10: "<Q", 11: "<q", 12: "<d",
        }
        if t in fmts:
            return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
        if t == 8:
            return read_str(f)
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            for _ in range(ln):
                skip_val(f, et)
            return None
        raise ValueError(f"Unsupported GGUF metadata value type: {t}")

    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path}")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        kv: dict = {}
        for _ in range(n_kv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            v = skip_val(f, t)
            kv[k] = v
            if k == "general.alignment":
                align = int(v)
        tensors: dict = {}
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        data_start = (f.tell() + align - 1) // align * align
        return data_start, kv, tensors


def merge_lora(model_path: Path, lora_path: Path, ggml_path: Path, *, force: bool = False, dry_run: bool = False) -> int:
    marker = Path(f"{model_path}.lora-merged")
    if marker.exists() and not force:
        print(f"[skip] Already merged (marker exists): {marker}")
        return 0
    if not model_path.exists():
        print(f"[error] Model file not found: {model_path}", file=sys.stderr)
        return 1
    if not lora_path.exists():
        print(f"[error] Repair-LoRA not found: {lora_path}", file=sys.stderr)
        return 1
    if not ggml_path.exists():
        print(f"[error] libggml-base.so not found: {ggml_path}", file=sys.stderr)
        return 1

    lds, lkv, lt = parse_gguf(lora_path)
    mds, _mkv, mt = parse_gguf(model_path)

    if "output.weight" not in mt:
        print(f"[skip] No output.weight tensor in {model_path.name}")
        return 0
    if "output.weight.lora_a" not in lt or "output.weight.lora_b" not in lt:
        print(f"[error] Missing output.weight LoRA tensors in {lora_path}", file=sys.stderr)
        return 1

    dims_w, ttype_w, off_w = mt["output.weight"]
    if ttype_w not in TYPE_INFO:
        print(f"[error] Unsupported output.weight type {ttype_w} (supported: Q8_0=8, Q6_K=14)", file=sys.stderr)
        return 1

    tname, deq_name, q_name = TYPE_INFO[ttype_w]
    K, N = dims_w
    alpha = float(lkv["adapter.lora.alpha"])
    rank = lt["output.weight.lora_a"][0][1]
    scale = alpha / rank

    lib = ctypes.CDLL(str(ggml_path))
    deq = getattr(lib, deq_name)
    qfn = getattr(lib, q_name)
    deq.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    deq.restype = None
    qfn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64]
    qfn.restype = None
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t

    row_bytes = int(lib.ggml_row_size(ttype_w, K))
    n_bytes = N * row_bytes
    print(f"[merge] {model_path.name} ({tname}, K={K}, N={N}, rank={rank}, alpha={alpha}, scale={scale}, {n_bytes/1e6:.1f} MB)")

    if dry_run:
        print("[dry-run] Would merge output.weight in place and write marker:", marker.name)
        return 0

    t0 = time.time()
    with lora_path.open("rb") as f:
        f.seek(lds + lt["output.weight.lora_a"][2])
        A = np.frombuffer(f.read(K * rank * 2), dtype=np.float16).astype(np.float32).reshape(rank, K)
        f.seek(lds + lt["output.weight.lora_b"][2])
        B = np.frombuffer(f.read(rank * N * 2), dtype=np.float16).astype(np.float32).reshape(N, rank)

    with model_path.open("r+b") as f:
        f.seek(mds + off_w)
        raw = bytearray(f.read(n_bytes))
        if len(raw) != n_bytes:
            raise RuntimeError(f"Short read on output.weight: {len(raw)} != {n_bytes}")

        raw_np = np.frombuffer(raw, dtype=np.uint8)
        w_f32 = np.empty((N, K), dtype=np.float32)
        deq(raw_np.ctypes.data, w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N * K)

        delta = (B @ A) * scale
        max_delta = float(np.max(np.abs(delta)))
        rel_l2 = float(np.linalg.norm(delta) / np.linalg.norm(w_f32))

        w_new = w_f32 + delta
        out_raw = np.empty(n_bytes, dtype=np.uint8)
        qfn(w_new.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_raw.ctypes.data, N * K)

        w_rt = np.empty((N, K), dtype=np.float32)
        deq(out_raw.ctypes.data, w_rt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N * K)
        req_err = float(np.max(np.abs(w_rt - w_new)))

        print(f"  max|delta|      = {max_delta:.5f}")
        print(f"  rel_L2          = {rel_l2:.5f}")
        print(f"  requant_max_err = {req_err:.5f}")

        if not (0.005 < max_delta < 0.05) or req_err > 0.02:
            raise RuntimeError(f"Sanity check failed (max_delta={max_delta}, req_err={req_err}); file NOT modified.")

        f.seek(mds + off_w)
        f.write(out_raw.tobytes())
        f.flush()
        os.fsync(f.fileno())

    marker.write_text(
        f"lora={lora_path.name}\nformat={tname}\nmax_delta={max_delta:.5f}\nrel_l2={rel_l2:.5f}\nrequant_max_err={req_err:.5f}\n",
        encoding="utf-8",
    )
    print(f"[ok] Merged in {time.time() - t0:.1f} s; marker written: {marker.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Repair-LoRA into Qwen4 v6 Shard 1 output.weight")
    ap.add_argument("model", type=Path, help="Path to Shard 1 GGUF file")
    ap.add_argument("--lora", type=Path, default=DEFAULT_LORA, help="Path to Repair-LoRA.gguf")
    ap.add_argument("--ggml-lib", type=Path, default=DEFAULT_GGML, help="Path to libggml-base.so")
    ap.add_argument("--force", action="store_true", help="Re-merge even if .lora-merged marker exists")
    ap.add_argument("--dry-run", action="store_true", help="Inspect and verify without modifying the GGUF")
    ns = ap.parse_args()
    return merge_lora(ns.model.resolve(), ns.lora.resolve(), ns.ggml_lib.resolve(), force=ns.force, dry_run=ns.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
