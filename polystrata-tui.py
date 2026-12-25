#!/usr/bin/env python3
"""Zero-dependency curses TUI launcher for PolyStrata (run-qwen4-polystrata-server.sh)."""

from __future__ import annotations

import curses
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAUNCHER = Path("/home/faiqsr/Documents/LLM/run-qwen4-polystrata-server.sh")
LLM_ROOT = Path("/home/faiqsr/Documents/LLM")
HF_BASE = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"

MODEL_CATALOG = [
    {
        "id": "q2_s1",
        "label": "Q2 AD-IQ2_XXS (Shard 1)",
        "size": "10.82 GiB",
        "note": "Paling kencang, rekomendasi harian (4 GB VRAM)",
        "dir": LLM_ROOT / "Qwen4-35B-A3B-Uncensored-v6",
        "file": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf",
    },
    {
        "id": "ple_s2",
        "label": "Shared PLE Table (Shard 2)",
        "size": "10.73 GiB",
        "note": "Wajib — dipakai bersama oleh Q2, Q2_XS, dan Q3",
        "dir": LLM_ROOT / "Qwen4-35B-A3B-Uncensored-v6",
        "file": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf",
    },
    {
        "id": "lora",
        "label": "Repair-LoRA Adapter",
        "size": "3.9 MiB",
        "note": "Untuk merge permanen ke output.weight Shard 1",
        "dir": LLM_ROOT / "Qwen4-35B-A3B-Uncensored-v6",
        "file": "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
    },
    {
        "id": "q3_s1",
        "label": "Q3 AD-IQ3_S (Shard 1)",
        "size": "18.22 GiB",
        "note": "Lebih akurat & anti-halusinasi (reuse Shard 2)",
        "dir": LLM_ROOT / "Qwen4-35B-A3B-Uncensored-v6-Q3",
        "file": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
    },
    {
        "id": "q2xs_s1",
        "label": "Q2 AD-IQ2_XS (Shard 1)",
        "size": "11.84 GiB",
        "note": "Opsi tengah antara XXS dan IQ3_S (reuse Shard 2)",
        "dir": LLM_ROOT / "Qwen4-35B-A3B-Uncensored-v6-XS",
        "file": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
    },
]

PRESETS = [
    ("sweet",   "Q2 · Lossless + anti-CJK + hemat swap (rekomendasi harian)"),
    ("q3fast",  "Q3 · AD-IQ3_S tuned (load 5s, 25–28 t/s, RAM agak rapat)"),
    ("lossless","Q2 · Default murni 100% lossless (coding/tool-calling)"),
    ("turbo",   "Q2 · Cepat (defer-rank 4, sedikit lossy)"),
    ("max",     "Q2 · Maksimal t/s (denseq4 + cbias + defer-rank 4, lossy)"),
    ("nodraft", "Q2 · Tanpa MTP draft (hemat VRAM maksimal)"),
]

CONTEXTS = ["32k", "64k", "96k", "128k", "200k"]
EFFORTS = ["off", "low", "medium", "high", "xhigh"]

OPT_FLAGS = [
    ("uncached", "Bypass OS page cache (kurangi swap)"),
    ("ram6g",    "Batasi RAM experts 6144 MiB (aman buat browser)"),
    ("dboost",   "Prioritaskan MTP draft experts di VRAM"),
    ("prefetch", "Async madvise prefetch saat prefill"),
    ("radix",    "Dynamic Radix prefix checkpointing"),
    ("latin",    "Draft vocab Latin (lebih kecil, kurangi CJK)"),
    ("nocjk",    "Blokir aksara Mandarin (script_filter=ban-cjk)"),
    ("hotq8",    "BasinKV hot-slab q8_0 (-47% VRAM hot-slab)"),
    ("denseq40", "Requant dense -> q4_0 (load 10x lebih cepat)"),
    ("denseq4",  "Requant dense -> q4_k"),
    ("denseq5",  "Requant dense -> q5_k"),
    ("cbias",    "Cache bias 0.3 untuk slot rank>=2"),
    ("q3",       "Paksa pakai model AD-IQ3_S (Q3)"),
]

PRESET_IMPLIES = {
    "sweet":  {"uncached", "ram6g", "dboost", "prefetch", "radix", "latin", "nocjk"},
    "q3fast": {"q3", "denseq40", "hotq8", "uncached", "dboost", "prefetch", "radix", "latin", "nocjk"},
    "max":    {"hotq8", "denseq4", "dboost", "cbias", "prefetch", "uncached", "ram6g", "nocjk"},
}


def query_sys_status() -> dict[str, str]:
    info = {"vram": "?", "ram": "?", "swap": "?", "port": "free"}
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip().splitlines()[0]
            used, free, total = [x.strip() for x in out.split(",")]
            info["vram"] = f"{used}/{total} MiB (free {free})"
        except Exception:
            pass
    try:
        mem = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0]) // 1024  # MiB
        tot = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", 0)
        info["ram"] = f"{tot - avail}/{tot} MiB (avail {avail})"
        stot = mem.get("SwapTotal", 0)
        sfree = mem.get("SwapFree", 0)
        info["swap"] = f"{stot - sfree}/{stot} MiB"
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ss", "-tlnH", "sport = :8080"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        if out:
            info["port"] = "IN USE"
    except Exception:
        pass
    return info


class TuiState:
    def __init__(self) -> None:
        self.preset_idx = 0      # sweet
        self.ctx_idx = 1         # 64k
        self.effort_idx = 2      # medium
        self.selected_flags: set[str] = set()
        self.section = 0         # 0=preset, 1=ctx, 2=effort, 3=flags
        self.flag_cursor = 0
        self.port = os.environ.get("PORT", "8080")

    def preset(self) -> str:
        return PRESETS[self.preset_idx][0]

    def build_command(self) -> list[str]:
        cmd = [str(LAUNCHER), self.preset(), CONTEXTS[self.ctx_idx], EFFORTS[self.effort_idx]]
        implied = PRESET_IMPLIES.get(self.preset(), set())
        for name, _ in OPT_FLAGS:
            if name in self.selected_flags and name not in implied:
                cmd.append(name)
        return cmd

    def display_command(self) -> str:
        cmd = self.build_command()
        cmd[0] = "./run-qwen4-polystrata-server.sh"
        prefix = f"PORT={self.port} " if self.port != "8080" else ""
        return prefix + " ".join(cmd)


def init_colors() -> None:
    if not curses.has_colors():
        return
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_CYAN, -1)     # title / accent
    curses.init_pair(2, curses.COLOR_GREEN, -1)    # ok / active
    curses.init_pair(3, curses.COLOR_YELLOW, -1)   # warn / implied
    curses.init_pair(4, curses.COLOR_RED, -1)      # busy
    curses.init_pair(5, curses.COLOR_BLACK, curses.COLOR_CYAN)  # selected row


def safe_addstr(stdscr, y: int, x: int, text: str, attr: int = 0) -> None:
    h, w = stdscr.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    stdscr.addnstr(y, x, text, max(0, w - x - 1), attr)


def draw(stdscr, st: TuiState, sysinfo: dict[str, str]) -> None:
    stdscr.erase()
    h, w = stdscr.getmaxyx()
    c_accent = curses.color_pair(1) | curses.A_BOLD
    c_ok = curses.color_pair(2) | curses.A_BOLD
    c_warn = curses.color_pair(3)
    c_busy = curses.color_pair(4) | curses.A_BOLD
    c_sel = curses.color_pair(5) | curses.A_BOLD

    y = 0
    safe_addstr(stdscr, y, 2, "PolyStrata Launcher TUI  (Qwen4-35B-A3B v6 + Repair-LoRA)", c_accent)
    y += 1
    safe_addstr(stdscr, y, 2, f"VRAM: {sysinfo['vram']}  |  RAM: {sysinfo['ram']}  |  Swap: {sysinfo['swap']}")
    y += 1
    port_attr = c_busy if sysinfo["port"] != "free" else c_ok
    safe_addstr(stdscr, y, 2, f"Port {st.port}: {sysinfo['port']}", port_attr)
    safe_addstr(stdscr, y, 24, "  [↑/↓ Tab] Navigasi  [←/→ Space] Pilih  [m] Download Model  [r] Refresh  [Enter] Run  [q] Quit", curses.A_DIM)
    y += 2

    # Section 0: Preset
    hdr_attr = c_accent if st.section == 0 else curses.A_BOLD
    safe_addstr(stdscr, y, 2, "1. Preset Mode", hdr_attr)
    y += 1
    for i, (name, desc) in enumerate(PRESETS):
        active = (i == st.preset_idx)
        focused = (st.section == 0 and active)
        marker = "●" if active else "○"
        line = f" {marker} {name:<9} {desc}"
        attr = c_sel if focused else (c_ok if active else 0)
        safe_addstr(stdscr, y, 2, line, attr)
        y += 1
    y += 1

    # Section 1: Context
    hdr_attr = c_accent if st.section == 1 else curses.A_BOLD
    safe_addstr(stdscr, y, 2, "2. Context:", hdr_attr)
    x = 16
    for i, ctx in enumerate(CONTEXTS):
        active = (i == st.ctx_idx)
        focused = (st.section == 1 and active)
        label = f" [{ctx}] " if active else f"  {ctx}  "
        attr = c_sel if focused else (c_ok if active else 0)
        safe_addstr(stdscr, y, x, label, attr)
        x += len(label) + 1
    y += 2

    # Section 2: Effort
    hdr_attr = c_accent if st.section == 2 else curses.A_BOLD
    safe_addstr(stdscr, y, 2, "3. Effort :", hdr_attr)
    x = 16
    for i, eff in enumerate(EFFORTS):
        active = (i == st.effort_idx)
        focused = (st.section == 2 and active)
        label = f" [{eff}] " if active else f"  {eff}  "
        attr = c_sel if focused else (c_ok if active else 0)
        safe_addstr(stdscr, y, x, label, attr)
        x += len(label) + 1
    y += 2

    # Section 3: Optional Flags (2 columns if wide enough)
    hdr_attr = c_accent if st.section == 3 else curses.A_BOLD
    safe_addstr(stdscr, y, 2, "4. Flag Opsional (Space untuk toggle; * = bawaan preset)", hdr_attr)
    y += 1
    implied = PRESET_IMPLIES.get(st.preset(), set())
    cols = 2 if w >= 98 else 1
    col_w = (w - 6) // cols
    for i, (name, desc) in enumerate(OPT_FLAGS):
        row = i // cols if cols == 2 else i
        col = i % cols if cols == 2 else 0
        yy = y + row
        if yy >= h - 3:
            break
        xx = 3 + col * col_w
        is_imp = name in implied
        is_on = name in st.selected_flags or is_imp
        box = "[*]" if is_imp else ("[x]" if is_on else "[ ]")
        focused = (st.section == 3 and i == st.flag_cursor)
        label = f"{box} {name:<9} {desc}"[: max(10, col_w - 2)]
        attr = c_sel if focused else (c_warn if is_imp else (c_ok if is_on else 0))
        safe_addstr(stdscr, yy, xx, label, attr)

    # Bottom command preview
    cmd_y = max(y + 1, h - 2)
    safe_addstr(stdscr, cmd_y - 1, 2, "─" * max(10, w - 4), curses.A_DIM)
    safe_addstr(stdscr, cmd_y, 2, "CMD: ", c_accent)
    safe_addstr(stdscr, cmd_y, 7, st.display_command(), curses.A_BOLD)
    stdscr.refresh()


def free_disk_gib(path: Path) -> str:
    try:
        usage = shutil.disk_usage(path)
        return f"{usage.free / (1024 ** 3):.1f} GiB"
    except Exception:
        return "?"


def model_status(entry: dict) -> tuple[str, str]:
    target = entry["dir"] / entry["file"]
    ctrl = entry["dir"] / (entry["file"] + ".aria2")
    if ctrl.exists():
        return ("PARTIAL", "resume tersedia")
    if target.exists():
        sz_gb = target.stat().st_size / (1024 ** 3)
        if sz_gb >= 0.1:
            return ("INSTALLED", f"{sz_gb:.2f} GiB")
        return ("INSTALLED", f"{target.stat().st_size / (1024 ** 2):.1f} MiB")
    return ("MISSING", entry["size"])


def build_download_cmd(entry: dict) -> list[str]:
    url = f"{HF_BASE}/{entry['file']}"
    target_dir = str(entry["dir"])
    out_name = entry["file"]
    if shutil.which("aria2c"):
        return [
            "aria2c", "-x", "16", "-s", "16", "-c",
            "--summary-interval=5",
            "-d", target_dir, "-o", out_name, url,
        ]
    return ["curl", "-L", "-C", "-", "-o", str(entry["dir"] / out_name), url]


def run_download_menu(stdscr) -> dict | None:
    curses.curs_set(0)
    stdscr.keypad(True)
    init_colors()
    cursor = 0
    c_accent = curses.color_pair(1) | curses.A_BOLD
    c_ok = curses.color_pair(2) | curses.A_BOLD
    c_warn = curses.color_pair(3) | curses.A_BOLD
    c_busy = curses.color_pair(4) | curses.A_BOLD
    c_sel = curses.color_pair(5) | curses.A_BOLD

    while True:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        safe_addstr(stdscr, 0, 2, "Download Model Manager  (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)", c_accent)
        tool_name = "aria2c (16 conn)" if shutil.which("aria2c") else "curl (resume)"
        safe_addstr(stdscr, 1, 2, f"Free disk: {free_disk_gib(LLM_ROOT)}  |  Downloader: {tool_name}")
        safe_addstr(stdscr, 2, 2, "[↑/↓] Pilih   [Enter] Download / Resume   [q / Esc] Kembali", curses.A_DIM)

        y = 4
        for i, entry in enumerate(MODEL_CATALOG):
            state, info = model_status(entry)
            focused = (i == cursor)
            if focused:
                attr = c_sel
            elif state == "INSTALLED":
                attr = c_ok
            elif state == "PARTIAL":
                attr = c_warn
            else:
                attr = 0
            line = f" [{state:<9}] {entry['label']:<28} {info:>10}   {entry['note']}"
            safe_addstr(stdscr, y, 2, line, attr)
            y += 1

        sel = MODEL_CATALOG[cursor]
        dest_y = max(y + 2, h - 3)
        safe_addstr(stdscr, dest_y - 1, 2, "─" * max(10, w - 4), curses.A_DIM)
        safe_addstr(stdscr, dest_y, 2, "Target: ", c_accent)
        safe_addstr(stdscr, dest_y, 10, str(sel["dir"] / sel["file"]))
        safe_addstr(stdscr, dest_y + 1, 2, "Note  : Jika file Repair-LoRA tersedia, merge ke output.weight setelah download.", curses.A_DIM)
        stdscr.refresh()

        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q"), 27):
            return None
        if ch in (curses.KEY_UP, ord("k")):
            cursor = (cursor - 1) % len(MODEL_CATALOG)
        elif ch in (curses.KEY_DOWN, ord("j")):
            cursor = (cursor + 1) % len(MODEL_CATALOG)
        elif ch in (10, 13, curses.KEY_ENTER):
            return sel


def run_download(entry: dict) -> None:
    entry["dir"].mkdir(parents=True, exist_ok=True)
    cmd = build_download_cmd(entry)
    print(f"\n=== Downloading {entry['label']} ({entry['size']}) ===", flush=True)
    print(f"CMD: {' '.join(cmd)}\n", flush=True)
    try:
        rc = subprocess.call(cmd)
        if rc == 0:
            print(f"\nSelesai: {entry['dir'] / entry['file']}", flush=True)
        else:
            print(f"\nDownload berhenti (exit {rc}). Bisa dilanjutkan lagi dari menu Download Model.", flush=True)
    except KeyboardInterrupt:
        print("\nDibatalkan oleh user. Progress tersimpan dan bisa di-resume.", flush=True)
    try:
        input("\nTekan Enter untuk kembali ke TUI...")
    except EOFError:
        pass


def run_tui(stdscr) -> tuple[str, object]:
    curses.curs_set(0)
    stdscr.keypad(True)
    init_colors()
    st = TuiState()
    sysinfo = query_sys_status()

    while True:
        draw(stdscr, st, sysinfo)
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q"), 27):
            return ("quit", None)
        if ch in (ord("m"), ord("M")):
            return ("download_menu", None)
        if ch in (ord("r"), ord("R")):
            sysinfo = query_sys_status()
            continue
        if ch in (10, 13, curses.KEY_ENTER):
            return ("run", st.build_command())
        if ch == 9:  # Tab
            st.section = (st.section + 1) % 4
            continue
        if ch == curses.KEY_BTAB:
            st.section = (st.section - 1) % 4
            continue

        if st.section == 0:
            if ch in (curses.KEY_UP, ord("k")):
                st.preset_idx = (st.preset_idx - 1) % len(PRESETS)
            elif ch in (curses.KEY_DOWN, ord("j")):
                st.preset_idx = (st.preset_idx + 1) % len(PRESETS)
            elif ch in (curses.KEY_RIGHT, ord(" ")):
                st.section = 1
        elif st.section == 1:
            if ch in (curses.KEY_LEFT, ord("h")):
                st.ctx_idx = (st.ctx_idx - 1) % len(CONTEXTS)
            elif ch in (curses.KEY_RIGHT, ord("l")):
                st.ctx_idx = (st.ctx_idx + 1) % len(CONTEXTS)
            elif ch in (curses.KEY_UP, ord("k")):
                st.section = 0
            elif ch in (curses.KEY_DOWN, ord("j"), ord(" ")):
                st.section = 2
        elif st.section == 2:
            if ch in (curses.KEY_LEFT, ord("h")):
                st.effort_idx = (st.effort_idx - 1) % len(EFFORTS)
            elif ch in (curses.KEY_RIGHT, ord("l")):
                st.effort_idx = (st.effort_idx + 1) % len(EFFORTS)
            elif ch in (curses.KEY_UP, ord("k")):
                st.section = 1
            elif ch in (curses.KEY_DOWN, ord("j"), ord(" ")):
                st.section = 3
        elif st.section == 3:
            if ch in (curses.KEY_UP, ord("k")):
                if st.flag_cursor == 0:
                    st.section = 2
                else:
                    st.flag_cursor -= 1
            elif ch in (curses.KEY_DOWN, ord("j")):
                st.flag_cursor = (st.flag_cursor + 1) % len(OPT_FLAGS)
            elif ch == ord(" "):
                fname = OPT_FLAGS[st.flag_cursor][0]
                if fname in st.selected_flags:
                    st.selected_flags.remove(fname)
                else:
                    st.selected_flags.add(fname)


def main() -> int:
    if "--print-default" in sys.argv:
        st = TuiState()
        print(st.display_command())
        return 0
    if "--list-models" in sys.argv:
        for entry in MODEL_CATALOG:
            state, info = model_status(entry)
            print(f"[{state:<9}] {entry['label']:<28} {info:>10}  {entry['dir'] / entry['file']}")
        return 0
    if not LAUNCHER.exists():
        print(f"Launcher not found: {LAUNCHER}", file=sys.stderr)
        return 1
    while True:
        action, payload = curses.wrapper(run_tui)
        if action == "quit":
            return 0
        if action == "download_menu":
            while True:
                entry = curses.wrapper(run_download_menu)
                if not entry:
                    break
                run_download(entry)
            continue
        if action == "run" and isinstance(payload, list):
            print(f"\nMenjalankan: {' '.join(payload)}\n", flush=True)
            os.execv(payload[0], payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
