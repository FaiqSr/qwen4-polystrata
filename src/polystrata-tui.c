/*
 * polystrata-tui.c — Zero-dependency native Linux TUI launcher for PolyStrata.
 * Uses only POSIX termios + ANSI escape codes (no ncurses/Python needed).
 *
 * Build: make (or gcc -Os -s -Wall -Wextra -o polystrata-tui src/polystrata-tui.c)
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define LLM_ROOT "/home/faiqsr/Documents/LLM"
#define LAUNCHER LLM_ROOT "/run-qwen4-polystrata-server.sh"
#define HF_BASE  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"

typedef struct {
    const char *name;
    const char *desc;
    const char *detail;
    const char *implied; /* comma-separated flag names */
} Preset;

static const Preset PRESETS[] = {
    {"sweet",    "Q2 · Harian lossless + hemat swap (6G RAM)",
                 "Model AD-IQ2_XXS (100% lossless) · BasinKV paged + snap/ckpt bf16 + shared-prefix · ~26–39 t/s, aman buat browser.",
                 ",uncached,ram6g,dboost,prefetch,radix,latin,nocjk,"},
    {"sweetacc", "Q2 · Exact QSA KV + denseq40 (terkencang 40K+)",
                 "Model AD-IQ2_XXS · Exact KV nvfp4 (blk=2048) + q4_0 dense (+325 VRAM exp, 44% hit, +23% decode, 0 RAM press).",
                 ",nvfp4kv,denseq40,uncached,ram6g,dboost,prefetch,radix,latin,nocjk,"},
    {"xs",       "Q2_XS · Mid-tier lossless hemat RAM (6G RAM)",
                 "Model AD-IQ2_XS (11.8G) · BasinKV paged + snap/ckpt bf16 · RAM pool 6G (cocok kalau browser berat).",
                 ",q2xs,uncached,ram6g,dboost,prefetch,radix,latin,nocjk,"},
    {"xsfast",   "Q2_XS · Mid-tier lossless penuh (7.5G RAM)",
                 "Model AD-IQ2_XS · BasinKV paged + snap/ckpt bf16 · RAM pool 7.5G (prefill ~300–380 t/s, decode ~27–37 t/s).",
                 ",q2xs,uncached,dboost,prefetch,radix,latin,nocjk,"},
    {"xsacc",    "Q2_XS · REKOMENDASI AGENTIC (Exact QSA KV + q4_0)",
                 "Model AD-IQ2_XS · Exact KV nvfp4 (blk=2048) + q4_0 dense (1064 VRAM exp, 39 t/s @12K, 0 RAM press, anti-loop 40K+).",
                 ",q2xs,nvfp4kv,denseq40,uncached,dboost,prefetch,radix,latin,nocjk,"},
    {"q3ram6g",  "Q3 · AD-IQ3_S hemat RAM untuk browser (6G RAM)",
                 "Model AD-IQ3_S (q4_0, load 4–5s) · BasinKV paged + hotq8 · RAM pool 6G. Akurasi Q3 tetap aman multitasking.",
                 ",q3,denseq40,hotq8,uncached,ram6g,dboost,prefetch,radix,latin,nocjk,"},
    {"q3fast",   "Q3 · AD-IQ3_S kencang (8G RAM, load 4–5s)",
                 "Model AD-IQ3_S (q4_0) · BasinKV paged + hotq8 · RAM pool 8G. Anti-halusinasi kuat, prefill ~138–156 t/s.",
                 ",q3,denseq40,hotq8,uncached,dboost,prefetch,radix,latin,nocjk,"},
    {"q3acc",    "Q3 · Debugging berat 40K+ (Exact QSA KV + 8G RAM)",
                 "Model AD-IQ3_S (q4_0, load 3.8s) · Exact KV nvfp4 (blk=1024) · Akurasi & anti-halusinasi tertinggi untuk 40K+.",
                 ",q3,denseq40,nvfp4kv,uncached,dboost,prefetch,radix,latin,nocjk,"},
    {"lossless", "Q2 · Default murni 100% lossless (coding/tool-calling)",
                 "Model AD-IQ2_XXS tanpa flag ekstra · pakai OS page cache (bisa naikkan swap) · script_filter=auto.",
                 ","},
    {"turbo",    "Q2 · Cepat (defer-rank 4, sedikit lossy)",
                 "Model AD-IQ2_XXS + --defer-rank 4 · lebih kencang, tapi akurasi edit/tool-calling sedikit turun.",
                 ","},
    {"max",      "Q2 · Maksimal t/s (denseq4 + cbias + defer-rank 4, lossy)",
                 "Stacking flag lossy untuk speed mentok · tidak disarankan untuk debugging/coding ketat.",
                 ",hotq8,denseq4,dboost,cbias,prefetch,uncached,ram6g,nocjk,"},
    {"nodraft",  "Q2 · Tanpa MTP draft (hemat VRAM maksimal)",
                 "Matikan MTP draft head · decode lebih pelan, cocok kalau butuh sisa VRAM ekstra atau konteks sangat panjang.",
                 ","},
};
static const int NUM_PRESETS = (int)(sizeof(PRESETS) / sizeof(PRESETS[0]));

static const char *CONTEXTS[] = {"32k", "64k", "96k", "128k", "200k"};
static const int NUM_CONTEXTS = 5;

static const char *EFFORTS[] = {"off", "low", "medium", "high", "xhigh"};
static const int NUM_EFFORTS = 5;

typedef struct {
    const char *name;
    const char *desc;
} OptFlag;

static const OptFlag OPT_FLAGS[] = {
    {"uncached", "Bypass OS page cache (kurangi swap)"},
    {"ram6g",    "Batasi RAM experts 6144 MiB (aman buat browser)"},
    {"dboost",   "Prioritaskan MTP draft experts di VRAM"},
    {"prefetch", "Async madvise prefetch saat prefill"},
    {"radix",    "Dynamic Radix prefix checkpointing"},
    {"latin",    "Draft vocab Latin (lebih kecil, kurangi CJK)"},
    {"nocjk",    "Blokir aksara Mandarin (script_filter=ban-cjk)"},
    {"hotq8",    "BasinKV hot-slab q8_0 (-47% VRAM hot-slab)"},
    {"kvacc",    "BasinKV int8 + quest + res=4096 + cap=16"},
    {"nvfp4kv",  "Exact QSA KV nvfp4 block-cache (ganti BasinKV)"},
    {"pbias",    "Cache bias 0.5 khusus delta prefill <=256 tok"},
    {"denseq40", "Requant dense -> q4_0 (load 4s, +325..447 VRAM exp)"},
    {"denseq4",  "Requant dense -> q4_k"},
    {"denseq5",  "Requant dense -> q5_k"},
    {"cbias",    "Cache bias 0.3 untuk slot rank>=2"},
    {"q2xs",     "Paksa pakai model AD-IQ2_XS (Q2_XS)"},
    {"q3",       "Paksa pakai model AD-IQ3_S (Q3)"},
};
static const int NUM_FLAGS = (int)(sizeof(OPT_FLAGS) / sizeof(OPT_FLAGS[0]));

typedef struct {
    const char *category;
    const char *label;
    const char *size;
    const char *note;
    const char *dir;
    const char *file;
} ModelEntry;

static const ModelEntry MODELS[] = {
    {"Model Utama (Shard 1 — auto-merge Repair-LoRA)",
     "Q2 AD-IQ2_XXS (Shard 1)",   "10.82 GiB", "Paling kencang, rekomendasi harian (4 GB VRAM)",
     LLM_ROOT "/models/qwen4-v6-q2",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"},
    {"Model Utama (Shard 1 — auto-merge Repair-LoRA)",
     "Q2 AD-IQ2_XS (Shard 1)",    "11.84 GiB", "Opsi tengah antara XXS dan IQ3_S (reuse Shard 2)",
     LLM_ROOT "/models/qwen4-v6-xs",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"},
    {"Model Utama (Shard 1 — auto-merge Repair-LoRA)",
     "Q3 AD-IQ3_S (Shard 1)",     "18.22 GiB", "Lebih akurat & anti-halusinasi (reuse Shard 2)",
     LLM_ROOT "/models/qwen4-v6-q3",
     "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"},
    {"File Pendukung (Wajib)",
     "Shared PLE Table (Shard 2)","10.73 GiB", "Wajib — dipakai bersama oleh Q2, Q2_XS, dan Q3",
     LLM_ROOT "/models/qwen4-v6-q2",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"},
    {"File Pendukung (Wajib)",
     "Repair-LoRA Adapter",       "3.9 MiB",   "Untuk merge permanen ke output.weight Shard 1",
     LLM_ROOT "/models/qwen4-v6-q2",
     "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"},
};
static const int NUM_MODELS = (int)(sizeof(MODELS) / sizeof(MODELS[0]));

typedef struct {
    char vram[96];
    char ram[96];
    char swap[96];
    int port_busy;
} SysInfo;

static struct termios g_orig_termios;
static int g_raw_active = 0;
static pid_t g_child_pgid = 0;

static void stop_child_server(void) {
    if (g_child_pgid > 0) {
        kill(-g_child_pgid, SIGTERM);
        for (int i = 0; i < 30; i++) {
            if (waitpid(g_child_pgid, NULL, WNOHANG) != 0) {
                g_child_pgid = 0;
                return;
            }
            usleep(100000);
        }
        kill(-g_child_pgid, SIGKILL);
        waitpid(g_child_pgid, NULL, 0);
        g_child_pgid = 0;
    }
}

static void restore_term(void) {
    if (g_raw_active) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
        fputs("\033[?25h\033[?1049l\033[0m", stdout);
        fflush(stdout);
        g_raw_active = 0;
    }
}

static void on_signal(int sig) {
    (void)sig;
    if (g_child_pgid > 0) kill(-g_child_pgid, SIGTERM);
    restore_term();
    _exit(128 + sig);
}

static int enter_raw(void) {
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) return -1;
    struct termios raw = g_orig_termios;
    raw.c_lflag &= ~(ICANON | ECHO | ISIG);
    raw.c_iflag &= ~(IXON | ICRNL);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return -1;
    g_raw_active = 1;
    atexit(restore_term);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    fputs("\033[?1049h\033[?25l", stdout);
    fflush(stdout);
    return 0;
}

static int read_cmd_line(const char *cmd, char *buf, size_t cap) {
    buf[0] = '\0';
    FILE *fp = popen(cmd, "r");
    if (!fp) return -1;
    if (!fgets(buf, (int)cap, fp)) {
        pclose(fp);
        return -1;
    }
    pclose(fp);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
    return 0;
}

static int has_cmd(const char *name) {
    char cmd[128], out[16];
    snprintf(cmd, sizeof(cmd), "command -v %s >/dev/null 2>&1 && echo 1 || echo 0", name);
    return read_cmd_line(cmd, out, sizeof(out)) == 0 && out[0] == '1';
}

static void query_sysinfo(SysInfo *si, const char *port) {
    snprintf(si->vram, sizeof(si->vram), "?");
    snprintf(si->ram, sizeof(si->ram), "?");
    snprintf(si->swap, sizeof(si->swap), "?");
    si->port_busy = 0;

    char line[128];
    if (read_cmd_line("nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null",
                      line, sizeof(line)) == 0) {
        int u = 0, f = 0, t = 0;
        if (sscanf(line, " %d , %d , %d", &u, &f, &t) == 3)
            snprintf(si->vram, sizeof(si->vram), "%d/%d MiB (free %d)", u, t, f);
    }

    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        long mem_tot = 0, mem_avail = 0, swp_tot = 0, swp_free = 0;
        while (fgets(line, sizeof(line), mf)) {
            long val = 0;
            if (sscanf(line, "MemTotal: %ld", &val) == 1) mem_tot = val / 1024;
            else if (sscanf(line, "MemAvailable: %ld", &val) == 1) mem_avail = val / 1024;
            else if (sscanf(line, "SwapTotal: %ld", &val) == 1) swp_tot = val / 1024;
            else if (sscanf(line, "SwapFree: %ld", &val) == 1) swp_free = val / 1024;
        }
        fclose(mf);
        snprintf(si->ram, sizeof(si->ram), "%ld/%ld MiB (avail %ld)", mem_tot - mem_avail, mem_tot, mem_avail);
        snprintf(si->swap, sizeof(si->swap), "%ld/%ld MiB", swp_tot - swp_free, swp_tot);
    }

    char cmd[128];
    snprintf(cmd, sizeof(cmd), "ss -tlnH 'sport = :%s' 2>/dev/null", port);
    if (read_cmd_line(cmd, line, sizeof(line)) == 0 && line[0] != '\0') si->port_busy = 1;
}

static int flag_implied(int preset_idx, const char *flag) {
    char needle[64];
    snprintf(needle, sizeof(needle), ",%s,", flag);
    return strstr(PRESETS[preset_idx].implied, needle) != NULL;
}

static void get_model_status(const ModelEntry *m, const char **state_out, char *info_out, size_t cap) {
    char path[512], ctrl[528];
    struct stat st;
    snprintf(path, sizeof(path), "%s/%s", m->dir, m->file);
    snprintf(ctrl, sizeof(ctrl), "%s.aria2", path);
    if (stat(ctrl, &st) == 0) {
        *state_out = "PARTIAL";
        snprintf(info_out, cap, "resume");
        return;
    }
    if (stat(path, &st) == 0) {
        *state_out = "INSTALLED";
        double gib = (double)st.st_size / (1024.0 * 1024.0 * 1024.0);
        if (gib >= 0.1) snprintf(info_out, cap, "%.2f GiB", gib);
        else snprintf(info_out, cap, "%.1f MiB", (double)st.st_size / (1024.0 * 1024.0));
        return;
    }
    *state_out = "MISSING";
    snprintf(info_out, cap, "%s", m->size);
}

static void get_free_disk(const char *path, char *out, size_t cap) {
    struct statvfs v;
    if (statvfs(path, &v) == 0) {
        double gib = (double)v.f_bavail * (double)v.f_frsize / (1024.0 * 1024.0 * 1024.0);
        snprintf(out, cap, "%.1f GiB", gib);
    } else {
        snprintf(out, cap, "?");
    }
}

enum { KEY_UP = 1001, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_ESC, KEY_TAB, KEY_ENTER };

static int read_key(void) {
    unsigned char c = 0;
    if (read(STDIN_FILENO, &c, 1) != 1) return -1;
    if (c == '\033') {
        struct timeval tv = {0, 25000};
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        if (select(STDIN_FILENO + 1, &fds, NULL, NULL, &tv) <= 0) return KEY_ESC;
        unsigned char seq[2] = {0, 0};
        if (read(STDIN_FILENO, &seq[0], 1) != 1) return KEY_ESC;
        if (seq[0] == '[' && read(STDIN_FILENO, &seq[1], 1) == 1) {
            if (seq[1] == 'A') return KEY_UP;
            if (seq[1] == 'B') return KEY_DOWN;
            if (seq[1] == 'C') return KEY_RIGHT;
            if (seq[1] == 'D') return KEY_LEFT;
        }
        return KEY_ESC;
    }
    if (c == '\t') return KEY_TAB;
    if (c == '\r' || c == '\n') return KEY_ENTER;
    return c;
}

static int get_term_width(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20) return ws.ws_col;
    return 100;
}

static void build_cmd_str(int preset_idx, int ctx_idx, int eff_idx, const int *sel, const char *port,
                          char *out, size_t cap, int display) {
    size_t n = 0;
    if (display && strcmp(port, "8080") != 0)
        n += (size_t)snprintf(out + n, cap - n, "PORT=%s ", port);
    n += (size_t)snprintf(out + n, cap - n, "%s %s %s %s",
                          display ? "./run-qwen4-polystrata-server.sh" : LAUNCHER,
                          PRESETS[preset_idx].name, CONTEXTS[ctx_idx], EFFORTS[eff_idx]);
    for (int i = 0; i < NUM_FLAGS && n + 16 < cap; i++) {
        if (sel[i] && !flag_implied(preset_idx, OPT_FLAGS[i].name))
            n += (size_t)snprintf(out + n, cap - n, " %s", OPT_FLAGS[i].name);
    }
}

static void draw_main(int preset_idx, int ctx_idx, int eff_idx, const int *sel,
                      int section, int flag_cur, const SysInfo *si, const char *port) {
    int w = get_term_width();
    char cmd[512];
    build_cmd_str(preset_idx, ctx_idx, eff_idx, sel, port, cmd, sizeof(cmd), 1);

    printf("\033[H\033[2J");
    printf("  \033[1;36mPolyStrata Launcher TUI\033[0m  (Qwen4-35B-A3B v6 + Repair-LoRA)\n");
    printf("  VRAM: %s  |  RAM: %s  |  Swap: %s\n", si->vram, si->ram, si->swap);
    printf("  Port %s: %s%s\033[0m   \033[2m[↑/↓ Tab] Nav  [←/→ Space] Pilih  [m] Download  [r] Refresh  [Enter] Run  [q] Quit\033[0m\n\n",
           port, si->port_busy ? "\033[1;31m" : "\033[1;32m", si->port_busy ? "IN USE" : "free");

    printf("  %s1. Preset Mode\033[0m\n", section == 0 ? "\033[1;36m" : "\033[1m");
    for (int i = 0; i < NUM_PRESETS; i++) {
        int active = (i == preset_idx);
        int focused = (section == 0 && active);
        const char *clr = focused ? "\033[1;30;46m" : (active ? "\033[1;32m" : "");
        printf("  %s %s %-9s %s\033[0m\n", clr, active ? "●" : "○", PRESETS[i].name, PRESETS[i].desc);
    }
    printf("  \033[2mInfo: %.*s\033[0m\n", w - 8, PRESETS[preset_idx].detail);
    printf("\n  %s2. Context:\033[0m  ", section == 1 ? "\033[1;36m" : "\033[1m");
    for (int i = 0; i < NUM_CONTEXTS; i++) {
        int active = (i == ctx_idx);
        int focused = (section == 1 && active);
        const char *clr = focused ? "\033[1;30;46m" : (active ? "\033[1;32m" : "");
        printf("%s%s%s%s\033[0m  ", clr, active ? "[" : " ", CONTEXTS[i], active ? "]" : " ");
    }
    printf("\n\n  %s3. Effort :\033[0m  ", section == 2 ? "\033[1;36m" : "\033[1m");
    for (int i = 0; i < NUM_EFFORTS; i++) {
        int active = (i == eff_idx);
        int focused = (section == 2 && active);
        const char *clr = focused ? "\033[1;30;46m" : (active ? "\033[1;32m" : "");
        printf("%s%s%s%s\033[0m  ", clr, active ? "[" : " ", EFFORTS[i], active ? "]" : " ");
    }
    printf("\n\n  %s4. Flag Opsional (Space untuk toggle; * = bawaan preset)\033[0m\n",
           section == 3 ? "\033[1;36m" : "\033[1m");

    int cols = (w >= 102) ? 2 : 1;
    int col_w = (cols == 2) ? (w - 6) / 2 : w - 4;
    int rows = (NUM_FLAGS + cols - 1) / cols;
    for (int r = 0; r < rows; r++) {
        printf("  ");
        for (int c = 0; c < cols; c++) {
            int i = r * cols + c;
            if (i >= NUM_FLAGS) break;
            int imp = flag_implied(preset_idx, OPT_FLAGS[i].name);
            int on = sel[i] || imp;
            int foc = (section == 3 && i == flag_cur);
            const char *box = imp ? "[*]" : (on ? "[x]" : "[ ]");
            const char *clr = foc ? "\033[1;30;46m" : (imp ? "\033[33m" : (on ? "\033[1;32m" : ""));
            char cell[128];
            snprintf(cell, sizeof(cell), "%s %-9s %s", box, OPT_FLAGS[i].name, OPT_FLAGS[i].desc);
            if ((int)strlen(cell) > col_w - 2) cell[col_w - 2] = '\0';
            printf("%s%-*s\033[0m", clr, col_w - 1, cell);
        }
        printf("\n");
    }

    printf("\n  \033[2m");
    for (int i = 0; i < w - 4 && i < 110; i++) printf("─");
    printf("\033[0m\n  \033[1;36mCMD:\033[0m \033[1m%s\033[0m\n", cmd);
    fflush(stdout);
}

static int mkdir_p(const char *path) {
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", path);
    return system(cmd);
}

static int is_shard1_model(const ModelEntry *m) {
    return strstr(m->file, "-00001-of-00002.gguf") != NULL;
}

static int run_lora_merge(const ModelEntry *m) {
    char model_path[512];
    char marker[544];
    struct stat st;
    snprintf(model_path, sizeof(model_path), "%s/%s", m->dir, m->file);
    snprintf(marker, sizeof(marker), "%s.lora-merged", model_path);
    if (stat(model_path, &st) != 0) {
        printf("\nModel belum ada: %s\n", model_path);
        return -1;
    }
    if (stat(marker, &st) == 0) {
        printf("\nRepair-LoRA sudah ter-merge: %s\n", marker);
        return 0;
    }
    const char *py = "/home/faiqsr/.local/share/strata/terminal/current/python/bin/python3";
    const char *script = LLM_ROOT "/scripts/merge-repair-lora.py";
    if (stat(script, &st) != 0) {
        printf("\nScript merge tidak ditemukan: %s\n", script);
        return -1;
    }
    printf("\n=== Merging Repair-LoRA ke %s ===\n", m->label);
    pid_t pid = fork();
    if (pid == 0) {
        if (stat(py, &st) == 0) execl(py, py, script, model_path, (char *)NULL);
        else execlp("python3", "python3", script, model_path, (char *)NULL);
        perror("exec merge-repair-lora");
        _exit(127);
    } else if (pid > 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    }
    return -1;
}

static void run_download_menu(void) {
    int cur = 0;
    int use_aria = has_cmd("aria2c");
    while (1) {
        char free_disk[32];
        get_free_disk(LLM_ROOT, free_disk, sizeof(free_disk));
        printf("\033[H\033[2J");
        printf("  \033[1;36mDownload Model Manager\033[0m  (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)\n");
        printf("  Free disk: %s  |  Downloader: %s\n", free_disk, use_aria ? "aria2c (16 conn)" : "curl (resume)");
        printf("  \033[2m[↑/↓] Pilih   [Enter] Download + Auto-Merge LoRA   [g] Merge LoRA Manual   [q / Esc] Kembali\033[0m\n\n");

        const char *last_cat = NULL;
        for (int i = 0; i < NUM_MODELS; i++) {
            if (!last_cat || strcmp(last_cat, MODELS[i].category) != 0) {
                if (last_cat) printf("\n");
                printf("  \033[1;33m%s\033[0m\n", MODELS[i].category);
                last_cat = MODELS[i].category;
            }
            const char *state = NULL;
            char info[32];
            get_model_status(&MODELS[i], &state, info, sizeof(info));
            int merged = 0;
            if (is_shard1_model(&MODELS[i]) && strcmp(state, "INSTALLED") == 0) {
                char marker[544];
                struct stat st;
                snprintf(marker, sizeof(marker), "%s/%s.lora-merged", MODELS[i].dir, MODELS[i].file);
                merged = (stat(marker, &st) == 0);
            }
            int foc = (i == cur);
            const char *clr = foc ? "\033[1;30;46m" :
                              (strcmp(state, "INSTALLED") == 0 ? "\033[1;32m" :
                               (strcmp(state, "PARTIAL") == 0 ? "\033[1;33m" : ""));
            printf("  %s [%-9s] %-27s %10s %s %s\033[0m\n",
                   clr, state, MODELS[i].label, info,
                   merged ? "[LoRA✓]" : (is_shard1_model(&MODELS[i]) && strcmp(state, "INSTALLED") == 0 ? "[LoRA?]" : "       "),
                   MODELS[i].note);
        }
        printf("\n  \033[1;36mTarget:\033[0m %s/%s\n", MODELS[cur].dir, MODELS[cur].file);
        printf("  \033[2mNote  : Shard 1 otomatis di-merge Repair-LoRA setelah download (pakai scripts/merge-repair-lora.py).\033[0m\n");
        fflush(stdout);

        int k = read_key();
        if (k == 'q' || k == 'Q' || k == KEY_ESC) return;
        if (k == KEY_UP || k == 'k') cur = (cur - 1 + NUM_MODELS) % NUM_MODELS;
        else if (k == KEY_DOWN || k == 'j') cur = (cur + 1) % NUM_MODELS;
        else if (k == 'g' || k == 'G') {
            const ModelEntry *m = &MODELS[cur];
            if (is_shard1_model(m)) {
                restore_term();
                run_lora_merge(m);
                printf("\nTekan Enter untuk kembali ke TUI...");
                fflush(stdout);
                getchar();
                enter_raw();
            }
        }
        else if (k == KEY_ENTER) {
            const ModelEntry *m = &MODELS[cur];
            restore_term();
            mkdir_p(m->dir);
            char url[512];
            snprintf(url, sizeof(url), "%s/%s", HF_BASE, m->file);
            printf("\n=== Downloading %s (%s) ===\n", m->label, m->size);
            pid_t pid = fork();
            if (pid == 0) {
                if (use_aria) {
                    execlp("aria2c", "aria2c", "-x", "16", "-s", "16", "-c",
                           "--summary-interval=5", "-d", m->dir, "-o", m->file, url, (char *)NULL);
                } else {
                    char dest[512];
                    snprintf(dest, sizeof(dest), "%s/%s", m->dir, m->file);
                    execlp("curl", "curl", "-L", "-C", "-", "-o", dest, url, (char *)NULL);
                }
                perror("exec downloader");
                _exit(127);
            } else if (pid > 0) {
                int status = 0;
                waitpid(pid, &status, 0);
                if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                    printf("\nSelesai: %s/%s\n", m->dir, m->file);
                    if (is_shard1_model(m)) {
                        run_lora_merge(m);
                    } else if (strstr(m->file, "Repair-LoRA.gguf") != NULL) {
                        for (int j = 0; j < NUM_MODELS; j++) {
                            if (is_shard1_model(&MODELS[j])) {
                                char mp[512], mk[544];
                                struct stat st;
                                snprintf(mp, sizeof(mp), "%s/%s", MODELS[j].dir, MODELS[j].file);
                                snprintf(mk, sizeof(mk), "%s.lora-merged", mp);
                                if (stat(mp, &st) == 0 && stat(mk, &st) != 0) {
                                    run_lora_merge(&MODELS[j]);
                                }
                            }
                        }
                    }
                } else {
                    printf("\nDownload berhenti. Bisa dilanjutkan lagi dari menu Download Model.\n");
                }
            }
            printf("\nTekan Enter untuk kembali ke TUI...");
            fflush(stdout);
            getchar();
            enter_raw();
        }
    }
}

#define LOG_RING 14
#define LOG_LINE_LEN 200
#define HIST_LEN 36

typedef struct {
    double vals[HIST_LEN];
    int head;
    int count;
    double last;
    double peak;
    double sum;
    int total_n;
} Series;

static void series_push(Series *s, double v) {
    if (v < 0.0) v = 0.0;
    s->vals[s->head] = v;
    s->head = (s->head + 1) % HIST_LEN;
    if (s->count < HIST_LEN) s->count++;
    s->last = v;
    if (v > s->peak) s->peak = v;
    s->sum += v;
    s->total_n++;
}

static double series_avg(const Series *s) {
    return (s->total_n > 0) ? (s->sum / (double)s->total_n) : 0.0;
}

typedef struct {
    char state[24];       /* LOADING, READY, PREFILL, THINKING, ANSWERING, TOOL, STOPPED */
    char url[96];
    char activity[96];
    long cur_tok;
    long total_tok;
    long elapsed_s;
    long last_prompt_tok;
    long prefill_base_tok;
    long prefill_base_s;
    long prefill_last_s;
    double last_prefill_tps;
    double cur_tps;
    double peak_tps;
    double cache_hit;
    int has_cache_hit;
    int total_reqs;
    Series hist_prefill;  /* prefill tok/s per request */
    Series hist_decode;   /* decode tok/s live samples */
    Series hist_input;    /* input prompt tokens per request */
    Series hist_output;   /* output generated tokens per request */
    char last_done[160];
    char logs[LOG_RING][LOG_LINE_LEN];
    int log_head;
    int log_count;
} MonitorState;

static void mon_push_log(MonitorState *ms, const char *line) {
    if (!line || !*line) return;
    snprintf(ms->logs[ms->log_head], LOG_LINE_LEN, "%s", line);
    ms->log_head = (ms->log_head + 1) % LOG_RING;
    if (ms->log_count < LOG_RING) ms->log_count++;
}

static long parse_long_commas(const char *s) {
    long v = 0;
    while (*s == ' ') s++;
    while ((*s >= '0' && *s <= '9') || *s == ',') {
        if (*s != ',') v = v * 10 + (*s - '0');
        s++;
    }
    return v;
}

static int parse_prefill_line(const char *line, long *a_out, long *b_out, long *s_out) {
    const char *p = strstr(line, "reading the prompt:");
    if (!p) return 0;
    p += strlen("reading the prompt:");
    while (*p == ' ') p++;
    if (!(*p >= '0' && *p <= '9')) return 0;
    *a_out = parse_long_commas(p);
    const char *ofp = strstr(p, " of ");
    if (!ofp) return 0;
    *b_out = parse_long_commas(ofp + 4);
    const char *tokp = strstr(ofp, " tokens, ");
    if (!tokp) return 0;
    *s_out = parse_long_commas(tokp + 9);
    return 1;
}

static void parse_server_line(MonitorState *ms, const char *raw, int raw_mode) {
    char line[512];
    snprintf(line, sizeof(line), "%.511s", raw);
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n')) line[--len] = '\0';
    if (len == 0) return;

    if (raw_mode) {
        mon_push_log(ms, line);
    }

    if (strncmp(line, "ready: ", 7) == 0) {
        snprintf(ms->state, sizeof(ms->state), "READY");
        const char *sp = strchr(line + 7, ' ');
        size_t ulen = sp ? (size_t)(sp - (line + 7)) : strlen(line + 7);
        if (ulen >= sizeof(ms->url)) ulen = sizeof(ms->url) - 1;
        memcpy(ms->url, line + 7, ulen);
        ms->url[ulen] = '\0';
        if (!raw_mode) mon_push_log(ms, line);
        return;
    }

    long a = 0, b = 0, c = 0, s = 0;
    double tps = 0.0, hit = 0.0;
    char tool[64] = {0};

    if (parse_prefill_line(line, &a, &b, &s)) {
        int new_prompt = (strcmp(ms->state, "PREFILL") != 0) || (b != ms->last_prompt_tok) || (a < ms->prefill_base_tok);
        snprintf(ms->state, sizeof(ms->state), "PREFILL");
        snprintf(ms->activity, sizeof(ms->activity), "Reading prompt");
        ms->cur_tok = a;
        ms->total_tok = b;
        ms->elapsed_s = s;
        if (new_prompt) {
            if (b > 0) series_push(&ms->hist_input, (double)b);
            ms->prefill_base_tok = a;
            ms->prefill_base_s = s;
            ms->prefill_last_s = s;
            ms->cur_tps = 0.0;
        } else if (s > ms->prefill_base_s && a > ms->prefill_base_tok) {
            /* Live delta speed excludes prefix-cached tokens from the first report. */
            double live_pp = (double)(a - ms->prefill_base_tok) / (double)(s - ms->prefill_base_s);
            ms->cur_tps = live_pp;
            if (s != ms->prefill_last_s) {
                ms->prefill_last_s = s;
                series_push(&ms->hist_prefill, live_pp);
            }
        }
        ms->last_prompt_tok = b;
        return;
    }
    long r_prompt = 0, r_cached = 0, r_out = 0;
    double r_read_ms = 0.0, r_total_ms = 0.0, r_pp = 0.0, r_tg = 0.0;
    if (sscanf(line, "[strata] request prompt %ld cached %ld output %ld prompt_read %lf ms total %lf ms prefill %lf tok/s decode %lf tok/s",
               &r_prompt, &r_cached, &r_out, &r_read_ms, &r_total_ms, &r_pp, &r_tg) == 7) {
        if (r_pp > 0.0) {
            ms->last_prefill_tps = r_pp;
            series_push(&ms->hist_prefill, r_pp);
        }
        return;
    }
    if (sscanf(line, "[strata] thinking: %ld of budget %ld (max %ld) tokens, %lf tok/s, %ld s",
               &a, &b, &c, &tps, &s) == 5) {
        snprintf(ms->state, sizeof(ms->state), "THINKING");
        snprintf(ms->activity, sizeof(ms->activity), "Thinking (budget %ld)", b);
        ms->cur_tok = a;
        ms->total_tok = b;
        ms->elapsed_s = s;
        ms->cur_tps = tps;
        if (tps > 0.0) series_push(&ms->hist_decode, tps);
        if (tps > ms->peak_tps) ms->peak_tps = tps;
        return;
    }
    if (sscanf(line, "[strata] thinking: %ld of max %ld tokens, %lf tok/s, %ld s",
               &a, &b, &tps, &s) == 4) {
        snprintf(ms->state, sizeof(ms->state), "THINKING");
        snprintf(ms->activity, sizeof(ms->activity), "Thinking");
        ms->cur_tok = a;
        ms->total_tok = b;
        ms->elapsed_s = s;
        ms->cur_tps = tps;
        if (tps > 0.0) series_push(&ms->hist_decode, tps);
        if (tps > ms->peak_tps) ms->peak_tps = tps;
        return;
    }
    if (sscanf(line, "[strata] answering: %ld of max %ld tokens, %lf tok/s, %ld s",
               &a, &b, &tps, &s) == 4) {
        snprintf(ms->state, sizeof(ms->state), "ANSWERING");
        snprintf(ms->activity, sizeof(ms->activity), "Answering");
        ms->cur_tok = a;
        ms->total_tok = b;
        ms->elapsed_s = s;
        ms->cur_tps = tps;
        if (tps > 0.0) series_push(&ms->hist_decode, tps);
        if (tps > ms->peak_tps) ms->peak_tps = tps;
        return;
    }
    if (sscanf(line, "[strata] writing a tool call: %63[^:]: %ld of max %ld tokens, %lf tok/s, %ld s",
               tool, &a, &b, &tps, &s) == 5) {
        snprintf(ms->state, sizeof(ms->state), "TOOL CALL");
        snprintf(ms->activity, sizeof(ms->activity), "Tool: %s", tool);
        ms->cur_tok = a;
        ms->total_tok = b;
        ms->elapsed_s = s;
        ms->cur_tps = tps;
        if (tps > 0.0) series_push(&ms->hist_decode, tps);
        if (tps > ms->peak_tps) ms->peak_tps = tps;
        return;
    }
    if (strncmp(line, "[strata] done: ", 15) == 0) {
        snprintf(ms->state, sizeof(ms->state), "READY");
        snprintf(ms->last_done, sizeof(ms->last_done), "%.159s", line + 15);
        ms->total_reqs++;
        long out_tok = 0;
        if (sscanf(line, "[strata] done: %ld tokens", &out_tok) == 1 && out_tok > 0) {
            series_push(&ms->hist_output, (double)out_tok);
        }
        const char *ec = strstr(line, "expert cache ");
        if (ec && sscanf(ec, "expert cache %lf%%", &hit) == 1) {
            ms->cache_hit = hit;
            ms->has_cache_hit = 1;
        }
        const char *lp = strchr(line, '(');
        if (lp && sscanf(lp, "(%lf tok/s)", &tps) == 1 && tps > 0.0) {
            series_push(&ms->hist_decode, tps);
            if (tps > ms->peak_tps) ms->peak_tps = tps;
        }
        if (!raw_mode) mon_push_log(ms, line);
        return;
    }

    if (!raw_mode) mon_push_log(ms, line);
}

static void draw_bar(long cur, long total, int width, const char *clr) {
    if (width < 8) width = 8;
    int fill = (total > 0) ? (int)((double)cur * (double)width / (double)total) : 0;
    if (fill < 0) fill = 0;
    if (fill > width) fill = width;
    printf("%s[", clr);
    for (int i = 0; i < width; i++) printf("%s", i < fill ? "█" : "░");
    printf("]\033[0m");
}

static void draw_sparkline(const char *title, const Series *s, const char *unit,
                           const char *clr, int width) {
    static const char *BLOCKS[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    if (width < 10) width = 10;
    if (width > HIST_LEN) width = HIST_LEN;

    double vmax = s->peak;
    if (vmax <= 0.0) vmax = 1.0;
    printf("  \033[1m%-14s\033[0m %s", title, clr);

    int start = (s->count == HIST_LEN) ? s->head : 0;
    int show = (s->count < width) ? s->count : width;
    int pad = width - show;
    for (int i = 0; i < pad; i++) printf("·");
    int off = s->count - show;
    for (int i = 0; i < show; i++) {
        double v = s->vals[(start + off + i) % HIST_LEN];
        int lvl = (int)((v / vmax) * 7.0 + 0.5);
        if (lvl < 0) lvl = 0;
        if (lvl > 7) lvl = 7;
        printf("%s", BLOCKS[lvl]);
    }
    printf("\033[0m  last %s%5.1f\033[0m | avg %5.1f | max %5.1f %s\n",
           clr, s->last, series_avg(s), s->peak, unit);
}

static void draw_monitor(const MonitorState *ms, const SysInfo *si,
                         const char *label, const char *port, int raw_mode) {
    int w = get_term_width();
    int bar_w = w - 42;
    if (bar_w < 16) bar_w = 16;
    if (bar_w > 48) bar_w = 48;
    int spark_w = (w >= 96) ? 32 : 20;

    const char *st_clr = "\033[1;33m";
    if (strcmp(ms->state, "READY") == 0) st_clr = "\033[1;32m";
    else if (strcmp(ms->state, "PREFILL") == 0) st_clr = "\033[1;36m";
    else if (strcmp(ms->state, "THINKING") == 0) st_clr = "\033[1;35m";
    else if (strcmp(ms->state, "ANSWERING") == 0 || strcmp(ms->state, "TOOL CALL") == 0) st_clr = "\033[1;32m";
    else if (strcmp(ms->state, "STOPPED") == 0) st_clr = "\033[1;31m";

    printf("\033[H\033[2J");
    printf("  \033[1;36mPolyStrata Live Monitor\033[0m   %s   %s ● %s \033[0m\n", label, st_clr, ms->state);
    printf("  API: \033[1m%s\033[0m   Monitor: http://127.0.0.1:%s/\n",
           ms->url[0] ? ms->url : "(starting...)", port);
    printf("  VRAM: %s  |  RAM: %s  |  Swap: %s\n", si->vram, si->ram, si->swap);

    printf("  \033[2m");
    for (int i = 0; i < w - 4 && i < 110; i++) printf("─");
    printf("\033[0m\n");

    if (strcmp(ms->state, "PREFILL") == 0 || strcmp(ms->state, "THINKING") == 0) {
        double pct = (ms->total_tok > 0) ? (100.0 * (double)ms->cur_tok / (double)ms->total_tok) : 0.0;
        if (pct > 100.0) pct = 100.0;
        printf("  \033[1m%-20s\033[0m ", ms->activity);
        draw_bar(ms->cur_tok, ms->total_tok, bar_w, st_clr);
        printf(" %5.1f%%  %ld/%ld tok\n", pct, ms->cur_tok, ms->total_tok);
    } else if (strcmp(ms->state, "ANSWERING") == 0 || strcmp(ms->state, "TOOL CALL") == 0) {
        printf("  \033[1m%-20s\033[0m %ld tok generated\n", ms->activity, ms->cur_tok);
    } else {
        printf("  \033[1mStatus:\033[0m %s\n",
               strcmp(ms->state, "READY") == 0 ? "Menunggu request masuk..." :
               strcmp(ms->state, "STOPPED") == 0 ? "Server berhenti." : "Memuat model...");
    }

    if (strcmp(ms->state, "PREFILL") == 0 && ms->cur_tps <= 0.0) {
        printf("  \033[1mSpeed:\033[0m \033[1;36mreading...\033[0m   \033[1mElapsed:\033[0m %lds   \033[1mPeak:\033[0m %.1f tok/s   \033[1mReqs:\033[0m %d",
               ms->elapsed_s, ms->peak_tps, ms->total_reqs);
    } else {
        printf("  \033[1mSpeed:\033[0m \033[1;32m%.1f tok/s\033[0m   \033[1mElapsed:\033[0m %lds   \033[1mPeak:\033[0m %.1f tok/s   \033[1mReqs:\033[0m %d",
               ms->cur_tps, ms->elapsed_s, ms->peak_tps, ms->total_reqs);
    }
    if (ms->has_cache_hit) printf("   \033[1mExpert Cache:\033[0m %.1f%%", ms->cache_hit);
    printf("\n");

    if (ms->last_done[0]) {
        printf("  \033[1mLast :\033[0m \033[2m%s\033[0m\n", ms->last_done);
    }

    printf("\n  \033[1;36mGrafik Live (per kategori):\033[0m\n");
    draw_sparkline("Prefill",  &ms->hist_prefill, "tok/s", "\033[1;36m", spark_w);
    draw_sparkline("Decode",   &ms->hist_decode,  "tok/s", "\033[1;32m", spark_w);
    draw_sparkline("Input",    &ms->hist_input,   "tok",   "\033[1;33m", spark_w);
    draw_sparkline("Output",   &ms->hist_output,  "tok",   "\033[1;35m", spark_w);

    printf("\n  \033[1;36m%s\033[0m\n", raw_mode ? "Log (raw):" : "Event Terbaru:");
    int start = (ms->log_count == LOG_RING) ? ms->log_head : 0;
    int max_show = 7;
    int skip = (ms->log_count > max_show) ? (ms->log_count - max_show) : 0;
    for (int i = skip; i < ms->log_count; i++) {
        int idx = (start + i) % LOG_RING;
        printf("  \033[2m%.*s\033[0m\n", w - 4, ms->logs[idx]);
    }

    printf("\n  \033[2m");
    for (int i = 0; i < w - 4 && i < 110; i++) printf("─");
    printf("\033[0m\n  \033[2m[l] Toggle Log (%s)   [r] Refresh Hardware   [q / Ctrl+C] Stop Server & Kembali\033[0m\n",
           raw_mode ? "raw" : "compact");
    fflush(stdout);
}

static void run_server_monitor(char **args, const char *label, const char *port) {
    int pfd[2];
    if (pipe(pfd) != 0) {
        restore_term();
        perror("pipe");
        return;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return;
    }
    if (pid == 0) {
        setpgid(0, 0);
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        setenv("PORT", port, 1);
        setenv("STRATA_REQUEST_LINES", "1", 1);
        execv(LAUNCHER, args);
        perror("execv launcher");
        _exit(127);
    }

    g_child_pgid = pid;
    close(pfd[1]);
    int flags = fcntl(pfd[0], F_GETFL, 0);
    if (flags >= 0) fcntl(pfd[0], F_SETFL, flags | O_NONBLOCK);

    MonitorState ms;
    memset(&ms, 0, sizeof(ms));
    snprintf(ms.state, sizeof(ms.state), "LOADING");
    snprintf(ms.activity, sizeof(ms.activity), "Loading model");

    SysInfo si;
    query_sysinfo(&si, port);
    time_t last_si = time(NULL);
    int raw_mode = 0;
    int alive = 1;
    char lbuf[1024];
    size_t lpos = 0;

    while (1) {
        draw_monitor(&ms, &si, label, port, raw_mode);

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(STDIN_FILENO, &rfds);
        int maxfd = STDIN_FILENO;
        if (alive) {
            FD_SET(pfd[0], &rfds);
            if (pfd[0] > maxfd) maxfd = pfd[0];
        }
        struct timeval tv = {0, 350000};
        int sel_rc = select(maxfd + 1, &rfds, NULL, NULL, &tv);

        if (sel_rc > 0 && FD_ISSET(STDIN_FILENO, &rfds)) {
            unsigned char ch = 0;
            if (read(STDIN_FILENO, &ch, 1) == 1) {
                if (ch == 'q' || ch == 'Q' || ch == 3 /* Ctrl+C */) {
                    if (alive) stop_child_server();
                    break;
                }
                if (ch == 'l' || ch == 'L') {
                    raw_mode = !raw_mode;
                } else if (ch == 'r' || ch == 'R') {
                    query_sysinfo(&si, port);
                    last_si = time(NULL);
                }
            }
        }

        if (alive && sel_rc > 0 && FD_ISSET(pfd[0], &rfds)) {
            char chunk[1024];
            ssize_t nr;
            while ((nr = read(pfd[0], chunk, sizeof(chunk))) > 0) {
                for (ssize_t i = 0; i < nr; i++) {
                    if (chunk[i] == '\n' || chunk[i] == '\r') {
                        lbuf[lpos] = '\0';
                        if (lpos > 0) parse_server_line(&ms, lbuf, raw_mode);
                        lpos = 0;
                    } else if (lpos + 1 < sizeof(lbuf)) {
                        lbuf[lpos++] = chunk[i];
                    }
                }
            }
            if (nr == 0) {
                alive = 0;
                snprintf(ms.state, sizeof(ms.state), "STOPPED");
                waitpid(pid, NULL, WNOHANG);
                g_child_pgid = 0;
            }
        }

        if (alive && waitpid(pid, NULL, WNOHANG) != 0) {
            alive = 0;
            snprintf(ms.state, sizeof(ms.state), "STOPPED");
            g_child_pgid = 0;
        }

        time_t now = time(NULL);
        if (now - last_si >= 2) {
            query_sysinfo(&si, port);
            last_si = now;
        }
    }

    close(pfd[0]);
    if (g_child_pgid > 0) stop_child_server();
}

int main(int argc, char **argv) {
    const char *port = getenv("PORT");
    if (!port || !*port) port = "8080";

    if (argc > 1 && strcmp(argv[1], "--print-default") == 0) {
        int sel[32] = {0};
        char cmd[512];
        build_cmd_str(0, 1, 2, sel, port, cmd, sizeof(cmd), 1);
        puts(cmd);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--list-models") == 0) {
        const char *last_cat = NULL;
        for (int i = 0; i < NUM_MODELS; i++) {
            if (!last_cat || strcmp(last_cat, MODELS[i].category) != 0) {
                if (last_cat) printf("\n");
                printf("  \033[1;33m%s\033[0m\n", MODELS[i].category);
                last_cat = MODELS[i].category;
            }
            const char *state = NULL;
            char info[32];
            get_model_status(&MODELS[i], &state, info, sizeof(info));
            printf("[%-9s] %-27s %10s  %s/%s\n", state, MODELS[i].label, info, MODELS[i].dir, MODELS[i].file);
        }
        return 0;
    }

    if (enter_raw() != 0) {
        fprintf(stderr, "Failed to enter terminal raw mode (TTY required).\n");
        return 1;
    }

    int preset_idx = 0, ctx_idx = 1, eff_idx = 2; /* sweet 64k medium */
    int sel[32] = {0};
    int section = 0, flag_cur = 0;
    SysInfo si;
    query_sysinfo(&si, port);

    while (1) {
        draw_main(preset_idx, ctx_idx, eff_idx, sel, section, flag_cur, &si, port);
        int k = read_key();
        if (k < 0 || k == 'q' || k == 'Q' || k == KEY_ESC) {
            restore_term();
            return 0;
        }
        if (k == 'r' || k == 'R') {
            query_sysinfo(&si, port);
            continue;
        }
        if (k == 'm' || k == 'M') {
            run_download_menu();
            query_sysinfo(&si, port);
            continue;
        }
        if (k == KEY_TAB) {
            section = (section + 1) % 4;
            continue;
        }
        if (k == KEY_ENTER) {
            char *args[32];
            int n = 0;
            char label[128];
            snprintf(label, sizeof(label), "%s · %s · %s",
                     PRESETS[preset_idx].name, CONTEXTS[ctx_idx], EFFORTS[eff_idx]);
            args[n++] = (char *)LAUNCHER;
            args[n++] = (char *)PRESETS[preset_idx].name;
            args[n++] = (char *)CONTEXTS[ctx_idx];
            args[n++] = (char *)EFFORTS[eff_idx];
            for (int i = 0; i < NUM_FLAGS && n < 30; i++) {
                if (sel[i] && !flag_implied(preset_idx, OPT_FLAGS[i].name))
                    args[n++] = (char *)OPT_FLAGS[i].name;
            }
            args[n] = NULL;
            run_server_monitor(args, label, port);
            query_sysinfo(&si, port);
            continue;
        }

        if (section == 0) {
            if (k == KEY_UP || k == 'k') preset_idx = (preset_idx - 1 + NUM_PRESETS) % NUM_PRESETS;
            else if (k == KEY_DOWN || k == 'j') preset_idx = (preset_idx + 1) % NUM_PRESETS;
            else if (k == KEY_RIGHT || k == ' ') section = 1;
        } else if (section == 1) {
            if (k == KEY_LEFT || k == 'h') ctx_idx = (ctx_idx - 1 + NUM_CONTEXTS) % NUM_CONTEXTS;
            else if (k == KEY_RIGHT || k == 'l') ctx_idx = (ctx_idx + 1) % NUM_CONTEXTS;
            else if (k == KEY_UP || k == 'k') section = 0;
            else if (k == KEY_DOWN || k == 'j' || k == ' ') section = 2;
        } else if (section == 2) {
            if (k == KEY_LEFT || k == 'h') eff_idx = (eff_idx - 1 + NUM_EFFORTS) % NUM_EFFORTS;
            else if (k == KEY_RIGHT || k == 'l') eff_idx = (eff_idx + 1) % NUM_EFFORTS;
            else if (k == KEY_UP || k == 'k') section = 1;
            else if (k == KEY_DOWN || k == 'j' || k == ' ') section = 3;
        } else if (section == 3) {
            if (k == KEY_UP || k == 'k') {
                if (flag_cur == 0) section = 2;
                else flag_cur--;
            } else if (k == KEY_DOWN || k == 'j') {
                flag_cur = (flag_cur + 1) % NUM_FLAGS;
            } else if (k == ' ') {
                sel[flag_cur] = !sel[flag_cur];
            }
        }
    }
}
