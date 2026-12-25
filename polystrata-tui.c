/*
 * polystrata-tui.c — Zero-dependency native Linux TUI launcher for PolyStrata.
 * Uses only POSIX termios + ANSI escape codes (no ncurses/Python needed).
 *
 * Build: gcc -O2 -Wall -Wextra -o polystrata-tui polystrata-tui.c
 */

#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#define LLM_ROOT "/home/faiqsr/Documents/LLM"
#define LAUNCHER LLM_ROOT "/run-qwen4-polystrata-server.sh"
#define HF_BASE  "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main"

typedef struct {
    const char *name;
    const char *desc;
    const char *implied; /* comma-separated flag names */
} Preset;

static const Preset PRESETS[] = {
    {"sweet",    "Q2 · Lossless + anti-CJK + hemat swap (rekomendasi harian)",
                 ",uncached,ram6g,dboost,prefetch,radix,latin,nocjk,"},
    {"q3fast",   "Q3 · AD-IQ3_S tuned (load 5s, 25–28 t/s, RAM agak rapat)",
                 ",q3,denseq40,hotq8,uncached,dboost,prefetch,radix,latin,nocjk,"},
    {"lossless", "Q2 · Default murni 100% lossless (coding/tool-calling)", ","},
    {"turbo",    "Q2 · Cepat (defer-rank 4, sedikit lossy)", ","},
    {"max",      "Q2 · Maksimal t/s (denseq4 + cbias + defer-rank 4, lossy)",
                 ",hotq8,denseq4,dboost,cbias,prefetch,uncached,ram6g,nocjk,"},
    {"nodraft",  "Q2 · Tanpa MTP draft (hemat VRAM maksimal)", ","},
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
    {"denseq40", "Requant dense -> q4_0 (load 10x lebih cepat)"},
    {"denseq4",  "Requant dense -> q4_k"},
    {"denseq5",  "Requant dense -> q5_k"},
    {"cbias",    "Cache bias 0.3 untuk slot rank>=2"},
    {"q3",       "Paksa pakai model AD-IQ3_S (Q3)"},
};
static const int NUM_FLAGS = (int)(sizeof(OPT_FLAGS) / sizeof(OPT_FLAGS[0]));

typedef struct {
    const char *label;
    const char *size;
    const char *note;
    const char *dir;
    const char *file;
} ModelEntry;

static const ModelEntry MODELS[] = {
    {"Q2 AD-IQ2_XXS (Shard 1)",   "10.82 GiB", "Paling kencang, rekomendasi harian (4 GB VRAM)",
     LLM_ROOT "/Qwen4-35B-A3B-Uncensored-v6",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"},
    {"Shared PLE Table (Shard 2)","10.73 GiB", "Wajib — dipakai bersama oleh Q2, Q2_XS, dan Q3",
     LLM_ROOT "/Qwen4-35B-A3B-Uncensored-v6",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf"},
    {"Repair-LoRA Adapter",       "3.9 MiB",   "Untuk merge permanen ke output.weight Shard 1",
     LLM_ROOT "/Qwen4-35B-A3B-Uncensored-v6",
     "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"},
    {"Q3 AD-IQ3_S (Shard 1)",     "18.22 GiB", "Lebih akurat & anti-halusinasi (reuse Shard 2)",
     LLM_ROOT "/Qwen4-35B-A3B-Uncensored-v6-Q3",
     "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"},
    {"Q2 AD-IQ2_XS (Shard 1)",    "11.84 GiB", "Opsi tengah antara XXS dan IQ3_S (reuse Shard 2)",
     LLM_ROOT "/Qwen4-35B-A3B-Uncensored-v6-XS",
     "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf"},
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

static void run_download_menu(void) {
    int cur = 0;
    int use_aria = has_cmd("aria2c");
    while (1) {
        char free_disk[32];
        get_free_disk(LLM_ROOT, free_disk, sizeof(free_disk));
        printf("\033[H\033[2J");
        printf("  \033[1;36mDownload Model Manager\033[0m  (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)\n");
        printf("  Free disk: %s  |  Downloader: %s\n", free_disk, use_aria ? "aria2c (16 conn)" : "curl (resume)");
        printf("  \033[2m[↑/↓] Pilih   [Enter] Download / Resume   [q / Esc] Kembali\033[0m\n\n");

        for (int i = 0; i < NUM_MODELS; i++) {
            const char *state = NULL;
            char info[32];
            get_model_status(&MODELS[i], &state, info, sizeof(info));
            int foc = (i == cur);
            const char *clr = foc ? "\033[1;30;46m" :
                              (strcmp(state, "INSTALLED") == 0 ? "\033[1;32m" :
                               (strcmp(state, "PARTIAL") == 0 ? "\033[1;33m" : ""));
            printf("  %s [%-9s] %-27s %10s   %s\033[0m\n", clr, state, MODELS[i].label, info, MODELS[i].note);
        }
        printf("\n  \033[1;36mTarget:\033[0m %s/%s\n", MODELS[cur].dir, MODELS[cur].file);
        printf("  \033[2mNote  : Jika file Repair-LoRA tersedia, merge ke output.weight setelah download.\033[0m\n");
        fflush(stdout);

        int k = read_key();
        if (k == 'q' || k == 'Q' || k == KEY_ESC) return;
        if (k == KEY_UP || k == 'k') cur = (cur - 1 + NUM_MODELS) % NUM_MODELS;
        else if (k == KEY_DOWN || k == 'j') cur = (cur + 1) % NUM_MODELS;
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
                if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
                    printf("\nSelesai: %s/%s\n", m->dir, m->file);
                else
                    printf("\nDownload berhenti. Bisa dilanjutkan lagi dari menu Download Model.\n");
            }
            printf("\nTekan Enter untuk kembali ke TUI...");
            fflush(stdout);
            getchar();
            enter_raw();
        }
    }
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
        for (int i = 0; i < NUM_MODELS; i++) {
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
            args[n++] = (char *)LAUNCHER;
            args[n++] = (char *)PRESETS[preset_idx].name;
            args[n++] = (char *)CONTEXTS[ctx_idx];
            args[n++] = (char *)EFFORTS[eff_idx];
            for (int i = 0; i < NUM_FLAGS && n < 30; i++) {
                if (sel[i] && !flag_implied(preset_idx, OPT_FLAGS[i].name))
                    args[n++] = (char *)OPT_FLAGS[i].name;
            }
            args[n] = NULL;
            restore_term();
            setenv("PORT", port, 1);
            execv(LAUNCHER, args);
            perror("execv launcher");
            return 1;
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
