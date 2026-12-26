#!/usr/bin/env python3
"""
Benchmark Dijkstra vs A* (heuristik Manhattan) pada grid map acak.
Proyek UAS Statistik (PIF251314) - Topik 08 - Peran: System & Benchmarking Engineer

Hanya memakai pustaka standar Python (tanpa instalasi tambahan).

Cara pakai:
    python benchmark_pathfinding.py
    python benchmark_pathfinding.py --maps 30 --size 100 --density 0.25 --repeats 5 --seed 2026

Keluaran (folder 'hasil/'):
    data_mentah.csv            
    spesifikasi_lingkungan.md  -> spesifikasi hardware/software otomatis
    parameter_eksperimen.json  -> parameter yang dipakai (untuk reproduksibilitas)
"""
import argparse
import csv
import gc
import heapq
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime

INF = float("inf")


# ----------------------------------------------------------------------------
# 1. Generator peta grid
# ----------------------------------------------------------------------------
def generate_grid(n, density, seed):
    """Grid n x n (flatten). 0 = bebas, 1 = rintangan. Start & goal selalu bebas."""
    rng = random.Random(seed)
    grid = [1 if rng.random() < density else 0 for _ in range(n * n)]
    grid[0] = 0                      # start (pojok kiri atas)
    grid[n * n - 1] = 0              # goal  (pojok kanan bawah)
    return grid


# ----------------------------------------------------------------------------
# 2. Algoritma pencarian (4-arah, biaya tiap langkah = 1)
# ----------------------------------------------------------------------------
def dijkstra(grid, n, start, goal):
    """Return (panjang_jalur, jumlah_node_dieksplorasi); panjang None jika tak ada jalur."""
    dist = [INF] * (n * n)
    dist[start] = 0
    heap = [(0, start)]
    expanded = 0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue                 # entri usang
        expanded += 1
        if u == goal:
            return d, expanded
        r, c = divmod(u, n)
        nd = d + 1
        if r > 0:
            v = u - n
            if not grid[v] and nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
        if r < n - 1:
            v = u + n
            if not grid[v] and nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
        if c > 0:
            v = u - 1
            if not grid[v] and nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
        if c < n - 1:
            v = u + 1
            if not grid[v] and nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return None, expanded


def astar(grid, n, start, goal):
    """A* dengan heuristik Manhattan. Return (panjang_jalur, jumlah_node_dieksplorasi)."""
    gr, gc_ = divmod(goal, n)
    g = [INF] * (n * n)
    g[start] = 0
    sr, sc = divmod(start, n)
    h0 = abs(sr - gr) + abs(sc - gc_)
    heap = [(h0, 0, start)]          # (f, g, node)
    expanded = 0
    while heap:
        f, gu, u = heapq.heappop(heap)
        if gu > g[u]:
            continue                 # entri usang
        expanded += 1
        if u == goal:
            return gu, expanded
        r, c = divmod(u, n)
        ng = gu + 1
        if r > 0:
            v = u - n
            if not grid[v] and ng < g[v]:
                g[v] = ng
                heapq.heappush(heap, (ng + abs(r - 1 - gr) + abs(c - gc_), ng, v))
        if r < n - 1:
            v = u + n
            if not grid[v] and ng < g[v]:
                g[v] = ng
                heapq.heappush(heap, (ng + abs(r + 1 - gr) + abs(c - gc_), ng, v))
        if c > 0:
            v = u - 1
            if not grid[v] and ng < g[v]:
                g[v] = ng
                heapq.heappush(heap, (ng + abs(r - gr) + abs(c - 1 - gc_), ng, v))
        if c < n - 1:
            v = u + 1
            if not grid[v] and ng < g[v]:
                g[v] = ng
                heapq.heappush(heap, (ng + abs(r - gr) + abs(c + 1 - gc_), ng, v))
    return None, expanded


# ----------------------------------------------------------------------------
# 3. Pengukuran
# ----------------------------------------------------------------------------
def time_once(func, grid, n, start, goal):
    """Ukur 1 eksekusi (ms). GC dimatikan sementara agar tidak mengganggu pengukuran."""
    gc.collect()
    gc.disable()
    t0 = time.perf_counter_ns()
    result = func(grid, n, start, goal)
    t1 = time.perf_counter_ns()
    gc.enable()
    return (t1 - t0) / 1e6, result


def median(values):
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def make_valid_map(n, density, base_seed, map_id):
    """Buat peta yang punya jalur start->goal. Seed deterministik -> reproducible."""
    attempt = 0
    while True:
        seed = base_seed * 100000 + map_id * 100 + attempt
        grid = generate_grid(n, density, seed)
        length, _ = dijkstra(grid, n, 0, n * n - 1)
        if length is not None:
            return grid, seed, length
        attempt += 1


def run_benchmark(args):
    n = args.size
    start, goal = 0, n * n - 1

    # --- Fase warm-up (tidak dicatat): stabilkan cache, interpreter, frekuensi CPU
    print(f"[warm-up] {args.warmup} putaran (tidak dicatat)...")
    for w in range(args.warmup):
        grid, _, _ = make_valid_map(n, args.density, args.seed + 999, w)
        dijkstra(grid, n, start, goal)
        astar(grid, n, start, goal)

    rows = []
    print(f"[ukur] {args.maps} peta, tiap peta {args.repeats}x per algoritma (median dicatat)")
    for m in range(1, args.maps + 1):
        grid, seed_used, opt_len = make_valid_map(n, args.density, args.seed, m)

        # urutan algoritma bergantian per peta -> hindari bias urutan eksekusi
        order = ["dijkstra", "astar"] if m % 2 else ["astar", "dijkstra"]
        funcs = {"dijkstra": dijkstra, "astar": astar}
        times = {"dijkstra": [], "astar": []}
        nodes, lengths = {}, {}

        for _ in range(args.repeats):
            for name in order:
                ms, (length, expanded) = time_once(funcs[name], grid, n, start, goal)
                times[name].append(ms)
                nodes[name], lengths[name] = expanded, length

        # validasi: kedua algoritma harus menemukan jalur dengan panjang optimal yang sama
        assert lengths["dijkstra"] == lengths["astar"] == opt_len, f"Peta {m}: panjang jalur berbeda!"

        rows.append({
            "Peta": m,
            "Dijkstra_ms": round(median(times["dijkstra"]), 3),
            "AStar_ms": round(median(times["astar"]), 3),
            "Dijkstra_Nodes": nodes["dijkstra"],
            "AStar_Nodes": nodes["astar"],
            "Panjang_Jalur": opt_len,
            "Seed": seed_used,
        })
        r = rows[-1]
        print(f"  peta {m:>2}: Dijkstra {r['Dijkstra_ms']:>8.3f} ms ({r['Dijkstra_Nodes']} node) | "
              f"A* {r['AStar_ms']:>8.3f} ms ({r['AStar_Nodes']} node)")
    return rows


# ----------------------------------------------------------------------------
# 4. Spesifikasi lingkungan
# ----------------------------------------------------------------------------
def _run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except Exception:
        return ""


def get_cpu_name():
    system = platform.system()
    if system == "Windows":
        out = _run('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"')
        if out:
            return out
        out = _run("wmic cpu get name")
        lines = [l.strip() for l in out.splitlines() if l.strip() and l.strip().lower() != "name"]
        if lines:
            return lines[0]
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif system == "Darwin":
        out = _run("sysctl -n machdep.cpu.brand_string")
        if out:
            return out
    return platform.processor() or "tidak terdeteksi (isi manual)"


def get_ram_gb():
    try:
        import psutil  # type: ignore
        return round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        pass
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1024 ** 3, 1)
        if system == "Linux":
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            return round(kb / 1024 ** 2, 1)
        if system == "Darwin":
            return round(int(_run("sysctl -n hw.memsize")) / 1024 ** 3, 1)
    except Exception:
        pass
    return "tidak terdeteksi (isi manual)"


def write_spec(args, outdir):
    path = os.path.join(outdir, "spesifikasi_lingkungan.md")
    lines = [
        "# Spesifikasi Lingkungan Uji",
        f"Dicatat otomatis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Hardware",
        f"- CPU: {get_cpu_name()}",
        f"- Jumlah core logis: {os.cpu_count()}",
        f"- RAM: {get_ram_gb()} GB",
        "- Jenis penyimpanan (SSD/HDD): **[ISI MANUAL]**",
        "- Mode daya laptop (Performance/Balanced, kabel charger tercolok?): **[ISI MANUAL]**",
        "",
        "## Software",
        f"- Sistem operasi: {platform.system()} {platform.release()} ({platform.version()})",
        f"- Arsitektur: {platform.machine()}",
        f"- Python: {sys.version.split()[0]} ({platform.python_implementation()})",
        "- Pustaka eksternal untuk benchmark: tidak ada (hanya stdlib: heapq, time, gc, random)",
        "",
        "## Parameter Eksperimen",
        f"- Ukuran grid: {args.size} x {args.size}",
        f"- Kepadatan rintangan: {args.density * 100:.0f}%",
        f"- Jumlah peta: {args.maps}",
        f"- Pengulangan per peta per algoritma: {args.repeats} (nilai yang dicatat = median)",
        f"- Warm-up: {args.warmup} putaran",
        f"- Base seed: {args.seed}",
        "- Konektivitas: 4 arah, biaya tiap langkah = 1",
        "- Start: pojok kiri atas (0,0); Goal: pojok kanan bawah",
        "- Heuristik A*: jarak Manhattan",
        "- Timer: time.perf_counter_ns(); garbage collector dimatikan saat pengukuran",
        "",
        "## Kondisi Saat Pengujian (isi manual)",
        "- Aplikasi latar belakang yang ditutup: **[ISI MANUAL]**",
        "- Koneksi internet / antivirus scan: **[ISI MANUAL]**",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Benchmark Dijkstra vs A* pada grid map acak")
    p.add_argument("--maps", type=int, default=30, help="jumlah peta (min. 30)")
    p.add_argument("--size", type=int, default=100, help="sisi grid (n x n)")
    p.add_argument("--density", type=float, default=0.25, help="kepadatan rintangan 0-1")
    p.add_argument("--repeats", type=int, default=5, help="pengulangan per peta; median dicatat")
    p.add_argument("--warmup", type=int, default=5, help="putaran warm-up (tidak dicatat)")
    p.add_argument("--seed", type=int, default=2026, help="base seed")
    p.add_argument("--outdir", default="hasil", help="folder keluaran")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows = run_benchmark(args)

    csv_path = os.path.join(args.outdir, "data_mentah.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.outdir, "parameter_eksperimen.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    spec_path = write_spec(args, args.outdir)

    print(f"\nSelesai.\n  Data mentah : {csv_path}\n  Spesifikasi : {spec_path}")
    print("Jangan lupa isi bagian [ISI MANUAL] di spesifikasi_lingkungan.md")


if __name__ == "__main__":

    main()