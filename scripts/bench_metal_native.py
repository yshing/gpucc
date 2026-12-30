#!/usr/bin/env python3
"""Reproducible SQLite 3.47 compile-time and runtime benchmark for Apple Silicon Metal + ARM64."""

import argparse
import hashlib
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


WORKLOADS = [
    ("W1: scripts/sqlite_verify.sql", None),
    (
        "W2: 10K insert + scan + ORDER BY",
        """
CREATE TABLE t(id INTEGER PRIMARY KEY, k INT, v TEXT);
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<10000)
INSERT INTO t SELECT x, (x*2654435761) & 65535, 'row_' || x FROM c;
SELECT count(*), sum(k), min(k), max(k) FROM t WHERE k BETWEEN 10000 AND 30000;
SELECT id, k, v FROM t ORDER BY k DESC, id ASC LIMIT 20;
""",
    ),
    (
        "W3: 30K + CREATE INDEX + lookup + GROUP BY",
        """
CREATE TABLE t(a INT, b INT, c TEXT);
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<30000)
INSERT INTO t SELECT x, (x*2654435761) & 65535, 'val_' || x FROM c;
CREATE INDEX idx ON t(b);
PRAGMA integrity_check;
SELECT count(*), min(b), max(b), sum(b) FROM t;
SELECT a, b, c FROM t INDEXED BY idx WHERE b BETWEEN 1000 AND 1200 ORDER BY b, a;
SELECT b / 4096 AS bk, count(*), sum(a) FROM t GROUP BY bk ORDER BY bk;
""",
    ),
    (
        "W4: 100K recursive CTE CPU loop",
        """
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<100000)
SELECT count(*), sum(x), sum((x*31 + 17) & 65535) FROM c;
""",
    ),
]


def run_timed(cmd, runs, warmup, stdin_text=None, cwd=None):
    for _ in range(warmup):
        p = subprocess.run(cmd, input=stdin_text, text=(stdin_text is not None), capture_output=True, cwd=cwd)
        if p.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}\nstderr={p.stderr}")
    times = []
    last_out = None
    last_err = None
    for _ in range(runs):
        t0 = time.perf_counter()
        p = subprocess.run(cmd, input=stdin_text, text=(stdin_text is not None), capture_output=True, cwd=cwd)
        dt = (time.perf_counter() - t0) * 1000.0
        if p.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}\nstderr={p.stderr}")
        times.append(dt)
        last_out = p.stdout
        last_err = p.stderr
    return statistics.median(times), min(times), last_out, last_err


def run_parallel_compile(cc_cmd_1, cc_cmd_2, link_cmd, runs, warmup, cwd=None):
    def once():
        p1 = subprocess.Popen(cc_cmd_1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
        p2 = subprocess.Popen(cc_cmd_2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
        _, e1 = p1.communicate()
        _, e2 = p2.communicate()
        if p1.returncode != 0 or p2.returncode != 0:
            raise RuntimeError(f"Parallel compile failed:\n{e1}\n{e2}")
        if link_cmd:
            pl = subprocess.run(link_cmd, capture_output=True, cwd=cwd)
            if pl.returncode != 0:
                raise RuntimeError(f"Link failed:\n{pl.stderr}")

    for _ in range(warmup):
        once()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        once()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times)


def main():
    parser = argparse.ArgumentParser(description="Benchmark gpucc (Metal + ARM64) vs clang on SQLite 3.47.")
    parser.add_argument("--runs", type=int, default=5, help="Number of timed runs per measurement (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Number of warmup runs per measurement (default: 1)")
    parser.add_argument("--skip-o2", action="store_true", help="Skip clang -O2 compile and runtime checks")
    args = parser.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gpucc = os.path.join(repo, "build/gpucc")
    client = os.path.join(repo, "build/gpucc-client")
    sqlite_dir = os.path.join(repo, "benchmarks/sqlite-amalgamation-3470200")
    srcs = [os.path.join(sqlite_dir, "sqlite3.c"), os.path.join(sqlite_dir, "shell.c")]
    verify_sql_path = os.path.join(repo, "scripts/sqlite_verify.sql")

    missing = [p for p in (gpucc, client, srcs[0], srcs[1], verify_sql_path) if not os.path.exists(p)]
    if missing:
        print("Missing required files:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("Run 'make' and './scripts/fetch_benchmarks.sh' first.", file=sys.stderr)
        return 1

    common_flags = [f"-I{sqlite_dir}", "-DSQLITE_THREADSAFE=0", "-DSQLITE_OMIT_LOAD_EXTENSION"]
    tmp = tempfile.mkdtemp(prefix="gpucc_bench_native_")
    sock = os.path.join(tmp, "gpucc.sock")
    daemon = None

    try:
        daemon = subprocess.Popen(
            [gpucc, "--daemon", "--daemon-sock", sock],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(200):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        if not os.path.exists(sock):
            raise RuntimeError("Timed out waiting for gpucc daemon socket")

        out_gpucc_d_bin = os.path.join(tmp, "sq_gpucc_d")
        out_gpucc_c_bin = os.path.join(tmp, "sq_gpucc_cli")
        out_c0_bin = os.path.join(tmp, "sq_clang_O0")
        out_c2_bin = os.path.join(tmp, "sq_clang_O2")
        o1 = os.path.join(tmp, "sqlite3.o")
        o2 = os.path.join(tmp, "shell.o")

        print(f"=== 1. COMPILE-TIME BENCHMARK (SQLite 3.47, Native ARM64 Mach-O, runs={args.runs}, warmup={args.warmup}) ===")
        g_d_c_med, g_d_c_min, _, g_d_c_err = run_timed(
            [client, "--daemon-sock", sock, "--target=arm64-darwin", "--profile", "-c"] + common_flags + srcs,
            runs=args.runs,
            warmup=max(args.warmup, 1 if args.warmup > 0 else 0),
            cwd=tmp,
        )
        c0_c_med, c0_c_min, _, _ = run_timed(
            ["sh", "-c", f"clang -O0 -w -c {' '.join(common_flags)} {srcs[0]} -o {o1} && clang -O0 -w -c {' '.join(common_flags)} {srcs[1]} -o {o2}"],
            runs=args.runs,
            warmup=args.warmup,
        )
        c0_cj2_med, c0_cj2_min = run_parallel_compile(
            ["clang", "-O0", "-w", "-c"] + common_flags + [srcs[0], "-o", o1],
            ["clang", "-O0", "-w", "-c"] + common_flags + [srcs[1], "-o", o2],
            link_cmd=None,
            runs=args.runs,
            warmup=args.warmup,
        )

        g_d_med, g_d_min, _, g_d_err = run_timed(
            [client, "--daemon-sock", sock, "--target=arm64-darwin", "--profile"] + common_flags + srcs + ["-o", out_gpucc_d_bin],
            runs=args.runs,
            warmup=args.warmup,
        )
        g_cli_med, g_cli_min, _, _ = run_timed(
            [gpucc, "--target=arm64-darwin", "--profile"] + common_flags + srcs + ["-o", out_gpucc_c_bin],
            runs=args.runs,
            warmup=args.warmup,
        )
        c0_med, c0_min, _, _ = run_timed(
            ["clang", "-O0", "-w"] + common_flags + srcs + ["-o", out_c0_bin],
            runs=args.runs,
            warmup=args.warmup,
        )
        c0_j2_med, c0_j2_min = run_parallel_compile(
            ["clang", "-O0", "-w", "-c"] + common_flags + [srcs[0], "-o", o1],
            ["clang", "-O0", "-w", "-c"] + common_flags + [srcs[1], "-o", o2],
            link_cmd=["clang", "-O0", o1, o2, "-o", out_c0_bin],
            runs=args.runs,
            warmup=args.warmup,
        )

        print("Compile-only (-c):")
        print(f"  gpucc daemon (-c)   : median={g_d_c_med:7.1f}ms  min={g_d_c_min:7.1f}ms")
        print(f"  clang -O0    (-c)   : median={c0_c_med:7.1f}ms  min={c0_c_min:7.1f}ms  (gpucc {c0_c_med/g_d_c_med:.2f}x faster)")
        print(f"  clang -O0 -j2 (-c)  : median={c0_cj2_med:7.1f}ms  min={c0_cj2_min:7.1f}ms  (gpucc {c0_cj2_med/g_d_c_med:.2f}x faster)")
        print("Compile + Link:")
        print(f"  gpucc daemon        : median={g_d_med:7.1f}ms  min={g_d_min:7.1f}ms")
        print(f"  gpucc cold CLI      : median={g_cli_med:7.1f}ms  min={g_cli_min:7.1f}ms")
        print(f"  clang -O0           : median={c0_med:7.1f}ms  min={c0_min:7.1f}ms  (daemon {c0_med/g_d_med:.2f}x faster)")
        print(f"  clang -O0 -j2       : median={c0_j2_med:7.1f}ms  min={c0_j2_min:7.1f}ms  (daemon {c0_j2_med/g_d_med:.2f}x faster)")

        if not args.skip_o2:
            o2_runs = min(args.runs, 3)
            c2_med, c2_min, _, _ = run_timed(
                ["clang", "-O2", "-w"] + common_flags + srcs + ["-o", out_c2_bin],
                runs=o2_runs,
                warmup=args.warmup,
            )
            c2_j2_med, c2_j2_min = run_parallel_compile(
                ["clang", "-O2", "-w", "-c"] + common_flags + [srcs[0], "-o", o1],
                ["clang", "-O2", "-w", "-c"] + common_flags + [srcs[1], "-o", o2],
                link_cmd=["clang", "-O2", o1, o2, "-o", out_c2_bin],
                runs=o2_runs,
                warmup=args.warmup,
            )
            print(f"  clang -O2           : median={c2_med:7.1f}ms  min={c2_min:7.1f}ms  (daemon {c2_med/g_d_med:.2f}x faster)")
            print(f"  clang -O2 -j2       : median={c2_j2_med:7.1f}ms  min={c2_j2_min:7.1f}ms  (daemon {c2_j2_med/g_d_med:.2f}x faster)")

        print(f"Profile (daemon compile+link):\n  {g_d_err.decode().strip()}")
        print(f"Profile (daemon -c):\n  {g_d_c_err.decode().strip()}")

        print("\n=== 2. BINARY __TEXT SIZE (ARM64 Mach-O) ===")
        bins = [("gpucc (ARM64)", out_gpucc_d_bin), ("clang -O0", out_c0_bin)]
        if not args.skip_o2:
            bins.append(("clang -O2", out_c2_bin))
        for label, path in bins:
            sz = subprocess.check_output(["size", path], text=True).strip().splitlines()[-1]
            fsz = os.path.getsize(path)
            print(f"  {label:14s}: file={fsz:>9,d} B | size: {sz}")

        print("\n=== 3. RUNTIME BENCHMARK (SQLite 3.47, Native ARM64) ===")
        with open(verify_sql_path, "r") as f:
            verify_sql = f.read()

        for wname, sql in WORKLOADS:
            if sql is None:
                sql = verify_sql
            m_c0, _, out_c0, _ = run_timed([out_c0_bin], runs=args.runs, warmup=args.warmup, stdin_text=sql)
            m_gp, _, out_gp, _ = run_timed([out_gpucc_d_bin], runs=args.runs, warmup=args.warmup, stdin_text=sql)
            match = out_gp == out_c0
            extra = ""
            if not args.skip_o2:
                m_c2, _, out_c2, _ = run_timed([out_c2_bin], runs=args.runs, warmup=args.warmup, stdin_text=sql)
                match = match and (out_gp == out_c2)
                extra = f" | vs clang -O2: {m_gp/m_c2:.2f}x (clang -O2={m_c2:5.1f} ms)"
            sha = hashlib.sha256(out_gp.encode()).hexdigest()[:16]
            print(f"  {wname}")
            print(f"    gpucc    : {m_gp:6.1f} ms  (vs clang -O0: {m_gp/m_c0:.2f}x){extra}")
            print(f"    clang -O0: {m_c0:6.1f} ms  | bit-identical={match} (sha={sha}...)")
            if not match:
                raise RuntimeError(f"Output mismatch on {wname}!")
    finally:
        if daemon is not None:
            subprocess.run([client, "--daemon-sock", sock, "--daemon-stop"], capture_output=True)
            try:
                daemon.wait(timeout=5)
            except Exception:
                daemon.kill()
        shutil.rmtree(tmp, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
