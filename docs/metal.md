# Apple Silicon Metal & Native ARM64 Mach-O Port

This fork (`yshing/gpucc`, branch `metal`) ports [`kklemon/gpucc`](https://github.com/kklemon/gpucc) from CUDA to **Apple Metal** while keeping the full compilation pipeline on the GPU, and adds a **native macOS ARM64 Mach-O backend** (`--target=arm64-darwin`, zero Docker required).

Existing Linux CUDA build rules and sources remain intact (`ifeq ($(UNAME_S),Darwin)` in `Makefile` and `#ifdef GPUCC_METAL` / `#ifdef __APPLE__` guards).

---

## Requirements

- **macOS on Apple Silicon** (tested on Apple M4 Max, macOS 27.3.1, Apple clang 21.0.0)
- **Xcode Command Line Tools** (`clang`, `clang++`, Metal & Foundation frameworks)
- **Python 3** (used by shader bundling and static recursion checks)
- *(Optional, x86-64 cross-target only)* Docker with `linux/amd64` support for `make test` and `make test-sqlite`

---

## Quickstart

```bash
# Build Metal shaders (runs check_no_recursion.py + PSO validation), gpucc, and gpucc-client
make

# Run native Apple Silicon ARM64 tests (zero Docker)
make test-native
make test-sqlite-native

# Compile and run a C program natively on Apple Silicon
./build/gpucc --target=arm64-darwin hello.c -o hello && ./hello

# Reuse the resident Metal daemon (avoids cold shader/device init)
./build/gpucc-client --target=arm64-darwin --profile -c sqlite3.c shell.c
./build/gpucc-client --daemon-stop

# Optional: x86-64 Linux ELF64 tests (Arch C and Arch D) via Docker
make test
make test-sqlite
```

To reproduce the SQLite 3.47 native benchmark suite:

```bash
python3 scripts/bench_metal_native.py
# Faster run skipping clang -O2:
python3 scripts/bench_metal_native.py --runs 3 --skip-o2
```

---

## Architecture

Unlike host-heavy hybrid designs, this port preserves `gpucc`'s **end-to-end GPU pipeline** under Metal Shading Language (MSL) constraints:

- **Metal runtime & primitives** (`src/metal_runtime.{h,mm}`, `src/metal_primitives.{h,mm,metal}`):
  - `MTLResidencySet` + `gpuAddress` interval map, PSO cache, batched command encoding, and parallel scan/reduce/radix-sort primitives.
  - Software IEEE-754 binary64 emulation (`soft_f64`) in `src/metal/metal_compat.metal.h` because MSL has no native `double`.
- **Zero-recursion Continuation-VM**:
  - MSL forbids recursion, so parsing/declaration/codegen use explicit device-memory stacks (`FuncCompilerT`).
  - `scripts/check_no_recursion.py` enforces **0 recursion cycles** on every bundled shader during `make`.
  - `src/metal_compile_check.mm` compiles every `.metal` shader and verifies PSO creation and threadgroup memory (`staticTG <= 32768`).
- **Parallel GPU frontend**:
  - **Preprocessor** (`src/metal/gpu_preprocess.metal`): Pass-0 parallel preprocessor + Pass-0b parallel directive pre-decode + threadgroup-accelerated expansion.
  - **Lexer & Indexer** (`src/metal/gpu_lexer.metal`, `src/metal/gpu_struct_index.metal`): 9-state DFA monoid lexing and radix-sort delimiter matching.
  - **Declarations** (`src/metal/gpu_decl_pass.metal.h`, `src/metal/gpu_decl_kernels.metal.h`): `DeclHotCache`, Phase 3A 3-way deferral (`DeferredFuncDecl`, `DeferredStructDef`, `DeferredGlobalInit`), and parallel Phase 3B kernels.
- **Backends & Arch D optimizer**:
  - **Arch C** (`src/metal/arch_abc.metal`, `src/arch_abc_metal.mm`): direct x86-64 ELF64 codegen via `FuncCompilerT<X64Asm>`.
  - **Arch D x86-64 ELF64 (default)** (`src/metal/gpu_ir.metal.h`, `src/metal/arch_d.metal`, `src/arch_d_metal.mm`): 16B/op IR, peephole optimization, compare-branch fusion, callee-saved register allocation (`RBX`, `R12–R15`), giant-function parallel splitting (`src/metal/gpu_par_split.metal.h`), and 32-lane SIMDgroup-cooperative lowering.
  - **Arch D native ARM64 Mach-O** (`src/metal/arch_d_arm64.metal`, `src/metal/gpu_arm64_enc.metal.h`, `src/metal/gpu_arm64_lower.metal.h`, `src/metal/gpu_macho.metal.h`):
    - O(1) switch jump tables (`IR_JT_BR`) in both `VM_SWITCH` and `PAR_SWITCH`, plus `CMP_RI` fallback for non-dense switches.
    - Call-temp stack slot reclamation (`alloc_call_temp`), zero-spill 1-argument direct calls, reverse ARM64 arg loading, and dead `(void)0` cast elimination.
    - 9-register ARM64 callee-saved register allocator (`x19–x27`).
    - IR peepholes (call-spill folding, 1..4 pure-op push/pop elimination, redundant `sxtw` removal, `TEST` branch fusion, `3A0-store`), power-of-2 `IMUL -> LSL`, 8-byte word loops for `rep_movsb`/`rep_stosb`, and ARM64 `CBZ`/`CBNZ` fusion.
    - Parallel AArch64 lowering and Mach-O 64-bit object emission directly on GPU.

---

## Benchmarks (SQLite 3.47, Native ARM64 Mach-O)

Measured on **Apple M4 Max** (macOS 27.3.1, Apple clang 21.0.0) compiling `sqlite3.c + shell.c` (2 TUs, 3,111 functions, 808,289 tokens) at commit `98b0baf`, median of 5 runs:

### Compile Time

| Mode | `gpucc` | `clang -O0` | `clang -O0 -j2` | `clang -O2` |
|---|---:|---:|---:|---:|
| Compile-only (`-c`, daemon) | **442.5 ms** | 832.0 ms (**1.88×**) | 639.2 ms (**1.44×**) | — |
| Compile + link (daemon) | **473.2 ms** | 840.6 ms (**1.78×**) | 669.4 ms (**1.41×**) | 8,425.9 ms (**17.81×**) |
| Compile + link (cold CLI) | **568.7 ms** | 840.6 ms (**1.48×**) | 669.4 ms (**1.18×**) | 8,425.9 ms (**14.82×**) |

Per-stage GPU breakdown (daemon compile + link, `Wall = 430.0 ms`, `CodeBytes = 2,153,052 B`):
`VFS 14.5ms` · `PP 148.5ms` · `DFA 0.55ms` · `Tok 3.21ms` · `Idx 0.75ms` · `Decl 71.7ms` · `Sort 0.28ms` · `IR 136.9ms` · `Opt 8.09ms` · `Lower 18.26ms` · `Mach-O 24.70ms` · `D2H 0.21ms`

### Generated Binary Size (`__TEXT`, ARM64 Mach-O)

| Compiler | `__TEXT` | Executable Size |
|---|---:|---:|
| `gpucc` (ARM64) | 2,260,992 B | 2,499,656 B |
| `clang -O0` | 1,376,256 B | 1,571,784 B |
| `clang -O2` | 1,245,184 B | 1,382,648 B |

### Generated Binary Runtime (100% Bit-Identical)

| Workload | `gpucc` | `clang -O0` | `clang -O2` | vs `-O0` | vs `-O2` |
|---|---:|---:|---:|---:|---:|
| W1: `scripts/sqlite_verify.sql` | **32.3 ms** | 29.0 ms | 13.2 ms | **1.12×** | 2.45× |
| W2: 10K insert + scan + `ORDER BY` | **15.3 ms** | 15.4 ms | 8.3 ms | **0.99×** | 1.83× |
| W3: 30K + `CREATE INDEX` + lookup + `GROUP BY` | **65.8 ms** | 60.8 ms | 25.6 ms | **1.08×** | 2.57× |
| W4: 100K recursive CTE CPU loop | **43.1 ms** | 38.4 ms | 16.6 ms | **1.12×** | 2.59× |

---

## Verification

- `make && make test && make test-sqlite && make test-native && make test-sqlite-native` passes with exit `0`.
- All 7 bundled Metal shaders pass `check_no_recursion.py` (0 cycles) and `metal_compile_check` (`k_arch_d_opt_regalloc` `staticTG=17456`).
- `tests/c99_torture.c`: **45 PASSED, 0 FAILED** (x86-64 Arch C & D, native ARM64 Arch D), including 6 sub-64-bit non-local pre-inc/dec wraparound regression tests.
- `tests/kernel_features_test.c`: **ALL PASSED** (x86-64 Arch C & D, native ARM64 Arch D).
- SQLite 3.47 `scripts/sqlite_verify.sql`: exact SHA-256 `8e5641ac6dc986ffc2da3340162fe019b41f6cb9903284898a1703d163858db8` vs `gcc -O2` and native `clang -O2`.
- All 4 SQLite workloads above (including 30K `CREATE INDEX` + `PRAGMA integrity_check`) match `clang -O2` bit-identically on both native ARM64 and x86-64 Arch D.

---

## Known Limitations

- **Inline assembly / Mini-GAS**: `tests/asm_torture.c` and Linux kernel compilation/QEMU boot remain CUDA-only.
- **No cross-TU persistent header/token/decl cache**: Unlike host-assisted ports, every request runs the full GPU pipeline from raw source.
- **`-O0`-tier codegen**: Competitive with `clang -O0` (`0.99×–1.12×`), intentionally trading `-O2` peak throughput (`1.83×–2.59×`) for fast compilation.
- **Minimal diagnostics**: Targets valid C99 / GNU-C codebases with limited error reporting.
- **Upstream CUDA untested on macOS**: CUDA build rules are preserved and guarded, but not executed on Apple Silicon hosts.
