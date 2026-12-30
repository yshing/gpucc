#include "compiler_api.hpp"
#include "host_vfs.hpp"
#include "metal_runtime.h"
#include <mach-o/dyld.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <vector>
#include <string>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <errno.h>

static std::string resolve_exe_dir() {
    uint32_t sz = 4096;
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(&buf[0], &sz) != 0) {
        buf.resize(sz);
        if (_NSGetExecutablePath(&buf[0], &sz) != 0) return ".";
    }
    buf.resize(strlen(buf.c_str()));
    std::error_code ec;
    auto canon = std::filesystem::weakly_canonical(buf, ec);
    return (ec ? std::filesystem::path(buf) : canon).parent_path().string();
}

static std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("GPUCC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    std::filesystem::path dir = resolve_exe_dir();
    std::error_code ec;
    if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
        return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
    }
    if (std::filesystem::is_directory(dir / "include", ec)) {
        return (dir / "include").string();
    }
    return "include";
}

static std::string resolve_shader_dir() {
    if (const char* env_sh = getenv("GPUCC_SHADER_DIR")) {
        if (env_sh[0] && std::filesystem::is_directory(env_sh)) return env_sh;
    }
    std::filesystem::path dir = resolve_exe_dir();
    std::error_code ec;
    if (std::filesystem::is_directory(dir / "shaders", ec)) {
        return std::filesystem::weakly_canonical(dir / "shaders", ec).string();
    }
    if (std::filesystem::is_directory("build/shaders", ec)) {
        return std::filesystem::weakly_canonical("build/shaders", ec).string();
    }
    return "build/shaders";
}

static std::string resolve_macos_sdk() {
    static std::string cached;
    if (!cached.empty()) return cached;
    FILE* p = ::popen("xcrun --show-sdk-path 2>/dev/null", "r");
    if (p) {
        char buf[1024];
        if (fgets(buf, sizeof(buf), p)) {
            size_t n = strlen(buf);
            while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = '\0';
            if (n > 0 && std::filesystem::is_directory(buf)) cached = buf;
        }
        ::pclose(p);
    }
    return cached;
}

struct CliOpts {
    std::vector<std::string> inputs;
    std::vector<std::string> link_inputs;
    std::vector<std::string> link_flags;
    std::vector<std::string> inc_dirs;
    std::vector<std::string> defines;
    std::vector<std::string> force_includes;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string sysroot;
    std::string target;
    std::string builtin_inc = resolve_builtin_inc();
    GpuArchMode arch = ARCH_D_IR_PIPELINE;
    uint32_t batch_size = 96;
    bool profile = false;
    bool compile_only = false;
    bool nostdinc = false;
    bool is_c11 = false;
    bool show_help = false;
    uint32_t compile_flags = CF_NONE;
};

static inline std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) return p.substr(start, dot - start);
    return p.substr(start);
}

static inline void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + ".o";
    } else {
        out_rel = stem + ".o";
    }
    if (!out_dir.empty()) {
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        size_t slash = src.find_last_of('/');
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) out_full = src.substr(0, dot) + ".o";
        else out_full = src + ".o";
    }
}

static bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: gpucc [options] file1.c [file2.c ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  -o <file>              Output executable (or object file with -c)\n"
        "  -c                     Compile to .o object file(s) without linking\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"
        "  --sysroot <dir>        Sysroot directory containing usr/include (or GPUCC_SYSROOT)\n"
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  -include <header>      Force-include header before compilation\n"
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  --arch=A|B|C|D         Select GPU backend architecture (default: D)\n"
        "  --target=<triple>      arm64-darwin | x86_64-linux (default: arm64-darwin unless GPUCC_SYSROOT/GPUCC_LINKER set)\n"
        "  --native               Alias for --target=arm64-darwin\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon\n"
        "  --daemon-stop          Stop running daemon\n"
        "  -h, --help             Show this help message\n"
    );
}

static bool parse_cli_opts(int argc, char** argv, CliOpts& opt) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop") continue;
        if (a == "--daemon-sock" && i + 1 < argc) { i++; continue; }
        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        else if (a == "-o" && i + 1 < argc) { opt.out_file = argv[++i]; }
        else if (a == "--outdir" && i + 1 < argc) { opt.out_dir = argv[++i]; }
        else if (a == "--emit-archive" && i + 1 < argc) { opt.emit_archive = argv[++i]; }
        else if (a == "--sysroot" && i + 1 < argc) { opt.sysroot = argv[++i]; }
        else if (a.rfind("--sysroot=", 0) == 0) { opt.sysroot = a.substr(10); }
        else if (a == "--batch-size" && i + 1 < argc) { opt.batch_size = (uint32_t)atoi(argv[++i]); if (opt.batch_size < 1) opt.batch_size = 1; }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "--arch=A" || a == "--arch=a") { opt.arch = ARCH_A_TU_THREAD; }
        else if (a == "--arch=B" || a == "--arch=b") { opt.arch = ARCH_B_TU_WARP; }
        else if (a == "--arch=C" || a == "--arch=c") { opt.arch = ARCH_C_FUNC_DIRECT; }
        else if (a == "--arch=D" || a == "--arch=d") { opt.arch = ARCH_D_IR_PIPELINE; }
        else if (a == "--native" || a == "--target=arm64-darwin" || a == "--target=aarch64-apple-darwin" || a == "--target=arm64-apple-darwin") { opt.target = "arm64-darwin"; }
        else if (a == "--target=x86_64-linux" || a == "--target=x86_64-linux-gnu") { opt.target = "x86_64-linux"; }
        else if (a == "--target" && i + 1 < argc) { opt.target = argv[++i]; }
        else if (a == "-I" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a == "-D" && i + 1 < argc) { opt.defines.push_back(argv[++i]); }
        else if (a.rfind("-D", 0) == 0) { opt.defines.push_back(a.substr(2)); }
        else if ((a == "-include" || a == "-imacros") && i + 1 < argc) { opt.force_includes.push_back(argv[++i]); }
        else if (a == "-mcmodel=kernel" || a == "-fno-PIE" || a == "-fno-pie") { opt.compile_flags |= CF_KERNEL_MODEL; }
        else if (a == "-mno-sse" || a == "-mno-sse2") { opt.compile_flags |= CF_NO_SSE; }
        else if (a == "-funsigned-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        else if (a == "-std=gnu11" || a == "-std=c11" || a == "-std=gnu17" || a == "-std=c17") { opt.is_c11 = true; }
        else if ((a == "-l" || a == "-L") && i + 1 < argc) { opt.link_flags.push_back(a + argv[++i]); }
        else if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-Wl,", 0) == 0 ||
                 a == "-pthread" || a == "-static" || a == "-shared" || a == "-rdynamic") {
            opt.link_flags.push_back(a);
        }
        else if ((a == "-MF" || a == "-MT" || a == "-MQ" || a == "-x") && i + 1 < argc) { i++; }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) opt.inputs.push_back(line);
            }
        } else if (a[0] == '-') {
            // Accept standard GCC/Clang flags cleanly
        } else if (has_suffix(a, ".o") || has_suffix(a, ".a") || has_suffix(a, ".so")) {
            opt.link_inputs.push_back(a);
        } else {
            opt.inputs.push_back(a);
        }
    }
    return !opt.inputs.empty();
}

static bool resolve_target_arm64(const CliOpts& opt) {
    if (opt.target == "arm64-darwin" || opt.target == "aarch64-apple-darwin" || opt.target == "arm64-apple-darwin") {
        return true;
    }
    if (opt.target == "x86_64-linux" || opt.target == "x86_64-linux-gnu") {
        return false;
    }
    if (opt.compile_flags & CF_KERNEL_MODEL) return false;
    const char* sr = getenv("GPUCC_SYSROOT");
    const char* lk = getenv("GPUCC_LINKER");
    if ((sr && sr[0]) || (lk && lk[0]) || !opt.sysroot.empty()) return false;
    return true;
}

static void init_metal_once() {
    static bool done = false;
    if (done) return;
    done = true;
    METAL_CHECK(metalInit());
    std::string shdir = resolve_shader_dir();
    METAL_CHECK(metal_set_shader_dir(shdir.c_str()));
}

struct MetalDaemonState {
    PersistentVfsSlab  vfs_slab;
    DaemonVfsCache     vfs_cache;
    DaemonVfsSnapshot  vfs_snap;
    GpuPchContext      cached_pch;
    uint64_t           cached_pch_sig_lo = 0;
    uint64_t           cached_pch_sig_hi = 0;
    bool               cached_pch_valid  = false;
    int8_t*            d_tu_pch_id       = nullptr;
    uint32_t           d_pch_id_cap      = 0;

    int8_t* ensure_d_pch_id(uint32_t n) {
        if (n > d_pch_id_cap) {
            if (d_tu_pch_id) metal_free(d_tu_pch_id);
            METAL_CHECK(metal_malloc((void**)&d_tu_pch_id, n));
            d_pch_id_cap = n;
        }
        return d_tu_pch_id;
    }

    void release_all() {
        vfs_snap.invalidate();
        if (cached_pch_valid) {
            gpu_release_multi_pch(cached_pch);
            cached_pch_valid = false;
        }
        cached_pch_sig_lo = 0;
        cached_pch_sig_hi = 0;
        if (d_tu_pch_id) { metal_free(d_tu_pch_id); d_tu_pch_id = nullptr; d_pch_id_cap = 0; }
        vfs_slab.release();
        gpu_frontend_release_cache();
        gpu_arch_d_release_pool();
    }
};

static int run_compile(const CliOpts& opt, MetalDaemonState* daemon = nullptr) {
    init_metal_once();

    bool is_arm64_darwin = resolve_target_arm64(opt);
    uint32_t compile_flags = opt.compile_flags;
    if (is_arm64_darwin) compile_flags |= CF_TARGET_ARM64_DARWIN;
    else compile_flags &= ~CF_TARGET_ARM64_DARWIN;

    std::string prev_sysroot;
    bool had_prev_sysroot = false;
    if (const char* ps = getenv("GPUCC_SYSROOT")) { had_prev_sysroot = true; prev_sysroot = ps; }
    if (!opt.sysroot.empty()) {
        setenv("GPUCC_SYSROOT", opt.sysroot.c_str(), 1);
    } else if (is_arm64_darwin) {
        std::string sdk = resolve_macos_sdk();
        if (!sdk.empty()) setenv("GPUCC_SYSROOT", sdk.c_str(), 1);
    }

    auto wall_t0 = std::chrono::high_resolution_clock::now();
    CompileProfile prof{};
    prof.total_tus = (uint32_t)opt.inputs.size();

    bool enable_pch = (opt.arch == ARCH_D_IR_PIPELINE && opt.inputs.size() >= 16 && getenv("GPUCC_NO_PCH") == nullptr);
    uint32_t max_pchs = 0u;
    if (enable_pch) {
        size_t n_in = opt.inputs.size();
        if (n_in >= 400)      max_pchs = 20u;
        else if (n_in >= 128) max_pchs = 8u;
        else                  max_pchs = 4u;
        if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
            int v = atoi(env_pchs);
            if (v >= 0 && v <= 32) max_pchs = (uint32_t)v;
        }
        if (max_pchs == 0u) enable_pch = false;
    }

    std::string env_key, req_key;
    if (daemon) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        env_key.reserve(1024);
        env_key.append(cwd); env_key.push_back('\0');
        env_key.append(std::to_string(compile_flags)); env_key.push_back('\0');
        env_key.push_back(opt.is_c11 ? '1' : '0');
        env_key.push_back(opt.nostdinc ? '1' : '0');
        env_key.push_back('\0');
        env_key.append(opt.builtin_inc); env_key.push_back('\0');
        for (const auto& s : opt.inc_dirs)       { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.defines)        { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

        req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
        req_key.append(env_key);
        req_key.push_back(enable_pch ? 'P' : 'N');
        req_key.push_back(getenv("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
        req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
        for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b;
    MultiPchPlan pch_plan;
    std::vector<int32_t> tu_fids;
    GpuVfs vfs{};
    bool vfs_tier1_hit = false;
    uint64_t cur_pch_sig_lo = 0, cur_pch_sig_hi = 0;
    bool have_tracking = false;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;

    if (daemon && daemon->vfs_snap.valid && daemon->vfs_snap.req_key == req_key &&
        daemon->vfs_snap.validate_disk_unchanged())
    {
        vfs_tier1_hit  = true;
        vfs            = daemon->vfs_snap.cached_vfs;
        tu_fids        = daemon->vfs_snap.cached_tu_fids;
        pch_plan       = daemon->vfs_snap.cached_pch_plan;
        cur_pch_sig_lo = daemon->vfs_snap.pch_sig_lo;
        cur_pch_sig_hi = daemon->vfs_snap.pch_sig_hi;
        if (had_prev_sysroot) setenv("GPUCC_SYSROOT", prev_sysroot.c_str(), 1);
        else unsetenv("GPUCC_SYSROOT");
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                    daemon->vfs_snap.tracked_files.size(), daemon->vfs_snap.tracked_dirs.size());
            fflush(stderr);
        }
    } else {
        if (daemon) daemon->vfs_snap.invalidate();
        tu_fids = vfs_b.build_host(
            opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
            opt.force_includes, opt.nostdinc, compile_flags, opt.is_c11,
            enable_pch ? &pch_plan : nullptr, max_pchs,
            daemon ? &daemon->vfs_cache : nullptr);
        if (had_prev_sysroot) setenv("GPUCC_SYSROOT", prev_sysroot.c_str(), 1);
        else unsetenv("GPUCC_SYSROOT");
        if (tu_fids.empty() && !opt.inputs.empty()) return 1;

        if (daemon) {
            gpu_frontend_invalidate_pp_cache();
            have_tracking = vfs_b.collect_tracking_and_pch_sig(
                env_key, pch_plan, tracked_files, tracked_dirs, cur_pch_sig_lo, cur_pch_sig_hi);
        }
        vfs_b.upload_to_gpu(vfs, daemon ? &daemon->vfs_slab : nullptr);
        if (daemon && have_tracking) {
            daemon->vfs_snap.req_key        = req_key;
            daemon->vfs_snap.tracked_files  = std::move(tracked_files);
            daemon->vfs_snap.tracked_dirs   = std::move(tracked_dirs);
            daemon->vfs_snap.cached_vfs     = vfs;
            daemon->vfs_snap.cached_tu_fids = tu_fids;
            daemon->vfs_snap.cached_pch_plan = pch_plan;
            daemon->vfs_snap.pch_sig_lo     = cur_pch_sig_lo;
            daemon->vfs_snap.pch_sig_hi     = cur_pch_sig_hi;
            daemon->vfs_snap.valid          = true;
        }
    }
    prof.host_vfs_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    uint32_t num_tus = (uint32_t)tu_fids.size();

    GpuPchContext local_pch_ctx;
    const GpuPchContext* active_pch = nullptr;
    double pch_build_ms = 0.0;
    if (enable_pch && !pch_plan.synth_fids.empty()) {
        if (daemon && (vfs_tier1_hit || have_tracking)) {
            bool pch_sig_match = daemon->cached_pch_valid &&
                                 daemon->cached_pch.num_pchs == pch_plan.synth_fids.size() &&
                                 daemon->cached_pch_sig_lo == cur_pch_sig_lo &&
                                 daemon->cached_pch_sig_hi == cur_pch_sig_hi;
            if (vfs_tier1_hit && pch_sig_match) {
                active_pch = &daemon->cached_pch;
                pch_build_ms = 0.0;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n", active_pch->num_pchs);
                    fflush(stderr);
                }
            } else if (pch_sig_match) {
                gpu_pp_refresh_pch_states(vfs, pch_plan.synth_fids, pch_build_ms);
                active_pch = &daemon->cached_pch;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                            active_pch->num_pchs, pch_build_ms);
                    fflush(stderr);
                }
            } else {
                if (daemon->cached_pch_valid) {
                    gpu_release_multi_pch(daemon->cached_pch);
                    daemon->cached_pch_valid = false;
                }
                gpu_build_multi_pch(vfs, pch_plan.synth_fids, compile_flags, daemon->cached_pch, pch_build_ms);
                daemon->cached_pch_sig_lo = cur_pch_sig_lo;
                daemon->cached_pch_sig_hi = cur_pch_sig_hi;
                daemon->cached_pch_valid  = (daemon->cached_pch.num_pchs > 0u);
                if (daemon->cached_pch_valid) active_pch = &daemon->cached_pch;
            }
        } else {
            gpu_build_multi_pch(vfs, pch_plan.synth_fids, compile_flags, local_pch_ctx, pch_build_ms);
            if (local_pch_ctx.num_pchs > 0u) active_pch = &local_pch_ctx;
        }
    }

    // Ensure output directory exists once before wave loop
    if (!opt.out_dir.empty() && opt.emit_archive.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(opt.out_dir, ec);
    }

    std::unordered_map<std::string, int> stem_counts;
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;
    std::vector<std::string> out_paths(num_tus), out_rels(num_tus);
    for (uint32_t i = 0; i < num_tus; i++) {
        if (num_tus == 1 && !opt.out_file.empty() && opt.compile_only) {
            out_paths[i] = opt.out_file;
            out_rels[i] = fast_stem(opt.out_file) + ".o";
        } else {
            make_obj_names(opt.inputs[i], opt.out_dir, i, stem_counts[fast_stem(opt.inputs[i])] > 1, out_paths[i], out_rels[i]);
        }
    }

    uint32_t wave_sz = (opt.batch_size > 0u) ? opt.batch_size : 96u;
    if ((compile_flags & CF_KERNEL_MODEL) != 0u && wave_sz > 128u && getenv("GPUCC_ALLOW_LARGE_WAVE") == nullptr) {
        wave_sz = 128u;
    }

    int8_t* d_tu_pch_id = nullptr;
    if (active_pch) {
        uint32_t pid_n = std::min(wave_sz, num_tus);
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(pid_n);
        else METAL_CHECK(metal_malloc((void**)&d_tu_pch_id, pid_n));
    }

    for (uint32_t w_start = 0; w_start < num_tus; w_start += wave_sz) {
        uint32_t w_count = std::min(wave_sz, num_tus - w_start);
        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = tu_fids[w_start + i];
        }
        TuDesc* d_tus = nullptr;
        METAL_CHECK(metal_malloc((void**)&d_tus, sizeof(TuDesc) * w_count));
        METAL_CHECK(metal_memcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, metalMemcpyHostToDevice));

        if (d_tu_pch_id) {
            std::vector<int8_t> h_pch_ids(w_count, -1);
            for (uint32_t i = 0; i < w_count; i++) {
                size_t gidx = (size_t)w_start + i;
                if (gidx < pch_plan.tu_pch_id.size()) h_pch_ids[i] = pch_plan.tu_pch_id[gidx];
            }
            METAL_CHECK(metal_memcpy(d_tu_pch_id, h_pch_ids.data(), w_count, metalMemcpyHostToDevice));
        }

        CompileProfile wprof{};
        TokenStreamSoA ts{};
        gpu_run_frontend(vfs, d_tus, w_count, ts, wprof, d_tu_pch_id);

        CompiledObjResult wres{};
        if (is_arm64_darwin)                     gpu_run_backend_arch_d(ts, d_tus, w_count, wprof, wres, compile_flags, active_pch, d_tu_pch_id);
        else if (opt.arch == ARCH_A_TU_THREAD)   gpu_run_backend_arch_a(ts, d_tus, w_count, wprof, wres);
        else if (opt.arch == ARCH_B_TU_WARP)     gpu_run_backend_arch_b(ts, d_tus, w_count, wprof, wres);
        else if (opt.arch == ARCH_C_FUNC_DIRECT) gpu_run_backend_arch_c(ts, d_tus, w_count, wprof, wres, compile_flags);
        else                                     gpu_run_backend_arch_d(ts, d_tus, w_count, wprof, wres, compile_flags, active_pch, d_tu_pch_id);

        prof.total_funcs           += wprof.total_funcs;
        prof.total_tokens          += wprof.total_tokens;
        prof.total_code_bytes      += wprof.total_code_bytes;
        prof.gpu_preprocess_ms     += wprof.gpu_preprocess_ms;
        prof.gpu_lex_dfa_ms        += wprof.gpu_lex_dfa_ms;
        prof.gpu_lex_tok_ms        += wprof.gpu_lex_tok_ms;
        prof.gpu_struct_idx_ms     += wprof.gpu_struct_idx_ms;
        prof.gpu_decl_pass_ms      += wprof.gpu_decl_pass_ms;
        prof.gpu_func_sort_ms      += wprof.gpu_func_sort_ms;
        prof.gpu_func_parse_ir_ms  += wprof.gpu_func_parse_ir_ms;
        prof.gpu_ir_opt_regalloc_ms += wprof.gpu_ir_opt_regalloc_ms;
        prof.gpu_x86_lower_ms      += wprof.gpu_x86_lower_ms;
        prof.gpu_elf_build_ms      += wprof.gpu_elf_build_ms;
        prof.d2h_ms                += wprof.d2h_ms;

        const uint8_t* base = wres.elf_buf.data();
        if (!opt.emit_archive.empty()) {
            std::vector<const uint8_t*> ptrs(w_count);
            std::vector<size_t> sizes(w_count);
            std::vector<std::string> wrels(w_count);
            for (uint32_t i = 0; i < w_count; i++) {
                ptrs[i]  = base + wres.tu_off[i];
                sizes[i] = wres.tu_size[i];
                wrels[i] = out_rels[w_start + i];
            }
            if (!write_gnu_ar_archive(opt.emit_archive, wrels, ptrs, sizes, w_start > 0u)) return 1;
        } else {
            for (uint32_t i = 0; i < w_count; i++) {
                FILE* fp = fopen(out_paths[w_start + i].c_str(), "wb");
                if (!fp) {
                    fprintf(stderr, "gpucc: cannot open output %s\n", out_paths[w_start + i].c_str());
                    return 1;
                }
                if (wres.tu_size[i] > 0) fwrite(base + wres.tu_off[i], 1, wres.tu_size[i], fp);
                fclose(fp);
            }
        }

        metal_free(d_tus);
        if (ts.d_src) metal_free(ts.d_src);
        if (ts.d_kind) metal_free(ts.d_kind);
        if (ts.d_off) metal_free(ts.d_off);
        if (ts.d_len) metal_free(ts.d_len);
        if (ts.d_val) metal_free(ts.d_val);
        if (ts.d_flags) metal_free(ts.d_flags);
        if (ts.d_match) metal_free(ts.d_match);
        if (ts.d_depth) metal_free(ts.d_depth);
        if (ts.d_line) metal_free(ts.d_line);
    }

    uint32_t npchs = active_pch ? active_pch->num_pchs : 0u;
    if (!daemon) {
        if (d_tu_pch_id) metal_free(d_tu_pch_id);
        if (local_pch_ctx.num_pchs > 0u) gpu_release_multi_pch(local_pch_ctx);
        gpu_frontend_invalidate_pp_cache();
        HostVfsBuilder::free_gpu(vfs);
    }

    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - wall_t0).count();
    prof.total_wall_ms = wall_ms;

    if (opt.profile) {
        const char* aname = (opt.arch == ARCH_A_TU_THREAD) ? "A" :
                            (opt.arch == ARCH_B_TU_WARP)   ? "B" :
                            (opt.arch == ARCH_C_FUNC_DIRECT) ? "C" : "D";
        if (opt.arch == ARCH_D_IR_PIPELINE) {
            if (npchs > 0u) {
                fprintf(stderr,
                    "[gpucc-metal arch=%s] TUs=%u Funcs=%u Tokens=%u CodeBytes=%llu | "
                    "VFS=%.1fms PCH(%u)=%.1fms PP=%.1fms DFA=%.2fms Tok=%.2fms Idx=%.2fms | "
                    "Decl=%.1fms Sort=%.2fms IR=%.1fms Opt=%.2fms Lower=%.2fms ELF=%.2fms D2H=%.2fms | Wall=%.1fms\n",
                    aname, prof.total_tus, prof.total_funcs, prof.total_tokens, (unsigned long long)prof.total_code_bytes,
                    prof.host_vfs_ms, npchs, pch_build_ms, prof.gpu_preprocess_ms, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms,
                    prof.gpu_decl_pass_ms, prof.gpu_func_sort_ms, prof.gpu_func_parse_ir_ms,
                    prof.gpu_ir_opt_regalloc_ms, prof.gpu_x86_lower_ms,
                    prof.gpu_elf_build_ms, prof.d2h_ms, prof.total_wall_ms);
            } else {
                fprintf(stderr,
                    "[gpucc-metal arch=%s] TUs=%u Funcs=%u Tokens=%u CodeBytes=%llu | "
                    "VFS=%.1fms PP=%.1fms DFA=%.2fms Tok=%.2fms Idx=%.2fms | "
                    "Decl=%.1fms Sort=%.2fms IR=%.1fms Opt=%.2fms Lower=%.2fms ELF=%.2fms D2H=%.2fms | Wall=%.1fms\n",
                    aname, prof.total_tus, prof.total_funcs, prof.total_tokens, (unsigned long long)prof.total_code_bytes,
                    prof.host_vfs_ms, prof.gpu_preprocess_ms, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms,
                    prof.gpu_decl_pass_ms, prof.gpu_func_sort_ms, prof.gpu_func_parse_ir_ms,
                    prof.gpu_ir_opt_regalloc_ms, prof.gpu_x86_lower_ms,
                    prof.gpu_elf_build_ms, prof.d2h_ms, prof.total_wall_ms);
            }
        } else {
            fprintf(stderr,
                "[gpucc-metal arch=%s] TUs=%u Funcs=%u Tokens=%u CodeBytes=%llu | "
                "VFS=%.1fms PP=%.1fms DFA=%.2fms Tok=%.2fms Idx=%.2fms | "
                "Decl=%.1fms Sort=%.2fms Codegen=%.1fms ELF=%.2fms D2H=%.2fms | Wall=%.1fms\n",
                aname, prof.total_tus, prof.total_funcs, prof.total_tokens, (unsigned long long)prof.total_code_bytes,
                prof.host_vfs_ms, prof.gpu_preprocess_ms, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, prof.gpu_struct_idx_ms,
                prof.gpu_decl_pass_ms, prof.gpu_func_sort_ms, prof.gpu_func_parse_ir_ms, prof.gpu_elf_build_ms,
                prof.d2h_ms, prof.total_wall_ms);
        }
    }
    return 0;
}

static int run_compile_and_link(const CliOpts& opt, MetalDaemonState* daemon = nullptr) {
    bool auto_link = !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() &&
                     !has_suffix(opt.out_file, ".o");
    if (!auto_link) return run_compile(opt, daemon);

    std::string tmp_dir = "/tmp/gpucc_link_" + std::to_string(::getpid());
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.out_file.clear();
    comp_opt.out_dir = tmp_dir;

    int rc = run_compile(comp_opt, daemon);
    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(full);
        }

        const char* env_linker = getenv("GPUCC_LINKER");
        bool is_arm64_darwin = resolve_target_arm64(opt);
        std::string linker = is_arm64_darwin
            ? std::string("/usr/bin/clang")
            : ((env_linker && env_linker[0]) ? std::string(env_linker) : std::string("cc"));
        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        std::vector<std::string> args = { linker };
        if (is_arm64_darwin) {
            args.push_back("-arch");
            args.push_back("arm64");
        }
        for (const auto& o : objs) args.push_back(o);
        for (const auto& li : opt.link_inputs) args.push_back(li);
        args.push_back("-o");
        args.push_back(exe_out);
        for (const auto& lf : opt.link_flags) args.push_back(lf);

        std::vector<char*> cargv;
        for (auto& s : args) cargv.push_back(&s[0]);
        cargv.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid == 0) {
            ::execvp(linker.c_str(), cargv.data());
            perror("gpucc: failed to invoke linker");
            _exit(127);
        } else if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            rc = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
        } else {
            perror("gpucc: fork failed");
            rc = 1;
        }
    }

    std::filesystem::remove_all(tmp_dir, ec);
    return rc;
}

// ============================================================
// Minimal Resident Daemon Server / Client (macOS mkstemp+unlink!)
// ============================================================
static constexpr uint32_t DAEMON_MAGIC = 0x47505543u;
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

static std::string default_daemon_sock() {
    if (const char* s = getenv("GPUCC_DAEMON_SOCK")) if (s[0]) return s;
    return "/tmp/gpucc_metal_" + std::to_string(::getuid()) + ".sock";
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) { if (errno == EINTR) continue; return false; }
        p += w; n -= (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = ::read(fd, p, n);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; return false; }
        p += r; n -= (size_t)r;
    }
    return true;
}

static void w_u32(std::vector<uint8_t>& b, uint32_t v) {
    size_t o = b.size(); b.resize(o + 4); memcpy(&b[o], &v, 4);
}
static void w_str(std::vector<uint8_t>& b, const std::string& s) {
    w_u32(b, (uint32_t)s.size());
    if (!s.empty()) { size_t o = b.size(); b.resize(o + s.size()); memcpy(&b[o], s.data(), s.size()); }
}
static bool r_u32(int fd, uint32_t& v) { return read_all_fd(fd, &v, 4); }
static bool r_str(int fd, std::string& s) {
    uint32_t n = 0; if (!r_u32(fd, n)) return false;
    s.resize(n); return n == 0 || read_all_fd(fd, &s[0], n);
}

static int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return 1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("gpucc --client connect"); ::close(fd); return 1;
    }
    std::vector<uint8_t> req;
    w_u32(req, DAEMON_MAGIC);
    w_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);
    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        w_str(req, cwd);
        static const char* ENV_KEYS[] = {
            "GPUCC_SYSROOT", "GPUCC_LINKER", "GPUCC_SHADER_DIR", "GPUCC_INCLUDE_DIR", "GPUCC_TRACE",
            "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH"
        };
        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : ENV_KEYS) {
            if (const char* v = getenv(k)) envs.push_back({k, v});
        }
        w_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { w_str(req, kv.first); w_str(req, kv.second); }
        w_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) w_str(req, argv[i]);
    }
    if (!write_all_fd(fd, req.data(), req.size())) { ::close(fd); return 1; }

    uint32_t rc = 1; std::string out_s, err_s;
    if (!r_u32(fd, rc) || !r_str(fd, out_s) || !r_str(fd, err_s)) { ::close(fd); return 1; }
    if (!out_s.empty()) { ssize_t w = ::write(STDOUT_FILENO, out_s.data(), out_s.size()); (void)w; }
    if (!err_s.empty()) { ssize_t w = ::write(STDERR_FILENO, err_s.data(), err_s.size()); (void)w; }
    ::close(fd);
    return (int)(int32_t)rc;
}

static int make_unlinked_tmpfd(const char* tmpl) {
    char path[128];
    strncpy(path, tmpl, sizeof(path) - 1);
    path[sizeof(path) - 1] = '\0';
    int fd = ::mkstemp(path);
    if (fd >= 0) ::unlink(path);
    return fd;
}

static int run_daemon_server(const std::string& sock_path) {
    init_metal_once();
    METAL_CHECK(metal_preload_library("gpu_preprocess"));
    METAL_CHECK(metal_preload_library("gpu_lexer"));
    METAL_CHECK(metal_preload_library("gpu_struct_index"));
    METAL_CHECK(metal_preload_library("arch_abc"));
#ifdef GPUCC_HAS_ARCH_D
    METAL_CHECK(metal_preload_library("arch_d"));
    METAL_CHECK(metal_preload_library("arch_d_arm64"));
#endif

    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(srv); return 1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(srv); return 1; }
    if (::listen(srv, 16) != 0) { perror("listen"); ::close(srv); return 1; }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int tf_out = make_unlinked_tmpfd("/tmp/gpucc_dm_out_XXXXXX");
    int tf_err = make_unlinked_tmpfd("/tmp/gpucc_dm_err_XXXXXX");

    static const char* ENV_KEYS[] = {
        "GPUCC_SYSROOT", "GPUCC_LINKER", "GPUCC_SHADER_DIR", "GPUCC_INCLUDE_DIR", "GPUCC_TRACE",
        "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH"
    };

    MetalDaemonState daemon;

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) { if (errno == EINTR) continue; break; }
        uint32_t magic = 0, cmd = 0;
        if (!r_u32(cfd, magic) || magic != DAEMON_MAGIC || !r_u32(cfd, cmd)) { ::close(cfd); continue; }
        if (cmd == DCMD_STOP) {
            daemon.release_all();
            std::vector<uint8_t> resp; w_u32(resp, 0); w_str(resp, ""); w_str(resp, "");
            write_all_fd(cfd, resp.data(), resp.size());
            ::close(cfd); break;
        }
        if (cmd != DCMD_COMPILE) { ::close(cfd); continue; }
        std::string cwd; uint32_t nenv = 0, rargc = 0;
        bool ok = r_str(cfd, cwd) && r_u32(cfd, nenv);
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        for (uint32_t i = 0; i < nenv && ok; i++) ok = r_str(cfd, envs[i].first) && r_str(cfd, envs[i].second);
        if (ok) ok = r_u32(cfd, rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = r_str(cfd, args[i]);
        if (!ok) { ::close(cfd); continue; }

        for (const char* k : ENV_KEYS) ::unsetenv(k);
        for (const auto& kv : envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!cwd.empty()) { int cr = ::chdir(cwd.c_str()); (void)cr; }

        (void)::ftruncate(tf_out, 0); ::lseek(tf_out, 0, SEEK_SET);
        (void)::ftruncate(tf_err, 0); ::lseek(tf_err, 0, SEEK_SET);
        fflush(stdout); fflush(stderr);
        ::dup2(tf_out, STDOUT_FILENO);
        ::dup2(tf_err, STDERR_FILENO);

        std::vector<char*> cargv(rargc);
        for (uint32_t i = 0; i < rargc; i++) cargv[i] = &args[i][0];
        CliOpts opt;
        int rc = 1;
        if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
            print_usage(opt.show_help ? stdout : stderr);
            rc = opt.show_help ? 0 : 1;
        } else {
            rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

        auto read_tmp = [](int mfd) -> std::string {
            off_t sz = ::lseek(mfd, 0, SEEK_END);
            std::string s;
            if (sz > 0) { s.resize((size_t)sz); ::lseek(mfd, 0, SEEK_SET); read_all_fd(mfd, &s[0], (size_t)sz); }
            return s;
        };
        std::string out_s = read_tmp(tf_out);
        std::string err_s = read_tmp(tf_err);
        std::vector<uint8_t> resp;
        w_u32(resp, (uint32_t)(int32_t)rc);
        w_str(resp, out_s);
        w_str(resp, err_s);
        write_all_fd(cfd, resp.data(), resp.size());
        ::close(cfd);
    }

    if (tf_out >= 0) ::close(tf_out);
    if (tf_err >= 0) ::close(tf_err);
    ::close(orig_out); ::close(orig_err);
    ::close(srv);
    ::unlink(sock_path.c_str());
    return 0;
}

int main(int argc, char** argv) {
    bool is_daemon = false, is_client = false, is_stop = false;
    std::string sock_path = default_daemon_sock();
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("GPUCC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }
    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true);
    if (is_client) return run_daemon_client(argc, argv, sock_path, false);
    if (is_daemon) return run_daemon_server(sock_path);

    CliOpts opt;
    if (!parse_cli_opts(argc, argv, opt)) {
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }
    return run_compile_and_link(opt);
}
