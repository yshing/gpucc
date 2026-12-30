#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "metal_runtime.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <mach-o/dyld.h>

namespace {

struct BufEntry {
    id<MTLBuffer> buf;
    uint64_t      gpu_addr;
    uint64_t      cpu_addr;
    size_t        size;
};

struct MetalCtx {
    std::mutex mutex;
    bool initialized = false;
    bool rset_dirty = false;
    bool has_inflight_work = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLResidencySet> rset = nil;
    id<MTLCommandBuffer> active_cb = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
    id<MTLComputePipelineState> active_pso = nil;

    // Interval map keyed by gpu_addr (sorted for O(log N) interior pointer lookup)
    std::map<uint64_t, BufEntry> gpu_allocs;
    // Reverse map keyed by cpu_addr (for optional lookups)
    std::map<uint64_t, BufEntry> cpu_allocs;
    // Buffers deferred for release until after metal_sync()
    std::vector<id<MTLBuffer>> pending_free;

    std::string shader_dir;
    std::unordered_map<std::string, id<MTLLibrary>> libs;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    // Stats
    uint64_t total_dispatches = 0;
    uint64_t total_syncs = 0;
    uint64_t total_alloc_bytes = 0;
    uint64_t peak_alloc_bytes = 0;
    uint64_t current_alloc_bytes = 0;
    std::string last_error;
};

MetalCtx& ctx() {
    static MetalCtx c;
    return c;
}

static std::string find_default_shader_dir() {
    if (const char* env = getenv("GPUCC_SHADER_DIR")) {
        if (env[0] && std::filesystem::is_directory(env)) return env;
    }
    char exe_buf[4096];
    uint32_t sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) {
        std::error_code ec;
        std::filesystem::path dir = std::filesystem::weakly_canonical(exe_buf, ec).parent_path();
        if (std::filesystem::is_directory(dir / "shaders", ec)) return (dir / "shaders").string();
        if (std::filesystem::is_directory(dir / ".." / "build" / "shaders", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "build" / "shaders", ec).string();
        }
    }
    if (std::filesystem::is_directory("build/shaders")) return "build/shaders";
    return "shaders";
}

static void init_locked(MetalCtx& c) {
    if (c.initialized) return;
    @autoreleasepool {
        c.device = MTLCreateSystemDefaultDevice();
        if (!c.device) {
            c.last_error = "No Metal device found";
            fprintf(stderr, "[METAL ERROR] No Metal device found\n");
            exit(1);
        }
        c.queue = [c.device newCommandQueue];
        if (!c.queue) {
            c.last_error = "Failed to create MTLCommandQueue";
            fprintf(stderr, "[METAL ERROR] Failed to create MTLCommandQueue\n");
            exit(1);
        }
        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.initialCapacity = 512;
        NSError* err = nil;
        c.rset = [c.device newResidencySetWithDescriptor:rdesc error:&err];
        if (!c.rset) {
            c.last_error = err ? [[err localizedDescription] UTF8String] : "Failed to create MTLResidencySet";
            fprintf(stderr, "[METAL ERROR] %s\n", c.last_error.c_str());
            exit(1);
        }
        [c.queue addResidencySet:c.rset];
        if (c.shader_dir.empty()) c.shader_dir = find_default_shader_dir();
        c.initialized = true;
    }
}

static void commit_rset_if_dirty_locked(MetalCtx& c) {
    if (c.rset_dirty) {
        [c.rset commit];
        c.rset_dirty = false;
    }
}

static metalError_t sync_locked(MetalCtx& c) {
    if (!c.initialized) return metalSuccess;
    if (!c.active_cb && !c.has_inflight_work && c.pending_free.empty()) {
        return metalSuccess;
    }
    @autoreleasepool {
        if (c.active_enc) {
            [c.active_enc endEncoding];
            c.active_enc = nil;
            c.active_pso = nil;
        }
        if (c.active_cb) {
            id<MTLCommandBuffer> cb = c.active_cb;
            c.active_cb = nil;
            commit_rset_if_dirty_locked(c);
            [cb commit];
            [cb waitUntilCompleted];
            c.total_syncs++;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSError* err = cb.error;
                c.last_error = err ? [[err localizedDescription] UTF8String] : "Command buffer failed";
                fprintf(stderr, "[METAL GPU ERROR] status=%ld err=%s\n", (long)cb.status, c.last_error.c_str());
                return -2;
            }
        }
        c.has_inflight_work = false;
        if (!c.pending_free.empty()) {
            for (id<MTLBuffer> buf : c.pending_free) {
                [c.rset removeAllocation:buf];
                c.rset_dirty = true;
            }
            c.pending_free.clear();
            commit_rset_if_dirty_locked(c);
        }
    }
    return metalSuccess;
}

static id<MTLLibrary> load_lib_locked(MetalCtx& c, const std::string& lib_name) {
    auto it = c.libs.find(lib_name);
    if (it != c.libs.end()) return it->second;

    if (c.shader_dir.empty()) c.shader_dir = find_default_shader_dir();
    std::string path = c.shader_dir + "/" + lib_name + ".metal";
    std::ifstream ifs(path);
    if (!ifs) {
        c.last_error = "Shader file not found: " + path;
        fprintf(stderr, "[METAL ERROR] %s\n", c.last_error.c_str());
        return nil;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string src = oss.str();

    @autoreleasepool {
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            opts.mathMode = MTLMathModeSafe;
        }
        NSError* err = nil;
        NSString* nsrc = [NSString stringWithUTF8String:src.c_str()];
        id<MTLLibrary> lib = [c.device newLibraryWithSource:nsrc options:opts error:&err];
        if (!lib) {
            c.last_error = err ? [[err localizedDescription] UTF8String] : ("Compile failed: " + path);
            fprintf(stderr, "[METAL COMPILE ERROR] %s:\n%s\n", path.c_str(), c.last_error.c_str());
            return nil;
        }
        c.libs[lib_name] = lib;
        return lib;
    }
}

static id<MTLComputePipelineState> load_pso_locked(MetalCtx& c, const std::string& lib_name, const std::string& kernel_name) {
    std::string key = lib_name + "::" + kernel_name;
    auto it = c.psos.find(key);
    if (it != c.psos.end()) return it->second;

    id<MTLLibrary> lib = load_lib_locked(c, lib_name);
    if (!lib) return nil;

    @autoreleasepool {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kernel_name.c_str()]];
        if (!fn) {
            c.last_error = "Kernel not found: " + key;
            fprintf(stderr, "[METAL ERROR] %s\n", c.last_error.c_str());
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [c.device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            c.last_error = err ? [[err localizedDescription] UTF8String] : ("PSO creation failed: " + key);
            fprintf(stderr, "[METAL PSO ERROR] %s:\n%s\n", key.c_str(), c.last_error.c_str());
            return nil;
        }
        c.psos[key] = pso;
        return pso;
    }
}

static void* resolve_ptr_locked(const MetalCtx& c, const void* ptr, bool* is_gpu = nullptr) {
    if (!ptr) {
        if (is_gpu) *is_gpu = false;
        return nullptr;
    }
    uint64_t addr = (uint64_t)ptr;
    auto it = c.gpu_allocs.upper_bound(addr);
    if (it != c.gpu_allocs.begin()) {
        --it;
        const BufEntry& e = it->second;
        if (addr >= e.gpu_addr && addr < e.gpu_addr + e.size) {
            if (is_gpu) *is_gpu = true;
            return (void*)(e.cpu_addr + (addr - e.gpu_addr));
        }
    }
    if (is_gpu) *is_gpu = false;
    return const_cast<void*>(ptr);
}

static double now_ms() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(t).count();
}

} // namespace

extern "C" {

const char* metalGetErrorString(metalError_t err) {
    if (err == metalSuccess) return "success";
    const std::string& s = ctx().last_error;
    return s.empty() ? "metal error" : s.c_str();
}

metalError_t metalInit(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    return metalSuccess;
}

MetalDevInfo metal_dev_info_get(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    MetalDevInfo info{};
    // Apple M4 Max = 40 GPU cores; no public core-count API in Metal, use a sensible default for Apple9
    info.sm_count = 40;
    info.cc_major = 3;
    info.cc_minor = 2;
    info.vram_bytes = (size_t)[c.device recommendedMaxWorkingSetSize];
    info.simd_width = 32;
    info.max_tg_mem = (size_t)[c.device maxThreadgroupMemoryLength];
    return info;
}

metalError_t metal_malloc(void** out_ptr, size_t size) {
    if (!out_ptr) return -1;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    // Align to 16 bytes, minimum 16 bytes (zero-size mallocs still return unique valid GPU addr)
    size_t alloc_sz = (size == 0) ? 16 : ((size + 15ULL) & ~15ULL);
    @autoreleasepool {
        id<MTLBuffer> buf = [c.device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) {
            c.last_error = "newBufferWithLength failed for " + std::to_string(alloc_sz) + " bytes";
            *out_ptr = nullptr;
            return -1;
        }
        uint64_t gaddr = [buf gpuAddress];
        uint64_t caddr = (uint64_t)[buf contents];
        BufEntry e{buf, gaddr, caddr, alloc_sz};
        c.gpu_allocs[gaddr] = e;
        c.cpu_allocs[caddr] = e;
        [c.rset addAllocation:buf];
        c.rset_dirty = true;
        c.total_alloc_bytes += alloc_sz;
        c.current_alloc_bytes += alloc_sz;
        if (c.current_alloc_bytes > c.peak_alloc_bytes) c.peak_alloc_bytes = c.current_alloc_bytes;
        *out_ptr = (void*)gaddr;
    }
    return metalSuccess;
}

metalError_t metal_free(void* ptr) {
    if (!ptr) return metalSuccess;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    if (!c.initialized) return metalSuccess;
    uint64_t gaddr = (uint64_t)ptr;
    auto it = c.gpu_allocs.find(gaddr);
    if (it == c.gpu_allocs.end()) {
        // Check if someone freed a cpu ptr? Ignore safely? Better warn.
        fprintf(stderr, "[METAL WARN] metal_free: unknown pointer %p\n", ptr);
        return metalSuccess;
    }
    BufEntry e = it->second;
    c.gpu_allocs.erase(it);
    c.cpu_allocs.erase(e.cpu_addr);
    if (c.current_alloc_bytes >= e.size) c.current_alloc_bytes -= e.size;
    if (c.active_cb || c.has_inflight_work) {
        c.pending_free.push_back(e.buf);
    } else {
        @autoreleasepool {
            [c.rset removeAllocation:e.buf];
            c.rset_dirty = true;
        }
    }
    return metalSuccess;
}

metalError_t metal_malloc_host(void** out_ptr, size_t size) {
    if (!out_ptr) return -1;
    size_t alloc_sz = size ? size : 16;
    void* p = nullptr;
    if (posix_memalign(&p, 4096, alloc_sz) != 0) {
        *out_ptr = nullptr;
        return -1;
    }
    *out_ptr = p;
    return metalSuccess;
}

metalError_t metal_free_host(void* ptr) {
    free(ptr);
    return metalSuccess;
}

metalError_t metal_memcpy(void* dst, const void* src, size_t bytes, enum MetalMemcpyKind kind) {
    (void)kind;
    if (bytes == 0) return metalSuccess;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    // Sync before touching shared buffers from CPU
    metalError_t serr = sync_locked(c);
    if (serr != metalSuccess) return serr;
    void* real_dst = resolve_ptr_locked(c, dst);
    const void* real_src = resolve_ptr_locked(c, src);
    memcpy(real_dst, real_src, bytes);
    return metalSuccess;
}

metalError_t metal_memcpy_async(void* dst, const void* src, size_t bytes, enum MetalMemcpyKind kind) {
    return metal_memcpy(dst, src, bytes, kind);
}

metalError_t metal_memset(void* dst, int value, size_t bytes) {
    if (bytes == 0) return metalSuccess;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    metalError_t serr = sync_locked(c);
    if (serr != metalSuccess) return serr;
    void* real_dst = resolve_ptr_locked(c, dst);
    memset(real_dst, value, bytes);
    return metalSuccess;
}

metalError_t metal_memset_async(void* dst, int value, size_t bytes) {
    return metal_memset(dst, value, bytes);
}

metalError_t metal_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    size_t total = (size_t)[c.device recommendedMaxWorkingSetSize];
    size_t used = c.current_alloc_bytes;
    if (total_bytes) *total_bytes = total;
    if (free_bytes) *free_bytes = (total > used) ? (total - used) : 0;
    return metalSuccess;
}

void* metal_gpu_to_cpu(const void* gpu_ptr) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    return resolve_ptr_locked(c, gpu_ptr);
}

uint64_t metal_cpu_to_gpu_addr(const void* cpu_ptr) {
    if (!cpu_ptr) return 0;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    uint64_t addr = (uint64_t)cpu_ptr;
    auto it = c.cpu_allocs.upper_bound(addr);
    if (it != c.cpu_allocs.begin()) {
        --it;
        const BufEntry& e = it->second;
        if (addr >= e.cpu_addr && addr < e.cpu_addr + e.size) {
            return e.gpu_addr + (addr - e.cpu_addr);
        }
    }
    return 0;
}

metalError_t metal_set_shader_dir(const char* dir) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    c.shader_dir = dir ? dir : "";
    return metalSuccess;
}

metalError_t metal_preload_library(const char* lib_name) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    return load_lib_locked(c, lib_name) ? metalSuccess : -3;
}

metalError_t metal_dispatch(
    const char* lib_name,
    const char* kernel_name,
    uint32_t grid_x,
    uint32_t block_x,
    const void* args_ptr,
    size_t args_size,
    uint32_t dynamic_smem_bytes)
{
    if (grid_x == 0 || block_x == 0) return metalSuccess;
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    if (args_size > 4096) {
        c.last_error = "Kernel args exceed 4096 bytes for setBytes";
        return -4;
    }
    if (dynamic_smem_bytes > 32768) {
        c.last_error = "Dynamic threadgroup memory exceeds 32768 bytes";
        return -5;
    }

    id<MTLComputePipelineState> pso = load_pso_locked(c, lib_name, kernel_name);
    if (!pso) return -3;
    if (block_x > (uint32_t)[pso maxTotalThreadsPerThreadgroup]) {
        c.last_error = std::string("block_x exceeds maxTotalThreadsPerThreadgroup for ") + kernel_name;
        return -6;
    }
    size_t static_tg = [pso staticThreadgroupMemoryLength];
    if (static_tg + dynamic_smem_bytes > 32768) {
        c.last_error = std::string("Total threadgroup memory exceeds 32KB for ") + kernel_name +
                       " (static=" + std::to_string(static_tg) + " dyn=" + std::to_string(dynamic_smem_bytes) + ")";
        return -7;
    }

    @autoreleasepool {
        commit_rset_if_dirty_locked(c);
        if (!c.active_cb) {
            c.active_cb = [c.queue commandBuffer];
            c.active_enc = [c.active_cb computeCommandEncoder];
            c.active_pso = nil;
        } else if (!c.active_enc) {
            c.active_enc = [c.active_cb computeCommandEncoder];
            c.active_pso = nil;
        }
        if (c.active_pso != pso) {
            [c.active_enc setComputePipelineState:pso];
            c.active_pso = pso;
        }
        if (args_ptr && args_size > 0) {
            [c.active_enc setBytes:args_ptr length:args_size atIndex:0];
        }
        if (dynamic_smem_bytes > 0) {
            [c.active_enc setThreadgroupMemoryLength:dynamic_smem_bytes atIndex:0];
        }
        [c.active_enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(block_x, 1, 1)];
        c.has_inflight_work = true;
        c.total_dispatches++;
    }
    return metalSuccess;
}

metalError_t metal_sync(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    return sync_locked(c);
}

metalError_t metal_begin_batch(void) { return metalSuccess; }
metalError_t metal_end_batch(void) { return metal_sync(); }

metalError_t metal_begin_concurrent(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    @autoreleasepool {
        commit_rset_if_dirty_locked(c);
        if (c.active_enc) {
            [c.active_enc endEncoding];
            c.active_enc = nil;
            c.active_pso = nil;
        }
        if (!c.active_cb) {
            c.active_cb = [c.queue commandBuffer];
        }
        c.active_enc = [c.active_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        c.active_pso = nil;
    }
    return metalSuccess;
}

metalError_t metal_end_concurrent(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    if (!c.initialized) return metalSuccess;
    @autoreleasepool {
        if (c.active_enc) {
            [c.active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [c.active_enc endEncoding];
            c.active_enc = nil;
            c.active_pso = nil;
        }
    }
    // Residency-set gpuAddress pointers bypass Metal's automatic hazard tracker;
    // drain the concurrent CB before starting dependent work (~0.05 ms).
    return sync_locked(c);
}

metalError_t metal_event_create(MetalEvent* ev) {
    if (ev) ev->timestamp_ms = 0.0;
    return metalSuccess;
}

metalError_t metal_event_destroy(MetalEvent* ev) {
    (void)ev;
    return metalSuccess;
}

metalError_t metal_event_record(MetalEvent* ev) {
    metalError_t err = metal_sync();
    if (ev) ev->timestamp_ms = now_ms();
    return err;
}

metalError_t metal_event_sync(MetalEvent* ev) {
    (void)ev;
    return metal_sync();
}

metalError_t metal_event_elapsed_ms(float* out_ms, const MetalEvent* start, const MetalEvent* end) {
    if (out_ms && start && end) {
        *out_ms = (float)(end->timestamp_ms - start->timestamp_ms);
    }
    return metalSuccess;
}

int metal_kernel_max_threads(const char* lib_name, const char* kernel_name) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    id<MTLComputePipelineState> pso = load_pso_locked(c, lib_name, kernel_name);
    return pso ? (int)[pso maxTotalThreadsPerThreadgroup] : -1;
}

size_t metal_kernel_static_tg_mem(const char* lib_name, const char* kernel_name) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    init_locked(c);
    id<MTLComputePipelineState> pso = load_pso_locked(c, lib_name, kernel_name);
    return pso ? (size_t)[pso staticThreadgroupMemoryLength] : 0;
}

void metal_reset_error(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    c.last_error.clear();
}

void metal_stats_print(void) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(c.mutex);
    fprintf(stderr, "[METAL STATS] dispatches=%llu syncs=%llu peak_alloc=%.1fMB cur_alloc=%.1fMB allocs=%zu\n",
            (unsigned long long)c.total_dispatches,
            (unsigned long long)c.total_syncs,
            c.peak_alloc_bytes / (1024.0 * 1024.0),
            c.current_alloc_bytes / (1024.0 * 1024.0),
            c.gpu_allocs.size());
}

} // extern "C"
