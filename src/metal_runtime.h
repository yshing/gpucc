#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int metalError_t;
static const metalError_t metalSuccess = 0;

enum MetalMemcpyKind {
    metalMemcpyHostToHost = 0,
    metalMemcpyHostToDevice = 1,
    metalMemcpyDeviceToHost = 2,
    metalMemcpyDeviceToDevice = 3,
    metalMemcpyDefault = 4
};

struct MetalDevInfo {
    int    sm_count;     // GPU core count (40 on M4 Max)
    int    cc_major;     // Metal major version (3)
    int    cc_minor;     // Metal minor version (2)
    size_t vram_bytes;   // recommendedMaxWorkingSetSize
    int    simd_width;   // 32 on Apple GPUs
    size_t max_tg_mem;   // 32768 on Apple GPUs
};

struct MetalEvent {
    double timestamp_ms;
};

const char* metalGetErrorString(metalError_t err);
metalError_t metalInit(void);
MetalDevInfo metal_dev_info_get(void);

// Memory management (returns 64-bit Metal gpuAddress in *out_ptr!)
metalError_t metal_malloc(void** out_ptr, size_t size);
metalError_t metal_free(void* ptr);
metalError_t metal_malloc_host(void** out_ptr, size_t size);
metalError_t metal_free_host(void* ptr);
metalError_t metal_memcpy(void* dst, const void* src, size_t bytes, enum MetalMemcpyKind kind);
metalError_t metal_memcpy_async(void* dst, const void* src, size_t bytes, enum MetalMemcpyKind kind);
metalError_t metal_memset(void* dst, int value, size_t bytes);
metalError_t metal_memset_async(void* dst, int value, size_t bytes);
metalError_t metal_mem_get_info(size_t* free_bytes, size_t* total_bytes);

// Pointer translation for host-side debugging or fast zero-copy access
void* metal_gpu_to_cpu(const void* gpu_ptr);
uint64_t metal_cpu_to_gpu_addr(const void* cpu_ptr);

// Shader loading & kernel dispatch
metalError_t metal_set_shader_dir(const char* dir);
metalError_t metal_preload_library(const char* lib_name);
metalError_t metal_dispatch(
    const char* lib_name,
    const char* kernel_name,
    uint32_t grid_x,
    uint32_t block_x,
    const void* args_ptr,
    size_t args_size,
    uint32_t dynamic_smem_bytes);
metalError_t metal_sync(void);
metalError_t metal_begin_batch(void);
metalError_t metal_end_batch(void);
metalError_t metal_begin_concurrent(void);
metalError_t metal_end_concurrent(void);

// Events / timing
metalError_t metal_event_create(MetalEvent* ev);
metalError_t metal_event_destroy(MetalEvent* ev);
metalError_t metal_event_record(MetalEvent* ev);
metalError_t metal_event_sync(MetalEvent* ev);
metalError_t metal_event_elapsed_ms(float* out_ms, const MetalEvent* start, const MetalEvent* end);

// Query PSO metadata
int metal_kernel_max_threads(const char* lib_name, const char* kernel_name);
size_t metal_kernel_static_tg_mem(const char* lib_name, const char* kernel_name);

// Release all cached resources (optional, for clean teardown)
void metal_reset_error(void);
void metal_stats_print(void);

#define METAL_CHECK(call) do { \
    metalError_t _merr = (call); \
    if (_merr != metalSuccess) { \
        fprintf(stderr, "[METAL ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, metalGetErrorString(_merr), (int)_merr); \
        exit(1); \
    } \
} while (0)

#ifdef __cplusplus
}

// Convenience C++ typed wrappers
template <typename T>
inline metalError_t metal_malloc_typed(T** out_ptr, size_t size) {
    return metal_malloc(reinterpret_cast<void**>(out_ptr), size);
}

template <typename ArgsT>
inline metalError_t metal_launch(
    const char* lib_name,
    const char* kernel_name,
    uint32_t grid_x,
    uint32_t block_x,
    const ArgsT& args,
    uint32_t dynamic_smem_bytes = 0)
{
    if (grid_x == 0 || block_x == 0) return metalSuccess;
    return metal_dispatch(lib_name, kernel_name, grid_x, block_x, &args, sizeof(ArgsT), dynamic_smem_bytes);
}
#endif
