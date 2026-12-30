#include "metal_primitives.h"
#include "metal_runtime.h"
#include <vector>

static constexpr uint32_t PRIM_BLOCK = 256u;
static const char* PRIM_LIB = "metal_primitives";

struct ScanU32Args {
    const uint32_t* d_in;
    uint32_t*       d_out;
    uint32_t*       d_block_sums;
    uint32_t        n;
    uint32_t        _pad;
};

struct ScanU64Args {
    const uint64_t* d_in;
    uint64_t*       d_out;
    uint64_t*       d_block_sums;
    uint32_t        n;
    uint32_t        _pad;
};

struct ReduceU32Args {
    const uint32_t* d_in;
    uint32_t*       d_out;
    uint32_t        n;
    uint32_t        _pad;
};

struct ReduceU64Args {
    const uint64_t* d_in;
    uint64_t*       d_out;
    uint32_t        n;
    uint32_t        _pad;
};

struct RadixU32Args {
    const uint32_t* d_keys_in;
    uint32_t*       d_keys_out;
    const uint32_t* d_vals_in;
    uint32_t*       d_vals_out;
    uint32_t*       d_hist;
    uint32_t        n;
    uint32_t        num_blocks;
    uint32_t        shift;
    uint32_t        descending;
    uint32_t        has_vals;
    uint32_t        _pad;
};

struct RadixU64Args {
    const uint64_t* d_keys_in;
    uint64_t*       d_keys_out;
    const uint32_t* d_vals_in;
    uint32_t*       d_vals_out;
    uint32_t*       d_hist;
    uint32_t        n;
    uint32_t        num_blocks;
    uint32_t        shift;
    uint32_t        descending;
    uint32_t        has_vals;
    uint32_t        _pad;
};

void metal_exclusive_sum_u32(const uint32_t* d_in, uint32_t* d_out, uint32_t n) {
    if (n == 0) return;
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    if (num_blocks == 1u) {
        ScanU32Args a{d_in, d_out, nullptr, n, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u32_blocks", 1u, PRIM_BLOCK, a));
        return;
    }
    uint32_t* d_sums = nullptr;
    uint32_t* d_offs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_sums, (size_t)num_blocks * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_offs, (size_t)num_blocks * sizeof(uint32_t)));
    ScanU32Args a{d_in, d_out, d_sums, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u32_blocks", num_blocks, PRIM_BLOCK, a));
    metal_exclusive_sum_u32(d_sums, d_offs, num_blocks);
    ScanU32Args a2{d_in, d_out, d_offs, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u32_add", num_blocks, PRIM_BLOCK, a2));
    METAL_CHECK(metal_free(d_sums));
    METAL_CHECK(metal_free(d_offs));
}

void metal_exclusive_sum_u64(const uint64_t* d_in, uint64_t* d_out, uint32_t n) {
    if (n == 0) return;
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    if (num_blocks == 1u) {
        ScanU64Args a{d_in, d_out, nullptr, n, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u64_blocks", 1u, PRIM_BLOCK, a));
        return;
    }
    uint64_t* d_sums = nullptr;
    uint64_t* d_offs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_sums, (size_t)num_blocks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_offs, (size_t)num_blocks * sizeof(uint64_t)));
    ScanU64Args a{d_in, d_out, d_sums, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u64_blocks", num_blocks, PRIM_BLOCK, a));
    metal_exclusive_sum_u64(d_sums, d_offs, num_blocks);
    ScanU64Args a2{d_in, d_out, d_offs, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_u64_add", num_blocks, PRIM_BLOCK, a2));
    METAL_CHECK(metal_free(d_sums));
    METAL_CHECK(metal_free(d_offs));
}

void metal_exclusive_scan_dfa(const uint64_t* d_in, uint64_t* d_out, uint32_t n) {
    if (n == 0) return;
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    if (num_blocks == 1u) {
        ScanU64Args a{d_in, d_out, nullptr, n, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_dfa_blocks", 1u, PRIM_BLOCK, a));
        return;
    }
    uint64_t* d_sums = nullptr;
    uint64_t* d_offs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_sums, (size_t)num_blocks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_offs, (size_t)num_blocks * sizeof(uint64_t)));
    ScanU64Args a{d_in, d_out, d_sums, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_dfa_blocks", num_blocks, PRIM_BLOCK, a));
    metal_exclusive_scan_dfa(d_sums, d_offs, num_blocks);
    ScanU64Args a2{d_in, d_out, d_offs, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_scan_dfa_add", num_blocks, PRIM_BLOCK, a2));
    METAL_CHECK(metal_free(d_sums));
    METAL_CHECK(metal_free(d_offs));
}

void metal_reduce_sum_u32(const uint32_t* d_in, uint32_t* d_out, uint32_t n) {
    METAL_CHECK(metal_memset(d_out, 0, sizeof(uint32_t)));
    if (n == 0) return;
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    if (num_blocks > 1024u) num_blocks = 1024u;
    ReduceU32Args a{d_in, d_out, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_reduce_sum_u32", num_blocks, PRIM_BLOCK, a));
}

void metal_reduce_sum_u64(const uint64_t* d_in, uint64_t* d_out, uint32_t n) {
    if (n == 0) {
        METAL_CHECK(metal_memset(d_out, 0, sizeof(uint64_t)));
        return;
    }
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    if (num_blocks > 1024u) num_blocks = 1024u;
    uint64_t* d_part = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_part, (size_t)num_blocks * sizeof(uint64_t)));
    ReduceU64Args a{d_in, d_part, n, 0u};
    METAL_CHECK(metal_launch(PRIM_LIB, "k_reduce_sum_u64_blocks", num_blocks, PRIM_BLOCK, a));
    if (num_blocks == 1u) {
        METAL_CHECK(metal_memcpy(d_out, d_part, sizeof(uint64_t), metalMemcpyDeviceToDevice));
    } else {
        std::vector<uint64_t> h(num_blocks);
        METAL_CHECK(metal_memcpy(h.data(), d_part, (size_t)num_blocks * sizeof(uint64_t), metalMemcpyDeviceToHost));
        uint64_t tot = 0;
        for (uint64_t v : h) tot += v;
        METAL_CHECK(metal_memcpy(d_out, &tot, sizeof(uint64_t), metalMemcpyHostToDevice));
    }
    METAL_CHECK(metal_free(d_part));
}

void metal_radix_sort_pairs_u32(
    const uint32_t* d_keys_in, uint32_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    uint32_t n, bool descending, int begin_bit, int end_bit)
{
    if (n == 0) return;
    bool has_vals = (d_vals_in != nullptr && d_vals_out != nullptr);
    int b0 = begin_bit & ~3;
    int b1 = (end_bit + 3) & ~3;
    if (b1 <= b0) b1 = b0 + 4;
    if (b1 > 32) b1 = 32;
    uint32_t num_passes = (uint32_t)((b1 - b0) / 4);
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    uint32_t hist_n = 16u * num_blocks;

    uint32_t* d_k_tmp = nullptr;
    uint32_t* d_v_tmp = nullptr;
    uint32_t* d_hist = nullptr;
    uint32_t* d_offs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_k_tmp, (size_t)n * sizeof(uint32_t)));
    if (has_vals) METAL_CHECK(metal_malloc_typed(&d_v_tmp, (size_t)n * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_hist, (size_t)hist_n * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_offs, (size_t)hist_n * sizeof(uint32_t)));

    // Ping-pong so final result lands in d_keys_out / d_vals_out
    uint32_t* k_dst = (num_passes & 1u) ? d_keys_out : d_k_tmp;
    uint32_t* v_dst = has_vals ? ((num_passes & 1u) ? d_vals_out : d_v_tmp) : nullptr;
    const uint32_t* k_src = d_keys_in;
    const uint32_t* v_src = d_vals_in;

    for (uint32_t p = 0; p < num_passes; p++) {
        uint32_t shift = (uint32_t)(b0 + (int)(p * 4u));
        RadixU32Args a{k_src, k_dst, v_src, v_dst, d_hist, n, num_blocks, shift, descending ? 1u : 0u, has_vals ? 1u : 0u, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_radix_hist_u32", num_blocks, PRIM_BLOCK, a));
        metal_exclusive_sum_u32(d_hist, d_offs, hist_n);
        RadixU32Args a2{k_src, k_dst, v_src, v_dst, d_offs, n, num_blocks, shift, descending ? 1u : 0u, has_vals ? 1u : 0u, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_radix_scatter_u32", num_blocks, PRIM_BLOCK, a2));

        k_src = k_dst;
        v_src = v_dst;
        k_dst = (k_dst == d_keys_out) ? d_k_tmp : d_keys_out;
        if (has_vals) v_dst = (v_dst == d_vals_out) ? d_v_tmp : d_vals_out;
    }

    METAL_CHECK(metal_free(d_k_tmp));
    if (d_v_tmp) METAL_CHECK(metal_free(d_v_tmp));
    METAL_CHECK(metal_free(d_hist));
    METAL_CHECK(metal_free(d_offs));
}

void metal_radix_sort_keys_u32(
    const uint32_t* d_keys_in, uint32_t* d_keys_out, uint32_t n,
    int begin_bit, int end_bit)
{
    metal_radix_sort_pairs_u32(d_keys_in, d_keys_out, nullptr, nullptr, n, false, begin_bit, end_bit);
}

void metal_radix_sort_pairs_u64(
    const uint64_t* d_keys_in, uint64_t* d_keys_out,
    const uint32_t* d_vals_in, uint32_t* d_vals_out,
    uint32_t n, bool descending, int begin_bit, int end_bit)
{
    if (n == 0) return;
    bool has_vals = (d_vals_in != nullptr && d_vals_out != nullptr);
    int b0 = begin_bit & ~3;
    int b1 = (end_bit + 3) & ~3;
    if (b1 <= b0) b1 = b0 + 4;
    if (b1 > 64) b1 = 64;
    uint32_t num_passes = (uint32_t)((b1 - b0) / 4);
    uint32_t num_blocks = (n + PRIM_BLOCK - 1u) / PRIM_BLOCK;
    uint32_t hist_n = 16u * num_blocks;

    uint64_t* d_k_tmp = nullptr;
    uint32_t* d_v_tmp = nullptr;
    uint32_t* d_hist = nullptr;
    uint32_t* d_offs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_k_tmp, (size_t)n * sizeof(uint64_t)));
    if (has_vals) METAL_CHECK(metal_malloc_typed(&d_v_tmp, (size_t)n * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_hist, (size_t)hist_n * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_offs, (size_t)hist_n * sizeof(uint32_t)));

    uint64_t* k_dst = (num_passes & 1u) ? d_keys_out : d_k_tmp;
    uint32_t* v_dst = has_vals ? ((num_passes & 1u) ? d_vals_out : d_v_tmp) : nullptr;
    const uint64_t* k_src = d_keys_in;
    const uint32_t* v_src = d_vals_in;

    for (uint32_t p = 0; p < num_passes; p++) {
        uint32_t shift = (uint32_t)(b0 + (int)(p * 4u));
        RadixU64Args a{k_src, k_dst, v_src, v_dst, d_hist, n, num_blocks, shift, descending ? 1u : 0u, has_vals ? 1u : 0u, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_radix_hist_u64", num_blocks, PRIM_BLOCK, a));
        metal_exclusive_sum_u32(d_hist, d_offs, hist_n);
        RadixU64Args a2{k_src, k_dst, v_src, v_dst, d_offs, n, num_blocks, shift, descending ? 1u : 0u, has_vals ? 1u : 0u, 0u};
        METAL_CHECK(metal_launch(PRIM_LIB, "k_radix_scatter_u64", num_blocks, PRIM_BLOCK, a2));

        k_src = k_dst;
        v_src = v_dst;
        k_dst = (k_dst == d_keys_out) ? d_k_tmp : d_keys_out;
        if (has_vals) v_dst = (v_dst == d_vals_out) ? d_v_tmp : d_vals_out;
    }

    METAL_CHECK(metal_free(d_k_tmp));
    if (d_v_tmp) METAL_CHECK(metal_free(d_v_tmp));
    METAL_CHECK(metal_free(d_hist));
    METAL_CHECK(metal_free(d_offs));
}

void metal_radix_sort_keys_u64(
    const uint64_t* d_keys_in, uint64_t* d_keys_out, uint32_t n,
    int begin_bit, int end_bit)
{
    metal_radix_sort_pairs_u64(d_keys_in, d_keys_out, nullptr, nullptr, n, false, begin_bit, end_bit);
}
