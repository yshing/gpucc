#include <metal_stdlib>
#include "common_types.metal.h"
using namespace metal;

constant constexpr uint32_t PRIM_BLOCK = 256u;
constant constexpr uint32_t PRIM_WARPS = PRIM_BLOCK / 32u;

// ============================================================
// Threadgroup helper: exclusive scan of 256 uint32_t / uint64_t
// ============================================================
inline uint32_t tg_excl_scan_u32(
    uint32_t val, uint32_t tid,
    threadgroup uint32_t* s_warp,
    thread uint32_t& out_total)
{
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    uint32_t ws = simd_prefix_exclusive_sum(val);
    uint32_t wtot = simd_sum(val);
    if (lane == 31u) s_warp[wid] = wtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint32_t x = (lane < PRIM_WARPS) ? s_warp[lane] : 0u;
        uint32_t xp = simd_prefix_exclusive_sum(x);
        uint32_t xtot = simd_sum(x);
        if (lane < PRIM_WARPS) s_warp[lane] = xp;
        if (lane == 0u) s_warp[PRIM_WARPS] = xtot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_total = s_warp[PRIM_WARPS];
    return s_warp[wid] + ws;
}

inline uint64_t tg_excl_scan_u64(
    uint64_t val, uint32_t tid,
    threadgroup uint64_t* s_vals,
    thread uint64_t& out_total)
{
    s_vals[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Hillis-Steele inclusive scan for uint64_t (MSL simd_prefix_sum may not support ulong)
    for (uint32_t offset = 1u; offset < PRIM_BLOCK; offset <<= 1) {
        uint64_t add = (tid >= offset) ? s_vals[tid - offset] : 0ull;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_vals[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out_total = s_vals[PRIM_BLOCK - 1u];
    uint64_t incl = s_vals[tid];
    return incl - val;
}

// Non-commutative left-to-right exclusive scan for 9-state DFA monoid!
// Result for thread tid = dfa_compose(in[0], dfa_compose(in[1], ... in[tid-1]))
inline uint64_t tg_excl_scan_dfa(
    uint64_t val, uint32_t tid,
    threadgroup uint64_t* s_vals,
    thread uint64_t& out_total)
{
    s_vals[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t offset = 1u; offset < PRIM_BLOCK; offset <<= 1) {
        uint64_t left = (tid >= offset) ? s_vals[tid - offset] : DFA_IDENTITY;
        uint64_t right = s_vals[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_vals[tid] = (tid >= offset) ? dfa_compose(left, right) : right;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out_total = s_vals[PRIM_BLOCK - 1u];
    return (tid == 0u) ? DFA_IDENTITY : s_vals[tid - 1u];
}

// ============================================================
// ExclusiveSum u32
// ============================================================
struct ScanU32Args {
    device const uint32_t* d_in;
    device uint32_t*       d_out;
    device uint32_t*       d_block_sums;
    uint32_t               n;
    uint32_t               _pad;
};

kernel void k_scan_u32_blocks(
    constant ScanU32Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_warp[PRIM_WARPS + 1u];
    uint32_t gid = bid * PRIM_BLOCK + tid;
    uint32_t v = (gid < a.n) ? a.d_in[gid] : 0u;
    uint32_t tot = 0u;
    uint32_t p = tg_excl_scan_u32(v, tid, s_warp, tot);
    if (gid < a.n) a.d_out[gid] = p;
    if (tid == 0u && a.d_block_sums) a.d_block_sums[bid] = tot;
}

kernel void k_scan_u32_add(
    constant ScanU32Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint32_t gid = bid * PRIM_BLOCK + tid;
    if (gid < a.n) a.d_out[gid] += a.d_block_sums[bid];
}

// ============================================================
// ExclusiveSum u64
// ============================================================
struct ScanU64Args {
    device const uint64_t* d_in;
    device uint64_t*       d_out;
    device uint64_t*       d_block_sums;
    uint32_t               n;
    uint32_t               _pad;
};

kernel void k_scan_u64_blocks(
    constant ScanU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint64_t s_vals[PRIM_BLOCK];
    uint32_t gid = bid * PRIM_BLOCK + tid;
    uint64_t v = (gid < a.n) ? a.d_in[gid] : 0ull;
    uint64_t tot = 0ull;
    uint64_t p = tg_excl_scan_u64(v, tid, s_vals, tot);
    if (gid < a.n) a.d_out[gid] = p;
    if (tid == 0u && a.d_block_sums) a.d_block_sums[bid] = tot;
}

kernel void k_scan_u64_add(
    constant ScanU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint32_t gid = bid * PRIM_BLOCK + tid;
    if (gid < a.n) a.d_out[gid] += a.d_block_sums[bid];
}

// ============================================================
// ExclusiveScan DFA monoid (non-commutative!)
// ============================================================
kernel void k_scan_dfa_blocks(
    constant ScanU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint64_t s_vals[PRIM_BLOCK];
    uint32_t gid = bid * PRIM_BLOCK + tid;
    uint64_t v = (gid < a.n) ? a.d_in[gid] : DFA_IDENTITY;
    uint64_t tot = DFA_IDENTITY;
    uint64_t p = tg_excl_scan_dfa(v, tid, s_vals, tot);
    if (gid < a.n) a.d_out[gid] = p;
    if (tid == 0u && a.d_block_sums) a.d_block_sums[bid] = tot;
}

kernel void k_scan_dfa_add(
    constant ScanU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint32_t gid = bid * PRIM_BLOCK + tid;
    if (gid < a.n) {
        a.d_out[gid] = dfa_compose(a.d_block_sums[bid], a.d_out[gid]);
    }
}

// ============================================================
// Reduce Sum u32 / u64
// ============================================================
struct ReduceU32Args {
    device const uint32_t* d_in;
    device uint32_t*       d_out;
    uint32_t               n;
    uint32_t               _pad;
};

kernel void k_reduce_sum_u32(
    constant ReduceU32Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint ngr [[threadgroups_per_grid]])
{
    threadgroup uint32_t s_warp[PRIM_WARPS];
    uint32_t sum = 0u;
    for (uint32_t i = bid * PRIM_BLOCK + tid; i < a.n; i += ngr * PRIM_BLOCK) {
        sum += a.d_in[i];
    }
    uint32_t ws = simd_sum(sum);
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint32_t bsum = 0u;
        for (uint32_t w = 0u; w < PRIM_WARPS; w++) bsum += s_warp[w];
        atomicAdd(a.d_out, bsum);
    }
}

struct ReduceU64Args {
    device const uint64_t* d_in;
    device uint64_t*       d_out;
    uint32_t               n;
    uint32_t               _pad;
};

kernel void k_reduce_sum_u64_blocks(
    constant ReduceU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint ngr [[threadgroups_per_grid]])
{
    threadgroup uint64_t s_vals[PRIM_BLOCK];
    uint64_t sum = 0ull;
    for (uint32_t i = bid * PRIM_BLOCK + tid; i < a.n; i += ngr * PRIM_BLOCK) {
        sum += a.d_in[i];
    }
    s_vals[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t s = PRIM_BLOCK >> 1; s > 0u; s >>= 1) {
        if (tid < s) s_vals[tid] += s_vals[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) a.d_out[bid] = s_vals[0];
}

// ============================================================
// Stable 4-bit (16-bucket) LSD Radix Sort (u32 / u64, keys / pairs, asc / desc)
// Layout of histogram: hist[bucket * num_blocks + bid]
// ============================================================
struct RadixU32Args {
    device const uint32_t* d_keys_in;
    device uint32_t*       d_keys_out;
    device const uint32_t* d_vals_in;
    device uint32_t*       d_vals_out;
    device uint32_t*       d_hist;
    uint32_t               n;
    uint32_t               num_blocks;
    uint32_t               shift;
    uint32_t               descending;
    uint32_t               has_vals;
    uint32_t               _pad;
};

kernel void k_radix_hist_u32(
    constant RadixU32Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_hist[16];
    if (tid < 16u) s_hist[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t gid = bid * PRIM_BLOCK + tid;
    if (gid < a.n) {
        uint32_t d = (a.d_keys_in[gid] >> a.shift) & 0xFu;
        if (a.descending) d = 15u - d;
        atomicAdd(&s_hist[d], 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        a.d_hist[tid * a.num_blocks + bid] = s_hist[tid];
    }
}

kernel void k_radix_scatter_u32(
    constant RadixU32Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_warp[PRIM_WARPS + 1u];
    uint32_t gid = bid * PRIM_BLOCK + tid;
    bool valid = (gid < a.n);
    uint32_t key = valid ? a.d_keys_in[gid] : 0u;
    uint32_t val = (valid && a.has_vals) ? a.d_vals_in[gid] : 0u;
    uint32_t d = valid ? ((key >> a.shift) & 0xFu) : 16u;
    if (valid && a.descending) d = 15u - d;

    uint32_t rank = 0u;
    for (uint32_t b = 0u; b < 16u; b++) {
        uint32_t eq = (valid && d == b) ? 1u : 0u;
        uint32_t tot = 0u;
        uint32_t p = tg_excl_scan_u32(eq, tid, s_warp, tot);
        if (eq) rank = p;
    }
    if (valid) {
        uint32_t dst = a.d_hist[d * a.num_blocks + bid] + rank;
        a.d_keys_out[dst] = key;
        if (a.has_vals) a.d_vals_out[dst] = val;
    }
}

struct RadixU64Args {
    device const uint64_t* d_keys_in;
    device uint64_t*       d_keys_out;
    device const uint32_t* d_vals_in;
    device uint32_t*       d_vals_out;
    device uint32_t*       d_hist;
    uint32_t               n;
    uint32_t               num_blocks;
    uint32_t               shift;
    uint32_t               descending;
    uint32_t               has_vals;
    uint32_t               _pad;
};

kernel void k_radix_hist_u64(
    constant RadixU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_hist[16];
    if (tid < 16u) s_hist[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t gid = bid * PRIM_BLOCK + tid;
    if (gid < a.n) {
        uint32_t d = (uint32_t)((a.d_keys_in[gid] >> a.shift) & 0xFull);
        if (a.descending) d = 15u - d;
        atomicAdd(&s_hist[d], 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        a.d_hist[tid * a.num_blocks + bid] = s_hist[tid];
    }
}

kernel void k_radix_scatter_u64(
    constant RadixU64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_warp[PRIM_WARPS + 1u];
    uint32_t gid = bid * PRIM_BLOCK + tid;
    bool valid = (gid < a.n);
    uint64_t key = valid ? a.d_keys_in[gid] : 0ull;
    uint32_t val = (valid && a.has_vals) ? a.d_vals_in[gid] : 0u;
    uint32_t d = valid ? (uint32_t)((key >> a.shift) & 0xFull) : 16u;
    if (valid && a.descending) d = 15u - d;

    uint32_t rank = 0u;
    for (uint32_t b = 0u; b < 16u; b++) {
        uint32_t eq = (valid && d == b) ? 1u : 0u;
        uint32_t tot = 0u;
        uint32_t p = tg_excl_scan_u32(eq, tid, s_warp, tot);
        if (eq) rank = p;
    }
    if (valid) {
        uint32_t dst = a.d_hist[d * a.num_blocks + bid] + rank;
        a.d_keys_out[dst] = key;
        if (a.has_vals) a.d_vals_out[dst] = val;
    }
}
