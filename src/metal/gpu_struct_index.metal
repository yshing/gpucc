#include <metal_stdlib>
#include "common_types.metal.h"
using namespace metal;

constant constexpr uint32_t IDX_THREADS = 256u;
constant constexpr uint32_t IDX_EPT     = 16u;
constant constexpr uint32_t IDX_TILE    = IDX_THREADS * IDX_EPT; // 4096 tokens/block
constant constexpr uint32_t IDX_WARPS   = IDX_THREADS / 32u;

inline int32_t idx_tg_reduce_sum_i32(int32_t v, uint32_t tid, threadgroup int32_t* s_warp) {
    int32_t ws = simd_sum(v);
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid >> 5) == 0u) {
        int32_t x = (tid < IDX_WARPS) ? s_warp[tid] : 0;
        int32_t tot = simd_sum(x);
        if (tid == 0u) s_warp[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_warp[0];
}

inline uint32_t idx_tg_reduce_sum_u32(uint32_t v, uint32_t tid, threadgroup uint32_t* s_warp) {
    uint32_t ws = simd_sum(v);
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid >> 5) == 0u) {
        uint32_t x = (tid < IDX_WARPS) ? s_warp[tid] : 0u;
        uint32_t tot = simd_sum(x);
        if (tid == 0u) s_warp[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_warp[0];
}

inline int32_t idx_tg_excl_sum_i32(int32_t v, uint32_t tid, threadgroup int32_t* s_warp) {
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    int32_t ws = simd_prefix_exclusive_sum(v);
    int32_t wtot = simd_sum(v);
    if (lane == 31u) s_warp[wid] = wtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        int32_t x = (lane < IDX_WARPS) ? s_warp[lane] : 0;
        int32_t xp = simd_prefix_exclusive_sum(x);
        if (lane < IDX_WARPS) s_warp[lane] = xp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_warp[wid] + ws;
}

inline uint32_t idx_tg_excl_sum_u32(uint32_t v, uint32_t tid, threadgroup uint32_t* s_warp) {
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    uint32_t ws = simd_prefix_exclusive_sum(v);
    uint32_t wtot = simd_sum(v);
    if (lane == 31u) s_warp[wid] = wtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint32_t x = (lane < IDX_WARPS) ? s_warp[lane] : 0u;
        uint32_t xp = simd_prefix_exclusive_sum(x);
        if (lane < IDX_WARPS) s_warp[lane] = xp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_warp[wid] + ws;
}

struct IdxBlockReduceArgs {
    device const uint8_t*  d_kind;
    device int32_t*        d_blk_delta;
    device uint32_t*       d_blk_bcnt;
    device uint32_t*       d_eof_idx;
    device uint32_t*       d_num_eofs;
    uint32_t               total_tokens;
    uint32_t               eof_cap;
};

kernel void k_idx_block_reduce(
    constant IdxBlockReduceArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup int32_t  s_wi[IDX_WARPS];
    threadgroup uint32_t s_wu[IDX_WARPS];

    uint32_t base = bid * IDX_TILE + tid * IDX_EPT;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;

    if (base + IDX_EPT <= a.total_tokens) {
        uint4 v = *(device const uint4*)(a.d_kind + base);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) {
                    uint32_t pos = atomicAdd(a.d_num_eofs, 1u);
                    if (pos < a.eof_cap) a.d_eof_idx[pos] = base + (uint32_t)wi * 4u + (uint32_t)b;
                }
            }
        }
    } else if (base < a.total_tokens) {
        uint32_t lim = a.total_tokens - base;
        for (uint32_t b = 0; b < lim; b++) {
            uint8_t k = a.d_kind[base + b];
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) {
                uint32_t pos = atomicAdd(a.d_num_eofs, 1u);
                if (pos < a.eof_cap) a.d_eof_idx[pos] = base + b;
            }
        }
    }

    int32_t blk_delta = idx_tg_reduce_sum_i32(my_delta, tid, s_wi);
    uint32_t blk_bcnt = idx_tg_reduce_sum_u32(my_bcnt, tid, s_wu);
    if (tid == 0u) {
        a.d_blk_delta[bid] = blk_delta;
        a.d_blk_bcnt[bid]  = blk_bcnt;
    }
}

struct IdxFillTuArgs {
    device const uint32_t* d_eof_idx;
    device const uint8_t*  d_kind;
    device const int32_t*  d_blk_delta_pre;
    device TuDesc*         d_tus;
    device int32_t*        d_tu_base_depth;
    uint32_t               num_tus;
    uint32_t               total_tokens;
};

kernel void k_idx_fill_tu_and_base_depth(
    constant IdxFillTuArgs& a [[buffer(0)]],
    uint t [[thread_position_in_grid]])
{
    if (t >= a.num_tus) return;
    uint32_t start = (t == 0u) ? 0u : (a.d_eof_idx[t - 1u] + 1u);
    uint32_t end   = a.d_eof_idx[t];
    a.d_tus[t].tok_start = start;
    a.d_tus[t].tok_count = (end >= start) ? (end - start + 1u) : 0u;

    int32_t d = 0;
    if (start < a.total_tokens) {
        uint32_t bid = start >> 12;
        d = a.d_blk_delta_pre[bid];
        uint32_t b0 = bid << 12;
        for (uint32_t i = b0; i < start; i++) {
            uint8_t k = a.d_kind[i];
            if (k == TK_LBRACE) d++;
            else if (k == TK_RBRACE) d--;
        }
    }
    a.d_tu_base_depth[t] = d;
}

struct IdxFusedEmitArgs {
    device const uint8_t*  d_kind;
    device const uint32_t* d_eof_idx;
    device const int32_t*  d_blk_delta_pre;
    device const uint32_t* d_blk_bcnt_pre;
    device const int32_t*  d_tu_base_depth;
    device int32_t*        d_depth;
    device uint32_t*       d_match;
    device uint32_t*       d_keys_u32;
    device uint64_t*       d_keys_u64;
    device uint32_t*       d_vals_in;
    uint32_t               total_tokens;
    uint32_t               total_eofs;
    uint32_t               num_tus;
    uint32_t               use_u32_keys;
};

kernel void k_idx_fused_emit(
    constant IdxFusedEmitArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup int32_t  s_wi[IDX_WARPS];
    threadgroup uint32_t s_wu[IDX_WARPS];
    threadgroup int32_t  s_depth[IDX_TILE];
    threadgroup uint32_t s_tu0;
    threadgroup uint32_t s_has_eof;
    threadgroup int32_t  s_blk_d0;
    threadgroup uint32_t s_blk_b0;
    threadgroup int32_t  s_tu_bdepth0;

    uint32_t block_base = bid * IDX_TILE;
    if (block_base >= a.total_tokens) return;
    uint32_t block_end = block_base + IDX_TILE;
    if (block_end > a.total_tokens) block_end = a.total_tokens;
    uint32_t block_len = block_end - block_base;

    if (tid == 0u) {
        uint32_t lo = 0u, hi = a.total_eofs;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (a.d_eof_idx[mid] < block_base) lo = mid + 1u;
            else hi = mid;
        }
        s_tu0 = lo;
        s_has_eof = (lo < a.total_eofs && a.d_eof_idx[lo] < block_end) ? 1u : 0u;
        s_blk_d0 = a.d_blk_delta_pre[bid];
        s_blk_b0 = a.d_blk_bcnt_pre[bid];
        s_tu_bdepth0 = (lo < a.num_tus) ? a.d_tu_base_depth[lo] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t tbase = block_base + tid * IDX_EPT;
    uint8_t  ks[IDX_EPT];
    uint32_t tcnt = 0u;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0u;
    uint32_t my_eofs  = 0u;

    if (tbase + IDX_EPT <= a.total_tokens) {
        tcnt = IDX_EPT;
        uint4 v = *(device const uint4*)(a.d_kind + tbase);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                ks[wi * 4 + b] = k;
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) { my_eofs++; }
            }
        }
    } else if (tbase < a.total_tokens) {
        tcnt = a.total_tokens - tbase;
        for (uint32_t b = 0u; b < tcnt; b++) {
            uint8_t k = a.d_kind[tbase + b];
            ks[b] = k;
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) { my_eofs++; }
        }
    }

    int32_t  t_d_off = idx_tg_excl_sum_i32(my_delta, tid, s_wi);
    uint32_t t_b_off = idx_tg_excl_sum_u32(my_bcnt, tid, s_wu);
    uint32_t t_e_off = 0u;
    if (s_has_eof) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t_e_off = idx_tg_excl_sum_u32(my_eofs, tid, s_wu);
    }

    int32_t  raw_d  = s_blk_d0 + t_d_off;
    uint32_t bpos   = s_blk_b0 + t_b_off;
    uint32_t cur_tu = s_tu0 + t_e_off;
    int32_t  tu_bd  = s_has_eof ? ((cur_tu < a.num_tus) ? a.d_tu_base_depth[cur_tu] : 0) : s_tu_bdepth0;
    uint32_t lbase  = tid * IDX_EPT;

    for (uint32_t b = 0u; b < tcnt; b++) {
        uint8_t k = ks[b];
        int32_t norm_d = raw_d - tu_bd;
        s_depth[lbase + b] = norm_d;
        if (k == TK_LBRACE || k == TK_RBRACE) {
            int32_t kd = (k == TK_RBRACE) ? (norm_d - 1) : norm_d;
            if (kd < 0) kd = 0;
            if (a.use_u32_keys) {
                a.d_keys_u32[bpos] = ((uint32_t)cur_tu << 16) | ((uint32_t)kd & 0xFFFFu);
            } else {
                a.d_keys_u64[bpos] = ((uint64_t)cur_tu << 24) | (uint64_t)(uint32_t)kd;
            }
            a.d_vals_in[bpos] = tbase + b;
            bpos++;
            raw_d += (k == TK_LBRACE) ? 1 : -1;
        } else if (k == TK_EOF && s_has_eof) {
            cur_tu++;
            tu_bd = (cur_tu < a.num_tus) ? a.d_tu_base_depth[cur_tu] : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t n4 = block_len >> 2;
    threadgroup const int4* sd4 = (threadgroup const int4*)s_depth;
    device int4*  gd4 = (device int4*)(a.d_depth + block_base);
    device uint4* gm4 = (device uint4*)(a.d_match + block_base);
    uint4 ff4 = uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += IDX_THREADS) {
        gd4[i] = sd4[i];
        gm4[i] = ff4;
    }
    for (uint32_t i = (n4 << 2) + tid; i < block_len; i += IDX_THREADS) {
        a.d_depth[block_base + i] = s_depth[i];
        a.d_match[block_base + i] = UINT32_MAX;
    }
}

struct IdxLinkArgs {
    device const uint32_t* d_keys_u32;
    device const uint64_t* d_keys_u64;
    device const uint32_t* d_sorted_vals;
    device const uint8_t*  d_kind;
    device uint32_t*       d_match;
    uint32_t               num_braces;
    uint32_t               use_u32_keys;
};

kernel void k_link_matched_braces(
    constant IdxLinkArgs& a [[buffer(0)]],
    uint i [[thread_position_in_grid]])
{
    if (i + 1u >= a.num_braces) return;
    bool eq = a.use_u32_keys
        ? (a.d_keys_u32[i] == a.d_keys_u32[i + 1u])
        : (a.d_keys_u64[i] == a.d_keys_u64[i + 1u]);
    if (eq) {
        uint32_t pa = a.d_sorted_vals[i];
        uint32_t pb = a.d_sorted_vals[i + 1u];
        if (a.d_kind[pa] == TK_LBRACE && a.d_kind[pb] == TK_RBRACE) {
            a.d_match[pa] = pb;
            a.d_match[pb] = pa;
        }
    }
}
