#include "gpu_arm64_lower.metal.h"
#include "gpu_par_split.metal.h"
#include "gpu_macho.metal.h"

// ============================================================
// Arch D ARM64 Darwin Metal Compute Kernels (Native Apple Silicon!)
//   D0: k_decl_pass + k_compact_func_jobs_d
//   D1: k_arch_d_arm64_parse_to_ir (FuncCompilerT<X64IrRec, true>)
//   D2: k_arch_d_opt_regalloc (shared peephole + regalloc)
//   D3: k_arch_d_lower_arm64 (32-lane SIMDgroup-cooperative parallel AArch64 lowering)
//   D4: k_macho_layout_tus, k_macho_emit_tus, k_macho_emit_funcs
// ============================================================

using FuncCompilerIrArm64 = FuncCompilerT<X64IrRec, true>;

struct DeclPassArgs {
    device const TokenStreamSoA* d_ts;
    device TuDesc*        d_tus;
    device TuEnv*         d_envs;
    device FuncJob*       d_raw_jobs;
    device uint32_t*      d_tu_func_counts;
    device DeclScratch*   d_decl_scratches;
    uint32_t              num_tus;
    uint32_t              max_jobs_per_tu;
};

kernel void k_decl_pass(
    constant DeclPassArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u || bid >= a.num_tus) return;
    uint32_t tu = bid;
    device FuncJob* my_jobs = a.d_raw_jobs + (size_t)tu * a.max_jobs_per_tu;
    uint32_t n_jobs = 0u;
    run_tu_decl_pass_dev(*a.d_ts, a.d_tus[tu], a.d_envs[tu], my_jobs, a.max_jobs_per_tu, n_jobs, &a.d_decl_scratches[tu]);
    a.d_tus[tu].func_start = tu * a.max_jobs_per_tu;
    a.d_tus[tu].func_count = n_jobs;
    a.d_tu_func_counts[tu] = n_jobs;
}

struct CompactFuncJobsArgs {
    device const FuncJob*  d_raw_jobs;
    device const uint32_t* d_tu_counts;
    device const uint32_t* d_tu_offsets;
    device TuDesc*         d_tus;
    device FuncJob*        d_flat_jobs;
    device uint32_t*       d_sort_keys;
    device uint32_t*       d_sort_vals;
    uint32_t               num_tus;
    uint32_t               max_jobs_per_tu;
};

kernel void k_compact_func_jobs_d(
    constant CompactFuncJobsArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    uint32_t tu = bid;
    if (tu >= a.num_tus) return;
    uint32_t cnt = a.d_tu_counts[tu];
    uint32_t dst_base = a.d_tu_offsets[tu];
    if (tid == 0u) a.d_tus[tu].func_start = dst_base;
    device const FuncJob* src = a.d_raw_jobs + (size_t)tu * a.max_jobs_per_tu;
    for (uint32_t i = tid; i < cnt; i += bsz) {
        uint32_t gidx = dst_base + i;
        FuncJob fj = src[i];
        a.d_flat_jobs[gidx] = fj;
        a.d_sort_keys[gidx] = fj.tok_len;
        a.d_sort_vals[gidx] = gidx;
    }
}

struct ArchDParseToIrArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*          d_envs;
    device FuncJob*        d_jobs;
    device const uint32_t* d_sorted_job_idx;
    device uint32_t*       d_next_job;
    device FuncScratch*    d_scratches;
    device IrOp*           d_ir_arena;
    device uint32_t*       d_ir_bump;
    device IrFuncMeta*     d_meta;
    uint32_t               num_jobs;
    uint32_t               ir_arena_cap;
};

kernel void k_arch_d_arm64_parse_to_ir(
    constant ArchDParseToIrArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    device FuncScratch* my_sc = &a.d_scratches[gid];
    while (true) {
        uint32_t slot = atomicAdd(a.d_next_job, 1u);
        if (slot >= a.num_jobs) break;

        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        device FuncJob& fj = a.d_jobs[jid];

        uint32_t est_ir = fj.tok_len * 8u + 512u;
        if (est_ir > 1024u * 1024u) est_ir = 1024u * 1024u;

        uint32_t ir_off = atomicAdd(a.d_ir_bump, est_ir);
        if (ir_off + est_ir > a.ir_arena_cap) {
            fj.error_code = -99;
            a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, {0u, 0u, 0u}, 0};
            continue;
        }

        FuncCompilerIrArm64 fc;
        fc.cur = make_cursor(a.d_ts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        my_sc->dscr.param_sp = 0u;
        fc.func_sym_id = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.par_desc = nullptr;
        fc.par_chunk_res = nullptr;

        fc.compile_function();

        IrFuncMeta fm;
        fm.ir_off = ir_off;
        fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
        fm.used_callee_mask = 0u;
        fm.pad[0] = fm.pad[1] = fm.pad[2] = 0u;
        fm.callee_save_base = 0;
        a.d_meta[jid] = fm;
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
    }
}

struct ArchDParseSkelArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    device FuncScratch*          d_scratches;
    device IrOp*                 d_ir_arena;
    device uint32_t*             d_ir_bump;
    device IrFuncMeta*           d_meta;
    device ParFuncDesc*          d_par_funcs;
    uint32_t                     n_par_funcs;
    uint32_t                     ir_arena_cap;
};

kernel void k_arch_d_arm64_parse_skeletons(
    constant ArchDParseSkelArgs& a [[buffer(0)]],
    uint pfid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u || pfid >= a.n_par_funcs) return;
    device ParFuncDesc& pd = a.d_par_funcs[pfid];
    uint32_t jid = pd.jid;
    device FuncJob& fj = a.d_jobs[jid];
    device FuncScratch* my_sc = &a.d_scratches[pfid];

    uint32_t est_ir = fj.tok_len * 8u + 1024u;
    if (est_ir > 1024u * 1024u) est_ir = 1024u * 1024u;
    uint32_t ir_off = atomicAdd(a.d_ir_bump, est_ir);
    if (ir_off + est_ir > a.ir_arena_cap) {
        fj.error_code = -99;
        pd.skel_ok = 0u;
        return;
    }

    FuncCompilerIrArm64 fc;
    fc.cur = make_cursor(a.d_ts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
    fc.env = &a.d_envs[fj.tu_id];
    fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
    fc.sc = my_sc;
    my_sc->dscr.param_sp = 0u;
    fc.func_sym_id = fj.sym_id;
    fc.func_type_id = fj.type_id;
    fc.par_desc = &pd;
    fc.par_chunk_res = nullptr;

    fc.compile_function();

    if (pd.skel_ok) {
        pd.skel_ir_off = ir_off;
    } else {
        IrFuncMeta fm;
        fm.ir_off = ir_off;
        fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
        fm.used_callee_mask = 0u;
        fm.pad[0] = fm.pad[1] = fm.pad[2] = 0u;
        fm.callee_save_base = 0;
        a.d_meta[jid] = fm;
    }
    fj.error_code = fc.a.overflow ? -98 : fc.err_code;
}

struct ArchDParseChunksRestArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    device const uint32_t*       d_sorted_job_idx;
    device const uint32_t*       d_job_par_id;
    device uint32_t*             d_next_chunk;
    device uint32_t*             d_next_job;
    device FuncScratch*          d_scratches;
    device IrOp*                 d_ir_arena;
    device uint32_t*             d_ir_bump;
    device IrFuncMeta*           d_meta;
    device const ParFuncDesc*    d_par_funcs;
    device ParChunkResult*       d_par_chunks;
    uint32_t                     n_par_chunks;
    uint32_t                     num_jobs;
    uint32_t                     ir_arena_cap;
    uint32_t                     _pad;
};

kernel void k_arch_d_arm64_parse_chunks_and_rest(
    constant ArchDParseChunksRestArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) return;
    device FuncScratch* my_sc = &a.d_scratches[wid];

    while (true) {
        uint32_t cid = atomicAdd(a.d_next_chunk, 1u);
        if (cid >= a.n_par_chunks) break;

        device ParChunkResult& cr = a.d_par_chunks[cid];
        device const ParFuncDesc& pd = a.d_par_funcs[cr.par_fid];
        if (!pd.skel_ok) {
            cr.abort_flag = 1u;
            continue;
        }
        uint32_t jid = pd.jid;
        device const FuncJob& fj = a.d_jobs[jid];
        uint32_t tok_cnt = (cr.tok_end > cr.tok_start) ? (cr.tok_end - cr.tok_start) : 0u;
        uint32_t est_ir = tok_cnt * 10u + 1024u;
        if (est_ir > 512u * 1024u) est_ir = 512u * 1024u;
        uint32_t ir_off = atomicAdd(a.d_ir_bump, est_ir);
        if (ir_off + est_ir > a.ir_arena_cap) {
            cr.abort_flag = 1u;
            cr.err_code = -99;
            continue;
        }
        cr.ir_off = ir_off;

        FuncCompilerIrArm64 fc;
        fc.cur = make_cursor(a.d_ts, cr.tok_start, cr.tok_end, &my_sc->dscr);
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        my_sc->dscr.param_sp = 0u;
        fc.func_sym_id = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.compile_par_chunk(pd, cr);
    }

    while (true) {
        uint32_t slot = atomicAdd(a.d_next_job, 1u);
        if (slot >= a.num_jobs) break;

        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        if (a.d_job_par_id[jid] != UINT32_MAX) continue;

        device FuncJob& fj = a.d_jobs[jid];
        uint32_t est_ir = fj.tok_len * 8u + 512u;
        if (est_ir > 1024u * 1024u) est_ir = 1024u * 1024u;
        uint32_t ir_off = atomicAdd(a.d_ir_bump, est_ir);
        if (ir_off + est_ir > a.ir_arena_cap) {
            fj.error_code = -99;
            a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, {0u, 0u, 0u}, 0};
            continue;
        }

        FuncCompilerIrArm64 fc;
        fc.cur = make_cursor(a.d_ts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        my_sc->dscr.param_sp = 0u;
        fc.func_sym_id = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.par_desc = nullptr;
        fc.par_chunk_res = nullptr;

        fc.compile_function();

        IrFuncMeta fm;
        fm.ir_off = ir_off;
        fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
        fm.used_callee_mask = 0u;
        fm.pad[0] = fm.pad[1] = fm.pad[2] = 0u;
        fm.callee_save_base = 0;
        a.d_meta[jid] = fm;
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
    }
}

struct ArchDParseFallbackArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    device const uint32_t*       d_fallback_jids;
    device FuncScratch*          d_scratches;
    device IrOp*                 d_ir_arena;
    device uint32_t*             d_ir_bump;
    device IrFuncMeta*           d_meta;
    uint32_t                     n_fb;
    uint32_t                     ir_arena_cap;
};

kernel void k_arch_d_arm64_parse_fallback(
    constant ArchDParseFallbackArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u || bid >= a.n_fb) return;
    uint32_t jid = a.d_fallback_jids[bid];
    device FuncJob& fj = a.d_jobs[jid];
    device FuncScratch* my_sc = &a.d_scratches[bid];

    uint32_t est_ir = fj.tok_len * 8u + 1024u;
    if (est_ir > 1024u * 1024u) est_ir = 1024u * 1024u;
    uint32_t ir_off = atomicAdd(a.d_ir_bump, est_ir);
    if (ir_off + est_ir > a.ir_arena_cap) {
        fj.error_code = -99;
        a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, {0u, 0u, 0u}, 0};
        return;
    }

    FuncCompilerIrArm64 fc;
    fc.cur = make_cursor(a.d_ts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
    fc.env = &a.d_envs[fj.tu_id];
    fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
    fc.sc = my_sc;
    my_sc->dscr.param_sp = 0u;
    fc.func_sym_id = fj.sym_id;
    fc.func_type_id = fj.type_id;
    fc.par_desc = nullptr;
    fc.par_chunk_res = nullptr;

    fc.compile_function();

    IrFuncMeta fm;
    fm.ir_off = ir_off;
    fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
    fm.used_callee_mask = 0u;
    fm.pad[0] = fm.pad[1] = fm.pad[2] = 0u;
    fm.callee_save_base = 0;
    a.d_meta[jid] = fm;
    fj.error_code = fc.a.overflow ? -98 : fc.err_code;
}

struct ArchDOptRegallocArgs {
    device const FuncJob*  d_jobs;
    device const uint32_t* d_sorted_job_idx;
    device const TuEnv*    d_envs;
    device uint32_t*       d_next_job;
    device IrOp*           d_ir_arena;
    device IrFuncMeta*     d_meta;
    uint32_t               num_jobs;
    uint32_t               pad;
};

kernel void k_arch_d_opt_regalloc(
    constant ArchDOptRegallocArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup OptWarpSmem s_warps[4];
    uint32_t warp_id = tid >> 5;
    uint32_t lane    = tid & 31u;
    threadgroup OptWarpSmem& ws = s_warps[warp_id];
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(a.d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= a.num_jobs) break;
        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        opt_regalloc_warp(jid, lane, ws, a.d_jobs, a.d_envs, a.d_ir_arena, a.d_meta);
    }
}

struct ArchDLowerArm64Args {
    device FuncJob*          d_jobs;
    device const uint32_t*   d_sorted_job_idx;
    device const TuEnv*      d_envs;
    device uint32_t*         d_next_job;
    device const IrOp*       d_ir_arena;
    device const IrFuncMeta* d_meta;
    device uint32_t*         d_ir_to_byte;
    device uint8_t*          d_code_arena;
    device uint32_t*         d_code_bump;
    device RelocRec*         d_reloc_arena;
    device uint32_t*         d_reloc_bump;
    uint32_t                 num_jobs;
    uint32_t                 code_arena_cap;
    uint32_t                 reloc_arena_cap;
    uint32_t                 pad;
};

kernel void k_arch_d_lower_arm64(
    constant ArchDLowerArm64Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint32_t lane = tid & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(a.d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= a.num_jobs) break;
        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        lower_arm64_warp(jid, lane, a.d_jobs, a.d_envs, a.d_ir_arena, a.d_meta, a.d_ir_to_byte,
                         a.d_code_arena, a.d_code_bump, a.code_arena_cap,
                         a.d_reloc_arena, a.d_reloc_bump, a.reloc_arena_cap);
    }
}
