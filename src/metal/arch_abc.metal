#include "gpu_func_codegen.metal.h"
#include "gpu_elf.metal.h"

// ============================================================
// Arch C Metal Compute Kernels
// ============================================================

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

kernel void k_compact_func_jobs_c(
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

struct ArchCFuncCodegenArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*          d_envs;
    device FuncJob*        d_jobs;
    device const uint32_t* d_sorted_job_idx;
    device uint32_t*       d_next_job;
    device FuncScratch*    d_scratches;
    device uint8_t*        d_code_arena;
    device uint32_t*       d_code_bump;
    device RelocRec*       d_reloc_arena;
    device uint32_t*       d_reloc_bump;
    uint32_t               num_jobs;
    uint32_t               code_arena_cap;
    uint32_t               reloc_arena_cap;
    uint32_t               pad;
};

kernel void k_arch_c_func_codegen(
    constant ArchCFuncCodegenArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    device FuncScratch* my_sc = &a.d_scratches[gid];
    while (true) {
        uint32_t slot = atomicAdd(a.d_next_job, 1u);
        if (slot >= a.num_jobs) break;

        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        device FuncJob& fj = a.d_jobs[jid];

        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4u * 1024u * 1024u) est_code = 4u * 1024u * 1024u;
        uint32_t est_rel = fj.tok_len / 2u + 256u;
        if (est_rel > 262144u) est_rel = 262144u;

        uint32_t code_off = atomicAdd(a.d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(a.d_reloc_bump, est_rel);
        if (code_off + est_code > a.code_arena_cap || rel_off + est_rel > a.reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }

        FuncCompiler fc;
        fc.cur = make_cursor(a.d_ts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
        fc.wave_ts = a.d_ts;
        fc.pch_ts  = nullptr;
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64Asm{a.d_code_arena + code_off, 0u, est_code, a.d_reloc_arena + rel_off, 0u, est_rel, false};
        fc.sc = my_sc;
        my_sc->dscr.param_sp = 0u;
        fc.func_sym_id = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.par_desc = nullptr;
        fc.par_chunk_res = nullptr;

        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = (fc.a.num_relocs <= est_rel) ? fc.a.num_relocs : est_rel;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}
