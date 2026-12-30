#include "gpu_ir.metal.h"
#include "gpu_decl_kernels.metal.h"
#include "gpu_par_split.metal.h"
#include "gpu_elf.metal.h"

// ============================================================
// Arch D Metal Compute Kernels (Clean Core IR Pipeline)
//   D0: k_decl_pass + Phase 3B parallel decl kernels + k_compact_func_jobs_d
//   D1: k_arch_d_parse_to_ir (FuncCompilerT<X64IrRec>)
//   D2: k_arch_d_opt_regalloc (peephole + branch fusion + callee-saved regalloc)
//   D3: k_arch_d_lower_x86 (32-lane SIMDgroup-cooperative parallel lowering)
//   D4: ELF64 emission kernels (from gpu_elf.metal.h)
// ============================================================

struct ClassifyInlinesArgs {
    device const TokenStreamSoA* d_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    uint32_t                     num_jobs;
    uint32_t                     pad;
};

static inline bool ci_has_sub(device const char* s, uint32_t n, constant const char* sub, uint32_t m) {
    if (m > n) return false;
    for (uint32_t i = 0u; i + m <= n; i++) {
        bool ok = true;
        for (uint32_t j = 0u; j < m; j++) { if (s[i + j] != sub[j]) { ok = false; break; } }
        if (ok) return true;
    }
    return false;
}

kernel void k_arch_d_classify_inlines(
    constant ClassifyInlinesArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.num_jobs) return;
    device FuncJob& fj = a.d_jobs[gid];
    device TuEnv& env = a.d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0u) return;

    device const uint8_t*  f_kind = a.d_ts->d_kind;
    device const uint32_t* f_off  = a.d_ts->d_off;
    device const uint32_t* f_len  = a.d_ts->d_len;
    device const uint64_t* f_val  = a.d_ts->d_val;
    device const char*     f_src  = a.d_ts->d_src;

    uint32_t body_s   = fj.body_start;
    uint32_t body_e   = fj.body_end;
    uint32_t tlen     = fj.tok_len;
    uint32_t decl_tid = fj.type_id;
    bool is_si = (env.syms[sid].linkage == LINK_STATIC);

    // 1. `is_inline_asm == 1`: small static inline containing TK_ASM needing inlining
    if (is_si && tlen <= 320u && decl_tid < env.max_types && env.types[decl_tid].members_count > 0u) {
        uint32_t ms = env.types[decl_tid].members_start;
        uint32_t np = env.types[decl_tid].members_count;
        uint64_t phash[8];
        uint32_t nph = (np <= 8u) ? np : 8u;
        bool param_has_as = false;
        for (uint32_t pi = 0u; pi < nph; pi++) {
            if (ms + pi < env.max_params) {
                phash[pi] = env.params[ms + pi].name_hash;
                uint32_t ptid = env.params[ms + pi].type_id;
                if (ptid < env.max_types) {
                    TypeRec pt = env.types[ptid];
                    if (ty_get_as(pt) != 0u || (pt.kind == TY_PTR && pt.base < env.max_types && ty_get_as(env.types[pt.base]) != 0u)) {
                        param_has_as = true;
                    }
                }
            } else phash[pi] = 0ull;
        }
        bool has_asm = false, asm_uses_param = false, must_inline = param_has_as;
        for (uint32_t ap = body_s; ap <= body_e; ap++) {
            uint8_t ak = f_kind[ap];
            if (ak == TK_BUILTIN_CONSTANT_P || ak == TK_IF) {
                must_inline = true;
            } else if (ak == TK_ASM) {
                has_asm = true;
                uint32_t q = ap + 1u;
                while (q <= body_e && f_kind[q] != TK_LPAREN && f_kind[q] != TK_SEMI) {
                    if (f_kind[q] == TK_GOTO) must_inline = true;
                    q++;
                }
                if (q <= body_e && f_kind[q] == TK_LPAREN) {
                    int pd = 1; q++; int colon_cnt = 0;
                    while (q <= body_e && pd > 0) {
                        uint8_t qk = f_kind[q];
                        if (qk == TK_LPAREN) pd++;
                        else if (qk == TK_RPAREN) pd--;
                        else if (qk == TK_COLON && pd == 1) colon_cnt++;
                        else if (qk == TK_STR && pd == 1 && !must_inline) {
                            uint32_t soff = f_off[q], slen = f_len[q];
                            device const char* sp = f_src + soff;
                            if (colon_cnt == 0) {
                                for (uint32_t k = 0u; k + 1u < slen; k++) {
                                    char c0 = sp[k], c1 = sp[k + 1u];
                                    if (c0 == '%' && (c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'n')) { must_inline = true; break; }
                                    if (c0 == '%' && c1 == '%' && k + 3u < slen &&
                                        ((sp[k + 2u] == 'g' && sp[k + 3u] == 's') || (sp[k + 2u] == 'f' && sp[k + 3u] == 's'))) {
                                        must_inline = true; break;
                                    }
                                    if (c0 == '.' && c1 == 'p' && k + 11u < slen && sp[k + 2u] == 'u' && sp[k + 3u] == 's' && sp[k + 4u] == 'h') {
                                        must_inline = true; break;
                                    }
                                }
                            } else if (colon_cnt == 1 || colon_cnt == 2) {
                                for (uint32_t k = 0u; k < slen; k++) {
                                    char c = sp[k];
                                    if (c == 'i' || c == 'n' || c == 'e' || c == 's' ||
                                        c == 'I' || c == 'J' || c == 'K' || c == 'L' ||
                                        c == 'M' || c == 'N' || c == 'O' || c == 'p' ||
                                        c == 'X' || c == 'g' || c == 'Z') {
                                        must_inline = true; break;
                                    }
                                }
                            }
                        } else if (qk == TK_IDENT && !asm_uses_param) {
                            uint64_t qh = f_val[q];
                            for (uint32_t pi = 0u; pi < nph; pi++) {
                                if (phash[pi] != 0ull && qh == phash[pi]) { asm_uses_param = true; break; }
                            }
                        }
                        q++;
                    }
                }
            }
        }
        if (has_asm && must_inline) {
            env.syms[sid].is_inline_asm = 1u;
            env.syms[sid].body_start = body_s;
            env.syms[sid].body_end   = body_e;
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 2. Trivial constant-return helper `is_inline_asm == 2`: `{ return INT/-INT/~INT/!INT/ENUMVAL/(void*)0; }`
    if (tlen >= 4u && tlen <= 16u && f_kind[body_s] == TK_LBRACE &&
        f_kind[body_s + 1u] == TK_RETURN && f_kind[body_e - 1u] == TK_SEMI) {
        uint32_t rs = body_s + 2u, re = body_e - 1u;
        while (re - rs >= 3u && re - rs <= 8u && f_kind[rs] == TK_LPAREN && f_kind[re - 1u] == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = rs; p < re - 1u; p++) {
                uint8_t tk = f_kind[p];
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { rs++; re--; } else break;
        }
        if (re - rs == 1u) {
            uint8_t k0 = f_kind[rs];
            if (k0 == TK_INT) {
                uint64_t uv = f_val[rs];
                env.syms[sid].is_inline_asm = 2u;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFull);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            if (k0 == TK_IDENT) {
                int32_t esid = tu_find_sym_ro(env, f_src, env.sym_hash, f_val[rs], f_src + f_off[rs], f_len[rs]);
                if (esid >= 0 && env.syms[esid].kind == SYM_ENUMVAL) {
                    uint64_t uv = (uint64_t)env.syms[esid].val;
                    env.syms[sid].is_inline_asm = 2u;
                    env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFull);
                    env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                }
                return;
            }
        }
        if (re - rs == 2u && f_kind[rs + 1u] == TK_INT) {
            uint8_t uo = f_kind[rs];
            uint64_t uv = f_val[rs + 1u];
            if (uo == TK_MINUS || uo == TK_TILDE || uo == TK_BANG) {
                uint64_t cv = (uo == TK_MINUS) ? (uint64_t)(-(int64_t)uv)
                            : ((uo == TK_TILDE) ? ~uv : ((uv == 0ull) ? 1ull : 0ull));
                env.syms[sid].is_inline_asm = 2u;
                env.syms[sid].body_start = (uint32_t)(cv & 0xFFFFFFFFull);
                env.syms[sid].body_end   = (uint32_t)(cv >> 32);
                return;
            }
        }
        if (re - rs == 5u && f_kind[rs] == TK_LPAREN && f_kind[rs + 1u] == TK_VOID &&
            f_kind[rs + 2u] == TK_STAR && f_kind[rs + 3u] == TK_RPAREN && f_kind[rs + 4u] == TK_INT) {
            uint64_t uv = f_val[rs + 4u];
            env.syms[sid].is_inline_asm = 2u;
            env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFull);
            env.syms[sid].body_end   = (uint32_t)(uv >> 32);
            return;
        }
    }

    // 3. `is_inline_asm == 4`: static inline with if(param) + asm/guard call
    if (is_si && tlen <= 1024u && decl_tid < env.max_types) {
        TypeRec dt = env.types[decl_tid];
        if (dt.kind != TY_FUNC || dt.is_variadic || ty_is_agg(env.types[dt.base]) ||
            dt.members_count == 0u || dt.members_count > 8u) return;
        uint32_t ms = dt.members_start, np = dt.members_count;
        uint64_t phash[8];
        for (uint32_t pi = 0u; pi < np; pi++) {
            if (ms + pi >= env.max_params || ty_is_agg(env.types[env.params[ms + pi].type_id])) return;
            phash[pi] = env.params[ms + pi].name_hash;
        }
        uint64_t self_h = env.syms[sid].name_hash;
        uint32_t if_param_mask = 0u;
        bool needs_inline4 = false;
        for (uint32_t bp = body_s; bp <= body_e; bp++) {
            uint8_t bk = f_kind[bp];
            if (bk == TK_IF && bp + 1u <= body_e && f_kind[bp + 1u] == TK_LPAREN) {
                int pd = 1; uint32_t q = bp + 2u;
                while (q <= body_e && pd > 0) {
                    uint8_t qk = f_kind[q];
                    if (qk == TK_LPAREN) pd++;
                    else if (qk == TK_RPAREN) pd--;
                    else if (qk == TK_BUILTIN_CONSTANT_P) if_param_mask = 0xFFu;
                    else if (qk == TK_IDENT) {
                        uint64_t qh = f_val[q];
                        for (uint32_t pi = 0u; pi < np; pi++) {
                            if (phash[pi] != 0ull && qh == phash[pi]) { if_param_mask |= (1u << pi); break; }
                        }
                    }
                    q++;
                }
            } else if (bk == TK_ASM) {
                needs_inline4 = true;
            } else if (bk == TK_GOTO || bk == TK_STATIC || bk == TK_SWITCH ||
                       bk == TK_WHILE || bk == TK_FOR || bk == TK_DO) {
                return;
            } else if (bk == TK_IDENT) {
                uint64_t bh = f_val[bp];
                if (bh == self_h) return;
                if (!needs_inline4 && bp + 1u <= body_e && f_kind[bp + 1u] == TK_LPAREN) {
                    uint32_t nl = f_len[bp];
                    device const char* nm = f_src + f_off[bp];
                    if (ci_has_sub(nm, nl, "assert", 6u) || ci_has_sub(nm, nl, "BUG", 3u) ||
                        ci_has_sub(nm, nl, "bad_", 4u) || ci_has_sub(nm, nl, "overflow", 8u) ||
                        ci_has_sub(nm, nl, "panic", 5u) || ci_has_sub(nm, nl, "ia32", 4u) ||
                        ci_has_sub(nm, nl, "compat", 6u) || ci_has_sub(nm, nl, "fortify", 7u) ||
                        ci_has_sub(nm, nl, "invalid", 7u) || ci_has_sub(nm, nl, "unsup", 5u) ||
                        ci_has_sub(nm, nl, "fxsr", 4u) || ci_has_sub(nm, nl, "xstate", 6u) ||
                        ci_has_sub(nm, nl, "32bit", 5u)) {
                        needs_inline4 = true;
                    } else {
                        int32_t csid = tu_find_sym_ro(env, f_src, env.sym_hash, bh, nm, nl);
                        if (csid >= 0 && env.syms[csid].is_inline_asm == 1u) needs_inline4 = true;
                    }
                }
            }
        }
        if (if_param_mask != 0u && needs_inline4) {
            env.syms[sid].is_inline_asm = 4u;
            env.syms[sid].body_start = body_s;
            env.syms[sid].body_end   = body_e;
            env.syms[sid].val        = (int64_t)if_param_mask;
        }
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

kernel void k_arch_d_parse_to_ir(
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
            a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, 0u, 0};
            continue;
        }

        FuncCompilerIr fc;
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
        if (fc.has_inline_asm) {
            fj.func_flags |= 64u;
            if (fj.sym_id < fc.env->max_syms) fc.env->syms[fj.sym_id].is_referenced |= 8u;
        }

        IrFuncMeta fm;
        fm.ir_off = ir_off;
        fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
        fm.used_callee_mask = 0u;
        fm.pad = 0u;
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

kernel void k_arch_d_parse_skeletons(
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

    FuncCompilerIr fc;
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
        fm.pad = 0u;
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

kernel void k_arch_d_parse_chunks_and_rest(
    constant ArchDParseChunksRestArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) return;
    device FuncScratch* my_sc = &a.d_scratches[wid];

    // 1. Steal parallel split chunks FIRST (longest critical path!)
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

        FuncCompilerIr fc;
        fc.cur = make_cursor(a.d_ts, cr.tok_start, cr.tok_end, &my_sc->dscr);
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        my_sc->dscr.param_sp = 0u;
        fc.func_sym_id = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.compile_par_chunk(pd, cr);
    }

    // 2. Steal all remaining unsplit functions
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
            a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, 0u, 0};
            continue;
        }

        FuncCompilerIr fc;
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
        if (fc.has_inline_asm) {
            fj.func_flags |= 64u;
            if (fj.sym_id < fc.env->max_syms) fc.env->syms[fj.sym_id].is_referenced |= 8u;
        }

        IrFuncMeta fm;
        fm.ir_off = ir_off;
        fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
        fm.used_callee_mask = 0u;
        fm.pad = 0u;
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

kernel void k_arch_d_parse_fallback(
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
        a.d_meta[jid] = IrFuncMeta{0u, 0u, 0u, 0u, 0};
        return;
    }

    FuncCompilerIr fc;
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
    if (fc.has_inline_asm) {
        fj.func_flags |= 64u;
        if (fj.sym_id < fc.env->max_syms) fc.env->syms[fj.sym_id].is_referenced |= 8u;
    }

    IrFuncMeta fm;
    fm.ir_off = ir_off;
    fm.ir_len = fc.a.overflow ? 0u : fc.a.pos;
    fm.used_callee_mask = 0u;
    fm.pad = 0u;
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
        opt_regalloc_warp<false>(jid, lane, ws, a.d_jobs, a.d_envs, a.d_ir_arena, a.d_meta);
    }
}

struct ArchDLowerX86Args {
    device FuncJob*          d_jobs;
    device const uint32_t*   d_sorted_job_idx;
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

kernel void k_arch_d_lower_x86(
    constant ArchDLowerX86Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint32_t lane = tid & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(a.d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= a.num_jobs) break;
        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        lower_x86_warp(jid, lane, a.d_jobs, a.d_ir_arena, a.d_meta, a.d_ir_to_byte,
                       a.d_code_arena, a.d_code_bump, a.code_arena_cap,
                       a.d_reloc_arena, a.d_reloc_bump, a.reloc_arena_cap);
    }
}
