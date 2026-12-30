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

struct ReachSeedArgs {
    device const TokenStreamSoA* d_ts;
    device const FuncJob*        d_flat_raw;
    device const uint32_t*       d_tu_offsets;
    device const uint32_t*       d_tu_counts;
    device TuEnv*                d_envs;
    device uint32_t*             d_sym_to_job;
    device uint32_t*             d_job_alive;
    device uint32_t*             d_bfs_queue;
    device uint32_t*             d_q_tail;
    uint32_t                     num_tus;
    uint32_t                     max_syms_tu;
};

kernel void k_arch_d_reach_seed(
    constant ReachSeedArgs& a [[buffer(0)]],
    uint tu  [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (tu >= a.num_tus) return;
    device TuEnv& env = a.d_envs[tu];
    uint32_t nsyms = (env.num_syms <= a.max_syms_tu) ? env.num_syms : a.max_syms_tu;
    device uint32_t* my_s2j = a.d_sym_to_job + (size_t)tu * a.max_syms_tu;
    for (uint32_t i = tid; i < nsyms; i += bsz) my_s2j[i] = UINT32_MAX;

    // Mark symbols referenced by global data relocations (vtables, function tables, EXPORT_SYMBOL, initcalls)
    uint32_t nrel = env.num_data_relocs;
    if (nrel > env.max_data_relocs) nrel = env.max_data_relocs;
    for (uint32_t i = tid; i < nrel; i += bsz) {
        RelocRec r = env.data_relocs[i];
        if (r.target_kind == REL_SYM && r.target_id < nsyms) {
            env.syms[r.target_id].is_referenced |= 1u;
        }
    }
    // Also mark targets of __attribute__((alias("...")))
    device const char* f_src = a.d_ts ? a.d_ts->d_src : (device const char*)0;
    for (uint32_t i = tid; i < nsyms; i += bsz) {
        SymRec s = env.syms[i];
        if (s.is_alias != 0u && s.alias_len > 0u) {
            device const char* anm = tu_str_ptr(env, f_src, s.alias_off);
            if (((s.alias_off & 0x80000000u) != 0u) || f_src != (device const char*)0) {
                uint64_t ah = fnv1a_hash(anm, s.alias_len);
                int32_t tsid = tu_find_sym_ro(env, f_src, env.sym_hash, ah, anm, s.alias_len);
                if (tsid >= 0 && (uint32_t)tsid < nsyms) env.syms[tsid].is_referenced |= 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint32_t rs  = a.d_tu_offsets[tu];
    uint32_t cnt = a.d_tu_counts[tu];
    for (uint32_t i = tid; i < cnt; i += bsz) {
        uint32_t jid = rs + i;
        FuncJob fj = a.d_flat_raw[jid];
        if (fj.sym_id < nsyms) my_s2j[fj.sym_id] = jid;
        bool alive = ((fj.func_flags & 1u) == 0u);
        if (!alive && fj.sym_id < nsyms) {
            alive = (env.syms[fj.sym_id].is_referenced != 0u);
        }
        a.d_job_alive[jid] = alive ? 1u : 0u;
        if (alive) {
            uint32_t qpos = atomicAdd(a.d_q_tail, 1u);
            a.d_bfs_queue[qpos] = jid;
        }
    }
}

struct ReachExpandArgs {
    device const TokenStreamSoA* d_ts;
    device const TokenStreamSoA* d_pch_ts;
    device const FuncJob*        d_flat_raw;
    device TuEnv*                d_envs;
    device const uint32_t*       d_sym_to_job;
    device const uint32_t*       d_front_curr;
    device uint32_t*             d_job_alive;
    device uint32_t*             d_bfs_queue;
    device uint32_t*             d_q_tail;
    uint32_t                     front_cnt;
    uint32_t                     max_syms_tu;
};

static inline uint64_t ci_fnv1a_cstr(constant const char* s) {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t i = 0u; s[i] != '\0'; i++) { h ^= (uchar)s[i]; h *= 1099511628211ull; }
    return h;
}

kernel void k_arch_d_reach_expand(
    constant ReachExpandArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (bid >= a.front_cnt) return;
    uint32_t jid = a.d_front_curr[bid];
    FuncJob fj = a.d_flat_raw[jid];
    if (fj.body_start + tid > fj.body_end) return;

    uint32_t tu_id = fj.tu_id;
    device TuEnv& env = a.d_envs[tu_id];
    device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && a.d_pch_ts && a.d_pch_ts->d_src)
                                       ? a.d_pch_ts : a.d_ts;
    device const uint8_t*  f_kind = fts->d_kind;
    device const uint32_t* f_off  = fts->d_off;
    device const uint32_t* f_len  = fts->d_len;
    device const uint64_t* f_val  = fts->d_val;
    device const char*     f_src  = fts->d_src;
    device const uint32_t* my_s2j = a.d_sym_to_job + (size_t)tu_id * a.max_syms_tu;
    uint32_t nsyms = (env.num_syms <= a.max_syms_tu) ? env.num_syms : a.max_syms_tu;
    uint32_t bs = fj.body_start, be = fj.body_end;

    for (uint32_t p = bs + tid; p <= be; p += bsz) {
        uint8_t tk = f_kind[p];
        uint64_t h = 0ull;
        uint32_t len = 0u;
        device const char* cmp_t = nullptr;
        bool is_builtin_fn = false;
        if (tk == TK_IDENT) {
            if (p > bs) {
                uint8_t prev = f_kind[p - 1u];
                if (prev == TK_DOT || prev == TK_ARROW) continue;
            }
            // Skip direct call inside `0 && ( callee(...) )` (e.g. RCU_LOCKDEP_WARN)
            if (p >= bs + 3u && f_kind[p - 1u] == TK_LPAREN && f_kind[p - 2u] == TK_LAND &&
                f_kind[p - 3u] == TK_INT && f_val[p - 3u] == 0ull) {
                continue;
            }
            if (p >= bs + 4u && f_kind[p - 1u] == TK_BANG && f_kind[p - 2u] == TK_LPAREN &&
                f_kind[p - 3u] == TK_LAND && f_kind[p - 4u] == TK_INT && f_val[p - 4u] == 0ull) {
                continue;
            }
            h   = f_val[p];
            len = f_len[p];
            cmp_t = f_src + f_off[p];
        } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                   tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
            is_builtin_fn = true;
            if (tk == TK_BUILTIN_MEMCPY)       { h = ci_fnv1a_cstr("memcpy");  len = 6u; }
            else if (tk == TK_BUILTIN_MEMSET)  { h = ci_fnv1a_cstr("memset");  len = 6u; }
            else if (tk == TK_BUILTIN_MEMMOVE) { h = ci_fnv1a_cstr("memmove"); len = 7u; }
            else if (tk == TK_BUILTIN_MEMCMP)  { h = ci_fnv1a_cstr("memcmp");  len = 6u; }
            else                               { h = ci_fnv1a_cstr("strlen");  len = 6u; }
        } else {
            continue;
        }
        int32_t cur = env.sym_hash[(uint32_t)(h & (TU_SYM_HASH_CAP - 1u))];
        int steps = 0;
        while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
            SymRec s = env.syms[cur];
            if (s.name_hash == h && s.name_len == len) {
                uint32_t tjid = my_s2j[cur];
                if (tjid != UINT32_MAX) {
                    bool is_direct_call = is_builtin_fn || (p + 1u <= be && f_kind[p + 1u] == TK_LPAREN);
                    if (is_direct_call && (a.d_job_alive[tjid] & 5u) == 5u) break;
                    bool eq = is_builtin_fn;
                    if (!eq) {
                        device const char* sname = tu_str_ptr(env, f_src, s.name_off);
                        eq = dev_streq(sname, len, cmp_t, len);
                    }
                    if (eq) {
                        if (is_direct_call) {
                            if ((a.d_job_alive[tjid] & 4u) == 0u) atomicOr(&a.d_job_alive[tjid], 4u);
                        } else {
                            if (env.syms[cur].is_referenced == 0u) env.syms[cur].is_referenced = 1u;
                        }
                        if ((a.d_job_alive[tjid] & 1u) == 0u && (atomicOr(&a.d_job_alive[tjid], 1u) & 1u) == 0u) {
                            uint32_t qpos = atomicAdd(a.d_q_tail, 1u);
                            a.d_bfs_queue[qpos] = tjid;
                        }
                        break;
                    }
                }
            }
            cur = s.next_hash;
        }
    }
}

struct ReachPruneCountArgs {
    device const FuncJob*  d_flat_raw;
    device const uint32_t* d_tu_offsets;
    device const uint32_t* d_tu_counts;
    device TuEnv*          d_envs;
    device uint32_t*       d_job_alive;
    device uint32_t*       d_live_tu_cnt;
    uint32_t               num_tus;
    uint32_t               pad;
};

kernel void k_arch_d_reach_prune_count(
    constant ReachPruneCountArgs& a [[buffer(0)]],
    uint tu  [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (tu >= a.num_tus) return;
    threadgroup uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t rs  = a.d_tu_offsets[tu];
    uint32_t rc  = a.d_tu_counts[tu];
    device TuEnv& env = a.d_envs[tu];
    uint32_t local = 0u;
    for (uint32_t i = tid; i < rc; i += bsz) {
        uint32_t jid = rs + i;
        uint32_t alive = a.d_job_alive[jid];
        FuncJob fj = a.d_flat_raw[jid];
        uint32_t sid = fj.sym_id;
        if ((alive & 1u) != 0u) {
            bool is_inline_only = ((fj.func_flags & 2u) != 0u) && (env.syms[sid].is_referenced == 0u);
            if (!is_inline_only) {
                a.d_job_alive[jid] = 2u;
                local++;
            } else {
                env.syms[sid].linkage = LINK_LOCAL;
                env.syms[sid].is_defined = 0u;
            }
        } else {
            env.syms[sid].linkage = LINK_LOCAL;
            env.syms[sid].is_defined = 0u;
        }
    }
    uint32_t ssum = simd_sum(local);
    if ((tid & 31u) == 0u && ssum > 0u) atomicAdd(&s_cnt, ssum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) a.d_live_tu_cnt[tu] = s_cnt;
}

struct ReachCompactArgs {
    device const FuncJob*  d_flat_raw;
    device const uint32_t* d_tu_offsets;
    device const uint32_t* d_tu_counts;
    device const uint32_t* d_live_tu_off;
    device const uint32_t* d_live_tu_cnt;
    device const uint32_t* d_job_alive;
    device TuDesc*         d_tus;
    device FuncJob*        d_live_jobs;
    device uint32_t*       d_sort_keys;
    device uint32_t*       d_sort_vals;
    uint32_t               num_tus;
    uint32_t               pad;
};

kernel void k_arch_d_reach_compact(
    constant ReachCompactArgs& a [[buffer(0)]],
    uint tu  [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tu >= a.num_tus || tid != 0u) return;
    uint32_t rs      = a.d_tu_offsets[tu];
    uint32_t rc      = a.d_tu_counts[tu];
    uint32_t dst_cur = a.d_live_tu_off[tu];
    uint32_t lcnt    = a.d_live_tu_cnt[tu];
    a.d_tus[tu].func_start = dst_cur;
    a.d_tus[tu].func_count = lcnt;
    if (lcnt == 0u) return;
    for (uint32_t i = 0u; i < rc; i++) {
        if (a.d_job_alive[rs + i] == 2u) {
            FuncJob fj = a.d_flat_raw[rs + i];
            a.d_live_jobs[dst_cur] = fj;
            a.d_sort_keys[dst_cur] = fj.tok_len;
            a.d_sort_vals[dst_cur] = dst_cur;
            dst_cur++;
        }
    }
}

struct ClassifyInlinesArgs {
    device const TokenStreamSoA* d_ts;
    device const TokenStreamSoA* d_pch_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    device const uint32_t*       d_bfs_queue;
    device const uint32_t*       d_job_alive;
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

static inline bool ci_has_sub_dev(device const char* s, uint32_t n, device const char* sub, uint32_t m) {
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
    uint32_t jid = a.d_bfs_queue ? a.d_bfs_queue[gid] : gid;
    if (a.d_job_alive && (a.d_job_alive[jid] & 4u) == 0u) return;
    device FuncJob& fj = a.d_jobs[jid];
    device TuEnv& env = a.d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0u || env.syms[sid].is_weak != 0u) return;

    bool in_pch = ((fj.func_flags & 256u) != 0u) && (a.d_pch_ts && a.d_pch_ts->d_src);
    device const TokenStreamSoA* fts = in_pch ? a.d_pch_ts : a.d_ts;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;
    device const uint8_t*  f_kind = fts->d_kind;
    device const uint32_t* f_off  = fts->d_off;
    device const uint32_t* f_len  = fts->d_len;
    device const uint64_t* f_val  = fts->d_val;
    device const char*     f_src  = fts->d_src;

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
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 2. Constant-return helper `is_inline_asm == 2`: single-statement `{ return expr; }`
    if (tlen >= 4u && tlen <= 6144u && f_kind[body_s] == TK_LBRACE &&
        f_kind[body_s + 1u] == TK_RETURN && f_kind[body_e - 1u] == TK_SEMI) {
        uint32_t rs = body_s + 2u, re = body_e - 1u;
        // Verify no other top-level semicolon inside `[rs, re)`
        bool single_stmt = true;
        int d_p = 0, d_b = 0;
        for (uint32_t p = rs; p < re; p++) {
            uint8_t tk = f_kind[p];
            if (tk == TK_LPAREN) d_p++;
            else if (tk == TK_RPAREN) { if (d_p > 0) d_p--; }
            else if (tk == TK_LBRACE) d_b++;
            else if (tk == TK_RBRACE) { if (d_b > 0) d_b--; }
            else if (tk == TK_SEMI && d_p == 0 && d_b == 0) { single_stmt = false; break; }
        }
        if (single_stmt) {
            TokCursor rcc = make_cursor(fts, body_s, body_e + 1u, nullptr);
            int64_t cv = 0ll;
            if (eval_const_ternary_span(rcc, env, nullptr, rs, re, cv)) {
                uint64_t uv = (uint64_t)cv;
                env.syms[sid].is_inline_asm = 2u;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFull);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            uint32_t ps = rs, pe = re;
            while (pe - ps >= 3u && f_kind[ps] == TK_LPAREN && f_kind[pe - 1u] == TK_RPAREN) {
                int d = 0; bool enc = true;
                for (uint32_t p = ps; p < pe - 1u; p++) {
                    uint8_t tk = f_kind[p];
                    if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
                }
                if (enc) { ps++; pe--; } else break;
            }
            if (pe - ps == 5u && f_kind[ps] == TK_LPAREN && f_kind[ps + 1u] == TK_VOID &&
                f_kind[ps + 2u] == TK_STAR && f_kind[ps + 3u] == TK_RPAREN && f_kind[ps + 4u] == TK_INT) {
                uint64_t uv = f_val[ps + 4u];
                env.syms[sid].is_inline_asm = 2u;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFull);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            // Iterative top-level `||` / `&&` evaluation over `[ps, pe)` (exact C precedence)
            bool has_lor = false, has_land = false;
            {
                int pd = 0;
                for (uint32_t p = ps; p < pe; p++) {
                    uint8_t tk = f_kind[p];
                    if (tk == TK_LPAREN || tk == TK_LBRACK || tk == TK_LBRACE) pd++;
                    else if (tk == TK_RPAREN || tk == TK_RBRACK || tk == TK_RBRACE) { if (pd > 0) pd--; }
                    else if (pd == 0) {
                        if (tk == TK_LOR) has_lor = true;
                        else if (tk == TK_LAND) has_land = true;
                    }
                }
            }
            if (has_lor || has_land) {
                bool all_or_known = true;
                uint32_t or_s = ps;
                while (or_s <= pe) {
                    int pd = 0; uint32_t or_e = pe;
                    for (uint32_t p = or_s; p < pe; p++) {
                        uint8_t tk = f_kind[p];
                        if (tk == TK_LPAREN || tk == TK_LBRACK || tk == TK_LBRACE) pd++;
                        else if (tk == TK_RPAREN || tk == TK_RBRACK || tk == TK_RBRACE) { if (pd > 0) pd--; }
                        else if (pd == 0 && tk == TK_LOR) { or_e = p; break; }
                    }
                    bool any_and_false = false, all_and_known = true;
                    uint32_t and_s = or_s;
                    while (and_s <= or_e) {
                        int pd2 = 0; uint32_t and_e = or_e;
                        for (uint32_t p = and_s; p < or_e; p++) {
                            uint8_t tk = f_kind[p];
                            if (tk == TK_LPAREN || tk == TK_LBRACK || tk == TK_LBRACE) pd2++;
                            else if (tk == TK_RPAREN || tk == TK_RBRACK || tk == TK_RBRACE) { if (pd2 > 0) pd2--; }
                            else if (pd2 == 0 && tk == TK_LAND) { and_e = p; break; }
                        }
                        int64_t av = 0ll;
                        if (eval_const_ternary_span(rcc, env, nullptr, and_s, and_e, av)) {
                            if (av == 0ll) { any_and_false = true; break; }
                        } else {
                            all_and_known = false;
                        }
                        if (and_e >= or_e) break;
                        and_s = and_e + 1u;
                    }
                    if (!any_and_false && all_and_known) {
                        env.syms[sid].is_inline_asm = 2u;
                        env.syms[sid].body_start = 1u;
                        env.syms[sid].body_end   = 0u;
                        return;
                    }
                    if (!any_and_false && !all_and_known) all_or_known = false;
                    if (or_e >= pe) break;
                    or_s = or_e + 1u;
                }
                if (all_or_known) {
                    env.syms[sid].is_inline_asm = 2u;
                    env.syms[sid].body_start = 0u;
                    env.syms[sid].body_end   = 0u;
                    return;
                }
            }
        }
    }
    // 2b. Guarded constant-return helper `{ if (1) return C; ... }` or `{ if (!0) return C; ... }`
    if (is_si && tlen >= 8u && tlen <= 512u && f_kind[body_s] == TK_LBRACE &&
        f_kind[body_s + 1u] == TK_IF && f_kind[body_s + 2u] == TK_LPAREN) {
        uint32_t cs = body_s + 3u;
        bool inv = false;
        while (cs < body_e && f_kind[cs] == TK_BANG) { inv = !inv; cs++; }
        while (cs < body_e && f_kind[cs] == TK_LPAREN) cs++;
        if (cs < body_e && f_kind[cs] == TK_INT) {
            uint64_t cv = inv ? (f_val[cs] == 0ull ? 1ull : 0ull) : f_val[cs];
            uint32_t cp = cs + 1u;
            while (cp < body_e && f_kind[cp] == TK_RPAREN) cp++;
            if (cv != 0ull && cp + 2u < body_e && f_kind[cp] == TK_RETURN && f_kind[cp + 2u] == TK_SEMI) {
                uint8_t rk = f_kind[cp + 1u];
                if (rk == TK_INT) {
                    uint64_t rv = f_val[cp + 1u];
                    env.syms[sid].is_inline_asm = 2u;
                    env.syms[sid].body_start = (uint32_t)(rv & 0xFFFFFFFFull);
                    env.syms[sid].body_end   = (uint32_t)(rv >> 32);
                    return;
                }
                if (rk == TK_IDENT) {
                    int32_t esid = tu_find_sym_ro(env, f_src, env.sym_hash, f_val[cp + 1u], f_src + f_off[cp + 1u], f_len[cp + 1u]);
                    if (esid >= 0 && env.syms[esid].kind == SYM_ENUMVAL) {
                        uint64_t rv = (uint64_t)env.syms[esid].val;
                        env.syms[sid].is_inline_asm = 2u;
                        env.syms[sid].body_start = (uint32_t)(rv & 0xFFFFFFFFull);
                        env.syms[sid].body_end   = (uint32_t)(rv >> 32);
                        return;
                    }
                }
            }
        }
    }

    // 3. `is_inline_asm == 4`: static inline with if(param) + asm/guard call
    if (is_si && tlen <= 2048u && decl_tid < env.max_types) {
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
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            env.syms[sid].val        = (int64_t)if_param_mask;
        }
    }
}

struct ArchDParseToIrArgs {
    device const TokenStreamSoA* d_ts;
    device const TokenStreamSoA* d_pch_ts;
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

using FuncCompilerIrCached = FuncCompilerT<X64IrRec, false, true>;

kernel void k_arch_d_parse_to_ir(
    constant ArchDParseToIrArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]])
{
    threadgroup FuncTgCache s_tg;
    s_tg.init();
    device FuncScratch* my_sc = &a.d_scratches[wid];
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

        FuncCompilerIrCached fc;
        device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;
        device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && pch_p) ? pch_p : a.d_ts;
        fc.cur = make_cursor(fts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
        fc.wave_ts = a.d_ts;
        fc.pch_ts  = pch_p;
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        fc.tg = &s_tg;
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
    device const TokenStreamSoA* d_pch_ts;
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
    threadgroup FuncTgCache s_tg;
    if (tid != 0u || pfid >= a.n_par_funcs) return;
    s_tg.init();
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

    FuncCompilerIrCached fc;
    device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;
    device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && pch_p) ? pch_p : a.d_ts;
    fc.cur = make_cursor(fts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
    fc.wave_ts = a.d_ts;
    fc.pch_ts  = pch_p;
    fc.env = &a.d_envs[fj.tu_id];
    fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
    fc.sc = my_sc;
    fc.tg = &s_tg;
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
    device const TokenStreamSoA* d_pch_ts;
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
    threadgroup FuncTgCache s_tg;
    if (tid != 0u) return;
    s_tg.init();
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

        FuncCompilerIrCached fc;
        device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;
        device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && pch_p) ? pch_p : a.d_ts;
        fc.cur = make_cursor(fts, cr.tok_start, cr.tok_end, &my_sc->dscr);
        fc.wave_ts = a.d_ts;
        fc.pch_ts  = pch_p;
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        fc.tg = &s_tg;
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

        FuncCompilerIrCached fc;
        device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;
        device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && pch_p) ? pch_p : a.d_ts;
        fc.cur = make_cursor(fts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
        fc.wave_ts = a.d_ts;
        fc.pch_ts  = pch_p;
        fc.env = &a.d_envs[fj.tu_id];
        fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
        fc.sc = my_sc;
        fc.tg = &s_tg;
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
    device const TokenStreamSoA* d_pch_ts;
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
    threadgroup FuncTgCache s_tg;
    if (tid != 0u || bid >= a.n_fb) return;
    s_tg.init();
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

    FuncCompilerIrCached fc;
    device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;
    device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && pch_p) ? pch_p : a.d_ts;
    fc.cur = make_cursor(fts, fj.body_start, fj.body_end + 1u, &my_sc->dscr);
    fc.wave_ts = a.d_ts;
    fc.pch_ts  = pch_p;
    fc.env = &a.d_envs[fj.tu_id];
    fc.a = X64IrRec{a.d_ir_arena + ir_off, 0u, est_ir, 0u, false, 0u, false};
    fc.sc = my_sc;
    fc.tg = &s_tg;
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

struct PostIrPruneArgs {
    device const TuDesc*     d_tus;
    device TuEnv*            d_envs;
    device FuncJob*          d_jobs;
    device const IrFuncMeta* d_ir_meta;
    device const IrOp*       d_ir_arena;
    device const char*       d_src;
    device uint32_t*         d_sym_to_job;
    device uint32_t*         d_post_alive;
    uint32_t                 num_tus;
    uint32_t                 max_syms_tu;
};

kernel void k_arch_d_post_ir_prune(
    constant PostIrPruneArgs& a [[buffer(0)]],
    uint tu  [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (tu >= a.num_tus) return;
    device TuEnv& env = a.d_envs[tu];
    uint32_t nsyms = (env.num_syms <= a.max_syms_tu) ? env.num_syms : a.max_syms_tu;
    device uint32_t* my_s2j = a.d_sym_to_job + (size_t)tu * a.max_syms_tu;
    for (uint32_t i = tid; i < nsyms; i += bsz) my_s2j[i] = UINT32_MAX;
    threadgroup_barrier(mem_flags::mem_device);

    uint32_t fs = a.d_tus[tu].func_start;
    uint32_t fc = a.d_tus[tu].func_count;
    for (uint32_t j = tid; j < fc; j += bsz) {
        FuncJob fj = a.d_jobs[fs + j];
        if ((fj.func_flags & 16u) != 0u) {
            a.d_post_alive[fs + j] = 2u; // already dead
            continue;
        }
        uint32_t sid = fj.sym_id;
        if (sid < nsyms) my_s2j[sid] = j;
        bool is_root = true;
        if (sid < nsyms) {
            SymRec sr = env.syms[sid];
            if (sr.linkage == LINK_STATIC) {
                is_root = false;
                if ((fj.func_flags & 32u) != 0u) is_root = true;
                else if ((sr.is_referenced & 1u) != 0u) is_root = true;
                else if (sr.section >= SEC_FIRST_CUSTOM && (fj.func_flags & 1u) == 0u) is_root = true;
                else if (env.asm_text_used > 0u && sr.name_len > 0u) {
                    device const char* fnm = tu_str_ptr(env, a.d_src, sr.name_off);
                    if (ci_has_sub_dev(env.asm_text, env.asm_text_used, fnm, sr.name_len)) is_root = true;
                }
            }
        }
        a.d_post_alive[fs + j] = is_root ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        for (int iter = 0; iter < 32; iter++) {
            bool changed = false;
            for (uint32_t j = 0u; j < fc; j++) {
                if (a.d_post_alive[fs + j] != 1u) continue;
                a.d_post_alive[fs + j] = 2u;
                IrFuncMeta fm = a.d_ir_meta[fs + j];
                uint32_t ir_e = fm.ir_off + fm.ir_len;
                for (uint32_t k = fm.ir_off; k < ir_e; k++) {
                    IrOp o = a.d_ir_arena[k];
                    if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                        (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                        uint32_t tsid = (uint32_t)o.imm;
                        if (tsid < nsyms) {
                            uint32_t tj = my_s2j[tsid];
                            if (tj < fc && a.d_post_alive[fs + tj] == 0u) {
                                a.d_post_alive[fs + tj] = 1u;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if (!changed) break;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint32_t j = tid; j < fc; j += bsz) {
        if (a.d_post_alive[fs + j] == 0u) {
            a.d_jobs[fs + j].func_flags |= 16u;
            uint32_t sid = a.d_jobs[fs + j].sym_id;
            if (sid < nsyms) {
                env.syms[sid].is_defined = 0u;
                env.syms[sid].linkage = LINK_LOCAL;
            }
        }
    }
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

#include "gpu_parse_lean.metal.h"

kernel void k_arch_d_parse_lean(
    constant ArchDParseLeanArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]])
{
    threadgroup LeanHotTg s_hot;
    lp_parse_worker<false>(a, wid, &s_hot);
}
