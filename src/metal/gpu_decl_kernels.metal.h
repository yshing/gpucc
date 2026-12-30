#pragma once
#include "gpu_decl_pass.metal.h"

// ============================================================
// Shared Arch D Decl Kernels (Phase 3A + Parallel Phase 3B!)
// Included by both arch_d.metal (x86-64) and arch_d_arm64.metal.
// ============================================================

// ------------------------------------------------------------
// Phase 3A-Pre: Multi-Warp Giant-TU Parallel Read-Only Pre-Scanner
//   GIANT_W=16 SIMDgroups (512 threads) per giant TU, staticTG = 0 B.
// ------------------------------------------------------------
struct DeclGiantPrescanArgs {
    device const TokenStreamSoA* d_ts;
    device const TuDesc*         d_tus;
    device const uint32_t*       d_giant_tus;
    device PreDeclItem*          d_pre_items;
    device uint32_t*             d_pre_cnts;
    uint32_t                     n_giant;
    uint32_t                     _pad;
};

kernel void k_decl_giant_prescan(
    constant DeclGiantPrescanArgs& a [[buffer(0)]],
    uint bid  [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint32_t g = bid / GIANT_W;
    uint32_t w = bid % GIANT_W;
    if (g >= a.n_giant) return;
    uint32_t tu      = a.d_giant_tus[g];
    uint32_t t_start = a.d_tus[tu].tok_start;
    uint32_t t_count = a.d_tus[tu].tok_count;
    uint32_t t_end   = t_start + t_count;
    uint32_t step    = t_count / GIANT_W;
    uint32_t cs = (w == 0u) ? t_start : find_safe_tu_cut_warp(*a.d_ts, t_start + w * step, t_start, t_end, lane);
    uint32_t ce = (w + 1u == GIANT_W) ? t_end : find_safe_tu_cut_warp(*a.d_ts, t_start + (w + 1u) * step, t_start, t_end, lane);
    uint32_t cnt = 0u;
    if (cs < ce) {
        device PreDeclItem* my_out = a.d_pre_items + (size_t)(g * GIANT_W + w) * MAX_PRE_PER_CHUNK;
        run_giant_tu_prescan_warp(*a.d_ts, cs, ce, my_out, MAX_PRE_PER_CHUNK, cnt, lane);
    }
    if (lane == 0u) a.d_pre_cnts[g * GIANT_W + w] = cnt;
}

// ------------------------------------------------------------
// Phase 3A: Per-TU Top-Level Declaration Pass
//   tg=1 with threadgroup DeclHotCacheTG (15,360 B <= 16 KB)
//   + O(1) PreDeclItem replay for giant TUs!
// ------------------------------------------------------------
struct DeclPassArgs {
    device const TokenStreamSoA* d_ts;
    device TuDesc*               d_tus;
    device const uint32_t*       d_tu_order;
    device TuEnv*                d_envs;
    device FuncJob*              d_raw_jobs;
    device uint32_t*             d_tu_func_counts;
    device DeclScratch*          d_decl_scratches;
    device DeferredFuncDecl*     d_def_funcs;
    device uint32_t*             d_def_func_cnt;
    device DeferredStructDef*    d_def_structs;
    device uint32_t*             d_def_struct_cnt;
    device DeferredGlobalInit*   d_def_inits;
    device uint32_t*             d_def_init_cnt;
    device const int32_t*        d_tu_giant_idx;
    device const PreDeclItem*    d_pre_items;
    device const uint32_t*       d_pre_cnts;
    uint32_t                     num_tus;
    uint32_t                     max_jobs_per_tu;
    uint32_t                     max_def_funcs;
    uint32_t                     max_def_structs;
    uint32_t                     max_def_inits;
    uint32_t                     _pad;
};

kernel void k_decl_pass(
    constant DeclPassArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup DeclHotCacheTG s_hot;
    if (tid != 0u || bid >= a.num_tus) return;
    for (uint32_t i = 0u; i < DHC_TG_SYM_CAP; i++) s_hot.sym_meta[i] = 0u;
    for (uint32_t i = 0u; i < DHC_TG_TAG_CAP; i++) s_hot.tag_len[i]  = 0u;
    uint32_t tu = a.d_tu_order ? a.d_tu_order[bid] : bid;
    device FuncJob* my_jobs = a.d_raw_jobs + (size_t)tu * a.max_jobs_per_tu;
    uint32_t n_jobs = a.d_tu_func_counts[tu];
    int32_t gidx = (a.d_tu_giant_idx && a.d_pre_items && a.d_pre_cnts) ? a.d_tu_giant_idx[tu] : -1;
    device const PreDeclItem* my_pre = (gidx >= 0) ? (a.d_pre_items + (size_t)gidx * GIANT_W * MAX_PRE_PER_CHUNK) : nullptr;
    device const uint32_t*    my_pc  = (gidx >= 0) ? (a.d_pre_cnts  + (size_t)gidx * GIANT_W) : nullptr;
    run_tu_decl_pass_dev(
        *a.d_ts, a.d_tus[tu], a.d_envs[tu], my_jobs, a.max_jobs_per_tu, n_jobs,
        &a.d_decl_scratches[tu],
        a.d_def_funcs, a.d_def_func_cnt, a.max_def_funcs,
        a.d_def_structs, a.d_def_struct_cnt, a.max_def_structs,
        a.d_def_inits, a.d_def_init_cnt, a.max_def_inits,
        &s_hot, my_pre, my_pc);
    a.d_tus[tu].func_start = tu * a.max_jobs_per_tu;
    a.d_tus[tu].func_count = n_jobs;
    a.d_tu_func_counts[tu] = n_jobs;
}

// ------------------------------------------------------------
// Phase 3B-Struct Tier 1: Zero-Divergence 32-thr TG Fast Parser
//   Handles <= 12 simple fields (primitives, typedefs, tags,
//   pointers, literal/enum 1D arrays, literal bitfields).
//   staticTG = 32 * 12 * 32 = 12,288 bytes.
// ------------------------------------------------------------
struct DeclDeferredStructsFastArgs {
    device const TokenStreamSoA* d_ts;
    device DeferredStructDef*    d_def_structs;
    device const uint32_t*       d_def_struct_cnt;
    device TuEnv*                d_envs;
    device uint32_t*             d_slow_structs;
    device uint32_t*             d_slow_cnt;
    uint32_t                     max_def_structs;
    uint32_t                     _pad;
};

inline bool run_deferred_struct_fast_tg(
    device const TokenStreamSoA& ts,
    device DeferredStructDef& def,
    device TuEnv& env,
    threadgroup FieldRec* fbuf,
    uint32_t fcap)
{
    if (def.done || def.parsed) return true;
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    device const char*     src   = ts.d_src;
    uint32_t p     = def.lbrace + 1u;
    uint32_t end_p = def.rbrace;
    uint32_t nf    = 0u;
    bool can_layout = true;

    while (p < end_p) {
        uint8_t fk = kinds[p];
        if (fk == TK_SEMI) { p++; continue; }
        if (fk == TK_RBRACE) break;
        if (nf >= fcap) return false;

        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (p < end_p) {
            uint8_t pk = kinds[p];
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
            if (pk == TK_VOID) { hv = true; p++; continue; }
            if (pk == TK_BOOL) { hb = true; p++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
            if (pk == TK_SHORT) { hs = true; p++; continue; }
            if (pk == TK_INT_KW) { hi = true; p++; continue; }
            if (pk == TK_LONG) { lc++; p++; continue; }
            if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
            if (pk == TK_DOUBLE) { hd = true; p++; continue; }
            if (pk == TK_SIGNED) { hsg = true; p++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && kinds[p + 1u] == TK_IDENT) {
                uint8_t k2 = (p + 2u < end_p) ? kinds[p + 2u] : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || ctid != UINT32_MAX) return false;
                uint64_t th = tvals[p + 1u];
                uint32_t to = ts.d_off[p + 1u];
                uint32_t tl = ts.d_len[p + 1u];
                uint32_t ttid = 0u;
                if (!tu_lookup_tag_tid(env, src, th, src + to, tl, ttid)) return false;
                ctid = ttid;
                p += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                    uint32_t td_tid = 0u;
                    if (tu_lookup_typedef_tid(env, src, tvals[p], src + ts.d_off[p], ts.d_len[p], td_tid)) {
                        ctid = td_tid;
                        p++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COLON) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
        uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                        hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                        hd ? (lc > 0 ? TID_F80 : TID_F64) :
                        hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                        hs ? (hu ? TID_U16 : TID_I16) :
                        (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                        hu ? TID_U32 : TID_I32;

        while (true) {
            if (nf >= fcap) return false;
            uint32_t qtid = btid;
            bool is_ptr = false;
            while (p < end_p && kinds[p] == TK_STAR) {
                qtid = tu_make_ptr(env, qtid);
                is_ptr = true;
                p++;
                while (p < end_p) {
                    uint8_t qk = kinds[p];
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t nt = UINT32_MAX;
            if (p < end_p && kinds[p] == TK_IDENT) nt = p++;
            uint8_t nk = (p < end_p) ? kinds[p] : TK_EOF;
            uint32_t ftid = qtid;
            uint8_t bw_enc = 0u;
            if (nk == TK_COLON) {
                if (p + 2u >= end_p || kinds[p + 1u] != TK_INT) return false;
                uint64_t bw = tvals[p + 1u];
                if (bw > 64ull) return false;
                bw_enc = (bw == 0ull) ? 255u : (uint8_t)bw;
                can_layout = false;
                p += 2u;
                nk = (p < end_p) ? kinds[p] : TK_EOF;
            } else if (nt == UINT32_MAX) {
                return false;
            } else if (nk == TK_LBRACK) {
                if (p + 1u < end_p && kinds[p + 1u] == TK_RBRACK) {
                    ftid = tu_make_array(env, qtid, 0u, false);
                    p += 2u;
                } else if (p + 2u < end_p && kinds[p + 1u] == TK_INT && kinds[p + 2u] == TK_RBRACK) {
                    ftid = tu_make_array(env, qtid, (uint32_t)tvals[p + 1u], true);
                    p += 3u;
                } else if (p + 2u < end_p && kinds[p + 1u] == TK_IDENT && kinds[p + 2u] == TK_RBRACK) {
                    int32_t esid = tu_find_sym_ro(env, src, env.sym_hash, tvals[p + 1u], src + ts.d_off[p + 1u], ts.d_len[p + 1u]);
                    if (esid < 0 || env.syms[esid].kind != SYM_ENUMVAL || env.syms[esid].val < 0 || env.syms[esid].val > 10000000) {
                        return false;
                    }
                    ftid = tu_make_array(env, qtid, (uint32_t)env.syms[esid].val, true);
                    p += 3u;
                } else {
                    return false;
                }
                nk = (p < end_p) ? kinds[p] : TK_EOF;
            }
            if (nk != TK_SEMI && nk != TK_COMMA) return false;

            if (can_layout && !is_ptr && ftid >= TID_FIRST_CUSTOM) {
                uint32_t bt = ftid;
                for (int cn = 0; cn < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY; cn++) {
                    bt = env.types[bt].base;
                }
                if (bt < env.max_types) {
                    TypeRec btr = env.types[bt];
                    if ((btr.kind == TY_STRUCT || btr.kind == TY_UNION) && !btr.is_complete) {
                        can_layout = false;
                    }
                }
            }
            FieldRec f = {};
            f.type_id   = ftid;
            f.bit_width = bw_enc;
            if (nt != UINT32_MAX) {
                f.name_hash = tvals[nt];
                f.name_off  = ts.d_off[nt];
                f.name_len  = ts.d_len[nt];
            }
            fbuf[nf++] = f;
            p++;
            if (nk == TK_SEMI) break;
        }
    }

    if (can_layout) {
        bool is_union = (def.is_union != 0u);
        bool packed   = ((def.sflags & SF_PACKED) != 0u);
        uint32_t cur_off   = 0u;
        uint32_t max_align = (def.salign > 0u) ? def.salign : 1u;
        uint32_t max_size  = 0u;
        for (uint32_t i = 0u; i < nf; i++) {
            TypeRec ft = env.types[fbuf[i].type_id];
            uint32_t fal = packed ? 1u : (ft.align ? ft.align : 1u);
            if (def.pack_align > 0u && fal > def.pack_align) fal = def.pack_align;
            uint32_t fsz = ft.size;
            if (fal > max_align) max_align = fal;
            if (is_union) {
                fbuf[i].offset = 0u;
                if (fsz > max_size) max_size = fsz;
            } else {
                cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                fbuf[i].offset = cur_off;
                cur_off += fsz;
            }
        }
        max_size = is_union ? ((max_size + max_align - 1u) & ~(max_align - 1u))
                            : ((cur_off + max_align - 1u) & ~(max_align - 1u));
        uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
        for (uint32_t i = 0u; i < nf; i++) {
            if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
        }
        uint32_t stored_nf = (nf > 0u && fstart < env.max_fields) ? min(nf, env.max_fields - fstart) : 0u;
        device TypeRec& st = env.types[def.tid];
        st.members_start = stored_nf ? fstart : 0u;
        st.members_count = stored_nf;
        st.kind          = is_union ? TY_UNION : TY_STRUCT;
        st.is_packed     = packed ? 1u : 0u;
        st.align         = (uint16_t)max_align;
        st.size          = max_size;
        st.base          = 0u;
        st.is_complete   = 1u;
        def.parsed = 1u;
        def.done   = 1u;
        return true;
    }

    uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
    for (uint32_t i = 0u; i < nf; i++) {
        if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
    }
    uint32_t stored_nf = (nf > 0u && fstart < env.max_fields) ? min(nf, env.max_fields - fstart) : 0u;
    device TypeRec& st = env.types[def.tid];
    st.members_start = stored_nf ? fstart : 0u;
    st.members_count = stored_nf;
    def.parsed = 1u;
    return true;
}

kernel void k_decl_deferred_structs_fast(
    constant DeclDeferredStructsFastArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    threadgroup FieldRec s_fbuf[32 * 12]; // 12,288 B
    uint32_t n = *a.d_def_struct_cnt;
    if (n > a.max_def_structs) n = a.max_def_structs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    threadgroup FieldRec* my_fbuf = s_fbuf + tid * 12u;
    for (uint32_t c = bid; c < n_chunks; c += ntg) {
        uint32_t idx = (c << 5) + tid;
        bool need_slow = false;
        if (idx < n) {
            device DeferredStructDef& def = a.d_def_structs[idx];
            if (!def.done && !def.parsed) {
                if (!run_deferred_struct_fast_tg(*a.d_ts, def, a.d_envs[def.tu_id], my_fbuf, 12u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t off = simd_prefix_exclusive_sum(need_slow ? 1u : 0u);
        uint32_t tot = simd_sum(need_slow ? 1u : 0u);
        uint32_t base = 0u;
        if (tid == 0u && tot > 0u) base = atomicAdd(a.d_slow_cnt, tot);
        base = simd_broadcast_first(base);
        if (need_slow && base + off < a.max_def_structs) {
            a.d_slow_structs[base + off] = idx;
        }
    }
}

// ------------------------------------------------------------
// Phase 3B-Struct Tier 2: Persistent Full Field Parser
// ------------------------------------------------------------
struct DeclDeferredStructsSlowArgs {
    device const TokenStreamSoA* d_ts;
    device DeferredStructDef*    d_def_structs;
    device const uint32_t*       d_slow_structs;
    device uint32_t*             d_def_struct_cnt;
    device uint32_t*             d_next_struct;
    device uint32_t*             d_unparsed_cnt;
    device TuEnv*                d_envs;
    device DeclScratch*          d_decl_scratches;
    device FieldRec*             d_fbufs;
    uint32_t                     n_work;
    uint32_t                     max_def_structs;
    uint32_t                     scan_all;
    uint32_t                     fbuf_cap;
};

kernel void k_decl_deferred_structs_slow(
    constant DeclDeferredStructsSlowArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) return;
    uint32_t n = a.scan_all ? min(*a.d_def_struct_cnt, a.max_def_structs) : a.n_work;
    if (n == 0u) return;
    device DeclScratch* my_dscr = &a.d_decl_scratches[wid];
    device FieldRec*    my_fbuf = a.d_fbufs + (size_t)wid * a.fbuf_cap;
    while (true) {
        uint32_t slot = atomicAdd(a.d_next_struct, 1u);
        if (slot >= n) break;
        uint32_t idx = a.scan_all ? slot : a.d_slow_structs[slot];
        if (idx >= a.max_def_structs) continue;
        device DeferredStructDef& def = a.d_def_structs[idx];
        if (def.done || def.parsed) continue;
        my_dscr->param_sp = 0u;
        uint32_t inc_tid = UINT32_MAX;
        bool laid_out = false;
        bool ok = parse_struct_body_fields_dev(
            *a.d_ts, a.d_envs[def.tu_id], def.tid, def.lbrace, def.rbrace,
            def.is_union != 0u, def.sflags, def.salign, def.pack_align,
            nullptr, my_dscr, my_fbuf, a.fbuf_cap, false,
            a.d_def_structs, a.d_def_struct_cnt, a.max_def_structs, def.tu_id,
            inc_tid, laid_out);
        if (!ok && inc_tid != UINT32_MAX) {
            atomicAdd(a.d_unparsed_cnt, 1u);
            continue;
        }
        def.parsed = 1u;
        if (laid_out) def.done = 1u;
    }
}

// ------------------------------------------------------------
// Phase 3B-Struct Part 2: Parallel Convergence Layout
// ------------------------------------------------------------
struct DeclDeferredStructsLayoutArgs {
    device DeferredStructDef* d_def_structs;
    device const uint32_t*    d_def_struct_cnt;
    device uint32_t*          d_pending_cnt;
    device TuEnv*             d_envs;
    uint32_t                  max_def_structs;
    uint32_t                  force_complete;
};

kernel void k_decl_deferred_structs_layout(
    constant DeclDeferredStructsLayoutArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    uint32_t n = *a.d_def_struct_cnt;
    if (n > a.max_def_structs) n = a.max_def_structs;
    for (uint32_t i = gid; i < n; i += gsz) {
        device DeferredStructDef& def = a.d_def_structs[i];
        if (def.done || !def.parsed) continue;
        if (layout_struct_fields_dev(a.d_envs[def.tu_id], def.tid, def.is_union != 0u,
                                     (def.sflags & SF_PACKED) != 0u, def.salign, def.pack_align,
                                     a.force_complete == 0u)) {
            def.done = 1u;
        } else {
            atomicAdd(a.d_pending_cnt, 1u);
        }
    }
}

// ------------------------------------------------------------
// Phase 3B-Func Tier 1: Zero-Divergence 32-thr TG Fast Parser
//   Handles simple function signatures with <= 8 simple params.
//   staticTG = 32 * 8 * 24 = 6,144 bytes.
// ------------------------------------------------------------
struct DeclDeferredFuncsFastArgs {
    device const TokenStreamSoA* d_ts;
    device DeferredFuncDecl*     d_def_funcs;
    device const uint32_t*       d_def_func_cnt;
    device TuEnv*                d_envs;
    device FuncJob*              d_raw_jobs;
    device uint32_t*             d_slow_funcs;
    device uint32_t*             d_slow_cnt;
    uint32_t                     max_def_funcs;
    uint32_t                     max_jobs_per_tu;
};

inline bool parse_simple_type_ro(
    device const TokenStreamSoA& ts, device TuEnv& env,
    thread uint32_t& pos, uint32_t end, thread uint32_t& out_tid)
{
    device const uint8_t* kinds = ts.d_kind;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (pos < end) {
        uint8_t pk = kinds[pos];
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER ||
            pk == TK_STATIC || pk == TK_EXTERN || pk == TK_INLINE || pk == TK_EXTENSION ||
            pk == TK_NORETURN || pk == TK_THREAD || pk == TK_AUTO) {
            pos++; continue;
        }
        if (pk == TK_ATTRIBUTE || pk == TK_ALIGNAS) {
            pos++;
            if (pos < end && kinds[pos] == TK_LPAREN) {
                int pd = 1; pos++;
                while (pos < end && pd > 0) {
                    uint8_t ck = kinds[pos++];
                    if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
                }
            }
            continue;
        }
        if (pk == TK_VOID) { hv = true; pos++; continue; }
        if (pk == TK_BOOL) { hb = true; pos++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; pos++; continue; }
        if (pk == TK_SHORT) { hs = true; pos++; continue; }
        if (pk == TK_INT_KW) { hi = true; pos++; continue; }
        if (pk == TK_LONG) { lc++; pos++; continue; }
        if (pk == TK_FLOAT_KW) { hf = true; pos++; continue; }
        if (pk == TK_DOUBLE) { hd = true; pos++; continue; }
        if (pk == TK_SIGNED) { hsg = true; pos++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; pos++; continue; }
        if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; pos++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && pos + 1u < end && kinds[pos + 1u] == TK_IDENT) {
            if (ctid != UINT32_MAX) return false;
            uint8_t k2 = (pos + 2u < end) ? kinds[pos + 2u] : TK_EOF;
            if (k2 == TK_LBRACE) return false;
            uint32_t ttid = 0u;
            if (!tu_lookup_tag_tid(env, ts.d_src, ts.d_val[pos + 1u], ts.d_src + ts.d_off[pos + 1u], ts.d_len[pos + 1u], ttid)) {
                return false;
            }
            ctid = ttid;
            pos += 2u;
            continue;
        }
        if (pk == TK_IDENT && ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
            uint32_t td = 0u;
            if (tu_lookup_typedef_tid(env, ts.d_src, ts.d_val[pos], ts.d_src + ts.d_off[pos], ts.d_len[pos], td)) {
                ctid = td;
                pos++;
                continue;
            }
            break;
        }
        break;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
    out_tid = (ctid != UINT32_MAX) ? ctid :
              hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
              hd ? (lc > 0 ? TID_F80 : TID_F64) :
              hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
              hs ? (hu ? TID_U16 : TID_I16) :
              (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
              hu ? TID_U32 : TID_I32;
    return true;
}

inline bool run_deferred_func_fast_tg(
    device const TokenStreamSoA& ts,
    device const DeferredFuncDecl& df,
    device TuEnv& env,
    device FuncJob* tu_jobs,
    threadgroup FuncParamRec* pbuf,
    uint32_t pcap)
{
    if (df.skip) return true;
    if (!df.is_def && env.syms[df.sym_id].type_id != UINT32_MAX) {
        if (df.job_slot != UINT32_MAX && tu_jobs) tu_jobs[df.job_slot].type_id = env.syms[df.sym_id].type_id;
        env.syms[df.sym_id].val = 0;
        return true;
    }
    device const uint8_t* kinds = ts.d_kind;
    uint32_t p = df.start_pos;
    uint32_t end = df.end_pos;

    uint32_t ret_tid = TID_I32;
    if (!parse_simple_type_ro(ts, env, p, end, ret_tid)) return false;
    while (p < end && kinds[p] == TK_STAR) {
        ret_tid = tu_make_ptr(env, ret_tid);
        p++;
        while (p < end && (kinds[p] == TK_CONST || kinds[p] == TK_VOLATILE || kinds[p] == TK_RESTRICT)) p++;
    }
    if (p >= end || kinds[p] != TK_IDENT) return false;
    p++; // function name
    if (p >= end || kinds[p] != TK_LPAREN) return false;
    p++;

    uint32_t np = 0u;
    bool is_var = false;
    if (p < end && kinds[p] == TK_VOID && p + 1u < end && kinds[p + 1u] == TK_RPAREN) {
        p += 2u;
    } else if (p < end && kinds[p] == TK_RPAREN) {
        p++;
    } else {
        while (p < end && kinds[p] != TK_RPAREN) {
            if (kinds[p] == TK_ELLIPSIS) {
                is_var = true;
                p++;
                if (p < end && kinds[p] == TK_RPAREN) break;
                return false;
            }
            if (np >= pcap) return false;
            uint32_t ptid = TID_I32;
            if (!parse_simple_type_ro(ts, env, p, end, ptid)) return false;
            while (p < end && kinds[p] == TK_STAR) {
                ptid = tu_make_ptr(env, ptid);
                p++;
                while (p < end && (kinds[p] == TK_CONST || kinds[p] == TK_VOLATILE || kinds[p] == TK_RESTRICT)) p++;
            }
            uint32_t pntok = UINT32_MAX;
            if (p + 2u < end && kinds[p] == TK_LPAREN && kinds[p + 1u] == TK_IDENT && kinds[p + 2u] == TK_RPAREN) {
                pntok = p + 1u;
                p += 3u;
            } else if (p < end && kinds[p] == TK_IDENT) {
                pntok = p++;
            }
            if (p < end && kinds[p] != TK_COMMA && kinds[p] != TK_RPAREN) return false;

            uint8_t pk = env.types[ptid].kind;
            if (pk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
            else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
            else if (pk == TY_VA_LIST && !(env.compile_flags & CF_TARGET_ARM64_DARWIN)) ptid = TID_VOIDPTR;

            FuncParamRec pr = {};
            pr.type_id = ptid;
            if (pntok != UINT32_MAX) {
                pr.name_hash = ts.d_val[pntok];
                pr.name_off  = ts.d_off[pntok];
                pr.name_len  = ts.d_len[pntok];
            }
            pbuf[np++] = pr;
            if (p < end && kinds[p] == TK_COMMA) p++;
        }
        if (p >= end || kinds[p] != TK_RPAREN) return false;
        p++;
    }
    if (p != end) return false;

    uint32_t pstart = (np > 0u) ? atomicAdd(&env.num_params, np) : 0u;
    for (uint32_t k = 0u; k < np; k++) {
        if (pstart + k < env.max_params) env.params[pstart + k] = pbuf[k];
    }
    uint32_t stored_np = (np > 0u && pstart < env.max_params) ? min(np, env.max_params - pstart) : 0u;

    TypeRec ftr = {};
    ftr.kind          = TY_FUNC;
    ftr.is_complete   = 1u;
    ftr.size          = 8u;
    ftr.align         = 8u;
    ftr.base          = ret_tid;
    ftr.members_start = stored_np ? pstart : 0u;
    ftr.members_count = stored_np;
    ftr.is_variadic   = is_var ? 1u : 0u;
    uint32_t fntid = tu_alloc_type(env, ftr);

    env.syms[df.sym_id].type_id = fntid;
    env.syms[df.sym_id].val     = 0;
    if (df.job_slot != UINT32_MAX && tu_jobs) {
        tu_jobs[df.job_slot].type_id = fntid;
        uint32_t bs = tu_jobs[df.job_slot].body_start, be = tu_jobs[df.job_slot].body_end;
        uint32_t tlen = be - bs + 1u;
        if ((env.syms[df.sym_id].linkage == LINK_STATIC || (env.compile_flags & CF_KERNEL_MODEL)) &&
            !env.syms[df.sym_id].is_weak &&
            (tlen == 2u || (tlen == 4u && ts.d_kind[bs + 1u] == TK_RETURN && ts.d_kind[bs + 2u] == TK_SEMI))) {
            env.syms[df.sym_id].is_inline_asm = 3u;
        }
    }
    return true;
}

kernel void k_decl_deferred_funcs_fast(
    constant DeclDeferredFuncsFastArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    threadgroup FuncParamRec s_pbuf[32 * 8]; // 6,144 B
    uint32_t n = *a.d_def_func_cnt;
    if (n > a.max_def_funcs) n = a.max_def_funcs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    threadgroup FuncParamRec* my_pbuf = s_pbuf + tid * 8u;
    for (uint32_t c = bid; c < n_chunks; c += ntg) {
        uint32_t idx = (c << 5) + tid;
        bool need_slow = false;
        if (idx < n) {
            device const DeferredFuncDecl& df = a.d_def_funcs[idx];
            if (!df.skip) {
                device FuncJob* tu_jobs = (df.job_slot != UINT32_MAX) ? (a.d_raw_jobs + (size_t)df.tu_id * a.max_jobs_per_tu) : nullptr;
                if (!run_deferred_func_fast_tg(*a.d_ts, df, a.d_envs[df.tu_id], tu_jobs, my_pbuf, 8u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t off = simd_prefix_exclusive_sum(need_slow ? 1u : 0u);
        uint32_t tot = simd_sum(need_slow ? 1u : 0u);
        uint32_t base = 0u;
        if (tid == 0u && tot > 0u) base = atomicAdd(a.d_slow_cnt, tot);
        base = simd_broadcast_first(base);
        if (need_slow && base + off < a.max_def_funcs) {
            a.d_slow_funcs[base + off] = idx;
        }
    }
}

// ------------------------------------------------------------
// Phase 3B-Func Tier 2: Full Declarator Fallback
// ------------------------------------------------------------
struct DeclDeferredFuncsSlowArgs {
    device const TokenStreamSoA* d_ts;
    device const DeferredFuncDecl* d_def_funcs;
    device const uint32_t*       d_slow_funcs;
    device uint32_t*             d_next_func;
    device TuEnv*                d_envs;
    device FuncJob*              d_raw_jobs;
    device DeclScratch*          d_decl_scratches;
    uint32_t                     n_slow;
    uint32_t                     max_def_funcs;
    uint32_t                     max_jobs_per_tu;
    uint32_t                     _pad;
};

kernel void k_decl_deferred_funcs_slow(
    constant DeclDeferredFuncsSlowArgs& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u || a.n_slow == 0u) return;
    device DeclScratch* my_dscr = &a.d_decl_scratches[wid];
    while (true) {
        uint32_t slot = atomicAdd(a.d_next_func, 1u);
        if (slot >= a.n_slow) break;
        uint32_t idx = a.d_slow_funcs[slot];
        if (idx >= a.max_def_funcs) continue;
        device const DeferredFuncDecl& df = a.d_def_funcs[idx];
        if (df.skip) continue;
        device TuEnv& env = a.d_envs[df.tu_id];
        if (!df.is_def && env.syms[df.sym_id].type_id != UINT32_MAX) {
            if (df.job_slot != UINT32_MAX) {
                a.d_raw_jobs[(size_t)df.tu_id * a.max_jobs_per_tu + df.job_slot].type_id = env.syms[df.sym_id].type_id;
            }
            env.syms[df.sym_id].val = 0;
            continue;
        }
        my_dscr->param_sp = 0u;
        TokCursor cur = make_cursor(a.d_ts, df.start_pos, df.end_pos, my_dscr);
        uint16_t flags = 0u, align_ov = 0u;
        DeclAttrInfo attr = {};
        uint32_t base_tid = decl_parse_type_spec_iter(cur, env, flags, align_ov, nullptr, &attr);
        uint32_t name_tok = UINT32_MAX;
        uint32_t decl_tid = decl_parse_declarator_iter(cur, env, base_tid, name_tok, false, nullptr, &flags, &align_ov, &attr);
        env.syms[df.sym_id].type_id = decl_tid;
        env.syms[df.sym_id].val     = 0;
        if (df.job_slot != UINT32_MAX) {
            device FuncJob& fj = a.d_raw_jobs[(size_t)df.tu_id * a.max_jobs_per_tu + df.job_slot];
            fj.type_id = decl_tid;
            uint32_t bs = fj.body_start, be = fj.body_end;
            uint32_t tlen = be - bs + 1u;
            if ((env.syms[df.sym_id].linkage == LINK_STATIC || (env.compile_flags & CF_KERNEL_MODEL)) &&
                !env.syms[df.sym_id].is_weak &&
                (tlen == 2u || (tlen == 4u && a.d_ts->d_kind[bs + 1u] == TK_RETURN && a.d_ts->d_kind[bs + 2u] == TK_SEMI))) {
                env.syms[df.sym_id].is_inline_asm = 3u;
            }
        }
    }
}

// ------------------------------------------------------------
// Phase 3B-Init: Parallel SIMDgroup Global Initializer Pass
//   Fast Path A: 1D integer arrays (`[+-]? TK_INT, ...`)
//   Fast Path B: 1D braced struct/array arrays (`{ ... }, ...`)
//   Fallback:    lane 0 runs `emit_global_init`
//   staticTG = 256 bytes.
// ------------------------------------------------------------
struct DeclDeferredInitsArgs {
    device const TokenStreamSoA*     d_ts;
    device const DeferredGlobalInit* d_def_inits;
    device const uint32_t*           d_def_init_cnt;
    device TuEnv*                    d_envs;
    uint32_t                         max_def_inits;
    uint32_t                         _pad;
};

kernel void k_decl_deferred_inits(
    constant DeclDeferredInitsArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    threadgroup uint32_t s_es[32];
    threadgroup uint32_t s_er[32];
    threadgroup uint32_t s_eidx[32];
    threadgroup uint32_t s_batch_n;

    uint32_t n = *a.d_def_init_cnt;
    if (n > a.max_def_inits) n = a.max_def_inits;
    if (bid >= n) return;

    DeferredGlobalInit di = a.d_def_inits[bid];
    device TuEnv& env = a.d_envs[di.tu_id];
    device const TokenStreamSoA& ts = *a.d_ts;
    device const uint8_t* kinds = ts.d_kind;

    if (di.decl_tid < env.max_types) {
        TypeRec vt = env.types[di.decl_tid];
        if (vt.kind == TY_ARRAY && vt.is_complete && vt.base < env.max_types) {
            TypeRec et = env.types[vt.base];
            uint32_t esz = et.size;
            uint32_t lb = di.lbrace;
            uint32_t rb = di.rbrace;

            // Fast Path A: 1D integer arrays (`[+-]? TK_INT, ...`)
            if (ty_is_int(et) && et.kind != TY_BOOL &&
                (esz == 1u || esz == 2u || esz == 4u || esz == 8u) &&
                rb > lb + 32u)
            {
                bool ok = true;
                uint32_t total_elems = 0u;
                for (uint32_t base_p = lb + 1u; base_p < rb; base_p += 32u) {
                    uint32_t pos = base_p + lane;
                    bool in_r = (pos < rb);
                    bool bad = false;
                    bool is_el = false;
                    if (in_r) {
                        uint8_t k = kinds[pos];
                        uint8_t kp = (pos > lb + 1u) ? kinds[pos - 1u] : TK_LBRACE;
                        uint8_t kn = (pos + 1u < rb) ? kinds[pos + 1u] : TK_RBRACE;
                        if (k == TK_INT) {
                            if ((kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                                (kn == TK_COMMA || kn == TK_RBRACE)) {
                                is_el = true;
                            } else bad = true;
                        } else if (k == TK_MINUS || k == TK_PLUS) {
                            if (!((kp == TK_LBRACE || kp == TK_COMMA) && kn == TK_INT)) bad = true;
                        } else if (k == TK_COMMA) {
                            if (kp != TK_INT) bad = true;
                        } else {
                            bad = true;
                        }
                    }
                    if (simd_any(bad)) { ok = false; break; }
                    total_elems += simd_sum(is_el ? 1u : 0u);
                }
                if (ok && total_elems > 0u && total_elems <= vt.array_len) {
                    uint32_t out_idx = 0u;
                    for (uint32_t base_p = lb + 1u; base_p < rb; base_p += 32u) {
                        uint32_t pos = base_p + lane;
                        bool is_el = (pos < rb && kinds[pos] == TK_INT);
                        uint32_t off = simd_prefix_exclusive_sum(is_el ? 1u : 0u);
                        uint32_t cnt = simd_sum(is_el ? 1u : 0u);
                        if (is_el) {
                            uint64_t val = ts.d_val[pos];
                            if (pos > lb + 1u && kinds[pos - 1u] == TK_MINUS) {
                                val = (uint64_t)(-(int64_t)val);
                            }
                            uint32_t doff = di.doff + (out_idx + off) * esz;
                            if (doff + esz <= env.data_cap) {
                                for (uint32_t bi = 0u; bi < esz; bi++) {
                                    env.data[doff + bi] = (uint8_t)((val >> (bi * 8u)) & 0xFFu);
                                }
                            }
                        }
                        out_idx += cnt;
                    }
                    return;
                }
            }

            // Fast Path A2: 2D integer arrays `T[M][N] = { { ints... }, ... }` (all 32 lanes per row!)
            if (et.kind == TY_ARRAY && et.is_complete && et.base < env.max_types &&
                rb > lb + 64u && kinds[lb + 1u] == TK_LBRACE)
            {
                TypeRec et2 = env.types[et.base];
                uint32_t esz2 = et2.size;
                if (ty_is_int(et2) && et2.kind != TY_BOOL &&
                    (esz2 == 1u || esz2 == 2u || esz2 == 4u || esz2 == 8u))
                {
                    uint32_t row_p = lb + 1u;
                    uint32_t row_idx = 0u;
                    bool all_rows_ok = true;
                    while (row_p < rb && row_idx < vt.array_len) {
                        uint32_t row_rb = 0u;
                        uint32_t ok_r = 0u;
                        if (lane == 0u) {
                            if (kinds[row_p] == TK_LBRACE && ts.d_match &&
                                ts.d_match[row_p] != UINT32_MAX && ts.d_match[row_p] < rb) {
                                row_rb = ts.d_match[row_p];
                                ok_r = 1u;
                            }
                        }
                        ok_r = simd_broadcast_first(ok_r);
                        row_rb = simd_broadcast_first(row_rb);
                        if (!ok_r) { all_rows_ok = false; break; }

                        bool row_pure = true;
                        uint32_t row_elems = 0u;
                        for (uint32_t bp = row_p + 1u; bp < row_rb; bp += 32u) {
                            uint32_t pos = bp + lane;
                            bool bad = false;
                            bool is_el = false;
                            if (pos < row_rb) {
                                uint8_t k = kinds[pos];
                                uint8_t kp = (pos > row_p + 1u) ? kinds[pos - 1u] : TK_LBRACE;
                                uint8_t kn = (pos + 1u < row_rb) ? kinds[pos + 1u] : TK_RBRACE;
                                if (k == TK_INT) {
                                    if ((kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                                        (kn == TK_COMMA || kn == TK_RBRACE)) {
                                        is_el = true;
                                    } else bad = true;
                                } else if (k == TK_MINUS || k == TK_PLUS) {
                                    if (!((kp == TK_LBRACE || kp == TK_COMMA) && kn == TK_INT)) bad = true;
                                } else if (k == TK_COMMA) {
                                    if (kp != TK_INT) bad = true;
                                } else {
                                    bad = true;
                                }
                            }
                            if (simd_any(bad)) { row_pure = false; break; }
                            row_elems += simd_sum(is_el ? 1u : 0u);
                        }
                        uint32_t row_base_off = di.doff + row_idx * esz;
                        if (row_pure && row_elems > 0u && row_elems <= et.array_len) {
                            uint32_t out_idx = 0u;
                            for (uint32_t bp = row_p + 1u; bp < row_rb; bp += 32u) {
                                uint32_t pos = bp + lane;
                                bool is_el = (pos < row_rb && kinds[pos] == TK_INT);
                                uint32_t off = simd_prefix_exclusive_sum(is_el ? 1u : 0u);
                                uint32_t cnt = simd_sum(is_el ? 1u : 0u);
                                if (is_el) {
                                    uint64_t val = ts.d_val[pos];
                                    if (pos > row_p + 1u && kinds[pos - 1u] == TK_MINUS) {
                                        val = (uint64_t)(-(int64_t)val);
                                    }
                                    uint32_t doff = row_base_off + (out_idx + off) * esz2;
                                    if (doff + esz2 <= env.data_cap) {
                                        for (uint32_t bi = 0u; bi < esz2; bi++) {
                                            env.data[doff + bi] = (uint8_t)((val >> (bi * 8u)) & 0xFFu);
                                        }
                                    }
                                }
                                out_idx += cnt;
                            }
                        } else {
                            // 32-lane parallel fallback inside this row? Run per-row if not pure
                            all_rows_ok = false;
                            break;
                        }
                        row_idx++;
                        row_p = row_rb + 1u;
                        if (row_p < rb && kinds[row_p] == TK_COMMA) row_p++;
                    }
                    if (all_rows_ok && row_p >= rb) return;
                }
            }

            // Fast Path B: 1D positional braced arrays (`{ ... }, { ... }, ...`)
            if (esz > 0u && rb > lb + 64u && kinds[lb + 1u] == TK_LBRACE) {
                uint32_t ok_b = 0u;
                if (lane == 0u) {
                    uint32_t p = lb + 1u;
                    uint32_t ne = 0u;
                    bool good = true;
                    while (p < rb) {
                        if (kinds[p] != TK_LBRACE) { good = false; break; }
                        uint32_t er = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < rb) ? ts.d_match[p] : UINT32_MAX;
                        if (er == UINT32_MAX) { good = false; break; }
                        ne++;
                        p = er + 1u;
                        if (p < rb && kinds[p] == TK_COMMA) p++;
                    }
                    if (good && ne >= 4u && ne <= vt.array_len) ok_b = 1u;
                }
                ok_b = simd_broadcast_first(ok_b);
                if (ok_b != 0u) {
                    uint32_t p_cur = lb + 1u;
                    uint32_t base_idx = 0u;
                    while (true) {
                        if (lane == 0u) {
                            uint32_t bn = 0u;
                            while (p_cur < rb && bn < 32u) {
                                uint32_t er = ts.d_match[p_cur];
                                s_es[bn] = p_cur;
                                s_er[bn] = er;
                                bn++;
                                p_cur = er + 1u;
                                if (p_cur < rb && kinds[p_cur] == TK_COMMA) p_cur++;
                            }
                            s_batch_n = bn;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint32_t bn = s_batch_n;
                        if (bn == 0u) break;
                        if (lane < bn) {
                            TokCursor ec = make_cursor(&ts, s_es[lane], s_er[lane] + 1u, nullptr);
                            emit_global_init(ec, env, di.doff + (base_idx + lane) * esz, vt.base, di.vsec);
                        }
                        base_idx += bn;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    return;
                }
            }

            // Fast Path C: 1D designated-index braced arrays (`[idx] = { ... }, ...`)
            if (esz > 0u && rb > lb + 64u && kinds[lb + 1u] == TK_LBRACK) {
                uint32_t ok_c = 0u;
                if (lane == 0u) {
                    uint32_t p = lb + 1u;
                    uint32_t ne = 0u;
                    bool good = true;
                    while (p < rb) {
                        if (p + 4u >= rb || kinds[p] != TK_LBRACK || kinds[p + 1u] != TK_INT ||
                            kinds[p + 2u] != TK_RBRACK || kinds[p + 3u] != TK_ASSIGN || kinds[p + 4u] != TK_LBRACE) {
                            good = false; break;
                        }
                        uint64_t idx_v = ts.d_val[p + 1u];
                        if (idx_v >= vt.array_len) { good = false; break; }
                        uint32_t eb = p + 4u;
                        uint32_t er = (ts.d_match && ts.d_match[eb] != UINT32_MAX && ts.d_match[eb] < rb) ? ts.d_match[eb] : UINT32_MAX;
                        if (er == UINT32_MAX) { good = false; break; }
                        ne++;
                        p = er + 1u;
                        if (p < rb && kinds[p] == TK_COMMA) p++;
                    }
                    if (good && ne >= 4u) ok_c = 1u;
                }
                ok_c = simd_broadcast_first(ok_c);
                if (ok_c != 0u) {
                    uint32_t p_cur = lb + 1u;
                    while (true) {
                        if (lane == 0u) {
                            uint32_t bn = 0u;
                            while (p_cur < rb && bn < 32u) {
                                uint32_t eb = p_cur + 4u;
                                uint32_t er = ts.d_match[eb];
                                s_eidx[bn] = (uint32_t)ts.d_val[p_cur + 1u];
                                s_es[bn]   = eb;
                                s_er[bn]   = er;
                                bn++;
                                p_cur = er + 1u;
                                if (p_cur < rb && kinds[p_cur] == TK_COMMA) p_cur++;
                            }
                            s_batch_n = bn;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint32_t bn = s_batch_n;
                        if (bn == 0u) break;
                        if (lane < bn) {
                            TokCursor ec = make_cursor(&ts, s_es[lane], s_er[lane] + 1u, nullptr);
                            emit_global_init(ec, env, di.doff + s_eidx[lane] * esz, vt.base, di.vsec);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    return;
                }
            }
        }
    }

    // General fallback: lane 0 emits initializer
    if (lane == 0u) {
        TokCursor cur = make_cursor(&ts, di.lbrace, di.rbrace + 1u, nullptr);
        emit_global_init(cur, env, di.doff, di.decl_tid, di.vsec);
    }
}

// ------------------------------------------------------------
// Compact FuncJobs + reset sym_hash_ro before Phase 4 IR!
// ------------------------------------------------------------
struct CompactFuncJobsArgs {
    device const FuncJob*  d_raw_jobs;
    device const uint32_t* d_tu_counts;
    device const uint32_t* d_tu_offsets;
    device TuDesc*         d_tus;
    device TuEnv*          d_envs;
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
    if (tid == 0u) {
        a.d_tus[tu].func_start = dst_base;
        a.d_envs[tu].sym_hash_ro = 0u;
    }
    device const FuncJob* src = a.d_raw_jobs + (size_t)tu * a.max_jobs_per_tu;
    for (uint32_t i = tid; i < cnt; i += bsz) {
        uint32_t gidx = dst_base + i;
        FuncJob fj = src[i];
        a.d_flat_jobs[gidx] = fj;
        a.d_sort_keys[gidx] = fj.tok_len;
        a.d_sort_vals[gidx] = gidx;
    }
}

// ------------------------------------------------------------
// Multi-PCH Environment Tagging & Coalesced Cloning Kernels
// ------------------------------------------------------------
struct TagPchEnvOffsetsArgs {
    device TuEnv*          d_pch_envs;
    device FuncJob*        d_pch_raw_jobs;
    device const uint32_t* d_pch_fcnt;
    uint32_t               num_pchs;
    uint32_t               pch_max_jobs;
};

kernel void k_tag_pch_env_offsets(
    constant TagPchEnvOffsetsArgs& a [[buffer(0)]],
    uint k   [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (k >= a.num_pchs) return;
    device TuEnv& env = a.d_pch_envs[k];

    uint32_t ns = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t i = tid; i < ns; i += bsz) {
        if (env.syms[i].name_len > 0u && !(env.syms[i].name_off & 0x80000000u))         env.syms[i].name_off     |= 0x40000000u;
        if (env.syms[i].asm_name_len > 0u && !(env.syms[i].asm_name_off & 0x80000000u)) env.syms[i].asm_name_off |= 0x40000000u;
        if (env.syms[i].alias_len > 0u && !(env.syms[i].alias_off & 0x80000000u))       env.syms[i].alias_off    |= 0x40000000u;
    }
    uint32_t nf = (env.num_fields <= env.max_fields) ? env.num_fields : env.max_fields;
    for (uint32_t i = tid; i < nf; i += bsz) {
        if (env.fields[i].name_len > 0u && !(env.fields[i].name_off & 0x80000000u)) env.fields[i].name_off |= 0x40000000u;
    }
    uint32_t np = (env.num_params <= env.max_params) ? env.num_params : env.max_params;
    for (uint32_t i = tid; i < np; i += bsz) {
        if (env.params[i].name_len > 0u && !(env.params[i].name_off & 0x80000000u)) env.params[i].name_off |= 0x40000000u;
    }
    uint32_t nc = (env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : env.max_custom_secs;
    for (uint32_t i = tid; i < nc; i += bsz) {
        if (env.custom_secs[i].name_len > 0u && !(env.custom_secs[i].name_off & 0x80000000u)) env.custom_secs[i].name_off |= 0x40000000u;
    }
    uint32_t nj = a.d_pch_fcnt[k];
    device FuncJob* jobs = a.d_pch_raw_jobs + (size_t)k * a.pch_max_jobs;
    for (uint32_t i = tid; i < nj; i += bsz) {
        jobs[i].func_flags |= 256u; // FJ_IN_PCH_TS
    }
    if (tid == 0u) {
        env.sym_hash_ro = 0u;
    }
}

struct ClonePchEnvsArgs {
    device const TuEnv*    d_pch_envs;
    device const FuncJob*  d_pch_raw_jobs;
    device const uint32_t* d_pch_fcnt;
    device const int8_t*   d_tu_pch_id;
    device TuEnv*          d_envs;
    device FuncJob*        d_raw_jobs;
    device uint32_t*       d_tu_func_counts;
    uint32_t               pch_max_jobs;
    uint32_t               max_jobs_per_tu;
    uint32_t               num_tus;
    uint32_t               _pad;
};

static inline void block_zero_u128(device uint8_t* dst, size_t off, size_t end, uint32_t tid, uint32_t bsz) {
    if (off >= end) return;
    uintptr_t addr0 = (uintptr_t)(dst + off);
    size_t head = (16u - (addr0 & 15u)) & 15u;
    size_t p_vec = off + head;
    if (p_vec > end) p_vec = end;
    for (size_t p = off + tid; p < p_vec; p += bsz) dst[p] = 0u;
    size_t rem = end - p_vec;
    size_t n16 = rem >> 4;
    device uint4* vdst = (device uint4*)(dst + p_vec);
    uint4 z = uint4(0u, 0u, 0u, 0u);
    for (size_t i = tid; i < n16; i += bsz) vdst[i] = z;
    size_t tail = p_vec + (n16 << 4);
    for (size_t p = tail + tid; p < end; p += bsz) dst[p] = 0u;
}

static inline void block_copy_u128(device uint8_t* dst, device const uint8_t* src, size_t nbytes, uint32_t tid, uint32_t bsz) {
    if (nbytes == 0u) return;
    uintptr_t align = ((uintptr_t)dst) | ((uintptr_t)src);
    if ((align & 15u) == 0u) {
        size_t n16 = nbytes >> 4;
        device uint4* vdst = (device uint4*)dst;
        device const uint4* vsrc = (device const uint4*)src;
        for (size_t i = tid; i < n16; i += bsz) vdst[i] = vsrc[i];
        size_t tail = n16 << 4;
        for (size_t p = tail + tid; p < nbytes; p += bsz) dst[p] = src[p];
    } else if ((align & 3u) == 0u) {
        size_t n4 = nbytes >> 2;
        device uint32_t* wdst = (device uint32_t*)dst;
        device const uint32_t* wsrc = (device const uint32_t*)src;
        for (size_t i = tid; i < n4; i += bsz) wdst[i] = wsrc[i];
        size_t tail = n4 << 2;
        for (size_t p = tail + tid; p < nbytes; p += bsz) dst[p] = src[p];
    } else {
        for (size_t p = tid; p < nbytes; p += bsz) dst[p] = src[p];
    }
}

kernel void k_clone_pch_envs(
    constant ClonePchEnvsArgs& a [[buffer(0)]],
    uint tu  [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (tu >= a.num_tus) return;
    int8_t pid = a.d_tu_pch_id[tu];
    device TuEnv& dst = a.d_envs[tu];

    if (pid < 0) {
        int4 neg1 = int4(-1, -1, -1, -1);
        uint32_t nh4 = TU_SYM_HASH_CAP >> 2;
        device int4* dsh4 = (device int4*)dst.sym_hash;
        device int4* dth4 = (device int4*)dst.tag_hash;
        for (uint32_t i = tid; i < nh4; i += bsz) {
            dsh4[i] = neg1;
            dth4[i] = neg1;
        }
        block_zero_u128((device uint8_t*)dst.syms, 0u, (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);
        block_zero_u128(dst.data, 0u, (size_t)dst.data_cap, tid, bsz);
        if (tid == 0u) a.d_tu_func_counts[tu] = 0u;
        return;
    }

    device const TuEnv& src = a.d_pch_envs[(uint32_t)pid];
    uint32_t nt = (src.num_types  < dst.max_types)  ? src.num_types  : dst.max_types;
    uint32_t nf = (src.num_fields < dst.max_fields) ? src.num_fields : dst.max_fields;
    uint32_t np = (src.num_params < dst.max_params) ? src.num_params : dst.max_params;
    uint32_t ns = (src.num_syms   < dst.max_syms)   ? src.num_syms   : dst.max_syms;
    block_copy_u128((device uint8_t*)dst.types,  (device const uint8_t*)src.types,  (size_t)nt * sizeof(TypeRec),      tid, bsz);
    block_copy_u128((device uint8_t*)dst.fields, (device const uint8_t*)src.fields, (size_t)nf * sizeof(FieldRec),     tid, bsz);
    block_copy_u128((device uint8_t*)dst.params, (device const uint8_t*)src.params, (size_t)np * sizeof(FuncParamRec), tid, bsz);
    block_copy_u128((device uint8_t*)dst.syms,   (device const uint8_t*)src.syms,   (size_t)ns * sizeof(SymRec),       tid, bsz);
    block_zero_u128((device uint8_t*)dst.syms,   (size_t)ns * sizeof(SymRec), (size_t)dst.max_syms * sizeof(SymRec),   tid, bsz);

    block_copy_u128((device uint8_t*)dst.sym_hash, (device const uint8_t*)src.sym_hash, (size_t)TU_SYM_HASH_CAP * sizeof(int32_t), tid, bsz);
    block_copy_u128((device uint8_t*)dst.tag_hash, (device const uint8_t*)src.tag_hash, (size_t)TU_SYM_HASH_CAP * sizeof(int32_t), tid, bsz);

    uint32_t rsz = (src.rodata_size <= dst.rodata_cap) ? src.rodata_size : dst.rodata_cap;
    block_copy_u128(dst.rodata, src.rodata, (size_t)rsz, tid, bsz);
    uint32_t dsz = (src.data_size <= dst.data_cap) ? src.data_size : dst.data_cap;
    block_copy_u128(dst.data, src.data, (size_t)dsz, tid, bsz);
    block_zero_u128(dst.data, (size_t)dsz, (size_t)dst.data_cap, tid, bsz);
    uint32_t ndr = (src.num_data_relocs <= dst.max_data_relocs) ? src.num_data_relocs : dst.max_data_relocs;
    block_copy_u128((device uint8_t*)dst.data_relocs, (device const uint8_t*)src.data_relocs, (size_t)ndr * sizeof(RelocRec), tid, bsz);
    uint32_t ssz = (src.synth_used <= dst.synth_cap) ? src.synth_used : dst.synth_cap;
    block_copy_u128((device uint8_t*)dst.synth_names, (device const uint8_t*)src.synth_names, (size_t)ssz, tid, bsz);
    uint32_t ncs = (src.num_custom_secs <= dst.max_custom_secs) ? src.num_custom_secs : dst.max_custom_secs;
    for (uint32_t i = tid; i < ncs; i += bsz) dst.custom_secs[i] = src.custom_secs[i];
    uint32_t ncd = (src.num_cdata_items <= dst.max_cdata_items) ? src.num_cdata_items : dst.max_cdata_items;
    for (uint32_t i = tid; i < ncd; i += bsz) dst.cdata_items[i] = src.cdata_items[i];
    uint32_t asz = (src.asm_text_used <= dst.asm_text_cap) ? src.asm_text_used : dst.asm_text_cap;
    block_copy_u128((device uint8_t*)dst.asm_text, (device const uint8_t*)src.asm_text, (size_t)asz, tid, bsz);

    uint32_t nj = a.d_pch_fcnt[(uint32_t)pid];
    if (nj > a.max_jobs_per_tu) nj = a.max_jobs_per_tu;
    device const FuncJob* sj = a.d_pch_raw_jobs + (size_t)((uint32_t)pid) * a.pch_max_jobs;
    device FuncJob*       dj = a.d_raw_jobs     + (size_t)tu * a.max_jobs_per_tu;
    for (uint32_t i = tid; i < nj; i += bsz) {
        FuncJob fj = sj[i];
        fj.tu_id = tu;
        dj[i] = fj;
    }

    if (tid == 0u) {
        dst.num_types       = nt;
        dst.num_fields      = nf;
        dst.num_params      = np;
        dst.num_syms        = ns;
        dst.rodata_size     = rsz;
        dst.data_size       = dsz;
        dst.bss_size        = src.bss_size;
        dst.num_data_relocs = ndr;
        dst.synth_used      = ssz;
        dst.num_custom_secs = ncs;
        dst.num_cdata_items = ncd;
        dst.asm_text_used   = asz;
        dst.num_top_asms    = src.num_top_asms;
        for (uint32_t i = 0u; i < src.num_top_asms && i < 64u; i++) {
            dst.top_asm_offs[i] = src.top_asm_offs[i];
            dst.top_asm_lens[i] = src.top_asm_lens[i];
        }
        dst.has_real_asm = src.has_real_asm;
        dst.pack_align   = src.pack_align;
        dst.pack_sp      = src.pack_sp;
        for (uint32_t i = 0u; i < 8u; i++) dst.pack_stk[i] = src.pack_stk[i];
        dst.sym_hash_ro  = 0u;
        a.d_tu_func_counts[tu] = nj;
    }
}
