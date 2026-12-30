#pragma once
#include "gpu_ir.metal.h"

// ============================================================
// Shared Intra-Function Parallel Split Planner & IR Stitcher (Metal)
// Used by BOTH arch_d.metal (x86-64 ELF64) and arch_d_arm64.metal (ARM64 Mach-O)
// ZERO recursion, ZERO `double`.
// ============================================================

inline bool par_is_possible_decl_start(
    device const uint8_t* kinds, uint32_t p, uint32_t end)
{
    if (p >= end) return false;
    uint8_t k = kinds[p];
    switch (k) {
        case TK_AUTO: case TK_AUTO_TYPE: case TK_BOOL: case TK_CHAR_KW:
        case TK_CONST: case TK_DOUBLE: case TK_ENUM: case TK_EXTERN:
        case TK_FLOAT_KW: case TK_FLOAT32: case TK_FLOAT64:
        case TK_FLOAT32X: case TK_FLOAT64X: case TK_INLINE:
        case TK_INT_KW: case TK_INT128: case TK_LONG: case TK_REGISTER:
        case TK_RESTRICT: case TK_SHORT: case TK_SIGNED: case TK_STATIC:
        case TK_STRUCT: case TK_THREAD: case TK_TYPEDEF: case TK_TYPEOF:
        case TK_UNION: case TK_UNSIGNED: case TK_VOID: case TK_VOLATILE:
        case TK_ALIGNAS: case TK_BUILTIN_VA_LIST:
            return true;
        case TK_IDENT:
            if (p + 1u < end) {
                uint8_t k1 = kinds[p + 1u];
                if (k1 == TK_IDENT || k1 == TK_STAR || k1 == TK_CONST ||
                    k1 == TK_VOLATILE || k1 == TK_RESTRICT) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

// Zero-recursion bracket matcher: O(1) via match[] for `{`, linear scan (skipping `{}` in O(1)) for `(` / `[`.
inline uint32_t par_find_match(
    device const uint8_t* kinds,
    device const uint32_t* match,
    uint32_t p,
    uint32_t end)
{
    if (p >= end) return UINT32_MAX;
    uint8_t open_k = kinds[p];
    if (open_k == TK_LBRACE) {
        uint32_t m = match[p];
        return (m != UINT32_MAX && m < end) ? m : UINT32_MAX;
    }
    uint8_t close_k = (open_k == TK_LPAREN) ? TK_RPAREN : (open_k == TK_LBRACK) ? TK_RBRACK : 0u;
    if (close_k == 0u) return UINT32_MAX;
    int32_t depth = 1;
    for (uint32_t i = p + 1u; i < end; ) {
        uint8_t k = kinds[i];
        if (k == TK_LBRACE) {
            uint32_t m = match[i];
            if (m == UINT32_MAX || m >= end) return UINT32_MAX;
            i = m + 1u;
            continue;
        }
        if (k == open_k) depth++;
        else if (k == close_k) {
            depth--;
            if (depth == 0) return i;
        }
        i++;
    }
    return UINT32_MAX;
}

// 100% iterative C statement advancer using par_find_match.
inline bool par_advance_stmt(
    device const uint8_t* kinds,
    device const uint32_t* match,
    thread uint32_t& p,
    uint32_t end)
{
    // 0 = done after stmt, 1 = waiting for optional `else`, 2 = `do` waiting for `while (...) ;`
    uint8_t stk[64];
    uint32_t sp = 0u;
    uint32_t guard = 0u;

    while (guard++ < 4096u) {
        if (p >= end) return false;
        // Skip labels
        while (p + 1u < end && kinds[p] == TK_IDENT && kinds[p + 1u] == TK_COLON) {
            p += 2u;
            if (p >= end) return false;
        }
        uint8_t k = kinds[p];
        if (k == TK_IF) {
            p++;
            if (p >= end || kinds[p] != TK_LPAREN) return false;
            uint32_t rp = par_find_match(kinds, match, p, end);
            if (rp == UINT32_MAX || rp >= end) return false;
            p = rp + 1u;
            if (sp >= 64u) return false;
            stk[sp++] = 1u;
            continue;
        }
        if (k == TK_FOR || k == TK_WHILE || k == TK_SWITCH) {
            p++;
            if (p >= end || kinds[p] != TK_LPAREN) return false;
            uint32_t rp = par_find_match(kinds, match, p, end);
            if (rp == UINT32_MAX || rp >= end) return false;
            p = rp + 1u;
            if (sp >= 64u) return false;
            stk[sp++] = 0u;
            continue;
        }
        if (k == TK_DO) {
            p++;
            if (sp >= 64u) return false;
            stk[sp++] = 2u;
            continue;
        }
        // Leaf statement: compound block `{ ... }` or simple statement ending at `;`
        if (k == TK_LBRACE) {
            uint32_t rb = match[p];
            if (rb == UINT32_MAX || rb >= end) return false;
            p = rb + 1u;
        } else {
            while (p < end) {
                uint8_t sk = kinds[p];
                if (sk == TK_LPAREN || sk == TK_LBRACK || sk == TK_LBRACE) {
                    uint32_t m = par_find_match(kinds, match, p, end);
                    if (m == UINT32_MAX || m >= end) return false;
                    p = m + 1u;
                    continue;
                }
                if (sk == TK_SEMI) { p++; break; }
                p++;
            }
        }
        // Unwind waiting control structures
        bool need_more = false;
        while (sp > 0u) {
            uint8_t top = stk[--sp];
            if (top == 1u && p < end && kinds[p] == TK_ELSE) {
                p++;
                need_more = true;
                break;
            }
            if (top == 2u) {
                if (p >= end || kinds[p] != TK_WHILE) return false;
                p++;
                if (p >= end || kinds[p] != TK_LPAREN) return false;
                uint32_t rp = par_find_match(kinds, match, p, end);
                if (rp == UINT32_MAX || rp >= end) return false;
                p = rp + 1u;
                if (p < end && kinds[p] == TK_SEMI) p++;
            }
        }
        if (!need_more) return true;
    }
    return false;
}

struct ParPlanArgs {
    device const TokenStreamSoA* d_ts;
    device const TokenStreamSoA* d_pch_ts;
    device const FuncJob*        d_jobs;
    device const uint32_t*       d_sorted_job_idx;
    device ParFuncDesc*          d_par_funcs;
    device ParChunkResult*       d_par_chunks;
    device uint32_t*             d_job_par_id;
    device uint32_t*             d_par_ctrl; // [0]=n_par_funcs [1]=n_par_chunks [2]=sw [3]=if [4]=seq [5]=n_fb
    uint32_t                     cand_n;
    uint32_t                     par_min_toks;
    uint32_t                     par_min_region;
    uint32_t                     max_par_chunks;
};

kernel void k_par_plan_splits(
    constant ParPlanArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup uint32_t s_cs[1024];
    threadgroup uint32_t s_ce[1024];
    threadgroup uint32_t s_if_cs[512];
    threadgroup uint32_t s_if_ce[512];
    threadgroup uint8_t  s_fl[1024];

    if (tid != 0u || bid >= a.cand_n) return;

    uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[bid] : bid;
    FuncJob fj = a.d_jobs[jid];
    if (fj.tok_len < a.par_min_toks) return;

    device const TokenStreamSoA* fts = ((fj.func_flags & 256u) != 0u && a.d_pch_ts && a.d_pch_ts->d_kind)
                                       ? a.d_pch_ts : a.d_ts;
    device const uint8_t*  kinds = fts->d_kind;
    device const uint32_t* match = fts->d_match;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;
    if (!match || bs + 2u >= be || kinds[bs] != TK_LBRACE || kinds[be] != TK_RBRACE) return;

    uint8_t  mode = PAR_NONE;
    uint32_t split_lb = bs, split_rb = be;
    uint32_t seq_s = 0u, seq_e = 0u;
    uint32_t num_chunks = 0u;
    uint32_t c_starts[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t c_ends[PAR_MAX_CHUNKS_PER_FUNC];

    auto partition_items = [&](threadgroup const uint32_t* cs, threadgroup const uint32_t* ce,
                               uint32_t n_items, uint32_t total_span) -> uint32_t {
        if (n_items < 2u || total_span < a.par_min_region) return 0u;
        uint32_t k_tgt = total_span / PAR_TARGET_CHUNK_TOKS;
        if (k_tgt < 2u) k_tgt = 2u;
        if (k_tgt > PAR_MAX_CHUNKS_PER_FUNC) k_tgt = PAR_MAX_CHUNKS_PER_FUNC;
        if (k_tgt > n_items) k_tgt = n_items;
        uint32_t tgt_sz = (total_span + k_tgt - 1u) / k_tgt;
        uint32_t nc = 0u, i = 0u;
        while (i < n_items && nc < PAR_MAX_CHUNKS_PER_FUNC) {
            uint32_t st = cs[i];
            uint32_t en = ce[i];
            if (nc + 1u == PAR_MAX_CHUNKS_PER_FUNC) {
                c_starts[nc] = st;
                c_ends[nc]   = ce[n_items - 1u];
                nc++;
                break;
            }
            i++;
            while (i < n_items && (en - st) < tgt_sz) {
                if (nc == 0u && i + 1u == n_items && (en - st) >= 256u) break;
                en = ce[i];
                i++;
            }
            c_starts[nc] = st;
            c_ends[nc]   = en;
            nc++;
        }
        return nc;
    };

    auto try_seq_block = [&](uint32_t blk_lb, uint32_t blk_rb, bool allow_ifchain) -> bool {
        uint32_t n_stmts = 0u;
        uint32_t p = blk_lb + 1u;
        bool ok_walk = true;
        uint32_t big_if_s = 0u, big_if_e = 0u, big_if_len = 0u;
        while (p < blk_rb && n_stmts < 1024u) {
            uint32_t st = p;
            uint8_t k0 = kinds[st];
            bool starts_lbl = (st + 1u < blk_rb && k0 == TK_IDENT && kinds[st + 1u] == TK_COLON);
            uint32_t q = st;
            while (q + 1u < blk_rb && kinds[q] == TK_IDENT && kinds[q + 1u] == TK_COLON) q += 2u;
            uint8_t k_after = (q < blk_rb) ? kinds[q] : TK_EOF;
            // Never split a switch body as PAR_SEQ or PAR_IFCHAIN!
            if (k0 == TK_CASE || k0 == TK_DEFAULT || k_after == TK_CASE || k_after == TK_DEFAULT) {
                return false;
            }
            bool mdecl = (q < blk_rb) && par_is_possible_decl_start(kinds, q, blk_rb);
            bool is_term = (k_after == TK_RETURN || k_after == TK_GOTO || k_after == TK_BREAK || k_after == TK_CONTINUE);
            if (!par_advance_stmt(kinds, match, p, blk_rb) || p <= st) { ok_walk = false; break; }
            s_cs[n_stmts] = st;
            s_ce[n_stmts] = p;
            s_fl[n_stmts] = uint8_t((mdecl ? 1u : 0u) | (is_term ? 2u : 0u) | (starts_lbl ? 4u : 0u));
            n_stmts++;
            if (allow_ifchain && !starts_lbl && k_after == TK_IF && (p - st) > big_if_len) {
                big_if_len = p - st;
                big_if_s   = st;
                big_if_e   = p;
            }
        }
        if (!ok_walk) return false;

        if (allow_ifchain && big_if_len >= a.par_min_region && big_if_len * 2u >= fj.tok_len) {
            uint32_t n_arms = 0u;
            uint32_t ip = big_if_s;
            bool ok_if = true;
            while (ip < big_if_e && kinds[ip] == TK_IF && n_arms < 512u) {
                uint32_t a_if = ip++;
                if (ip >= big_if_e || kinds[ip] != TK_LPAREN) { ok_if = false; break; }
                uint32_t rp = par_find_match(kinds, match, ip, big_if_e);
                if (rp == UINT32_MAX || rp >= big_if_e) { ok_if = false; break; }
                ip = rp + 1u;
                if (!par_advance_stmt(kinds, match, ip, big_if_e)) { ok_if = false; break; }
                s_if_cs[n_arms] = a_if;
                s_if_ce[n_arms] = ip;
                n_arms++;
                if (ip < big_if_e && kinds[ip] == TK_ELSE) {
                    if (ip + 1u < big_if_e && kinds[ip + 1u] == TK_IF) {
                        ip++;
                        continue;
                    }
                    s_if_ce[n_arms - 1u] = big_if_e;
                    ip = big_if_e;
                    break;
                }
                break;
            }
            if (ok_if && n_arms >= 3u) {
                uint32_t nc = partition_items(s_if_cs, s_if_ce, n_arms, big_if_len);
                if (nc >= 2u) {
                    mode       = PAR_IFCHAIN;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = big_if_s;
                    seq_e      = big_if_e;
                    num_chunks = nc;
                    return true;
                }
            }
        }

        if (n_stmts >= 2u) {
            uint32_t best_r0 = 0u, best_r1 = 0u, best_rlen = 0u;
            uint32_t cur_r0 = 0u;
            for (uint32_t i = 0u; i <= n_stmts; i++) {
                bool split_here = (i == n_stmts) || ((s_fl[i] & 1u) != 0u);
                if (!split_here && i > cur_r0 && (s_fl[i - 1u] & 2u) && !(s_fl[i] & 4u)) split_here = true;
                if (split_here) {
                    if (i > cur_r0 + 1u) {
                        uint32_t rlen = s_ce[i - 1u] - s_cs[cur_r0];
                        if (rlen > best_rlen) { best_rlen = rlen; best_r0 = cur_r0; best_r1 = i; }
                    }
                    cur_r0 = (i < n_stmts && (s_fl[i] & 1u)) ? (i + 1u) : i;
                }
            }
            if (best_rlen >= a.par_min_region && best_rlen * 3u >= fj.tok_len && (best_r1 - best_r0) >= 2u) {
                uint32_t m = best_r1 - best_r0;
                for (uint32_t i = 0u; i < m; i++) {
                    s_cs[i] = s_cs[best_r0 + i];
                    s_ce[i] = s_ce[best_r0 + i];
                }
                uint32_t nc = partition_items(s_cs, s_ce, m, best_rlen);
                if (nc >= 2u) {
                    mode       = PAR_SEQ;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = s_cs[0];
                    seq_e      = s_ce[m - 1u];
                    num_chunks = nc;
                    return true;
                }
            }
        }
        return false;
    };

    // Priority 1: giant switch (...) { ... } & giant loop { ... }
    uint32_t best_sw_lb = 0u, best_sw_rb = 0u, best_sw_len = 0u;
    uint32_t best_lp_lb = 0u, best_lp_rb = 0u, best_lp_len = 0u;
    for (uint32_t p = bs + 1u; p < be; ) {
        uint8_t k = kinds[p];
        if (k == TK_ASSIGN && p + 1u < be && kinds[p + 1u] == TK_LBRACE) {
            uint32_t rb = match[p + 1u];
            if (rb != UINT32_MAX && rb < be) { p = rb + 1u; continue; }
        }
        if (k == TK_SWITCH && p + 2u < be && kinds[p + 1u] == TK_LPAREN) {
            uint32_t rp = par_find_match(kinds, match, p + 1u, be);
            if (rp != UINT32_MAX && rp + 1u < be && kinds[rp + 1u] == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = match[lb];
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t sl = rb - lb;
                    if (sl > best_sw_len) {
                        best_sw_len = sl; best_sw_lb = lb; best_sw_rb = rb;
                        if (sl * 2u >= fj.tok_len) break;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if ((k == TK_FOR || k == TK_WHILE) && p + 2u < be && kinds[p + 1u] == TK_LPAREN) {
            uint32_t rp = par_find_match(kinds, match, p + 1u, be);
            if (rp != UINT32_MAX && rp + 1u < be && kinds[rp + 1u] == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = match[lb];
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t ll = rb - lb;
                    if (ll > best_lp_len) { best_lp_len = ll; best_lp_lb = lb; best_lp_rb = rb; }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if (k == TK_DO && p + 1u < be && kinds[p + 1u] == TK_LBRACE) {
            uint32_t lb = p + 1u;
            uint32_t rb = match[lb];
            if (rb != UINT32_MAX && rb < be) {
                uint32_t ll = rb - lb;
                if (ll > best_lp_len) { best_lp_len = ll; best_lp_lb = lb; best_lp_rb = rb; }
            }
        }
        if (k == TK_LPAREN || k == TK_LBRACK) {
            uint32_t m = par_find_match(kinds, match, p, be);
            if (m != UINT32_MAX && m < be) { p = m + 1u; continue; }
        }
        p++;
    }

    if (best_sw_len >= a.par_min_region && best_sw_len * 2u >= fj.tok_len) {
        uint32_t n_arms = 0u;
        uint32_t p = best_sw_lb + 1u;
        bool prev_was_case_colon = false;
        while (p < best_sw_rb) {
            uint8_t k = kinds[p];
            if (k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK) {
                uint32_t m = par_find_match(kinds, match, p, best_sw_rb);
                if (m == UINT32_MAX || m >= best_sw_rb) { n_arms = 0u; break; }
                p = m + 1u;
                prev_was_case_colon = false;
                continue;
            }
            if (k == TK_CASE || k == TK_DEFAULT) {
                if (!prev_was_case_colon && n_arms < 1024u) s_cs[n_arms++] = p;
                p++;
                while (p < best_sw_rb) {
                    uint8_t ck = kinds[p];
                    if (ck == TK_LPAREN || ck == TK_LBRACK) {
                        uint32_t m = par_find_match(kinds, match, p, best_sw_rb);
                        if (m == UINT32_MAX || m >= best_sw_rb) { p = best_sw_rb; break; }
                        p = m + 1u;
                        continue;
                    }
                    if (ck == TK_COLON) { p++; break; }
                    p++;
                }
                prev_was_case_colon = true;
                continue;
            }
            prev_was_case_colon = false;
            p++;
        }
        if (n_arms >= 2u && s_cs[0] == best_sw_lb + 1u) {
            for (uint32_t i = 0u; i < n_arms; i++) {
                s_ce[i] = (i + 1u < n_arms) ? s_cs[i + 1u] : best_sw_rb;
            }
            uint32_t nc = partition_items(s_cs, s_ce, n_arms, best_sw_rb - s_cs[0]);
            if (nc >= 2u) {
                mode       = PAR_SWITCH;
                split_lb   = best_sw_lb;
                split_rb   = best_sw_rb;
                seq_s      = s_cs[0];
                seq_e      = best_sw_rb;
                num_chunks = nc;
            }
        }
    }

    if (mode == PAR_NONE) try_seq_block(bs, be, true);
    if (mode == PAR_NONE && best_lp_len >= a.par_min_region && best_lp_len * 2u >= fj.tok_len) {
        try_seq_block(best_lp_lb, best_lp_rb, true);
    }

    if (mode == PAR_NONE) {
        uint32_t cur_lb = bs, cur_rb = be;
        for (int peel = 0; peel < 4 && mode == PAR_NONE; peel++) {
            uint32_t sub_lb = 0u, sub_rb = 0u, sub_len = 0u;
            uint32_t p = cur_lb + 1u;
            while (p < cur_rb) {
                uint8_t k = kinds[p];
                if (k == TK_ASSIGN && p + 1u < cur_rb && kinds[p + 1u] == TK_LBRACE) {
                    uint32_t m = match[p + 1u];
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LPAREN || k == TK_LBRACK) {
                    uint32_t m = par_find_match(kinds, match, p, cur_rb);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LBRACE) {
                    uint32_t m = match[p];
                    if (m != UINT32_MAX && m < cur_rb) {
                        uint32_t sl = m - p;
                        if (sl > sub_len) { sub_len = sl; sub_lb = p; sub_rb = m; }
                        p = m + 1u;
                        continue;
                    }
                }
                p++;
            }
            if (sub_len < a.par_min_region || sub_len * 2u < fj.tok_len) break;
            if (try_seq_block(sub_lb, sub_rb, true)) break;
            cur_lb = sub_lb; cur_rb = sub_rb;
        }
    }

    if (mode == PAR_NONE || num_chunks < 2u) return;

    uint32_t pfid = atomicAdd(&a.d_par_ctrl[0], 1u);
    if (pfid >= PAR_MAX_FUNCS) return;
    uint32_t cbase = atomicAdd(&a.d_par_ctrl[1], num_chunks);
    if (cbase + num_chunks > a.max_par_chunks) {
        a.d_par_funcs[pfid].jid = jid;
        a.d_par_funcs[pfid].mode = PAR_NONE;
        a.d_par_funcs[pfid].num_chunks = 0u;
        a.d_par_funcs[pfid].chunk_base = 0u;
        a.d_par_funcs[pfid].skel_ok = 0u;
        a.d_job_par_id[jid] = pfid;
        return;
    }

    if (mode == PAR_SWITCH) atomicAdd(&a.d_par_ctrl[2], 1u);
    else if (mode == PAR_IFCHAIN) atomicAdd(&a.d_par_ctrl[3], 1u);
    else atomicAdd(&a.d_par_ctrl[4], 1u);

    device ParFuncDesc& pd = a.d_par_funcs[pfid];
    pd.jid            = jid;
    pd.mode           = mode;
    pd.has_outer_loop = 0u;
    pd.pad0           = 0u;
    pd.pad1           = 0u;
    pd.split_lbrace   = split_lb;
    pd.split_rbrace   = split_rb;
    pd.seq_start_tok  = seq_s;
    pd.seq_end_tok    = seq_e;
    pd.num_chunks     = num_chunks;
    pd.chunk_base     = cbase;
    pd.skel_ok        = 0u;
    pd.skel_cont_pos  = UINT32_MAX;
    pd.skel_brk_pos   = UINT32_MAX;
    for (uint32_t c = 0u; c < num_chunks; c++) {
        pd.chunk_start[c] = c_starts[c];
        pd.chunk_end[c]   = c_ends[c];
        device ParChunkResult& cr = a.d_par_chunks[cbase + c];
        cr.par_fid    = pfid;
        cr.chunk_idx  = c;
        cr.tok_start  = c_starts[c];
        cr.tok_end    = c_ends[c];
        cr.ir_off     = 0u;
        cr.ir_len     = 0u;
        cr.abort_flag = 0u;
        cr.err_code   = 0;
    }
    a.d_job_par_id[jid] = pfid;
}

struct ParStitchArgs {
    device const char*           d_src;
    device const TuEnv*          d_envs;
    device FuncJob*              d_jobs;
    device IrOp*                 d_ir_arena;
    device uint32_t*             d_ir_bump;
    device IrFuncMeta*           d_meta;
    device const ParFuncDesc*    d_par_funcs;
    device const ParChunkResult* d_par_chunks;
    device uint32_t*             d_fallback_jids;
    device uint32_t*             d_fallback_cnt;
    uint32_t                     n_par_funcs;
    uint32_t                     ir_arena_cap;
};

kernel void k_par_stitch(
    constant ParStitchArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    if (bid >= a.n_par_funcs) return;
    device const ParFuncDesc& pd = a.d_par_funcs[bid];
    uint32_t jid = pd.jid;

    threadgroup uint32_t s_ok;
    threadgroup uint32_t s_chunk_base[PAR_MAX_CHUNKS_PER_FUNC];
    threadgroup uint32_t s_j_after_body;
    threadgroup uint32_t s_disp_pos;
    threadgroup uint32_t s_suffix_base;
    threadgroup uint32_t s_suffix_len;
    threadgroup uint32_t s_final_len;
    threadgroup int32_t  s_suffix_delta;
    threadgroup int32_t  s_max_frame;
    threadgroup uint32_t s_final_ir_off;
    threadgroup int32_t  s_final_default_pos;
    threadgroup uint32_t s_jt_use;
    threadgroup int64_t  s_jt_min;
    threadgroup uint32_t s_jt_span;

    if (tid == 0u) {
        s_ok = 0u;
        if (!pd.skel_ok) {
            if (a.d_jobs[jid].error_code != 0) {
                uint32_t fi = atomicAdd(a.d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) a.d_fallback_jids[fi] = jid;
            }
        } else {
            bool all_ok = true;
            uint32_t cur_pos = pd.hole_ir_pos;
            int32_t max_fr = pd.skel_frame_used;
            int32_t def_pos = -1;
            uint32_t disp_ops = 0u;
            bool has_range = false;
            uint32_t non_def_cnt = 0u;
            int64_t min_val = 0ll, max_val = 0ll;

            for (uint32_t c = 0u; c < pd.num_chunks; c++) {
                device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
                if (cr.abort_flag != 0u || cr.err_code != 0) { all_ok = false; break; }
                s_chunk_base[c] = cur_pos;
                if (pd.mode == PAR_SWITCH) {
                    if (cr.default_pos >= 0) def_pos = (int32_t)(cur_pos + (uint32_t)cr.default_pos);
                    for (uint32_t i = 0u; i < cr.num_cases; i++) {
                        SwitchCaseRec sc_rec = cr.cases[i];
                        if (sc_rec.is_default) continue;
                        if (sc_rec.is_range) {
                            has_range = true;
                            disp_ops += 6u;
                        } else {
                            if (non_def_cnt == 0u) { min_val = max_val = sc_rec.val; }
                            else {
                                if (sc_rec.val < min_val) min_val = sc_rec.val;
                                if (sc_rec.val > max_val) max_val = sc_rec.val;
                            }
                            non_def_cnt++;
                            bool fits_i32 = (sc_rec.val >= -2147483648ll && sc_rec.val <= 2147483647ll);
                            disp_ops += fits_i32 ? 2u : 3u;
                        }
                    }
                }
                cur_pos += cr.ir_len;
                if (cr.frame_used > max_fr) max_fr = cr.frame_used;
            }

            if (all_ok) {
                uint32_t after_chunks = cur_pos;
                s_jt_use = 0u;
                s_jt_min = 0ll;
                s_jt_span = 0u;
                if (pd.mode == PAR_SWITCH) {
                    s_j_after_body = after_chunks;
                    s_disp_pos     = after_chunks + 1u;
                    bool use_jt = (!has_range && non_def_cnt >= 8u &&
                                   min_val >= -2147483648ll && max_val <= 2147483647ll &&
                                   (max_val - min_val) >= 0ll && (max_val - min_val) < 512ll &&
                                   (uint64_t)(max_val - min_val + 1ll) <= (uint64_t)non_def_cnt * 4ull);
                    uint32_t total_disp = 0u;
                    if (use_jt) {
                        uint32_t span = (uint32_t)(max_val - min_val + 1ll);
                        s_jt_use = 1u;
                        s_jt_min = min_val;
                        s_jt_span = span;
                        total_disp = 1u + (min_val != 0ll ? 1u : 0u) + 3u + span;
                    } else {
                        total_disp = 1u + disp_ops + ((def_pos >= 0) ? 1u : 0u);
                    }
                    s_suffix_base  = s_disp_pos + total_disp;
                } else {
                    s_j_after_body = UINT32_MAX;
                    s_disp_pos     = UINT32_MAX;
                    s_suffix_base  = after_chunks;
                }
                s_suffix_len        = (pd.skel_ir_len >= pd.suffix_skel_pos) ? (pd.skel_ir_len - pd.suffix_skel_pos) : 0u;
                s_final_len         = s_suffix_base + s_suffix_len;
                s_suffix_delta      = (int32_t)s_suffix_base - (int32_t)pd.suffix_skel_pos;
                s_max_frame         = max_fr;
                s_final_default_pos = def_pos;

                uint32_t foff = atomicAdd(a.d_ir_bump, s_final_len);
                if (foff + s_final_len <= a.ir_arena_cap) {
                    s_final_ir_off = foff;
                    s_ok = 1u;
                } else {
                    all_ok = false;
                }
            }

            if (!all_ok) {
                uint32_t fi = atomicAdd(a.d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) a.d_fallback_jids[fi] = jid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!s_ok) return;

    device const IrOp* skel_ops = a.d_ir_arena + pd.skel_ir_off;
    device IrOp* dst = a.d_ir_arena + s_final_ir_off;

    // 1. Copy prefix [0 .. hole_ir_pos)
    for (uint32_t i = tid; i < pd.hole_ir_pos; i += bsz) {
        IrOp o = skel_ops[i];
        if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = uint64_t(int64_t(o.imm) + int64_t(s_suffix_delta));
        }
        dst[i] = o;
    }

    // 2. Copy suffix [suffix_skel_pos .. skel_ir_len)
    for (uint32_t i = tid; i < s_suffix_len; i += bsz) {
        IrOp o = skel_ops[pd.suffix_skel_pos + i];
        if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = uint64_t(int64_t(o.imm) + int64_t(s_suffix_delta));
        }
        dst[s_suffix_base + i] = o;
    }

    // 3. Copy chunk IR arrays with base-offset branch shifting
    for (uint32_t c = 0u; c < pd.num_chunks; c++) {
        device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
        device const IrOp* c_ops = a.d_ir_arena + cr.ir_off;
        uint32_t cbase = s_chunk_base[c];
        for (uint32_t i = tid; i < cr.ir_len; i += bsz) {
            IrOp o = c_ops[i];
            if ((o.op == IR_JMP || o.op == IR_JCC) && o.imm != UINT32_MAX) {
                o.imm += uint64_t(cbase);
            }
            dst[cbase + i] = o;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        auto shift_skel = [&](uint32_t pos) -> uint32_t {
            if (pos == UINT32_MAX) return UINT32_MAX;
            return (pos >= pd.suffix_skel_pos) ? uint32_t(int32_t(pos) + s_suffix_delta) : pos;
        };

        // Patch prologue frame size (16-byte aligned)
        uint32_t aligned_fr = (uint32_t(s_max_frame) + 15u) & ~15u;
        dst[pd.frame_imm_at].imm = uint64_t(aligned_fr);

        // Emit switch dispatch chain matching VM_SWITCH identically
        if (pd.mode == PAR_SWITCH) {
            device const TuEnv& env = a.d_envs[a.d_jobs[jid].tu_id];
            bool is64 = (env.types[pd.sw_expr_tid].size == 8u);
            dst[s_j_after_body] = IrOp{IR_JMP, 0u, 0u, 0u, 0u, uint64_t(s_suffix_base)};
            dst[pd.sw_j_disp].imm = uint64_t(s_disp_pos);
            uint32_t wp = s_disp_pos;
            dst[wp++] = IrOp{IR_MOV_RM64, RAX, RBP, 0u, 0u, uint64_t(int64_t(pd.sw_expr_slot))};
            if (s_jt_use != 0u) {
                uint32_t def_tgt = (s_final_default_pos >= 0) ? uint32_t(s_final_default_pos) : s_suffix_base;
                if (s_jt_min != 0ll) {
                    dst[wp++] = IrOp{IR_SUB_RI64, RAX, 0u, 0u, 0u, uint64_t(int64_t(int32_t(s_jt_min)))};
                }
                dst[wp++] = IrOp{IR_CMP_RI64, RAX, 0u, 0u, 0u, uint64_t(s_jt_span)};
                dst[wp++] = IrOp{IR_JCC, CC_AE, 0u, 0u, 0u, uint64_t(def_tgt)};
                dst[wp++] = IrOp{IR_JT_BR, 0u, 0u, 0u, 0u, 0ull};
                uint32_t jt_base = wp;
                for (uint32_t k = 0u; k < s_jt_span; k++) {
                    dst[wp++] = IrOp{IR_JMP, 1u, 0u, 0u, 0u, uint64_t(def_tgt)};
                }
                for (uint32_t c = 0u; c < pd.num_chunks; c++) {
                    device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
                    uint32_t cbase = s_chunk_base[c];
                    for (uint32_t i = 0u; i < cr.num_cases; i++) {
                        SwitchCaseRec sc_rec = cr.cases[i];
                        if (sc_rec.is_default || sc_rec.is_range) continue;
                        uint32_t idx = uint32_t(sc_rec.val - s_jt_min);
                        if (idx < s_jt_span) {
                            dst[jt_base + idx].imm = uint64_t(cbase + sc_rec.target_pos);
                        }
                    }
                }
            } else {
                for (uint32_t c = 0u; c < pd.num_chunks; c++) {
                    device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
                    uint32_t cbase = s_chunk_base[c];
                    for (uint32_t i = 0u; i < cr.num_cases; i++) {
                        SwitchCaseRec sc_rec = cr.cases[i];
                        if (sc_rec.is_default) continue;
                        uint32_t tgt = cbase + sc_rec.target_pos;
                        if (!sc_rec.is_range) {
                            bool fits_i32 = (sc_rec.val >= -2147483648ll && sc_rec.val <= 2147483647ll);
                            if (fits_i32) {
                                dst[wp++] = IrOp{is64 ? IR_CMP_RI64 : IR_CMP_RI32, RAX, 0u, 0u, 0u, uint64_t(int64_t(int32_t(sc_rec.val)))};
                            } else if (is64) {
                                dst[wp++] = IrOp{IR_MOV_RI64, RCX, 0u, 0u, 0u, uint64_t(sc_rec.val)};
                                dst[wp++] = IrOp{IR_CMP_RR64, RAX, RCX, 0u, 0u, 0ull};
                            } else {
                                dst[wp++] = IrOp{IR_MOV_RI32, RCX, 0u, 0u, 0u, uint64_t(uint32_t(int32_t(sc_rec.val)))};
                                dst[wp++] = IrOp{IR_CMP_RR32, RAX, RCX, 0u, 0u, 0ull};
                            }
                            dst[wp++] = IrOp{IR_JCC, CC_E, 0u, 0u, 0u, uint64_t(tgt)};
                        } else {
                            dst[wp++] = IrOp{IR_MOV_RI64, RCX, 0u, 0u, 0u, uint64_t(sc_rec.val)};
                            dst[wp++] = IrOp{IR_CMP_RR64, RAX, RCX, 0u, 0u, 0ull};
                            uint32_t j_skip = wp++;
                            dst[wp++] = IrOp{IR_MOV_RI64, RCX, 0u, 0u, 0u, uint64_t(sc_rec.hi_val)};
                            dst[wp++] = IrOp{IR_CMP_RR64, RAX, RCX, 0u, 0u, 0ull};
                            dst[wp++] = IrOp{IR_JCC, CC_LE, 0u, 0u, 0u, uint64_t(tgt)};
                            dst[j_skip] = IrOp{IR_JCC, CC_L, 0u, 0u, 0u, uint64_t(wp)};
                        }
                    }
                }
                if (s_final_default_pos >= 0) {
                    dst[wp++] = IrOp{IR_JMP, 0u, 0u, 0u, 0u, uint64_t(uint32_t(s_final_default_pos))};
                }
            }
        }

        uint32_t final_epi_pos  = shift_skel(pd.skel_epi_pos);
        uint32_t final_cont_pos = shift_skel(pd.skel_cont_pos);
        uint32_t final_brk_pos  = (pd.mode != PAR_SWITCH && pd.has_outer_loop)
                                  ? shift_skel(pd.skel_brk_pos) : s_suffix_base;

        for (uint32_t c = 0u; c < pd.num_chunks; c++) {
            device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            if (final_brk_pos != UINT32_MAX) {
                for (uint32_t i = 0u; i < cr.num_breaks; i++) dst[cbase + cr.break_patches[i]].imm = uint64_t(final_brk_pos);
            }
            for (uint32_t i = 0u; i < cr.num_exits; i++) dst[cbase + cr.exit_patches[i]].imm = uint64_t(s_suffix_base);
            if (final_cont_pos != UINT32_MAX) {
                for (uint32_t i = 0u; i < cr.num_conts; i++) dst[cbase + cr.cont_patches[i]].imm = uint64_t(final_cont_pos);
            }
            for (uint32_t i = 0u; i < cr.num_rets; i++) dst[cbase + cr.ret_patches[i]].imm = uint64_t(final_epi_pos);
        }

        // Unified goto resolution across skeleton + all chunks
        device const TuEnv& st_env = a.d_envs[a.d_jobs[jid].tu_id];
        auto find_lbl = [&](GotoPatch gp) -> uint32_t {
            device const char* gstr = tu_str_ptr(st_env, a.d_src, gp.off);
            for (uint32_t l = 0u; l < pd.skel_num_labels; l++) {
                LabelRec lr = pd.skel_labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(st_env, a.d_src, lr.off), lr.len, gstr, gp.len)) {
                    return shift_skel(lr.code_pos);
                }
            }
            for (uint32_t c = 0u; c < pd.num_chunks; c++) {
                device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t l = 0u; l < cr.num_labels; l++) {
                    LabelRec lr = cr.labels[l];
                    if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                        dev_streq(tu_str_ptr(st_env, a.d_src, lr.off), lr.len, gstr, gp.len)) {
                        return cbase + lr.code_pos;
                    }
                }
            }
            return UINT32_MAX;
        };

        for (uint32_t g = 0u; g < pd.skel_num_gotos; g++) {
            GotoPatch gp = pd.skel_gotos[g];
            uint32_t tgt = find_lbl(gp);
            if (tgt != UINT32_MAX) dst[shift_skel(gp.jmp_disp_at)].imm = uint64_t(tgt);
        }
        for (uint32_t c = 0u; c < pd.num_chunks; c++) {
            device const ParChunkResult& cr = a.d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            for (uint32_t g = 0u; g < cr.num_gotos; g++) {
                GotoPatch gp = cr.gotos[g];
                uint32_t tgt = find_lbl(gp);
                if (tgt != UINT32_MAX) dst[cbase + gp.jmp_disp_at].imm = uint64_t(tgt);
            }
        }

        a.d_meta[jid] = IrFuncMeta{s_final_ir_off, s_final_len, 0u, 0u, 0};
        a.d_jobs[jid].error_code = 0;
    }
}
