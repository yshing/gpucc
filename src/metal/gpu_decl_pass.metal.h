#pragma once
#include "gpu_types.metal.h"

// ============================================================
// Zero-Recursion C99 / GNU-C Declaration Pass & Global Init - Metal
// Explicit device-backed frame stacks eliminate ALL direct & mutual recursion.
// Uses soft_f64 for all double constant folding and float/double global initializers.
// ============================================================

struct DeclScratch {
    FuncParamRec param_stack[512];
    uint32_t     param_sp;
    uint32_t     _pad;
};

// Threadgroup-memory hot cache for single-threaded Phase 3A Decl pass (15,360 B <= 16 KB!)
constant constexpr uint32_t DHC_TG_SYM_CAP = 512u;
constant constexpr uint32_t DHC_TG_TAG_CAP = 256u;

struct DeclHotCacheTG {
    uint64_t sym_h[DHC_TG_SYM_CAP];
    uint32_t sym_meta[DHC_TG_SYM_CAP]; // (len << 8) | kind (0 if empty; kind=0xFF if not-found)
    int32_t  sym_id[DHC_TG_SYM_CAP];
    uint32_t sym_tid[DHC_TG_SYM_CAP];
    uint64_t tag_h[DHC_TG_TAG_CAP];
    uint32_t tag_len[DHC_TG_TAG_CAP];  // 0 if empty
    int32_t  tag_id[DHC_TG_TAG_CAP];
    uint32_t tag_tid[DHC_TG_TAG_CAP];
};

// Multi-Warp Giant-TU Phase 3A Pre-Scan Records (read-only parallel token classification across GIANT_W SIMDgroups!)
constant constexpr uint32_t GIANT_W           = 16u;
constant constexpr uint32_t MAX_GIANT_TUS     = 192u;
constant constexpr uint32_t MAX_PRE_PER_CHUNK = 3072u;

enum PreDeclKind : uint8_t {
    PRE_NONE          = 0,
    PRE_FUNC          = 1, // start_pos, end_pos(=end_tok), aux0(=fn_name_tok), aux1(=body_e), meta=(1<<24)|(end_kind<<16)|qflags, extra(=fn_rparen+1)
    PRE_STRUCT        = 2, // start_pos, end_pos(=lb), aux0(=rb), aux1(=name_p or tag_tok), meta=(2<<24)|(sub<<16), extra(=after_semi or tag_tok)
    PRE_FWD_TAG       = 3, // start_pos(=fk), aux0(=tag_tok), meta=(3<<24)
    PRE_SERIAL        = 4, // start_pos, end_pos(=span_end), meta=(4<<24)
    PRE_TYPEDEF       = 5, // start_pos, end_pos(=semi_p), meta=(5<<24)
    PRE_EXTERN_VAR    = 6, // start_pos, end_pos(=semi_p), meta=(6<<24)
    PRE_ENUM          = 7, // start_pos(=lb), end_pos(=rb), aux0(=tag_tok or UINT32_MAX), aux1(=decl_start), extra(=after_semi), meta=(7<<24)|(is_expr<<16)
    PRE_ADDRESSABLE   = 8, // start_pos(=name_tok), end_pos(=target_tok), aux0(=sec_str_tok), aux1(=decl_start), extra(=after_semi), meta=(8<<24)
    PRE_TOP_ASM       = 9, // start_pos(=asm_kw_pos), end_pos(=after_semi), aux0(=first_str_tok), aux1(=after_last_str_tok), meta=(9<<24)
    PRE_EXTERN_TYPEOF = 10 // start_pos(=decl_start), end_pos(=after_semi), aux0(=ident_tok), meta=(10<<24)
};

struct PreDeclItem {
    uint32_t start_pos;
    uint32_t end_pos;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t meta;
    uint32_t extra;
};

constexpr uint64_t decl_fnv1a_cstr(constant const char* s) {
    uint64_t h = 14695981039346656037ull;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

inline void decl_hot_update_sym(
    device TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid,
    threadgroup DeclHotCacheTG* hc)
{
    if (hc && env.single_threaded && len > 0u) {
        uint32_t cs = (uint32_t)(h & (DHC_TG_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
        return;
    }
    tu_hot_update_sym(env, h, len, sid, kind, tid);
}

template <typename NameP>
inline int32_t decl_find_sym(
    device const TuEnv& env, device const char* src, device const int32_t* htab,
    uint64_t h, NameP name, uint32_t len, threadgroup DeclHotCacheTG* hc)
{
    if (hc && env.single_threaded && len > 0u) {
        if (htab == env.sym_hash) {
            uint32_t cs = (uint32_t)(h & (DHC_TG_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
            int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
            return res;
        } else if (htab == env.tag_hash) {
            uint32_t cs = (uint32_t)(h & (DHC_TG_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
            int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
            hc->tag_h[cs]   = h;
            hc->tag_len[cs] = len;
            hc->tag_id[cs]  = res;
            hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
            return res;
        }
    }
    return tu_find_sym(env, src, htab, h, name, len);
}

template <typename NameP>
inline bool decl_lookup_typedef_tid(
    device const TuEnv& env, device const char* src, uint64_t h, NameP name, uint32_t len,
    thread uint32_t& out_tid, threadgroup DeclHotCacheTG* hc)
{
    if (hc && env.single_threaded && len > 0u) {
        uint32_t cs = (uint32_t)(h & (DHC_TG_SYM_CAP - 1u));
        uint32_t meta = hc->sym_meta[cs];
        if (hc->sym_h[cs] == h && (meta >> 8) == len) {
            if ((meta & 0xFFu) == SYM_TYPEDEF) { out_tid = hc->sym_tid[cs]; return true; }
            return false;
        }
        int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
        uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
        uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | kd;
        hc->sym_id[cs]   = res;
        hc->sym_tid[cs]  = td;
        if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
        return false;
    }
    return tu_lookup_typedef_tid(env, src, h, name, len, out_tid);
}

template <typename NameP>
inline bool decl_lookup_tag_tid(
    device const TuEnv& env, device const char* src, uint64_t h, NameP name, uint32_t len,
    thread uint32_t& out_tid, threadgroup DeclHotCacheTG* hc)
{
    if (hc && env.single_threaded && len > 0u) {
        uint32_t cs = (uint32_t)(h & (DHC_TG_TAG_CAP - 1u));
        if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
            if (hc->tag_id[cs] >= 0) { out_tid = hc->tag_tid[cs]; return true; }
            return false;
        }
        int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
        uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
        hc->tag_h[cs]   = h;
        hc->tag_len[cs] = len;
        hc->tag_id[cs]  = res;
        hc->tag_tid[cs] = td;
        if (res >= 0) { out_tid = td; return true; }
        return false;
    }
    return tu_lookup_tag_tid(env, src, h, name, len, out_tid);
}

inline int32_t decl_add_sym(
    device TuEnv& env, device int32_t* htab, SymRec rec, threadgroup DeclHotCacheTG* hc)
{
    if (hc && env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1u));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        if (rec.name_len > 0u) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TG_SYM_CAP - 1u));
                hc->sym_h[cs]    = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs]   = (int32_t)idx;
                hc->sym_tid[cs]  = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TG_TAG_CAP - 1u));
                hc->tag_h[cs]   = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs]  = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    return tu_add_sym(env, htab, rec);
}

inline void decl_hot_invalidate_sym(uint64_t h, threadgroup DeclHotCacheTG* hc) {
    if (hc) {
        uint32_t cs = (uint32_t)(h & (DHC_TG_SYM_CAP - 1u));
        if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
    }
}

inline int32_t decl_add_sym_no_pollute(
    device TuEnv& env, device int32_t* htab, SymRec rec, threadgroup DeclHotCacheTG* hc)
{
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1u));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        if (hc && htab == env.sym_hash) {
            decl_hot_invalidate_sym(rec.name_hash, hc);
        }
        return (int32_t)idx;
    }
    return tu_add_sym(env, htab, rec);
}

struct TokCursor {
    device const TokenStreamSoA* ts;
    device const uint8_t*  kinds;
    device const uint32_t* offs;
    device const uint32_t* lens;
    device const uint64_t* vals;
    device const char*     src;
    uint32_t pos;
    uint32_t end;
    uint32_t incomplete_tid;
    device DeclScratch* dscr;
    threadgroup DeclHotCacheTG* hot;

    inline uint8_t kind(uint32_t off = 0u) const {
        uint32_t i = pos + off;
        return (i < end) ? kinds[i] : TK_EOF;
    }
    inline uint32_t tok_off(uint32_t off = 0u) const {
        uint32_t i = pos + off;
        return (i < end) ? offs[i] : 0u;
    }
    inline uint32_t tok_len(uint32_t off = 0u) const {
        uint32_t i = pos + off;
        return (i < end) ? lens[i] : 0u;
    }
    inline uint64_t tok_val(uint32_t off = 0u) const {
        uint32_t i = pos + off;
        return (i < end) ? vals[i] : 0ull;
    }
    inline uint16_t tok_flags(uint32_t off = 0u) const {
        uint32_t i = pos + off;
        return (i < end) ? ts->d_flags[i] : 0u;
    }
    inline device const char* tok_str(uint32_t off = 0u) const {
        return src + tok_off(off);
    }
    inline bool match(uint8_t k) {
        if (kind() == k) { pos++; return true; }
        return false;
    }
    inline void skip_balanced(uint8_t open_k, uint8_t close_k) {
        if (kind() != open_k) return;
        if (open_k == TK_LBRACE) {
            uint32_t m = ts->d_match[pos];
            if (m != UINT32_MAX && m < end) { pos = m + 1u; return; }
        }
        int d = 1;
        pos++;
        while (pos < end && d > 0) {
            uint8_t k = kinds[pos++];
            if (k == open_k) d++;
            else if (k == close_k) d--;
        }
    }
};

inline TokCursor make_cursor(
    device const TokenStreamSoA* ts, uint32_t pos, uint32_t end,
    device DeclScratch* dscr = nullptr, threadgroup DeclHotCacheTG* hot = nullptr)
{
    TokCursor c;
    c.ts = ts; c.kinds = ts->d_kind; c.offs = ts->d_off; c.lens = ts->d_len; c.vals = ts->d_val;
    c.src = ts->d_src; c.pos = pos; c.end = end; c.incomplete_tid = UINT32_MAX; c.dscr = dscr; c.hot = hot;
    return c;
}

enum SpecFlags : uint16_t {
    SF_NONE     = 0,
    SF_TYPEDEF  = 1u << 0,
    SF_EXTERN   = 1u << 1,
    SF_STATIC   = 1u << 2,
    SF_INLINE   = 1u << 3,
    SF_REGISTER = 1u << 4,
    SF_PACKED   = 1u << 5,
    SF_USED     = 1u << 6,
    SF_CONST    = 1u << 7,
    SF_WEAK     = 1u << 8,
    SF_VOLATILE = 1u << 9,
    SF_SEG_GS   = 1u << 10,
    SF_SEG_FS   = 1u << 11,
};

struct DeclAttrInfo {
    uint32_t sec_off;
    uint32_t sec_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t asm_off;
    uint32_t asm_len;
    uint64_t cleanup_hash;
    uint32_t cleanup_off;
    uint32_t cleanup_len;
    uint8_t  mode_bytes;
};

struct LocalVar {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    int32_t  rbp_off;
    uint8_t  kind;       // 0=stack, 1=static(sym_id), 2=local typedef, 3=local enumval, 4=VLA ptr
    uint8_t  known_kind; // 0=runtime, 1=const int, 2=global sym+off
    int16_t  prev_local;
    int32_t  known_sym_id;
    int64_t  enum_val;
};

struct LocalTypedefEntry {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t type_id;
};

struct LocalTypedefTable {
    device const LocalTypedefEntry* entries;
    uint32_t count;
    device const LocalVar* locals;
    device const int16_t*  local_hash;
    device const TuEnv*    env;

    inline int32_t find(device const char* src, uint64_t h, device const char* nm, uint32_t len) const {
        if (entries) {
            for (int i = (int)count - 1; i >= 0; i--) {
                if (entries[i].hash == h && entries[i].len == len &&
                    dev_streq(env ? tu_str_ptr(*env, src, entries[i].off) : (src + entries[i].off), entries[i].len, nm, len)) {
                    return (int32_t)entries[i].type_id;
                }
            }
        }
        return -1;
    }
    inline int32_t find_local_var(device const char* src, uint64_t h, device const char* nm, uint32_t len) const {
        if (!locals || !local_hash) return -1;
        int16_t idx = local_hash[(uint32_t)(h & 255u)];
        int guard = 0;
        while (idx >= 0 && guard++ < 512) {
            LocalVar lv = locals[idx];
            if (lv.name_hash == h && lv.name_len == len &&
                dev_streq(env ? tu_str_ptr(*env, src, lv.name_off) : (src + lv.name_off), lv.name_len, nm, len)) {
                return (int32_t)idx;
            }
            idx = lv.prev_local;
        }
        return -1;
    }
};

struct GlobalInitVal {
    int64_t  ival;
    soft_f64 fval;
    uint32_t reloc_target;
    uint8_t  reloc_tkind;
    uint8_t  has_reloc;
    uint8_t  is_float;
    uint8_t  pad;
};

struct DeferredFuncDecl {
    uint32_t tu_id;
    uint32_t start_pos;
    uint32_t end_pos;
    uint32_t body_e;
    uint32_t sym_id;
    uint32_t job_slot;
    uint8_t  is_def;
    uint8_t  skip;
    uint16_t quick_flags;
    uint32_t _pad;
};

struct DeferredStructDef {
    uint32_t tu_id;
    uint32_t tid;
    uint32_t lbrace;
    uint32_t rbrace;
    uint16_t sflags;
    uint16_t salign;
    uint8_t  is_union;
    uint8_t  done;
    uint8_t  parsed;
    uint8_t  pack_align;
};

struct DeferredGlobalInit {
    uint32_t tu_id;
    uint32_t sid;
    uint32_t decl_tid;
    uint32_t doff;
    uint32_t sz;
    uint32_t al;
    uint32_t lbrace;
    uint32_t rbrace;
    uint8_t  vsec;
    uint8_t  pad[3];
};

inline void mark_if_incomplete_deferred(thread TokCursor& cur, device const TuEnv& env, uint32_t tid) {
    uint32_t bt = tid;
    for (int d = 0; d < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY; d++) {
        bt = env.types[bt].base;
    }
    if (bt < env.max_types) {
        TypeRec tr = env.types[bt];
        if ((tr.kind == TY_STRUCT || tr.kind == TY_UNION) && !tr.is_complete && tr.base > 0u) {
            if (cur.incomplete_tid == UINT32_MAX) cur.incomplete_tid = bt;
        }
    }
}

// ============================================================
// String & Pragma Helpers
// ============================================================
GPUCC_NOINLINE uint32_t emit_string_to_rodata(thread TokCursor& cur, device TuEnv& env, thread uint32_t& out_str_len) {
    uint32_t start_p = cur.pos;
    uint32_t total = 0u;
    bool is_wide = (cur.tok_flags() & TF_WIDE) != 0u;
    while (cur.kind() == TK_STR) {
        device const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
        uint32_t e = (l > 0u) ? (l - 1u) : 0u;
        while (i < e) {
            if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
            total += is_wide ? 4u : 1u;
        }
        cur.pos++;
    }
    uint32_t nul_sz = is_wide ? 4u : 1u;
    out_str_len = total + nul_sz;
    uint32_t off = tu_alloc_rodata(env, total + nul_sz, is_wide ? 4u : 1u);
    uint32_t w = 0u;
    cur.pos = start_p;
    while (cur.kind() == TK_STR) {
        device const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
        uint32_t e = (l > 0u) ? (l - 1u) : 0u;
        while (i < e) {
            int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (uchar)s[i++];
            if (off + w + nul_sz <= env.rodata_cap) {
                if (is_wide) {
                    env.rodata[off + w + 0u] = (uint8_t)(ch & 0xFF);
                    env.rodata[off + w + 1u] = 0u;
                    env.rodata[off + w + 2u] = 0u;
                    env.rodata[off + w + 3u] = 0u;
                } else {
                    env.rodata[off + w] = (uint8_t)(ch & 0xFF);
                }
            }
            w += is_wide ? 4u : 1u;
        }
        cur.pos++;
    }
    for (uint32_t k = 0u; k < nul_sz && off + w + k < env.rodata_cap; k++) {
        env.rodata[off + w + k] = 0u;
    }
    return off;
}

inline bool try_parse_pragma_pack(thread TokCursor& cur, device TuEnv& env) {
    if (cur.kind() != TK_HASH) return false;
    if (cur.kind(1u) != TK_IDENT || !dev_streq_cstr(cur.tok_str(1u), cur.tok_len(1u), "pragma")) return false;
    cur.pos += 2u;
    if (cur.kind() == TK_IDENT && dev_streq_cstr(cur.tok_str(), cur.tok_len(), "pack") && cur.kind(1u) == TK_LPAREN) {
        cur.pos += 2u;
        if (cur.kind() == TK_IDENT && dev_streq_cstr(cur.tok_str(), cur.tok_len(), "push")) {
            cur.pos++;
            if (env.pack_sp < 8u) env.pack_stk[env.pack_sp++] = env.pack_align;
            if (cur.match(TK_COMMA) && cur.kind() == TK_INT) {
                env.pack_align = (uint8_t)cur.tok_val();
                cur.pos++;
            }
        } else if (cur.kind() == TK_IDENT && dev_streq_cstr(cur.tok_str(), cur.tok_len(), "pop")) {
            cur.pos++;
            if (env.pack_sp > 0u) env.pack_align = env.pack_stk[--env.pack_sp];
            else env.pack_align = 0u;
        } else if (cur.kind() == TK_INT) {
            env.pack_align = (uint8_t)cur.tok_val();
            cur.pos++;
        } else if (cur.kind() == TK_RPAREN) {
            env.pack_align = 0u;
        }
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) cur.pos++;
        cur.match(TK_RPAREN);
        return true;
    }
    while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
        if (cur.kind() == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); break; }
        cur.pos++;
    }
    return true;
}

inline void tu_upsert_cdata_item(
    device TuEnv& env, uint32_t sym_id, uint32_t doff, uint32_t sz, uint32_t al, uint8_t vsec, bool is_new = false)
{
    if (vsec < SEC_FIRST_CUSTOM || !env.cdata_items) return;
    uint8_t cidx = (uint8_t)(vsec - SEC_FIRST_CUSTOM);
    uint32_t n = env.num_cdata_items;
    if (!is_new) {
        for (uint32_t i = 0u; i < n; i++) {
            if (env.cdata_items[i].sym_id == sym_id) {
                env.cdata_items[i].data_off = doff;
                env.cdata_items[i].size = sz;
                env.cdata_items[i].align = al;
                env.cdata_items[i].sec_idx = cidx;
                return;
            }
        }
    }
    if (n < env.max_cdata_items) {
        env.cdata_items[n] = CustomDataItem{sym_id, doff, sz, al, 0u, cidx, {0u, 0u, 0u}};
        env.num_cdata_items = n + 1u;
    }
}

// ============================================================
// GNU Attributes Skipper (zero recursion!)
// ============================================================
GPUCC_NOINLINE int64_t eval_const_expr_iter(
    thread TokCursor& cur, device TuEnv& env,
    const thread LocalTypedefTable* ltabs,
    bool stop_at_comma);

GPUCC_NOINLINE void skip_gnu_attrs(
    thread TokCursor& cur, device TuEnv& env,
    thread uint16_t& flags, thread uint16_t& align_ov,
    thread uint32_t* asm_off = nullptr, thread uint32_t* asm_len = nullptr,
    thread DeclAttrInfo* attr = nullptr)
{
    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_EXTENSION || k == TK_NORETURN) { cur.pos++; continue; }
        if (k == TK_THREAD) { cur.pos++; continue; }
        if (k == TK_ALIGNAS) {
            cur.pos++;
            if (cur.match(TK_LPAREN)) {
                uint32_t as = cur.pos;
                int d2 = 1;
                while (cur.pos < cur.end && d2 > 0) {
                    uint8_t tk = cur.kinds[cur.pos++];
                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                }
                uint32_t ae = (d2 == 0 && cur.pos > as) ? (cur.pos - 1u) : cur.pos;
                if (ae > as) {
                    int64_t av = 0ll;
                    if (as + 1u == ae && cur.kinds[as] == TK_INT) {
                        av = (int64_t)cur.vals[as];
                    } else {
                        TokCursor ac = cur; ac.pos = as; ac.end = ae;
                        av = eval_const_expr_iter(ac, env, nullptr, true);
                    }
                    if (av > 0ll && av <= 32768ll && (av & (av - 1ll)) == 0ll && (uint16_t)av > align_ov) {
                        align_ov = (uint16_t)av;
                    }
                }
            }
            continue;
        }
        if (k == TK_ASM) {
            cur.pos++;
            if (cur.match(TK_LPAREN)) {
                if (asm_off && asm_len && cur.kind() == TK_STR) {
                    // Check for single vs concatenated string literals (e.g. __asm("_" "fopen") in macOS SDK!)
                    uint32_t s0 = cur.pos;
                    uint32_t nstr = 0u, tot_len = 0u;
                    while (s0 + nstr < cur.end && cur.kinds[s0 + nstr] == TK_STR) {
                        uint32_t sl = cur.lens[s0 + nstr];
                        if (sl >= 2u) tot_len += (sl - 2u);
                        nstr++;
                    }
                    if (nstr == 1u && tot_len > 0u) {
                        uint32_t so = cur.offs[s0];
                        *asm_off = so + 1u; *asm_len = tot_len;
                        if (attr) { attr->asm_off = so + 1u; attr->asm_len = tot_len; }
                    } else if (nstr > 1u && tot_len > 0u) {
                        uint32_t synth_off = tu_alloc_synth(env, tot_len);
                        if (synth_off != UINT32_MAX) {
                            uint32_t w = 0u;
                            for (uint32_t k2 = 0u; k2 < nstr; k2++) {
                                uint32_t so = cur.offs[s0 + k2];
                                uint32_t sl = cur.lens[s0 + k2];
                                if (sl >= 2u) {
                                    for (uint32_t j = 0u; j < sl - 2u; j++) {
                                        env.synth_names[synth_off + w++] = cur.src[so + 1u + j];
                                    }
                                }
                            }
                            *asm_off = synth_off | 0x80000000u; *asm_len = tot_len;
                            if (attr) { attr->asm_off = synth_off | 0x80000000u; attr->asm_len = tot_len; }
                        }
                    }
                }
                int d = 1;
                while (cur.pos < cur.end && d > 0) {
                    uint8_t tk = cur.kinds[cur.pos++];
                    if (tk == TK_LPAREN) d++;
                    else if (tk == TK_RPAREN) d--;
                }
            }
            continue;
        }
        if (k == TK_ATTRIBUTE) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN && cur.kind(1u) == TK_LPAREN) {
                cur.pos += 2u;
                int pd = 2;
                while (cur.pos < cur.end && pd > 0) {
                    uint8_t ak = cur.kind();
                    if (ak == TK_LPAREN) { pd++; cur.pos++; continue; }
                    if (ak == TK_RPAREN) { pd--; cur.pos++; continue; }
                    if (ak == TK_IDENT && pd == 2) {
                        device const char* an = cur.tok_str();
                        uint32_t alen = cur.tok_len();
                        cur.pos++;
                        if (dev_streq_cstr(an, alen, "packed") || dev_streq_cstr(an, alen, "__packed__")) {
                            flags |= SF_PACKED;
                        } else if (dev_streq_cstr(an, alen, "used") || dev_streq_cstr(an, alen, "__used__")) {
                            flags |= SF_USED;
                        } else if (dev_streq_cstr(an, alen, "weak") || dev_streq_cstr(an, alen, "__weak__")) {
                            flags |= SF_WEAK;
                        } else if (dev_streq_cstr(an, alen, "aligned") || dev_streq_cstr(an, alen, "__aligned__")) {
                            if (cur.match(TK_LPAREN)) {
                                uint32_t as = cur.pos;
                                int d2 = 1;
                                while (cur.pos < cur.end && d2 > 0) {
                                    uint8_t tk = cur.kinds[cur.pos++];
                                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                                }
                                uint32_t ae = (d2 == 0 && cur.pos > as) ? (cur.pos - 1u) : cur.pos;
                                if (ae > as) {
                                    int64_t av = 0ll;
                                    if (as + 1u == ae && cur.kinds[as] == TK_INT) {
                                        av = (int64_t)cur.vals[as];
                                    } else {
                                        TokCursor ac = cur; ac.pos = as; ac.end = ae;
                                        av = eval_const_expr_iter(ac, env, nullptr, true);
                                    }
                                    if (av > 0ll && av <= 32768ll && (av & (av - 1ll)) == 0ll && (uint16_t)av > align_ov) {
                                        align_ov = (uint16_t)av;
                                    }
                                }
                            } else {
                                if (16u > align_ov) align_ov = 16u;
                            }
                        } else if (attr && (dev_streq_cstr(an, alen, "section") || dev_streq_cstr(an, alen, "__section__"))) {
                            if (cur.match(TK_LPAREN)) {
                                if (cur.kind() == TK_STR) {
                                    uint32_t s0 = cur.pos;
                                    uint32_t nstr = 0u, tot_len = 0u;
                                    while (s0 + nstr < cur.end && cur.kinds[s0 + nstr] == TK_STR) {
                                        uint32_t sl = cur.lens[s0 + nstr];
                                        if (sl >= 2u) tot_len += (sl - 2u);
                                        nstr++;
                                    }
                                    if (nstr == 1u && tot_len > 0u) {
                                        attr->sec_off = cur.offs[s0] + 1u;
                                        attr->sec_len = tot_len;
                                    } else if (nstr > 1u && tot_len > 0u) {
                                        uint32_t synth_off = tu_alloc_synth(env, tot_len);
                                        if (synth_off != UINT32_MAX) {
                                            uint32_t w = 0u;
                                            for (uint32_t k2 = 0u; k2 < nstr; k2++) {
                                                uint32_t so = cur.offs[s0 + k2];
                                                uint32_t sl = cur.lens[s0 + k2];
                                                if (sl >= 2u) {
                                                    for (uint32_t j = 0u; j < sl - 2u; j++) {
                                                        env.synth_names[synth_off + w++] = cur.src[so + 1u + j];
                                                    }
                                                }
                                            }
                                            attr->sec_off = synth_off | 0x80000000u;
                                            attr->sec_len = tot_len;
                                        }
                                    }
                                }
                                int d2 = 1;
                                while (cur.pos < cur.end && d2 > 0) {
                                    uint8_t tk = cur.kinds[cur.pos++];
                                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                                }
                            }
                        } else if (attr && (dev_streq_cstr(an, alen, "alias") || dev_streq_cstr(an, alen, "__alias__"))) {
                            if (cur.match(TK_LPAREN)) {
                                if (cur.kind() == TK_STR && cur.tok_len() >= 2u) {
                                    attr->alias_off = cur.tok_off() + 1u;
                                    attr->alias_len = cur.tok_len() - 2u;
                                }
                                int d2 = 1;
                                while (cur.pos < cur.end && d2 > 0) {
                                    uint8_t tk = cur.kinds[cur.pos++];
                                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                                }
                            }
                        } else if (attr && (dev_streq_cstr(an, alen, "cleanup") || dev_streq_cstr(an, alen, "__cleanup__"))) {
                            if (cur.match(TK_LPAREN)) {
                                if (cur.kind() == TK_IDENT) {
                                    attr->cleanup_hash = cur.tok_val();
                                    attr->cleanup_off  = cur.tok_off();
                                    attr->cleanup_len  = cur.tok_len();
                                    cur.pos++;
                                }
                                int d2 = 1;
                                while (cur.pos < cur.end && d2 > 0) {
                                    uint8_t tk = cur.kinds[cur.pos++];
                                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                                }
                            }
                        } else if (attr && (dev_streq_cstr(an, alen, "mode") || dev_streq_cstr(an, alen, "__mode__"))) {
                            if (cur.match(TK_LPAREN)) {
                                if (cur.kind() == TK_IDENT) {
                                    device const char* mn = cur.tok_str();
                                    uint32_t ml = cur.tok_len();
                                    if (dev_streq_cstr(mn, ml, "QI") || dev_streq_cstr(mn, ml, "__QI__")) attr->mode_bytes = 1u;
                                    else if (dev_streq_cstr(mn, ml, "HI") || dev_streq_cstr(mn, ml, "__HI__")) attr->mode_bytes = 2u;
                                    else if (dev_streq_cstr(mn, ml, "SI") || dev_streq_cstr(mn, ml, "__SI__")) attr->mode_bytes = 4u;
                                    else if (dev_streq_cstr(mn, ml, "DI") || dev_streq_cstr(mn, ml, "__DI__")) attr->mode_bytes = 8u;
                                    else if (dev_streq_cstr(mn, ml, "TI") || dev_streq_cstr(mn, ml, "__TI__")) attr->mode_bytes = 16u;
                                }
                                int d2 = 1;
                                while (cur.pos < cur.end && d2 > 0) {
                                    uint8_t tk = cur.kinds[cur.pos++];
                                    if (tk == TK_LPAREN) d2++; else if (tk == TK_RPAREN) d2--;
                                }
                            }
                        } else if (cur.kind() == TK_LPAREN) {
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        }
                        continue;
                    }
                    cur.pos++;
                }
            }
            continue;
        }
        break;
    }
    (void)env;
}

inline bool is_type_start_tok(const TokCursor cur, device const TuEnv& env, const thread LocalTypedefTable* ltabs = nullptr) {
    uint8_t k = cur.kind();
    switch (k) {
        case TK_VOID: case TK_BOOL: case TK_CHAR_KW: case TK_SHORT: case TK_INT_KW: case TK_LONG:
        case TK_FLOAT_KW: case TK_DOUBLE: case TK_SIGNED: case TK_UNSIGNED: case TK_COMPLEX:
        case TK_STRUCT: case TK_UNION: case TK_ENUM:
        case TK_CONST: case TK_VOLATILE: case TK_RESTRICT:
        case TK_STATIC: case TK_EXTERN: case TK_TYPEDEF: case TK_INLINE: case TK_REGISTER: case TK_AUTO:
        case TK_ATTRIBUTE: case TK_EXTENSION: case TK_NORETURN: case TK_THREAD: case TK_ALIGNAS:
        case TK_TYPEOF: case TK_AUTO_TYPE: case TK_BUILTIN_VA_LIST:
        case TK_INT128: case TK_FLOAT32: case TK_FLOAT64: case TK_FLOAT32X: case TK_FLOAT64X:
            return true;
        case TK_IDENT: {
            uint64_t h = cur.tok_val();
            device const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            if (ltabs && ltabs->find(cur.src, h, nm, nl) >= 0) return true;
            uint32_t tid = 0u;
            return decl_lookup_typedef_tid(env, cur.src, h, nm, nl, tid, cur.hot);
        }
        default:
            return false;
    }
}

// ============================================================
// Struct / Union / Bitfield Layout (exact SysV x86-64!)
// ============================================================
GPUCC_NOINLINE bool layout_struct_fields_dev(
    device TuEnv& env, uint32_t tid, bool is_union, bool packed, uint16_t salign,
    uint8_t pack_align = 0u, bool require_complete_fields = false)
{
    device TypeRec& st = env.types[tid];
    uint32_t fstart = st.members_start;
    uint32_t nf     = st.members_count;

    if (require_complete_fields) {
        for (uint32_t i = 0u; i < nf && fstart + i < env.max_fields; i++) {
            uint32_t bt = env.fields[fstart + i].type_id;
            for (int d = 0; d < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY; d++) {
                bt = env.types[bt].base;
            }
            if (bt < env.max_types) {
                TypeRec btr = env.types[bt];
                if ((btr.kind == TY_STRUCT || btr.kind == TY_UNION) && !btr.is_complete) {
                    return false;
                }
            }
        }
    }

    // Refresh nested array sizes bottom-up
    for (uint32_t i = 0u; i < nf && fstart + i < env.max_fields; i++) {
        uint32_t ftid = env.fields[fstart + i].type_id;
        if (ftid >= env.max_types || env.types[ftid].kind != TY_ARRAY) continue;
        uint32_t chain[8];
        int cn = 0;
        uint32_t ct = ftid;
        while (cn < 8 && ct < env.max_types && env.types[ct].kind == TY_ARRAY) {
            chain[cn++] = ct;
            ct = env.types[ct].base;
        }
        for (int c = cn - 1; c >= 0; c--) {
            device TypeRec& at = env.types[chain[c]];
            TypeRec bt = env.types[at.base];
            at.align = bt.align ? bt.align : 1u;
            if (at.is_complete) at.size = bt.size * at.array_len;
        }
    }

    uint32_t cur_off = 0u, cur_bit = 0u;
    uint32_t max_align = (salign > 0u) ? salign : 1u;
    uint32_t max_size = 0u;

    for (uint32_t i = 0u; i < nf && fstart + i < env.max_fields; i++) {
        device FieldRec& f = env.fields[fstart + i];
        TypeRec ft = env.types[f.type_id];
        uint32_t field_align_ov = f.offset;
        bool field_packed = packed || ((f.pad & 1u) != 0u);
        f.pad = 0u;
        uint32_t fal = field_packed ? 1u : (ft.align ? ft.align : 1u);
        if (field_align_ov > fal) fal = field_align_ov;
        if (pack_align > 0u && fal > pack_align) fal = pack_align;
        uint32_t fsz = ft.size;
        if (fal > max_align) max_align = fal;

        if (is_union) {
            f.offset = 0u; f.bit_offset = 0u;
            if (f.bit_width == 255u) f.bit_width = 0u;
            if (fsz > max_size) max_size = fsz;
        } else {
            if (f.bit_width != 0u) {
                uint32_t unit_bits = (fsz > 0u ? fsz : 4u) * 8u;
                if (f.bit_width == 255u) {
                    if (cur_bit > 0u) { cur_off += (cur_bit + 7u) / 8u; cur_bit = 0u; }
                    cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                    f.offset = cur_off; f.bit_offset = 0u; f.bit_width = 0u;
                } else {
                    uint32_t bw = f.bit_width;
                    uint32_t total_bit = cur_off * 8u + cur_bit;
                    uint32_t unit_start_bit = (total_bit / unit_bits) * unit_bits;
                    if (!packed && pack_align != 1u && (total_bit + bw > unit_start_bit + unit_bits)) {
                        total_bit = unit_start_bit + unit_bits;
                    }
                    uint32_t base_byte = (total_bit / unit_bits) * (unit_bits / 8u);
                    f.offset = base_byte;
                    f.bit_offset = (uint8_t)(total_bit - base_byte * 8u);
                    total_bit += bw;
                    cur_off = total_bit / 8u;
                    cur_bit = total_bit % 8u;
                }
            } else {
                if (cur_bit > 0u) { cur_off += (cur_bit + 7u) / 8u; cur_bit = 0u; }
                cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                f.offset = cur_off; f.bit_offset = 0u;
                cur_off += fsz;
            }
        }
    }

    if (!is_union) {
        if (cur_bit > 0u) cur_off += (cur_bit + 7u) / 8u;
        max_size = (cur_off + max_align - 1u) & ~(max_align - 1u);
    } else {
        max_size = (max_size + max_align - 1u) & ~(max_align - 1u);
    }
    st.kind = is_union ? TY_UNION : TY_STRUCT;
    st.is_packed = packed ? 1u : 0u;
    st.align = (uint16_t)max_align;
    st.size = max_size;
    st.base = 0u;
    st.is_complete = 1u;
    return true;
}

// ============================================================
// Iterative Constant Integer Expression Evaluator (NO recursion!)
// ============================================================
enum CeOp : uint8_t {
    CEO_LPAREN = 0,
    CEO_TERN_Q = 1, CEO_TERN_C = 2,
    CEO_LOR = 3, CEO_LAND = 4,
    CEO_BOR = 5, CEO_BXOR = 6, CEO_BAND = 7,
    CEO_EQ = 8, CEO_NE = 9,
    CEO_LT = 10, CEO_LE = 11, CEO_GT = 12, CEO_GE = 13,
    CEO_SHL = 14, CEO_SHR = 15,
    CEO_ADD = 16, CEO_SUB = 17,
    CEO_MUL = 18, CEO_DIV = 19, CEO_MOD = 20,
    CEO_UPLUS = 21, CEO_UMINUS = 22, CEO_UBNOT = 23, CEO_ULNOT = 24,
    CEO_CAST_I8 = 25, CEO_CAST_U8 = 26, CEO_CAST_I16 = 27, CEO_CAST_U16 = 28,
    CEO_CAST_I32 = 29, CEO_CAST_U32 = 30, CEO_CAST_I64 = 31, CEO_CAST_U64 = 32,
};

inline uint8_t ce_prec(uint8_t op) {
    if (op == CEO_LPAREN) return 0u;
    if (op == CEO_TERN_Q || op == CEO_TERN_C) return 1u;
    if (op == CEO_LOR) return 2u;
    if (op == CEO_LAND) return 3u;
    if (op == CEO_BOR) return 4u;
    if (op == CEO_BXOR) return 5u;
    if (op == CEO_BAND) return 6u;
    if (op == CEO_EQ || op == CEO_NE) return 7u;
    if (op >= CEO_LT && op <= CEO_GE) return 8u;
    if (op == CEO_SHL || op == CEO_SHR) return 9u;
    if (op == CEO_ADD || op == CEO_SUB) return 10u;
    if (op >= CEO_MUL && op <= CEO_MOD) return 11u;
    return 12u;
}

inline uint8_t ce_ct_from_tid(device const TuEnv& env, uint32_t tid) {
    if (tid >= env.max_types) return 0u;
    TypeRec t = env.types[tid];
    bool u = (t.is_unsigned != 0u) || (t.kind == TY_PTR);
    if (t.size <= 4u) return u ? 1u : 0u;
    return u ? 3u : 2u; // 0=i32, 1=u32, 2=i64, 3=u64
}

// Check whether [s, e) consists only of compile-time constant tokens/enumvals/const-inline2 calls/known locals
GPUCC_NOINLINE bool ce_span_is_pure_const(
    const thread TokCursor& cur,
    device const TuEnv& env,
    const thread LocalTypedefTable* ltabs,
    uint32_t s,
    uint32_t e)
{
    if (s >= e) return false;
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = cur.kinds[p];
        if (k == TK_INT || k == TK_CHAR || k == TK_FLOAT || k == TK_STR ||
            k == TK_INT_KW || k == TK_LONG || k == TK_SHORT || k == TK_CHAR_KW ||
            k == TK_UNSIGNED || k == TK_SIGNED || k == TK_BOOL ||
            k == TK_LPAREN || k == TK_RPAREN ||
            k == TK_PLUS || k == TK_MINUS || k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
            k == TK_SHL || k == TK_SHR || k == TK_LT || k == TK_GT || k == TK_LE || k == TK_GE ||
            k == TK_EQ || k == TK_NE || k == TK_AMP || k == TK_CARET || k == TK_PIPE ||
            k == TK_LAND || k == TK_LOR || k == TK_BANG || k == TK_TILDE ||
            k == TK_QUEST || k == TK_COLON) {
            continue;
        }
        if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_OFFSETOF || k == TK_BUILTIN_OBJ_SIZE) {
            if (p + 1u < e && cur.kinds[p + 1u] == TK_LPAREN) {
                int pd = 1; p += 2u;
                bool has_brace = false, has_colon = false;
                while (p < e && pd > 0) {
                    uint8_t ik = cur.kinds[p];
                    if (ik == TK_LBRACE) has_brace = true;
                    else if (ik == TK_COLON) has_colon = true;
                    if (ik == TK_LPAREN) pd++;
                    else if (ik == TK_RPAREN) pd--;
                    p++;
                }
                if ((k == TK_SIZEOF || k == TK_ALIGNOF) && has_brace && !has_colon) return false;
                p--;
                continue;
            }
            return false;
        }
        if (k == TK_IDENT) {
            uint64_t h = cur.ts->d_val[p];
            uint32_t no = cur.ts->d_off[p];
            uint32_t nl = cur.ts->d_len[p];
            if (ltabs) {
                int32_t li = ltabs->find_local_var(cur.src, h, cur.src + no, nl);
                if (li >= 0) {
                    if (ltabs->locals[li].kind == 3u || ltabs->locals[li].known_kind == 1u) continue;
                    return false;
                }
            }
            int32_t sid = tu_find_sym_ro(env, cur.src, env.sym_hash, h, cur.src + no, nl);
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) continue;
            if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2u &&
                p + 1u < e && cur.kinds[p + 1u] == TK_LPAREN) {
                int pd = 1; p += 2u;
                while (p < e && pd > 0) {
                    if (cur.kinds[p] == TK_LPAREN) pd++;
                    else if (cur.kinds[p] == TK_RPAREN) pd--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        }
        return false;
    }
    return true;
}

GPUCC_NOINLINE bool ce_apply_top(thread int64_t* vals, thread uint8_t* vct, thread uint8_t* ops, thread int& vsp, thread int& osp) {
    if (osp <= 0) return false;
    uint8_t o = ops[--osp];
    if (o == CEO_TERN_Q) return false;
    if (o == CEO_TERN_C) {
        if (vsp < 3) return false;
        int64_t f = vals[--vsp]; uint8_t fc = vct[vsp];
        int64_t t = vals[--vsp]; uint8_t tc = vct[vsp];
        int64_t c = vals[vsp - 1];
        vals[vsp - 1] = c ? t : f;
        vct[vsp - 1] = max(tc, fc);
        return true;
    }
    if (o >= CEO_UPLUS) {
        if (vsp < 1) return false;
        int i = vsp - 1;
        int64_t v = vals[i];
        uint8_t ct = vct[i];
        switch (o) {
            case CEO_UPLUS:  break;
            case CEO_UMINUS: v = (ct < 2u) ? (int64_t)(-(int32_t)v) : -v; break;
            case CEO_UBNOT:  v = (ct < 2u) ? ((ct == 1u) ? (int64_t)(uint64_t)(~(uint32_t)v) : (int64_t)(~(int32_t)v)) : ~v; break;
            case CEO_ULNOT:  v = (v == 0) ? 1 : 0; ct = 0u; break;
            case CEO_CAST_I8:  v = (int64_t)(int8_t)v; ct = 0u; break;
            case CEO_CAST_U8:  v = (int64_t)(uint8_t)v; ct = 0u; break;
            case CEO_CAST_I16: v = (int64_t)(int16_t)v; ct = 0u; break;
            case CEO_CAST_U16: v = (int64_t)(uint16_t)v; ct = 0u; break;
            case CEO_CAST_I32: v = (int64_t)(int32_t)v; ct = 0u; break;
            case CEO_CAST_U32: v = (int64_t)(uint32_t)v; ct = 1u; break;
            case CEO_CAST_I64: ct = 2u; break;
            case CEO_CAST_U64: ct = 3u; break;
        }
        vals[i] = v; vct[i] = ct;
        return true;
    }
    if (vsp < 2) return false;
    int64_t r = vals[--vsp]; uint8_t rc = vct[vsp];
    int64_t l = vals[vsp - 1]; uint8_t lc = vct[vsp - 1];
    uint8_t ct = max(lc, rc);
    bool u = (ct & 1u) != 0u;
    int64_t rv = 0;
    uint8_t out_ct = ct;
    switch (o) {
        case CEO_LOR:  rv = (l != 0 || r != 0) ? 1 : 0; out_ct = 0u; break;
        case CEO_LAND: rv = (l != 0 && r != 0) ? 1 : 0; out_ct = 0u; break;
        case CEO_BOR:  rv = l | r; break;
        case CEO_BXOR: rv = l ^ r; break;
        case CEO_BAND: rv = l & r; break;
        case CEO_EQ:   rv = (l == r) ? 1 : 0; out_ct = 0u; break;
        case CEO_NE:   rv = (l != r) ? 1 : 0; out_ct = 0u; break;
        case CEO_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); out_ct = 0u; break;
        case CEO_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); out_ct = 0u; break;
        case CEO_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); out_ct = 0u; break;
        case CEO_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); out_ct = 0u; break;
        case CEO_SHL:  rv = (lc < 2u) ? (int64_t)((lc == 1u) ? (uint64_t)((uint32_t)l << (r & 31)) : (int64_t)(int32_t)((uint32_t)l << (r & 31)))
                                      : (int64_t)((uint64_t)l << (r & 63)); out_ct = lc; break;
        case CEO_SHR:  rv = (lc < 2u) ? ((lc == 1u) ? (int64_t)(uint64_t)((uint32_t)l >> (r & 31)) : (int64_t)((int32_t)l >> (r & 31)))
                                      : ((lc == 3u) ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63))); out_ct = lc; break;
        case CEO_ADD:  rv = l + r; break;
        case CEO_SUB:  rv = l - r; break;
        case CEO_MUL:  rv = (int64_t)((uint64_t)l * (uint64_t)r); break;
        case CEO_DIV:  rv = (r == 0) ? 0 : (u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r)); break;
        case CEO_MOD:  rv = (r == 0) ? 0 : (u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r)); break;
        default: return false;
    }
    if (out_ct == 0u && o >= CEO_BOR && o <= CEO_MOD && o != CEO_SHL && o != CEO_SHR) rv = (int64_t)(int32_t)rv;
    else if (out_ct == 1u && o >= CEO_BOR && o <= CEO_MOD && o != CEO_SHL && o != CEO_SHR) rv = (int64_t)(uint32_t)rv;
    vals[vsp - 1] = rv;
    vct[vsp - 1] = out_ct;
    return true;
}

// Forward-simple type resolver for sizeof(T) / (T)cast inside constant expressions (ZERO recursion!)
GPUCC_NOINLINE uint32_t ce_parse_simple_type(thread TokCursor& cur, device TuEnv& env, const thread LocalTypedefTable* ltabs) {
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_EXTENSION) { cur.pos++; continue; }
        if (k == TK_ATTRIBUTE) { cur.pos++; if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
        if (k == TK_VOID) { hv = true; cur.pos++; continue; }
        if (k == TK_BOOL) { hb = true; cur.pos++; continue; }
        if (k == TK_CHAR_KW) { hc = true; cur.pos++; continue; }
        if (k == TK_SHORT) { hs = true; cur.pos++; continue; }
        if (k == TK_INT_KW) { hi = true; cur.pos++; continue; }
        if (k == TK_LONG) { lc++; cur.pos++; continue; }
        if (k == TK_FLOAT_KW || k == TK_FLOAT32) { hf = true; cur.pos++; continue; }
        if (k == TK_DOUBLE || k == TK_FLOAT64 || k == TK_FLOAT32X) { hd = true; cur.pos++; continue; }
        if (k == TK_FLOAT64X) { hd = true; lc = 1; cur.pos++; continue; }
        if (k == TK_SIGNED) { hsg = true; cur.pos++; continue; }
        if (k == TK_UNSIGNED) { hu = true; cur.pos++; continue; }
        if (k == TK_INT128) { ctid = hu ? TID_U128 : TID_I128; cur.pos++; continue; }
        if (k == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; cur.pos++; continue; }
        if ((k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) && cur.kind(1u) == TK_IDENT) {
            uint32_t tid = 0u;
            if (decl_lookup_tag_tid(env, cur.src, cur.tok_val(1u), cur.tok_str(1u), cur.tok_len(1u), tid, cur.hot)) {
                ctid = tid;
            } else {
                ctid = (k == TK_ENUM) ? TID_I32 : TID_I64;
            }
            cur.pos += 2u;
            continue;
        }
        if (k == TK_IDENT && ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
            if (ltabs) {
                int32_t lt = ltabs->find(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (lt >= 0) { ctid = (uint32_t)lt; cur.pos++; continue; }
            }
            uint32_t td = 0u;
            if (decl_lookup_typedef_tid(env, cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len(), td, cur.hot)) {
                ctid = td; cur.pos++; continue;
            }
            break;
        }
        break;
    }
    uint32_t tid = (ctid != UINT32_MAX) ? ctid :
                   hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                   hd ? (lc > 0 ? TID_F80 : TID_F64) :
                   hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                   hs ? (hu ? TID_U16 : TID_I16) :
                   (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                   hu ? TID_U32 : (hi ? TID_I32 : TID_I32);
    while (cur.match(TK_STAR)) {
        tid = tu_make_ptr(env, tid);
        while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) cur.pos++;
    }
    // Simple trailing array dims `[N]`
    while (cur.kind() == TK_LBRACK && cur.kind(1u) == TK_INT && cur.kind(2u) == TK_RBRACK) {
        tid = tu_make_array(env, tid, (uint32_t)cur.tok_val(1u), true);
        cur.pos += 3u;
    }
    (void)hsg;
    return tid;
}

// Layer-0 expression type resolver for sizeof(expr) / alignof(expr) and parse_typeof_spec (ZERO recursion!)
GPUCC_NOINLINE uint32_t ce_resolve_expr_type(
    TokCursor tp, device TuEnv& env, const thread LocalTypedefTable* ltabs)
{
    for (int u = 0; u < 4 && tp.pos < tp.end && tp.kind() == TK_TYPEOF && tp.kind(1u) == TK_LPAREN; u++) {
        tp.pos += 2u;
    }
    if (tp.pos + 1u < tp.end && tp.kind() == TK_GENERIC && tp.kind(1u) == TK_LPAREN) {
        tp.pos += 2u;
    }
    if (tp.pos >= tp.end) return UINT32_MAX;
    if (tp.kind() != TK_TYPEOF && is_type_start_tok(tp, env, ltabs)) {
        uint32_t tid = ce_parse_simple_type(tp, env, ltabs);
        while (tp.pos < tp.end && (tp.kind() == TK_STAR || tp.kind() == TK_CONST ||
               tp.kind() == TK_VOLATILE || tp.kind() == TK_RESTRICT)) {
            if (tp.kind() == TK_STAR) tid = tu_make_ptr(env, tid);
            tp.pos++;
        }
        return tid;
    }
    // Track prefix */& per paren depth so `(*(&t->rseq->rseq_cs))` applies inner `&` before outer `*`!
    uint8_t ops_stk[16]; // 0 = deref (*), 1 = addr (&)
    int pdep_base[12];
    int ops_cnt = 0;
    int pdep = 0;
    pdep_base[0] = 0;
    while (tp.pos < tp.end && pdep < 11) {
        uint8_t lk = tp.kind();
        if (lk == TK_LPAREN) {
            tp.pos++;
            pdep++;
            pdep_base[pdep] = ops_cnt;
        } else if (lk == TK_STAR || lk == TK_AMP) {
            if (ops_cnt < 16) ops_stk[ops_cnt++] = (lk == TK_AMP) ? 1u : 0u;
            tp.pos++;
        } else break;
    }
    uint32_t tid = UINT32_MAX;
    if (pdep > 0 && tp.pos < tp.end && is_type_start_tok(tp, env, ltabs)) {
        tid = ce_parse_simple_type(tp, env, ltabs);
        while (tp.pos < tp.end && (tp.kind() == TK_STAR || tp.kind() == TK_CONST ||
               tp.kind() == TK_VOLATILE || tp.kind() == TK_RESTRICT)) {
            if (tp.kind() == TK_STAR) tid = tu_make_ptr(env, tid);
            tp.pos++;
        }
        if (tp.pos < tp.end && tp.kind() == TK_RPAREN) {
            tp.pos++;
            pdep--;
            int cd = 0;
            while (tp.pos < tp.end) {
                uint8_t ck = tp.kind();
                if (ck == TK_LPAREN || ck == TK_LBRACK || ck == TK_LBRACE) cd++;
                else if (ck == TK_RPAREN || ck == TK_RBRACK || ck == TK_RBRACE) {
                    if (cd == 0) break;
                    cd--;
                }
                tp.pos++;
            }
        }
    } else if (tp.pos < tp.end && tp.kind() == TK_IDENT) {
        int32_t lv = ltabs ? ltabs->find_local_var(tp.src, tp.tok_val(), tp.tok_str(), tp.tok_len()) : -1;
        if (lv >= 0 && ltabs->locals[lv].type_id < env.max_types) {
            tid = ltabs->locals[lv].type_id;
        } else {
            int32_t sid = decl_find_sym(env, tp.src, env.sym_hash, tp.tok_val(), tp.tok_str(), tp.tok_len(), tp.hot);
            if (sid >= 0 && env.syms[sid].type_id < env.max_types) tid = env.syms[sid].type_id;
        }
        tp.pos++;
    } else if (tp.pos < tp.end && tp.kind() == TK_INT) {
        uint16_t fl = tp.tok_flags();
        bool is_u = (fl & TF_UNSIGNED) != 0u;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0u;
        tid = is_l ? (is_u ? TID_U64 : TID_I64) : (is_u ? TID_U32 : TID_I32);
        tp.pos++;
    } else if (tp.pos < tp.end && tp.kind() == TK_CHAR) {
        tid = TID_I32;
        tp.pos++;
    } else if (tp.pos < tp.end && tp.kind() == TK_FLOAT) {
        tid = TID_F64;
        tp.pos++;
    }
    while (tp.pos < tp.end && tid != UINT32_MAX && tid < env.max_types) {
        uint8_t tk2 = tp.kind();
        if (tk2 == TK_RPAREN) {
            int base = pdep_base[pdep];
            while (ops_cnt > base && tid != UINT32_MAX && tid < env.max_types) {
                uint8_t op = ops_stk[--ops_cnt];
                if (op == 1u) {
                    tid = tu_make_ptr(env, tid);
                } else if (env.types[tid].kind == TY_PTR || env.types[tid].kind == TY_ARRAY) {
                    tid = env.types[tid].base;
                } else {
                    tid = UINT32_MAX;
                }
            }
            if (pdep == 0) break;
            pdep--;
            tp.pos++;
        } else if ((tk2 == TK_DOT || tk2 == TK_ARROW) && tp.kind(1u) == TK_IDENT) {
            if (tk2 == TK_ARROW && (env.types[tid].kind == TY_PTR || env.types[tid].kind == TY_ARRAY)) {
                tid = env.types[tid].base;
            }
            FieldRec f = {}; uint32_t ex = 0u;
            if (tid < env.max_types && tu_find_field(env, tp.src, tid, tp.ts->d_val[tp.pos + 1u],
                                                     tp.src + tp.ts->d_off[tp.pos + 1u], tp.ts->d_len[tp.pos + 1u], f, ex)) {
                tid = f.type_id;
            } else { tid = UINT32_MAX; break; }
            tp.pos += 2u;
        } else if (tk2 == TK_LBRACK) {
            tp.skip_balanced(TK_LBRACK, TK_RBRACK);
            if (env.types[tid].kind == TY_PTR || env.types[tid].kind == TY_ARRAY) {
                tid = env.types[tid].base;
            } else { tid = UINT32_MAX; break; }
        } else if (tk2 == TK_LPAREN) {
            tp.skip_balanced(TK_LPAREN, TK_RPAREN);
            if (env.types[tid].kind == TY_PTR && env.types[tid].base < env.max_types &&
                env.types[env.types[tid].base].kind == TY_FUNC) {
                tid = env.types[tid].base;
            }
            if (env.types[tid].kind == TY_FUNC) {
                tid = env.types[tid].base;
            } else { tid = UINT32_MAX; break; }
        } else break;
    }
    while (ops_cnt > 0 && tid != UINT32_MAX && tid < env.max_types) {
        uint8_t op = ops_stk[--ops_cnt];
        if (op == 1u) tid = tu_make_ptr(env, tid);
        else if (env.types[tid].kind == TY_PTR || env.types[tid].kind == TY_ARRAY) tid = env.types[tid].base;
        else tid = UINT32_MAX;
    }
    return (tid != UINT32_MAX && tid < env.max_types) ? tid : UINT32_MAX;
}

GPUCC_NOINLINE int64_t eval_const_expr_iter(
    thread TokCursor& cur, device TuEnv& env,
    const thread LocalTypedefTable* ltabs = nullptr,
    bool stop_at_comma = true)
{
    int64_t vals[48];
    uint8_t vct[48];
    uint8_t ops[48];
    int vsp = 0, osp = 0;
    int pdepth = 0;
    bool expect_val = true;

    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_EOF || k == TK_SEMI || k == TK_RBRACK || k == TK_RBRACE || k == TK_ASSIGN) break;
        if (k == TK_COMMA && stop_at_comma && pdepth == 0) break;
        if (k == TK_EXTENSION) { cur.pos++; continue; }

        if (expect_val) {
            if (k == TK_LPAREN) {
                TokCursor tp = cur; tp.pos++;
                if (is_type_start_tok(tp, env, ltabs)) {
                    uint32_t ctid = ce_parse_simple_type(tp, env, ltabs);
                    if (tp.match(TK_RPAREN)) {
                        cur.pos = tp.pos;
                        TypeRec ct = env.types[ctid];
                        uint8_t cast_op = CEO_CAST_I64;
                        if (ct.kind == TY_I8) cast_op = CEO_CAST_I8;
                        else if (ct.kind == TY_U8 || ct.kind == TY_BOOL) cast_op = CEO_CAST_U8;
                        else if (ct.kind == TY_I16) cast_op = CEO_CAST_I16;
                        else if (ct.kind == TY_U16) cast_op = CEO_CAST_U16;
                        else if (ct.kind == TY_I32 || ct.kind == TY_ENUM) cast_op = CEO_CAST_I32;
                        else if (ct.kind == TY_U32) cast_op = CEO_CAST_U32;
                        else if (ct.kind == TY_U64 || ct.kind == TY_PTR) cast_op = CEO_CAST_U64;
                        if (osp < 48) ops[osp++] = cast_op;
                        continue;
                    }
                }
                if (osp < 48) ops[osp++] = CEO_LPAREN;
                pdepth++; cur.pos++;
                continue;
            }
            if (k == TK_PLUS)  { if (osp < 48) ops[osp++] = CEO_UPLUS; cur.pos++; continue; }
            if (k == TK_MINUS) { if (osp < 48) ops[osp++] = CEO_UMINUS; cur.pos++; continue; }
            if (k == TK_TILDE) { if (osp < 48) ops[osp++] = CEO_UBNOT; cur.pos++; continue; }
            if (k == TK_BANG)  { if (osp < 48) ops[osp++] = CEO_ULNOT; cur.pos++; continue; }
            if (k == TK_INT || k == TK_CHAR) {
                uint64_t uv = cur.tok_val();
                uint16_t fl = cur.tok_flags();
                uint8_t ct = 0u;
                if (k == TK_INT) {
                    bool is_u = (fl & TF_UNSIGNED) != 0u;
                    bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0u;
                    if (is_l) ct = is_u ? 3u : 2u;
                    else if (is_u) ct = (uv > 0xFFFFFFFFull) ? 3u : 1u;
                    else ct = (uv > 0x7FFFFFFFull) ? ((uv > 0xFFFFFFFFull) ? 2u : 1u) : 0u;
                }
                if (vsp < 48) { vals[vsp] = (int64_t)uv; vct[vsp] = ct; vsp++; }
                cur.pos++; expect_val = false; continue;
            }
            if (k == TK_FLOAT) {
                soft_f64 dv = f64_from_bits(cur.tok_val());
                if (vsp < 48) { vals[vsp] = f64_to_i64(dv); vct[vsp] = 2u; vsp++; }
                cur.pos++; expect_val = false; continue;
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF) {
                bool is_al = (k == TK_ALIGNOF);
                cur.pos++;
                uint32_t sz = 0u;
                if (cur.kind() == TK_LPAREN) {
                    TokCursor tp = cur; tp.pos++;
                    if (tp.kind() == TK_STRUCT && tp.kind(1u) == TK_LBRACE) {
                        tp.pos++;
                        tp.skip_balanced(TK_LBRACE, TK_RBRACE);
                        sz = 0u;
                        cur.pos = tp.pos;
                        cur.match(TK_RPAREN);
                    } else if (tp.kind() != TK_TYPEOF && is_type_start_tok(tp, env, ltabs)) {
                        uint32_t tid = ce_parse_simple_type(tp, env, ltabs);
                        mark_if_incomplete_deferred(cur, env, tid);
                        sz = is_al ? (uint32_t)env.types[tid].align : env.types[tid].size;
                        cur.pos = tp.pos;
                        cur.match(TK_RPAREN);
                    } else if (tp.kind() == TK_STR) {
                        uint32_t sl = tp.tok_len();
                        sz = is_al ? 1u : (sl >= 2u ? (sl - 1u) : 1u);
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    } else {
                        uint32_t tid = ce_resolve_expr_type(tp, env, ltabs);
                        if (tid != UINT32_MAX && tid < env.max_types) {
                            mark_if_incomplete_deferred(cur, env, tid);
                            sz = is_al ? (uint32_t)env.types[tid].align : env.types[tid].size;
                        } else {
                            sz = 4u;
                        }
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    }
                } else if (cur.kind() == TK_IDENT) {
                    uint32_t tid = UINT32_MAX;
                    int32_t lv = ltabs ? ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len()) : -1;
                    if (lv >= 0 && ltabs->locals[lv].type_id < env.max_types) {
                        tid = ltabs->locals[lv].type_id;
                    } else {
                        int32_t sid = decl_find_sym(env, cur.src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len(), cur.hot);
                        if (sid >= 0 && env.syms[sid].type_id < env.max_types) tid = env.syms[sid].type_id;
                    }
                    if (tid != UINT32_MAX && tid < env.max_types) {
                        mark_if_incomplete_deferred(cur, env, tid);
                        TypeRec tt = env.types[tid];
                        sz = is_al ? (uint32_t)tt.align : tt.size;
                    }
                    cur.pos++;
                }
                if (vsp < 48) { vals[vsp] = (int64_t)sz; vct[vsp] = 3u; vsp++; }
                expect_val = false; continue;
            }
            if (k == TK_BUILTIN_OFFSETOF) {
                cur.pos++;
                uint32_t off = 0u;
                if (cur.match(TK_LPAREN)) {
                    uint32_t stid = ce_parse_simple_type(cur, env, ltabs);
                    mark_if_incomplete_deferred(cur, env, stid);
                    if (cur.match(TK_COMMA)) {
                        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                            if (cur.kind() == TK_IDENT) {
                                FieldRec f = {};
                                uint32_t ex = 0u;
                                if (tu_find_field(env, cur.src, stid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                                    off += ex + f.offset;
                                    stid = f.type_id;
                                    mark_if_incomplete_deferred(cur, env, stid);
                                }
                                cur.pos++;
                            } else if (cur.kind() == TK_DOT) {
                                cur.pos++;
                            } else if (cur.kind() == TK_LBRACK) {
                                cur.pos++;
                                if (cur.kind() == TK_INT && env.types[stid].kind == TY_ARRAY) {
                                    stid = env.types[stid].base;
                                    off += (uint32_t)cur.tok_val() * env.types[stid].size;
                                }
                                while (cur.pos < cur.end && cur.kind() != TK_RBRACK) cur.pos++;
                                cur.match(TK_RBRACK);
                            } else break;
                        }
                    }
                    cur.match(TK_RPAREN);
                }
                if (vsp < 48) { vals[vsp] = (int64_t)off; vct[vsp] = 3u; vsp++; }
                expect_val = false; continue;
            }
            if (k == TK_BUILTIN_OBJ_SIZE) {
                cur.pos++;
                int64_t val = -1ll;
                if (cur.kind() == TK_LPAREN) {
                    uint32_t as = cur.pos + 1u;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t ae = (cur.pos > as) ? (cur.pos - 1u) : as;
                    int d = 0; uint32_t cp = as;
                    while (cp < ae) {
                        uint8_t tk = cur.kinds[cp];
                        if (tk == TK_LPAREN) d++;
                        else if (tk == TK_RPAREN) { if (d == 0) break; d--; }
                        else if (tk == TK_COMMA && d == 0) break;
                        cp++;
                    }
                    int64_t os_type = 0ll;
                    if (cp < ae && cur.kinds[cp] == TK_COMMA) {
                        uint32_t tp = cp + 1u;
                        while (tp < ae && cur.kinds[tp] == TK_LPAREN) tp++;
                        if (tp < ae && cur.kinds[tp] == TK_INT) os_type = (int64_t)cur.vals[tp];
                    }
                    val = (os_type & 2ll) ? 0ll : -1ll;
                }
                if (vsp < 48) { vals[vsp] = val; vct[vsp] = 0u; vsp++; }
                expect_val = false; continue;
            }
            if (k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_EXPECT) {
                cur.pos++;
                int64_t val = 0;
                if (cur.kind() == TK_LPAREN) {
                    uint32_t arg_s = cur.pos + 1u;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1u) : arg_s;
                    if (k == TK_BUILTIN_CONSTANT_P) {
                        val = ce_span_is_pure_const(cur, env, ltabs, arg_s, arg_e) ? 1 : 0;
                    }
                }
                if (vsp < 48) { vals[vsp] = val; vct[vsp] = 0u; vsp++; }
                expect_val = false; continue;
            }
            if (k == TK_IDENT) {
                int64_t iv = 0;
                uint8_t iv_ct = 0u;
                bool matched_inl2 = false;
                if (ltabs) {
                    int32_t lv = ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (lv >= 0 && (ltabs->locals[lv].kind == 3u || ltabs->locals[lv].known_kind == 1u)) {
                        iv = ltabs->locals[lv].enum_val;
                        if (ltabs->locals[lv].known_kind == 1u) {
                            iv_ct = ce_ct_from_tid(env, ltabs->locals[lv].type_id);
                        }
                    } else {
                        int32_t sid = decl_find_sym(env, cur.src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len(), cur.hot);
                        if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) iv = env.syms[sid].val;
                        else if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2u && cur.kind(1u) == TK_LPAREN) {
                            uint64_t uv = ((uint64_t)env.syms[sid].body_end << 32) | (uint64_t)env.syms[sid].body_start;
                            iv = (int64_t)uv;
                            matched_inl2 = true;
                        }
                    }
                } else {
                    int32_t sid = decl_find_sym(env, cur.src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len(), cur.hot);
                    if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) iv = env.syms[sid].val;
                    else if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2u && cur.kind(1u) == TK_LPAREN) {
                        uint64_t uv = ((uint64_t)env.syms[sid].body_end << 32) | (uint64_t)env.syms[sid].body_start;
                        iv = (int64_t)uv;
                        matched_inl2 = true;
                    }
                }
                if (vsp < 48) { vals[vsp] = iv; vct[vsp] = iv_ct; vsp++; }
                cur.pos++;
                if (matched_inl2 && cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                expect_val = false; continue;
            }
            break;
        }

        // Operator position
        if (k == TK_RPAREN) {
            if (pdepth == 0) break;
            while (osp > 0 && ops[osp - 1] != CEO_LPAREN) {
                if (!ce_apply_top(vals, vct, ops, vsp, osp)) break;
            }
            if (osp > 0 && ops[osp - 1] == CEO_LPAREN) osp--;
            pdepth--; cur.pos++;
            continue;
        }
        if (k == TK_COLON) {
            // Stop at colon if there's no matching '?' on operator stack (e.g. bitfield width `int x:3;` or case label)
            bool has_q = false;
            for (int q = osp - 1; q >= 0 && ops[q] != CEO_LPAREN; q--) {
                if (ops[q] == CEO_TERN_Q) { has_q = true; break; }
            }
            if (!has_q) break;
            while (osp > 0 && ops[osp - 1] != CEO_LPAREN && ops[osp - 1] != CEO_TERN_Q) {
                if (!ce_apply_top(vals, vct, ops, vsp, osp)) break;
            }
            if (osp > 0 && ops[osp - 1] == CEO_TERN_Q) ops[osp - 1] = CEO_TERN_C;
            cur.pos++; expect_val = true;
            continue;
        }
        uint8_t op = 0xFFu;
        switch (k) {
            case TK_QUEST:   op = CEO_TERN_Q; break;
            case TK_LOR:     op = CEO_LOR; break;
            case TK_LAND:    op = CEO_LAND; break;
            case TK_PIPE:    op = CEO_BOR; break;
            case TK_CARET:   op = CEO_BXOR; break;
            case TK_AMP:     op = CEO_BAND; break;
            case TK_EQ:      op = CEO_EQ; break;
            case TK_NE:      op = CEO_NE; break;
            case TK_LT:      op = CEO_LT; break;
            case TK_LE:      op = CEO_LE; break;
            case TK_GT:      op = CEO_GT; break;
            case TK_GE:      op = CEO_GE; break;
            case TK_SHL:     op = CEO_SHL; break;
            case TK_SHR:     op = CEO_SHR; break;
            case TK_PLUS:    op = CEO_ADD; break;
            case TK_MINUS:   op = CEO_SUB; break;
            case TK_STAR:    op = CEO_MUL; break;
            case TK_SLASH:   op = CEO_DIV; break;
            case TK_PERCENT: op = CEO_MOD; break;
            default: break;
        }
        if (op == 0xFFu) break;
        cur.pos++;
        if (op == CEO_TERN_Q) {
            while (osp > 0 && ops[osp - 1] != CEO_LPAREN && ce_prec(ops[osp - 1]) > ce_prec(CEO_TERN_Q)) {
                if (!ce_apply_top(vals, vct, ops, vsp, osp)) break;
            }
            if (osp < 48) ops[osp++] = CEO_TERN_Q;
        } else {
            uint8_t pr = ce_prec(op);
            while (osp > 0 && ops[osp - 1] != CEO_LPAREN && ops[osp - 1] != CEO_TERN_Q && ce_prec(ops[osp - 1]) >= pr) {
                if (!ce_apply_top(vals, vct, ops, vsp, osp)) break;
            }
            if (osp < 48) ops[osp++] = op;
        }
        expect_val = true;
    }

    while (osp > 0) {
        if (!ce_apply_top(vals, vct, ops, vsp, osp)) break;
    }
    return (vsp > 0) ? vals[vsp - 1] : 0;
}

inline int64_t parse_const_expr(thread TokCursor& cur, device TuEnv& env, int = 0) {
    return eval_const_expr_iter(cur, env, nullptr, true);
}
inline int64_t eval_const_expr_lt(thread TokCursor& cur, device TuEnv& env, const thread LocalTypedefTable* ltabs, int = 0) {
    return eval_const_expr_iter(cur, env, ltabs, true);
}

// Flat zero-recursion evaluator for constant ternary / __builtin_expect / `expr & 0` spans
GPUCC_NOINLINE bool eval_const_ternary_span(
    TokCursor cur,
    device TuEnv& env,
    const thread LocalTypedefTable* ltabs,
    uint32_t s,
    uint32_t e,
    thread int64_t& out_val)
{
    for (int iter = 0; iter < 6; iter++) {
        // Peel outer matching parens and TK_BUILTIN_EXPECT(expr, hint)
        for (int p_it = 0; p_it < 6; p_it++) {
            bool peeled = false;
            while (s < e && cur.kinds[s] == TK_LPAREN && cur.kinds[e - 1u] == TK_RPAREN) {
                int pd = 0; bool wraps = true;
                for (uint32_t p = s; p + 1u < e; p++) {
                    if (cur.kinds[p] == TK_LPAREN) pd++;
                    else if (cur.kinds[p] == TK_RPAREN) { pd--; if (pd == 0) { wraps = false; break; } }
                }
                if (!wraps) break;
                s++; e--; peeled = true;
            }
            if (s + 3u < e && cur.kinds[s] == TK_BUILTIN_EXPECT && cur.kinds[s + 1u] == TK_LPAREN) {
                int pd = 1; uint32_t comma = UINT32_MAX, rp = e;
                for (uint32_t p = s + 2u; p < e; p++) {
                    uint8_t pk = cur.kinds[p];
                    if (pk == TK_LPAREN) pd++;
                    else if (pk == TK_RPAREN) { pd--; if (pd == 0) { rp = p; break; } }
                    else if (pk == TK_COMMA && pd == 1 && comma == UINT32_MAX) comma = p;
                }
                if (rp == e - 1u && comma != UINT32_MAX && comma > s + 2u) {
                    s = s + 2u; e = comma; peeled = true;
                }
            }
            if (!peeled) break;
        }
        if (s >= e) return false;
        // Scan for top-level `?:`
        uint32_t qp = UINT32_MAX, cp = UINT32_MAX;
        int pd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t pk = cur.kinds[p];
            if (pk == TK_LPAREN || pk == TK_LBRACK || pk == TK_LBRACE) pd++;
            else if (pk == TK_RPAREN || pk == TK_RBRACK || pk == TK_RBRACE) { if (pd > 0) pd--; }
            else if (pd == 0) {
                if (pk == TK_QUEST) {
                    if (qp == UINT32_MAX) qp = p;
                    else qd++;
                } else if (pk == TK_COLON && qp != UINT32_MAX) {
                    if (qd == 0) { cp = p; break; }
                    qd--;
                }
            }
        }
        if (qp != UINT32_MAX && cp != UINT32_MAX && qp > s && cp > qp + 1u && cp + 1u < e) {
            uint32_t cs = s, ce = qp;
            while (cs < ce && cur.kinds[cs] == TK_LPAREN && cur.kinds[ce - 1u] == TK_RPAREN) {
                int cpd = 0; bool wraps = true;
                for (uint32_t p = cs; p + 1u < ce; p++) {
                    if (cur.kinds[p] == TK_LPAREN) cpd++;
                    else if (cur.kinds[p] == TK_RPAREN) { cpd--; if (cpd == 0) { wraps = false; break; } }
                }
                if (!wraps) break;
                cs++; ce--;
            }
            int64_t cond_val = 0ll;
            bool cond_ok = false;
            if (cs + 2u < ce && cur.kinds[cs] == TK_BUILTIN_CONSTANT_P && cur.kinds[cs + 1u] == TK_LPAREN) {
                int cpd = 1; uint32_t p = cs + 2u;
                while (p < ce && cpd > 0) {
                    if (cur.kinds[p] == TK_LPAREN) cpd++;
                    else if (cur.kinds[p] == TK_RPAREN) cpd--;
                    p++;
                }
                if (p == ce) {
                    uint32_t as = cs + 2u, ae = ce - 1u;
                    // Inline 2-iteration ternary fold on argument of __builtin_constant_p(...)
                    for (int ai = 0; ai < 2; ai++) {
                        while (as < ae && cur.kinds[as] == TK_LPAREN && cur.kinds[ae - 1u] == TK_RPAREN) {
                            int apd = 0; bool wraps = true;
                            for (uint32_t q = as; q + 1u < ae; q++) {
                                if (cur.kinds[q] == TK_LPAREN) apd++;
                                else if (cur.kinds[q] == TK_RPAREN) { apd--; if (apd == 0) { wraps = false; break; } }
                            }
                            if (!wraps) break;
                            as++; ae--;
                        }
                        uint32_t aqp = UINT32_MAX, acp = UINT32_MAX;
                        int apd = 0, aqd = 0;
                        for (uint32_t q = as; q < ae; q++) {
                            uint8_t ak = cur.kinds[q];
                            if (ak == TK_LPAREN || ak == TK_LBRACK || ak == TK_LBRACE) apd++;
                            else if (ak == TK_RPAREN || ak == TK_RBRACK || ak == TK_RBRACE) { if (apd > 0) apd--; }
                            else if (apd == 0) {
                                if (ak == TK_QUEST) { if (aqp == UINT32_MAX) aqp = q; else aqd++; }
                                else if (ak == TK_COLON && aqp != UINT32_MAX) {
                                    if (aqd == 0) { acp = q; break; }
                                    aqd--;
                                }
                            }
                        }
                        if (aqp != UINT32_MAX && acp != UINT32_MAX && aqp > as && acp > aqp + 1u && acp + 1u < ae &&
                            ce_span_is_pure_const(cur, env, ltabs, as, aqp)) {
                            TokCursor cc = cur; cc.pos = as; cc.end = aqp;
                            int64_t av = eval_const_expr_lt(cc, env, ltabs);
                            if (cc.pos == aqp) {
                                if (av != 0ll) { as = aqp + 1u; ae = acp; }
                                else { as = acp + 1u; }
                                continue;
                            }
                        }
                        break;
                    }
                    cond_val = ce_span_is_pure_const(cur, env, ltabs, as, ae) ? 1ll : 0ll;
                    cond_ok = true;
                }
            }
            if (!cond_ok && ce_span_is_pure_const(cur, env, ltabs, cs, ce)) {
                TokCursor cc = cur; cc.pos = cs; cc.end = ce;
                cond_val = eval_const_expr_lt(cc, env, ltabs);
                if (cc.pos == ce) cond_ok = true;
            }
            if (!cond_ok) return false;
            if (cond_val != 0ll) { s = qp + 1u; e = cp; }
            else { s = cp + 1u; }
            continue;
        }
        // No top-level ternary: check pure const
        if (ce_span_is_pure_const(cur, env, ltabs, s, e)) {
            TokCursor cc = cur; cc.pos = s; cc.end = e;
            int64_t v = eval_const_expr_lt(cc, env, ltabs);
            if (cc.pos == e) { out_val = v; return true; }
        }
        // Handle top-level `expr & 0` or `0 & expr`
        pd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t pk = cur.kinds[p];
            if (pk == TK_LPAREN || pk == TK_LBRACK || pk == TK_LBRACE) pd++;
            else if (pk == TK_RPAREN || pk == TK_RBRACK || pk == TK_RBRACE) { if (pd > 0) pd--; }
            else if (pd == 0 && pk == TK_AMP && p > s && p + 1u < e) {
                if (ce_span_is_pure_const(cur, env, ltabs, p + 1u, e)) {
                    TokCursor cc = cur; cc.pos = p + 1u; cc.end = e;
                    if (eval_const_expr_lt(cc, env, ltabs) == 0ll && cc.pos == e) { out_val = 0ll; return true; }
                }
                if (ce_span_is_pure_const(cur, env, ltabs, s, p)) {
                    TokCursor cc = cur; cc.pos = s; cc.end = p;
                    if (eval_const_expr_lt(cc, env, ltabs) == 0ll && cc.pos == p) { out_val = 0ll; return true; }
                }
            }
        }
        return false;
    }
    return false;
}

// ============================================================
// Iterative Declarator Parser (handles (*(*fp)[4])(int, char*)!)
// ============================================================
struct DeclSuffix {
    uint8_t  kind;  // 1 = array, 2 = func
    uint8_t  flags; // bit 0 = complete / variadic
    uint16_t pcnt;
    uint32_t data;
};

struct DeclGroupFrame {
    uint32_t saved_end;
    DeclSuffix sufs[8];
    int      nsuf;
};

// Simple non-recursive type-specifier parser (struct bodies handled by iterative helper below!)
GPUCC_NOINLINE uint32_t parse_enum_spec(thread TokCursor& cur, device TuEnv& env, const thread LocalTypedefTable* ltabs) {
    cur.pos++; // consume TK_ENUM
    uint16_t ef = 0u, ea = 0u;
    skip_gnu_attrs(cur, env, ef, ea);
    int32_t tag_sid = -1;
    uint32_t tid = UINT32_MAX;
    if (cur.kind() == TK_IDENT) {
        uint64_t th = cur.tok_val();
        uint32_t to = cur.tok_off(), tl = cur.tok_len();
        cur.pos++;
        tag_sid = decl_find_sym(env, cur.src, env.tag_hash, th, cur.src + to, tl, cur.hot);
        if (tag_sid >= 0) tid = env.syms[tag_sid].type_id;
        else {
            TypeRec tr = {}; tr.kind = TY_ENUM; tr.is_complete = 1u; tr.size = 4u; tr.align = 4u;
            tid = tu_alloc_type(env, tr);
            SymRec sr = {}; sr.name_hash = th; sr.name_off = tu_tag_src_off(env, cur.src, to); sr.name_len = tl;
            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 1u;
            decl_add_sym(env, env.tag_hash, sr, cur.hot);
        }
    }
    if (cur.match(TK_LBRACE)) {
        if (tid == UINT32_MAX) {
            TypeRec tr = {}; tr.kind = TY_ENUM; tr.is_complete = 1u; tr.size = 4u; tr.align = 4u;
            tid = tu_alloc_type(env, tr);
        }
        int64_t next_val = 0;
        while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
            if (cur.kind() == TK_IDENT) {
                uint64_t eh = cur.tok_val();
                uint32_t eo = cur.tok_off(), el = cur.tok_len();
                cur.pos++;
                if (cur.match(TK_ASSIGN)) {
                    next_val = eval_const_expr_iter(cur, env, ltabs, true);
                }
                int32_t ex = decl_find_sym(env, cur.src, env.sym_hash, eh, cur.src + eo, el, cur.hot);
                if (ex < 0) {
                    SymRec sr = {}; sr.name_hash = eh; sr.name_off = tu_tag_src_off(env, cur.src, eo); sr.name_len = el;
                    sr.type_id = TID_I32; sr.kind = SYM_ENUMVAL; sr.is_defined = 1u; sr.val = next_val;
                    decl_add_sym(env, env.sym_hash, sr, cur.hot);
                } else {
                    env.syms[ex].kind = SYM_ENUMVAL;
                    env.syms[ex].val = next_val;
                    decl_hot_update_sym(env, eh, el, ex, SYM_ENUMVAL, TID_I32, cur.hot);
                }
                next_val++;
                cur.match(TK_COMMA);
            } else {
                cur.pos++;
            }
        }
        cur.match(TK_RBRACE);
        skip_gnu_attrs(cur, env, ef, ea);
    }
    return (tid != UINT32_MAX) ? tid : TID_I32;
}

// Forward-friendly struct/union/enum/type-specifier parser backed by explicit stack (ZERO recursion!)
struct StructParseFrame {
    uint32_t tid;
    uint32_t fstart;
    uint32_t nf;
    uint32_t saved_end;
    uint16_t flags;
    uint16_t align_ov;
    uint8_t  is_union;
    uint8_t  is_packed;
    uint8_t  in_field_decl;
    uint8_t  pad;
    uint32_t field_base_tid;
    uint16_t field_flags;
    uint16_t field_align;
};

// Parse a complete C declarator iteratively (supports `int (*(*p)[4])(int, char*)`!)
// Note: when encountering a parameter list `(params...)`, calls `decl_parse_type_spec_iter`
// ONLY via a flat non-recursive loop? Wait: to guarantee ZERO recursion cycles in the call graph,
// we inline the complete type-spec + struct-body loop right inside `decl_parse_type_and_decl`!
// Actually even simpler: split into strictly layered functions (strict DAG, zero cycles!):
//   Layer 0: skip_gnu_attrs, layout_struct_fields_dev, eval_const_expr_iter
//   Layer 1: parse_enum_spec (only calls Layer 0)
//   Layer 2: parse_type_and_declarator_iter (self-contained explicit stack for nested structs & grouped declarators & func params!)
struct ParamWorkFrame {
    uint32_t return_tid;
    uint32_t saved_end;
    uint32_t pstart;
    uint32_t pcount;
    uint32_t is_variadic;
};

// Parse GNU `typeof(...)` / `__typeof__(...)` type specifier (strictly DAG, ZERO recursion!).
// Handles direct types (`typeof(u32)`), expressions (`typeof(*p)`), nested `typeof(typeof(...))`,
// and C casts inside expressions (`typeof(*((insn_byte_t *)(insn)->next_byte))`, `typeof(((struct foo *)p)->bar)`).
GPUCC_NOINLINE uint32_t parse_typeof_spec(
    thread TokCursor& cur, device TuEnv& env, const thread LocalTypedefTable* ltabs)
{
    cur.pos++;
    if (cur.kind() != TK_LPAREN) return TID_I64;
    TokCursor tp = cur;
    tp.pos++;
    // Narrow tp.end to the matching ')' of typeof(...)
    uint32_t typeof_rp = tp.pos;
    int tpd = 1;
    while (typeof_rp < cur.end && tpd > 0) {
        uint8_t pk = cur.kinds[typeof_rp];
        if (pk == TK_LPAREN) tpd++;
        else if (pk == TK_RPAREN) { tpd--; if (tpd == 0) break; }
        typeof_rp++;
    }
    tp.end = typeof_rp;
    for (int u = 0; u < 8 && tp.pos < tp.end; u++) {
        if (tp.kind() == TK_TYPEOF && tp.kind(1u) == TK_LPAREN) {
            uint32_t rp = tp.pos + 2u; int pd = 1;
            while (rp < tp.end && pd > 0) {
                uint8_t pk = cur.kinds[rp];
                if (pk == TK_LPAREN) pd++;
                else if (pk == TK_RPAREN) { pd--; if (pd == 0) break; }
                rp++;
            }
            tp.pos += 2u; tp.end = rp;
            continue;
        }
        if (tp.pos + 1u < tp.end && tp.kind() == TK_GENERIC && tp.kind(1u) == TK_LPAREN) {
            tp.pos += 2u;
            continue;
        }
        if (tp.pos + 1u < tp.end && tp.kind() == TK_BUILTIN_CHOOSE_EXPR && tp.kind(1u) == TK_LPAREN) {
            uint32_t arg_s = tp.pos + 2u;
            uint32_t c1 = UINT32_MAX, c2 = UINT32_MAX, rp = tp.end;
            int pd = 1;
            for (uint32_t p = arg_s; p < tp.end; p++) {
                uint8_t pk = cur.kinds[p];
                if (pk == TK_LPAREN || pk == TK_LBRACK || pk == TK_LBRACE) pd++;
                else if (pk == TK_RPAREN || pk == TK_RBRACK || pk == TK_RBRACE) {
                    pd--;
                    if (pd == 0) { rp = p; break; }
                } else if (pk == TK_COMMA && pd == 1) {
                    if (c1 == UINT32_MAX) c1 = p;
                    else if (c2 == UINT32_MAX) c2 = p;
                }
            }
            if (c1 != UINT32_MAX && c2 != UINT32_MAX && rp > c2) {
                // Lightweight evaluator for __builtin_choose_expr(cond, e1, e2) WITHOUT calling eval_const_expr_iter
                // (avoids AGX LLVM IR blowup in k_arch_d_parse_* kernels!). Handles integer literals and
                // `sizeof(a) <relop> sizeof(b) | N` used by Linux __inttype() / __typefits().
                int64_t cond_val = 0;
                uint32_t cp = arg_s;
                while (cp < c1 && cur.kinds[cp] == TK_LPAREN) cp++;
                if (cp < c1 && cur.kinds[cp] == TK_INT) {
                    cond_val = (int64_t)cur.vals[cp];
                } else if (cp < c1 && cur.kinds[cp] == TK_SIZEOF) {
                    int64_t lhs = 0, rhs = 0;
                    uint8_t rk = 0u;
                    for (int side = 0; side < 2 && cp < c1; side++) {
                        int64_t v = 0;
                        if (cur.kinds[cp] == TK_INT) {
                            v = (int64_t)cur.vals[cp++];
                        } else if (cur.kinds[cp] == TK_SIZEOF && cp + 1u < c1 && cur.kinds[cp + 1u] == TK_LPAREN) {
                            TokCursor sc = tp; sc.pos = cp + 2u; sc.end = c1;
                            uint32_t tid = ce_resolve_expr_type(sc, env, ltabs);
                            uint32_t srp = cp + 2u; int spd = 1;
                            while (srp < c1 && spd > 0) {
                                if (cur.kinds[srp] == TK_LPAREN) spd++;
                                else if (cur.kinds[srp] == TK_RPAREN) { spd--; if (spd == 0) break; }
                                srp++;
                            }
                            cp = (srp < c1) ? (srp + 1u) : c1;
                            v = (tid != UINT32_MAX && tid < env.max_types) ? (int64_t)env.types[tid].size : 4;
                        }
                        if (side == 0) {
                            lhs = v;
                            if (cp < c1) rk = cur.kinds[cp++];
                        } else {
                            rhs = v;
                        }
                    }
                    if (rk == TK_LE) cond_val = (lhs <= rhs);
                    else if (rk == TK_LT) cond_val = (lhs < rhs);
                    else if (rk == TK_GE) cond_val = (lhs >= rhs);
                    else if (rk == TK_GT) cond_val = (lhs > rhs);
                    else if (rk == TK_EQ) cond_val = (lhs == rhs);
                    else if (rk == TK_NE) cond_val = (lhs != rhs);
                }
                if (cond_val != 0) { tp.pos = c1 + 1u; tp.end = c2; }
                else { tp.pos = c2 + 1u; tp.end = rp; }
                continue;
            }
        }
        break;
    }
    uint32_t tid = ce_resolve_expr_type(tp, env, ltabs);
    uint32_t res_tid = (tid != UINT32_MAX && tid < env.max_types) ? tid : TID_I64;
    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
    return res_tid;
}

GPUCC_NOINLINE bool parse_struct_body_fields_dev(
    device const TokenStreamSoA& ts,
    device TuEnv& env,
    uint32_t root_tid,
    uint32_t root_bs,
    uint32_t root_be,
    bool root_is_union,
    uint16_t root_flags,
    uint16_t root_align_ov,
    uint8_t root_pack_align,
    const thread LocalTypedefTable* ltabs,
    device DeclScratch* dscr,
    device FieldRec* fbuf,
    uint32_t fcap,
    bool do_layout_immediately,
    device DeferredStructDef* all_dstr,
    device uint32_t* dstr_cnt,
    uint32_t max_dstr,
    uint32_t tu_id,
    thread uint32_t& out_incomplete_tid,
    thread bool& out_root_laid_out,
    threadgroup DeclHotCacheTG* hot = nullptr)
{
    out_incomplete_tid = UINT32_MAX;
    out_root_laid_out = false;
    struct BodyJob {
        uint32_t tid;
        uint32_t bs;
        uint32_t be;
        uint16_t flags;
        uint16_t align_ov;
        uint8_t  is_union;
        uint8_t  expanded;
        uint8_t  pack_align;
        uint8_t  pad;
    };
    BodyJob bstk[24];
    int bsp = 1;
    bstk[0] = BodyJob{root_tid, root_bs, root_be, root_flags, root_align_ov,
                      root_is_union ? (uint8_t)1u : (uint8_t)0u, 0u, root_pack_align, 0u};

    while (bsp > 0) {
        if (bstk[bsp - 1].expanded) {
            BodyJob bj = bstk[--bsp];
            if (do_layout_immediately) {
                layout_struct_fields_dev(env, bj.tid, bj.is_union != 0u, (bj.flags & SF_PACKED) != 0u,
                                         bj.align_ov, bj.pack_align, false);
                if (bj.tid == root_tid) out_root_laid_out = true;
            } else {
                bool ok = layout_struct_fields_dev(env, bj.tid, bj.is_union != 0u, (bj.flags & SF_PACKED) != 0u,
                                                   bj.align_ov, bj.pack_align, true);
                if (ok) {
                    if (bj.tid == root_tid) out_root_laid_out = true;
                } else if (env.types[bj.tid].base == 0u && all_dstr && dstr_cnt) {
                    uint32_t di = atomicAdd(dstr_cnt, 1u);
                    if (di < max_dstr) {
                        DeferredStructDef cd = {};
                        cd.tu_id      = tu_id;
                        cd.tid        = bj.tid;
                        cd.lbrace     = bj.bs;
                        cd.rbrace     = bj.be;
                        cd.sflags     = bj.flags;
                        cd.salign     = bj.align_ov;
                        cd.is_union   = bj.is_union;
                        cd.done       = 0u;
                        cd.parsed     = 1u;
                        cd.pack_align = bj.pack_align;
                        all_dstr[di]  = cd;
                        env.types[bj.tid].base = di + 1u;
                    }
                }
            }
            continue;
        }
        bstk[bsp - 1].expanded = 1u;
        BodyJob bj = bstk[bsp - 1];
        TokCursor bc = make_cursor(&ts, bj.bs + 1u, bj.be, dscr, hot);
        bool use_loc = (!fbuf && !env.single_threaded);
        FieldRec loc_fbuf[16];
        uint32_t fstart = (fbuf || use_loc) ? 0u : env.num_fields;
        uint32_t nf = 0u;
        uint8_t cur_pack = bj.pack_align;

        while (bc.pos < bc.end && bc.kind() != TK_EOF) {
            if (bc.match(TK_SEMI)) continue;
            if (bc.kind() == TK_STATIC_ASSERT) {
                bc.pos++; bc.skip_balanced(TK_LPAREN, TK_RPAREN); bc.match(TK_SEMI); continue;
            }
            if (env.single_threaded) {
                if (try_parse_pragma_pack(bc, env)) { cur_pack = env.pack_align; continue; }
            }

            uint32_t fpos0 = bc.pos;
            uint16_t ff = 0u, fa = 0u;
            bool fhv = false, fhb = false, fhc = false, fhs = false, fhi = false, fhf = false, fhd = false, fhsg = false, fhu = false;
            int flc = 0;
            uint32_t fctid = UINT32_MAX;
            bool is_anon_agg = false;

            while (bc.pos < bc.end) {
                uint8_t fk = bc.kind();
                if (fk == TK_CONST || fk == TK_VOLATILE || fk == TK_RESTRICT || fk == TK_COMPLEX) { bc.pos++; continue; }
                if (fk == TK_ATTRIBUTE || fk == TK_EXTENSION || fk == TK_NORETURN || fk == TK_ALIGNAS) {
                    skip_gnu_attrs(bc, env, ff, fa); continue;
                }
                if (fk == TK_VOID) { fhv = true; bc.pos++; continue; }
                if (fk == TK_BOOL) { fhb = true; bc.pos++; continue; }
                if (fk == TK_CHAR_KW) { fhc = true; bc.pos++; continue; }
                if (fk == TK_SHORT) { fhs = true; bc.pos++; continue; }
                if (fk == TK_INT_KW) { fhi = true; bc.pos++; continue; }
                if (fk == TK_LONG) { flc++; bc.pos++; continue; }
                if (fk == TK_FLOAT_KW || fk == TK_FLOAT32) { fhf = true; bc.pos++; continue; }
                if (fk == TK_DOUBLE || fk == TK_FLOAT64 || fk == TK_FLOAT32X) { fhd = true; bc.pos++; continue; }
                if (fk == TK_FLOAT64X) { fhd = true; flc = 1; bc.pos++; continue; }
                if (fk == TK_SIGNED) { fhsg = true; bc.pos++; continue; }
                if (fk == TK_UNSIGNED) { fhu = true; bc.pos++; continue; }
                if (fk == TK_INT128) { fctid = fhu ? TID_U128 : TID_I128; bc.pos++; continue; }
                if (fk == TK_BUILTIN_VA_LIST) { fctid = TID_VA_LIST; bc.pos++; continue; }
                if (fk == TK_TYPEOF) { fctid = parse_typeof_spec(bc, env, ltabs); continue; }
                if (fk == TK_ENUM) { fctid = parse_enum_spec(bc, env, ltabs); continue; }
                if (fk == TK_STRUCT || fk == TK_UNION) {
                    bool fu = (fk == TK_UNION);
                    bc.pos++;
                    uint16_t isf = 0u, isa = 0u;
                    skip_gnu_attrs(bc, env, isf, isa);
                    uint32_t itid = UINT32_MAX;
                    bool has_tag = false;
                    if (bc.kind() == TK_IDENT) {
                        has_tag = true;
                        uint64_t ith = bc.tok_val();
                        uint32_t ito = bc.tok_off(), itl = bc.tok_len();
                        bc.pos++;
                        int32_t its = decl_find_sym(env, ts.d_src, env.tag_hash, ith, ts.d_src + ito, itl, hot);
                        if (its >= 0) itid = env.syms[its].type_id;
                        else {
                            TypeRec itr = {}; itr.kind = fu ? TY_UNION : TY_STRUCT;
                            itr.is_complete = 0u; itr.align = 1u; itr.size = 0u;
                            itid = tu_alloc_type(env, itr);
                            SymRec isr = {}; isr.name_hash = ith; isr.name_off = tu_tag_src_off(env, ts.d_src, ito); isr.name_len = itl;
                            isr.type_id = itid; isr.kind = SYM_TAG; isr.is_defined = 0u;
                            decl_add_sym(env, env.tag_hash, isr, hot);
                        }
                    }
                    if (bc.kind() == TK_LBRACE) {
                        if (itid == UINT32_MAX) {
                            TypeRec itr = {}; itr.kind = fu ? TY_UNION : TY_STRUCT;
                            itr.is_complete = 0u; itr.align = 1u; itr.size = 0u;
                            itid = tu_alloc_type(env, itr);
                        }
                        uint32_t ibs = bc.pos;
                        bc.skip_balanced(TK_LBRACE, TK_RBRACE);
                        uint32_t ibe = (bc.pos > ibs) ? (bc.pos - 1u) : ibs;
                        skip_gnu_attrs(bc, env, isf, isa);
                        if (bsp < 24) {
                            bstk[bsp++] = BodyJob{itid, ibs, ibe, isf, isa, fu ? (uint8_t)1u : (uint8_t)0u, 0u, cur_pack, 0u};
                        }
                        if (!has_tag && bc.kind() == TK_SEMI) is_anon_agg = true;
                    }
                    fctid = itid;
                    continue;
                }
                if (fk == TK_IDENT && fctid == UINT32_MAX && !fhv && !fhb && !fhc && !fhs && !fhi && !fhf && !fhd && !fhsg && !fhu && flc == 0) {
                    if (ltabs) {
                        int32_t lt = ltabs->find(ts.d_src, bc.tok_val(), bc.tok_str(), bc.tok_len());
                        if (lt >= 0) { fctid = (uint32_t)lt; bc.pos++; continue; }
                    }
                    uint32_t tdt = 0u;
                    if (decl_lookup_typedef_tid(env, ts.d_src, bc.tok_val(), bc.tok_str(), bc.tok_len(), tdt, hot)) {
                        fctid = tdt; bc.pos++; continue;
                    }
                    break;
                }
                break;
            }

            uint32_t fbase = (fctid != UINT32_MAX) ? fctid :
                             fhv ? TID_VOID : fhb ? TID_BOOL : fhf ? TID_F32 :
                             fhd ? (flc > 0 ? TID_F80 : TID_F64) :
                             fhc ? ((fhu || (!fhsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                             fhs ? (fhu ? TID_U16 : TID_I16) :
                             (flc >= 1) ? (fhu ? TID_U64 : TID_I64) :
                             fhu ? TID_U32 : TID_I32;

            if (bc.match(TK_SEMI)) {
                if (is_anon_agg || env.types[fbase].kind == TY_STRUCT || env.types[fbase].kind == TY_UNION) {
                    FieldRec fr = {};
                    fr.type_id = fbase; fr.offset = fa; fr.is_anon = 1u;
                    fr.pad = (ff & SF_PACKED) ? 1u : 0u;
                    if (fbuf) {
                        if (nf < fcap) fbuf[nf++] = fr;
                    } else if (use_loc) {
                        if (nf < 16u) loc_fbuf[nf++] = fr;
                    } else if (env.num_fields < env.max_fields) {
                        env.fields[env.num_fields++] = fr;
                        nf++;
                    }
                }
                continue;
            }

            while (bc.pos < bc.end && bc.kind() != TK_SEMI && bc.kind() != TK_EOF) {
                uint32_t ft = fbase;
                uint16_t dff = ff, dfa = fa;
                skip_gnu_attrs(bc, env, dff, dfa);
                while (bc.match(TK_STAR)) {
                    ft = tu_make_ptr(env, ft);
                    while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT) bc.pos++;
                }
                uint32_t fnt = UINT32_MAX;
                DeclSuffix fsufs[6];
                int fnsuf = 0;
                if (bc.kind() == TK_LPAREN && bc.kind(1u) == TK_STAR) {
                    bc.pos += 2u;
                    int star_cnt = 1;
                    while (bc.kind() == TK_STAR) { star_cnt++; bc.pos++; }
                    while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT) bc.pos++;
                    if (bc.kind() == TK_LPAREN && bc.kind(1u) == TK_STAR) {
                        bc.pos += 2u;
                        while (bc.kind() == TK_STAR) bc.pos++;
                        while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT) bc.pos++;
                        if (bc.kind() == TK_IDENT) fnt = bc.pos++;
                        while (bc.pos < bc.end && bc.kind() != TK_RPAREN) bc.pos++;
                        bc.match(TK_RPAREN);
                        while (bc.kind() == TK_LPAREN) bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                        while (bc.pos < bc.end && bc.kind() != TK_RPAREN) bc.pos++;
                        bc.match(TK_RPAREN);
                        while (bc.kind() == TK_LPAREN) bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                        TypeRec ftr = {};
                        ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                        ftr.base = TID_VOIDPTR;
                        ft = tu_make_ptr(env, tu_alloc_type(env, ftr));
                    } else {
                        if (bc.kind() == TK_IDENT) fnt = bc.pos++;
                        while (bc.kind() == TK_LBRACK) {
                            bc.pos++;
                            int64_t al = (bc.kind() == TK_RBRACK) ? 0 : eval_const_expr_iter(bc, env, ltabs, true);
                            if (bc.incomplete_tid != UINT32_MAX) { out_incomplete_tid = bc.incomplete_tid; return false; }
                            if (fnsuf < 6) fsufs[fnsuf++] = DeclSuffix{1u, 1u, 0u, (uint32_t)(al > 0 ? al : 0)};
                            while (bc.pos < bc.end && bc.kind() != TK_RBRACK) bc.pos++;
                            bc.match(TK_RBRACK);
                        }
                        while (bc.pos < bc.end && bc.kind() != TK_RPAREN) bc.pos++;
                        bc.match(TK_RPAREN);
                        if (bc.kind() == TK_LPAREN) {
                            uint32_t fp_ret_tid = ft;
                            uint32_t fp_pstart = 0u, fp_np = 0u;
                            bool fp_var = false;
                            bc.pos++;
                            uint32_t pm = bc.dscr ? bc.dscr->param_sp : 0u;
                            uint32_t mlp = (bc.dscr && pm < 512u) ? min(32u, 512u - pm) : 0u;
                            if (bc.dscr) bc.dscr->param_sp = pm + mlp;
                            if (bc.kind() == TK_VOID && bc.kind(1u) == TK_RPAREN) bc.pos += 2u;
                            else if (bc.kind() == TK_RPAREN) bc.pos++;
                            else {
                                while (bc.pos < bc.end && bc.kind() != TK_RPAREN) {
                                    if (bc.match(TK_ELLIPSIS)) { fp_var = true; break; }
                                    uint16_t pf = 0u, pa = 0u;
                                    skip_gnu_attrs(bc, env, pf, pa);
                                    while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT || bc.kind() == TK_REGISTER) bc.pos++;
                                    uint32_t ptid = ce_parse_simple_type(bc, env, ltabs);
                                    while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT) bc.pos++;
                                    skip_gnu_attrs(bc, env, pf, pa);
                                    while (bc.match(TK_STAR)) {
                                        ptid = tu_make_ptr(env, ptid);
                                        while (bc.kind() == TK_CONST || bc.kind() == TK_VOLATILE || bc.kind() == TK_RESTRICT) bc.pos++;
                                    }
                                    if (bc.kind() == TK_LPAREN && bc.kind(1u) == TK_STAR) {
                                        bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                                        while (bc.kind() == TK_LPAREN) bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                                        TypeRec ftr = {};
                                        ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                                        ftr.base = ptid;
                                        ptid = tu_make_ptr(env, tu_alloc_type(env, ftr));
                                    } else {
                                        if (bc.kind() == TK_IDENT) bc.pos++;
                                        while (bc.kind() == TK_LBRACK) { bc.skip_balanced(TK_LBRACK, TK_RBRACK); ptid = tu_make_ptr(env, ptid); }
                                        if (bc.kind() == TK_LPAREN) {
                                            bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                                            TypeRec ftr = {};
                                            ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                                            ftr.base = ptid;
                                            ptid = tu_alloc_type(env, ftr);
                                        }
                                    }
                                    skip_gnu_attrs(bc, env, pf, pa);
                                    uint8_t pk = env.types[ptid].kind;
                                    if (pk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
                                    else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                                    else if (pk == TY_VA_LIST && !(env.compile_flags & CF_TARGET_ARM64_DARWIN)) ptid = TID_VOIDPTR;
                                    if (fp_np < mlp && bc.dscr) {
                                        FuncParamRec pr = {}; pr.type_id = ptid;
                                        bc.dscr->param_stack[pm + fp_np++] = pr;
                                    }
                                    if (!bc.match(TK_COMMA)) break;
                                }
                                while (bc.pos < bc.end && bc.kind() != TK_RPAREN) bc.pos++;
                                bc.match(TK_RPAREN);
                            }
                            while (bc.kind() == TK_LPAREN) bc.skip_balanced(TK_LPAREN, TK_RPAREN);
                            if (fp_np > 0u) {
                                fp_pstart = env.single_threaded
                                    ? (env.num_params += fp_np, env.num_params - fp_np)
                                    : atomicAdd(&env.num_params, fp_np);
                                if (bc.dscr) {
                                    for (uint32_t k = 0u; k < fp_np; k++) {
                                        if (fp_pstart + k < env.max_params) env.params[fp_pstart + k] = bc.dscr->param_stack[pm + k];
                                    }
                                    bc.dscr->param_sp = pm;
                                }
                            } else if (bc.dscr) {
                                bc.dscr->param_sp = pm;
                            }
                            TypeRec ftr = {};
                            ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                            ftr.base = fp_ret_tid;
                            ftr.members_start = fp_pstart;
                            ftr.members_count = fp_np;
                            ftr.is_variadic = fp_var ? 1u : 0u;
                            ft = tu_alloc_type(env, ftr);
                        } else {
                            // Pointer-to-array or grouped pointer field (e.g. `char (*rectype)[0];` in kfifo.h)
                            uint32_t out_dims[6];
                            bool out_comp[6];
                            int n_out = 0;
                            while (bc.kind() == TK_LBRACK && n_out < 6) {
                                bc.pos++;
                                while (bc.kind() == TK_STATIC || bc.kind() == TK_CONST || bc.kind() == TK_RESTRICT || bc.kind() == TK_VOLATILE) bc.pos++;
                                if (bc.kind() == TK_RBRACK) {
                                    out_dims[n_out] = 0u;
                                    out_comp[n_out] = false;
                                    n_out++;
                                    bc.pos++;
                                } else {
                                    int64_t al = eval_const_expr_iter(bc, env, ltabs, true);
                                    if (bc.incomplete_tid != UINT32_MAX) { out_incomplete_tid = bc.incomplete_tid; return false; }
                                    out_dims[n_out] = (uint32_t)(al > 0 ? al : 0);
                                    out_comp[n_out] = true;
                                    n_out++;
                                    while (bc.pos < bc.end && bc.kind() != TK_RBRACK) bc.pos++;
                                    bc.match(TK_RBRACK);
                                }
                            }
                            for (int oi = n_out - 1; oi >= 0; oi--) {
                                ft = tu_make_array(env, ft, out_dims[oi], out_comp[oi]);
                            }
                        }
                        for (int st = 0; st < star_cnt; st++) ft = tu_make_ptr(env, ft);
                        for (int s_i = fnsuf - 1; s_i >= 0; s_i--) {
                            ft = tu_make_array(env, ft, fsufs[s_i].data, true);
                        }
                    }
                } else {
                    if (bc.kind() == TK_IDENT) fnt = bc.pos++;
                    while (bc.kind() == TK_LBRACK && fnsuf < 6) {
                        bc.pos++;
                        while (bc.kind() == TK_STATIC || bc.kind() == TK_CONST || bc.kind() == TK_RESTRICT || bc.kind() == TK_VOLATILE) bc.pos++;
                        if (bc.kind() == TK_RBRACK) {
                            fsufs[fnsuf++] = DeclSuffix{1u, 0u, 0u, 0u};
                            bc.pos++;
                        } else {
                            int64_t al = eval_const_expr_iter(bc, env, ltabs, true);
                            if (bc.incomplete_tid != UINT32_MAX) { out_incomplete_tid = bc.incomplete_tid; return false; }
                            fsufs[fnsuf++] = DeclSuffix{1u, 1u, 0u, (uint32_t)(al >= 0 ? al : 0)};
                            while (bc.pos < bc.end && bc.kind() != TK_RBRACK) bc.pos++;
                            bc.match(TK_RBRACK);
                        }
                    }
                    for (int s_i = fnsuf - 1; s_i >= 0; s_i--) {
                        ft = tu_make_array(env, ft, fsufs[s_i].data, (fsufs[s_i].flags & 1u) != 0u);
                    }
                }
                uint8_t bw = 0u;
                if (bc.match(TK_COLON)) {
                    int64_t bval = eval_const_expr_iter(bc, env, ltabs, true);
                    if (bc.incomplete_tid != UINT32_MAX) { out_incomplete_tid = bc.incomplete_tid; return false; }
                    bw = (bval <= 0) ? 255u : (uint8_t)bval;
                    int bpd = 0;
                    while (bc.pos < bc.end) {
                        uint8_t bk = bc.kind();
                        if (bk == TK_LPAREN) bpd++;
                        else if (bk == TK_RPAREN) { if (bpd > 0) bpd--; }
                        else if (bpd == 0 && (bk == TK_COMMA || bk == TK_SEMI || bk == TK_RBRACE || bk == TK_ATTRIBUTE)) break;
                        bc.pos++;
                    }
                }
                skip_gnu_attrs(bc, env, dff, dfa);
                FieldRec fr = {};
                if (fnt != UINT32_MAX) {
                    fr.name_hash = bc.vals[fnt];
                    fr.name_off  = tu_tag_src_off(env, ts.d_src, bc.offs[fnt]);
                    fr.name_len  = bc.lens[fnt];
                } else if (bw == 0u && (env.types[ft].kind == TY_STRUCT || env.types[ft].kind == TY_UNION)) {
                    fr.is_anon = 1u;
                }
                fr.type_id = ft;
                fr.offset = dfa;
                fr.bit_width = bw;
                fr.pad = (dff & SF_PACKED) ? 1u : 0u;
                if (fbuf) {
                    if (nf < fcap) fbuf[nf++] = fr;
                } else if (use_loc) {
                    if (nf < 16u) loc_fbuf[nf++] = fr;
                } else if (env.num_fields < env.max_fields) {
                    env.fields[env.num_fields++] = fr;
                    nf++;
                }
                if (!bc.match(TK_COMMA)) break;
            }
            bc.match(TK_SEMI);
            if (bc.pos == fpos0) bc.pos++;
        }
        if (fbuf || use_loc) {
            uint32_t commit_start = 0u;
            if (nf > 0u) {
                commit_start = env.single_threaded
                    ? (env.num_fields += nf, env.num_fields - nf)
                    : atomicAdd(&env.num_fields, nf);
                for (uint32_t k = 0u; k < nf; k++) {
                    if (commit_start + k < env.max_fields)
                        env.fields[commit_start + k] = fbuf ? fbuf[k] : loc_fbuf[k];
                }
                if (!env.single_threaded) __threadfence();
            }
            uint32_t stored_nf = (nf > 0u && commit_start < env.max_fields)
                ? min(nf, env.max_fields - commit_start) : 0u;
            env.types[bj.tid].members_start = stored_nf ? commit_start : 0u;
            env.types[bj.tid].members_count = stored_nf;
        } else {
            env.types[bj.tid].members_start = fstart;
            env.types[bj.tid].members_count = nf;
        }
    }
    return true;
}

// Top-level-ONLY iterative on-demand completion for deferred structs (strictly DAG, ZERO recursion!)
GPUCC_NOINLINE void ensure_type_complete_toplevel(
    device const TokenStreamSoA& ts,
    device TuEnv& env,
    uint32_t root_tid,
    device DeferredStructDef* d_def_structs,
    device uint32_t* d_def_struct_cnt,
    uint32_t max_def_structs,
    device DeclScratch* dscr,
    threadgroup DeclHotCacheTG* hot = nullptr)
{
    if (!d_def_structs || root_tid >= env.max_types) return;
    // Track wrapping array chain to refresh sizes bottom-up after leaf completes
    uint32_t arr_chain[8];
    int n_arr = 0;
    uint32_t leaf = root_tid;
    while (n_arr < 8 && leaf < env.max_types && env.types[leaf].kind == TY_ARRAY) {
        arr_chain[n_arr++] = leaf;
        leaf = env.types[leaf].base;
    }
    if (leaf >= env.max_types) return;
    TypeRec lt = env.types[leaf];
    if ((lt.kind != TY_STRUCT && lt.kind != TY_UNION) || lt.is_complete || lt.base == 0u) return;

    struct CompItem { uint32_t tid; uint32_t scan_i; };
    CompItem stk[64];
    int sp = 1;
    stk[0] = CompItem{leaf, 0u};
    int guard = 0;

    while (sp > 0 && guard++ < 8192) {
        uint32_t tid = stk[sp - 1].tid;
        if (tid >= env.max_types) { sp--; continue; }
        TypeRec t = env.types[tid];
        if ((t.kind != TY_STRUCT && t.kind != TY_UNION) || t.is_complete || t.base == 0u) { sp--; continue; }
        uint32_t def_idx = t.base - 1u;
        if (def_idx >= max_def_structs) { sp--; continue; }
        device DeferredStructDef& def = d_def_structs[def_idx];
        if (def.done) { sp--; continue; }

        if (!def.parsed) {
            uint32_t inc_tid = UINT32_MAX;
            bool laid_out = false;
            bool ok = parse_struct_body_fields_dev(
                ts, env, def.tid, def.lbrace, def.rbrace,
                def.is_union != 0u, def.sflags, def.salign, def.pack_align,
                nullptr, dscr, nullptr, 0u, false,
                d_def_structs, d_def_struct_cnt, max_def_structs, def.tu_id,
                inc_tid, laid_out, hot);
            if (!ok && inc_tid != UINT32_MAX) {
                bool on_stk = false;
                for (int k = 0; k < sp; k++) {
                    if (stk[k].tid == inc_tid) { on_stk = true; break; }
                }
                if (!on_stk && sp < 64) {
                    stk[sp++] = CompItem{inc_tid, 0u};
                    continue;
                }
                sp--;
                continue;
            }
            def.parsed = 1u;
            if (laid_out) { def.done = 1u; sp--; continue; }
        }

        bool pushed_child = false;
        uint32_t fs = env.types[tid].members_start;
        uint32_t nf = env.types[tid].members_count;
        for (uint32_t i = stk[sp - 1].scan_i; i < nf && fs + i < env.max_fields; i++) {
            uint32_t bt = env.fields[fs + i].type_id;
            for (int d = 0; d < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY; d++) {
                bt = env.types[bt].base;
            }
            if (bt < env.max_types && bt != tid) {
                TypeRec btr = env.types[bt];
                if ((btr.kind == TY_STRUCT || btr.kind == TY_UNION) && !btr.is_complete && btr.base > 0u) {
                    bool on_stk = false;
                    for (int k = 0; k < sp; k++) {
                        if (stk[k].tid == bt) { on_stk = true; break; }
                    }
                    if (!on_stk && sp < 64) {
                        stk[sp - 1].scan_i = i + 1u;
                        stk[sp++] = CompItem{bt, 0u};
                        pushed_child = true;
                        break;
                    }
                }
            }
        }
        if (pushed_child) continue;

        layout_struct_fields_dev(env, def.tid, def.is_union != 0u, (def.sflags & SF_PACKED) != 0u,
                                 def.salign, def.pack_align, false);
        def.done = 1u;
        sp--;
    }

    for (int i = n_arr - 1; i >= 0; i--) {
        device TypeRec& at = env.types[arr_chain[i]];
        TypeRec bt = env.types[at.base];
        at.align = bt.align ? bt.align : 1u;
        if (at.is_complete) at.size = bt.size * at.array_len;
    }
}

GPUCC_NOINLINE uint32_t decl_parse_type_spec_iter(
    thread TokCursor& cur, device TuEnv& env,
    thread uint16_t& out_flags, thread uint16_t& out_align,
    const thread LocalTypedefTable* ltabs = nullptr,
    thread DeclAttrInfo* out_attr = nullptr,
    device DeferredStructDef* d_def_structs = nullptr,
    device uint32_t* d_def_struct_cnt = nullptr,
    uint32_t max_def_structs = 0u,
    uint32_t tu_id = 0u)
{
    uint16_t flags = 0u, align_ov = 0u;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false, h128 = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;

    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_TYPEDEF)  { flags |= SF_TYPEDEF; cur.pos++; continue; }
        if (k == TK_EXTERN)   { flags |= SF_EXTERN; cur.pos++; continue; }
        if (k == TK_STATIC)   { flags |= SF_STATIC; cur.pos++; continue; }
        if (k == TK_INLINE)   { flags |= SF_INLINE; cur.pos++; continue; }
        if (k == TK_REGISTER) { flags |= SF_REGISTER; cur.pos++; continue; }
        if (k == TK_AUTO)     { cur.pos++; continue; }
        if (k == TK_CONST)    { flags |= SF_CONST; cur.pos++; continue; }
        if (k == TK_VOLATILE) { flags |= SF_VOLATILE; cur.pos++; continue; }
        if (k == TK_RESTRICT || k == TK_COMPLEX) { cur.pos++; continue; }
        if (k == TK_ATTRIBUTE || k == TK_EXTENSION || k == TK_NORETURN || k == TK_THREAD || k == TK_ALIGNAS) {
            skip_gnu_attrs(cur, env, flags, align_ov,
                           out_attr ? &out_attr->asm_off : nullptr,
                           out_attr ? &out_attr->asm_len : nullptr, out_attr);
            continue;
        }
        if (k == TK_VOID)     { hv = true; cur.pos++; continue; }
        if (k == TK_BOOL)     { hb = true; cur.pos++; continue; }
        if (k == TK_CHAR_KW)  { hc = true; cur.pos++; continue; }
        if (k == TK_SHORT)    { hs = true; cur.pos++; continue; }
        if (k == TK_INT_KW)   { hi = true; cur.pos++; continue; }
        if (k == TK_LONG)     { lc++; cur.pos++; continue; }
        if (k == TK_FLOAT_KW || k == TK_FLOAT32) { hf = true; cur.pos++; continue; }
        if (k == TK_DOUBLE || k == TK_FLOAT64 || k == TK_FLOAT32X) { hd = true; cur.pos++; continue; }
        if (k == TK_FLOAT64X) { hd = true; lc = 1; cur.pos++; continue; }
        if (k == TK_SIGNED)   { hsg = true; cur.pos++; continue; }
        if (k == TK_UNSIGNED) { hu = true; cur.pos++; continue; }
        if (k == TK_INT128)   { h128 = true; cur.pos++; continue; }
        if (k == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; cur.pos++; continue; }
        if (k == TK_TYPEOF) {
            ctid = parse_typeof_spec(cur, env, ltabs);
            continue;
        }
        if (k == TK_ENUM) {
            ctid = parse_enum_spec(cur, env, ltabs);
            continue;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            // Iterative struct/union body parser (handles arbitrary nesting depth!)
            bool is_u = (k == TK_UNION);
            cur.pos++;
            uint16_t sf = 0u, sa = 0u;
            skip_gnu_attrs(cur, env, sf, sa);
            uint32_t stid = UINT32_MAX;
            if (cur.kind() == TK_IDENT) {
                uint64_t th = cur.tok_val();
                uint32_t to = cur.tok_off(), tl = cur.tok_len();
                cur.pos++;
                int32_t tsid = decl_find_sym(env, cur.src, env.tag_hash, th, cur.src + to, tl, cur.hot);
                if (tsid >= 0) {
                    stid = env.syms[tsid].type_id;
                    // If defining body (`{`), re-target if already complete? Normal C keeps same tag type
                } else {
                    TypeRec tr = {};
                    tr.kind = is_u ? TY_UNION : TY_STRUCT;
                    tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
                    stid = tu_alloc_type(env, tr);
                    SymRec sr = {}; sr.name_hash = th; sr.name_off = tu_tag_src_off(env, cur.src, to); sr.name_len = tl;
                    sr.type_id = stid; sr.kind = SYM_TAG; sr.is_defined = 0u;
                    decl_add_sym(env, env.tag_hash, sr, cur.hot);
                }
            }
            if (cur.kind() == TK_LBRACE) {
                if (stid == UINT32_MAX) {
                    TypeRec tr = {}; tr.kind = is_u ? TY_UNION : TY_STRUCT;
                    tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
                    stid = tu_alloc_type(env, tr);
                }
                // Reserve a flat field slice? Note: if inner struct is parsed during a field,
                // appending fields to env.fields[] sequentially would interleave inner/outer fields!
                // SOLUTION: Use a temporary local field buffer per frame on the explicit stack!
                // Even cleaner: we collect each struct's FieldRecs in a small stack-allocated or scratch slice,
                // OR we record outer fields into a compact local array (max 512 fields/struct) and commit on '}'!
                // Better yet: scan/defer nested structs: on encountering `{` inside a field, push a new frame
                // and commit each struct's fields contiguously on `}` from a local bump array!
                struct PendingField {
                    FieldRec f;
                };
                // Allocate per-depth temp storage in env.fields tail? No — simply parse nested bodies
                // using an explicit frame stack of (tid, is_u, packed, align_ov, fstart_in_tmp, fcount, saved_pos)!
                // Wait: using the *high* end of a small fixed `FieldRec` buffer isn't needed if we just
                // commit nested struct fields FIRST, and store each struct's fields contiguously when closing `}`!
                // Wait — how big is SQLite's largest struct? `Parse` / `sqlite3` / `Vdbe` have ~120 fields!
                // So 512 fields per struct with a contiguous temp pool works cleanly!
                // Simpler: use `env.fields` directly ONLY when no inner `{` is open; save inner struct ranges
                // by parsing `{...}` bodies with a simple 2-step queue of (stid, body_start, body_end, is_u, sf, sa)!
                // OMG THAT IS BRILLIANT:
                // When we see a struct body `{...}` inside a struct field, we allocate an incomplete `inner_tid`,
                // push `{inner_tid, body_s, body_e}` onto a tiny work queue, skip `{...}` in O(1) via `d_match`!
                // Then every struct body has **100% CONTIGUOUS `env.fields[]`**, ZERO interleaving, ZERO recursion,
                // AND we process the work queue in post-order so inner structs are laid out BEFORE outer structs!
                uint32_t root_bs = cur.pos;
                cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                uint32_t root_be = (cur.pos > root_bs) ? (cur.pos - 1u) : root_bs;
                uint16_t end_f = sf, end_a = sa;
                skip_gnu_attrs(cur, env, end_f, end_a);

                uint32_t saved_after_root = cur.pos;
                uint32_t inc_tid = UINT32_MAX;
                bool laid_out = false;
                if (!parse_struct_body_fields_dev(
                        *cur.ts, env, stid, root_bs, root_be, is_u, end_f, end_a, env.pack_align,
                        ltabs, cur.dscr, nullptr, 0u, (d_def_structs == nullptr),
                        d_def_structs, d_def_struct_cnt, max_def_structs, tu_id, inc_tid, laid_out, cur.hot) && inc_tid != UINT32_MAX) {
                    if (cur.incomplete_tid == UINT32_MAX) cur.incomplete_tid = inc_tid;
                }
                (void)laid_out;
                cur.pos = saved_after_root;
            }
            ctid = stid;
            continue;
        }
        if (k == TK_IDENT && ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) {
            if (ltabs) {
                int32_t lt = ltabs->find(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (lt >= 0) { ctid = (uint32_t)lt; cur.pos++; continue; }
            }
            uint32_t td = 0u;
            if (decl_lookup_typedef_tid(env, cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len(), td, cur.hot)) {
                ctid = td; cur.pos++; continue;
            }
            break;
        }
        break;
    }

    uint32_t res = (ctid != UINT32_MAX) ? ctid :
                   h128 ? (hu ? TID_U128 : TID_I128) :
                   hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                   hd ? (lc > 0 ? TID_F80 : TID_F64) :
                   hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                   hs ? (hu ? TID_U16 : TID_I16) :
                   (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                   hu ? TID_U32 : TID_I32;
    if (flags & SF_SEG_GS) res = tu_make_addr_space(env, res, 1u);
    else if (flags & SF_SEG_FS) res = tu_make_addr_space(env, res, 2u);
    out_flags = flags;
    out_align = align_ov;
    return res;
}

// Iterative declarator parser supporting arbitrary nested (*(*fp)[N])(params...)!
GPUCC_NOINLINE uint32_t decl_parse_declarator_iter(
    thread TokCursor& cur, device TuEnv& env, uint32_t base_tid,
    thread uint32_t& out_name_tok, bool allow_abstract,
    const thread LocalTypedefTable* ltabs = nullptr,
    thread uint16_t* io_flags = nullptr, thread uint16_t* io_align = nullptr,
    thread DeclAttrInfo* io_attr = nullptr)
{
    uint16_t df = 0u, da = 0u;
    thread uint16_t& rf = io_flags ? *io_flags : df;
    thread uint16_t& ra = io_align ? *io_align : da;

    // Unwrap nested groups `( ... )` iteratively into a stack of outer wrappers!
    struct WrapFrame {
        uint32_t   ptr_cnt;
        DeclSuffix sufs[10];
        int        nsuf;
    };
    WrapFrame wstk[6];
    int wsp = 0;

    uint32_t cur_tid = base_tid;
    uint32_t orig_end = cur.end;
    uint32_t saved_outer_pos = UINT32_MAX;
    while (wsp < 6) {
        skip_gnu_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
        uint32_t pcnt = 0u;
        while (cur.match(TK_STAR)) {
            pcnt++;
            while (true) {
                uint8_t pk = cur.kind();
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) cur.pos++;
                else if (pk == TK_ATTRIBUTE || pk == TK_EXTENSION || pk == TK_NORETURN || pk == TK_ALIGNAS) {
                    skip_gnu_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
                } else break;
            }
        }

        uint8_t ck = cur.kind();
        bool is_group = false;
        uint32_t grp_s = 0u, grp_e = 0u;
        if (ck == TK_IDENT) {
            out_name_tok = cur.pos++;
        } else if (ck == TK_LPAREN) {
            bool is_fp_params = false;
            if (allow_abstract) {
                TokCursor probe = cur; probe.pos++;
                if (probe.kind() == TK_RPAREN || probe.kind() == TK_ELLIPSIS || is_type_start_tok(probe, env, ltabs)) {
                    is_fp_params = true;
                }
            }
            if (!is_fp_params) {
                is_group = true;
                grp_s = cur.pos + 1u;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                grp_e = (cur.pos > grp_s) ? (cur.pos - 1u) : grp_s;
            }
        }

        // Parse trailing `[N]` and `(params...)` suffixes
        WrapFrame wf = {};
        wf.ptr_cnt = pcnt;
        while (cur.pos < cur.end && wf.nsuf < 10) {
            if (cur.kind() == TK_LBRACK) {
                cur.pos++;
                while (cur.kind() == TK_STATIC || cur.kind() == TK_CONST || cur.kind() == TK_RESTRICT || cur.kind() == TK_VOLATILE) cur.pos++;
                DeclSuffix sf = {}; sf.kind = 1u;
                if (cur.kind() == TK_RBRACK) { sf.flags = 0u; sf.data = 0u; cur.pos++; }
                else if (cur.kind() == TK_STAR && cur.kind(1u) == TK_RBRACK) { sf.flags = 0u; sf.data = 0u; cur.pos += 2u; }
                else {
                    int64_t len = eval_const_expr_iter(cur, env, ltabs, true);
                    sf.flags = 1u; sf.data = (uint32_t)(len > 0 ? len : 0);
                    while (cur.pos < cur.end && cur.kind() != TK_RBRACK) cur.pos++;
                    cur.match(TK_RBRACK);
                }
                wf.sufs[wf.nsuf++] = sf;
            } else if (cur.kind() == TK_LPAREN) {
                cur.pos++;
                DeclSuffix sf = {}; sf.kind = 2u;
                uint32_t pmark = cur.dscr ? cur.dscr->param_sp : 0u;
                uint32_t max_lp = (cur.dscr && pmark < 512u) ? min(64u, 512u - pmark) : 0u;
                if (cur.dscr) cur.dscr->param_sp = pmark + max_lp;
                int np = 0;
                bool variadic = false;

                if (cur.kind() == TK_VOID && cur.kind(1u) == TK_RPAREN) {
                    cur.pos += 2u;
                } else if (cur.kind() == TK_RPAREN) {
                    cur.pos++;
                } else {
                    while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                        if (cur.match(TK_ELLIPSIS)) { variadic = true; break; }
                        uint16_t pf = 0u, pa = 0u;
                        uint32_t ptid = decl_parse_type_spec_iter(cur, env, pf, pa, ltabs, nullptr);
                        // Non-recursive param declarator (handles pointers, arrays, function pointers!)
                        skip_gnu_attrs(cur, env, pf, pa);
                        while (cur.match(TK_STAR)) {
                            ptid = tu_make_ptr(env, ptid);
                            while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) cur.pos++;
                        }
                        uint32_t pntok = UINT32_MAX;
                        bool is_fnptr_param = false;
                        if (cur.kind() == TK_LPAREN) {
                            TokCursor lk = cur;
                            lk.pos++;
                            uint16_t df_ = 0u, da_ = 0u;
                            skip_gnu_attrs(lk, env, df_, da_);
                            while (lk.kind() == TK_CONST || lk.kind() == TK_VOLATILE || lk.kind() == TK_RESTRICT) lk.pos++;
                            is_fnptr_param = (lk.kind() == TK_STAR);
                        }
                        if (is_fnptr_param) {
                            cur.pos++;
                            skip_gnu_attrs(cur, env, pf, pa);
                            while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) cur.pos++;
                            uint32_t star_cnt = 0u;
                            while (cur.kind() == TK_STAR) { star_cnt++; cur.pos++; }
                            skip_gnu_attrs(cur, env, pf, pa);
                            while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) cur.pos++;
                            if (cur.kind() == TK_IDENT) pntok = cur.pos++;
                            while (cur.kind() == TK_LBRACK) { cur.skip_balanced(TK_LBRACK, TK_RBRACK); star_cnt++; }
                            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) cur.pos++;
                            cur.match(TK_RPAREN);
                            while (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                            TypeRec ftr = {};
                            ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                            ftr.base = ptid;
                            ptid = tu_alloc_type(env, ftr);
                            for (uint32_t si_ = 0u; si_ < star_cnt; si_++) ptid = tu_make_ptr(env, ptid);
                        } else {
                            if (cur.kind() == TK_LPAREN && cur.kind(1u) == TK_IDENT && cur.kind(2u) == TK_RPAREN) {
                                pntok = cur.pos + 1u;
                                cur.pos += 3u;
                            } else if (cur.kind() == TK_IDENT) {
                                pntok = cur.pos++;
                            }
                            while (cur.kind() == TK_LBRACK) {
                                cur.skip_balanced(TK_LBRACK, TK_RBRACK);
                                ptid = tu_make_ptr(env, ptid);
                            }
                            if (cur.kind() == TK_LPAREN) {
                                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                                TypeRec ftr = {};
                                ftr.kind = TY_FUNC; ftr.is_complete = 1u; ftr.size = 8u; ftr.align = 8u;
                                ftr.base = ptid;
                                ptid = tu_alloc_type(env, ftr);
                            }
                        }
                        skip_gnu_attrs(cur, env, pf, pa);
                        // Parameter decay
                        uint8_t pk = env.types[ptid].kind;
                        if (pk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
                        else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                        else if (pk == TY_VA_LIST && !(env.compile_flags & CF_TARGET_ARM64_DARWIN)) ptid = TID_VOIDPTR;

                        if ((uint32_t)np < max_lp && cur.dscr) {
                            FuncParamRec pr = {};
                            pr.type_id = ptid;
                            if (pntok != UINT32_MAX) {
                                pr.name_hash = cur.vals[pntok];
                                pr.name_off  = tu_tag_src_off(env, cur.src, cur.offs[pntok]);
                                pr.name_len  = cur.lens[pntok];
                            }
                            cur.dscr->param_stack[pmark + (uint32_t)np] = pr;
                            np++;
                        }
                        if (!cur.match(TK_COMMA)) break;
                    }
                    cur.match(TK_RPAREN);
                }
                uint32_t pstart = env.single_threaded
                    ? (env.num_params += (uint32_t)np, env.num_params - (uint32_t)np)
                    : atomicAdd(&env.num_params, (uint32_t)np);
                if (cur.dscr) {
                    for (int k = 0; k < np; k++) {
                        if (pstart + (uint32_t)k < env.max_params) env.params[pstart + (uint32_t)k] = cur.dscr->param_stack[pmark + (uint32_t)k];
                    }
                    cur.dscr->param_sp = pmark;
                }
                uint32_t stored_np = (pstart < env.max_params) ? min((uint32_t)np, env.max_params - pstart) : 0u;
                sf.data = stored_np ? pstart : 0u;
                sf.pcnt = (uint16_t)stored_np;
                sf.flags = variadic ? 1u : 0u;
                wf.sufs[wf.nsuf++] = sf;
            } else break;
        }
        wstk[wsp++] = wf;
        if (!is_group) break;
        if (saved_outer_pos == UINT32_MAX) saved_outer_pos = cur.pos;
        cur = make_cursor(cur.ts, grp_s, grp_e, cur.dscr);
    }

    for (int wi = 0; wi < wsp; wi++) {
        for (uint32_t p = 0u; p < wstk[wi].ptr_cnt; p++) cur_tid = tu_make_ptr(env, cur_tid);
        for (int si = wstk[wi].nsuf - 1; si >= 0; si--) {
            DeclSuffix sf = wstk[wi].sufs[si];
            if (sf.kind == 1u) {
                cur_tid = tu_make_array(env, cur_tid, sf.data, (sf.flags & 1u) != 0u);
            } else if (sf.kind == 2u) {
                TypeRec ft = {};
                ft.kind = TY_FUNC; ft.is_complete = 1u; ft.size = 8u; ft.align = 8u;
                ft.base = cur_tid;
                ft.members_start = sf.data;
                ft.members_count = sf.pcnt;
                ft.is_variadic = (sf.flags & 1u) != 0u;
                cur_tid = tu_alloc_type(env, ft);
            }
        }
    }
    if (saved_outer_pos != UINT32_MAX) {
        cur = make_cursor(cur.ts, saved_outer_pos, orig_end, cur.dscr);
    }
    return cur_tid;
}

// ============================================================
// Global Initializer Evaluation & Iterative Emitter (NO recursion!)
// ============================================================
GPUCC_NOINLINE uint32_t count_init_array_len(TokCursor cur, device TuEnv& env) {
    if (cur.kind() == TK_STR) {
        uint32_t total = 0u;
        while (cur.kind() == TK_STR) {
            device const char* s = cur.tok_str();
            uint32_t l = cur.tok_len();
            uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                total++;
            }
            cur.pos++;
        }
        return total + 1u;
    }
    if (!cur.match(TK_LBRACE)) return 1u;
    // Fast path: flat comma-separated list with no nested braces, parens, or designators
    {
        uint32_t lb = cur.pos - 1u;
        uint32_t rb = (cur.ts->d_match && cur.ts->d_match[lb] != UINT32_MAX && cur.ts->d_match[lb] < cur.end)
                      ? cur.ts->d_match[lb] : UINT32_MAX;
        if (rb != UINT32_MAX && rb > cur.pos) {
            uint32_t commas = 0u;
            bool flat = true;
            uint32_t p = cur.pos;
            while (p < rb) {
                uint8_t k = cur.kinds[p++];
                if (k == TK_COMMA) commas++;
                else if (k == TK_LBRACE || k == TK_RBRACE || k == TK_LBRACK || k == TK_RBRACK || k == TK_LPAREN) {
                    flat = false;
                    break;
                }
            }
            if (flat) {
                uint8_t last_k = cur.kinds[rb - 1u];
                uint32_t cnt = commas + ((last_k == TK_COMMA) ? 0u : 1u);
                return cnt ? cnt : 1u;
            }
        }
    }
    uint32_t count = 0u, max_idx = 0u;
    while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
        if (cur.kind() == TK_LBRACK) {
            cur.pos++;
            int64_t idx = parse_const_expr(cur, env);
            if (cur.match(TK_ELLIPSIS)) idx = parse_const_expr(cur, env);
            cur.match(TK_RBRACK);
            while (cur.pos < cur.end) {
                if (cur.kind() == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
                else if (cur.kind() == TK_DOT && cur.kind(1u) == TK_IDENT) cur.pos += 2u;
                else break;
            }
            if (cur.match(TK_ASSIGN)) {
                count = (uint32_t)(idx >= 0 ? idx : 0);
            }
        }
        // Skip element using O(1) d_match for nested braces
        int bd = 0, pd = 0;
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACE) {
                uint32_t m = cur.ts->d_match ? cur.ts->d_match[cur.pos] : UINT32_MAX;
                if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1u; continue; }
                bd++;
            }
            else if (k == TK_RBRACE) { if (bd == 0) break; bd--; }
            else if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (k == TK_COMMA && bd == 0 && pd == 0) break;
            cur.pos++;
        }
        count++;
        if (count > max_idx) max_idx = count;
        if (!cur.match(TK_COMMA)) break;
    }
    return max_idx ? max_idx : 1u;
}

GPUCC_NOINLINE GlobalInitVal eval_global_scalar_init(
    thread TokCursor& cur, device TuEnv& env,
    int32_t self_sid = -1, uint64_t self_hash = 0ull, uint32_t self_off = 0u, uint32_t self_len = 0u) {
    GlobalInitVal res = {};
    res.fval = f64_zero();
    uint32_t outer_save = cur.pos;
    int outer_parens = 0;
    // Skip casts like `(const char*)0`, `(void*)&foo`, `(double)1` AND grouping parens like `(srcu_drive_gp)`
    while (cur.kind() == TK_LPAREN) {
        TokCursor tp = cur; tp.pos++;
        if (tp.kind() == TK_TYPEOF) {
            tp.pos++;
            if (tp.kind() == TK_LPAREN) tp.skip_balanced(TK_LPAREN, TK_RPAREN);
            while (tp.pos < cur.end && (tp.kind() == TK_STAR || tp.kind() == TK_CONST ||
                   tp.kind() == TK_VOLATILE || tp.kind() == TK_RESTRICT || tp.kind() == TK_ATTRIBUTE)) {
                if (tp.kind() == TK_ATTRIBUTE) { tp.pos++; if (tp.kind() == TK_LPAREN) tp.skip_balanced(TK_LPAREN, TK_RPAREN); }
                else tp.pos++;
            }
            if (tp.match(TK_RPAREN)) {
                if (tp.kind() == TK_LBRACE) break; // compound literal!
                cur.pos = tp.pos;
                continue;
            }
        }
        if (is_type_start_tok(tp, env, nullptr)) {
            uint32_t ctid = ce_parse_simple_type(tp, env, nullptr);
            if (tp.match(TK_RPAREN)) {
                if (tp.kind() == TK_LBRACE) break; // compound literal!
                cur.pos = tp.pos;
                (void)ctid;
                continue;
            }
        }
        cur.pos++;
        outer_parens++;
    }
    // Check string literal -> .rodata reloc
    if (cur.kind() == TK_STR) {
        uint32_t sl = 0u;
        uint32_t roff = emit_string_to_rodata(cur, env, sl);
        res.has_reloc = 1u;
        res.reloc_tkind = REL_RODATA;
        res.reloc_target = roff;
        res.ival = 0;
        while (outer_parens > 0 && cur.match(TK_RPAREN)) outer_parens--;
        if (cur.match(TK_PLUS)) res.ival += parse_const_expr(cur, env);
        else if (cur.match(TK_MINUS)) res.ival -= parse_const_expr(cur, env);
        return res;
    }
    // Check `&sym`, `&((sym).field)`, `(fn)`, or `sym` (function/array/global pointer reloc)
    uint32_t save_p = cur.pos;
    bool has_amp = cur.match(TK_AMP);
    int inner_parens = 0;
    if (has_amp) {
        while (cur.kind() == TK_LPAREN) {
            TokCursor tp = cur; tp.pos++;
            if (is_type_start_tok(tp, env, nullptr)) {
                uint32_t clit_tid = ce_parse_simple_type(tp, env, nullptr);
                if (tp.match(TK_RPAREN)) {
                    if (tp.kind() == TK_LBRACE) break;
                    if (env.types[clit_tid].kind == TY_PTR) {
                        int64_t base_addr = parse_const_expr(tp, env);
                        int rem_in = inner_parens;
                        while (rem_in > 0 && tp.kind() == TK_RPAREN && tp.kind(1u) != TK_COMMA && tp.kind(1u) != TK_RBRACE) {
                            tp.pos++; rem_in--;
                            if (tp.kind() == TK_ARROW) break;
                        }
                        if (tp.match(TK_ARROW)) {
                            uint32_t ctid = env.types[clit_tid].base;
                            int64_t off = base_addr;
                            while (tp.pos < tp.end) {
                                if (tp.kind() == TK_IDENT) {
                                    FieldRec f = {}; uint32_t ex = 0u;
                                    if (tu_find_field(env, cur.src, ctid, tp.tok_val(), tp.tok_str(), tp.tok_len(), f, ex)) {
                                        off += (int64_t)(f.offset + ex);
                                        ctid = f.type_id;
                                    }
                                    tp.pos++;
                                } else if (tp.match(TK_DOT)) {
                                    continue;
                                } else if (tp.match(TK_LBRACK)) {
                                    int64_t idx = parse_const_expr(tp, env);
                                    while (tp.pos < tp.end && tp.kind() != TK_RBRACK) tp.pos++;
                                    tp.match(TK_RBRACK);
                                    if (env.types[ctid].kind == TY_ARRAY || env.types[ctid].kind == TY_PTR) {
                                        ctid = env.types[ctid].base;
                                        off += idx * (int64_t)env.types[ctid].size;
                                    } else {
                                        off += idx;
                                    }
                                } else break;
                            }
                            cur.pos = tp.pos;
                            inner_parens = rem_in;
                            while (inner_parens > 0 && cur.match(TK_RPAREN)) inner_parens--;
                            while (outer_parens > 0 && cur.match(TK_RPAREN)) outer_parens--;
                            res.has_reloc = 0u;
                            res.ival = off;
                            return res;
                        }
                    }
                }
            }
            cur.pos++;
            inner_parens++;
        }
    }
    if (cur.kind() == TK_IDENT) {
        int32_t sid = -1;
        if (self_sid >= 0 && self_len > 0u && cur.tok_val() == self_hash && cur.tok_len() == self_len &&
            dev_streq(cur.tok_str(), cur.tok_len(), cur.src + self_off, self_len)) {
            sid = self_sid;
        } else {
            sid = decl_find_sym(env, cur.src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len(), cur.hot);
        }
        if (sid >= 0) {
            SymRec sr = env.syms[sid];
            bool allow_sym_dot = (sr.kind == SYM_VAR && !has_amp &&
                                  sr.type_id < env.max_types &&
                                  (env.types[sr.type_id].kind == TY_STRUCT || env.types[sr.type_id].kind == TY_UNION) &&
                                  cur.kind(1u) == TK_DOT);
            if (sr.kind == SYM_FUNC || (sr.kind == SYM_VAR && (has_amp || env.types[sr.type_id].kind == TY_ARRAY || allow_sym_dot))) {
                cur.pos++;
                res.has_reloc = 1u;
                res.reloc_tkind = REL_SYM;
                res.reloc_target = (uint32_t)sid;
                res.ival = 0;
                uint32_t cur_tid = sr.type_id;
                if (cur_tid >= env.max_types) cur_tid = TID_VOIDPTR;
                // Handle optional `[idx]` / `.field` / `)` constant offset chains on `&((sym).field)` or `sym.arr_field`!
                while (cur.pos < cur.end) {
                    if (inner_parens > 0 && cur.match(TK_RPAREN)) {
                        inner_parens--;
                        continue;
                    }
                    if (cur.kind() == TK_LBRACK) {
                        cur.pos++;
                        int64_t idx = parse_const_expr(cur, env);
                        while (cur.pos < cur.end && cur.kind() != TK_RBRACK) cur.pos++;
                        cur.match(TK_RBRACK);
                        TypeRec ct = env.types[cur_tid];
                        if (ct.kind == TY_ARRAY || ct.kind == TY_PTR) {
                            cur_tid = ct.base;
                            res.ival += idx * (int64_t)env.types[cur_tid].size;
                        }
                    } else if (cur.kind() == TK_DOT && cur.kind(1u) == TK_IDENT) {
                        cur.pos++;
                        FieldRec fld = {}; uint32_t ex = 0u;
                        if (tu_find_field(env, cur.src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), fld, ex)) {
                            res.ival += (int64_t)(ex + fld.offset);
                            cur_tid = fld.type_id;
                        }
                        cur.pos++;
                    } else break;
                }
                if (allow_sym_dot && env.types[cur_tid].kind != TY_ARRAY) {
                    res = {};
                    res.fval = f64_zero();
                } else {
                    env.syms[sid].is_referenced = 1u;
                    while (inner_parens > 0 && cur.match(TK_RPAREN)) inner_parens--;
                    while (outer_parens > 0 && cur.match(TK_RPAREN)) outer_parens--;
                    if (cur.kind() == TK_PLUS) {
                        cur.pos++;
                        int64_t n = parse_const_expr(cur, env);
                        uint32_t scale = (!has_amp && env.types[cur_tid].kind == TY_ARRAY) ? env.types[env.types[cur_tid].base].size : 1u;
                        res.ival += n * (int64_t)scale;
                    } else if (cur.kind() == TK_MINUS) {
                        cur.pos++;
                        int64_t n = parse_const_expr(cur, env);
                        uint32_t scale = (!has_amp && env.types[cur_tid].kind == TY_ARRAY) ? env.types[env.types[cur_tid].base].size : 1u;
                        res.ival -= n * (int64_t)scale;
                    }
                    return res;
                }
            }
        }
    }
    (void)save_p;
    cur.pos = outer_save;
    // Check simple float constant `[+-]? TK_FLOAT`
    bool neg_f = false;
    uint32_t fp = cur.pos;
    if (fp < cur.end && cur.kinds[fp] == TK_MINUS) { neg_f = true; fp++; }
    else if (fp < cur.end && cur.kinds[fp] == TK_PLUS) { fp++; }
    if (fp < cur.end && cur.kinds[fp] == TK_FLOAT) {
        uint8_t nk = (fp + 1u < cur.end) ? cur.kinds[fp + 1u] : TK_EOF;
        if (nk == TK_COMMA || nk == TK_RBRACE || nk == TK_SEMI || nk == TK_EOF) {
            soft_f64 dv = f64_from_bits(cur.vals[fp]);
            if (neg_f) dv = f64_neg(dv);
            res.fval = dv;
            res.is_float = 1u;
            cur.pos = fp + 1u;
            return res;
        }
    }
    res.ival = parse_const_expr(cur, env);
    return res;
}

GPUCC_NOINLINE void write_data_scalar(device TuEnv& env, uint32_t data_off, uint32_t tid, const GlobalInitVal v, uint8_t target_sec = SEC_DATA) {
    TypeRec t = env.types[tid];
    if (data_off + t.size > env.data_cap) return;
    device uint8_t* dst = env.data + data_off;

    if (v.has_reloc && (t.size == 8u || t.size == 4u)) {
        uint32_t ridx = env.single_threaded ? (env.num_data_relocs++) : atomicAdd(&env.num_data_relocs, 1u);
        if (ridx < env.max_data_relocs) {
            uint8_t rtype = (t.size == 8u) ? R_X86_64_64 : R_X86_64_32S;
            env.data_relocs[ridx] = RelocRec{data_off, v.reloc_target, (int32_t)v.ival, rtype, v.reloc_tkind, target_sec, 0u};
        }
        for (uint32_t i = 0u; i < t.size; i++) dst[i] = 0u;
        return;
    }
    if (t.kind == TY_F32) {
        soft_f64 dv = v.is_float ? v.fval : f64_from_i64(v.ival);
        float fv = f64_to_f32(dv);
        uint32_t bits = as_type<uint32_t>(fv);
        for (uint32_t i = 0u; i < 4u; i++) dst[i] = (uint8_t)((bits >> (i * 8u)) & 0xFFu);
    } else if (t.kind == TY_F64 || t.kind == TY_F80) {
        soft_f64 dv = v.is_float ? v.fval : f64_from_i64(v.ival);
        uint64_t bits = f64_to_bits(dv);
        for (uint32_t i = 0u; i < 8u; i++) dst[i] = (uint8_t)((bits >> (i * 8u)) & 0xFFu);
    } else {
        uint64_t u = (uint64_t)v.ival;
        if (t.kind == TY_BOOL) u = (u != 0ull) ? 1ull : 0ull;
        for (uint32_t i = 0u; i < t.size && i < 8u; i++) dst[i] = (uint8_t)((u >> (i * 8u)) & 0xFFu);
    }
}

// Iterative global initializer emitter supporting arbitrary nested braces, designators, strings, bitfields!
GPUCC_NOINLINE void emit_global_init(
    thread TokCursor& cur, device TuEnv& env, uint32_t root_off, uint32_t root_tid, uint8_t target_sec = SEC_DATA,
    int32_t self_sid = -1, uint64_t self_hash = 0ull, uint32_t self_off = 0u, uint32_t self_len = 0u)
{
    struct InitFrame {
        uint32_t data_off;
        uint32_t tid;
        uint32_t idx;
        uint32_t end_pos; // token end (of matching '}') if braced
        uint8_t  braced;
        uint8_t  trail_rp;
        uint8_t  pad[2];
    };
    InitFrame stk[20];
    int sp = 0;

    // Push initial item
    stk[sp++] = InitFrame{root_off, root_tid, 0u, cur.end, 0u, 0u, {0u, 0u}};

    uint32_t init_guard = 0u;
    const uint32_t init_max_iters = (cur.end > cur.pos ? (cur.end - cur.pos) : 0u) * 8u + 4096u;
    while (sp > 0 && init_guard++ < init_max_iters) {
        uint32_t iter_prev_pos = cur.pos;
        int iter_prev_sp = sp;
        thread InitFrame& fr = stk[sp - 1];
        TypeRec t = env.types[fr.tid];

        if (fr.braced == 2u) {
            uint32_t src_off = fr.data_off;
            uint32_t esz = fr.tid;
            uint32_t cnt = fr.idx;
            uint32_t rstart = fr.end_pos;
            uint32_t rend = env.num_data_relocs;
            if (rend > env.max_data_relocs) rend = env.max_data_relocs;
            sp--;
            for (uint32_t k = 1u; k <= cnt; k++) {
                uint32_t dst_off = src_off + k * esz;
                for (uint32_t b = 0u; b < esz && dst_off + b < env.data_cap && src_off + b < env.data_cap; b++) {
                    env.data[dst_off + b] = env.data[src_off + b];
                }
                for (uint32_t ri = rstart; ri < rend; ri++) {
                    RelocRec dr = env.data_relocs[ri];
                    if (dr.offset >= src_off && dr.offset < src_off + esz) {
                        dr.offset += k * esz;
                        uint32_t nri = env.single_threaded
                            ? (env.num_data_relocs++)
                            : atomicAdd(&env.num_data_relocs, 1u);
                        if (nri < env.max_data_relocs) env.data_relocs[nri] = dr;
                    }
                }
            }
            continue;
        }

        if (!fr.braced) {
            // Pop immediately after processing this single element
            uint32_t off = fr.data_off;
            uint32_t tid = fr.tid;
            sp--;

            // Strip compound literal prefix `(T){...}` or `((T){...})`
            uint8_t wrap_rp = 0u;
            if (cur.kind() == TK_LPAREN && (ty_is_agg(t) || t.kind == TY_ARRAY)) {
                TokCursor tp = cur;
                uint8_t n_extra = 0u;
                while (tp.pos < cur.end && tp.kind() == TK_LPAREN && n_extra < 4u) {
                    TokCursor try_p = tp;
                    try_p.pos++;
                    if (is_type_start_tok(try_p, env, nullptr)) {
                        ce_parse_simple_type(try_p, env, nullptr);
                        if (try_p.match(TK_RPAREN) && try_p.kind() == TK_LBRACE) {
                            cur.pos = try_p.pos;
                            wrap_rp = n_extra;
                            break;
                        }
                    }
                    tp.pos++;
                    n_extra++;
                }
            }
            // String literal initializing char[]
            if (t.kind == TY_ARRAY && (env.types[t.base].kind == TY_I8 || env.types[t.base].kind == TY_U8) && cur.kind() == TK_STR) {
                uint32_t w = 0u;
                while (cur.kind() == TK_STR) {
                    device const char* s = cur.tok_str();
                    uint32_t l = cur.tok_len();
                    uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
                    uint32_t e = (l > 0u) ? (l - 1u) : 0u;
                    while (i < e) {
                        int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (uchar)s[i++];
                        if (off + w < env.data_cap && (!t.is_complete || w < t.size)) env.data[off + w] = (uint8_t)ch;
                        w++;
                    }
                    cur.pos++;
                }
                if (off + w < env.data_cap && (!t.is_complete || w < t.size)) env.data[off + w] = 0u;
                continue;
            }
            // Braced aggregate / array initializer
            if (cur.kind() == TK_LBRACE) {
                uint32_t m = cur.ts->d_match[cur.pos];
                uint32_t be = (m != UINT32_MAX && m < cur.end) ? m : cur.end;
                cur.pos++; // consume '{'
                if (sp < 20) {
                    stk[sp++] = InitFrame{off, tid, 0u, be, 1u, wrap_rp, {0u, 0u}};
                } else {
                    cur.pos = (be < cur.end) ? (be + 1u) : cur.end;
                    while (wrap_rp-- > 0u) cur.match(TK_RPAREN);
                }
                continue;
            }
            // Scalar value
            if (ty_is_scalar(t)) {
                GlobalInitVal v = eval_global_scalar_init(cur, env, self_sid, self_hash, self_off, self_len);
                write_data_scalar(env, off, tid, v, target_sec);
            } else {
                // Skip unknown non-braced aggregate initializer safely
                int bd = 0, pd = 0;
                while (cur.pos < cur.end) {
                    uint8_t kk = cur.kind();
                    if (kk == TK_LBRACE) bd++;
                    else if (kk == TK_RBRACE) { if (bd == 0) break; bd--; }
                    else if (kk == TK_LPAREN) pd++;
                    else if (kk == TK_RPAREN) { if (pd > 0) pd--; }
                    else if ((kk == TK_COMMA || kk == TK_SEMI) && bd == 0 && pd == 0) break;
                    cur.pos++;
                }
            }
            continue;
        }

        // Braced frame: iterate elements until '}' or end_pos
        if (cur.pos >= fr.end_pos || cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) {
            if (cur.pos < cur.end && cur.kind() == TK_RBRACE) cur.pos++;
            uint8_t trp = fr.trail_rp;
            while (trp-- > 0u && cur.pos < cur.end && cur.kind() == TK_RPAREN) cur.pos++;
            sp--;
            continue;
        }

        // Skip leading comma if present from previous iteration
        if (cur.kind() == TK_COMMA) { cur.pos++; continue; }

        if (t.kind == TY_ARRAY) {
            if (cur.kind() == TK_LBRACK) {
                cur.pos++;
                int64_t lo = parse_const_expr(cur, env);
                int64_t hi = lo;
                bool is_range = false;
                if (cur.match(TK_ELLIPSIS)) {
                    hi = parse_const_expr(cur, env);
                    is_range = true;
                }
                cur.match(TK_RBRACK);
                if (lo < 0) lo = 0;
                if (hi < lo) hi = lo;
                if (is_range && hi > lo) {
                    cur.match(TK_ASSIGN);
                    uint32_t elem_tid = t.base;
                    uint32_t esz = env.types[elem_tid].size;
                    if (ty_is_scalar(env.types[elem_tid])) {
                        GlobalInitVal rv = eval_global_scalar_init(cur, env, self_sid, self_hash, self_off, self_len);
                        uint32_t max_idx = (t.is_complete && esz > 0u) ? (t.size / esz) : uint32_t(hi + 1);
                        for (int64_t k = lo; k <= hi && uint32_t(k) < max_idx; k++) {
                            write_data_scalar(env, fr.data_off + uint32_t(k) * esz, elem_tid, rv, target_sec);
                        }
                        fr.idx = uint32_t(hi + 1);
                        continue;
                    }
                    uint32_t max_idx = (t.is_complete && esz > 0u) ? (t.size / esz) : uint32_t(hi + 1);
                    uint32_t end_idx = min(uint32_t(hi + 1), max_idx);
                    uint32_t copy_cnt = (end_idx > uint32_t(lo + 1)) ? (end_idx - uint32_t(lo + 1)) : 0u;
                    uint32_t elem_off = fr.data_off + uint32_t(lo) * esz;
                    fr.idx = end_idx;
                    if (copy_cnt > 0u && esz > 0u && sp < 19) {
                        stk[sp++] = InitFrame{elem_off, esz, copy_cnt, env.num_data_relocs, 2u, 0u, {0u, 0u}};
                    }
                    if (sp < 20) stk[sp++] = InitFrame{elem_off, elem_tid, 0u, cur.end, 0u, 0u, {0u, 0u}};
                    continue;
                }
                fr.idx = uint32_t(lo) + 1u;
                uint32_t cur_tid = t.base;
                uint32_t cur_off = fr.data_off + uint32_t(lo) * env.types[cur_tid].size;
                uint8_t f_bo = 0u, f_bw = 0u;
                bool ok = true;
                while (cur.pos < fr.end_pos) {
                    if (cur.kind() == TK_LBRACK && env.types[cur_tid].kind == TY_ARRAY) {
                        cur.pos++;
                        int64_t idx = parse_const_expr(cur, env);
                        if (idx < 0) idx = 0;
                        cur.match(TK_RBRACK);
                        uint32_t et = env.types[cur_tid].base;
                        cur_off += uint32_t(idx) * env.types[et].size;
                        cur_tid = et;
                        f_bo = 0u; f_bw = 0u;
                    } else if (cur.kind() == TK_DOT && cur.kind(1u) == TK_IDENT &&
                               (env.types[cur_tid].kind == TY_STRUCT || env.types[cur_tid].kind == TY_UNION)) {
                        cur.pos++;
                        FieldRec fld = {};
                        uint32_t ex = 0u;
                        if (tu_find_field(env, cur.src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), fld, ex)) {
                            cur_off += ex + fld.offset;
                            cur_tid = fld.type_id;
                            f_bo = fld.bit_offset; f_bw = fld.bit_width;
                        } else {
                            ok = false;
                        }
                        cur.pos++;
                    } else {
                        break;
                    }
                }
                cur.match(TK_ASSIGN);
                if (!ok) {
                    int bd = 0, pd = 0;
                    while (cur.pos < fr.end_pos) {
                        uint8_t kk = cur.kind();
                        if (kk == TK_LBRACE) bd++;
                        else if (kk == TK_RBRACE) { if (bd == 0) break; bd--; }
                        else if (kk == TK_LPAREN) pd++;
                        else if (kk == TK_RPAREN) { if (pd > 0) pd--; }
                        else if (kk == TK_COMMA && bd == 0 && pd == 0) break;
                        cur.pos++;
                    }
                    continue;
                }
                if (f_bw > 0u) {
                    GlobalInitVal v = eval_global_scalar_init(cur, env, self_sid, self_hash, self_off, self_len);
                    uint64_t mask = (f_bw >= 64u) ? UINT64_MAX : ((1ull << f_bw) - 1ull);
                    uint64_t bits = ((uint64_t)v.ival & mask) << f_bo;
                    uint32_t fsz = env.types[cur_tid].size;
                    for (uint32_t bi = 0u; bi < fsz && cur_off + bi < env.data_cap; bi++) {
                        env.data[cur_off + bi] |= (uint8_t)((bits >> (bi * 8u)) & 0xFFu);
                    }
                    continue;
                }
                if (sp < 20) stk[sp++] = InitFrame{cur_off, cur_tid, 0u, cur.end, 0u, 0u, {0u, 0u}};
                continue;
            }
            uint32_t elem_tid = t.base;
            uint32_t elem_off = fr.data_off + fr.idx * env.types[elem_tid].size;
            fr.idx++;
            if (sp < 20) stk[sp++] = InitFrame{elem_off, elem_tid, 0u, cur.end, 0u, 0u, {0u, 0u}};
            continue;
        }
        if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            uint32_t f_off = 0u, f_tid = TID_I32;
            uint8_t f_bo = 0u, f_bw = 0u;
            bool found = false;
            if (cur.kind() == TK_DOT && cur.kind(1u) == TK_IDENT) {
                uint32_t cur_tid = fr.tid;
                uint32_t cur_off = fr.data_off;
                bool first_desig = true;
                while (cur.pos < fr.end_pos) {
                    if (cur.kind() == TK_DOT && cur.kind(1u) == TK_IDENT) {
                        cur.pos++;
                        FieldRec fld = {};
                        uint32_t ex = 0u;
                        if (tu_find_field(env, cur.src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), fld, ex)) {
                            cur_off += ex + fld.offset;
                            cur_tid = fld.type_id;
                            f_bo = fld.bit_offset; f_bw = fld.bit_width;
                            found = true;
                            if (first_desig) {
                                for (uint32_t fi = 0u; fi < t.members_count; fi++) {
                                    if (env.fields[t.members_start + fi].offset == ex + fld.offset) { fr.idx = fi + 1u; break; }
                                }
                            }
                        } else {
                            found = false;
                        }
                        cur.pos++;
                        first_desig = false;
                    } else if (cur.kind() == TK_LBRACK && env.types[cur_tid].kind == TY_ARRAY) {
                        cur.pos++;
                        int64_t idx = parse_const_expr(cur, env);
                        if (idx < 0) idx = 0;
                        cur.match(TK_RBRACK);
                        uint32_t et = env.types[cur_tid].base;
                        cur_off += uint32_t(idx) * env.types[et].size;
                        cur_tid = et;
                        f_bo = 0u; f_bw = 0u;
                    } else {
                        break;
                    }
                }
                f_off = cur_off;
                f_tid = cur_tid;
                cur.match(TK_ASSIGN);
            } else if (fr.idx < t.members_count) {
                FieldRec fld = env.fields[t.members_start + fr.idx++];
                f_off = fr.data_off + fld.offset;
                f_tid = fld.type_id; f_bo = fld.bit_offset; f_bw = fld.bit_width;
                found = true;
            }
            if (!found) {
                // Skip surplus field initializer
                int bd = 0, pd = 0;
                while (cur.pos < fr.end_pos) {
                    uint8_t kk = cur.kind();
                    if (kk == TK_LBRACE) bd++;
                    else if (kk == TK_RBRACE) { if (bd == 0) break; bd--; }
                    else if (kk == TK_LPAREN) pd++;
                    else if (kk == TK_RPAREN) { if (pd > 0) pd--; }
                    else if (kk == TK_COMMA && bd == 0 && pd == 0) break;
                    cur.pos++;
                }
                continue;
            }
            if (f_bw > 0u) {
                GlobalInitVal v = eval_global_scalar_init(cur, env, self_sid, self_hash, self_off, self_len);
                uint64_t mask = (f_bw >= 64u) ? UINT64_MAX : ((1ull << f_bw) - 1ull);
                uint64_t bits = ((uint64_t)v.ival & mask) << f_bo;
                uint32_t fsz = env.types[f_tid].size;
                for (uint32_t bi = 0u; bi < fsz && f_off + bi < env.data_cap; bi++) {
                    env.data[f_off + bi] |= (uint8_t)((bits >> (bi * 8u)) & 0xFFu);
                }
                continue;
            }
            if (sp < 20) stk[sp++] = InitFrame{f_off, f_tid, 0u, cur.end, 0u, 0u, {0u, 0u}};
            continue;
        }
        // Scalar wrapped in braces `{ 42 }`
        GlobalInitVal v = eval_global_scalar_init(cur, env);
        write_data_scalar(env, fr.data_off, fr.tid, v, target_sec);
        if (cur.pos == iter_prev_pos && sp == iter_prev_sp) {
            if (cur.pos < cur.end) cur.pos++; else sp--;
        }
    }
}

// ============================================================
// Phase 3A Deferral Helpers (struct/union, simple funcs, braced global inits)
// ============================================================
inline bool is_gnu_attr_start(uint8_t k) {
    return k == TK_ATTRIBUTE || k == TK_EXTENSION || k == TK_NORETURN ||
           k == TK_THREAD || k == TK_ALIGNAS || k == TK_ASM;
}

inline uint32_t alloc_def_func_slot(
    device uint32_t* d_def_func_cnt, uint32_t max_def_funcs,
    thread uint32_t& def_chunk_base, thread uint32_t& def_chunk_rem)
{
    if (def_chunk_rem == 0u) {
        def_chunk_base = atomicAdd(d_def_func_cnt, 32u);
        def_chunk_rem = 32u;
    }
    uint32_t slot = def_chunk_base++;
    def_chunk_rem--;
    return (slot < max_def_funcs) ? slot : UINT32_MAX;
}

inline uint32_t alloc_def_struct_slot(
    device uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    thread uint32_t& dstr_chunk_base, thread uint32_t& dstr_chunk_rem)
{
    if (dstr_chunk_rem == 0u) {
        dstr_chunk_base = atomicAdd(d_def_struct_cnt, 32u);
        dstr_chunk_rem = 32u;
    }
    uint32_t slot = dstr_chunk_base++;
    dstr_chunk_rem--;
    return (slot < max_def_structs) ? slot : UINT32_MAX;
}

inline bool struct_body_can_defer(device const TokenStreamSoA& ts, uint32_t lb, uint32_t rb) {
    device const uint8_t* kinds = ts.d_kind;
    for (uint32_t p = lb + 1u; p < rb; p++) {
        uint8_t k = kinds[p];
        if (k == TK_ENUM || k == TK_HASH) return false;
        if ((k == TK_STRUCT || k == TK_UNION) && p + 2u < rb &&
            kinds[p + 1u] == TK_IDENT && kinds[p + 2u] == TK_LBRACE) {
            return false;
        }
    }
    return true;
}

GPUCC_NOINLINE bool try_defer_struct_decl(
    thread TokCursor& cur,
    device const TokenStreamSoA& ts,
    uint32_t tu_id,
    device TuEnv& env,
    device DeferredStructDef* d_def_structs,
    device uint32_t* d_def_struct_cnt,
    uint32_t max_def_structs,
    thread uint32_t& dstr_chunk_base,
    thread uint32_t& dstr_chunk_rem)
{
    if (!d_def_structs || !d_def_struct_cnt || max_def_structs == 0u) return false;
    uint32_t p0 = cur.pos;
    uint8_t k0 = cur.kind();
    bool is_typedef = (k0 == TK_TYPEDEF);
    if (!is_typedef && k0 != TK_STRUCT && k0 != TK_UNION) return false;

    TokCursor tp = cur;
    if (is_typedef) tp.pos++;
    uint8_t sk = tp.kind();
    if (sk != TK_STRUCT && sk != TK_UNION) return false;
    bool is_union = (sk == TK_UNION);
    tp.pos++;

    uint16_t sflags = 0u, salign = 0u;
    if (is_gnu_attr_start(tp.kind())) skip_gnu_attrs(tp, env, sflags, salign);

    bool has_tag = false;
    uint32_t tag_tok = UINT32_MAX;
    if (tp.kind() == TK_IDENT) {
        has_tag = true;
        tag_tok = tp.pos++;
    }
    if (!is_typedef && !has_tag) return false;
    if (tp.kind() != TK_LBRACE) return false;

    uint32_t lb = tp.pos;
    uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < cur.end)
                  ? ts.d_match[lb] : UINT32_MAX;
    if (rb == UINT32_MAX || rb <= lb) return false;

    tp.pos = rb + 1u;
    if (is_gnu_attr_start(tp.kind())) skip_gnu_attrs(tp, env, sflags, salign);

    uint32_t td_name_tok = UINT32_MAX;
    if (is_typedef) {
        if (tp.kind() != TK_IDENT) return false;
        td_name_tok = tp.pos++;
        if (is_gnu_attr_start(tp.kind())) skip_gnu_attrs(tp, env, sflags, salign);
    }
    if (tp.kind() != TK_SEMI) return false;
    uint32_t after_semi = tp.pos + 1u;

    if (!struct_body_can_defer(ts, lb, rb)) return false;

    uint32_t stid = UINT32_MAX;
    if (has_tag) {
        uint64_t th = ts.d_val[tag_tok];
        uint32_t to = ts.d_off[tag_tok], tl = ts.d_len[tag_tok];
        int32_t tsid = decl_find_sym(env, ts.d_src, env.tag_hash, th, ts.d_src + to, tl, cur.hot);
        if (tsid >= 0) {
            stid = env.syms[tsid].type_id;
            if (env.types[stid].is_complete) return false;
        } else {
            TypeRec tr = {};
            tr.kind = is_union ? TY_UNION : TY_STRUCT;
            tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
            stid = tu_alloc_type(env, tr);
            SymRec sr = {}; sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
            sr.type_id = stid; sr.kind = SYM_TAG; sr.is_defined = 0u;
            decl_add_sym(env, env.tag_hash, sr, cur.hot);
        }
    } else {
        TypeRec tr = {};
        tr.kind = is_union ? TY_UNION : TY_STRUCT;
        tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
        stid = tu_alloc_type(env, tr);
    }

    uint32_t di = alloc_def_struct_slot(d_def_struct_cnt, max_def_structs, dstr_chunk_base, dstr_chunk_rem);
    if (di == UINT32_MAX) {
        cur.pos = p0;
        return false;
    }
    DeferredStructDef def = {};
    def.tu_id      = tu_id;
    def.tid        = stid;
    def.lbrace     = lb;
    def.rbrace     = rb;
    def.sflags     = sflags;
    def.salign     = salign;
    def.is_union   = is_union ? 1u : 0u;
    def.done       = 0u;
    def.parsed     = 0u;
    def.pack_align = env.pack_align;
    d_def_structs[di] = def;
    env.types[stid].base = di + 1u;

    if (is_typedef && td_name_tok != UINT32_MAX) {
        uint64_t nh = ts.d_val[td_name_tok];
        uint32_t no = ts.d_off[td_name_tok], nl = ts.d_len[td_name_tok];
        int32_t ex = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, cur.hot);
        if (ex < 0) {
            SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
            sr.type_id = stid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1u;
            decl_add_sym(env, env.sym_hash, sr, cur.hot);
        } else {
            env.syms[ex].type_id = stid;
            decl_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, stid, cur.hot);
        }
    }

    cur.pos = after_semi;
    return true;
}

GPUCC_NOINLINE bool try_defer_func_decl(
    thread TokCursor& cur,
    device const TokenStreamSoA& ts,
    uint32_t tu_id,
    device TuEnv& env,
    device FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    thread uint32_t& n_jobs,
    device DeferredFuncDecl* d_def_funcs,
    device uint32_t* d_def_func_cnt,
    uint32_t max_def_funcs,
    thread uint32_t& def_chunk_base,
    thread uint32_t& def_chunk_rem)
{
    if (!d_def_funcs || !d_def_func_cnt || max_def_funcs == 0u) return false;
    uint32_t start_pos = cur.pos;
    uint8_t k0 = cur.kind();
    if (k0 == TK_TYPEDEF || k0 == TK_ENUM || k0 == TK_HASH || k0 == TK_ASM || k0 == TK_STATIC_ASSERT) return false;

    TokCursor tp = cur;
    uint16_t dflags = 0u, dalign = 0u;
    DeclAttrInfo dattr = {};
    bool has_type_spec = false;
    uint32_t fn_name_tok = UINT32_MAX;
    uint32_t lp = UINT32_MAX;

    while (tp.pos < tp.end) {
        uint8_t k = tp.kind();
        if (k == TK_ATTRIBUTE || k == TK_EXTENSION || k == TK_NORETURN || k == TK_THREAD || k == TK_ALIGNAS) {
            skip_gnu_attrs(tp, env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
            if (dattr.alias_len > 0u || dattr.mode_bytes != 0u) return false;
            continue;
        }
        if (k == TK_STATIC)   { dflags |= SF_STATIC; tp.pos++; continue; }
        if (k == TK_EXTERN)   { dflags |= SF_EXTERN; tp.pos++; continue; }
        if (k == TK_INLINE)   { dflags |= SF_INLINE; tp.pos++; continue; }
        if (k == TK_CONST)    { dflags |= SF_CONST; tp.pos++; continue; }
        if (k == TK_VOLATILE) { dflags |= SF_VOLATILE; tp.pos++; continue; }
        if (k == TK_REGISTER) { dflags |= SF_REGISTER; tp.pos++; continue; }
        if (k == TK_RESTRICT || k == TK_AUTO || k == TK_COMPLEX) { tp.pos++; continue; }
        if (k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT || k == TK_INT_KW ||
            k == TK_LONG || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_SIGNED || k == TK_UNSIGNED ||
            k == TK_INT128 || k == TK_FLOAT32 || k == TK_FLOAT64 || k == TK_FLOAT32X || k == TK_FLOAT64X ||
            k == TK_BUILTIN_VA_LIST) {
            has_type_spec = true;
            tp.pos++;
            continue;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            if (tp.kind(1u) != TK_IDENT) return false;
            uint8_t k2 = tp.kind(2u);
            if (k2 == TK_LBRACE) return false;
            has_type_spec = true;
            tp.pos += 2u;
            continue;
        }
        if (k == TK_ENUM) {
            if (tp.kind(1u) != TK_IDENT) return false;
            if (tp.kind(2u) == TK_LBRACE) return false;
            has_type_spec = true;
            tp.pos += 2u;
            continue;
        }
        if (k == TK_STAR) {
            if (!has_type_spec) return false;
            tp.pos++;
            continue;
        }
        if (k == TK_IDENT) {
            if (!has_type_spec) {
                uint32_t td = 0u;
                if (!decl_lookup_typedef_tid(env, ts.d_src, tp.tok_val(), tp.tok_str(), tp.tok_len(), td, cur.hot)) return false;
                has_type_spec = true;
                tp.pos++;
                continue;
            }
            if (tp.kind(1u) == TK_LPAREN) {
                fn_name_tok = tp.pos;
                lp = tp.pos + 1u;
                break;
            }
            // Could be a second typedef? Reject to be safe
            return false;
        }
        return false;
    }

    if (!has_type_spec || fn_name_tok == UINT32_MAX || lp == UINT32_MAX) return false;

    // Scan matching ')' for parameter list
    uint32_t p = lp + 1u;
    int pd = 1;
    while (p < cur.end && pd > 0) {
        uint8_t pk = ts.d_kind[p];
        if (pk == TK_LPAREN) pd++;
        else if (pk == TK_RPAREN) pd--;
        else if (pk == TK_LBRACE || pk == TK_RBRACE || pk == TK_SEMI || pk == TK_EOF) return false;
        if (pd > 0) p++;
    }
    if (pd != 0 || p >= cur.end) return false;
    uint32_t rp = p;

    tp.pos = rp + 1u;
    if (is_gnu_attr_start(tp.kind())) {
        skip_gnu_attrs(tp, env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
        if (dattr.alias_len > 0u || dattr.mode_bytes != 0u) return false;
    }

    uint8_t after_k = tp.kind();
    bool is_def = false;
    uint32_t body_s = UINT32_MAX, body_e = UINT32_MAX, next_pos = UINT32_MAX;
    if (after_k == TK_SEMI) {
        is_def = false;
        next_pos = tp.pos + 1u;
    } else if (after_k == TK_LBRACE) {
        is_def = true;
        body_s = tp.pos;
        body_e = (ts.d_match && ts.d_match[body_s] != UINT32_MAX && ts.d_match[body_s] < cur.end)
                 ? ts.d_match[body_s] : UINT32_MAX;
        if (body_e == UINT32_MAX) return false;
        next_pos = body_e + 1u;
    } else {
        return false;
    }

    uint64_t nh = ts.d_val[fn_name_tok];
    uint32_t no = ts.d_off[fn_name_tok];
    uint32_t nl = ts.d_len[fn_name_tok];
    bool is_gnu_ext_inl = ((dflags & SF_EXTERN) != 0u) && ((dflags & SF_INLINE) != 0u);
    uint8_t link = ((dflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
    int32_t sid = env.single_threaded
        ? tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl)
        : decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, cur.hot);

    if (!is_def) {
        if (sid < 0) {
            uint32_t didx = alloc_def_func_slot(d_def_func_cnt, max_def_funcs, def_chunk_base, def_chunk_rem);
            if (didx == UINT32_MAX) return false;
            SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
            sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
            sr.linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_EXTERN;
            sr.section = SEC_UNDEF; sr.is_defined = 0u;
            sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
            sr.asm_name_off = dattr.asm_off; sr.asm_name_len = dattr.asm_len;
            sr.val = (int64_t)(didx + 1u);
            sid = decl_add_sym_no_pollute(env, env.sym_hash, sr, cur.hot);
            if (sid < 0) {
                d_def_funcs[didx].skip = 1u;
                return false;
            }
            DeferredFuncDecl df = {};
            df.tu_id       = tu_id;
            df.start_pos   = start_pos;
            df.end_pos     = rp + 1u;
            df.body_e      = UINT32_MAX;
            df.sym_id      = (uint32_t)sid;
            df.job_slot    = UINT32_MAX;
            df.is_def      = 0u;
            df.skip        = 0u;
            df.quick_flags = dflags;
            d_def_funcs[didx] = df;
        } else {
            if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
            if (dattr.asm_len > 0u) { env.syms[sid].asm_name_off = dattr.asm_off; env.syms[sid].asm_name_len = dattr.asm_len; }
        }
        cur.pos = next_pos;
        return true;
    }

    // Function definition
    if (n_jobs >= max_jobs_per_tu) return false;
    uint32_t didx = alloc_def_func_slot(d_def_func_cnt, max_def_funcs, def_chunk_base, def_chunk_rem);
    if (didx == UINT32_MAX) return false;

    uint8_t fsec = (dattr.sec_len > 0u)
        ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, true, false, false, dalign ? dalign : 16u)
        : SEC_TEXT;
    if (sid < 0) {
        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
        sr.linkage = link; sr.section = fsec; sr.is_defined = 1u;
        sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
        sr.asm_name_off = dattr.asm_off; sr.asm_name_len = dattr.asm_len;
        sr.val = (int64_t)(didx + 1u);
        sid = decl_add_sym_no_pollute(env, env.sym_hash, sr, cur.hot);
        if (sid < 0) return false;
    } else {
        if (env.syms[sid].kind == SYM_FUNC && env.syms[sid].type_id == UINT32_MAX && env.syms[sid].val > 0) {
            uint32_t old_didx = (uint32_t)(env.syms[sid].val - 1);
            if (old_didx < max_def_funcs) d_def_funcs[old_didx].skip = 1u;
        }
        env.syms[sid].type_id    = UINT32_MAX;
        env.syms[sid].linkage    = link;
        env.syms[sid].section    = fsec;
        env.syms[sid].is_defined = 1u;
        env.syms[sid].val        = (int64_t)(didx + 1u);
        if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
        if (dattr.asm_len > 0u) { env.syms[sid].asm_name_off = dattr.asm_off; env.syms[sid].asm_name_len = dattr.asm_len; }
        decl_hot_invalidate_sym(nh, cur.hot);
    }

    uint32_t jslot = n_jobs++;
    FuncJob fj = {};
    fj.tu_id      = tu_id;
    fj.sym_id     = (uint32_t)sid;
    fj.type_id    = UINT32_MAX;
    fj.body_start = body_s;
    fj.body_end   = body_e;
    fj.tok_len    = body_e - body_s + 1u;
    bool is_si = ((dflags & SF_INLINE) != 0u) && (((dflags & SF_STATIC) != 0u) || ((dflags & SF_EXTERN) != 0u)) &&
                 ((dflags & SF_USED) == 0u) &&
                 (dattr.sec_len == 0u || dev_streq_cstr(tu_str_ptr(env, ts.d_src, dattr.sec_off), dattr.sec_len, ".init.text"));
    fj.func_flags = (is_si ? 1u : 0u) | ((dflags & SF_USED) ? 32u : 0u);
    my_jobs[jslot] = fj;

    DeferredFuncDecl df = {};
    df.tu_id       = tu_id;
    df.start_pos   = start_pos;
    df.end_pos     = rp + 1u;
    df.body_e      = body_e;
    df.sym_id      = (uint32_t)sid;
    df.job_slot    = jslot;
    df.is_def      = 1u;
    df.skip        = 0u;
    df.quick_flags = dflags;
    d_def_funcs[didx] = df;

    cur.pos = next_pos;
    return true;
}

// ============================================================
// Top-Level TU Declaration Pass (single thread per TU, ZERO recursion!)
// ============================================================
// Fast native GPU handlers for Linux 6.12 EXPORT_SYMBOL* and .initcall* file-scope asm(...)!
static inline void asm_sec_skip_ws(device const char* txt, uint32_t len, thread uint32_t& p) {
    while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r')) p++;
}
static inline void asm_sec_skip_sep(device const char* txt, uint32_t len, thread uint32_t& p) {
    while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == ';')) p++;
}
static inline bool asm_sec_match_lit(device const char* txt, uint32_t len, thread uint32_t& p, constant const char* lit) {
    uint32_t q = p;
    for (uint32_t i = 0u; lit[i] != '\0'; i++) {
        if (q >= len || txt[q] != lit[i]) return false;
        q++;
    }
    p = q;
    return true;
}
static inline bool asm_sec_parse_qstr(device const char* txt, uint32_t len, thread uint32_t& p, thread uint32_t& out_s, thread uint32_t& out_l) {
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != '"') return false;
    p++;
    out_s = p;
    while (p < len && txt[p] != '"') {
        if (txt[p] == '\\') return false;
        p++;
    }
    if (p >= len) return false;
    out_l = p - out_s;
    p++;
    return true;
}

GPUCC_NOINLINE bool try_emit_export_symbol_dev(
    device TuEnv& env, device const char* d_src, device const char* txt, uint32_t len,
    threadgroup DeclHotCacheTG* hot = nullptr)
{
    uint32_t p = 0u;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".section")) return false;
    asm_sec_skip_ws(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, "\".export_symbol\"")) return false;
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != ',') return false;
    p++; asm_sec_skip_ws(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, "\"a\"")) return false;
    asm_sec_skip_sep(txt, len, p);

    uint32_t lbl_s = p;
    if (!asm_sec_match_lit(txt, len, p, "__export_symbol_")) return false;
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((uchar)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    uint32_t lbl_l = p - lbl_s;
    if (sym_l == 0u) return false;
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != ':') return false;
    p++;
    asm_sec_skip_sep(txt, len, p);

    uint32_t lic_s = 0u, lic_l = 0u, ns_s = 0u, ns_l = 0u;
    if (!asm_sec_match_lit(txt, len, p, ".asciz") || !asm_sec_parse_qstr(txt, len, p, lic_s, lic_l)) return false;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".asciz") || !asm_sec_parse_qstr(txt, len, p, ns_s, ns_l)) return false;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".balign")) return false;
    asm_sec_skip_ws(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, "8")) return false;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".quad")) return false;
    asm_sec_skip_ws(txt, len, p);
    uint32_t sym2_s = p;
    while (p < len && (is_ident_cont_ch((uchar)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym2_l = p - sym2_s;
    if (sym2_l != sym_l || !dev_streq(txt + sym_s, sym_l, txt + sym2_s, sym2_l)) return false;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".previous")) return false;
    asm_sec_skip_sep(txt, len, p);
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = decl_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l, hot);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, 15u);
    if (sec_nm_off == UINT32_MAX) return false;
    constant const char* s_es = ".export_symbol";
    for (uint32_t i = 0u; i < 14u; i++) env.synth_names[sec_nm_off + i] = s_es[i];
    env.synth_names[sec_nm_off + 14u] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, 14u, false, true, false, 8u);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t str_bytes = (lic_l + 1u) + (ns_l + 1u);
    uint32_t ref_off   = (str_bytes + 7u) & ~7u;
    uint32_t total_sz  = ref_off + 8u;
    uint32_t doff = tu_alloc_data(env, total_sz, 8u);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0u; i < total_sz; i++) env.data[doff + i] = 0u;
    for (uint32_t i = 0u; i < lic_l; i++) env.data[doff + i] = (uint8_t)txt[lic_s + i];
    env.data[doff + lic_l] = 0u;
    for (uint32_t i = 0u; i < ns_l; i++) env.data[doff + lic_l + 1u + i] = (uint8_t)txt[ns_s + i];
    env.data[doff + lic_l + 1u + ns_l] = 0u;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff + ref_off, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, vsec, 0u};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0u; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec es = {};
    es.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    es.name_off   = 0x80000000u | l_off;
    es.name_len   = lbl_l;
    es.kind       = SYM_VAR;
    es.linkage    = LINK_STATIC;
    es.section    = vsec;
    es.is_defined = 1u;
    es.type_id    = TID_U8;
    es.val        = (int64_t)doff;
    int32_t esid = decl_add_sym(env, env.sym_hash, es, hot);
    if (esid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)esid, doff, total_sz, 8u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0u, 0u, 0u}};
    return true;
}

GPUCC_NOINLINE bool try_emit_initcall_dev(
    device TuEnv& env, device const char* d_src, device const char* txt, uint32_t len,
    threadgroup DeclHotCacheTG* hot = nullptr)
{
    uint32_t p = 0u;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".section")) return false;
    uint32_t sec_s = 0u, sec_l = 0u;
    if (!asm_sec_parse_qstr(txt, len, p, sec_s, sec_l) || sec_l < 10u) return false;
    if (!dev_streq_cstr(txt + sec_s, 9u, ".initcall")) return false;
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != ',') return false;
    p++; asm_sec_skip_ws(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, "\"a\"")) return false;
    asm_sec_skip_sep(txt, len, p);

    uint32_t lbl_s = p;
    while (p < len && (is_ident_cont_ch((uchar)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t lbl_l = p - lbl_s;
    if (lbl_l == 0u) return false;
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != ':') return false;
    p++;
    asm_sec_skip_sep(txt, len, p);

    if (!asm_sec_match_lit(txt, len, p, ".long")) return false;
    asm_sec_skip_ws(txt, len, p);
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((uchar)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    if (sym_l == 0u) return false;
    asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != '-') return false;
    p++; asm_sec_skip_ws(txt, len, p);
    if (p >= len || txt[p] != '.') return false;
    p++;
    asm_sec_skip_sep(txt, len, p);
    if (!asm_sec_match_lit(txt, len, p, ".previous")) return false;
    asm_sec_skip_sep(txt, len, p);
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = decl_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l, hot);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, sec_l + 1u);
    if (sec_nm_off == UINT32_MAX) return false;
    for (uint32_t i = 0u; i < sec_l; i++) env.synth_names[sec_nm_off + i] = txt[sec_s + i];
    env.synth_names[sec_nm_off + sec_l] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, sec_l, false, true, false, 4u);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t doff = tu_alloc_data(env, 4u, 4u);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0u; i < 4u; i++) env.data[doff + i] = 0u;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff, (uint32_t)tsid, 0, R_X86_64_PC32, REL_SYM, vsec, 0u};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0u; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec ic = {};
    ic.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    ic.name_off   = 0x80000000u | l_off;
    ic.name_len   = lbl_l;
    ic.kind       = SYM_VAR;
    ic.linkage    = LINK_STATIC;
    ic.section    = vsec;
    ic.is_defined = 1u;
    ic.type_id    = TID_I32;
    ic.val        = (int64_t)doff;
    int32_t icsid = decl_add_sym(env, env.sym_hash, ic, hot);
    if (icsid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)icsid, doff, 4u, 4u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0u, 0u, 0u}};
    return true;
}

// ============================================================
// Giant-TU Multi-Warp Pre-Scan & Fast PreDeclItem Executors
// ============================================================
inline bool is_builtin_sizeof_at(device const uint8_t* kinds, uint32_t p, uint32_t lim) {
    if (p + 3u >= lim || kinds[p + 1u] != TK_LPAREN) return false;
    bool has_b = false;
    uint32_t qlim = (p + 12u < lim) ? (p + 12u) : lim;
    for (uint32_t q = p + 2u; q < qlim; q++) {
        uint8_t k = kinds[q];
        if (k == TK_RPAREN) return has_b;
        if (k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT || k == TK_INT_KW ||
            k == TK_LONG || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_INT128 || k == TK_SIGNED || k == TK_UNSIGNED) {
            has_b = true; continue;
        }
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_STAR) continue;
        return false;
    }
    return false;
}

inline bool try_match_addressable_ro(
    device const TokenStreamSoA& ts, uint32_t cur_pos, uint32_t lim,
    thread uint32_t& out_name_tok, thread uint32_t& out_target_tok,
    thread uint32_t& out_sec_str_tok, thread uint32_t& out_after_semi)
{
    constexpr uint64_t H_USED     = decl_fnv1a_cstr("used");
    constexpr uint64_t H_PUSED    = decl_fnv1a_cstr("__used__");
    constexpr uint64_t H_SECTION  = decl_fnv1a_cstr("section");
    constexpr uint64_t H_PSECTION = decl_fnv1a_cstr("__section__");
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    if (cur_pos + 16u >= lim) return false;
    if (kinds[cur_pos] != TK_STATIC || kinds[cur_pos + 1u] != TK_VOID ||
        kinds[cur_pos + 2u] != TK_STAR) return false;
    uint32_t p = cur_pos + 3u;
    while (p < lim && (kinds[p] == TK_CONST || kinds[p] == TK_VOLATILE || kinds[p] == TK_RESTRICT)) p++;
    uint32_t sec_str_tok = UINT32_MAX;
    uint32_t plim = (cur_pos + 64u < lim) ? (cur_pos + 64u) : lim;
    while (p < plim && kinds[p] == TK_ATTRIBUTE) {
        p++;
        if (p >= plim || kinds[p] != TK_LPAREN) return false;
        uint32_t as = p, ae = p + 1u;
        int pd = 1;
        while (ae < plim && pd > 0) {
            uint8_t ck = kinds[ae];
            if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
            ae++;
        }
        if (pd != 0) return false;
        for (uint32_t i = as; i < ae; i++) {
            if (kinds[i] == TK_IDENT) {
                uint64_t h = tvals[i];
                if (h == H_USED || h == H_PUSED) continue;
                if ((h == H_SECTION || h == H_PSECTION) &&
                    i + 3u < ae && kinds[i + 1u] == TK_LPAREN &&
                    kinds[i + 2u] == TK_STR && kinds[i + 3u] == TK_RPAREN) {
                    uint32_t so = ts.d_off[i + 2u], sl = ts.d_len[i + 2u];
                    if (sl == 22u && dev_streq_cstr(ts.d_src + so + 1u, 20u, ".discard.addressable")) {
                        sec_str_tok = i + 2u;
                        i += 3u;
                        continue;
                    }
                    return false;
                }
                return false;
            }
        }
        p = ae;
    }
    if (sec_str_tok == UINT32_MAX || p + 10u >= plim) return false;
    if (kinds[p] != TK_IDENT) return false;
    uint32_t name_tok = p++;
    if (kinds[p] != TK_ASSIGN) return false;
    p++;
    if (kinds[p] != TK_LPAREN || kinds[p + 1u] != TK_VOID ||
        kinds[p + 2u] != TK_STAR || kinds[p + 3u] != TK_RPAREN) return false;
    p += 4u;
    if (p + 5u >= plim || kinds[p] != TK_LPAREN) return false;
    p++;
    if (kinds[p] == TK_IDENT && kinds[p + 1u] == TK_RPAREN) {
        p += 2u;
    } else if (p + 2u < plim && kinds[p] == TK_UNSIGNED && kinds[p + 1u] == TK_LONG && kinds[p + 2u] == TK_RPAREN) {
        p += 3u;
    } else {
        return false;
    }
    if (p + 2u >= plim || kinds[p] != TK_AMP ||
        kinds[p + 1u] != TK_IDENT || kinds[p + 2u] != TK_SEMI) return false;
    out_name_tok    = name_tok;
    out_target_tok  = p + 1u;
    out_sec_str_tok = sec_str_tok;
    out_after_semi  = p + 3u;
    return true;
}

// 32-Lane SIMDgroup-Parallel Safe Cut Finder
inline uint32_t find_safe_tu_cut_warp(
    device const TokenStreamSoA& ts, uint32_t target, uint32_t tok_start, uint32_t tok_end, uint32_t lane)
{
    if (target <= tok_start) return tok_start;
    if (target >= tok_end || !ts.d_depth) return tok_end;
    device const uint8_t* kinds  = ts.d_kind;
    device const int32_t* depths = ts.d_depth;
    for (uint32_t base = target; base < tok_end; base += 32u) {
        uint32_t p = base + lane;
        bool ok = false;
        if (p < tok_end && depths[p] == 0) {
            uint8_t k = kinds[p];
            if (k == TK_STATIC || k == TK_EXTERN || k == TK_TYPEDEF || k == TK_INLINE || k == TK_STATIC_ASSERT) {
                uint8_t kp = kinds[p - 1u];
                int32_t dp = depths[p - 1u];
                if ((kp == TK_SEMI && dp == 0) || (kp == TK_RBRACE && dp == 1)) ok = true;
            }
        }
        uint32_t m = warp_ballot(ok);
        if (m != 0u) return base + (uint32_t)(__ffs(m) - 1);
    }
    return tok_end;
}

inline void prescan_emit_serial_span(
    device PreDeclItem* out_items, uint32_t max_items, thread uint32_t& n_out,
    uint32_t s, uint32_t e, uint32_t lane)
{
    if (lane == 0u && e > s) {
        if (n_out > 0u && (out_items[n_out - 1u].meta >> 24) == PRE_SERIAL &&
            out_items[n_out - 1u].end_pos == s) {
            out_items[n_out - 1u].end_pos = e;
        } else if (n_out < max_items) {
            out_items[n_out++] = PreDeclItem{ s, e, 0u, 0u, ((uint32_t)PRE_SERIAL << 24), 0u };
        }
    }
}

GPUCC_NOINLINE void run_giant_tu_prescan_warp(
    device const TokenStreamSoA& ts,
    uint32_t chunk_s,
    uint32_t chunk_e,
    device PreDeclItem* out_items,
    uint32_t max_items,
    thread uint32_t& out_cnt,
    uint32_t lane)
{
    constexpr uint64_t H_USED     = decl_fnv1a_cstr("used");
    constexpr uint64_t H_PUSED    = decl_fnv1a_cstr("__used__");
    constexpr uint64_t H_CTOR     = decl_fnv1a_cstr("constructor");
    constexpr uint64_t H_PCTOR    = decl_fnv1a_cstr("__constructor__");
    constexpr uint64_t H_DTOR     = decl_fnv1a_cstr("destructor");
    constexpr uint64_t H_PDTOR    = decl_fnv1a_cstr("__destructor__");
    constexpr uint64_t H_WEAK     = decl_fnv1a_cstr("weak");
    constexpr uint64_t H_PWEAK    = decl_fnv1a_cstr("__weak__");
    constexpr uint64_t H_SECTION  = decl_fnv1a_cstr("section");
    constexpr uint64_t H_PSECTION = decl_fnv1a_cstr("__section__");
    constexpr uint64_t H_ALIAS    = decl_fnv1a_cstr("alias");
    constexpr uint64_t H_PALIAS   = decl_fnv1a_cstr("__alias__");
    constexpr uint64_t H_MODE     = decl_fnv1a_cstr("mode");
    constexpr uint64_t H_PMODE    = decl_fnv1a_cstr("__mode__");
    constexpr uint64_t H_CLEANUP  = decl_fnv1a_cstr("cleanup");
    constexpr uint64_t H_PCLEANUP = decl_fnv1a_cstr("__cleanup__");

    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    uint32_t cur_pos = chunk_s;
    uint32_t n_out   = 0u;

    while (cur_pos < chunk_e) {
        uint8_t fk = kinds[cur_pos];
        if (fk == TK_EOF) break;
        if (fk == TK_SEMI) { cur_pos++; continue; }

        // Overflow guard: leave 1 slot so remainder becomes one exact PRE_SERIAL span!
        if (simd_broadcast_first(n_out) + 2u >= max_items) {
            prescan_emit_serial_span(out_items, max_items, n_out, cur_pos, chunk_e, lane);
            break;
        }

        // 1. _Static_assert(...); -> drop completely!
        if (fk == TK_STATIC_ASSERT) {
            uint32_t nxt = cur_pos + 1u;
            if (lane == 0u) {
                if (nxt < chunk_e && kinds[nxt] == TK_LPAREN) {
                    int pd = 1; nxt++;
                    while (nxt < chunk_e && pd > 0) {
                        uint8_t ck = kinds[nxt];
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        nxt++;
                    }
                }
                if (nxt < chunk_e && kinds[nxt] == TK_SEMI) nxt++;
            }
            cur_pos = simd_broadcast_first(nxt);
            continue;
        }

        uint8_t fk1 = (cur_pos + 1u < chunk_e) ? kinds[cur_pos + 1u] : TK_EOF;
        uint8_t fk2 = (cur_pos + 2u < chunk_e) ? kinds[cur_pos + 2u] : TK_EOF;

        // 2. Forward tag decl `struct/union/enum IDENT;`
        if ((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && fk1 == TK_IDENT && fk2 == TK_SEMI) {
            if (lane == 0u) {
                out_items[n_out++] = PreDeclItem{ (uint32_t)fk, 0u, cur_pos + 1u, 0u, ((uint32_t)PRE_FWD_TAG << 24), 0u };
            }
            cur_pos += 3u;
            continue;
        }

        // 2b. Top-level `asm [qualifiers] ( TK_STR+ ) ;` -> PRE_TOP_ASM!
        if (fk == TK_ASM) {
            uint32_t fstr = 0u, astr = 0u, after_s = 0u;
            if (lane == 0u) {
                uint32_t p = cur_pos + 1u;
                while (p < chunk_e && (kinds[p] == TK_VOLATILE || kinds[p] == TK_CONST ||
                                       kinds[p] == TK_INLINE || kinds[p] == TK_GOTO)) p++;
                if (p + 3u < chunk_e && kinds[p] == TK_LPAREN && kinds[p + 1u] == TK_STR) {
                    fstr = p + 1u;
                    uint32_t q = fstr;
                    while (q < chunk_e && kinds[q] == TK_STR) q++;
                    if (q < chunk_e && kinds[q] == TK_RPAREN) {
                        astr = q;
                        uint32_t end_a = q + 1u;
                        if (end_a < chunk_e && kinds[end_a] == TK_SEMI) end_a++;
                        after_s = end_a;
                    }
                }
            }
            after_s = simd_broadcast_first(after_s);
            if (after_s != 0u) {
                if (lane == 0u) {
                    out_items[n_out++] = PreDeclItem{ cur_pos, after_s, fstr, astr, ((uint32_t)PRE_TOP_ASM << 24), 0u };
                }
                cur_pos = after_s;
                continue;
            }
        }

        // 2c. Linux `__ADDRESSABLE(sym)` -> PRE_ADDRESSABLE!
        if (fk == TK_STATIC && fk1 == TK_VOID && fk2 == TK_STAR) {
            uint32_t nt = 0u, tt = 0u, st = 0u, after_s = 0u;
            if (lane == 0u && try_match_addressable_ro(ts, cur_pos, chunk_e, nt, tt, st, after_s)) {
                out_items[n_out++] = PreDeclItem{ nt, tt, st, cur_pos, ((uint32_t)PRE_ADDRESSABLE << 24), after_s };
            }
            after_s = simd_broadcast_first(after_s);
            if (after_s != 0u) {
                cur_pos = after_s;
                continue;
            }
        }

        // 3. Deferrable `struct/union TAG { ... } [attrs];`
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_IDENT && fk2 == TK_LBRACE) {
            uint32_t lb = cur_pos + 2u;
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                uint32_t after_semi = 0u;
                uint32_t has_attr = 0u;
                if (lane == 0u) {
                    uint32_t ap = rb + 1u;
                    while (ap < chunk_e) {
                        uint8_t ak = kinds[ap];
                        if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                        if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                            has_attr = 1u; ap++;
                            if (ap < chunk_e && kinds[ap] == TK_LPAREN) {
                                int pd = 1; ap++;
                                while (ap < chunk_e && pd > 0) {
                                    uint8_t ck = kinds[ap];
                                    if (ck == TK_LPAREN) pd++;
                                    else if (ck == TK_RPAREN) pd--;
                                    ap++;
                                }
                            }
                            continue;
                        }
                        break;
                    }
                    if (ap < chunk_e && kinds[ap] == TK_SEMI) after_semi = ap + 1u;
                }
                after_semi = simd_broadcast_first(after_semi);
                has_attr   = simd_broadcast_first(has_attr);
                if (after_semi != 0u) {
                    bool defer_ok = true;
                    for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                        uint32_t pos = p + lane;
                        bool bad = false;
                        if (pos < rb) {
                            uint8_t k = kinds[pos];
                            if (k == TK_BUILTIN_OFFSETOF || k == TK_TYPEOF || k == TK_HASH) bad = true;
                            else if (k == TK_ENUM) {
                                uint8_t ek1 = (pos + 1u < rb) ? kinds[pos + 1u] : TK_EOF;
                                uint8_t ek2 = (pos + 2u < rb) ? kinds[pos + 2u] : TK_EOF;
                                if (!(ek1 == TK_IDENT && (ek2 == TK_IDENT || ek2 == TK_STAR || ek2 == TK_CONST || ek2 == TK_VOLATILE))) bad = true;
                            } else if ((k == TK_SIZEOF || k == TK_ALIGNOF) && !is_builtin_sizeof_at(kinds, pos, rb)) bad = true;
                            else if ((k == TK_STRUCT || k == TK_UNION) && pos + 2u < rb &&
                                     kinds[pos + 1u] == TK_IDENT && kinds[pos + 2u] == TK_LBRACE) bad = true;
                        }
                        if (warp_ballot(bad) != 0u) { defer_ok = false; break; }
                    }
                    if (defer_ok) {
                        if (lane == 0u) {
                            uint32_t sub = ((fk == TK_UNION) ? 1u : 0u) | 2u | (has_attr ? 8u : 0u);
                            out_items[n_out++] = PreDeclItem{ cur_pos, lb, rb, cur_pos + 1u, ((uint32_t)PRE_STRUCT << 24) | (sub << 16), after_semi };
                        }
                        cur_pos = after_semi;
                        continue;
                    }
                }
            }
        }

        // 4. Deferrable `typedef struct/union [TAG] { ... } [attrs] NAME;`
        if (fk == TK_TYPEDEF && (fk1 == TK_STRUCT || fk1 == TK_UNION)) {
            uint8_t fk3 = (cur_pos + 3u < chunk_e) ? kinds[cur_pos + 3u] : TK_EOF;
            bool has_tag = (fk2 == TK_IDENT && fk3 == TK_LBRACE);
            bool is_anon = (fk2 == TK_LBRACE);
            if (has_tag || is_anon) {
                uint32_t lb = has_tag ? (cur_pos + 3u) : (cur_pos + 2u);
                uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
                if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                    uint32_t name_p = 0u;
                    uint32_t has_attr = 0u;
                    if (lane == 0u) {
                        uint32_t ap = rb + 1u;
                        while (ap < chunk_e) {
                            uint8_t ak = kinds[ap];
                            if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                            if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                                has_attr = 1u; ap++;
                                if (ap < chunk_e && kinds[ap] == TK_LPAREN) {
                                    int pd = 1; ap++;
                                    while (ap < chunk_e && pd > 0) {
                                        uint8_t ck = kinds[ap];
                                        if (ck == TK_LPAREN) pd++;
                                        else if (ck == TK_RPAREN) pd--;
                                        ap++;
                                    }
                                }
                                continue;
                            }
                            break;
                        }
                        if (ap + 1u < chunk_e && kinds[ap] == TK_IDENT && kinds[ap + 1u] == TK_SEMI) name_p = ap;
                    }
                    name_p   = simd_broadcast_first(name_p);
                    has_attr = simd_broadcast_first(has_attr);
                    if (name_p != 0u) {
                        bool defer_ok = true;
                        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                            uint32_t pos = p + lane;
                            bool bad = false;
                            if (pos < rb) {
                                uint8_t k = kinds[pos];
                                if (k == TK_BUILTIN_OFFSETOF || k == TK_TYPEOF || k == TK_HASH) bad = true;
                                else if (k == TK_ENUM) {
                                    uint8_t ek1 = (pos + 1u < rb) ? kinds[pos + 1u] : TK_EOF;
                                    uint8_t ek2 = (pos + 2u < rb) ? kinds[pos + 2u] : TK_EOF;
                                    if (!(ek1 == TK_IDENT && (ek2 == TK_IDENT || ek2 == TK_STAR || ek2 == TK_CONST || ek2 == TK_VOLATILE))) bad = true;
                                } else if ((k == TK_SIZEOF || k == TK_ALIGNOF) && !is_builtin_sizeof_at(kinds, pos, rb)) bad = true;
                                else if ((k == TK_STRUCT || k == TK_UNION) && pos + 2u < rb &&
                                         kinds[pos + 1u] == TK_IDENT && kinds[pos + 2u] == TK_LBRACE) bad = true;
                            }
                            if (warp_ballot(bad) != 0u) { defer_ok = false; break; }
                        }
                        if (defer_ok) {
                            if (lane == 0u) {
                                uint32_t sub = ((fk1 == TK_UNION) ? 1u : 0u) | (has_tag ? 2u : 0u) | 4u | (has_attr ? 8u : 0u);
                                out_items[n_out++] = PreDeclItem{ cur_pos, lb, rb, name_p, ((uint32_t)PRE_STRUCT << 24) | (sub << 16),
                                                                  has_tag ? (cur_pos + 2u) : 0u };
                            }
                            cur_pos = name_p + 2u;
                            continue;
                        }
                    }
                }
            }
        }

        // 4b. Simple `[__extension__] typedef <type> [*] IDENT;` -> PRE_TYPEDEF!
        if (fk == TK_TYPEDEF || (fk == TK_EXTENSION && fk1 == TK_TYPEDEF)) {
            uint32_t pos = cur_pos + 1u + lane;
            bool in32 = (pos < chunk_e);
            uint8_t k0 = in32 ? kinds[pos] : TK_EOF;
            uint32_t smask = warp_ballot(in32 && k0 == TK_SEMI);
            if (smask != 0u) {
                uint32_t slane = (uint32_t)(__ffs(smask) - 1);
                bool bad = in32 && (lane < slane) &&
                           (k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASSIGN ||
                            k0 == TK_ASM || k0 == TK_ATTRIBUTE || k0 == TK_ALIGNAS || k0 == TK_TYPEOF ||
                            k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_COMMA);
                if (warp_ballot(bad) == 0u && slane >= 2u) {
                    uint32_t semi_p = cur_pos + 1u + slane;
                    if (kinds[semi_p - 1u] == TK_IDENT) {
                        if (lane == 0u) {
                            out_items[n_out++] = PreDeclItem{ cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_TYPEDEF << 24), 0u };
                        }
                        cur_pos = semi_p + 1u;
                        continue;
                    }
                }
            }
        }

        // 4c. Top-level `enum [IDENT] { ... };` -> PRE_ENUM!
        if (fk == TK_ENUM && (fk1 == TK_LBRACE || (fk1 == TK_IDENT && fk2 == TK_LBRACE))) {
            uint32_t lb = (fk1 == TK_LBRACE) ? (cur_pos + 1u) : (cur_pos + 2u);
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            if (rb != UINT32_MAX && rb + 1u < chunk_e && kinds[rb + 1u] == TK_SEMI) {
                bool simp = true;
                bool expr_ok = true;
                for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                    uint32_t pos = p + lane;
                    bool in_r = (pos < rb);
                    bool bad_s = false, bad_e = false;
                    if (in_r) {
                        uint8_t k0 = kinds[pos];
                        uint8_t kp = (pos > lb + 1u) ? kinds[pos - 1u] : TK_LBRACE;
                        uint8_t kn = (pos + 1u < rb) ? kinds[pos + 1u] : TK_RBRACE;
                        if (k0 == TK_IDENT) {
                            if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_COMMA || kn == TK_RBRACE || kn == TK_ASSIGN))) bad_s = true;
                        } else if (k0 == TK_ASSIGN) {
                            if (!(kp == TK_IDENT && (kn == TK_INT || kn == TK_CHAR || kn == TK_MINUS || kn == TK_PLUS))) bad_s = true;
                        } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                            if (!(kp == TK_ASSIGN && (kn == TK_INT || kn == TK_CHAR))) bad_s = true;
                        } else if (k0 == TK_INT || k0 == TK_CHAR) {
                            if (!((kp == TK_ASSIGN || kp == TK_MINUS || kp == TK_PLUS) && (kn == TK_COMMA || kn == TK_RBRACE))) bad_s = true;
                        } else if (k0 == TK_COMMA) {
                            if (!(kp == TK_IDENT || kp == TK_INT || kp == TK_CHAR)) bad_s = true;
                        } else {
                            bad_s = true;
                            if (!(k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_TILDE || k0 == TK_BANG ||
                                  k0 == TK_STAR || k0 == TK_SLASH || k0 == TK_PERCENT ||
                                  k0 == TK_SHL || k0 == TK_SHR || k0 == TK_AMP || k0 == TK_CARET || k0 == TK_PIPE)) {
                                bad_e = true;
                            }
                        }
                    }
                    if (warp_ballot(bad_s) != 0u) simp = false;
                    if (warp_ballot(bad_e) != 0u) { expr_ok = false; break; }
                }
                if (expr_ok) {
                    if (lane == 0u) {
                        uint32_t ttok = (fk1 == TK_IDENT) ? (cur_pos + 1u) : UINT32_MAX;
                        uint32_t is_e = simp ? 0u : 1u;
                        out_items[n_out++] = PreDeclItem{ lb, rb, ttok, cur_pos, ((uint32_t)PRE_ENUM << 24) | (is_e << 16), rb + 2u };
                    }
                    cur_pos = rb + 2u;
                    continue;
                }
            }
        }

        // 4d. `extern typeof(SYM) SYM;` -> PRE_EXTERN_TYPEOF!
        if (fk == TK_EXTERN && fk1 == TK_TYPEOF && cur_pos + 6u < chunk_e &&
            fk2 == TK_LPAREN && kinds[cur_pos + 3u] == TK_IDENT &&
            kinds[cur_pos + 4u] == TK_RPAREN && kinds[cur_pos + 5u] == TK_IDENT &&
            kinds[cur_pos + 6u] == TK_SEMI &&
            tvals[cur_pos + 3u] == tvals[cur_pos + 5u] &&
            ts.d_len[cur_pos + 3u] == ts.d_len[cur_pos + 5u]) {
            if (lane == 0u) {
                out_items[n_out++] = PreDeclItem{ cur_pos, cur_pos + 7u, cur_pos + 3u, 0u, ((uint32_t)PRE_EXTERN_TYPEOF << 24), 0u };
            }
            cur_pos += 7u;
            continue;
        }

        // 4e. Simple `extern [attrs] <type> [*] [attrs] IDENT [ '[' ... ']' ] [attrs];` -> PRE_EXTERN_VAR!
        if (fk == TK_EXTERN) {
            uint32_t semi_p = 0u;
            bool ok_ext = true;
            int cur_pd = 0;
            uint32_t elim = (cur_pos + 48u < chunk_e) ? (cur_pos + 48u) : chunk_e;
            for (uint32_t bp = cur_pos + 1u; bp < elim; bp += 32u) {
                uint32_t pos = bp + lane;
                bool in_r = (pos < elim);
                uint8_t k0 = in_r ? kinds[pos] : TK_EOF;
                int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
                int pfx = simd_prefix_inclusive_sum(delta);
                int pd_after  = cur_pd + pfx;
                int pd_before = pd_after - delta;
                uint32_t smask = warp_ballot(in_r && pd_before == 0 && k0 == TK_SEMI);
                uint32_t sl = (smask != 0u) ? (uint32_t)(__ffs(smask) - 1) : 32u;
                bool act = in_r && (lane < sl);
                bool bad = false;
                if (act) {
                    if (pd_before < 0 || k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASM || k0 == TK_ALIGNAS || k0 == TK_TYPEOF) bad = true;
                    else if (pd_before == 0) {
                        if (k0 == TK_ASSIGN || k0 == TK_COMMA) bad = true;
                        else if (k0 == TK_LPAREN) {
                            uint8_t kp = (pos > cur_pos) ? kinds[pos - 1u] : TK_EOF;
                            if (kp != TK_ATTRIBUTE) bad = true;
                        }
                    }
                }
                if (warp_ballot(bad) != 0u) { ok_ext = false; break; }
                if (smask != 0u) { semi_p = bp + sl; break; }
                cur_pd = simd_shuffle(pd_after, ushort(31));
            }
            if (ok_ext && semi_p > cur_pos + 2u && cur_pd == 0) {
                if (lane == 0u) {
                    out_items[n_out++] = PreDeclItem{ cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_EXTERN_VAR << 24), 0u };
                }
                cur_pos = semi_p + 1u;
                continue;
            }
        }

        // 5. 32-lane Function Prototype / Definition Scanner -> PRE_FUNC!
        if (fk != TK_TYPEDEF && fk != TK_ASM && fk != TK_HASH &&
            !((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && (fk1 == TK_LBRACE || fk2 == TK_LBRACE))) {
            uint32_t lim         = (cur_pos + 512u < chunk_e) ? (cur_pos + 512u) : chunk_e;
            int      cur_pd      = 0;
            uint32_t fn_name_tok = UINT32_MAX;
            uint32_t fn_lparen   = UINT32_MAX;
            uint32_t fn_rparen   = UINT32_MAX;
            uint16_t qflags      = 0u;
            bool     saw_attr    = false;
            bool     saw_section = false;
            bool     has_type_bn = false;
            bool     ok          = true;
            uint8_t  end_kind    = 0u;
            uint32_t end_tok     = 0u;
            uint8_t  prev_k31    = TK_EOF;

            for (uint32_t p = cur_pos; p < lim; p += 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < lim);
                uint8_t k0 = in_r ? kinds[pos] : TK_EOF;
                uint8_t kp = (uint8_t)simd_shuffle_up((uint32_t)k0, ushort(1));
                if (lane == 0u) kp = prev_k31;
                uint8_t kn = (uint8_t)simd_shuffle_down((uint32_t)k0, ushort(1));
                if (lane == 31u) kn = (pos + 1u < chunk_e) ? kinds[pos + 1u] : TK_EOF;
                prev_k31 = (uint8_t)simd_shuffle((uint32_t)k0, ushort(31));

                int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
                int pfx = simd_prefix_inclusive_sum(delta);
                int pd_after  = cur_pd + pfx;
                int pd_before = pd_after - delta;

                uint32_t end_mask = warp_ballot(in_r && pd_before == 0 && (k0 == TK_SEMI || k0 == TK_LBRACE));
                uint32_t stop_lane = (end_mask != 0u) ? (uint32_t)(__ffs(end_mask) - 1) : 32u;
                bool active = in_r && (lane < stop_lane);

                bool reject = false;
                if (active) {
                    if (pd_before < 0) reject = true;
                    else if (pd_before == 0) {
                        if (k0 == TK_TYPEDEF || k0 == TK_ASSIGN || k0 == TK_COMMA ||
                            k0 == TK_LBRACK || k0 == TK_ASM || k0 == TK_STATIC_ASSERT) {
                            reject = true;
                        } else if (k0 == TK_LPAREN) {
                            if (kp == TK_IDENT) {
                                if (kn == TK_STAR) reject = true;
                            } else if (kp != TK_ATTRIBUTE && kp != TK_TYPEOF && kp != TK_ALIGNAS) {
                                reject = true;
                            }
                        }
                    } else {
                        if (k0 == TK_LBRACE || k0 == TK_RBRACE) reject = true;
                        else if (pd_before >= 2 && k0 == TK_IDENT) {
                            uint64_t ah = tvals[pos];
                            if (ah == H_ALIAS || ah == H_PALIAS ||
                                ah == H_MODE || ah == H_PMODE || ah == H_CLEANUP || ah == H_PCLEANUP) {
                                reject = true;
                            }
                        }
                    }
                }
                if (warp_ballot(reject) != 0u) { ok = false; break; }
                if (warp_ballot(active && pd_before >= 2 && k0 == TK_IDENT &&
                                (tvals[pos] == H_SECTION || tvals[pos] == H_PSECTION)) != 0u) {
                    saw_section = true;
                }

                uint32_t flp_mask = warp_ballot(active && pd_before == 0 && k0 == TK_LPAREN && kp == TK_IDENT);
                if (flp_mask != 0u) {
                    if (fn_lparen != UINT32_MAX || __popc(flp_mask) > 1) { ok = false; break; }
                    fn_lparen   = p + (uint32_t)(__ffs(flp_mask) - 1);
                    fn_name_tok = fn_lparen - 1u;
                }
                if (!has_type_bn) {
                    bool is_t = active && pd_before == 0 && (fn_name_tok == UINT32_MAX || pos < fn_name_tok) &&
                                (k0 == TK_STAR || k0 == TK_VOID || k0 == TK_BOOL || k0 == TK_CHAR_KW ||
                                 k0 == TK_SHORT || k0 == TK_INT_KW || k0 == TK_LONG || k0 == TK_FLOAT_KW ||
                                 k0 == TK_DOUBLE || k0 == TK_FLOAT32 || k0 == TK_FLOAT64 || k0 == TK_FLOAT32X ||
                                 k0 == TK_FLOAT64X || k0 == TK_SIGNED || k0 == TK_UNSIGNED || k0 == TK_STRUCT ||
                                 k0 == TK_UNION || k0 == TK_ENUM || k0 == TK_TYPEOF || k0 == TK_INT128 ||
                                 k0 == TK_BUILTIN_VA_LIST || (k0 == TK_IDENT && fn_name_tok != UINT32_MAX && pos < fn_name_tok));
                    if (warp_ballot(is_t) != 0u) has_type_bn = true;
                }
                if (fn_lparen != UINT32_MAX && fn_rparen == UINT32_MAX) {
                    uint32_t frp_mask = warp_ballot(active && pos > fn_lparen && pd_after == 0 && k0 == TK_RPAREN);
                    if (frp_mask != 0u) fn_rparen = p + (uint32_t)(__ffs(frp_mask) - 1);
                }
                if (fn_rparen != UINT32_MAX) {
                    bool bad_after = active && pos > fn_rparen && pd_before == 0 &&
                                     k0 != TK_ATTRIBUTE && k0 != TK_EXTENSION && k0 != TK_NORETURN &&
                                     k0 != TK_INLINE && k0 != TK_LPAREN;
                    if (warp_ballot(bad_after) != 0u) { ok = false; break; }
                }

                if (warp_ballot(active && pd_before == 0 &&
                                (k0 == TK_STATIC || k0 == TK_EXTERN || k0 == TK_INLINE || k0 == TK_ATTRIBUTE)) != 0u) {
                    if (warp_ballot(active && pd_before == 0 && k0 == TK_STATIC) != 0u) qflags |= SF_STATIC;
                    if (warp_ballot(active && pd_before == 0 && k0 == TK_EXTERN) != 0u) qflags |= SF_EXTERN;
                    if (warp_ballot(active && pd_before == 0 && k0 == TK_INLINE) != 0u) qflags |= SF_INLINE;
                    if (warp_ballot(active && pd_before == 0 && k0 == TK_ATTRIBUTE) != 0u) saw_attr = true;
                }
                if (saw_attr) {
                    uint64_t ah = (active && pd_before >= 2 && k0 == TK_IDENT) ? tvals[pos] : 0ull;
                    if (warp_ballot(ah == H_USED || ah == H_PUSED || ah == H_CTOR || ah == H_PCTOR || ah == H_DTOR || ah == H_PDTOR) != 0u)
                        qflags |= SF_USED;
                    if (warp_ballot(ah == H_WEAK || ah == H_PWEAK) != 0u)
                        qflags |= SF_WEAK;
                }

                if (end_mask != 0u) {
                    end_tok = p + stop_lane;
                    end_kind = (kinds[end_tok] == TK_SEMI) ? 1u : 2u;
                    break;
                }
                cur_pd = simd_shuffle(pd_after, ushort(31));
            }

            if (ok && has_type_bn && end_kind != 0u && fn_name_tok != UINT32_MAX && fn_rparen != UINT32_MAX &&
                !(end_kind == 2u && saw_section)) {
                uint32_t body_e = UINT32_MAX;
                uint32_t next_p = cur_pos;
                bool fn_ok = true;
                if (end_kind == 1u) {
                    next_p = end_tok + 1u;
                } else {
                    body_e = (ts.d_match && ts.d_match[end_tok] != UINT32_MAX && ts.d_match[end_tok] < chunk_e)
                             ? ts.d_match[end_tok] : end_tok;
                    if (body_e <= end_tok) fn_ok = false;
                    else next_p = body_e + 1u;
                }
                if (fn_ok) {
                    if (lane == 0u) {
                        out_items[n_out++] = PreDeclItem{ cur_pos, end_tok, fn_name_tok, body_e,
                                                          ((uint32_t)PRE_FUNC << 24) | ((uint32_t)end_kind << 16) | (uint32_t)qflags,
                                                          fn_rparen + 1u };
                    }
                    cur_pos = next_p;
                    continue;
                }
            }
        }

        // 6. Non-pre-scannable decl -> advance past it in O(1) via d_match and emit/coalesce PRE_SERIAL span!
        uint32_t span_end = chunk_e;
        if (lane == 0u) {
            if (fk == TK_HASH) {
                uint32_t p = cur_pos + 1u;
                if (p + 2u < chunk_e && kinds[p] == TK_IDENT &&
                    kinds[p + 1u] == TK_IDENT && kinds[p + 2u] == TK_LPAREN) {
                    p += 3u;
                    int pd = 1;
                    while (p < chunk_e && pd > 0) {
                        uint8_t ck = kinds[p];
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        p++;
                    }
                    span_end = p;
                }
            } else {
                uint32_t p = cur_pos;
                int pd = 0;
                while (p < chunk_e) {
                    uint8_t k = kinds[p];
                    if (k == TK_LPAREN) { pd++; p++; continue; }
                    if (k == TK_RPAREN) { if (pd > 0) pd--; p++; continue; }
                    if (pd == 0 && k == TK_LBRACE) {
                        uint32_t rb = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < chunk_e)
                                      ? ts.d_match[p] : UINT32_MAX;
                        if (rb == UINT32_MAX) { span_end = chunk_e; break; }
                        uint32_t pa = rb + 1u;
                        if (pa >= chunk_e) { span_end = chunk_e; break; }
                        uint8_t ka = kinds[pa];
                        if (ka == TK_SEMI) { span_end = pa + 1u; break; }
                        if (ka == TK_STATIC || ka == TK_EXTERN || ka == TK_TYPEDEF || ka == TK_INLINE ||
                            ka == TK_STATIC_ASSERT || ka == TK_VOID || ka == TK_INT_KW || ka == TK_CHAR_KW ||
                            ka == TK_LONG || ka == TK_UNSIGNED || ka == TK_SIGNED || ka == TK_SHORT ||
                            ka == TK_BOOL || ka == TK_DOUBLE || ka == TK_FLOAT_KW || ka == TK_STRUCT ||
                            ka == TK_UNION || ka == TK_ENUM || ka == TK_HASH || ka == TK_ASM) {
                            span_end = pa; break;
                        }
                        p = pa;
                        continue;
                    }
                    if (pd == 0 && k == TK_SEMI) {
                        if (p + 1u < chunk_e && kinds[p + 1u] == TK_LBRACE) { p++; continue; }
                        span_end = p + 1u; break;
                    }
                    p++;
                }
            }
        }
        span_end = simd_broadcast_first(span_end);
        if (span_end <= cur_pos) span_end = chunk_e;
        prescan_emit_serial_span(out_items, max_items, n_out, cur_pos, span_end, lane);
        cur_pos = span_end;
    }
    if (lane == 0u) out_cnt = n_out;
}

inline uint8_t prescan_int_lit_ct(uint64_t uv, uint16_t fl) {
    bool is_u = (fl & TF_UNSIGNED) != 0u;
    bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0u;
    if (is_l) return is_u ? 3u : 2u;
    if (is_u) return (uv > 0xFFFFFFFFull) ? 3u : 1u;
    return (uv > 0x7FFFFFFFull) ? ((uv > 0xFFFFFFFFull) ? 2u : 1u) : 0u;
}

inline bool try_eval_simple_int_expr_dev(
    device const TokenStreamSoA& ts, device const TuEnv& env,
    uint32_t s, uint32_t e, thread int64_t& out_val,
    threadgroup DeclHotCacheTG* hot)
{
    if (s >= e || e - s > 64u) return false;
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    device const char*     src   = ts.d_src;

    uint8_t k0 = kinds[s];
    if (s + 1u == e) {
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)tvals[s]; return true; }
        if (k0 == TK_IDENT) {
            int32_t sid = decl_find_sym(env, src, env.sym_hash, tvals[s], src + ts.d_off[s], ts.d_len[s], hot);
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) { out_val = env.syms[sid].val; return true; }
        }
        return false;
    }
    if (s + 2u == e && (k0 == TK_MINUS || k0 == TK_PLUS || k0 == TK_TILDE)) {
        uint8_t k1 = kinds[s + 1u];
        if (k1 == TK_INT || k1 == TK_CHAR) {
            uint64_t uv = tvals[s + 1u];
            int64_t v = (int64_t)uv;
            uint8_t ct = (k1 == TK_INT) ? prescan_int_lit_ct(uv, ts.d_flags ? ts.d_flags[s + 1u] : 0u) : 0u;
            if (k0 == TK_MINUS) v = (ct < 2u) ? (int64_t)(-(int32_t)v) : -v;
            else if (k0 == TK_TILDE) v = (ct < 2u) ? ((ct == 1u) ? (int64_t)(uint64_t)(~(uint32_t)v) : (int64_t)(~(int32_t)v)) : ~v;
            out_val = v;
            return true;
        }
    }

    int64_t vals[16];
    uint8_t vct[16];
    uint8_t ops[16];
    int vsp = 0, osp = 0;
    bool expect_val = true;

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = kinds[p];
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 16) return false;
                uint64_t uv = tvals[p];
                vals[vsp] = (int64_t)uv;
                vct[vsp]  = (k == TK_INT) ? prescan_int_lit_ct(uv, ts.d_flags ? ts.d_flags[p] : 0u) : 0u;
                vsp++;
                expect_val = false;
            } else if (k == TK_IDENT) {
                int32_t sid = decl_find_sym(env, src, env.sym_hash, tvals[p], src + ts.d_off[p], ts.d_len[p], hot);
                if (sid < 0 || env.syms[sid].kind != SYM_ENUMVAL || vsp >= 16) return false;
                int64_t ev = env.syms[sid].val;
                vals[vsp] = ev;
                vct[vsp]  = (ev < -2147483648ll || ev > 2147483647ll) ? 2u : 0u;
                vsp++;
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 16) return false;
                ops[osp++] = CEO_LPAREN;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 16) return false;
                ops[osp++] = (k == TK_MINUS) ? CEO_UMINUS : ((k == TK_TILDE) ? CEO_UBNOT : ((k == TK_BANG) ? CEO_ULNOT : CEO_UPLUS));
            } else {
                return false;
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ops[osp - 1] != CEO_LPAREN) {
                    if (!ce_apply_top(vals, vct, ops, vsp, osp)) return false;
                }
                if (osp == 0) return false;
                osp--;
            } else {
                uint8_t bo = 0u;
                switch (k) {
                    case TK_STAR:    bo = CEO_MUL;  break;
                    case TK_SLASH:   bo = CEO_DIV;  break;
                    case TK_PERCENT: bo = CEO_MOD;  break;
                    case TK_PLUS:    bo = CEO_ADD;  break;
                    case TK_MINUS:   bo = CEO_SUB;  break;
                    case TK_SHL:     bo = CEO_SHL;  break;
                    case TK_SHR:     bo = CEO_SHR;  break;
                    case TK_AMP:     bo = CEO_BAND; break;
                    case TK_CARET:   bo = CEO_BXOR; break;
                    case TK_PIPE:    bo = CEO_BOR;  break;
                    default: return false;
                }
                uint8_t pr = ce_prec(bo);
                while (osp > 0 && ops[osp - 1] != CEO_LPAREN && ce_prec(ops[osp - 1]) >= pr) {
                    if (!ce_apply_top(vals, vct, ops, vsp, osp)) return false;
                }
                if (osp >= 16) return false;
                ops[osp++] = bo;
                expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if (ops[osp - 1] == CEO_LPAREN) return false;
        if (!ce_apply_top(vals, vct, ops, vsp, osp)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
}

inline bool try_exec_fast_typedef_dev(
    device const TokenStreamSoA& ts, device TuEnv& env,
    uint32_t start_p, uint32_t semi_p, threadgroup DeclHotCacheTG* hot)
{
    constexpr uint64_t H_SEG_GS = decl_fnv1a_cstr("__seg_gs");
    constexpr uint64_t H_SEG_FS = decl_fnv1a_cstr("__seg_fs");
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p < semi_p && kinds[p] == TK_EXTENSION) p++;
    if (p >= semi_p || kinds[p] != TK_TYPEDEF) return false;
    p++;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false, h128 = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (p < semi_p) {
        uint8_t pk = kinds[p];
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_INT128) { h128 = true; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && kinds[p + 1u] == TK_IDENT) {
            uint8_t k2 = (p + 2u < semi_p) ? kinds[p + 2u] : TK_EOF;
            if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && ctid == UINT32_MAX) {
                uint64_t th = tvals[p + 1u];
                uint32_t to = ts.d_off[p + 1u];
                uint32_t tl = ts.d_len[p + 1u];
                uint32_t ttid = 0u;
                if (!decl_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, ttid, hot)) {
                    TypeRec tr = {};
                    tr.kind = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                    tr.is_complete = (pk == TK_ENUM) ? 1u : 0u;
                    tr.align = (pk == TK_ENUM) ? 4u : 1u;
                    tr.size  = (pk == TK_ENUM) ? 4u : 0u;
                    ttid = tu_alloc_type(env, tr);
                    SymRec sr = {};
                    sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                    sr.type_id = ttid; sr.kind = SYM_TAG; sr.is_defined = (pk == TK_ENUM) ? 1u : 0u;
                    decl_add_sym(env, env.tag_hash, sr, hot);
                }
                ctid = ttid;
                p += 2u;
                continue;
            }
            return false;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = tvals[p];
            if (ih == H_SEG_GS || ih == H_SEG_FS) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) {
                uint32_t td_tid = 0u;
                if (decl_lookup_typedef_tid(env, ts.d_src, ih, ts.d_src + ts.d_off[p], ts.d_len[p], td_tid, hot)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR) break;
        return false;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) return false;
    uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                    hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                    hd ? (lc > 0 ? TID_F80 : TID_F64) :
                    h128 ? (hu ? TID_U128 : TID_I128) :
                    hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                    hs ? (hu ? TID_U16 : TID_I16) :
                    (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                    hu ? TID_U32 : TID_I32;
    while (p < semi_p && kinds[p] == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (kinds[p] == TK_CONST || kinds[p] == TK_VOLATILE || kinds[p] == TK_RESTRICT)) p++;
    }
    if (p + 1u != semi_p || kinds[p] != TK_IDENT) return false;
    uint32_t name_tok = p;
    uint64_t nh = tvals[name_tok];
    uint32_t no = ts.d_off[name_tok];
    uint32_t nl = ts.d_len[name_tok];
    int32_t ex = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
    if (ex < 0) {
        SymRec sr = {};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1u;
        decl_add_sym(env, env.sym_hash, sr, hot);
    } else {
        env.syms[ex].type_id = btid;
        decl_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, btid, hot);
    }
    return true;
}

inline bool skip_benign_extern_attrs(
    device const uint8_t* kinds, device const uint64_t* tvals,
    thread uint32_t& pos, uint32_t semi_p)
{
    constexpr uint64_t H_WEAK     = decl_fnv1a_cstr("weak");
    constexpr uint64_t H_PWEAK    = decl_fnv1a_cstr("__weak__");
    constexpr uint64_t H_ALIAS    = decl_fnv1a_cstr("alias");
    constexpr uint64_t H_PALIAS   = decl_fnv1a_cstr("__alias__");
    constexpr uint64_t H_MODE     = decl_fnv1a_cstr("mode");
    constexpr uint64_t H_PMODE    = decl_fnv1a_cstr("__mode__");
    constexpr uint64_t H_CLEANUP  = decl_fnv1a_cstr("cleanup");
    constexpr uint64_t H_PCLEANUP = decl_fnv1a_cstr("__cleanup__");
    while (pos < semi_p) {
        uint8_t ak = kinds[pos];
        if (ak == TK_EXTENSION || ak == TK_THREAD || ak == TK_NORETURN) { pos++; continue; }
        if (ak == TK_ATTRIBUTE) {
            pos++;
            if (pos >= semi_p || kinds[pos] != TK_LPAREN) continue;
            uint32_t as = pos, ae = pos + 1u;
            int pd = 1;
            while (ae < semi_p && pd > 0) {
                uint8_t ck = kinds[ae];
                if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
                ae++;
            }
            if (pd != 0) return false;
            for (uint32_t i = as; i < ae; i++) {
                if (kinds[i] == TK_IDENT) {
                    uint64_t h = tvals[i];
                    if (h == H_WEAK || h == H_PWEAK || h == H_ALIAS || h == H_PALIAS ||
                        h == H_MODE || h == H_PMODE || h == H_CLEANUP || h == H_PCLEANUP) return false;
                }
            }
            pos = ae;
            continue;
        }
        break;
    }
    return true;
}

inline bool try_exec_fast_extern_var_dev(
    device const TokenStreamSoA& ts, device TuEnv& env,
    uint32_t start_p, uint32_t semi_p, threadgroup DeclHotCacheTG* hot)
{
    constexpr uint64_t H_SEG_GS = decl_fnv1a_cstr("__seg_gs");
    constexpr uint64_t H_SEG_FS = decl_fnv1a_cstr("__seg_fs");
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p >= semi_p || kinds[p] != TK_EXTERN) return false;
    p++;

    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (p < semi_p) {
        uint8_t pk = kinds[p];
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION || pk == TK_THREAD) { p++; continue; }
        if (pk == TK_ATTRIBUTE) { if (!skip_benign_extern_attrs(kinds, tvals, p, semi_p)) return false; continue; }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && kinds[p + 1u] == TK_IDENT && ctid == UINT32_MAX) {
            uint64_t th = tvals[p + 1u];
            uint32_t to = ts.d_off[p + 1u];
            uint32_t tl = ts.d_len[p + 1u];
            uint32_t ttid = 0u;
            if (!decl_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, ttid, hot)) {
                TypeRec tr = {};
                tr.kind = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                tr.is_complete = (pk == TK_ENUM) ? 1u : 0u;
                tr.align = (pk == TK_ENUM) ? 4u : 1u;
                tr.size  = (pk == TK_ENUM) ? 4u : 0u;
                ttid = tu_alloc_type(env, tr);
                SymRec sr = {};
                sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                sr.type_id = ttid; sr.kind = SYM_TAG; sr.is_defined = (pk == TK_ENUM) ? 1u : 0u;
                decl_add_sym(env, env.tag_hash, sr, hot);
            }
            ctid = ttid;
            p += 2u;
            continue;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = tvals[p];
            if (ih == H_SEG_GS || ih == H_SEG_FS) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                uint32_t td_tid = 0u;
                if (decl_lookup_typedef_tid(env, ts.d_src, ih, ts.d_src + ts.d_off[p], ts.d_len[p], td_tid, hot)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR) break;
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
    while (p < semi_p && kinds[p] == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (kinds[p] == TK_CONST || kinds[p] == TK_VOLATILE || kinds[p] == TK_RESTRICT)) p++;
    }
    if (!skip_benign_extern_attrs(kinds, tvals, p, semi_p)) return false;
    if (p >= semi_p || kinds[p] != TK_IDENT) return false;
    uint32_t name_tok = p++;
    uint32_t dims[2];
    uint8_t  dim_c[2];
    uint32_t ndims = 0u;
    while (p < semi_p && kinds[p] == TK_LBRACK) {
        if (ndims >= 2u) return false;
        uint32_t lb = p + 1u, rb = lb;
        int brd = 1;
        while (rb < semi_p && brd > 0) {
            uint8_t bk = kinds[rb];
            if (bk == TK_LBRACK) brd++; else if (bk == TK_RBRACK) brd--;
            if (brd > 0) rb++;
        }
        if (brd != 0) return false;
        if (rb == lb) {
            dims[ndims] = 0u; dim_c[ndims] = 0u;
        } else {
            int64_t av = 0;
            if (!try_eval_simple_int_expr_dev(ts, env, lb, rb, av, hot) || av < 0 || av > 10000000ll) return false;
            dims[ndims] = (uint32_t)av; dim_c[ndims] = 1u;
        }
        ndims++;
        p = rb + 1u;
    }
    if (!skip_benign_extern_attrs(kinds, tvals, p, semi_p)) return false;
    if (p != semi_p || env.types[btid].kind == TY_FUNC) return false;
    if (ndims > 0u && (!env.types[btid].is_complete || env.types[btid].size == 0u)) return false;
    for (int d = (int)ndims - 1; d >= 0; d--) {
        btid = tu_make_array(env, btid, dims[d], dim_c[d] != 0u);
    }
    uint64_t nh = tvals[name_tok];
    uint32_t no = ts.d_off[name_tok];
    uint32_t nl = ts.d_len[name_tok];
    int32_t sid = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
    if (sid < 0) {
        SymRec sr = {};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_VAR; sr.linkage = LINK_EXTERN;
        decl_add_sym(env, env.sym_hash, sr, hot);
    } else if (env.types[btid].is_complete) {
        env.syms[sid].type_id = btid;
        decl_hot_update_sym(env, nh, nl, sid, SYM_VAR, btid, hot);
    }
    return true;
}

inline void exec_fast_enum_dev(
    device const TokenStreamSoA& ts, device TuEnv& env,
    uint32_t lb, uint32_t rb, uint32_t tag_tok, bool is_expr,
    device DeclScratch* dscr, threadgroup DeclHotCacheTG* hot)
{
    device const uint8_t*  kinds = ts.d_kind;
    device const uint64_t* tvals = ts.d_val;
    uint32_t enum_tid = TID_I32;
    if (tag_tok != UINT32_MAX) {
        uint64_t th = tvals[tag_tok];
        uint32_t to = ts.d_off[tag_tok];
        uint32_t tl = ts.d_len[tag_tok];
        if (!decl_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, enum_tid, hot)) {
            TypeRec tr = {};
            tr.kind = TY_ENUM; tr.is_complete = 1u; tr.size = 4u; tr.align = 4u;
            enum_tid = tu_alloc_type(env, tr);
            SymRec sr = {};
            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
            sr.type_id = enum_tid; sr.kind = SYM_TAG; sr.is_defined = 1u;
            decl_add_sym(env, env.tag_hash, sr, hot);
        }
    }
    int64_t next_val = 0;
    bool has_neg = false;
    int64_t min_val = 0;
    uint64_t max_pos = 0ull;
    uint32_t p = lb + 1u;
    while (p < rb) {
        if (kinds[p] != TK_IDENT) { p++; continue; }
        uint64_t h = tvals[p];
        uint32_t o = ts.d_off[p];
        uint32_t l = ts.d_len[p];
        p++;
        if (p < rb && kinds[p] == TK_ASSIGN) {
            p++;
            if (!is_expr) {
                uint8_t vk = (p < rb) ? kinds[p] : TK_EOF;
                if (vk == TK_INT || vk == TK_CHAR) { next_val = (int64_t)tvals[p]; p++; }
                else if (vk == TK_MINUS && p + 1u < rb) { next_val = -(int64_t)tvals[p + 1u]; p += 2u; }
                else if (vk == TK_PLUS && p + 1u < rb) { next_val = (int64_t)tvals[p + 1u]; p += 2u; }
            } else {
                uint32_t es = p, ee = p;
                int pd = 0;
                while (ee < rb) {
                    uint8_t ek = kinds[ee];
                    if (ek == TK_LPAREN) pd++;
                    else if (ek == TK_RPAREN) { if (pd > 0) pd--; }
                    else if (ek == TK_COMMA && pd == 0) break;
                    ee++;
                }
                int64_t v = 0;
                if (try_eval_simple_int_expr_dev(ts, env, es, ee, v, hot)) {
                    next_val = v;
                } else {
                    TokCursor ec = make_cursor(&ts, es, ee, dscr, hot);
                    next_val = eval_const_expr_iter(ec, env, nullptr, true);
                }
                p = ee;
            }
        }
        if (next_val < 0) { has_neg = true; if (next_val < min_val) min_val = next_val; }
        else if ((uint64_t)next_val > max_pos) max_pos = (uint64_t)next_val;
        int32_t ex = tu_find_sym_ro(env, ts.d_src, env.sym_hash, h, ts.d_src + o, l);
        if (ex < 0) {
            SymRec es = {};
            es.name_hash = h; es.name_off = o; es.name_len = l;
            es.type_id = TID_I32; es.kind = SYM_ENUMVAL; es.val = next_val; es.is_defined = 1u;
            decl_add_sym_no_pollute(env, env.sym_hash, es, hot);
        } else {
            env.syms[ex].kind = SYM_ENUMVAL;
            env.syms[ex].val  = next_val;
            decl_hot_invalidate_sym(h, hot);
        }
        next_val++;
        if (p < rb && kinds[p] == TK_COMMA) p++;
    }
    if (enum_tid >= TID_FIRST_CUSTOM) {
        bool need_64 = (max_pos > 0xFFFFFFFFull) || (min_val < -2147483648ll);
        if (need_64) { env.types[enum_tid].size = 8u; env.types[enum_tid].align = 8u; }
        if (!has_neg && max_pos > 0x7FFFFFFFull) env.types[enum_tid].is_unsigned = 1u;
    }
}

inline bool try_exec_addressable_dev(
    device const TokenStreamSoA& ts, device TuEnv& env,
    uint32_t name_tok, uint32_t target_tok, uint32_t sec_str_tok,
    thread uint8_t& cached_vsec, threadgroup DeclHotCacheTG* hot)
{
    uint64_t th = ts.d_val[target_tok];
    uint32_t to = ts.d_off[target_tok];
    uint32_t tl = ts.d_len[target_tok];
    int32_t tsid = decl_find_sym(env, ts.d_src, env.sym_hash, th, ts.d_src + to, tl, hot);
    if (tsid < 0 || (env.syms[tsid].kind != SYM_FUNC && env.syms[tsid].kind != SYM_VAR)) return false;

    uint64_t nh = ts.d_val[name_tok];
    uint32_t no = ts.d_off[name_tok];
    uint32_t nl = ts.d_len[name_tok];
    if (decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot) >= 0) return false;

    if (cached_vsec < SEC_FIRST_CUSTOM) {
        uint32_t so = ts.d_off[sec_str_tok], sl = ts.d_len[sec_str_tok];
        if (sl < 2u) return false;
        cached_vsec = tu_get_or_add_custom_sec(env, ts.d_src, so + 1u, sl - 2u, false, false, false, 8u);
        if (cached_vsec < SEC_FIRST_CUSTOM) return false;
    }

    uint32_t doff = tu_alloc_data(env, 8u, 8u);
    if (doff == UINT32_MAX || env.num_data_relocs >= env.max_data_relocs) return false;
    if (doff + 8u <= env.data_cap) {
        for (uint32_t b = 0u; b < 8u; b++) env.data[doff + b] = 0u;
    }
    env.data_relocs[env.num_data_relocs++] = RelocRec{doff, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, cached_vsec, 0u};
    env.syms[tsid].is_referenced |= 1u;

    SymRec sr = {};
    sr.name_hash  = nh; sr.name_off = no; sr.name_len = nl;
    sr.type_id    = TID_VOIDPTR; sr.kind = SYM_VAR;
    sr.linkage    = LINK_STATIC; sr.section = cached_vsec;
    sr.val        = (int64_t)doff; sr.is_defined = 1u;
    int32_t sid = decl_add_sym(env, env.sym_hash, sr, hot);
    if (sid < 0) return false;
    tu_upsert_cdata_item(env, (uint32_t)sid, doff, 8u, 8u, cached_vsec, true);
    return true;
}

inline void exec_top_asm_fast_dev(
    device const TokenStreamSoA& ts, device TuEnv& env,
    uint32_t first_str, uint32_t after_last_str, threadgroup DeclHotCacheTG* hot)
{
    if (!env.asm_text || first_str >= after_last_str) return;
    bool at_cap = (env.num_top_asms >= 64u);
    if (at_cap) {
        bool maybe_special = false;
        uint32_t lim_t = (first_str + 2u < after_last_str) ? (first_str + 2u) : after_last_str;
        for (uint32_t t = first_str; t < lim_t && !maybe_special; t++) {
            device const char* s = ts.d_src + ts.d_off[t];
            uint32_t l = ts.d_len[t];
            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
            uint32_t check_e = (e < 48u) ? e : 48u;
            for (uint32_t i = 1u; i + 8u <= check_e; i++) {
                if (s[i] == '.' && (dev_streq_cstr(s + i, 9u, ".initcall") ||
                                    (i + 14u <= check_e && dev_streq_cstr(s + i, 14u, ".export_symbol")))) {
                    maybe_special = true; break;
                }
            }
        }
        if (!maybe_special) return;
    }

    uint32_t aoff = env.asm_text_used;
    uint32_t cap  = env.asm_text_cap;
    if (aoff + 4u >= cap) return;
    uint32_t w = 0u;
    for (uint32_t t = first_str; t < after_last_str; t++) {
        device const char* s = ts.d_src + ts.d_off[t];
        uint32_t l = ts.d_len[t];
        uint32_t i = (ts.d_flags[t] & TF_WIDE) ? 2u : 1u;
        uint32_t e = (l > 0u) ? (l - 1u) : 0u;
        while (i < e) {
            int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (int)(uchar)s[i++];
            if (aoff + w + 2u >= cap) return;
            env.asm_text[aoff + w++] = (char)ch;
        }
    }
    if (w == 0u) return;
    env.asm_text[aoff + w++] = '\n';
    env.asm_text[aoff + w]   = '\0';

    device const char* buf = env.asm_text + aoff;
    uint32_t p0 = 0u;
    while (p0 < w && (buf[p0] == ' ' || buf[p0] == '\t' || buf[p0] == '\n' || buf[p0] == '\r' || buf[p0] == ';')) p0++;
    if (p0 + 8u <= w && dev_streq_cstr(buf + p0, 8u, ".section")) {
        if (try_emit_export_symbol_dev(env, ts.d_src, buf, w, hot)) return;
        if (try_emit_initcall_dev(env, ts.d_src, buf, w, hot)) return;
    }
    if (!at_cap) {
        env.asm_text_used = aoff + w + 1u;
        uint32_t ti = env.num_top_asms++;
        env.top_asm_offs[ti] = aoff;
        env.top_asm_lens[ti] = w;
        env.has_real_asm = 1u;
    }
}

GPUCC_NOINLINE void run_tu_decl_pass_dev(
    device const TokenStreamSoA& ts,
    device TuDesc& td,
    device TuEnv& env,
    device FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    thread uint32_t& out_num_jobs,
    device DeclScratch* dscr,
    device DeferredFuncDecl*   d_def_funcs      = nullptr,
    device uint32_t*           d_def_func_cnt   = nullptr,
    uint32_t                   max_def_funcs    = 0u,
    device DeferredStructDef*  d_def_structs    = nullptr,
    device uint32_t*           d_def_struct_cnt = nullptr,
    uint32_t                   max_def_structs  = 0u,
    device DeferredGlobalInit* d_def_inits      = nullptr,
    device uint32_t*           d_def_init_cnt   = nullptr,
    uint32_t                   max_def_inits    = 0u,
    threadgroup DeclHotCacheTG* hot             = nullptr,
    device const PreDeclItem*  pre_items        = nullptr,
    device const uint32_t*     pre_cnts         = nullptr)
{
    if (env.num_types < TID_FIRST_CUSTOM) tu_init_builtin_types(env);
    if (dscr) dscr->param_sp = 0u;
    bool use_pre = (pre_items != nullptr && pre_cnts != nullptr);
    TokCursor cur = make_cursor(&ts, td.tok_start, use_pre ? td.tok_start : (td.tok_start + td.tok_count), dscr, hot);
    uint32_t n_jobs = out_num_jobs;
    uint32_t retry_pos = UINT32_MAX;
    int retry_cnt = 0;
    uint32_t def_chunk_base = 0u;
    uint32_t def_chunk_rem  = 0u;
    uint32_t dstr_chunk_base = 0u;
    uint32_t dstr_chunk_rem  = 0u;
    uint32_t pre_chunk = 0u;
    uint32_t pre_idx   = 0u;
    uint32_t pre_cn    = use_pre ? pre_cnts[0] : 0u;
    uint8_t  cached_addr_vsec = 0u;

    while (true) {
        if (use_pre && cur.pos >= cur.end) {
            bool got_serial = false;
            while (pre_chunk < GIANT_W && !got_serial) {
                while (pre_idx < pre_cn) {
                    PreDeclItem it = pre_items[pre_chunk * MAX_PRE_PER_CHUNK + pre_idx];
                    pre_idx++;
                    uint8_t pk = (uint8_t)(it.meta >> 24);

                    if (pk == PRE_FUNC && d_def_funcs && d_def_func_cnt) {
                        uint8_t  end_kind = (uint8_t)((it.meta >> 16) & 0xFFu);
                        uint16_t dflags   = (uint16_t)(it.meta & 0xFFFFu);
                        uint32_t fn_ntok  = it.aux0;
                        uint32_t end_rp1  = it.extra;
                        uint64_t nh = ts.d_val[fn_ntok];
                        uint32_t no = ts.d_off[fn_ntok];
                        uint32_t nl = ts.d_len[fn_ntok];
                        // Probe env.sym_hash directly so one-time function names never evict hot typedefs from s_hot!
                        int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                        bool handled = false;
                        if (end_kind == 1u) {
                            if (sid >= 0) {
                                if (env.syms[sid].kind == SYM_FUNC && (dflags & SF_WEAK)) env.syms[sid].is_weak = 1u;
                                handled = true;
                            } else {
                                uint32_t didx = alloc_def_func_slot(d_def_func_cnt, max_def_funcs, def_chunk_base, def_chunk_rem);
                                if (didx != UINT32_MAX) {
                                    SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                    sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
                                    sr.linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_EXTERN;
                                    sr.section = SEC_UNDEF; sr.is_defined = 0u;
                                    sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
                                    sr.val = (int64_t)(didx + 1u);
                                    sid = decl_add_sym_no_pollute(env, env.sym_hash, sr, hot);
                                    if (sid >= 0) {
                                        DeferredFuncDecl df = {};
                                        df.tu_id       = td.tu_id;
                                        df.start_pos   = it.start_pos;
                                        df.end_pos     = end_rp1;
                                        df.body_e      = UINT32_MAX;
                                        df.sym_id      = (uint32_t)sid;
                                        df.job_slot    = UINT32_MAX;
                                        df.is_def      = 0u;
                                        df.skip        = 0u;
                                        df.quick_flags = dflags;
                                        d_def_funcs[didx] = df;
                                        handled = true;
                                    } else {
                                        d_def_funcs[didx].skip = 1u;
                                    }
                                }
                            }
                            if (!handled) {
                                cur.pos = it.start_pos; cur.end = it.end_pos + 1u;
                                got_serial = true; break;
                            }
                        } else {
                            uint32_t body_s = it.end_pos;
                            uint32_t body_e = it.aux1;
                            if (body_e > body_s && n_jobs < max_jobs_per_tu &&
                                (sid < 0 || env.syms[sid].kind == SYM_FUNC)) {
                                uint32_t didx = alloc_def_func_slot(d_def_func_cnt, max_def_funcs, def_chunk_base, def_chunk_rem);
                                if (didx != UINT32_MAX) {
                                    bool is_gnu_ext_inl = ((dflags & SF_EXTERN) != 0u) && ((dflags & SF_INLINE) != 0u);
                                    uint8_t link = ((dflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                                    if (sid < 0) {
                                        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                        sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
                                        sr.linkage = link; sr.section = SEC_TEXT; sr.is_defined = 1u;
                                        sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
                                        sr.val = (int64_t)(didx + 1u);
                                        sid = decl_add_sym_no_pollute(env, env.sym_hash, sr, hot);
                                    } else {
                                        if (env.syms[sid].type_id == UINT32_MAX && env.syms[sid].val > 0) {
                                            uint32_t old_didx = (uint32_t)(env.syms[sid].val - 1);
                                            if (old_didx < max_def_funcs) d_def_funcs[old_didx].skip = 1u;
                                        }
                                        env.syms[sid].type_id    = UINT32_MAX;
                                        env.syms[sid].linkage    = link;
                                        env.syms[sid].section    = SEC_TEXT;
                                        env.syms[sid].is_defined = 1u;
                                        env.syms[sid].val        = (int64_t)(didx + 1u);
                                        if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
                                        decl_hot_invalidate_sym(nh, hot);
                                    }
                                    if (sid >= 0) {
                                        uint32_t jslot = n_jobs++;
                                        FuncJob fj = {};
                                        fj.tu_id      = td.tu_id;
                                        fj.sym_id     = (uint32_t)sid;
                                        fj.type_id    = UINT32_MAX;
                                        fj.body_start = body_s;
                                        fj.body_end   = body_e;
                                        fj.tok_len    = body_e - body_s + 1u;
                                        bool is_si = ((dflags & SF_INLINE) != 0u) && (((dflags & SF_STATIC) != 0u) || ((dflags & SF_EXTERN) != 0u)) &&
                                                     ((dflags & SF_USED) == 0u);
                                        fj.func_flags = (is_si ? 1u : 0u) | ((dflags & SF_USED) ? 32u : 0u);
                                        my_jobs[jslot] = fj;

                                        DeferredFuncDecl df = {};
                                        df.tu_id       = td.tu_id;
                                        df.start_pos   = it.start_pos;
                                        df.end_pos     = end_rp1;
                                        df.body_e      = body_e;
                                        df.sym_id      = (uint32_t)sid;
                                        df.job_slot    = jslot;
                                        df.is_def      = 1u;
                                        df.skip        = 0u;
                                        df.quick_flags = dflags;
                                        d_def_funcs[didx] = df;
                                        handled = true;
                                    } else {
                                        d_def_funcs[didx].skip = 1u;
                                    }
                                }
                            }
                            if (!handled) {
                                cur.pos = it.start_pos; cur.end = body_e + 1u;
                                got_serial = true; break;
                            }
                        }
                        continue;
                    }

                    if (pk == PRE_FWD_TAG) {
                        uint8_t fk = (uint8_t)it.start_pos;
                        uint32_t tt = it.aux0;
                        uint64_t h = ts.d_val[tt];
                        uint32_t o = ts.d_off[tt];
                        uint32_t l = ts.d_len[tt];
                        uint32_t tid = 0u;
                        if (!decl_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid, hot)) {
                            TypeRec tr = {};
                            tr.kind = (fk == TK_ENUM) ? TY_ENUM : ((fk == TK_UNION) ? TY_UNION : TY_STRUCT);
                            tr.is_complete = (fk == TK_ENUM) ? 1u : 0u;
                            tr.align = (fk == TK_ENUM) ? 4u : 1u;
                            tr.size  = (fk == TK_ENUM) ? 4u : 0u;
                            tid = tu_alloc_type(env, tr);
                            SymRec sr = {};
                            sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = (fk == TK_ENUM) ? 1u : 0u;
                            decl_add_sym(env, env.tag_hash, sr, hot);
                        }
                        continue;
                    }

                    if (pk == PRE_STRUCT) {
                        uint32_t sub  = (it.meta >> 16) & 0xFFu;
                        bool is_u     = (sub & 1u) != 0u;
                        bool has_tag  = (sub & 2u) != 0u;
                        bool is_td    = (sub & 4u) != 0u;
                        bool has_attr = (sub & 8u) != 0u;
                        uint16_t sf = 0u, sa = 0u;
                        bool attr_ok = true;
                        if (has_attr) {
                            uint32_t attr_lim = is_td ? it.aux1 : it.extra;
                            TokCursor ac = make_cursor(&ts, it.aux0 + 1u, attr_lim, dscr, hot);
                            skip_gnu_attrs(ac, env, sf, sa);
                            if (ac.incomplete_tid != UINT32_MAX) attr_ok = false;
                        }
                        bool did_def = false;
                        if (attr_ok && d_def_structs && d_def_struct_cnt) {
                            uint32_t tid = 0u;
                            if (has_tag) {
                                uint32_t tt = is_td ? it.extra : it.aux1;
                                uint64_t th = ts.d_val[tt];
                                uint32_t to = ts.d_off[tt];
                                uint32_t tl = ts.d_len[tt];
                                if (!decl_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, tid, hot)) {
                                    TypeRec tr = {};
                                    tr.kind = is_u ? TY_UNION : TY_STRUCT;
                                    tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
                                    tid = tu_alloc_type(env, tr);
                                    SymRec sr = {};
                                    sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                                    sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0u;
                                    decl_add_sym(env, env.tag_hash, sr, hot);
                                }
                            } else {
                                TypeRec tr = {};
                                tr.kind = is_u ? TY_UNION : TY_STRUCT;
                                tr.is_complete = 0u; tr.align = 1u; tr.size = 0u;
                                tid = tu_alloc_type(env, tr);
                            }
                            if (!env.types[tid].is_complete && env.types[tid].base == 0u) {
                                uint32_t di = alloc_def_struct_slot(d_def_struct_cnt, max_def_structs, dstr_chunk_base, dstr_chunk_rem);
                                if (di != UINT32_MAX) {
                                    d_def_structs[di] = DeferredStructDef{
                                        td.tu_id, tid, it.end_pos, it.aux0, sf, sa,
                                        is_u ? (uint8_t)1u : (uint8_t)0u, 0u, 0u, env.pack_align
                                    };
                                    env.types[tid].base = di + 1u;
                                    did_def = true;
                                }
                            }
                            if (did_def && is_td) {
                                uint32_t np = it.aux1;
                                uint64_t nh = ts.d_val[np];
                                uint32_t no = ts.d_off[np];
                                uint32_t nl = ts.d_len[np];
                                int32_t ex = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
                                if (ex < 0) {
                                    SymRec sr = {};
                                    sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                    sr.type_id = tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1u;
                                    decl_add_sym(env, env.sym_hash, sr, hot);
                                } else {
                                    env.syms[ex].type_id = tid;
                                    decl_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, tid, hot);
                                }
                            }
                        }
                        if (!did_def) {
                            cur.pos = it.start_pos; cur.end = is_td ? (it.aux1 + 2u) : it.extra;
                            got_serial = true; break;
                        }
                        continue;
                    }

                    if (pk == PRE_ENUM) {
                        bool is_expr = ((it.meta >> 16) & 0xFFu) != 0u;
                        exec_fast_enum_dev(ts, env, it.start_pos, it.end_pos, it.aux0, is_expr, dscr, hot);
                        continue;
                    }

                    if (pk == PRE_TYPEDEF) {
                        if (!try_exec_fast_typedef_dev(ts, env, it.start_pos, it.end_pos, hot)) {
                            cur.pos = it.start_pos; cur.end = it.end_pos + 1u;
                            got_serial = true; break;
                        }
                        continue;
                    }

                    if (pk == PRE_EXTERN_VAR) {
                        if (!try_exec_fast_extern_var_dev(ts, env, it.start_pos, it.end_pos, hot)) {
                            cur.pos = it.start_pos; cur.end = it.end_pos + 1u;
                            got_serial = true; break;
                        }
                        continue;
                    }

                    if (pk == PRE_ADDRESSABLE) {
                        if (!try_exec_addressable_dev(ts, env, it.start_pos, it.end_pos, it.aux0, cached_addr_vsec, hot)) {
                            cur.pos = it.aux1; cur.end = it.extra;
                            got_serial = true; break;
                        }
                        continue;
                    }

                    if (pk == PRE_TOP_ASM) {
                        exec_top_asm_fast_dev(ts, env, it.aux0, it.aux1, hot);
                        continue;
                    }

                    if (pk == PRE_EXTERN_TYPEOF) {
                        uint32_t idt = it.aux0;
                        int32_t sid = decl_find_sym(env, ts.d_src, env.sym_hash,
                                                    ts.d_val[idt], ts.d_src + ts.d_off[idt], ts.d_len[idt], hot);
                        if (sid < 0) {
                            cur.pos = it.start_pos; cur.end = it.end_pos;
                            got_serial = true; break;
                        }
                        continue;
                    }

                    // PRE_SERIAL (or unhandled): run serial declaration loop on exact span [start_pos, end_pos)
                    cur.pos = it.start_pos;
                    cur.end = it.end_pos;
                    got_serial = true;
                    break;
                }
                if (!got_serial) {
                    pre_chunk++;
                    pre_idx = 0u;
                    pre_cn  = (pre_chunk < GIANT_W) ? pre_cnts[pre_chunk] : 0u;
                }
            }
            if (!got_serial) break;
        }
        if (cur.pos >= cur.end || cur.kind() == TK_EOF) {
            if (use_pre) { cur.pos = cur.end; continue; }
            break;
        }

        if (cur.match(TK_SEMI)) continue;
        if (cur.kind() == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); continue;
        }
        if (cur.kind() == TK_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                uint32_t save_p = cur.pos;
                cur.pos++;
                if (cur.kind() == TK_STR && env.asm_text) {
                    uint32_t a_s = cur.pos;
                    while (cur.pos < cur.end && cur.kind() == TK_STR) cur.pos++;
                    exec_top_asm_fast_dev(ts, env, a_s, cur.pos, hot);
                }
                cur.pos = save_p;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            }
            cur.match(TK_SEMI);
            continue;
        }
        if (try_parse_pragma_pack(cur, env)) continue;

        uint32_t start_pos = cur.pos;
        if (start_pos != retry_pos) { retry_pos = start_pos; retry_cnt = 0; }

        // Fast Phase 3A deferrals (skip bodies in O(1) via d_match!)
        uint8_t k0 = cur.kind();
        if (d_def_structs && (k0 == TK_TYPEDEF || k0 == TK_STRUCT || k0 == TK_UNION) &&
            try_defer_struct_decl(cur, ts, td.tu_id, env, d_def_structs, d_def_struct_cnt, max_def_structs, dstr_chunk_base, dstr_chunk_rem)) {
            continue;
        }
        if (d_def_funcs && k0 != TK_TYPEDEF && k0 != TK_ENUM && k0 != TK_HASH && k0 != TK_ASM && k0 != TK_STATIC_ASSERT &&
            try_defer_func_decl(cur, ts, td.tu_id, env, my_jobs, max_jobs_per_tu, n_jobs,
                                d_def_funcs, d_def_func_cnt, max_def_funcs, def_chunk_base, def_chunk_rem)) {
            continue;
        }

        cur.incomplete_tid = UINT32_MAX;
        uint16_t flags = 0u, align_ov = 0u;
        DeclAttrInfo base_attr = {};
        uint32_t base_tid = decl_parse_type_spec_iter(cur, env, flags, align_ov, nullptr, &base_attr,
                                                      d_def_structs, d_def_struct_cnt, max_def_structs, td.tu_id);
        if (cur.incomplete_tid != UINT32_MAX && d_def_structs && retry_cnt < 8) {
            ensure_type_complete_toplevel(ts, env, cur.incomplete_tid, d_def_structs, d_def_struct_cnt, max_def_structs, dscr, hot);
            cur.pos = start_pos; cur.incomplete_tid = UINT32_MAX; retry_cnt++;
            continue;
        }
        if (cur.match(TK_SEMI)) continue;

        bool first_decl = true;
        bool broke_for_func = false;
        bool need_retry = false;
        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
            uint32_t d_start_pos = cur.pos;
            uint32_t name_tok = UINT32_MAX;
            DeclAttrInfo dattr = base_attr;
            uint16_t dflags = flags;
            uint16_t dalign = align_ov;
            uint32_t decl_tid = decl_parse_declarator_iter(cur, env, base_tid, name_tok, false, nullptr, &dflags, &dalign, &dattr);
            if (cur.incomplete_tid != UINT32_MAX && d_def_structs && retry_cnt < 8) {
                ensure_type_complete_toplevel(ts, env, cur.incomplete_tid, d_def_structs, d_def_struct_cnt, max_def_structs, dscr, hot);
                cur.pos = start_pos; cur.incomplete_tid = UINT32_MAX; retry_cnt++;
                need_retry = true;
                break;
            }
            skip_gnu_attrs(cur, env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);

            if (name_tok != UINT32_MAX) {
                uint64_t nh = ts.d_val[name_tok];
                uint32_t no = ts.d_off[name_tok];
                uint32_t nl = ts.d_len[name_tok];

                if (dflags & SF_TYPEDEF) {
                    if (dalign > 0u && decl_tid < env.max_types && dalign > env.types[decl_tid].align) {
                        TypeRec tr = env.types[decl_tid];
                        tr.align = dalign;
                        tr.size = (tr.size + dalign - 1u) & ~(dalign - 1u);
                        tr.ptr_tid = UINT32_MAX;
                        decl_tid = tu_alloc_type(env, tr);
                    }
                    int32_t ex = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
                    if (ex < 0) {
                        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                        sr.type_id = decl_tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1u;
                        decl_add_sym(env, env.sym_hash, sr, hot);
                    } else {
                        env.syms[ex].type_id = decl_tid;
                        decl_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, decl_tid, hot);
                    }
                } else if (first_decl && env.types[decl_tid].kind == TY_FUNC && cur.kind() == TK_LBRACE) {
                    bool is_gnu_ext_inl = ((dflags & SF_EXTERN) != 0u) && ((dflags & SF_INLINE) != 0u);
                    uint8_t link = ((dflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                    uint8_t fsec = (dattr.sec_len > 0u)
                        ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, true, false, false, dalign ? dalign : 16u)
                        : SEC_TEXT;
                    int32_t sid = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
                    if (sid < 0) {
                        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                        sr.type_id = decl_tid; sr.kind = SYM_FUNC; sr.linkage = link;
                        sr.section = fsec; sr.is_defined = 1u;
                        sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
                        sr.asm_name_off = dattr.asm_off; sr.asm_name_len = dattr.asm_len;
                        sid = decl_add_sym(env, env.sym_hash, sr, hot);
                    } else {
                        if (d_def_funcs && env.syms[sid].kind == SYM_FUNC && env.syms[sid].type_id == UINT32_MAX && env.syms[sid].val > 0) {
                            uint32_t old_didx = (uint32_t)(env.syms[sid].val - 1);
                            if (old_didx < max_def_funcs) d_def_funcs[old_didx].skip = 1u;
                        }
                        env.syms[sid].type_id = decl_tid;
                        env.syms[sid].linkage = link;
                        env.syms[sid].section = fsec;
                        env.syms[sid].is_defined = 1u;
                        env.syms[sid].val = 0;
                        if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
                        if (dattr.asm_len > 0u) { env.syms[sid].asm_name_off = dattr.asm_off; env.syms[sid].asm_name_len = dattr.asm_len; }
                        decl_hot_update_sym(env, nh, nl, sid, SYM_FUNC, decl_tid, hot);
                    }
                    uint32_t body_s = cur.pos;
                    uint32_t body_e = (ts.d_match[body_s] != UINT32_MAX && ts.d_match[body_s] < cur.end) ? ts.d_match[body_s] : body_s;
                    if (body_e == body_s) {
                        cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        body_e = (cur.pos > body_s) ? (cur.pos - 1u) : body_s;
                    } else {
                        cur.pos = body_e + 1u;
                    }
                    if (sid >= 0 && n_jobs < max_jobs_per_tu) {
                        uint32_t tlen = body_e - body_s + 1u;
                        if ((link == LINK_STATIC || (env.compile_flags & CF_KERNEL_MODEL)) &&
                            !env.syms[sid].is_weak &&
                            (tlen == 2u || (tlen == 4u && ts.d_kind[body_s + 1u] == TK_RETURN && ts.d_kind[body_s + 2u] == TK_SEMI))) {
                            env.syms[sid].is_inline_asm = 3u;
                        }
                        FuncJob fj = {};
                        fj.tu_id      = td.tu_id;
                        fj.sym_id     = (uint32_t)sid;
                        fj.type_id    = decl_tid;
                        fj.body_start = body_s;
                        fj.body_end   = body_e;
                        fj.tok_len    = tlen;
                        bool is_si = ((dflags & SF_INLINE) != 0u) && (((dflags & SF_STATIC) != 0u) || ((dflags & SF_EXTERN) != 0u)) &&
                                     ((dflags & SF_USED) == 0u) &&
                                     (dattr.sec_len == 0u || dev_streq_cstr(tu_str_ptr(env, ts.d_src, dattr.sec_off), dattr.sec_len, ".init.text"));
                        fj.func_flags = (is_si ? 1u : 0u) | ((dflags & SF_USED) ? 32u : 0u);
                        my_jobs[n_jobs++] = fj;
                    }
                    broke_for_func = true;
                    break;
                } else if (env.types[decl_tid].kind == TY_FUNC) {
                    int32_t sid = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
                    if (sid < 0) {
                        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                        sr.type_id = decl_tid; sr.kind = SYM_FUNC;
                        sr.linkage = (dflags & SF_STATIC) ? LINK_STATIC : ((dattr.alias_len > 0u) ? LINK_GLOBAL : LINK_EXTERN);
                        sr.section = SEC_UNDEF; sr.is_defined = (dattr.alias_len > 0u) ? 1u : 0u;
                        sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
                        sr.is_alias = (dattr.alias_len > 0u) ? 1u : 0u;
                        sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                        sr.asm_name_off = dattr.asm_off; sr.asm_name_len = dattr.asm_len;
                        decl_add_sym(env, env.sym_hash, sr, hot);
                    } else {
                        if (!env.syms[sid].is_defined && d_def_funcs && env.syms[sid].kind == SYM_FUNC && env.syms[sid].type_id == UINT32_MAX && env.syms[sid].val > 0) {
                            uint32_t old_didx = (uint32_t)(env.syms[sid].val - 1);
                            if (old_didx < max_def_funcs) d_def_funcs[old_didx].skip = 1u;
                            env.syms[sid].type_id = decl_tid;
                            env.syms[sid].val = 0;
                            decl_hot_update_sym(env, nh, nl, sid, SYM_FUNC, decl_tid, hot);
                        }
                        if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
                        if (dattr.alias_len > 0u) {
                            env.syms[sid].is_alias = 1u; env.syms[sid].alias_off = dattr.alias_off;
                            env.syms[sid].alias_len = dattr.alias_len; env.syms[sid].is_defined = 1u;
                            if (!(dflags & SF_STATIC)) env.syms[sid].linkage = LINK_GLOBAL;
                        }
                        if (dattr.asm_len > 0u) { env.syms[sid].asm_name_off = dattr.asm_off; env.syms[sid].asm_name_len = dattr.asm_len; }
                    }
                } else {
                    if (d_def_structs) {
                        ensure_type_complete_toplevel(ts, env, decl_tid, d_def_structs, d_def_struct_cnt, max_def_structs, dscr, hot);
                    }
                    bool has_init = cur.match(TK_ASSIGN);
                    bool is_alias = (dattr.alias_len > 0u);
                    bool is_reg   = ((dflags & SF_REGISTER) != 0u);
                    bool is_extern = (((dflags & SF_EXTERN) != 0u) && !has_init && !is_alias) || is_reg;
                    uint8_t link = is_reg ? LINK_LOCAL : ((dflags & SF_STATIC) ? LINK_STATIC : (is_extern ? LINK_EXTERN : LINK_GLOBAL));

                    if (has_init && env.types[decl_tid].kind == TY_ARRAY && !env.types[decl_tid].is_complete) {
                        uint32_t cnt = count_init_array_len(cur, env);
                        if (cur.incomplete_tid != UINT32_MAX && d_def_structs && retry_cnt < 8) {
                            ensure_type_complete_toplevel(ts, env, cur.incomplete_tid, d_def_structs, d_def_struct_cnt, max_def_structs, dscr, hot);
                            cur.pos = start_pos; cur.incomplete_tid = UINT32_MAX; retry_cnt++;
                            need_retry = true;
                            break;
                        }
                        decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                    }
                    int32_t sid = decl_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl, hot);
                    if (sid < 0) {
                        SymRec sr = {}; sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                        sr.type_id = decl_tid; sr.kind = SYM_VAR; sr.linkage = link;
                        sr.is_weak = (dflags & SF_WEAK) ? 1u : 0u;
                        sr.is_alias = is_alias ? 1u : 0u;
                        sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                        sr.asm_name_off = dattr.asm_off; sr.asm_name_len = dattr.asm_len;
                        if (is_reg) sr.section = SEC_REGVAR;
                        if (is_alias) sr.is_defined = 1u;
                        sid = decl_add_sym(env, env.sym_hash, sr, hot);
                    } else {
                        if (env.syms[sid].kind != SYM_FUNC && env.types[decl_tid].is_complete) {
                            env.syms[sid].type_id = decl_tid;
                            decl_hot_update_sym(env, nh, nl, sid, env.syms[sid].kind, decl_tid, hot);
                        }
                        if (dflags & SF_WEAK) env.syms[sid].is_weak = 1u;
                        if (env.syms[sid].kind != SYM_FUNC && is_reg) { env.syms[sid].section = SEC_REGVAR; env.syms[sid].linkage = LINK_LOCAL; env.syms[sid].is_defined = 0u; }
                        if (dattr.asm_len > 0u) { env.syms[sid].asm_name_off = dattr.asm_off; env.syms[sid].asm_name_len = dattr.asm_len; }
                    }
                    if (has_init && sid >= 0 && env.syms[sid].kind != SYM_FUNC) {
                        TypeRec vt = env.types[decl_tid];
                        uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1u);
                        uint32_t sz = vt.size ? vt.size : 8u;
                        if (vt.kind == TY_STRUCT && vt.members_count > 0u && cur.kind() == TK_LBRACE &&
                            ts.d_match && ts.d_match[cur.pos] != UINT32_MAX && ts.d_match[cur.pos] < cur.end) {
                            FieldRec lf = env.fields[vt.members_start + vt.members_count - 1u];
                            TypeRec lft = env.types[lf.type_id];
                            if (lft.kind == TY_ARRAY && (!lft.is_complete || lft.size == 0u)) {
                                uint32_t esz = env.types[lft.base].size;
                                if (esz > 0u) {
                                    TokCursor sc = cur;
                                    uint32_t bend = ts.d_match[cur.pos];
                                    sc.pos++;
                                    sc.end = bend + 1u;
                                    uint32_t fidx = 0u;
                                    uint32_t fcnt = 0u;
                                    while (sc.pos < bend && sc.kind() != TK_RBRACE && sc.kind() != TK_EOF) {
                                        if (sc.kind() == TK_COMMA) { sc.pos++; continue; }
                                        if (sc.kind() == TK_DOT && sc.kind(1u) == TK_IDENT) {
                                            if (sc.vals[sc.pos + 1u] == lf.name_hash &&
                                                sc.lens[sc.pos + 1u] == lf.name_len &&
                                                dev_streq(ts.d_src + sc.offs[sc.pos + 1u], sc.lens[sc.pos + 1u],
                                                          tu_str_ptr(env, ts.d_src, lf.name_off), lf.name_len)) {
                                                sc.pos += 2u;
                                                sc.match(TK_ASSIGN);
                                                fcnt = count_init_array_len(sc, env);
                                                break;
                                            }
                                        } else if (fidx == vt.members_count - 1u) {
                                            fcnt = count_init_array_len(sc, env);
                                            break;
                                        }
                                        int pd_ = 0;
                                        while (sc.pos < bend) {
                                            uint8_t kk = sc.kind();
                                            if (kk == TK_LBRACE) {
                                                uint32_t m_ = ts.d_match[sc.pos];
                                                if (m_ != UINT32_MAX && m_ < bend) { sc.pos = m_ + 1u; continue; }
                                            } else if (kk == TK_LPAREN) pd_++;
                                            else if (kk == TK_RPAREN) { if (pd_ > 0) pd_--; }
                                            else if (kk == TK_COMMA && pd_ == 0) { sc.pos++; break; }
                                            sc.pos++;
                                        }
                                        fidx++;
                                    }
                                    if (fcnt > 0u) {
                                        uint32_t flex_sz = lf.offset + fcnt * esz;
                                        uint32_t va = vt.align ? vt.align : 1u;
                                        flex_sz = (flex_sz + va - 1u) & ~(va - 1u);
                                        if (flex_sz > sz) sz = flex_sz;
                                    }
                                }
                            }
                        }
                        uint8_t vsec = (dattr.sec_len > 0u)
                            ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0u, false, al)
                            : ((env.syms[sid].is_defined && env.syms[sid].section >= SEC_FIRST_CUSTOM) ? env.syms[sid].section : SEC_DATA);
                        uint32_t doff = tu_alloc_data(env, sz, al);
                        bool deferred = false;
                        if (d_def_inits && d_def_init_cnt && cur.kind() == TK_LBRACE && ts.d_match &&
                            ts.d_match[cur.pos] != UINT32_MAX && ts.d_match[cur.pos] < cur.end) {
                            uint32_t lb = cur.pos;
                            uint32_t rb = ts.d_match[lb];
                            uint32_t di = atomicAdd(d_def_init_cnt, 1u);
                            if (di < max_def_inits) {
                                d_def_inits[di] = DeferredGlobalInit{
                                    td.tu_id, (uint32_t)sid, decl_tid, doff, sz, al, lb, rb, vsec, {0u, 0u, 0u}
                                };
                                cur.pos = rb + 1u;
                                deferred = true;
                            }
                        }
                        if (!deferred) {
                            emit_global_init(cur, env, doff, decl_tid, vsec);
                        }
                        env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                        env.syms[sid].section = vsec;
                        env.syms[sid].val = (int64_t)doff;
                        env.syms[sid].is_defined = 1u;
                        tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec);
                    } else if (!is_extern && !is_alias && sid >= 0 && env.syms[sid].kind != SYM_FUNC && !env.syms[sid].is_defined) {
                        TypeRec vt = env.types[decl_tid];
                        uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1u);
                        uint32_t sz = vt.size ? vt.size : 8u;
                        uint8_t vsec = (dattr.sec_len > 0u)
                            ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0u, true, al)
                            : SEC_BSS;
                        env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                        env.syms[sid].section = vsec;
                        env.syms[sid].is_defined = 1u;
                        if (vsec >= SEC_FIRST_CUSTOM) {
                            env.syms[sid].val = 0;
                            tu_upsert_cdata_item(env, (uint32_t)sid, UINT32_MAX, sz, al, vsec);
                        } else if (vsec == SEC_DATA) env.syms[sid].val = (int64_t)tu_alloc_data(env, sz, al);
                        else if (vsec == SEC_RODATA) env.syms[sid].val = (int64_t)tu_alloc_rodata(env, sz, al);
                        else env.syms[sid].val = (int64_t)tu_alloc_bss(env, sz, al);
                    }
                }
            }
            first_decl = false;
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == d_start_pos) { cur.pos++; break; }
        }
        if (need_retry) continue;
        if (!broke_for_func) cur.match(TK_SEMI);
        if (cur.pos == start_pos) cur.pos++;
    }
    if (d_def_funcs && def_chunk_rem > 0u) {
        for (uint32_t i = 0u; i < def_chunk_rem; i++) {
            uint32_t slot = def_chunk_base + i;
            if (slot < max_def_funcs) d_def_funcs[slot].skip = 1u;
        }
    }
    if (d_def_structs && dstr_chunk_rem > 0u) {
        for (uint32_t i = 0u; i < dstr_chunk_rem; i++) {
            uint32_t slot = dstr_chunk_base + i;
            if (slot < max_def_structs) {
                d_def_structs[slot].done = 1u;
                d_def_structs[slot].parsed = 1u;
            }
        }
    }
    env.single_threaded = 0u;
    env.hot_cache = nullptr;
    if (d_def_funcs || d_def_structs || d_def_inits) {
        env.sym_hash_ro = 1u;
    }
    out_num_jobs = n_jobs;
}
