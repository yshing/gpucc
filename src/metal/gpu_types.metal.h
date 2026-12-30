#pragma once
#include "gpu_x86_enc.metal.h"

// ============================================================
// C99 Type System, Struct/Union/Bitfield & SysV AMD64 ABI - Metal
// ZERO recursion (iterative worklists for sysv_merge_field, tu_find_field, ty_are_compatible).
// Layout matches src/gpu_types.cuh byte-for-byte!
// ============================================================

enum TypeKind : uint8_t {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F80,
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST,
    TY_I128,
    TY_U128
};

enum BuiltinTypeId : uint32_t {
    TID_VOID    = 0,
    TID_BOOL    = 1,
    TID_I8      = 2,
    TID_U8      = 3,
    TID_I16     = 4,
    TID_U16     = 5,
    TID_I32     = 6,
    TID_U32     = 7,
    TID_I64     = 8,
    TID_U64     = 9,
    TID_F32     = 10,
    TID_F64     = 11,
    TID_F80     = 12,
    TID_VOIDPTR = 13,
    TID_CHARPTR = 14,
    TID_VA_LIST = 15,
    TID_I128    = 16,
    TID_U128    = 17,
    TID_FIRST_CUSTOM = 18
};

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;
    uint8_t  is_complete;
    uint8_t  is_packed;
    uint8_t  flags_vla_as; // low 4: is_vla, high 4: addr_space (matches CUDA bitfield!)
    uint16_t align;
    uint32_t size;
    uint32_t base;
    uint32_t array_len;
    uint32_t members_start;
    uint32_t members_count;
    uint32_t ptr_tid;
};

inline uint8_t ty_get_vla(const TypeRec t) { return t.flags_vla_as & 0xFu; }
inline uint8_t ty_get_as(const TypeRec t)  { return (t.flags_vla_as >> 4) & 0xFu; }
inline void ty_set_vla(device TypeRec& t, uint8_t v) { t.flags_vla_as = (t.flags_vla_as & 0xF0u) | (v & 0xFu); }
inline void ty_set_as(device TypeRec& t, uint8_t v)  { t.flags_vla_as = (t.flags_vla_as & 0x0Fu) | ((v & 0xFu) << 4); }
inline void ty_set_as_t(thread TypeRec& t, uint8_t v) { t.flags_vla_as = (t.flags_vla_as & 0x0Fu) | ((v & 0xFu) << 4); }

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;
    uint8_t  bit_offset;
    uint8_t  bit_width;
    uint8_t  is_anon;
    uint8_t  pad;
};

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
};

enum SymKind : uint8_t {
    SYM_VAR     = 0,
    SYM_FUNC    = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG     = 4
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0,
    LINK_GLOBAL = 1,
    LINK_STATIC = 2,
    LINK_LOCAL  = 3
};

enum SymSection : uint8_t {
    SEC_UNDEF  = 0,
    SEC_TEXT   = 1,
    SEC_RODATA = 2,
    SEC_DATA   = 3,
    SEC_BSS    = 4,
    SEC_FIRST_CUSTOM = 5,
    SEC_REGVAR = 255
};

constant constexpr uint32_t MAX_CUSTOM_SECS_TU = 64u;
constant constexpr uint32_t MAX_CDATA_ITEMS_TU = 512u;

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint8_t  is_exec;
    uint8_t  is_write;
    uint8_t  is_nobits;
    uint8_t  pad;
    uint32_t align;
    uint32_t size;
    uint32_t reloc_cnt;
};

struct CustomDataItem {
    uint32_t sym_id;
    uint32_t data_off;
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;
    uint8_t  sec_idx;
    uint8_t  pad[3];
};

struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;
    uint8_t  linkage;
    uint8_t  section;
    uint8_t  is_defined;
    uint8_t  is_referenced;
    uint8_t  is_weak;
    uint8_t  is_alias;
    uint8_t  is_inline_asm;
    int64_t  val;
    int32_t  next_hash;
    uint32_t asm_name_off;
    uint32_t asm_name_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t body_start;
    uint32_t body_end;
};

constant constexpr uint32_t TU_SYM_HASH_CAP = 16384u;
constant constexpr uint32_t DHC_SYM_CAP     = 512u;
constant constexpr uint32_t DHC_TAG_CAP     = 256u;

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP];
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];
    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];
    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

struct TuEnv {
    device TypeRec*        types;
    uint32_t               num_types;
    uint32_t               max_types;

    device FieldRec*       fields;
    uint32_t               num_fields;
    uint32_t               max_fields;

    device FuncParamRec*   params;
    uint32_t               num_params;
    uint32_t               max_params;

    device SymRec*         syms;
    uint32_t               num_syms;
    uint32_t               max_syms;
    device int32_t*        sym_hash;
    device int32_t*        tag_hash;

    device uint8_t*        rodata;
    uint32_t               rodata_size;
    uint32_t               rodata_cap;

    device uint8_t*        data;
    uint32_t               data_size;
    uint32_t               data_cap;

    uint32_t               bss_size;

    device RelocRec*       data_relocs;
    uint32_t               num_data_relocs;
    uint32_t               max_data_relocs;

    device char*           synth_names;
    uint32_t               synth_used;
    uint32_t               synth_cap;

    uint32_t               single_threaded;
    uint32_t               sym_hash_ro;
    uint32_t               compile_flags;

    device CustomSecRec*   custom_secs;
    uint32_t               num_custom_secs;
    uint32_t               max_custom_secs;
    device CustomDataItem* cdata_items;
    uint32_t               num_cdata_items;
    uint32_t               max_cdata_items;

    device char*           asm_text;
    uint32_t               asm_text_used;
    uint32_t               asm_text_cap;
    uint32_t               top_asm_offs[64];
    uint32_t               top_asm_lens[64];
    uint32_t               num_top_asms;
    uint32_t               has_real_asm;
    device DeclHotCache*   hot_cache;
    device const char*     wave_src;
    device const char*     pch_src;
    uint8_t                pack_align;
    uint8_t                pack_sp;
    uint8_t                pack_stk[8];
};

inline void tu_set_builtin(device TuEnv& env, uint32_t id, uint8_t k, uint8_t u, uint32_t sz, uint16_t al, uint32_t base = 0u) {
    device TypeRec& t = env.types[id];
    t.kind = k; t.is_unsigned = u; t.is_variadic = 0u; t.is_complete = (k != TY_VOID) ? 1u : 0u;
    t.is_packed = 0u; t.flags_vla_as = 0u; t.align = al; t.size = sz; t.base = base;
    t.array_len = 0u; t.members_start = 0u; t.members_count = 0u; t.ptr_tid = UINT32_MAX;
}

inline void tu_init_builtin_types(device TuEnv& env) {
    tu_set_builtin(env, TID_VOID,    TY_VOID,  0u, 0u,  1u);
    tu_set_builtin(env, TID_BOOL,    TY_BOOL,  1u, 1u,  1u);
    tu_set_builtin(env, TID_I8,      TY_I8,    0u, 1u,  1u);
    tu_set_builtin(env, TID_U8,      TY_U8,    1u, 1u,  1u);
    tu_set_builtin(env, TID_I16,     TY_I16,   0u, 2u,  2u);
    tu_set_builtin(env, TID_U16,     TY_U16,   1u, 2u,  2u);
    tu_set_builtin(env, TID_I32,     TY_I32,   0u, 4u,  4u);
    tu_set_builtin(env, TID_U32,     TY_U32,   1u, 4u,  4u);
    tu_set_builtin(env, TID_I64,     TY_I64,   0u, 8u,  8u);
    tu_set_builtin(env, TID_U64,     TY_U64,   1u, 8u,  8u);
    tu_set_builtin(env, TID_F32,     TY_F32,   0u, 4u,  4u);
    tu_set_builtin(env, TID_F64,     TY_F64,   0u, 8u,  8u);
    tu_set_builtin(env, TID_F80,     TY_F80,   0u, 16u, 16u);
    tu_set_builtin(env, TID_VOIDPTR, TY_PTR,   1u, 8u,  8u, TID_VOID);
    tu_set_builtin(env, TID_CHARPTR, TY_PTR,   1u, 8u,  8u, TID_I8);
    if (env.compile_flags & CF_TARGET_ARM64_DARWIN) {
        tu_set_builtin(env, TID_VA_LIST, TY_VA_LIST, 0u, 8u, 8u);
    } else {
        tu_set_builtin(env, TID_VA_LIST, TY_VA_LIST, 0u, 24u, 8u);
    }
    tu_set_builtin(env, TID_I128,    TY_I128,  0u, 16u, 16u);
    tu_set_builtin(env, TID_U128,    TY_U128,  1u, 16u, 16u);
    env.types[TID_VOID].ptr_tid = TID_VOIDPTR;
    env.types[TID_I8].ptr_tid   = TID_CHARPTR;
    env.num_types = TID_FIRST_CUSTOM;
}

inline uint32_t tu_alloc_type(device TuEnv& env, TypeRec tr) {
    tr.ptr_tid = UINT32_MAX;
    uint32_t id = env.single_threaded ? (env.num_types++) : atomicAdd(&env.num_types, 1u);
    if (id < env.max_types) {
        env.types[id] = tr;
        return id;
    }
    return TID_I32;
}

inline uint32_t tu_make_ptr(device TuEnv& env, uint32_t base) {
    if (base == TID_VOID) return TID_VOIDPTR;
    if (base == TID_I8)   return TID_CHARPTR;
    if (base < env.max_types) {
        uint32_t cached = env.single_threaded
            ? env.types[base].ptr_tid
            : atomic_load_explicit((device atomic_uint*)&env.types[base].ptr_tid, memory_order_relaxed);
        if (cached != UINT32_MAX && cached < env.max_types) {
            if (env.single_threaded) return cached;
            __threadfence();
            TypeRec ct = env.types[cached];
            if (ct.kind == TY_PTR && ct.size == 8u && ct.base == base) return cached;
        }
    }
    TypeRec t = {};
    t.kind = TY_PTR; t.is_unsigned = 1u; t.is_complete = 1u; t.size = 8u; t.align = 8u; t.base = base;
    uint32_t id = tu_alloc_type(env, t);
    if (base < env.max_types && id != TID_I32) {
        if (env.single_threaded) {
            env.types[base].ptr_tid = id;
        } else {
            __threadfence();
            uint32_t prev = atomicCAS(&env.types[base].ptr_tid, UINT32_MAX, id);
            if (prev != UINT32_MAX && prev < env.max_types) {
                __threadfence();
                TypeRec pt = env.types[prev];
                if (pt.kind == TY_PTR && pt.size == 8u && pt.base == base) return prev;
            }
        }
    }
    return id;
}

inline uint32_t tu_make_addr_space(device TuEnv& env, uint32_t tid, uint8_t as) {
    if (as == 0u || tid >= env.max_types) return tid;
    if (ty_get_as(env.types[tid]) == as) return tid;
    TypeRec tr = env.types[tid];
    ty_set_as_t(tr, as);
    tr.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, tr);
}

inline uint32_t tu_make_array(device TuEnv& env, uint32_t elem, uint32_t len, bool complete) {
    TypeRec et = env.types[elem];
    TypeRec t = {};
    t.kind = TY_ARRAY; t.is_complete = complete ? 1u : 0u;
    t.align = et.align ? et.align : 1u;
    t.size  = complete ? (et.size * len) : 0u;
    t.base  = elem;
    t.array_len = len;
    return tu_alloc_type(env, t);
}

inline bool ty_is_int(const TypeRec t)    { return (t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM; }
inline bool ty_is_float(const TypeRec t)  { return t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80; }
inline bool ty_is_arith(const TypeRec t)  { return ty_is_int(t) || ty_is_float(t); }
inline bool ty_is_ptr(const TypeRec t)    { return t.kind == TY_PTR; }
inline bool ty_is_scalar(const TypeRec t) { return ty_is_arith(t) || t.kind == TY_PTR; }
inline bool ty_is_agg(const TypeRec t)    { return t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_I128 || t.kind == TY_U128; }

inline uint32_t ty_int_promote(device const TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_BOOL || k == TY_I8 || k == TY_U8 || k == TY_I16 || k == TY_U16) return TID_I32;
    if (k == TY_ENUM) return env.types[tid].is_unsigned ? TID_U32 : TID_I32;
    return tid;
}

inline uint32_t ty_usual_arith(device const TuEnv& env, uint32_t t1, uint32_t t2) {
    uint8_t k1 = env.types[t1].kind, k2 = env.types[t2].kind;
    if (k1 == TY_F80 || k2 == TY_F80) return TID_F80;
    if (k1 == TY_F64 || k2 == TY_F64) return TID_F64;
    if (k1 == TY_F32 || k2 == TY_F32) return TID_F32;
    t1 = ty_int_promote(env, t1);
    t2 = ty_int_promote(env, t2);
    k1 = env.types[t1].kind; k2 = env.types[t2].kind;
    if (k1 == TY_U64 || k2 == TY_U64) return TID_U64;
    if (k1 == TY_I64 || k2 == TY_I64) return TID_I64;
    if (k1 == TY_U32 || k2 == TY_U32) return TID_U32;
    return TID_I32;
}

inline uint32_t ty_decay(device TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(env, env.types[tid].base);
    if (k == TY_FUNC)  return tu_make_ptr(env, tid);
    if (k == TY_VA_LIST) return TID_VOIDPTR;
    return tid;
}

// ============================================================
// SysV AMD64 ABI Struct Classifier (ITERATIVE, zero recursion!)
// ============================================================
enum SysvEightbyte : uint8_t {
    SYSV_NO_CLASS = 0,
    SYSV_INT      = 1,
    SYSV_SSE      = 2,
    SYSV_MEM      = 3
};

struct SysvClass {
    uint8_t lo;
    uint8_t hi;
    uint8_t n_eightbytes;
};

struct SysvWorkItem {
    uint32_t tid;
    uint32_t base_off;
    uint8_t  depth;
};

GPUCC_NOINLINE SysvClass classify_sysv_agg(device const TuEnv& env, uint32_t root_tid) {
    TypeRec rt = env.types[root_tid];
    if (rt.size == 0u) return SysvClass{SYSV_NO_CLASS, SYSV_NO_CLASS, 0u};
    if (rt.size > 16u) return SysvClass{SYSV_MEM, SYSV_MEM, 0u};
    uint8_t cls[2] = {SYSV_NO_CLASS, SYSV_NO_CLASS};

    SysvWorkItem stk[32];
    int sp = 1;
    stk[0] = SysvWorkItem{root_tid, 0u, 0u};
    while (sp > 0) {
        SysvWorkItem it = stk[--sp];
        if (it.depth > 8u || it.tid >= env.max_types) continue;
        TypeRec t = env.types[it.tid];
        if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            for (uint32_t i = 0u; i < t.members_count && t.members_start + i < env.max_fields; i++) {
                FieldRec f = env.fields[t.members_start + i];
                if (sp < 32) stk[sp++] = SysvWorkItem{f.type_id, it.base_off + f.offset, (uint8_t)(it.depth + 1u)};
            }
            continue;
        }
        if (t.kind == TY_ARRAY) {
            TypeRec et = env.types[t.base];
            for (uint32_t i = 0u; i < t.array_len && i < 16u; i++) {
                if (sp < 32) stk[sp++] = SysvWorkItem{t.base, it.base_off + i * et.size, (uint8_t)(it.depth + 1u)};
            }
            continue;
        }
        uint8_t c = (t.kind == TY_F32 || t.kind == TY_F64) ? SYSV_SSE : SYSV_INT;
        if (t.kind == TY_F80) c = SYSV_MEM;
        uint32_t eb = it.base_off / 8u;
        if (eb < 2u) {
            if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
            else if (cls[eb] != c) {
                cls[eb] = (cls[eb] == SYSV_MEM || c == SYSV_MEM) ? SYSV_MEM : SYSV_INT;
            }
        }
    }
    if (cls[0] == SYSV_MEM || cls[1] == SYSV_MEM) return SysvClass{SYSV_MEM, SYSV_MEM, 0u};
    if (cls[0] == SYSV_NO_CLASS) cls[0] = SYSV_INT;
    uint8_t n = (rt.size > 8u) ? 2u : 1u;
    if (n == 2u && cls[1] == SYSV_NO_CLASS) cls[1] = SYSV_INT;
    return SysvClass{cls[0], cls[1], n};
}

inline device const char* tu_str_ptr(device const TuEnv& env, device const char* d_src, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names + (off & 0x3FFFFFFFu);
    if (off & 0x40000000u) return env.pch_src + (off & 0x3FFFFFFFu);
    return (env.wave_src ? env.wave_src : d_src) + off;
}

inline uint32_t tu_tag_src_off(device const TuEnv& env, device const char* cur_src, uint32_t off) {
    if (env.pch_src != nullptr && cur_src == env.pch_src && env.pch_src != env.wave_src && !(off & 0xC0000000u)) {
        return off | 0x40000000u;
    }
    return off;
}

// Iterative struct/union field lookup (including nested anonymous structs/unions)
template <typename NameP>
GPUCC_NOINLINE bool tu_find_field(
    device const TuEnv& env, device const char* src, uint32_t root_tid,
    uint64_t name_hash, NameP name, uint32_t name_len,
    thread FieldRec& out_field, thread uint32_t& out_extra_offset)
{
    struct FItem { uint32_t tid; uint32_t base_off; uint8_t depth; };
    FItem stk[16];
    int sp = 1;
    stk[0] = FItem{root_tid, 0u, 0u};
    while (sp > 0) {
        FItem it = stk[--sp];
        if (it.depth > 8u || it.tid >= env.max_types) continue;
        TypeRec t = env.types[it.tid];
        if (t.kind != TY_STRUCT && t.kind != TY_UNION) continue;
        for (uint32_t i = 0u; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            FieldRec f = env.fields[t.members_start + i];
            if (!f.is_anon && f.name_hash == name_hash && f.name_len == name_len &&
                dev_streq(tu_str_ptr(env, src, f.name_off), f.name_len, name, name_len)) {
                out_field = f;
                out_extra_offset = it.base_off;
                return true;
            }
            if (f.is_anon && sp < 16) {
                stk[sp++] = FItem{f.type_id, it.base_off + f.offset, (uint8_t)(it.depth + 1u)};
            }
        }
    }
    return false;
}

// ============================================================
// Top-Level Symbol Table Lookup & Insert
// ============================================================
template <typename NameP>
inline int32_t tu_find_sym_ro(
    device const TuEnv& env, device const char* src, device const int32_t* htab,
    uint64_t h, NameP name, uint32_t len)
{
    int32_t idx = htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1u))];
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        SymRec s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

inline void tu_hot_update_sym(
    device TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid)
{
    device DeclHotCache* hc = env.hot_cache;
    if (env.single_threaded && hc && len > 0u) {
        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
    }
}

template <typename NameP>
inline int32_t tu_find_sym(
    device const TuEnv& env, device const char* src, device const int32_t* htab,
    uint64_t h, NameP name, uint32_t len)
{
    if (env.single_threaded) {
        device DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0u) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->sym_h[cs]    = h;
                hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
                hc->sym_id[cs]   = res;
                hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
                if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->tag_h[cs]   = h;
                hc->tag_len[cs] = len;
                hc->tag_id[cs]  = res;
                hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            }
        }
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    if (env.sym_hash_ro && htab == env.sym_hash) {
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    int32_t ro_hit = tu_find_sym_ro(env, src, htab, h, name, len);
    if (ro_hit >= 0) return ro_hit;
    int32_t idx = atomic_load_explicit((device atomic_int*)&htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1u))], memory_order_relaxed);
    if (idx >= 0) __threadfence();
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        SymRec s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = atomic_load_explicit((device atomic_int*)&env.syms[idx].next_hash, memory_order_relaxed);
        if (idx >= 0) __threadfence();
    }
    return -1;
}

template <typename NameP>
inline bool tu_lookup_typedef_tid(
    device const TuEnv& env, device const char* src, uint64_t h, NameP name, uint32_t len, thread uint32_t& out_tid)
{
    if (env.single_threaded) {
        device DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0u) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) { out_tid = hc->sym_tid[cs]; return true; }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs] = h; hc->sym_meta[cs] = (len << 8) | kd; hc->sym_id[cs] = res; hc->sym_tid[cs] = td;
            if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

template <typename NameP>
inline bool tu_lookup_tag_tid(
    device const TuEnv& env, device const char* src, uint64_t h, NameP name, uint32_t len, thread uint32_t& out_tid)
{
    if (env.single_threaded) {
        device DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0u) {
            uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
                if (hc->tag_id[cs] >= 0) { out_tid = hc->tag_tid[cs]; return true; }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->tag_h[cs] = h; hc->tag_len[cs] = len; hc->tag_id[cs] = res; hc->tag_tid[cs] = td;
            if (res >= 0) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.tag_hash, h, name, len);
    if (sid >= 0) { out_tid = env.syms[sid].type_id; return true; }
    return false;
}

inline int32_t tu_add_sym(device TuEnv& env, device int32_t* htab, SymRec rec) {
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1u));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        device DeclHotCache* hc = env.hot_cache;
        if (hc && rec.name_len > 0u) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_SYM_CAP - 1u));
                hc->sym_h[cs] = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs] = (int32_t)idx;
                hc->sym_tid[cs] = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TAG_CAP - 1u));
                hc->tag_h[cs] = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs] = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return -1;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1u));
    int32_t old = atomic_load_explicit((device atomic_int*)&htab[slot], memory_order_relaxed);
    for (int tries = 0; tries < 64; tries++) {
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return (int32_t)idx;
}

inline uint32_t tu_alloc_aligned(device uint32_t* size_ptr, uint32_t cap, uint32_t bytes, uint32_t align, bool single_threaded) {
    if (align == 0u) align = 1u;
    uint32_t padded = (bytes + align - 1u) & ~(align - 1u);
    if (padded == 0u) padded = align;
    if (single_threaded) {
        uint32_t off = (*size_ptr + align - 1u) & ~(align - 1u);
        if (off + padded > cap) return 0u;
        *size_ptr = off + padded;
        return off;
    }
    if (align <= 1u) {
        uint32_t off = atomicAdd(size_ptr, padded);
        return (off + padded <= cap) ? off : 0u;
    }
    uint32_t old = atomic_load_explicit((device atomic_uint*)size_ptr, memory_order_relaxed);
    for (int tries = 0; tries < 1024; tries++) {
        uint32_t off = (old + align - 1u) & ~(align - 1u);
        uint32_t nxt = off + padded;
        if (nxt > cap) return 0u;
        uint32_t prev = atomicCAS(size_ptr, old, nxt);
        if (prev == old) return off;
        old = prev;
    }
    return 0u;
}

inline uint32_t tu_alloc_rodata(device TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.rodata_size, env.rodata_cap, bytes, align, env.single_threaded != 0u);
}
inline uint32_t tu_alloc_data(device TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.data_size, env.data_cap, bytes, align, env.single_threaded != 0u);
}
inline uint32_t tu_alloc_bss(device TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.bss_size, 0x7FFFFFFFu, bytes, align, env.single_threaded != 0u);
}
inline uint32_t tu_alloc_asm_text(device TuEnv& env, uint32_t bytes) {
    if (!env.asm_text || bytes == 0u) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.asm_text_used += bytes, env.asm_text_used - bytes)
                                       : atomicAdd(&env.asm_text_used, bytes);
    return (off + bytes <= env.asm_text_cap) ? off : UINT32_MAX;
}
inline uint32_t tu_alloc_synth(device TuEnv& env, uint32_t bytes) {
    if (!env.synth_names || bytes == 0u) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.synth_used += bytes, env.synth_used - bytes)
                                       : atomicAdd(&env.synth_used, bytes);
    return (off + bytes <= env.synth_cap) ? off : UINT32_MAX;
}

GPUCC_NOINLINE uint8_t tu_get_or_add_custom_sec(
    device TuEnv& env, device const char* src, uint32_t name_off, uint32_t name_len,
    bool is_exec, bool is_const, bool is_nobits, uint32_t align)
{
    if (name_len == 0u) return is_exec ? SEC_TEXT : (is_nobits ? SEC_BSS : SEC_DATA);
    device const char* nm = tu_str_ptr(env, src, name_off);
    if (name_len == 5u && dev_streq_cstr(nm, 5u, ".text")) return SEC_TEXT;
    if (name_len == 7u && dev_streq_cstr(nm, 7u, ".rodata")) return SEC_RODATA;
    if (name_len == 5u && dev_streq_cstr(nm, 5u, ".data")) return SEC_DATA;
    if (name_len == 4u && dev_streq_cstr(nm, 4u, ".bss")) return SEC_BSS;
    if (!env.custom_secs || env.max_custom_secs == 0u) return is_exec ? SEC_TEXT : SEC_DATA;

    uint64_t h = fnv1a_hash(nm, name_len);
    bool force_write = (name_len >= 5u && dev_streq_cstr(nm, 5u, ".data")) ||
                       (name_len >= 4u && dev_streq_cstr(nm, 4u, ".bss")) ||
                       (name_len >= 10u && dev_streq_cstr(nm, 10u, ".init.data")) ||
                       (name_len >= 11u && dev_streq_cstr(nm, 11u, ".init.setup")) ||
                       (name_len >= 8u && dev_streq_cstr(nm, 8u, ".discard"));
    bool force_nobits = is_nobits && (name_len >= 4u && dev_streq_cstr(nm, 4u, ".bss"));
    bool want_write = !is_exec && (force_write || !is_const);

    uint32_t cur_n = env.single_threaded
        ? env.num_custom_secs
        : atomic_load_explicit((device atomic_uint*)&env.num_custom_secs, memory_order_relaxed);
    for (uint32_t i = 0u; i < cur_n && i < env.max_custom_secs; i++) {
        device CustomSecRec& cs = env.custom_secs[i];
        device const char* cnm = tu_str_ptr(env, src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == name_len && dev_streq(cnm, cs.name_len, nm, name_len)) {
            if (is_exec) cs.is_exec = 1u;
            if (want_write) cs.is_write = 1u;
            if (!force_nobits) cs.is_nobits = 0u;
            if (align > cs.align) cs.align = align;
            return (uint8_t)(SEC_FIRST_CUSTOM + i);
        }
    }
    uint32_t idx = env.single_threaded ? (env.num_custom_secs++) : atomicAdd(&env.num_custom_secs, 1u);
    if (idx >= env.max_custom_secs) return is_exec ? SEC_TEXT : SEC_DATA;
    device CustomSecRec& cs = env.custom_secs[idx];
    cs.name_hash = h; cs.name_off = name_off; cs.name_len = name_len;
    cs.is_exec = is_exec ? 1u : 0u; cs.is_write = want_write ? 1u : 0u; cs.is_nobits = force_nobits ? 1u : 0u;
    cs.pad = 0u; cs.align = align ? align : 1u; cs.size = 0u; cs.reloc_cnt = 0u;
    return (uint8_t)(SEC_FIRST_CUSTOM + idx);
}

// Iterative structural type compatibility check
GPUCC_NOINLINE bool ty_are_compatible(device const TuEnv& env, uint32_t t1, uint32_t t2) {
    for (int depth = 0; depth < 16; depth++) {
        if (t1 == t2) return true;
        if (t1 >= env.max_types || t2 >= env.max_types) return false;
        TypeRec a = env.types[t1];
        TypeRec b = env.types[t2];
        if (a.kind == TY_ENUM && b.kind == (a.is_unsigned ? TY_U32 : TY_I32)) return true;
        if (b.kind == TY_ENUM && a.kind == (b.is_unsigned ? TY_U32 : TY_I32)) return true;
        if (a.kind != b.kind) return false;
        if (a.kind == TY_PTR) { t1 = a.base; t2 = b.base; continue; }
        if (a.kind == TY_ARRAY) {
            if (a.is_complete && b.is_complete && a.array_len != b.array_len) return false;
            t1 = a.base; t2 = b.base; continue;
        }
        if (a.kind == TY_STRUCT || a.kind == TY_UNION) return t1 == t2;
        if (a.kind == TY_FUNC) {
            if (a.members_count != b.members_count) return false;
            t1 = a.base; t2 = b.base; continue;
        }
        return a.size == b.size && a.is_unsigned == b.is_unsigned;
    }
    return false;
}
