#pragma once
#include "gpu_ir.metal.h"

// ============================================================
// Ultra-Lean Zero-Recursion Iterative Function Parser (Metal AGX)
// ============================================================
// Designed for Apple Silicon AGX (`tg=1`, `wid [[threadgroup_position_in_grid]]`):
// - ALL hot per-worker working tables (local hash, locals, 32-slot sym cache,
//   32-slot field cache, continuation VM stack, value stack, call arg stack)
//   reside in on-chip `threadgroup` SRAM (~7.4 KB staticTG <= 8 KB!).
// - ZERO recursion (passes scripts/check_no_recursion.py), ZERO `double`.
// - Supports BOTH x86-64 SysV/Kernel (`IsArm64Darwin=false`) and native
//   Apple Silicon ARM64 Darwin (`IsArm64Darwin=true`) via one shared template.
// - On ANY unsupported construct, immediately sets `bail = true` with ZERO
//   writes to `d_ir_arena`, `d_ir_bump`, `d_meta`, `d_jobs`, or `d_job_par_id`
//   so the full parser handles it transparently.

constant constexpr uint32_t LEAN_MAX_IR_OPS     = 3072u;
constant constexpr uint32_t LEAN_MAX_LOCALS     = 96u;
constant constexpr uint32_t LEAN_MAX_SCOPES     = 24u;
constant constexpr uint32_t LEAN_MAX_PATCHES    = 64u;
constant constexpr uint32_t LEAN_MAX_LOOPS      = 12u;
constant constexpr uint32_t LEAN_MAX_LABELS     = 24u;
constant constexpr uint32_t LEAN_MAX_GOTOS      = 48u;
constant constexpr uint32_t LEAN_MAX_TOKS       = 2048u;
constant constexpr uint32_t LEAN_MAX_ARGS       = 12u;
constant constexpr uint32_t LEAN_MAX_CASES      = 96u;
constant constexpr uint32_t LEAN_MAX_VM         = 96u;
constant constexpr uint32_t LEAN_MAX_VAL        = 64u;
constant constexpr uint32_t LEAN_MAX_CALL_DEPTH = 8u;

constant constexpr uint64_t LP_H_FUNC = 0x94B9EF8A4781E967ull;
constant constexpr uint64_t LP_H_FN   = 0xE86F20E9F6314E31ull;
constant constexpr uint64_t LP_H_PFN  = 0x84E0317F84A90E56ull;

enum LeanVmKind : uint8_t {
    LP_STMT = 0,
    LP_BLOCK,
    LP_DECL,
    LP_EXPR,
    LP_ASSIGN,
    LP_COND,
    LP_BINOP,
    LP_ADDR,
    LP_UNARY,
    LP_POSTFIX,
    LP_CALL,
    LP_PRIMARY
};

struct LeanType {
    uint32_t tid;
    uint8_t  ptr;
};

struct LeanVal {
    uint32_t tid;
    uint8_t  ptr;
    uint8_t  is_lval;
    uint16_t pad;
    int32_t  local_slot;
};

struct LeanLocal {
    uint64_t nh;
    uint32_t tid;
    uint8_t  ptr;
    uint8_t  is_arr;
    uint16_t pad;
    int32_t  rbp_off;
    uint32_t alloc_sz;
};

struct LeanLoop {
    uint32_t brk_s;
    uint32_t cnt_s;
    uint8_t  is_sw;
    uint8_t  pad[3];
};

struct LeanCase {
    int64_t  val;
    uint32_t pos;
    uint32_t pad;
};

struct LeanSymCache {
    uint64_t nh;
    uint32_t epoch;
    uint32_t len;
    int32_t  sid;
    uint32_t pad;
};

struct LeanFieldCache {
    uint64_t nh;
    uint32_t stid;
    uint32_t epoch;
    uint32_t type_id;
    uint32_t off;
};

struct LeanCallFrame {
    uint32_t fn_tid;
    uint32_t direct_sid;
    uint32_t nargs;
    int32_t  fn_slot;
    int32_t  arg_slots[LEAN_MAX_ARGS];
};

struct LeanVmFrame {
    uint8_t  kind;
    uint8_t  phase;
    uint8_t  op;
    uint8_t  flag;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    int32_t  i0;
};

// On-chip threadgroup SRAM working state (~7,592 bytes <= 8 KB!)
struct LeanHotTg {
    LeanLocal      locs[LEAN_MAX_LOCALS];
    LeanSymCache   sym_cache[32];
    LeanFieldCache field_cache[32];
    LeanVmFrame    vm_stk[LEAN_MAX_VM];
    LeanVal        val_stk[LEAN_MAX_VAL];
    LeanCallFrame  call_stk[LEAN_MAX_CALL_DEPTH];
    int8_t         local_hash[64];
    int8_t         loc_next[LEAN_MAX_LOCALS];
    uint32_t       cache_epoch;
    uint32_t       _pad;
};

// Device-memory per-worker staging buffer (52,560 bytes, exact host mirror in arch_d_metal.mm!)
struct LeanWarpBuf {
    IrOp     ops[LEAN_MAX_IR_OPS];
    uint32_t sbase[LEAN_MAX_SCOPES];
    uint32_t ret_p[LEAN_MAX_PATCHES];
    uint32_t brk_p[LEAN_MAX_PATCHES];
    uint32_t cnt_p[LEAN_MAX_PATCHES];
    LeanLoop loops[LEAN_MAX_LOOPS];
    uint64_t lbl_nh[LEAN_MAX_LABELS];
    uint32_t lbl_pos[LEAN_MAX_LABELS];
    uint64_t goto_nh[LEAN_MAX_GOTOS];
    uint32_t goto_ir[LEAN_MAX_GOTOS];
    LeanCase sw_cases[LEAN_MAX_CASES];
};

inline bool lp_tok_unsupported(uint8_t k) {
    if (k == TK_ASM || k == TK_FLOAT || k == TK_STATIC || k == TK_COMPLEX ||
        k == TK_GENERIC || k == TK_TYPEOF || k == TK_AUTO_TYPE ||
        k == TK_TYPEDEF || k == TK_EXTERN || k == TK_INT128 ||
        k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_FLOAT32 ||
        k == TK_FLOAT64 || k == TK_FLOAT32X || k == TK_FLOAT64X ||
        k == TK_ALIGNOF || k == TK_ALIGNAS || k == TK_STATIC_ASSERT ||
        k == TK_THREAD || k == TK_AUTO) {
        return true;
    }
    if (k >= TK_BUILTIN_VA_LIST && k <= TK_BUILTIN_ALLOCA) {
        return (k != TK_BUILTIN_EXPECT && k != TK_BUILTIN_UNREACHABLE && k != TK_BUILTIN_TRAP);
    }
    return false;
}

template <bool IsArm64Darwin = false>
struct LeanCompilerT {
    device const uint8_t*  kinds;
    device const uint32_t* offs;
    device const uint32_t* lens;
    device const uint64_t* vals;
    device const uint16_t* flags;
    device const char*     src;
    device const char*     wave_src;
    uint32_t               pos;
    uint32_t               end;

    device TuEnv*          env;
    device LeanWarpBuf*    wb;
    threadgroup LeanHotTg* tg;
    uint32_t               func_sym_id;
    X64IrRec               a;
    LeanType               ret_ty;
    int32_t                frame_used;
    uint32_t               rt_ops;
    bool                   is_kern;
    bool                   in_switch;
    bool                   bail;
    uint8_t                bail_reason;

    uint32_t               nloc;
    uint32_t               sdep;
    uint32_t               nret;
    uint32_t               nbrk;
    uint32_t               ncnt;
    uint32_t               ldep;
    uint32_t               nlbl;
    uint32_t               ngoto;
    uint32_t               nsw_cases;
    int32_t                sw_def_pos;

    uint32_t               vm_sp;
    uint32_t               val_sp;
    uint32_t               call_sp;

    inline void lp_fail(uint8_t r = 1u) {
        if (!bail) bail_reason = r;
        bail = true;
    }

    inline uint8_t lp_kind(uint32_t off = 0u) const {
        uint32_t p = pos + off;
        return (p < end) ? kinds[p] : TK_EOF;
    }

    inline bool lp_match_tk(uint8_t k) {
        if (lp_kind() == k) { pos++; return true; }
        return false;
    }

    inline void lp_expect(uint8_t k) {
        if (lp_kind() == k) pos++;
        else lp_fail(2u);
    }

    inline void lp_vm_push(LeanVmFrame f) {
        if (vm_sp >= LEAN_MAX_VM) { lp_fail(8u); return; }
        tg->vm_stk[vm_sp++] = f;
    }

    inline void lp_val_push(LeanType ty, uint8_t is_lval, int32_t local_slot) {
        if (val_sp >= LEAN_MAX_VAL) { lp_fail(8u); return; }
        tg->val_stk[val_sp++] = LeanVal{ty.tid, ty.ptr, is_lval, 0u, local_slot};
    }

    inline LeanVal lp_val_pop() {
        if (val_sp == 0u) { lp_fail(8u); return LeanVal{TID_I32, 0u, 0u, 0u, 0}; }
        return tg->val_stk[--val_sp];
    }

    inline int32_t lp_alloc_stack(uint32_t sz, uint32_t al = 8u) {
        if (al < 8u) al = 8u;
        if (sz == 0u) sz = 8u;
        frame_used = int32_t(((uint32_t(frame_used) + sz + al - 1u) & ~(al - 1u)));
        return -frame_used;
    }

    inline LeanType lp_norm_tid(uint32_t tid) {
        uint8_t p = 0u;
        while (tid < env->max_types && env->types[tid].kind == TY_PTR && p < 4u) {
            if (ty_get_as(env->types[tid]) != 0u) { lp_fail(3u); return LeanType{TID_I32, 0u}; }
            tid = env->types[tid].base;
            p++;
        }
        if (tid >= env->max_types || env->types[tid].kind == TY_PTR ||
            ty_get_as(env->types[tid]) != 0u || ty_get_vla(env->types[tid]) != 0u) {
            lp_fail(3u);
            return LeanType{TID_I32, 0u};
        }
        return LeanType{tid, p};
    }

    inline bool lp_is_scalar(LeanType t) const {
        if (t.ptr > 0u) return true;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    inline bool lp_is_int(LeanType t) const {
        if (t.ptr > 0u) return false;
        uint8_t k = env->types[t.tid].kind;
        return (k >= TY_BOOL && k <= TY_U64) || k == TY_ENUM;
    }

    inline uint32_t lp_type_size(LeanType t) const {
        return (t.ptr > 0u) ? 8u : env->types[t.tid].size;
    }

    inline bool lp_is_unsigned(LeanType t) const {
        return (t.ptr > 0u) ? true : (env->types[t.tid].is_unsigned != 0u);
    }

    inline uint32_t lp_elem_size(LeanType t) {
        if (t.ptr > 1u) return 8u;
        if (t.ptr == 1u) {
            uint32_t sz = env->types[t.tid].size;
            if (sz == 0u) { lp_fail(4u); return 1u; }
            return sz;
        }
        lp_fail(4u);
        return 1u;
    }

    inline LeanType lp_int_promote(LeanType t) const {
        if (t.ptr > 0u) return t;
        TypeRec tr = env->types[t.tid];
        if (tr.kind == TY_ENUM) return tr.is_unsigned ? LeanType{TID_U32, 0u} : LeanType{TID_I32, 0u};
        return (tr.size < 4u) ? LeanType{TID_I32, 0u} : t;
    }

    inline LeanType lp_usual_arith(LeanType a_t, LeanType b_t) const {
        a_t = lp_int_promote(a_t);
        b_t = lp_int_promote(b_t);
        uint32_t sa = env->types[a_t.tid].size;
        uint32_t sb = env->types[b_t.tid].size;
        bool ua = env->types[a_t.tid].is_unsigned != 0u;
        bool ub = env->types[b_t.tid].is_unsigned != 0u;
        if (sa == 8u || sb == 8u) {
            return ((sa == 8u && ua) || (sb == 8u && ub)) ? LeanType{TID_U64, 0u} : LeanType{TID_I64, 0u};
        }
        return (ua || ub) ? LeanType{TID_U32, 0u} : LeanType{TID_I32, 0u};
    }

    inline int32_t lp_find_local_nh(uint64_t nh) const {
        int32_t idx = int32_t(tg->local_hash[uint32_t(nh & 63u)]);
        while (idx >= 0) {
            if (tg->locs[idx].nh == nh) return idx;
            idx = int32_t(tg->loc_next[idx]);
        }
        return -1;
    }

    inline void lp_add_local(uint64_t nh, LeanType ty, int32_t slot, uint32_t alloc_sz, uint8_t is_arr) {
        uint32_t idx = nloc++;
        tg->locs[idx] = LeanLocal{nh, ty.tid, ty.ptr, is_arr, 0u, slot, alloc_sz};
        uint32_t b = uint32_t(nh & 63u);
        tg->loc_next[idx] = tg->local_hash[b];
        tg->local_hash[b] = int8_t(idx);
    }

    inline void lp_pop_locals(uint32_t target_nloc) {
        for (int32_t i = int32_t(nloc) - 1; i >= int32_t(target_nloc); i--) {
            tg->local_hash[uint32_t(tg->locs[i].nh & 63u)] = tg->loc_next[i];
        }
        nloc = target_nloc;
    }

    inline int32_t lp_find_sym_cached(uint64_t nh, device const char* nm, uint32_t nl) const {
        uint32_t ep = tg->cache_epoch;
        threadgroup LeanSymCache& sc = tg->sym_cache[uint32_t(nh & 31u)];
        if (sc.epoch == ep && sc.nh == nh && sc.len == nl) return sc.sid;
        int32_t sid = tu_find_sym_ro(*env, wave_src, env->sym_hash, nh, nm, nl);
        sc.nh = nh; sc.epoch = ep; sc.len = nl; sc.sid = sid;
        return sid;
    }

    inline bool lp_find_field_cached(
        uint32_t stid, uint64_t nh, device const char* nm, uint32_t nl,
        thread uint32_t& out_tid, thread uint32_t& out_off) const
    {
        uint32_t ep = tg->cache_epoch;
        uint64_t key = nh ^ (uint64_t(stid) * 0x9E3779B97F4A7C15ull);
        threadgroup LeanFieldCache& fc = tg->field_cache[uint32_t(key & 31u)];
        if (fc.epoch == ep && fc.nh == nh && fc.stid == stid) {
            out_tid = fc.type_id;
            out_off = fc.off;
            return true;
        }
        FieldRec f = {};
        uint32_t ex = 0u;
        if (!tu_find_field(*env, wave_src, stid, nh, nm, nl, f, ex) ||
            f.bit_width != 0u || f.type_id >= env->max_types) return false;
        out_tid = f.type_id;
        out_off = f.offset + ex;
        fc.nh = nh; fc.stid = stid; fc.epoch = ep; fc.type_id = out_tid; fc.off = out_off;
        return true;
    }

    inline void lp_skip_attrs() {
        while (lp_kind() == TK_ATTRIBUTE) {
            pos++;
            if (lp_kind() == TK_LPAREN) {
                int pd = 1; pos++;
                while (pos < end && pd > 0) {
                    uint8_t tk = lp_kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) pd--;
                    pos++;
                }
            }
        }
    }

    inline void lp_emit_sym_addr(uint8_t reg, uint32_t sid) {
        SymRec s = env->syms[sid];
        if (!IsArm64Darwin && is_kern) {
            a.mov_sym_32s(reg, sid);
        } else if (s.linkage == LINK_STATIC || (s.is_defined != 0u && s.section != SEC_UNDEF)) {
            a.lea_rip_reloc(reg, sid, 0, REL_SYM);
        } else {
            a.mov_rip_got(reg, sid);
        }
    }

    inline void lp_emit_load(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_rm64(RAX, base, disp); return; }
        TypeRec tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_rm64(RAX, base, disp);
        else if (tr.size == 4u) { if (tr.is_unsigned) a.mov_rm32(RAX, base, disp); else a.movsxd_rm(RAX, base, disp); }
        else if (tr.size == 2u) { if (tr.is_unsigned) a.movzx_rm16(RAX, base, disp); else a.movsx_rm16(RAX, base, disp); }
        else if (tr.size == 1u) { if (tr.is_unsigned || tr.kind == TY_BOOL) a.movzx_rm8(RAX, base, disp); else a.movsx_rm8(RAX, base, disp); }
        else lp_fail(5u);
    }

    inline void lp_emit_store(LeanType t, uint8_t base, int32_t disp) {
        if (t.ptr > 0u) { a.mov_mr64(base, disp, RAX); return; }
        TypeRec tr = env->types[t.tid];
        if (tr.size == 8u) a.mov_mr64(base, disp, RAX);
        else if (tr.size == 4u) a.mov_mr32(base, disp, RAX);
        else if (tr.size == 2u) a.mov_mr16(base, disp, RAX);
        else if (tr.size == 1u) a.mov_mr8(base, disp, RAX);
        else lp_fail(5u);
    }

    inline void lp_emit_narrow(LeanType to) {
        if (to.ptr > 0u) return;
        TypeRec dt = env->types[to.tid];
        if (dt.kind == TY_VOID) return;
        if (dt.kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); return; }
        if (dt.size == 1u) { if (dt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
        else if (dt.size == 2u) { if (dt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
        else if (dt.size == 4u) { if (dt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
    }

    inline void lp_emit_cast(LeanType from, LeanType to) {
        if (from.ptr == to.ptr && from.tid == to.tid) return;
        if (to.ptr > 0u) {
            if (from.ptr == 0u && !env->types[from.tid].is_unsigned && env->types[from.tid].size == 4u) {
                a.movsxd_rr(RAX, RAX);
            }
            return;
        }
        TypeRec dt = env->types[to.tid];
        if (dt.kind == TY_VOID) return;
        if (dt.kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); return; }
        if (dt.size == 1u) { if (dt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
        else if (dt.size == 2u) { if (dt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
        else if (dt.size == 4u) { if (dt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        else if (dt.size == 8u && from.ptr == 0u && !env->types[from.tid].is_unsigned && env->types[from.tid].size == 4u) {
            a.movsxd_rr(RAX, RAX);
        }
    }

    inline uint32_t lp_emit_branch_cond(LeanType t, bool jump_if_zero) {
        if (t.ptr == 0u && env->types[t.tid].size <= 4u) a.test_rr32(RAX, RAX);
        else a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }

    inline bool lp_is_type_start() const {
        uint8_t k = lp_kind();
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER ||
            k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT ||
            k == TK_INT_KW || k == TK_LONG || k == TK_SIGNED || k == TK_UNSIGNED ||
            k == TK_STRUCT || k == TK_UNION || k == TK_ENUM || k == TK_ATTRIBUTE) return true;
        if (k == TK_IDENT) {
            uint64_t h = vals[pos];
            if (lp_find_local_nh(h) >= 0) return false;
            int32_t sid = lp_find_sym_cached(h, src + offs[pos], lens[pos]);
            return (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF);
        }
        return false;
    }

    GPUCC_NOINLINE LeanType lp_parse_base_type(bool consume_stars) {
        bool has_s = false, has_u = false, has_c = false, has_sh = false, has_i = false, has_v = false, has_b = false;
        int nlong = 0;
        LeanType ty = LeanType{TID_I32, 0u};
        bool got_explicit = false;
        while (pos < end) {
            uint8_t k = lp_kind();
            if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_REGISTER || k == TK_INLINE) { pos++; continue; }
            if (k == TK_ATTRIBUTE) { lp_skip_attrs(); continue; }
            if (k == TK_ENUM && !got_explicit) {
                pos++;
                if (lp_kind() != TK_IDENT) { lp_fail(6u); return ty; }
                uint64_t th = vals[pos];
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + offs[pos], lens[pos]);
                pos++;
                if (lp_kind() == TK_LBRACE) { lp_fail(6u); return ty; }
                ty = (tsid >= 0 && env->syms[tsid].type_id < env->max_types) ? lp_norm_tid(env->syms[tsid].type_id) : LeanType{TID_I32, 0u};
                got_explicit = true;
                continue;
            }
            if (k == TK_SIGNED)   { has_s = true; pos++; continue; }
            if (k == TK_UNSIGNED) { has_u = true; pos++; continue; }
            if (k == TK_CHAR_KW)  { has_c = true; pos++; continue; }
            if (k == TK_SHORT)    { has_sh = true; pos++; continue; }
            if (k == TK_INT_KW)   { has_i = true; pos++; continue; }
            if (k == TK_LONG)     { nlong++; pos++; continue; }
            if (k == TK_VOID)     { has_v = true; pos++; continue; }
            if (k == TK_BOOL)     { has_b = true; pos++; continue; }
            if ((k == TK_STRUCT || k == TK_UNION) && !got_explicit) {
                pos++;
                if (lp_kind() != TK_IDENT) { lp_fail(6u); return ty; }
                uint64_t th = vals[pos];
                int32_t tsid = tu_find_sym_ro(*env, wave_src, env->tag_hash, th, src + offs[pos], lens[pos]);
                if (tsid < 0 || env->syms[tsid].type_id >= env->max_types) { lp_fail(6u); return ty; }
                uint32_t tid = env->syms[tsid].type_id;
                pos++;
                if (lp_kind() == TK_LBRACE) { lp_fail(6u); return ty; }
                ty = LeanType{tid, 0u};
                got_explicit = true;
                continue;
            }
            if (k == TK_IDENT && !got_explicit && !has_s && !has_u && !has_c && !has_sh && !has_i && !has_v && !has_b && nlong == 0) {
                uint64_t h = vals[pos];
                if (lp_find_local_nh(h) >= 0) break;
                int32_t sid = lp_find_sym_cached(h, src + offs[pos], lens[pos]);
                if (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF) {
                    ty = lp_norm_tid(env->syms[sid].type_id);
                    got_explicit = true;
                    pos++;
                    continue;
                }
            }
            break;
        }
        if (!got_explicit) {
            if (has_v) ty = LeanType{TID_VOID, 0u};
            else if (has_b) ty = LeanType{TID_BOOL, 0u};
            else if (has_c) {
                bool uc = has_u || (!has_s && ((env->compile_flags & CF_UNSIGNED_CHAR) != 0u));
                ty = LeanType{uc ? TID_U8 : TID_I8, 0u};
            } else if (has_sh) ty = LeanType{has_u ? TID_U16 : TID_I16, 0u};
            else if (nlong >= 1) ty = LeanType{has_u ? TID_U64 : TID_I64, 0u};
            else if (has_u || has_s || has_i) ty = LeanType{has_u ? TID_U32 : TID_I32, 0u};
            else { lp_fail(6u); return ty; }
        }
        if (consume_stars) {
            while (pos < end && lp_kind() == TK_STAR) {
                pos++;
                ty.ptr++;
                while (lp_kind() == TK_CONST || lp_kind() == TK_VOLATILE || lp_kind() == TK_RESTRICT) pos++;
            }
            if (ty.ptr > 4u) lp_fail(6u);
        }
        return ty;
    }

    inline int lp_binop_prec(uint8_t op) const {
        switch (op) {
            case TK_LOR:  return 1;
            case TK_LAND: return 2;
            case TK_PIPE: return 3;
            case TK_CARET: return 4;
            case TK_AMP:  return 5;
            case TK_EQ: case TK_NE: return 6;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_SHL: case TK_SHR: return 8;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            default: return 0;
        }
    }

    inline uint8_t lp_compound_to_binop(uint8_t op) const {
        switch (op) {
            case TK_ADD_ASSIGN: return TK_PLUS;
            case TK_SUB_ASSIGN: return TK_MINUS;
            case TK_MUL_ASSIGN: return TK_STAR;
            case TK_DIV_ASSIGN: return TK_SLASH;
            case TK_MOD_ASSIGN: return TK_PERCENT;
            case TK_SHL_ASSIGN: return TK_SHL;
            case TK_SHR_ASSIGN: return TK_SHR;
            case TK_AND_ASSIGN: return TK_AMP;
            case TK_XOR_ASSIGN: return TK_CARET;
            default:            return TK_PIPE;
        }
    }

    inline uint32_t lp_lit_tid(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & TF_UNSIGNED) != 0u;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0u;
        if (is_l) return is_u ? TID_U64 : ((val > 0x7FFFFFFFFFFFFFFFull && (fl & TF_HEX)) ? TID_U64 : TID_I64);
        if (is_u) return (val > 0xFFFFFFFFull) ? TID_U64 : TID_U32;
        if (val <= 0x7FFFFFFFull) return TID_I32;
        if (val <= 0xFFFFFFFFull && (fl & TF_HEX)) return TID_U32;
        return (val > 0x7FFFFFFFFFFFFFFFull) ? TID_U64 : TID_I64;
    }

    inline void lp_lval_to_addr(LeanVal v, uint32_t ir_before) {
        LeanType vty = LeanType{v.tid, v.ptr};
        if (!lp_is_scalar(vty)) return;
        if (v.local_slot != 0) {
            a.pos = ir_before;
            a.lea(RAX, RBP, v.local_slot, lp_type_size(vty));
        } else {
            if (!a.try_pop_rax_load(ir_before)) lp_fail(7u);
        }
    }

    GPUCC_NOINLINE uint32_t lp_emit_str_rodata() {
        uint32_t p0 = pos;
        uint32_t total = 0u;
        while (pos < end && lp_kind() == TK_STR) {
            if ((flags[pos] & TF_WIDE) != 0u) { lp_fail(9u); return 0u; }
            device const char* s = src + offs[pos];
            uint32_t l = lens[pos];
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; (void)decode_escape_char(s, i, e); }
                else i++;
                total++;
            }
            pos++;
        }
        uint32_t need = total + 1u;
        if (need > env->rodata_cap) { lp_fail(8u); return 0u; }
        uint32_t roff = tu_alloc_rodata(*env, need, 1u);
        if (roff + need > env->rodata_cap || (roff == 0u && env->rodata_size > need)) { lp_fail(8u); return 0u; }
        uint32_t w = 0u;
        uint32_t p = p0;
        while (p < pos) {
            device const char* s = src + offs[p];
            uint32_t l = lens[p];
            uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : int(uchar(s[i++]));
                env->rodata[roff + w++] = uint8_t(ch);
            }
            p++;
        }
        env->rodata[roff + w] = 0u;
        return roff;
    }

    inline bool lp_try_skip_pure_call_args() {
        if (lp_kind() != TK_LPAREN) return false;
        uint32_t q = pos + 1u;
        int pd = 1;
        while (q < end && pd > 0) {
            uint8_t tk = kinds[q];
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { pd--; if (pd == 0) { pos = q + 1u; return true; } }
            else if (tk == TK_INC || tk == TK_DEC || tk == TK_LBRACE ||
                     (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) return false;
            else if (tk == TK_IDENT && q + 1u < end && kinds[q + 1u] == TK_LPAREN) return false;
            q++;
        }
        return false;
    }

    GPUCC_NOINLINE LeanType lp_emit_binop(uint8_t op, LeanType lt, LeanType rt) {
        if (lt.ptr > 0u || rt.ptr > 0u) {
            if (op >= TK_LT && op <= TK_NE) {
                a.cmp_rr64(RCX, RAX);
                uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                             (op == TK_LT) ? CC_B : (op == TK_LE) ? CC_BE :
                             (op == TK_GT) ? CC_A : CC_AE;
                a.setcc(cc, RAX);
                return LeanType{TID_I32, 0u};
            }
            if (lt.ptr > 0u && rt.ptr == 0u && (op == TK_PLUS || op == TK_MINUS)) {
                uint32_t esz = lp_elem_size(lt);
                if (!lp_is_unsigned(rt) && lp_type_size(rt) < 8u) a.movsxd_rr(RAX, RAX);
                if (esz == 8u) a.shl_i64(RAX, 3u);
                else if (esz == 4u) a.shl_i64(RAX, 2u);
                else if (esz == 2u) a.shl_i64(RAX, 1u);
                else if (esz > 1u) a.imul_rri64(RAX, RAX, int32_t(esz));
                if (op == TK_PLUS) a.add_rr64(RAX, RCX);
                else { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                return lt;
            }
            if (lt.ptr == 0u && rt.ptr > 0u && op == TK_PLUS) {
                uint32_t esz = lp_elem_size(rt);
                if (!lp_is_unsigned(lt) && lp_type_size(lt) < 8u) a.movsxd_rr(RCX, RCX);
                if (esz == 8u) a.shl_i64(RCX, 3u);
                else if (esz == 4u) a.shl_i64(RCX, 2u);
                else if (esz == 2u) a.shl_i64(RCX, 1u);
                else if (esz > 1u) a.imul_rri64(RCX, RCX, int32_t(esz));
                a.add_rr64(RAX, RCX);
                return rt;
            }
            if (lt.ptr > 0u && rt.ptr > 0u && op == TK_MINUS) {
                uint32_t esz = lp_elem_size(lt);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                if (esz > 1u) { a.mov_ri64(RCX, esz); a.cqo(); a.idiv64(RCX); }
                return LeanType{TID_I64, 0u};
            }
            lp_fail(14u);
            return LeanType{TID_I32, 0u};
        }
        if (!lp_is_int(lt) || !lp_is_int(rt)) { lp_fail(14u); return LeanType{TID_I32, 0u}; }
        if (op == TK_SHL || op == TK_SHR) {
            LeanType pt = lp_int_promote(lt);
            a.mov_rr64(RDX, RAX);
            a.mov_rr64(RAX, RCX);
            lp_emit_cast(lt, pt);
            a.mov_rr64(RCX, RDX);
            bool is64 = (lp_type_size(pt) == 8u);
            bool isu  = lp_is_unsigned(pt);
            if (op == TK_SHL) {
                if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX);
            } else {
                if (is64) { if (isu) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else      { if (isu) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return pt;
        }
        LeanType ct = lp_usual_arith(lt, rt);
        bool is64 = (lp_type_size(ct) == 8u);
        bool isu  = lp_is_unsigned(ct);
        if (is64) {
            if (!lp_is_unsigned(lt) && lp_type_size(lt) < 8u) a.movsxd_rr(RCX, RCX);
            if (!lp_is_unsigned(rt) && lp_type_size(rt) < 8u) a.movsxd_rr(RAX, RAX);
        }
        if (op == TK_PLUS) {
            if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_MINUS) {
            if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
            else      { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_STAR) {
            if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            a.mov_rr64(R8, RAX);
            a.mov_rr64(RAX, RCX);
            if (is64) {
                if (isu) { a.xor_rr32(RDX, RDX); a.div64(R8); }
                else     { a.cqo(); a.idiv64(R8); }
            } else {
                if (isu) { a.xor_rr32(RDX, RDX); a.div32(R8); }
                else     { a.cdq(); a.idiv32(R8); }
            }
            if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
            if (!is64 && !isu) a.movsxd_rr(RAX, RAX);
            return ct;
        }
        if (op == TK_AMP) {
            if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!isu) a.movsxd_rr(RAX, RAX); }
            return ct;
        }
        if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
        uint8_t cc = (op == TK_EQ) ? CC_E : (op == TK_NE) ? CC_NE :
                     (op == TK_LT) ? (isu ? CC_B : CC_L) :
                     (op == TK_LE) ? (isu ? CC_BE : CC_LE) :
                     (op == TK_GT) ? (isu ? CC_A : CC_G) : (isu ? CC_AE : CC_GE);
        a.setcc(cc, RAX);
        return LeanType{TID_I32, 0u};
    }

    GPUCC_NOINLINE void lp_finish_call() {
        if (call_sp == 0u) { lp_fail(11u); return; }
        threadgroup LeanCallFrame& cf = tg->call_stk[--call_sp];
        TypeRec ft = env->types[cf.fn_tid];
        LeanType rty = lp_norm_tid(ft.base);
        uint32_t nargs = cf.nargs;
        if (bail || (!ft.is_variadic && nargs != ft.members_count) ||
            (ft.is_variadic && nargs < ft.members_count)) {
            lp_fail(11u);
            return;
        }

        if (IsArm64Darwin) {
            uint8_t a64_gp[8] = {
                uint8_t(FC_A64_PHYS | 0u), uint8_t(FC_A64_PHYS | 1u),
                uint8_t(FC_A64_PHYS | 2u), uint8_t(FC_A64_PHYS | 3u),
                uint8_t(FC_A64_PHYS | 4u), uint8_t(FC_A64_PHYS | 5u),
                uint8_t(FC_A64_PHYS | 6u), uint8_t(FC_A64_PHYS | 7u)
            };
            bool on_stack[LEAN_MAX_ARGS];
            uint8_t reg_idx[LEAN_MAX_ARGS];
            int gp_idx = 0, stk_qwords = 0;
            for (uint32_t i = 0u; i < nargs; i++) {
                bool is_va = (ft.is_variadic != 0u) && (i >= ft.members_count);
                if (is_va || gp_idx >= 8) {
                    on_stack[i] = true;
                    reg_idx[i] = 0u;
                    stk_qwords++;
                } else {
                    on_stack[i] = false;
                    reg_idx[i] = uint8_t(gp_idx++);
                }
            }
            int32_t stk_bytes = (stk_qwords * 8 + 15) & ~15;
            if (stk_bytes > 0) {
                a.sub_ri64(RSP, stk_bytes);
                int32_t soff = 0;
                for (uint32_t i = 0u; i < nargs; i++) {
                    if (!on_stack[i]) continue;
                    a.mov_rm64(RAX, RBP, cf.arg_slots[i]);
                    a.mark_last_no_promote();
                    a.mov_mr64(RSP, soff, RAX);
                    soff += 8;
                }
            }
            bool rev = (stk_bytes == 0 && cf.direct_sid != UINT32_MAX && nargs > 0u);
            for (uint32_t k = 0u; k < nargs; k++) {
                uint32_t i = rev ? (nargs - 1u - k) : k;
                if (on_stack[i]) continue;
                a.mov_rm64(a64_gp[reg_idx[i]], RBP, cf.arg_slots[i]);
                a.mark_last_no_promote();
            }
            if (cf.direct_sid != UINT32_MAX) {
                a.call_sym(cf.direct_sid);
            } else {
                a.mov_rm64(R10, RBP, cf.fn_slot);
                a.mark_last_no_promote();
                a.call_r64(R10);
            }
            if (stk_bytes > 0) a.add_ri64(RSP, stk_bytes);
        } else {
            uint8_t gp_regs[6] = {RDI, RSI, RDX, RCX, R8, R9};
            int nstk = (nargs > 6u) ? int(nargs - 6u) : 0;
            int stk_bytes = ((nstk * 8) + 15) & ~15;
            a.mov_rr64(R11, RSP);
            a.sub_ri64(RSP, 16);
            a.and_ri64(RSP, -16);
            a.mov_mr64(RSP, 0, R11);
            if (stk_bytes > 0) {
                a.sub_ri64(RSP, stk_bytes);
                for (int i = 0; i < nstk; i++) {
                    a.mov_rm64(RAX, RBP, cf.arg_slots[6 + i]);
                    a.mark_last_no_promote();
                    a.mov_mr64(RSP, i * 8, RAX);
                }
            }
            int ngp = (nargs < 6u) ? int(nargs) : 6;
            for (int i = 0; i < ngp; i++) {
                a.mov_rm64(gp_regs[i], RBP, cf.arg_slots[i]);
                a.mark_last_no_promote();
            }
            if (ft.is_variadic) a.xor_rr32(RAX, RAX);
            if (cf.direct_sid != UINT32_MAX) {
                a.call_sym(cf.direct_sid);
            } else {
                a.mov_rm64(R11, RBP, cf.fn_slot);
                a.mark_last_no_promote();
                a.call_r64(R11);
            }
            if (stk_bytes > 0) a.add_ri64(RSP, stk_bytes);
            a.mov_rm64(RSP, RSP, 0);
        }

        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) {
            TypeRec rt = env->types[rty.tid];
            if (rt.size == 1u) { if (rt.is_unsigned || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
            else if (rt.size == 2u) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
            else if (rt.size == 4u) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        }
        lp_val_push(rty, 0u, 0);
    }

    inline void lp_begin_call(uint32_t fn_tid, uint32_t direct_sid) {
        if (fn_tid >= env->max_types || call_sp >= LEAN_MAX_CALL_DEPTH) { lp_fail(11u); return; }
        TypeRec ft = env->types[fn_tid];
        if (ft.kind != TY_FUNC || ft.members_count > LEAN_MAX_ARGS) { lp_fail(11u); return; }
        LeanType rty = lp_norm_tid(ft.base);
        if (bail || (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID && !lp_is_scalar(rty))) {
            lp_fail(11u);
            return;
        }
        int32_t fn_slot = 0;
        if (direct_sid == UINT32_MAX) {
            fn_slot = lp_alloc_stack(8u, 8u);
            a.mov_mr64(RBP, fn_slot, RAX);
            a.mark_last_no_promote();
        }
        lp_expect(TK_LPAREN);
        if (bail) return;
        threadgroup LeanCallFrame& cf = tg->call_stk[call_sp++];
        cf.fn_tid = fn_tid;
        cf.direct_sid = direct_sid;
        cf.nargs = 0u;
        cf.fn_slot = fn_slot;
        if (lp_match_tk(TK_RPAREN)) {
            lp_finish_call();
        } else {
            lp_vm_push(LeanVmFrame{LP_CALL, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
            lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
        }
    }

    GPUCC_NOINLINE void lp_run_vm() {
        uint32_t vm_iters = 0u;
        while (vm_sp > 0u && !bail) {
            if (++vm_iters > 32768u || a.pos + 64u >= a.cap) { lp_fail(8u); break; }
            LeanVmFrame fr = tg->vm_stk[--vm_sp];

            switch (fr.kind) {
            case LP_STMT: {
                if (fr.phase == 0u) {
                    bool stmt_done = false;
                    while (!bail && pos < end) {
                        while (lp_kind() == TK_EXTENSION) pos++;
                        uint8_t k0 = lp_kind();
                        if (k0 == TK_IDENT && lp_kind(1u) == TK_COLON) {
                            if (nlbl >= LEAN_MAX_LABELS) { lp_fail(8u); break; }
                            wb->lbl_nh[nlbl]  = vals[pos];
                            wb->lbl_pos[nlbl] = a.pos;
                            nlbl++;
                            pos += 2u;
                            if (lp_kind() == TK_RBRACE) { stmt_done = true; break; }
                            continue;
                        }
                        if (k0 == TK_CASE) {
                            if (!in_switch || nsw_cases >= LEAN_MAX_CASES) { lp_fail(9u); break; }
                            pos++;
                            int64_t cv = 0ll;
                            bool neg = lp_match_tk(TK_MINUS);
                            uint8_t ck = lp_kind();
                            if (ck == TK_INT || ck == TK_CHAR) {
                                cv = int64_t(vals[pos]);
                                pos++;
                            } else if (ck == TK_IDENT) {
                                int32_t sid = lp_find_sym_cached(vals[pos], src + offs[pos], lens[pos]);
                                if (sid < 0 || env->syms[sid].kind != SYM_ENUMVAL) { lp_fail(9u); break; }
                                cv = env->syms[sid].val;
                                pos++;
                            } else {
                                lp_fail(9u); break;
                            }
                            if (neg) cv = -cv;
                            if (lp_kind() != TK_COLON) { lp_fail(9u); break; }
                            pos++;
                            wb->sw_cases[nsw_cases++] = LeanCase{cv, a.pos, 0u};
                            if (lp_kind() == TK_RBRACE) { stmt_done = true; break; }
                            continue;
                        }
                        if (k0 == TK_DEFAULT) {
                            if (!in_switch) { lp_fail(9u); break; }
                            pos++;
                            lp_expect(TK_COLON);
                            sw_def_pos = int32_t(a.pos);
                            if (lp_kind() == TK_RBRACE) { stmt_done = true; break; }
                            continue;
                        }
                        break;
                    }
                    if (bail || stmt_done) break;
                    uint8_t k = lp_kind();
                    if (k == TK_SEMI) { pos++; break; }
                    if (k == TK_LBRACE) {
                        pos++;
                        if (sdep >= LEAN_MAX_SCOPES) { lp_fail(8u); break; }
                        wb->sbase[sdep++] = nloc;
                        lp_vm_push(LeanVmFrame{LP_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        break;
                    }
                    if (k == TK_GOTO) {
                        pos++;
                        if (lp_kind() != TK_IDENT) { lp_fail(9u); break; }
                        if (ngoto >= LEAN_MAX_GOTOS) { lp_fail(8u); break; }
                        wb->goto_nh[ngoto] = vals[pos];
                        pos++;
                        lp_expect(TK_SEMI);
                        wb->goto_ir[ngoto++] = a.jmp_rel32();
                        break;
                    }
                    if (k == TK_RETURN) {
                        pos++;
                        if (lp_kind() == TK_SEMI) {
                            pos++;
                            if (nret >= LEAN_MAX_PATCHES) { lp_fail(8u); break; }
                            wb->ret_p[nret++] = a.jmp_rel32();
                        } else {
                            lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_RETURN, 0u, 0u, 0u, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        }
                        break;
                    }
                    if (k == TK_IF) {
                        pos++;
                        lp_expect(TK_LPAREN);
                        if (bail) break;
                        // Bail on compile-time dead-branch guard patterns (`expr & 0`, `0 & expr`,
                        // `0 && expr`, `expr && 0`, `nonzero || expr`, `expr || nonzero`) so the
                        // full parser's constant-condition pruner eliminates unreachable calls
                        // (e.g. Linux `!IS_DAX(inode)` when `S_DAX == 0`).
                        {
                            uint32_t cs = pos, ce = pos;
                            int32_t pd = 1;
                            while (ce < end && pd > 0) {
                                uint8_t tk = kinds[ce];
                                if (tk == TK_LPAREN) pd++;
                                else if (tk == TK_RPAREN) { pd--; if (pd == 0) break; }
                                ce++;
                            }
                            for (uint32_t p = cs; p < ce; p++) {
                                uint8_t pk = kinds[p];
                                if (pk == TK_AMP) {
                                    if ((p + 1u < ce && kinds[p + 1u] == TK_INT && vals[p + 1u] == 0ull) ||
                                        (p > cs && kinds[p - 1u] == TK_INT && vals[p - 1u] == 0ull)) {
                                        lp_fail(15u); break;
                                    }
                                } else if (pk == TK_LAND) {
                                    if ((p + 1u < ce && kinds[p + 1u] == TK_INT && vals[p + 1u] == 0ull) ||
                                        (p > cs && kinds[p - 1u] == TK_INT && vals[p - 1u] == 0ull)) {
                                        lp_fail(15u); break;
                                    }
                                } else if (pk == TK_LOR) {
                                    if ((p + 1u < ce && kinds[p + 1u] == TK_INT && vals[p + 1u] != 0ull) ||
                                        (p > cs && kinds[p - 1u] == TK_INT && vals[p - 1u] != 0ull)) {
                                        lp_fail(15u); break;
                                    }
                                }
                            }
                            if (bail) break;
                        }
                        lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_IF, 0u, rt_ops, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        break;
                    }
                    if (k == TK_DO) {
                        pos++;
                        if (ldep >= LEAN_MAX_LOOPS) { lp_fail(8u); break; }
                        uint32_t top = a.pos;
                        uint32_t bs = nbrk, cs = ncnt;
                        wb->loops[ldep++] = LeanLoop{bs, cs, 0u, {0u, 0u, 0u}};
                        lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_DO, 0u, top, bs, cs, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        break;
                    }
                    if (k == TK_WHILE) {
                        pos++;
                        lp_expect(TK_LPAREN);
                        if (bail) break;
                        uint32_t top = a.pos;
                        lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_WHILE, 0u, top, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        break;
                    }
                    if (k == TK_FOR) {
                        pos++;
                        lp_expect(TK_LPAREN);
                        if (bail || sdep >= LEAN_MAX_SCOPES || ldep >= LEAN_MAX_LOOPS) { lp_fail(8u); break; }
                        wb->sbase[sdep++] = nloc;
                        if (lp_kind() == TK_SEMI) {
                            pos++;
                            lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_FOR, 0u, 0u, 0u, 0u, 0u, 0});
                        } else if (lp_is_type_start()) {
                            lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_FOR, 0u, 0u, 0u, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_DECL, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        } else {
                            lp_vm_push(LeanVmFrame{LP_STMT, 10u, TK_FOR, 0u, 0u, 0u, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        }
                        break;
                    }
                    if (k == TK_SWITCH) {
                        if (in_switch || ldep >= LEAN_MAX_LOOPS) { lp_fail(9u); break; }
                        pos++;
                        lp_expect(TK_LPAREN);
                        if (bail) break;
                        lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_SWITCH, 0u, rt_ops, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        break;
                    }
                    if (k == TK_BREAK) {
                        pos++; lp_expect(TK_SEMI);
                        if (ldep == 0u || nbrk >= LEAN_MAX_PATCHES) { lp_fail(8u); break; }
                        wb->brk_p[nbrk++] = a.jmp_rel32();
                        break;
                    }
                    if (k == TK_CONTINUE) {
                        pos++; lp_expect(TK_SEMI);
                        bool found_loop = false;
                        for (int32_t li = int32_t(ldep) - 1; li >= 0; li--) {
                            if (!wb->loops[li].is_sw) { found_loop = true; break; }
                        }
                        if (!found_loop || ncnt >= LEAN_MAX_PATCHES) { lp_fail(8u); break; }
                        wb->cnt_p[ncnt++] = a.jmp_rel32();
                        break;
                    }
                    if (k == TK_ASM) { lp_fail(9u); break; }
                    if (lp_is_type_start()) { lp_fail(6u); break; }
                    lp_vm_push(LeanVmFrame{LP_STMT, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    break;
                }
                // Statement continuations
                if (fr.op == 0u) {
                    (void)lp_val_pop();
                    lp_expect(TK_SEMI);
                } else if (fr.op == TK_RETURN) {
                    LeanVal v = lp_val_pop();
                    LeanType vty = LeanType{v.tid, v.ptr};
                    if (ret_ty.ptr > 0u || env->types[ret_ty.tid].kind != TY_VOID) {
                        if (!lp_is_scalar(vty)) { lp_fail(5u); break; }
                        lp_emit_cast(vty, ret_ty);
                    }
                    lp_expect(TK_SEMI);
                    if (nret >= LEAN_MAX_PATCHES) { lp_fail(8u); break; }
                    wb->ret_p[nret++] = a.jmp_rel32();
                } else if (fr.op == TK_IF) {
                    if (fr.phase == 1u) {
                        LeanVal cv = lp_val_pop();
                        lp_expect(TK_RPAREN);
                        if (bail) break;
                        if (rt_ops == fr.u0) { lp_fail(15u); break; }
                        uint32_t jf = lp_emit_branch_cond(LeanType{cv.tid, cv.ptr}, true);
                        lp_vm_push(LeanVmFrame{LP_STMT, 2u, TK_IF, 0u, jf, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (fr.phase == 2u) {
                        if (lp_match_tk(TK_ELSE)) {
                            uint32_t je = a.jmp_rel32();
                            a.patch_branch(fr.u0, a.pos);
                            lp_vm_push(LeanVmFrame{LP_STMT, 3u, TK_IF, 0u, je, 0u, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        } else {
                            a.patch_branch(fr.u0, a.pos);
                        }
                    } else {
                        a.patch_branch(fr.u0, a.pos);
                    }
                } else if (fr.op == TK_DO) {
                    if (fr.phase == 1u) {
                        ldep--;
                        uint32_t cpos = a.pos;
                        for (uint32_t i = fr.u2; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cpos);
                        ncnt = fr.u2;
                        lp_expect(TK_WHILE);
                        lp_expect(TK_LPAREN);
                        if (bail) break;
                        uint32_t c_ir = a.pos;
                        lp_vm_push(LeanVmFrame{LP_STMT, 2u, TK_DO, 0u, fr.u0, fr.u1, c_ir, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        LeanVal cv = lp_val_pop();
                        lp_expect(TK_RPAREN);
                        lp_expect(TK_SEMI);
                        if (bail) break;
                        int64_t imm_c = 0ll;
                        if (a.try_get_single_imm(fr.u2, imm_c) && imm_c == 0ll) {
                            a.pos = fr.u2;
                        } else {
                            uint32_t jt = lp_emit_branch_cond(LeanType{cv.tid, cv.ptr}, false);
                            a.patch_branch(jt, fr.u0);
                        }
                        uint32_t ex = a.pos;
                        for (uint32_t i = fr.u1; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
                        nbrk = fr.u1;
                    }
                } else if (fr.op == TK_WHILE) {
                    if (fr.phase == 1u) {
                        LeanVal cv = lp_val_pop();
                        lp_expect(TK_RPAREN);
                        if (bail || ldep >= LEAN_MAX_LOOPS) { lp_fail(8u); break; }
                        uint32_t jf = lp_emit_branch_cond(LeanType{cv.tid, cv.ptr}, true);
                        uint32_t bs = nbrk, cs = ncnt;
                        wb->loops[ldep++] = LeanLoop{bs, cs, 0u, {0u, 0u, 0u}};
                        lp_vm_push(LeanVmFrame{LP_STMT, 2u, TK_WHILE, 0u, fr.u0, jf, bs, cs, 0});
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        ldep--;
                        for (uint32_t i = fr.u3; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], fr.u0);
                        ncnt = fr.u3;
                        uint32_t jb = a.jmp_rel32();
                        a.patch_branch(jb, fr.u0);
                        uint32_t ex = a.pos;
                        a.patch_branch(fr.u1, ex);
                        for (uint32_t i = fr.u2; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
                        nbrk = fr.u2;
                    }
                } else if (fr.op == TK_FOR) {
                    if (fr.phase == 10u) {
                        (void)lp_val_pop();
                        lp_expect(TK_SEMI);
                        if (!bail) lp_vm_push(LeanVmFrame{LP_STMT, 1u, TK_FOR, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (fr.phase == 1u) {
                        uint32_t cond_pos = a.pos;
                        if (lp_kind() != TK_SEMI) {
                            lp_vm_push(LeanVmFrame{LP_STMT, 2u, TK_FOR, 0u, cond_pos, 0u, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        } else {
                            pos++;
                            lp_vm_push(LeanVmFrame{LP_STMT, 3u, TK_FOR, 0u, cond_pos, UINT32_MAX, 0u, 0u, 0});
                        }
                    } else if (fr.phase == 2u) {
                        LeanVal cv = lp_val_pop();
                        uint32_t jf = lp_emit_branch_cond(LeanType{cv.tid, cv.ptr}, true);
                        lp_expect(TK_SEMI);
                        if (!bail) lp_vm_push(LeanVmFrame{LP_STMT, 3u, TK_FOR, 0u, fr.u0, jf, 0u, 0u, 0});
                    } else if (fr.phase == 3u) {
                        uint32_t inc_tok = pos;
                        if (lp_kind() != TK_RPAREN) {
                            int pd = 0;
                            while (pos < end) {
                                uint8_t tk = lp_kind();
                                if (tk == TK_LPAREN) pd++;
                                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                                pos++;
                            }
                        }
                        uint32_t inc_end = pos;
                        lp_expect(TK_RPAREN);
                        if (bail || ldep >= LEAN_MAX_LOOPS) { lp_fail(8u); break; }
                        wb->loops[ldep++] = LeanLoop{nbrk, ncnt, 0u, {0u, 0u, 0u}};
                        lp_vm_push(LeanVmFrame{LP_STMT, 4u, TK_FOR, 0u, fr.u0, fr.u1, inc_tok, inc_end, 0});
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (fr.phase == 4u) {
                        LeanLoop lp = wb->loops[--ldep];
                        uint32_t bs = lp.brk_s, cs = lp.cnt_s;
                        uint32_t cont_pos = a.pos;
                        for (uint32_t i = cs; i < ncnt; i++) a.patch_branch(wb->cnt_p[i], cont_pos);
                        ncnt = cs;
                        if (fr.u2 < fr.u3) {
                            uint32_t save_p = pos, save_e = end;
                            pos = fr.u2; end = fr.u3;
                            lp_vm_push(LeanVmFrame{LP_STMT, 5u, TK_FOR, 0u, fr.u0, fr.u1, save_p, save_e, int32_t(bs)});
                            lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        } else {
                            uint32_t jb = a.jmp_rel32();
                            a.patch_branch(jb, fr.u0);
                            uint32_t ex = a.pos;
                            if (fr.u1 != UINT32_MAX) a.patch_branch(fr.u1, ex);
                            for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
                            nbrk = bs;
                            lp_pop_locals(wb->sbase[--sdep]);
                        }
                    } else { // phase 5
                        (void)lp_val_pop();
                        if (pos != end) { lp_fail(2u); break; }
                        pos = fr.u2; end = fr.u3;
                        uint32_t jb = a.jmp_rel32();
                        a.patch_branch(jb, fr.u0);
                        uint32_t ex = a.pos;
                        if (fr.u1 != UINT32_MAX) a.patch_branch(fr.u1, ex);
                        uint32_t bs = uint32_t(fr.i0);
                        for (uint32_t i = bs; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
                        nbrk = bs;
                        lp_pop_locals(wb->sbase[--sdep]);
                    }
                } else if (fr.op == TK_SWITCH) {
                    if (fr.phase == 1u) {
                        LeanVal sv = lp_val_pop();
                        lp_expect(TK_RPAREN);
                        LeanType sty = LeanType{sv.tid, sv.ptr};
                        if (bail || !lp_is_int(sty) || rt_ops == fr.u0) { lp_fail(9u); break; }
                        uint8_t sw_u32 = (lp_is_unsigned(sty) && lp_type_size(sty) == 4u) ? 1u : 0u;
                        int32_t sw_slot = lp_alloc_stack(8u, 8u);
                        lp_emit_cast(sty, LeanType{TID_I64, 0u});
                        a.mov_mr64(RBP, sw_slot, RAX);
                        uint32_t j_disp = a.jmp_rel32();
                        uint32_t bs = nbrk;
                        wb->loops[ldep++] = LeanLoop{bs, ncnt, 1u, {0u, 0u, 0u}};
                        in_switch = true;
                        nsw_cases = 0u;
                        sw_def_pos = -1;
                        lp_vm_push(LeanVmFrame{LP_STMT, 2u, TK_SWITCH, sw_u32, j_disp, bs, 0u, 0u, sw_slot});
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        in_switch = false;
                        ldep--;
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(fr.u0, a.pos);
                        a.mov_rm64(RAX, RBP, fr.i0);
                        for (uint32_t c = 0u; c < nsw_cases; c++) {
                            int64_t cv = wb->sw_cases[c].val;
                            if (fr.flag != 0u) cv = int64_t(uint64_t(uint32_t(cv)));
                            if (cv >= -2147483648ll && cv <= 2147483647ll) {
                                a.cmp_ri64(RAX, int32_t(cv));
                            } else {
                                a.mov_ri64(RCX, uint64_t(cv));
                                a.cmp_rr64(RAX, RCX);
                            }
                            uint32_t jm = a.jcc_rel32(CC_E);
                            a.patch_branch(jm, wb->sw_cases[c].pos);
                        }
                        if (sw_def_pos >= 0) {
                            uint32_t jd = a.jmp_rel32();
                            a.patch_branch(jd, uint32_t(sw_def_pos));
                        }
                        uint32_t ex = a.pos;
                        a.patch_branch(j_end, ex);
                        for (uint32_t i = fr.u1; i < nbrk; i++) a.patch_branch(wb->brk_p[i], ex);
                        nbrk = fr.u1;
                    }
                }
                break;
            }

            case LP_BLOCK: {
                while (lp_kind() == TK_EXTENSION) pos++;
                if (pos >= end || lp_kind() == TK_RBRACE) {
                    lp_expect(TK_RBRACE);
                    lp_pop_locals(wb->sbase[--sdep]);
                } else {
                    lp_vm_push(LeanVmFrame{LP_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    if (lp_is_type_start()) {
                        lp_vm_push(LeanVmFrame{LP_DECL, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    }
                }
                break;
            }

            case LP_DECL: {
                if (fr.phase == 0u) {
                    LeanType base_ty = lp_parse_base_type(false);
                    if (bail) break;
                    lp_vm_push(LeanVmFrame{LP_DECL, 1u, 0u, base_ty.ptr, base_ty.tid, 0u, 0u, 0u, 0});
                } else if (fr.phase == 1u) {
                    LeanType dty = LeanType{fr.u0, fr.flag};
                    while (lp_kind() == TK_STAR) {
                        pos++; dty.ptr++;
                        while (lp_kind() == TK_CONST || lp_kind() == TK_VOLATILE || lp_kind() == TK_RESTRICT) pos++;
                    }
                    if (dty.ptr > 4u || lp_kind() != TK_IDENT) { lp_fail(6u); break; }
                    uint64_t nh = vals[pos];
                    pos++;
                    lp_skip_attrs();
                    uint8_t is_arr = 0u;
                    uint32_t alloc_sz = 8u, alloc_al = 8u;
                    if (lp_kind() == TK_LBRACK) {
                        pos++;
                        if (lp_kind() != TK_INT || lp_kind(1u) != TK_RBRACK) { lp_fail(6u); break; }
                        uint64_t arr_n = vals[pos];
                        pos += 2u;
                        if (arr_n == 0ull || arr_n > 256ull || lp_kind() == TK_LBRACK) { lp_fail(6u); break; }
                        uint32_t esz = lp_type_size(dty);
                        if (esz == 0u || esz > 64u) { lp_fail(6u); break; }
                        alloc_sz = uint32_t(arr_n) * esz;
                        alloc_al = (alloc_sz >= 16u) ? 16u : 8u;
                        is_arr = 1u;
                    } else if (!lp_is_scalar(dty)) {
                        TypeRec st = env->types[dty.tid];
                        if (st.kind == TY_ARRAY || st.size == 0u || st.size > 512u) { lp_fail(6u); break; }
                        alloc_sz = st.size;
                        alloc_al = st.align ? st.align : 8u;
                    } else {
                        alloc_sz = lp_type_size(dty);
                        if (alloc_sz == 0u) { lp_fail(6u); break; }
                    }
                    lp_skip_attrs();
                    if (nloc >= LEAN_MAX_LOCALS) { lp_fail(6u); break; }
                    int32_t slot = lp_alloc_stack(alloc_sz, alloc_al);
                    lp_add_local(nh, dty, slot, alloc_sz, is_arr);
                    if (lp_match_tk(TK_ASSIGN)) {
                        if (lp_kind() == TK_LBRACE) {
                            if (alloc_sz <= 256u &&
                                ((lp_kind(1u) == TK_RBRACE) ||
                                 (lp_kind(1u) == TK_INT && vals[pos + 1u] == 0ull &&
                                  (lp_kind(2u) == TK_RBRACE || (lp_kind(2u) == TK_COMMA && lp_kind(3u) == TK_RBRACE))))) {
                                pos++;
                                if (lp_kind() == TK_INT) pos++;
                                lp_match_tk(TK_COMMA);
                                lp_expect(TK_RBRACE);
                                uint32_t zsz = (alloc_sz + 7u) & ~7u;
                                a.xor_rr32(RAX, RAX);
                                for (uint32_t zo = 0u; zo < zsz; zo += 8u) a.mov_mr64(RBP, slot + int32_t(zo), RAX);
                            } else {
                                lp_fail(6u); break;
                            }
                            if (lp_match_tk(TK_COMMA)) {
                                lp_vm_push(LeanVmFrame{LP_DECL, 1u, 0u, fr.flag, fr.u0, 0u, 0u, 0u, 0});
                            } else {
                                lp_expect(TK_SEMI);
                            }
                        } else {
                            if (is_arr || !lp_is_scalar(dty)) { lp_fail(6u); break; }
                            lp_vm_push(LeanVmFrame{LP_DECL, 2u, dty.ptr, fr.flag, fr.u0, dty.tid, 0u, 0u, slot});
                            lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                        }
                    } else {
                        if (lp_match_tk(TK_COMMA)) {
                            lp_vm_push(LeanVmFrame{LP_DECL, 1u, 0u, fr.flag, fr.u0, 0u, 0u, 0u, 0});
                        } else {
                            lp_expect(TK_SEMI);
                        }
                    }
                } else { // phase 2
                    LeanVal iv = lp_val_pop();
                    LeanType dty = LeanType{fr.u1, fr.op};
                    LeanType ivty = LeanType{iv.tid, iv.ptr};
                    if (!lp_is_scalar(ivty)) { lp_fail(6u); break; }
                    lp_emit_cast(ivty, dty);
                    lp_emit_store(dty, RBP, fr.i0);
                    if (lp_match_tk(TK_COMMA)) {
                        lp_vm_push(LeanVmFrame{LP_DECL, 1u, 0u, fr.flag, fr.u0, 0u, 0u, 0u, 0});
                    } else {
                        lp_expect(TK_SEMI);
                    }
                }
                break;
            }

            case LP_EXPR: {
                if (fr.phase == 0u) {
                    lp_vm_push(LeanVmFrame{LP_EXPR, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else {
                    if (lp_match_tk(TK_COMMA)) {
                        (void)lp_val_pop();
                        lp_vm_push(LeanVmFrame{LP_EXPR, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (fr.flag != 0u && val_sp > 0u) {
                        tg->val_stk[val_sp - 1u].is_lval = 0u;
                        tg->val_stk[val_sp - 1u].local_slot = 0;
                    }
                }
                break;
            }

            case LP_ASSIGN: {
                if (fr.phase == 0u) {
                    uint32_t ir0 = a.pos;
                    lp_vm_push(LeanVmFrame{LP_ASSIGN, 1u, 0u, 0u, ir0, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else if (fr.phase == 1u) {
                    uint8_t op = lp_kind();
                    if (op < TK_ASSIGN || op > TK_OR_ASSIGN) break; // leave lhs on val_stk
                    LeanVal lhs = lp_val_pop();
                    LeanType lty = LeanType{lhs.tid, lhs.ptr};
                    if (!lhs.is_lval || !lp_is_scalar(lty)) { lp_fail(7u); break; }
                    pos++;
                    if (lhs.local_slot != 0 && op == TK_ASSIGN) {
                        a.pos = fr.u0;
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 2u, op, lty.ptr, lty.tid, 0u, 0u, 0u, lhs.local_slot});
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (lhs.local_slot != 0) {
                        a.pos = fr.u0;
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 4u, op, lty.ptr, lty.tid, 0u, 0u, 0u, lhs.local_slot});
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        lp_lval_to_addr(lhs, fr.u0);
                        if (bail) break;
                        a.push(RAX);
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 3u, op, lty.ptr, lty.tid, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    }
                } else if (fr.phase == 2u) {
                    LeanVal rhs = lp_val_pop();
                    LeanType lty = LeanType{fr.u0, fr.flag};
                    LeanType rty = LeanType{rhs.tid, rhs.ptr};
                    if (!lp_is_scalar(rty)) { lp_fail(7u); break; }
                    lp_emit_cast(rty, lty);
                    lp_emit_store(lty, RBP, fr.i0);
                    lp_val_push(lty, 0u, 0);
                } else if (fr.phase == 4u) {
                    LeanVal rhs = lp_val_pop();
                    LeanType lty = LeanType{fr.u0, fr.flag};
                    LeanType rty = LeanType{rhs.tid, rhs.ptr};
                    if (!lp_is_scalar(rty)) { lp_fail(7u); break; }
                    uint8_t bop = lp_compound_to_binop(fr.op);
                    a.mov_rr64(R9, RAX);
                    lp_emit_load(lty, RBP, fr.i0);
                    a.mov_rr64(RCX, RAX);
                    a.mov_rr64(RAX, R9);
                    LeanType res = lp_emit_binop(bop, lty, rty);
                    lp_emit_cast(res, lty);
                    lp_emit_store(lty, RBP, fr.i0);
                    lp_val_push(lty, 0u, 0);
                } else { // phase 3
                    LeanVal rhs = lp_val_pop();
                    LeanType lty = LeanType{fr.u0, fr.flag};
                    LeanType rty = LeanType{rhs.tid, rhs.ptr};
                    if (!lp_is_scalar(rty)) { lp_fail(7u); break; }
                    if (fr.op == TK_ASSIGN) {
                        lp_emit_cast(rty, lty);
                        a.pop(RCX);
                        lp_emit_store(lty, RCX, 0);
                    } else {
                        uint8_t bop = lp_compound_to_binop(fr.op);
                        a.mov_rr64(R9, RAX);
                        a.mov_rm64(R10, RSP, 0);
                        lp_emit_load(lty, R10, 0);
                        a.mov_rr64(RCX, RAX);
                        a.mov_rr64(RAX, R9);
                        LeanType res = lp_emit_binop(bop, lty, rty);
                        lp_emit_cast(res, lty);
                        a.pop(RCX);
                        lp_emit_store(lty, RCX, 0);
                    }
                    lp_val_push(lty, 0u, 0);
                }
                break;
            }

            case LP_COND: {
                if (fr.phase == 0u) {
                    lp_vm_push(LeanVmFrame{LP_COND, 1u, 0u, 0u, rt_ops, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_BINOP, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0});
                } else if (fr.phase == 1u) {
                    if (lp_kind() != TK_QUEST) break;
                    LeanVal c = lp_val_pop();
                    if (rt_ops == fr.u0) { lp_fail(15u); break; }
                    pos++;
                    if (lp_kind() == TK_COLON) { lp_fail(15u); break; }
                    uint32_t jf = lp_emit_branch_cond(LeanType{c.tid, c.ptr}, true);
                    lp_vm_push(LeanVmFrame{LP_COND, 2u, 0u, 0u, jf, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else if (fr.phase == 2u) {
                    LeanVal tv = lp_val_pop();
                    lp_expect(TK_COLON);
                    if (bail) break;
                    uint32_t je = a.jmp_rel32();
                    a.patch_branch(fr.u0, a.pos);
                    lp_vm_push(LeanVmFrame{LP_COND, 3u, 0u, tv.ptr, je, tv.tid, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else { // phase 3
                    LeanVal fv = lp_val_pop();
                    LeanType tty = LeanType{fr.u1, fr.flag};
                    LeanType fty = LeanType{fv.tid, fv.ptr};
                    if ((tty.ptr == 0u && env->types[tty.tid].kind != TY_VOID && !lp_is_scalar(tty)) ||
                        (fty.ptr == 0u && env->types[fty.tid].kind != TY_VOID && !lp_is_scalar(fty))) {
                        lp_fail(15u);
                        break;
                    }
                    LeanType rty = (tty.ptr > 0u) ? tty : (fty.ptr > 0u) ? fty :
                                   (env->types[tty.tid].kind == TY_VOID || env->types[fty.tid].kind == TY_VOID)
                                   ? LeanType{TID_VOID, 0u} : lp_usual_arith(tty, fty);
                    if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) lp_emit_cast(fty, rty);
                    if (tty.ptr != rty.ptr || tty.tid != rty.tid) {
                        uint32_t jskip = a.jmp_rel32();
                        a.patch_branch(fr.u0, a.pos);
                        if (rty.ptr == 0u && env->types[rty.tid].kind != TY_VOID) lp_emit_cast(tty, rty);
                        a.patch_branch(jskip, a.pos);
                    } else {
                        a.patch_branch(fr.u0, a.pos);
                    }
                    lp_val_push(rty, 0u, 0);
                }
                break;
            }

            case LP_BINOP: {
                if (fr.phase == 0u) {
                    lp_vm_push(LeanVmFrame{LP_BINOP, 1u, fr.op, 0u, rt_ops, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else if (fr.phase == 1u) {
                    uint8_t op = lp_kind();
                    int prec = lp_binop_prec(op);
                    if (prec == 0 || prec < int(fr.op)) break; // leave lhs on val_stk
                    LeanVal lhs = lp_val_pop();
                    if (op == TK_LAND || op == TK_LOR) {
                        if (rt_ops == fr.u0) { lp_fail(15u); break; }
                        pos++;
                        bool is_and = (op == TK_LAND);
                        uint32_t j_sc = lp_emit_branch_cond(LeanType{lhs.tid, lhs.ptr}, is_and);
                        lp_vm_push(LeanVmFrame{LP_BINOP, 3u, fr.op, uint8_t(is_and ? 1u : 0u), fr.u0, j_sc, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_BINOP, 0u, uint8_t(prec + 1), 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        pos++;
                        a.push(RAX);
                        lp_vm_push(LeanVmFrame{LP_BINOP, 2u, fr.op, op, fr.u0, lhs.tid, uint32_t(lhs.ptr), 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_BINOP, 0u, uint8_t(prec + 1), 0u, 0u, 0u, 0u, 0u, 0});
                    }
                } else if (fr.phase == 2u) {
                    LeanVal rhs = lp_val_pop();
                    a.pop(RCX);
                    LeanType rty = lp_emit_binop(fr.flag, LeanType{fr.u1, uint8_t(fr.u2)}, LeanType{rhs.tid, rhs.ptr});
                    lp_val_push(rty, 0u, 0);
                    lp_vm_push(LeanVmFrame{LP_BINOP, 1u, fr.op, 0u, fr.u0, 0u, 0u, 0u, 0});
                } else { // phase 3 (&& / ||)
                    LeanVal rhs = lp_val_pop();
                    bool is_and = (fr.flag != 0u);
                    uint32_t j_sc2 = lp_emit_branch_cond(LeanType{rhs.tid, rhs.ptr}, is_and);
                    a.mov_ri32(RAX, is_and ? 1u : 0u);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(fr.u1, a.pos);
                    a.patch_branch(j_sc2, a.pos);
                    a.mov_ri32(RAX, is_and ? 0u : 1u);
                    a.patch_branch(j_end, a.pos);
                    lp_val_push(LeanType{TID_I32, 0u}, 0u, 0);
                    lp_vm_push(LeanVmFrame{LP_BINOP, 1u, fr.op, 0u, fr.u0, 0u, 0u, 0u, 0});
                }
                break;
            }

            case LP_ADDR: {
                if (fr.phase == 0u) {
                    uint32_t ir0 = a.pos;
                    lp_vm_push(LeanVmFrame{LP_ADDR, 1u, 0u, 0u, ir0, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else {
                    LeanVal v = lp_val_pop();
                    if (!v.is_lval) { lp_fail(7u); break; }
                    lp_lval_to_addr(v, fr.u0);
                    lp_val_push(LeanType{v.tid, v.ptr}, v.is_lval, v.local_slot);
                }
                break;
            }

            case LP_UNARY: {
                if (fr.phase == 0u) {
                    while (lp_kind() == TK_EXTENSION) pos++;
                    uint8_t k = lp_kind();
                    if (k == TK_LPAREN) {
                        uint32_t save_p = pos;
                        pos++;
                        if (lp_is_type_start()) {
                            LeanType ct = lp_parse_base_type(true);
                            if (!bail && lp_kind() == TK_RPAREN &&
                                (lp_is_scalar(ct) || (ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID))) {
                                pos++;
                                if (lp_kind() == TK_LBRACE) { lp_fail(9u); break; }
                                lp_vm_push(LeanVmFrame{LP_UNARY, 1u, TK_LPAREN, ct.ptr, ct.tid, 0u, 0u, 0u, 0});
                                lp_vm_push(LeanVmFrame{LP_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                                break;
                            }
                            bail = false;
                            bail_reason = 0u;
                        }
                        pos = save_p;
                    }
                    if (k == TK_MINUS || k == TK_PLUS || k == TK_TILDE || k == TK_BANG || k == TK_STAR) {
                        pos++;
                        lp_vm_push(LeanVmFrame{LP_UNARY, 1u, k, 0u, 0u, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (k == TK_AMP) {
                        pos++;
                        lp_vm_push(LeanVmFrame{LP_UNARY, 1u, TK_AMP, 0u, 0u, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else if (k == TK_INC || k == TK_DEC) {
                        pos++;
                        uint32_t ir0 = a.pos;
                        lp_vm_push(LeanVmFrame{LP_UNARY, 1u, k, 0u, ir0, 0u, 0u, 0u, 0});
                        lp_vm_push(LeanVmFrame{LP_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    } else {
                        lp_vm_push(LeanVmFrame{LP_POSTFIX, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    }
                } else {
                    LeanVal v = lp_val_pop();
                    LeanType vty = LeanType{v.tid, v.ptr};
                    if (fr.op == TK_LPAREN) {
                        LeanType ct = LeanType{fr.u0, fr.flag};
                        if (!lp_is_scalar(vty) && !(ct.ptr == 0u && env->types[ct.tid].kind == TY_VOID)) { lp_fail(9u); break; }
                        lp_emit_cast(vty, ct);
                        lp_val_push(ct, 0u, 0);
                    } else if (fr.op == TK_MINUS || fr.op == TK_PLUS || fr.op == TK_TILDE || fr.op == TK_BANG) {
                        if (!lp_is_scalar(vty)) { lp_fail(13u); break; }
                        if (fr.op == TK_BANG) {
                            if (vty.ptr == 0u && lp_type_size(vty) <= 4u) a.test_rr32(RAX, RAX);
                            else a.test_rr64(RAX, RAX);
                            a.setcc(CC_E, RAX);
                            lp_val_push(LeanType{TID_I32, 0u}, 0u, 0);
                        } else {
                            if (vty.ptr > 0u) { lp_fail(13u); break; }
                            LeanType pt = lp_int_promote(vty);
                            lp_emit_cast(vty, pt);
                            bool is64 = (lp_type_size(pt) == 8u);
                            bool isu  = lp_is_unsigned(pt);
                            if (fr.op == TK_MINUS) {
                                if (is64) a.neg64(RAX); else { a.neg32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
                            } else if (fr.op == TK_TILDE) {
                                if (is64) a.not64(RAX); else { a.not32(RAX); if (!isu) a.movsxd_rr(RAX, RAX); }
                            }
                            lp_val_push(pt, 0u, 0);
                        }
                    } else if (fr.op == TK_STAR) {
                        if (vty.ptr == 0u) { lp_fail(13u); break; }
                        LeanType dt = LeanType{vty.tid, uint8_t(vty.ptr - 1u)};
                        if (dt.ptr == 0u && env->types[dt.tid].kind == TY_ARRAY) {
                            dt = lp_norm_tid(env->types[dt.tid].base);
                            dt.ptr++;
                            lp_val_push(dt, 0u, 0);
                        } else {
                            if (lp_is_scalar(dt)) lp_emit_load(dt, RAX, 0);
                            lp_val_push(dt, 1u, 0);
                        }
                    } else if (fr.op == TK_AMP) {
                        LeanType pt = LeanType{vty.tid, uint8_t(vty.ptr + 1u)};
                        if (pt.ptr > 4u) { lp_fail(13u); break; }
                        lp_val_push(pt, 0u, 0);
                    } else { // TK_INC / TK_DEC prefix
                        if (!v.is_lval || !lp_is_scalar(vty)) { lp_fail(13u); break; }
                        int32_t step = (vty.ptr > 0u) ? int32_t(lp_elem_size(vty)) : 1;
                        if (bail) break;
                        if (v.local_slot != 0) {
                            if (fr.op == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                            lp_emit_narrow(vty);
                            lp_emit_store(vty, RBP, v.local_slot);
                        } else {
                            lp_lval_to_addr(v, fr.u0);
                            if (bail) break;
                            a.mov_rr64(RCX, RAX);
                            lp_emit_load(vty, RCX, 0);
                            if (fr.op == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                            lp_emit_narrow(vty);
                            lp_emit_store(vty, RCX, 0);
                        }
                        lp_val_push(vty, 0u, 0);
                    }
                }
                break;
            }

            case LP_POSTFIX: {
                if (fr.phase == 0u) {
                    uint32_t ir0 = a.pos;
                    lp_vm_push(LeanVmFrame{LP_POSTFIX, 1u, 0u, 0u, ir0, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_PRIMARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else if (fr.phase == 1u) {
                    LeanVal v = lp_val_pop();
                    uint32_t ir0 = fr.u0;
                    bool suspended = false;
                    while (!bail && pos < end) {
                        uint8_t k = lp_kind();
                        LeanType vty = LeanType{v.tid, v.ptr};
                        if (k == TK_LBRACK) {
                            if (vty.ptr == 0u) { lp_fail(12u); break; }
                            uint32_t esz = lp_elem_size(vty);
                            if (bail) break;
                            pos++;
                            a.push(RAX);
                            lp_vm_push(LeanVmFrame{LP_POSTFIX, 2u, 0u, vty.ptr, vty.tid, esz, 0u, 0u, 0});
                            lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                            suspended = true;
                            break;
                        }
                        if (k == TK_ARROW || k == TK_DOT) {
                            bool is_arr = (k == TK_ARROW);
                            pos++;
                            if (lp_kind() != TK_IDENT) { lp_fail(12u); break; }
                            uint32_t stid = UINT32_MAX;
                            if (is_arr) {
                                if (vty.ptr != 1u) { lp_fail(12u); break; }
                                stid = vty.tid;
                            } else {
                                if (vty.ptr != 0u || !v.is_lval) { lp_fail(12u); break; }
                                stid = vty.tid;
                            }
                            if (stid >= env->max_types || !ty_is_agg(env->types[stid])) { lp_fail(12u); break; }
                            uint32_t ftid = 0u, off = 0u;
                            if (!lp_find_field_cached(stid, vals[pos], src + offs[pos], lens[pos], ftid, off)) {
                                lp_fail(12u); break;
                            }
                            pos++;
                            if (off != 0u) a.add_ri64(RAX, int32_t(off));
                            TypeRec ft = env->types[ftid];
                            if (ty_get_as(ft) != 0u) { lp_fail(12u); break; }
                            if (ft.kind == TY_ARRAY) {
                                LeanType et = lp_norm_tid(ft.base);
                                et.ptr++;
                                v = LeanVal{et.tid, et.ptr, 0u, 0u, 0};
                            } else {
                                LeanType flt = lp_norm_tid(ftid);
                                if (lp_is_scalar(flt)) {
                                    ir0 = a.pos;
                                    lp_emit_load(flt, RAX, 0);
                                    v = LeanVal{flt.tid, flt.ptr, 1u, 0u, 0};
                                } else {
                                    v = LeanVal{flt.tid, flt.ptr, 1u, 0u, 0};
                                }
                            }
                            continue;
                        }
                        if (k == TK_INC || k == TK_DEC) {
                            if (!v.is_lval || !lp_is_scalar(vty)) { lp_fail(12u); break; }
                            pos++;
                            int32_t step = (vty.ptr > 0u) ? int32_t(lp_elem_size(vty)) : 1;
                            if (bail) break;
                            bool is_bool_v = (vty.ptr == 0u && env->types[vty.tid].kind == TY_BOOL);
                            if (v.local_slot != 0) {
                                a.mov_rr64(RDX, RAX);
                                if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                                if (is_bool_v) lp_emit_narrow(vty);
                                lp_emit_store(vty, RBP, v.local_slot);
                                a.mov_rr64(RAX, RDX);
                            } else {
                                lp_lval_to_addr(v, ir0);
                                if (bail) break;
                                a.mov_rr64(RCX, RAX);
                                lp_emit_load(vty, RCX, 0);
                                a.mov_rr64(RDX, RAX);
                                if (k == TK_INC) a.add_ri64(RAX, step); else a.sub_ri64(RAX, step);
                                if (is_bool_v) lp_emit_narrow(vty);
                                lp_emit_store(vty, RCX, 0);
                                a.mov_rr64(RAX, RDX);
                            }
                            v = LeanVal{vty.tid, vty.ptr, 0u, 0u, 0};
                            continue;
                        }
                        if (k == TK_LPAREN) {
                            if (vty.ptr <= 1u && vty.tid < env->max_types && env->types[vty.tid].kind == TY_FUNC) {
                                rt_ops++;
                                lp_vm_push(LeanVmFrame{LP_POSTFIX, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                                lp_begin_call(vty.tid, UINT32_MAX);
                                suspended = true;
                                break;
                            }
                            lp_fail(11u);
                            break;
                        }
                        break;
                    }
                    if (!suspended && !bail) lp_val_push(LeanType{v.tid, v.ptr}, v.is_lval, v.local_slot);
                } else if (fr.phase == 2u) {
                    LeanVal iv = lp_val_pop();
                    lp_expect(TK_RBRACK);
                    LeanType ivty = LeanType{iv.tid, iv.ptr};
                    if (bail || !lp_is_int(ivty)) { lp_fail(12u); break; }
                    if (!lp_is_unsigned(ivty) && lp_type_size(ivty) < 8u) a.movsxd_rr(RAX, RAX);
                    uint32_t esz = fr.u1;
                    if (esz == 8u) a.shl_i64(RAX, 3u);
                    else if (esz == 4u) a.shl_i64(RAX, 2u);
                    else if (esz == 2u) a.shl_i64(RAX, 1u);
                    else if (esz > 1u) a.imul_rri64(RAX, RAX, int32_t(esz));
                    a.pop(RCX);
                    a.add_rr64(RAX, RCX);
                    LeanType et = LeanType{fr.u0, uint8_t(fr.flag - 1u)};
                    uint32_t new_ir0 = a.pos;
                    if (et.ptr == 0u && env->types[et.tid].kind == TY_ARRAY) {
                        et = lp_norm_tid(env->types[et.tid].base);
                        et.ptr++;
                        lp_val_push(et, 0u, 0);
                    } else if (lp_is_scalar(et)) {
                        new_ir0 = a.pos;
                        lp_emit_load(et, RAX, 0);
                        lp_val_push(et, 1u, 0);
                    } else {
                        lp_val_push(et, 1u, 0);
                    }
                    lp_vm_push(LeanVmFrame{LP_POSTFIX, 1u, 0u, 0u, new_ir0, 0u, 0u, 0u, 0});
                } else { // phase 3 (after indirect call)
                    lp_vm_push(LeanVmFrame{LP_POSTFIX, 1u, 0u, 0u, a.pos, 0u, 0u, 0u, 0});
                }
                break;
            }

            case LP_CALL: {
                LeanVal av = lp_val_pop();
                if (call_sp == 0u) { lp_fail(11u); break; }
                threadgroup LeanCallFrame& cf = tg->call_stk[call_sp - 1u];
                TypeRec ft = env->types[cf.fn_tid];
                LeanType avty = LeanType{av.tid, av.ptr};
                if (!lp_is_scalar(avty) || cf.nargs >= LEAN_MAX_ARGS) { lp_fail(11u); break; }
                if (cf.nargs < ft.members_count && ft.members_start + cf.nargs < env->max_params) {
                    LeanType pty = lp_norm_tid(env->params[ft.members_start + cf.nargs].type_id);
                    if (bail || !lp_is_scalar(pty)) { lp_fail(11u); break; }
                    lp_emit_cast(avty, pty);
                } else if (ft.is_variadic && avty.ptr == 0u && env->types[avty.tid].size < 4u) {
                    lp_emit_cast(avty, LeanType{TID_I32, 0u});
                }
                int32_t aslot = lp_alloc_stack(8u, 8u);
                a.mov_mr64(RBP, aslot, RAX);
                a.mark_last_no_promote();
                cf.arg_slots[cf.nargs++] = aslot;
                if (lp_match_tk(TK_COMMA)) {
                    lp_vm_push(LeanVmFrame{LP_CALL, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                } else {
                    lp_expect(TK_RPAREN);
                    if (!bail) lp_finish_call();
                }
                break;
            }

            case LP_PRIMARY: {
                if (fr.phase == 1u) {
                    lp_expect(TK_RPAREN);
                    break;
                }
                if (fr.phase == 2u) {
                    LeanVal v = lp_val_pop();
                    lp_expect(TK_COMMA);
                    int pd = 0;
                    while (pos < end) {
                        uint8_t tk = lp_kind();
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        pos++;
                    }
                    lp_expect(TK_RPAREN);
                    LeanType vty = LeanType{v.tid, v.ptr};
                    if (bail || (vty.ptr == 0u && !lp_is_scalar(vty))) { lp_fail(9u); break; }
                    lp_emit_cast(vty, LeanType{TID_I64, 0u});
                    lp_val_push(LeanType{TID_I64, 0u}, 0u, 0);
                    break;
                }
                while (lp_kind() == TK_EXTENSION) pos++;
                uint8_t k = lp_kind();
                if (k == TK_INT) {
                    uint64_t v = vals[pos];
                    uint32_t tid = lp_lit_tid(v, flags[pos]);
                    pos++;
                    a.mov_ri64(RAX, v);
                    lp_val_push(LeanType{tid, 0u}, 0u, 0);
                    break;
                }
                if (k == TK_CHAR) {
                    uint64_t v = vals[pos];
                    pos++;
                    a.mov_ri64(RAX, v);
                    lp_val_push(LeanType{TID_I32, 0u}, 0u, 0);
                    break;
                }
                if (k == TK_STR) {
                    uint32_t roff = lp_emit_str_rodata();
                    if (bail) break;
                    rt_ops++;
                    a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                    lp_val_push(LeanType{TID_I8, 1u}, 0u, 0);
                    break;
                }
                if (k == TK_SIZEOF) {
                    pos++;
                    if (lp_kind() == TK_LPAREN) {
                        uint32_t sp = pos;
                        pos++;
                        if (lp_is_type_start()) {
                            LeanType st = lp_parse_base_type(true);
                            if (!bail && lp_kind() == TK_RPAREN) {
                                pos++;
                                uint32_t sz = lp_type_size(st);
                                if (sz == 0u) { lp_fail(9u); break; }
                                a.mov_ri64(RAX, sz);
                                lp_val_push(LeanType{TID_U64, 0u}, 0u, 0);
                                break;
                            }
                            bail = false; bail_reason = 0u;
                        }
                        pos = sp + 1u;
                        bool is_deref = lp_match_tk(TK_STAR);
                        if (lp_kind() == TK_IDENT && lp_kind(1u) == TK_RPAREN) {
                            uint64_t nh = vals[pos];
                            uint32_t sz = 0u;
                            int32_t li = lp_find_local_nh(nh);
                            if (li >= 0) {
                                LeanLocal lv = tg->locs[li];
                                LeanType lvt = LeanType{lv.tid, lv.ptr};
                                if (is_deref) {
                                    if (lv.is_arr) sz = lp_type_size(lvt);
                                    else if (lvt.ptr > 0u) sz = lp_elem_size(lvt);
                                } else {
                                    sz = lv.is_arr ? lv.alloc_sz : lp_type_size(lvt);
                                }
                            } else {
                                int32_t sid = lp_find_sym_cached(nh, src + offs[pos], lens[pos]);
                                if (sid >= 0) {
                                    SymRec sr = env->syms[sid];
                                    if (sr.kind == SYM_VAR && sr.type_id < env->max_types) {
                                        TypeRec vt = env->types[sr.type_id];
                                        if (!is_deref) sz = vt.size;
                                        else if (vt.kind == TY_PTR && vt.base < env->max_types) sz = env->types[vt.base].size;
                                    } else if (sr.kind == SYM_ENUMVAL && !is_deref) {
                                        sz = 4u;
                                    }
                                }
                            }
                            if (!bail && sz > 0u) {
                                pos += 2u;
                                a.mov_ri64(RAX, sz);
                                lp_val_push(LeanType{TID_U64, 0u}, 0u, 0);
                                break;
                            }
                        }
                    }
                    lp_fail(9u);
                    break;
                }
                if (k == TK_BUILTIN_EXPECT) {
                    pos++;
                    lp_expect(TK_LPAREN);
                    if (bail) break;
                    lp_vm_push(LeanVmFrame{LP_PRIMARY, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    break;
                }
                if (k == TK_BUILTIN_UNREACHABLE || k == TK_BUILTIN_TRAP) {
                    pos++;
                    lp_expect(TK_LPAREN);
                    lp_expect(TK_RPAREN);
                    a.ud2();
                    lp_val_push(LeanType{TID_VOID, 0u}, 0u, 0);
                    break;
                }
                if (k == TK_LPAREN) {
                    pos++;
                    if (lp_kind() == TK_LBRACE) { lp_fail(9u); break; }
                    lp_vm_push(LeanVmFrame{LP_PRIMARY, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    lp_vm_push(LeanVmFrame{LP_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
                    break;
                }
                if (k == TK_IDENT) {
                    uint64_t nh = vals[pos];
                    uint32_t no = offs[pos];
                    uint32_t nl = lens[pos];
                    pos++;
                    if ((nh == LP_H_FUNC && nl == 8u && dev_streq_cstr(src + no, 8u, "__func__")) ||
                        (nh == LP_H_FN && nl == 12u && dev_streq_cstr(src + no, 12u, "__FUNCTION__")) ||
                        (nh == LP_H_PFN && nl == 19u && dev_streq_cstr(src + no, 19u, "__PRETTY_FUNCTION__"))) {
                        SymRec fs = env->syms[func_sym_id];
                        device const char* fnm_p = tu_str_ptr(*env, wave_src, fs.name_off);
                        uint32_t need = fs.name_len + 1u;
                        if (need > env->rodata_cap) { lp_fail(8u); break; }
                        uint32_t roff = tu_alloc_rodata(*env, need, 1u);
                        if (roff + need > env->rodata_cap || (roff == 0u && env->rodata_size > need)) { lp_fail(8u); break; }
                        for (uint32_t i = 0u; i < fs.name_len; i++) env->rodata[roff + i] = uint8_t(fnm_p[i]);
                        env->rodata[roff + fs.name_len] = 0u;
                        rt_ops++;
                        a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                        lp_val_push(LeanType{TID_I8, 1u}, 0u, 0);
                        break;
                    }
                    int32_t li = lp_find_local_nh(nh);
                    if (li >= 0) {
                        rt_ops++;
                        LeanLocal lv = tg->locs[li];
                        LeanType lvt = LeanType{lv.tid, lv.ptr};
                        if (lv.is_arr) {
                            a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                            lvt.ptr++;
                            lp_val_push(lvt, 0u, 0);
                        } else if (!lp_is_scalar(lvt)) {
                            a.lea(RAX, RBP, lv.rbp_off, lv.alloc_sz);
                            lp_val_push(lvt, 1u, 0);
                        } else {
                            lp_emit_load(lvt, RBP, lv.rbp_off);
                            lp_val_push(lvt, 1u, lv.rbp_off);
                        }
                        break;
                    }
                    int32_t sid = lp_find_sym_cached(nh, src + no, nl);
                    if (sid < 0) { lp_fail(10u); break; }
                    SymRec sr = env->syms[sid];
                    if (sr.kind == SYM_ENUMVAL) {
                        a.mov_ri64(RAX, uint64_t(sr.val));
                        lp_val_push(LeanType{TID_I32, 0u}, 0u, 0);
                        break;
                    }
                    if (sr.kind == SYM_VAR) {
                        rt_ops++;
                        if (sr.section == SEC_REGVAR || sr.type_id >= env->max_types) { lp_fail(10u); break; }
                        TypeRec vt = env->types[sr.type_id];
                        if (ty_get_as(vt) != 0u) { lp_fail(10u); break; }
                        lp_emit_sym_addr(RAX, uint32_t(sid));
                        if (vt.kind == TY_ARRAY) {
                            LeanType et = lp_norm_tid(vt.base);
                            et.ptr++;
                            lp_val_push(et, 0u, 0);
                        } else {
                            LeanType lt = lp_norm_tid(sr.type_id);
                            if (!lp_is_scalar(lt)) {
                                lp_val_push(lt, 1u, 0);
                            } else {
                                lp_emit_load(lt, RAX, 0);
                                lp_val_push(lt, 1u, 0);
                            }
                        }
                        break;
                    }
                    if (sr.kind == SYM_FUNC) {
                        if (sr.is_inline_asm == 3u && lp_kind() == TK_LPAREN) {
                            if (lp_try_skip_pure_call_args()) { lp_val_push(LeanType{TID_VOID, 0u}, 0u, 0); break; }
                            lp_fail(10u); break;
                        }
                        if (sr.is_inline_asm == 2u && lp_kind() == TK_LPAREN) {
                            if (lp_try_skip_pure_call_args()) {
                                uint64_t cv = (uint64_t(sr.body_end) << 32) | uint64_t(sr.body_start);
                                a.mov_ri64(RAX, cv);
                                uint32_t rtid = (sr.type_id < env->max_types) ? env->types[sr.type_id].base : TID_I32;
                                lp_val_push(lp_norm_tid(rtid), 0u, 0);
                                break;
                            }
                            lp_fail(10u); break;
                        }
                        if (sr.is_inline_asm != 0u) { lp_fail(10u); break; }
                        if (lp_kind() == TK_LPAREN) {
                            rt_ops++;
                            lp_begin_call(sr.type_id, uint32_t(sid));
                            break;
                        }
                        rt_ops++;
                        lp_emit_sym_addr(RAX, uint32_t(sid));
                        lp_val_push(LeanType{sr.type_id < env->max_types ? sr.type_id : TID_VOID, 1u}, 0u, 0);
                        break;
                    }
                    lp_fail(10u);
                    break;
                }
                lp_fail(9u);
                break;
            }
            } // switch
        }
    }

    GPUCC_NOINLINE bool lp_compile(FuncJob fj) {
        if (fj.type_id >= env->max_types) { lp_fail(1u); return false; }
        TypeRec ft = env->types[fj.type_id];
        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) { lp_fail(1u); return false; }
        if (ft.members_start + ft.members_count > env->max_params) { lp_fail(1u); return false; }

        ret_ty = lp_norm_tid(ft.base);
        if (bail) return false;
        if (ret_ty.ptr == 0u && env->types[ret_ty.tid].kind != TY_VOID && !lp_is_scalar(ret_ty)) { lp_fail(1u); return false; }

        func_sym_id = fj.sym_id;
        a = X64IrRec{wb->ops, 0u, LEAN_MAX_IR_OPS, 0u, false, 0u, false};
        frame_used = 0;
        rt_ops = 0u;
        in_switch = false;
        nloc = 0u; sdep = 0u; nret = 0u; nbrk = 0u; ncnt = 0u; ldep = 0u;
        nlbl = 0u; ngoto = 0u; nsw_cases = 0u; sw_def_pos = -1;
        vm_sp = 0u; val_sp = 0u; call_sp = 0u;

        for (uint32_t b = 0u; b < 64u; b++) tg->local_hash[b] = -1;
        tg->cache_epoch++;
        if (tg->cache_epoch == 0u) {
            for (uint32_t c = 0u; c < 32u; c++) {
                tg->sym_cache[c].epoch = 0u;
                tg->field_cache[c].epoch = 0u;
            }
            tg->cache_epoch = 1u;
        }

        // Prologue: emit IR_PROLOGUE_SUB_RSP so D2 opt_regalloc_warp can promote locals!
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        uint32_t sub_idx = a.pos;
        a.emit32(0u);

        if (IsArm64Darwin) {
            uint8_t a64_gp[8] = {
                uint8_t(FC_A64_PHYS | 0u), uint8_t(FC_A64_PHYS | 1u),
                uint8_t(FC_A64_PHYS | 2u), uint8_t(FC_A64_PHYS | 3u),
                uint8_t(FC_A64_PHYS | 4u), uint8_t(FC_A64_PHYS | 5u),
                uint8_t(FC_A64_PHYS | 6u), uint8_t(FC_A64_PHYS | 7u)
            };
            for (uint32_t i = 0u; i < ft.members_count; i++) {
                FuncParamRec pr = env->params[ft.members_start + i];
                LeanType pty = lp_norm_tid(pr.type_id);
                if (bail || !lp_is_scalar(pty)) { lp_fail(1u); return false; }
                uint32_t psz = lp_type_size(pty);
                int32_t slot = lp_alloc_stack(8u, 8u);
                uint8_t src_r = R10;
                if (i < 8u) {
                    src_r = a64_gp[i];
                } else {
                    a.mov_rm64(R10, RBP, 32 + int32_t(i - 8u) * 8);
                }
                if (psz == 1u) a.mov_mr8(RBP, slot, src_r);
                else if (psz == 2u) a.mov_mr16(RBP, slot, src_r);
                else if (psz == 4u) a.mov_mr32(RBP, slot, src_r);
                else a.mov_mr64(RBP, slot, src_r);
                if (pr.name_len > 0u) lp_add_local(pr.name_hash, pty, slot, psz, 0u);
            }
        } else {
            uint8_t gp_regs[6] = {RDI, RSI, RDX, RCX, R8, R9};
            for (uint32_t i = 0u; i < ft.members_count; i++) {
                FuncParamRec pr = env->params[ft.members_start + i];
                LeanType pty = lp_norm_tid(pr.type_id);
                if (bail || !lp_is_scalar(pty)) { lp_fail(1u); return false; }
                uint32_t psz = lp_type_size(pty);
                int32_t slot = lp_alloc_stack(8u, 8u);
                uint8_t src_r = RAX;
                if (i < 6u) {
                    src_r = gp_regs[i];
                } else {
                    a.mov_rm64(RAX, RBP, 16 + int32_t(i - 6u) * 8);
                }
                if (psz == 1u) a.mov_mr8(RBP, slot, src_r);
                else if (psz == 2u) a.mov_mr16(RBP, slot, src_r);
                else if (psz == 4u) a.mov_mr32(RBP, slot, src_r);
                else a.mov_mr64(RBP, slot, src_r);
                if (pr.name_len > 0u) lp_add_local(pr.name_hash, pty, slot, psz, 0u);
            }
        }

        if (lp_kind() != TK_LBRACE) { lp_fail(2u); return false; }
        lp_vm_push(LeanVmFrame{LP_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0});
        lp_run_vm();
        if (bail || a.overflow || pos != end || sdep != 0u || ldep != 0u || call_sp != 0u) return false;

        for (uint32_t g = 0u; g < ngoto; g++) {
            uint32_t tgt = UINT32_MAX;
            for (uint32_t l = 0u; l < nlbl; l++) {
                if (wb->lbl_nh[l] == wb->goto_nh[g]) { tgt = wb->lbl_pos[l]; break; }
            }
            if (tgt == UINT32_MAX) { lp_fail(9u); return false; }
            a.patch_branch(wb->goto_ir[g], tgt);
        }

        uint32_t epil = a.pos;
        for (uint32_t i = 0u; i < nret; i++) a.patch_branch(wb->ret_p[i], epil);
        a.leave();
        a.ret();

        int32_t fsz = (frame_used + 15) & ~15;
        a.patch32(sub_idx, uint32_t(fsz));
        return !a.overflow && a.pos > 0u && a.pos <= LEAN_MAX_IR_OPS;
    }
};

struct ArchDParseLeanArgs {
    device const TokenStreamSoA* d_ts;
    device const TokenStreamSoA* d_pch_ts;
    device TuEnv*                d_envs;
    device FuncJob*              d_jobs;
    device const uint32_t*       d_sorted_job_idx;
    device uint32_t*             d_next_lean;
    device uint32_t*             d_job_par_id;
    device LeanWarpBuf*          d_lean_bufs;
    device IrOp*                 d_ir_arena;
    device uint32_t*             d_ir_bump;
    device IrFuncMeta*           d_meta;
    device uint32_t*             d_lean_stats;
    uint32_t                     num_jobs;
    uint32_t                     ir_arena_cap;
    uint32_t                     max_toks;
    uint32_t                     _pad;
};

template <bool IsArm64Darwin>
inline void lp_parse_worker(
    constant ArchDParseLeanArgs& a,
    uint32_t wid,
    threadgroup LeanHotTg* s_hot)
{
    for (uint32_t c = 0u; c < 32u; c++) {
        s_hot->sym_cache[c].epoch = 0u;
        s_hot->field_cache[c].epoch = 0u;
    }
    s_hot->cache_epoch = 1u;

    device LeanWarpBuf* my_wb = &a.d_lean_bufs[wid];
    device const TokenStreamSoA* pch_p = (a.d_pch_ts && a.d_pch_ts->d_src) ? a.d_pch_ts : nullptr;

    while (true) {
        uint32_t slot = atomicAdd(a.d_next_lean, 1u);
        if (slot >= a.num_jobs) break;

        uint32_t jid = a.d_sorted_job_idx ? a.d_sorted_job_idx[slot] : slot;
        if (a.d_job_par_id[jid] != UINT32_MAX) continue;

        FuncJob fj = a.d_jobs[jid];
        if (fj.tok_len > a.max_toks || fj.tok_len < 4u) {
            if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[19], 1u);
            continue;
        }
        device TuEnv& env = a.d_envs[fj.tu_id];
        if (fj.type_id >= env.max_types) {
            if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[19], 1u);
            continue;
        }
        TypeRec ft = env.types[fj.type_id];
        if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > LEAN_MAX_ARGS) {
            if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[19], 1u);
            continue;
        }

        bool in_pch = ((fj.func_flags & 256u) != 0u) && (pch_p != nullptr);
        device const TokenStreamSoA* cts = in_pch ? pch_p : a.d_ts;
        uint32_t bs = fj.body_start;
        uint32_t be = fj.body_end;
        bool bad = false;
        device const uint8_t* f_kind = cts->d_kind;
        for (uint32_t p = bs; p <= be; p++) {
            if (lp_tok_unsupported(f_kind[p])) { bad = true; break; }
        }
        if (bad) {
            if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[19], 1u);
            continue;
        }

        if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[1], 1u);

        LeanCompilerT<IsArm64Darwin> lc;
        lc.kinds       = cts->d_kind;
        lc.offs        = cts->d_off;
        lc.lens        = cts->d_len;
        lc.vals        = cts->d_val;
        lc.flags       = cts->d_flags;
        lc.src         = cts->d_src;
        lc.wave_src    = a.d_ts->d_src;
        lc.pos         = bs;
        lc.end         = be + 1u;
        lc.env         = &env;
        lc.wb          = my_wb;
        lc.tg          = s_hot;
        lc.is_kern     = (!IsArm64Darwin) && ((env.compile_flags & CF_KERNEL_MODEL) != 0u);
        lc.bail        = false;
        lc.bail_reason = 0u;

        if (lc.lp_compile(fj)) {
            uint32_t n = lc.a.pos;
            uint32_t off = atomicAdd(a.d_ir_bump, n);
            if (off + n <= a.ir_arena_cap) {
                device IrOp* dst = a.d_ir_arena + off;
                device const IrOp* src_ops = my_wb->ops;
                for (uint32_t i = 0u; i < n; i++) dst[i] = src_ops[i];
                a.d_meta[jid] = IrFuncMeta{off, n, 0u, 0u, 0};
                a.d_jobs[jid].error_code = 0;
                a.d_job_par_id[jid] = 0xFFFFFFFCu;
                if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[0], 1u);
            }
        } else {
            if (a.d_lean_stats) atomicAdd(&a.d_lean_stats[2u + (lc.bail_reason & 15u)], 1u);
        }
    }
}
