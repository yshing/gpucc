#pragma once
#include "gpu_decl_pass.metal.h"

// ============================================================
// Zero-Recursion Continuation-VM C99 / GNU-C Compiler - Metal
// Templated on EmitT (X64Asm for Arch C, IrBuilder for Arch D).
//
// ALL recursion is replaced by an explicit device-backed VM frame stack
// (FuncScratch::vm_stack), value stack (FuncScratch::val_stack), and
// call-state stack (FuncScratch::call_stack).
// ZERO `double`, ZERO recursion cycles (verified by check_no_recursion.py).
// ============================================================

constant constexpr uint32_t FC_MAX_LOCALS    = 2048u;
constant constexpr uint32_t FC_MAX_SCOPES    = 64u;
constant constexpr uint32_t FC_MAX_LTYPEDEFS = 128u;
constant constexpr uint32_t FC_MAX_BREAKS    = 1024u;
constant constexpr uint32_t FC_MAX_CONTS     = 512u;
constant constexpr uint32_t FC_MAX_CASES     = 1024u;
constant constexpr uint32_t FC_MAX_SWITCHES  = 32u;
constant constexpr uint32_t FC_MAX_LOOPS     = 64u;
constant constexpr uint32_t FC_MAX_LABELS    = 1024u;
constant constexpr uint32_t FC_MAX_GOTOS     = 2048u;
constant constexpr uint32_t FC_MAX_RETS      = 512u;
constant constexpr uint32_t FC_MAX_CALLS     = 16u;
constant constexpr uint32_t FC_MAX_CALL_ARGS = 32u;
constant constexpr uint32_t FC_MAX_VM        = 512u;
constant constexpr uint32_t FC_MAX_VALS      = 256u;
constant constexpr uint32_t FC_SYM_CACHE_SIZE   = 32u;
constant constexpr uint32_t FC_SYM_CACHE_MASK   = 31u;
constant constexpr uint32_t FC_FIELD_CACHE_SIZE = 16u;
constant constexpr uint32_t FC_FIELD_CACHE_MASK = 15u;
constant constexpr uint32_t FC_TG_VM            = 64u;
constant constexpr uint32_t FC_TG_VALS          = 32u;

struct SwitchCaseRec {
    int64_t  val;
    int64_t  hi_val;      // for GNU `case lo ... hi:` (== val for normal case)
    uint32_t target_pos;
    uint8_t  is_default;
    uint8_t  is_range;
    uint16_t pad;
};

struct SwitchFrame {
    uint32_t dispatch_jmp;
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    uint32_t local_base;
    uint8_t  is_switch;
    uint8_t  pad[3];
};

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

struct ExprVal {
    uint32_t type_id;
    uint8_t  is_lval;
    uint8_t  bit_off;
    uint8_t  bit_width;
    uint8_t  addr_space;
};

struct ArgSlot {
    uint32_t tid;
    int32_t  rbp_off;
    uint8_t  cls_lo;
    uint8_t  cls_hi;
    uint8_t  n_eb;
    uint8_t  is_agg_mem;
};

struct CallState {
    uint32_t fn_tid;
    uint32_t rtid;
    int32_t  direct_sym;
    int32_t  ret_slot;
    int32_t  f_before_args;
    uint32_t nparams;
    uint32_t nargs;
    uint8_t  ret_mem;
    uint8_t  is_var;
    uint16_t saved_non_call_allocs;
    ArgSlot  args[FC_MAX_CALL_ARGS];
};

enum VmFrameKind : uint8_t {
    VM_STMT       = 0,
    VM_BLOCK      = 1,
    VM_IF         = 2,
    VM_WHILE      = 3,
    VM_DO         = 4,
    VM_FOR        = 5,
    VM_SWITCH     = 6,
    VM_RETURN     = 7,
    VM_DECL_INIT  = 8,
    VM_LOCAL_INIT = 9,
    VM_EXPR       = 10,
    VM_ASSIGN     = 11,
    VM_COND       = 12,
    VM_LOR        = 13,
    VM_LAND       = 14,
    VM_BINOP      = 15,
    VM_UNARY      = 16,
    VM_POSTFIX    = 17,
    VM_PRIMARY    = 18,
    VM_ADDR       = 19,
    VM_CALL       = 20,
    VM_STMT_EXPR  = 21,
    VM_BUILTIN    = 22,
    VM_ASM        = 23,
    VM_INLINE_CALL = 24,
};

struct FuncVmFrame {
    uint8_t  kind;
    uint8_t  phase;
    uint8_t  op;
    uint8_t  flag;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    int32_t  i0;
    int32_t  i1;
    ExprVal  ev;
};

constant constexpr uint32_t FC_MAX_ASM_OPS = 24u;

struct AsmOp {
    uint64_t name_hash;
    uint32_t name_off, name_len;
    uint32_t expr_s, expr_e;
    uint32_t expr_tid;
    uint32_t sym_id;
    int64_t  imm_val;
    int32_t  addr_slot;
    int32_t  val_slot;
    uint32_t lbl_off, lbl_len;
    uint8_t  kind;          // 0=reg, 1=mem_reg, 2=mem_sym, 3=imm_const, 4=imm_sym, 5=cc_flag, 6=goto_lbl, 7=rodata_str
    uint8_t  reg;
    uint8_t  size_bytes;
    uint8_t  is_output;
    uint8_t  addr_space;
    uint8_t  is_rw;
    uint8_t  is_early;
    uint8_t  cc_code;
    uint8_t  allow_reg;
    uint8_t  allow_mem;
    uint8_t  allow_imm;
    uint8_t  want_qreg;
    uint8_t  is_reg_var;
    int8_t   fixed_reg;
    int8_t   tied_to;
    uint8_t  pad0;
};

struct AsmScratch {
    AsmOp    ops[FC_MAX_ASM_OPS];
    char     tpl[4096];
    char     inst[8192];
    uint32_t tpl_tok_s;
    uint32_t tpl_tok_e;
    uint32_t saved_end;
    uint32_t after_semi;
    uint32_t clobber_mask;
    uint32_t used_regs;
    int32_t  n_ops;
    int32_t  n_outputs;
    int32_t  cur_op;
    int32_t  csave_slot[5];
    uint8_t  is_goto;
    uint8_t  pad[3];
};

constant constexpr uint32_t FC_MAX_INLINE_DEPTH = 6u;

struct InlineCallFrame {
    uint32_t saved_pos;
    uint32_t saved_end;
    uint32_t saved_ret_tid;
    uint32_t saved_ret_base;
    uint32_t saved_fn_lbase;
    uint32_t saved_inline_id;
    int32_t  saved_sret;
    uint32_t callee_tid;
    uint32_t callee_rtid;
    uint32_t callee_bs;
    uint32_t callee_be;
    uint32_t nparams;
    uint32_t nargs;
    uint32_t cur_arg;
    uint32_t pstart;
    uint32_t pad0;
    uint32_t arg_s[16];
    uint32_t arg_e[16];
    int32_t  pslot[16];
    uint32_t ptids[16];
    int64_t  pcval[16];
    int32_t  pksym[16];
    uint8_t  pknown[16];
};

struct SymCacheEntry {
    uint64_t name_hash;
    uint32_t name_len;
    int32_t  sid;
    uint32_t epoch;
    uint32_t pad;
};

struct FieldCacheEntry {
    uint32_t agg_tid;
    uint32_t name_len;
    uint32_t extra_off;
    uint32_t epoch;
    uint64_t name_hash;
    FieldRec field;
};

struct FuncTgCache {
    int16_t         local_hash[256];
    SymCacheEntry   sym_cache[FC_SYM_CACHE_SIZE];
    FieldCacheEntry field_cache[FC_FIELD_CACHE_SIZE];
    FuncVmFrame     vm_stack[FC_TG_VM];
    ExprVal         val_stack[FC_TG_VALS];
    uint32_t        cache_epoch;
    uint32_t        dev_lh_synced;

    inline void init() threadgroup {
        for (uint32_t i = 0u; i < FC_SYM_CACHE_SIZE; i++) sym_cache[i].epoch = 0u;
        for (uint32_t i = 0u; i < FC_FIELD_CACHE_SIZE; i++) field_cache[i].epoch = 0u;
        cache_epoch = 0u;
        dev_lh_synced = 0u;
    }
};

struct FuncScratch {
    int16_t           local_hash[256];
    uint32_t          scope_base[FC_MAX_SCOPES];
    uint32_t          ltypedef_base[FC_MAX_SCOPES];
    int32_t           scope_frame_base[FC_MAX_SCOPES];
    uint32_t          scope_label_base[FC_MAX_SCOPES];
    LocalVar          locals[FC_MAX_LOCALS];
    LocalTypedefEntry ltypedefs[FC_MAX_LTYPEDEFS];
    uint32_t          break_patches[FC_MAX_BREAKS];
    uint32_t          cont_patches[FC_MAX_CONTS];
    SwitchCaseRec     cases[FC_MAX_CASES];
    SwitchFrame       switches[FC_MAX_SWITCHES];
    LoopFrame         loops[FC_MAX_LOOPS];
    LabelRec          labels[FC_MAX_LABELS];
    GotoPatch         gotos[FC_MAX_GOTOS];
    uint32_t          ret_patches[FC_MAX_RETS];
    FuncVmFrame       vm_stack[FC_MAX_VM];
    ExprVal           val_stack[FC_MAX_VALS];
    CallState         call_stack[FC_MAX_CALLS];
    DeclScratch       dscr;
    AsmScratch        asm_st[2];
    InlineCallFrame   inline_stack[FC_MAX_INLINE_DEPTH];
};

constant constexpr uint32_t PAR_MAX_FUNCS           = 64u;
constant constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32u;
constant constexpr uint32_t PAR_MAX_CHUNKS          = 1024u;
constant constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 1024u;

enum ParSplitMode : uint8_t {
    PAR_NONE    = 0,
    PAR_SWITCH  = 1,
    PAR_IFCHAIN = 2,
    PAR_SEQ     = 3,
};

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  default_pos;
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t _pad;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  pad0;
    uint8_t  pad1;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    // Filled by skeleton pass
    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_scope_depth;
    uint32_t _pad2;

    LocalVar          snap_locals[FC_MAX_LOCALS];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[FC_MAX_LTYPEDEFS];
    uint32_t          snap_scope_base[FC_MAX_SCOPES];
    uint32_t          snap_ltypedef_base[FC_MAX_SCOPES];
    int32_t           snap_scope_frame_base[FC_MAX_SCOPES];
    uint32_t          snap_scope_label_base[FC_MAX_SCOPES];
    LabelRec          skel_labels[FC_MAX_LABELS];
    GotoPatch         skel_gotos[FC_MAX_GOTOS];
};

// Operator precedence table for binary ops (excluding &&, ||, ?:, =, ,)
inline int fc_bin_prec(uint8_t k) {
    switch (k) {
        case TK_PIPE:    return 1;
        case TK_CARET:   return 2;
        case TK_AMP:     return 3;
        case TK_EQ:
        case TK_NE:      return 4;
        case TK_LT:
        case TK_GT:
        case TK_LE:
        case TK_GE:      return 5;
        case TK_SHL:
        case TK_SHR:     return 6;
        case TK_PLUS:
        case TK_MINUS:   return 7;
        case TK_STAR:
        case TK_SLASH:
        case TK_PERCENT: return 8;
        default:         return -1;
    }
}

inline bool fc_is_assign_op(uint8_t k) {
    return (k >= TK_ASSIGN && k <= TK_OR_ASSIGN);
}

inline uint8_t fc_compound_to_bin(uint8_t k) {
    switch (k) {
        case TK_ADD_ASSIGN: return TK_PLUS;
        case TK_SUB_ASSIGN: return TK_MINUS;
        case TK_MUL_ASSIGN: return TK_STAR;
        case TK_DIV_ASSIGN: return TK_SLASH;
        case TK_MOD_ASSIGN: return TK_PERCENT;
        case TK_SHL_ASSIGN: return TK_SHL;
        case TK_SHR_ASSIGN: return TK_SHR;
        case TK_AND_ASSIGN: return TK_AMP;
        case TK_XOR_ASSIGN: return TK_CARET;
        case TK_OR_ASSIGN:  return TK_PIPE;
        default:            return TK_EOF;
    }
}

inline bool fc_is_type_name_start(const TokCursor cur, device const TuEnv& env, const thread LocalTypedefTable* ltabs) {
    return is_type_start_tok(cur, env, ltabs);
}

GPUCC_NOINLINE uint32_t fc_parse_type_name(
    thread TokCursor& cur, device TuEnv& env, const thread LocalTypedefTable* ltabs)
{
    uint16_t flags = 0u, align_ov = 0u;
    DeclAttrInfo attr = {};
    uint32_t base = decl_parse_type_spec_iter(cur, env, flags, align_ov, ltabs, &attr);
    uint32_t dummy_name = UINT32_MAX;
    uint32_t tid = decl_parse_declarator_iter(cur, env, base, dummy_name, true, ltabs, &flags, &align_ov, &attr);
    return tid;
}

struct A64HfaInfo {
    uint8_t is_hfa;    // 1 if Homogeneous Floating-point Aggregate (1..4 float or double fields)
    uint8_t is_f32;    // 1 for float, 0 for double
    uint8_t count;     // 1..4
    uint8_t pad;
};

GPUCC_NOINLINE A64HfaInfo classify_a64_hfa(device const TuEnv& env, uint32_t root_tid) {
    A64HfaInfo res = {0u, 0u, 0u, 0u};
    TypeRec rt = env.types[root_tid];
    if ((rt.kind != TY_STRUCT && rt.kind != TY_UNION) || rt.size == 0u || rt.size > 32u) return res;
    uint32_t stk[16];
    int sp = 0;
    stk[sp++] = root_tid;
    bool have_kind = false;
    uint8_t f32 = 0u;
    uint32_t cnt = 0u;
    while (sp > 0) {
        uint32_t tid = stk[--sp];
        TypeRec t = env.types[tid];
        if (t.kind == TY_F32 || t.kind == TY_F64) {
            uint8_t cur_f32 = (t.kind == TY_F32) ? 1u : 0u;
            if (!have_kind) { have_kind = true; f32 = cur_f32; }
            else if (f32 != cur_f32) return A64HfaInfo{0u, 0u, 0u, 0u};
            cnt++;
            if (cnt > 4u) return A64HfaInfo{0u, 0u, 0u, 0u};
        } else if (t.kind == TY_ARRAY) {
            if (t.array_len == 0u || t.array_len > 4u) return A64HfaInfo{0u, 0u, 0u, 0u};
            for (uint32_t i = 0u; i < t.array_len; i++) {
                if (sp >= 16) return A64HfaInfo{0u, 0u, 0u, 0u};
                stk[sp++] = t.base;
            }
        } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            if (t.members_count == 0u) return A64HfaInfo{0u, 0u, 0u, 0u};
            for (uint32_t i = 0u; i < t.members_count; i++) {
                if (sp >= 16) return A64HfaInfo{0u, 0u, 0u, 0u};
                stk[sp++] = env.fields[t.members_start + i].type_id;
            }
        } else {
            return A64HfaInfo{0u, 0u, 0u, 0u};
        }
    }
    if (have_kind && cnt >= 1u && cnt <= 4u &&
        (env.types[root_tid].size == cnt * (f32 ? 4u : 8u))) {
        res = A64HfaInfo{1u, f32, uint8_t(cnt), 0u};
    }
    return res;
}

constant constexpr uint8_t FC_A64_PHYS = 0x40u;

template <typename EmitT, bool IsArm64Darwin = false, bool UseTgCache = false>
struct FuncCompilerT {
    TokCursor           cur;
    device const TokenStreamSoA* wave_ts;
    device const TokenStreamSoA* pch_ts;
    device TuEnv*       env;
    EmitT               a;
    device FuncScratch* sc;
    threadgroup FuncTgCache* tg;

    uint32_t func_sym_id;
    uint32_t func_type_id;
    uint32_t ret_tid;

    int32_t  frame_used;
    int32_t  max_frame_used;
    uint16_t non_call_allocs;
    uint32_t num_locals;
    uint32_t num_ltypedefs;
    uint32_t scope_depth;
    uint32_t num_breaks;
    uint32_t num_conts;
    uint32_t num_cases;
    uint32_t switch_depth;
    uint32_t loop_depth;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t num_rets;

    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;

    uint32_t static_seq;
    uint32_t cur_inline_id;
    uint32_t inline_depth;
    uint32_t inline_seq;
    uint32_t fn_local_base;
    uint32_t sizeof_depth;
    int32_t  err_code;
    uint32_t asm_seq;
    uint32_t asm_depth;
    uint8_t  runtime_cf_depth;
    bool     has_inline_asm;
    bool     has_any_cleanup;
    bool     stmt_returned;

    uint32_t vm_sp;
    uint32_t val_sp;
    uint32_t call_sp;

    device ParFuncDesc*    par_desc;
    device ParChunkResult* par_chunk_res;
    uint32_t               par_root_scope_depth;
    int32_t                par_outer_loop_depth;
    bool                   par_in_chunk;
    bool                   par_chunk_abort;
    bool                   par_ifchain_top;
    bool                   par_ifchain_has_more;

    inline void bump_cache_epoch() {
        if (UseTgCache) {
            uint32_t ep = tg->cache_epoch + 1u;
            if (ep == 0u) {
                for (uint32_t i = 0u; i < FC_SYM_CACHE_SIZE; i++) tg->sym_cache[i].epoch = 0u;
                for (uint32_t i = 0u; i < FC_FIELD_CACHE_SIZE; i++) tg->field_cache[i].epoch = 0u;
                ep = 1u;
            }
            tg->cache_epoch = ep;
        }
    }

    inline LocalTypedefTable get_ltabs() const {
        LocalTypedefTable lt;
        lt.entries = sc->ltypedefs;
        lt.count = num_ltypedefs;
        lt.locals = sc->locals;
        if (UseTgCache) {
            if (num_locals == 0u) {
                lt.local_hash = nullptr;
            } else {
                if (!tg->dev_lh_synced) {
                    for (uint32_t b = 0u; b < 256u; b++) sc->local_hash[b] = tg->local_hash[b];
                    tg->dev_lh_synced = 1u;
                }
                lt.local_hash = sc->local_hash;
            }
        } else {
            lt.local_hash = sc->local_hash;
        }
        lt.env = env;
        return lt;
    }

    inline void vm_push(const FuncVmFrame fr) {
        if (vm_sp < FC_MAX_VM) {
            if (UseTgCache && vm_sp < FC_TG_VM) tg->vm_stack[vm_sp] = fr;
            else sc->vm_stack[vm_sp] = fr;
            vm_sp++;
        } else {
            err_code = -10;
        }
    }
    inline FuncVmFrame vm_pop() {
        vm_sp--;
        return (UseTgCache && vm_sp < FC_TG_VM) ? tg->vm_stack[vm_sp] : sc->vm_stack[vm_sp];
    }
    inline void val_push(const ExprVal ev) {
        if (val_sp < FC_MAX_VALS) {
            if (UseTgCache && val_sp < FC_TG_VALS) tg->val_stack[val_sp] = ev;
            else sc->val_stack[val_sp] = ev;
            val_sp++;
        } else {
            err_code = -11;
        }
    }
    inline ExprVal val_pop() {
        if (val_sp == 0u) return ExprVal{TID_I32, 0u, 0u, 0u, 0u};
        val_sp--;
        return (UseTgCache && val_sp < FC_TG_VALS) ? tg->val_stack[val_sp] : sc->val_stack[val_sp];
    }
    inline ExprVal val_top() const {
        uint32_t i = val_sp - 1u;
        return (UseTgCache && i < FC_TG_VALS) ? tg->val_stack[i] : sc->val_stack[i];
    }

    inline int32_t find_global_sym_cached(uint64_t h, device const char* nm, uint32_t nl) const {
        if (UseTgCache) {
            uint32_t ep = tg->cache_epoch;
            threadgroup SymCacheEntry& ce = tg->sym_cache[(uint32_t)h & FC_SYM_CACHE_MASK];
            if (ce.epoch == ep && ce.sid >= 0 && ce.name_hash == h && ce.name_len == nl) return ce.sid;
            int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
            if (sid >= 0) {
                ce.name_hash = h;
                ce.name_len = nl;
                ce.sid = sid;
                ce.epoch = ep;
            }
            return sid;
        } else {
            return tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
        }
    }

    inline bool find_field_cached(uint32_t agg_tid, uint64_t h, device const char* nm, uint32_t nl,
                                  thread FieldRec& out_f, thread uint32_t& out_ex) const {
        if (UseTgCache) {
            uint32_t ep = tg->cache_epoch;
            uint32_t idx = ((agg_tid * 2654435761u) ^ (uint32_t)h) & FC_FIELD_CACHE_MASK;
            threadgroup FieldCacheEntry& fe = tg->field_cache[idx];
            if (fe.epoch == ep && fe.agg_tid == agg_tid && fe.name_hash == h && fe.name_len == nl) {
                out_f = fe.field;
                out_ex = fe.extra_off;
                return true;
            }
            if (tu_find_field(*env, cur.src, agg_tid, h, nm, nl, out_f, out_ex)) {
                fe.agg_tid = agg_tid;
                fe.name_len = nl;
                fe.extra_off = out_ex;
                fe.epoch = ep;
                fe.name_hash = h;
                fe.field = out_f;
                return true;
            }
            return false;
        } else {
            return tu_find_field(*env, cur.src, agg_tid, h, nm, nl, out_f, out_ex);
        }
    }

    inline int32_t alloc_stack(uint32_t size, uint32_t align = 8u) {
        if (align < 1u) align = 1u;
        if (align > 16u) align = 16u;
        if (size < 1u) size = 1u;
        int32_t off = (frame_used + (int32_t)align - 1) & ~((int32_t)align - 1);
        off += (int32_t)size;
        frame_used = off;
        if (off > max_frame_used) max_frame_used = off;
        non_call_allocs++;
        return -off;
    }

    inline int32_t alloc_call_temp(uint32_t size, uint32_t align = 8u) {
        if (align < 1u) align = 1u;
        if (align > 16u) align = 16u;
        if (size < 1u) size = 1u;
        int32_t off = (frame_used + (int32_t)align - 1) & ~((int32_t)align - 1);
        off += (int32_t)size;
        frame_used = off;
        if (off > max_frame_used) max_frame_used = off;
        return -off;
    }

    inline void push_scope() {
        if (scope_depth < FC_MAX_SCOPES) {
            sc->scope_base[scope_depth] = num_locals;
            sc->ltypedef_base[scope_depth] = num_ltypedefs;
            sc->scope_frame_base[scope_depth] = frame_used;
            sc->scope_label_base[scope_depth] = num_labels;
            scope_depth++;
        }
    }
    inline bool has_cleanup_in(uint32_t target) const {
        if (!has_any_cleanup) return false;
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            if (sc->locals[i].kind == 0u && sc->locals[i].known_kind == 4u && sc->locals[i].known_sym_id >= 0) return true;
        }
        return false;
    }

    GPUCC_NOINLINE void emit_cleanups_down_to(uint32_t target) {
        if (!has_any_cleanup) return;
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            LocalVar lv = sc->locals[i];
            if (lv.kind == 0u && lv.known_kind == 4u && lv.known_sym_id >= 0) {
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8u;
                a.lea(RAX, RBP, lv.rbp_off, lsz);
                if (IsArm64Darwin) {
                    a.call_sym((uint32_t)lv.known_sym_id);
                } else {
                    int32_t tmp = alloc_stack(8u, 8u);
                    a.mov_mr64(RBP, tmp, RAX);
                    a.mov_rr64(R11, RSP);
                    a.sub_ri64(RSP, 16);
                    a.and_ri64(RSP, -16);
                    a.mov_mr64(RSP, 0, R11);
                    a.mov_rm64(RDI, RBP, tmp);
                    a.call_sym((uint32_t)lv.known_sym_id);
                    a.mov_rm64(RSP, RSP, 0);
                }
            }
        }
    }

    inline void pop_scope(bool run_cleanups = true) {
        if (scope_depth == 0u) return;
        scope_depth--;
        uint32_t base = sc->scope_base[scope_depth];
        if (run_cleanups && has_cleanup_in(base)) {
            emit_cleanups_down_to(base);
        }
        while (num_locals > base) {
            num_locals--;
            LocalVar lv = sc->locals[num_locals];
            if (lv.name_len > 0u) {
                uint32_t b = (uint32_t)(lv.name_hash & 255u);
                if (UseTgCache) {
                    tg->local_hash[b] = lv.prev_local;
                    if (tg->dev_lh_synced) sc->local_hash[b] = lv.prev_local;
                } else {
                    sc->local_hash[b] = lv.prev_local;
                }
            }
        }
        num_ltypedefs = sc->ltypedef_base[scope_depth];
    }

    inline uint32_t tag_cur_off(uint32_t off) const {
        if (pch_ts && cur.ts == pch_ts && !(off & 0xC0000000u)) return off | 0x40000000u;
        return off;
    }

    inline void add_local(uint64_t h, uint32_t noff, uint32_t nlen, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval = 0) {
        if (num_locals >= FC_MAX_LOCALS) return;
        uint32_t b = (uint32_t)(h & 255u);
        int16_t prev = UseTgCache ? tg->local_hash[b] : sc->local_hash[b];
        LocalVar lv;
        lv.name_hash = h;
        lv.name_off = tag_cur_off(noff);
        lv.name_len = nlen;
        lv.type_id = tid;
        lv.rbp_off = rbp_off;
        lv.kind = kind;
        lv.known_kind = 0u;
        lv.prev_local = prev;
        lv.known_sym_id = -1;
        lv.enum_val = eval;
        sc->locals[num_locals] = lv;
        if (nlen > 0u) {
            if (UseTgCache) {
                tg->local_hash[b] = (int16_t)num_locals;
                if (tg->dev_lh_synced) sc->local_hash[b] = (int16_t)num_locals;
            } else {
                sc->local_hash[b] = (int16_t)num_locals;
            }
        }
        num_locals++;
    }

    inline int32_t find_local(uint64_t h, device const char* nm, uint32_t len) const {
        int16_t idx = UseTgCache ? tg->local_hash[(uint32_t)(h & 255u)]
                                 : sc->local_hash[(uint32_t)(h & 255u)];
        int guard = 0;
        while (idx >= 0 && guard++ < 512) {
            LocalVar lv = sc->locals[idx];
            if (lv.name_hash == h && lv.name_len == len &&
                dev_streq(tu_str_ptr(*env, cur.src, lv.name_off), lv.name_len, nm, len)) {
                return (int32_t)idx;
            }
            idx = lv.prev_local;
        }
        return -1;
    }

    inline void add_local_typedef(uint64_t h, uint32_t noff, uint32_t nlen, uint32_t tid) {
        if (num_ltypedefs < FC_MAX_LTYPEDEFS) {
            sc->ltypedefs[num_ltypedefs++] = LocalTypedefEntry{h, tag_cur_off(noff), nlen, tid};
        }
    }

    inline uint32_t add_string_rodata(uint32_t tok_pos, thread uint32_t& out_len, thread bool& out_wide) {
        uint32_t save_p = cur.pos;
        cur.pos = tok_pos;
        out_wide = (cur.tok_flags() & TF_WIDE) != 0u;
        uint32_t off = emit_string_to_rodata(cur, *env, out_len);
        cur.pos = save_p;
        return off;
    }

    inline uint32_t add_cstr_rodata(thread const char* s, uint32_t len) {
        uint32_t off = tu_alloc_rodata(*env, len + 1u, 1u);
        for (uint32_t i = 0u; i < len && off + i < env->rodata_cap; i++) env->rodata[off + i] = (uint8_t)s[i];
        if (off + len < env->rodata_cap) env->rodata[off + len] = 0u;
        return off;
    }

    inline uint32_t add_dev_cstr_rodata(device const char* s, uint32_t len) {
        uint32_t off = tu_alloc_rodata(*env, len + 1u, 1u);
        for (uint32_t i = 0u; i < len && off + i < env->rodata_cap; i++) env->rodata[off + i] = (uint8_t)s[i];
        if (off + len < env->rodata_cap) env->rodata[off + len] = 0u;
        return off;
    }

    inline int32_t add_local_static_sym(uint32_t tid, uint32_t doff, uint8_t vsec) {
        uint32_t seq = static_seq++;
        uint32_t fn_id = func_sym_id;
        // Generate unique synthetic name "__lXXXXXXXX_YYYYYY" in env->synth_names (non-.L so GAS/clang-as keep it!)
        char nm[20];
        nm[0] = '_'; nm[1] = '_'; nm[2] = 'l';
        const char hex[] = "0123456789abcdef";
        for (int i = 0; i < 8; i++) nm[3 + i] = hex[(fn_id >> ((7 - i) * 4)) & 0xFu];
        nm[11] = '_';
        for (int i = 0; i < 6; i++) nm[12 + i] = hex[(seq >> ((5 - i) * 4)) & 0xFu];
        uint32_t nlen = 18u;
        uint32_t so = tu_alloc_synth(*env, nlen);
        if (so == UINT32_MAX) return -1;
        for (uint32_t i = 0u; i < nlen; i++) env->synth_names[so + i] = nm[i];
        uint64_t h = 14695981039346656037ull;
        for (uint32_t i = 0u; i < nlen; i++) { h ^= (uint64_t)(uchar)nm[i]; h *= 1099511628211ull; }
        SymRec sr = {};
        sr.name_hash = h;
        sr.name_off = so | 0x80000000u;
        sr.name_len = nlen;
        sr.type_id = tid;
        sr.kind = SYM_VAR;
        sr.linkage = LINK_STATIC;
        sr.section = vsec;
        sr.is_defined = 1u;
        sr.val = (int64_t)doff;
        return tu_add_sym(*env, env->sym_hash, sr);
    }

    // Iterative dead-statement skipper (for __builtin_choose_expr, etc.)
    inline void skip_stmt_iter() {
        int guard = 0;
        while (cur.pos < cur.end && guard++ < 65536) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
            if (k == TK_SEMI) { cur.pos++; return; }
            if (k == TK_IF || k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
                cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                continue;
            }
            if (k == TK_DO) { cur.pos++; continue; }
            if (k == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
            if (k == TK_LBRACK) { cur.skip_balanced(TK_LBRACK, TK_RBRACK); continue; }
            cur.pos++;
        }
    }

    // Check if there is a top-level assignment operator before ',', ';', ')', ']', '}', '?', ':'
    GPUCC_NOINLINE bool scan_has_top_assign(uint32_t start_pos) const {
        int pd = 0, bd = 0, sd = 0;
        device const uint32_t* dm = cur.ts->d_match;
        for (uint32_t p = start_pos; p < cur.end; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_EOF) return false;
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) {
                    uint32_t m = dm[p];
                    if (m != UINT32_MAX && m < cur.end) { p = m; continue; }
                }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                continue;
            }
            if (k == TK_RPAREN) { if (pd == 0) return false; pd--; continue; }
            if (k == TK_RBRACE) { if (bd == 0) return false; bd--; continue; }
            if (k == TK_RBRACK) { if (sd == 0) return false; sd--; continue; }
            if (pd == 0 && bd == 0 && sd == 0) {
                if (fc_is_assign_op(k)) return true;
                if (k == TK_COMMA || k == TK_SEMI || k == TK_QUEST || k == TK_COLON) return false;
                if (k == TK_LOR || k == TK_LAND) return false;
            }
        }
        return false;
    }

    // ---- Low-level load / store / bitfield / cast / binop helpers (ZERO recursion!) ----
    GPUCC_NOINLINE void emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0u) {
        TypeRec t = env->types[tid];
        if (ty_is_agg(t) || t.kind == TY_ARRAY || t.kind == TY_FUNC || t.kind == TY_VA_LIST) {
            if (base_reg != RAX || disp != 0) a.lea(RAX, base_reg, disp, t.size ? t.size : 8u);
            return;
        }
        if (seg != 0u) a.set_next_seg(seg);
        switch (t.kind) {
            case TY_BOOL:
            case TY_U8:  a.movzx_rm8(RAX, base_reg, disp); break;
            case TY_I8:  a.movsx_rm8(RAX, base_reg, disp); break;
            case TY_U16: a.movzx_rm16(RAX, base_reg, disp); break;
            case TY_I16: a.movsx_rm16(RAX, base_reg, disp); break;
            case TY_I32: a.movsxd_rm(RAX, base_reg, disp); break;
            case TY_U32: a.mov_rm32(RAX, base_reg, disp); break;
            case TY_ENUM:
                if (t.size == 1u) { if (t.is_unsigned) a.movzx_rm8(RAX, base_reg, disp); else a.movsx_rm8(RAX, base_reg, disp); }
                else if (t.size == 2u) { if (t.is_unsigned) a.movzx_rm16(RAX, base_reg, disp); else a.movsx_rm16(RAX, base_reg, disp); }
                else if (t.size == 8u) a.mov_rm64(RAX, base_reg, disp);
                else { if (t.is_unsigned) a.mov_rm32(RAX, base_reg, disp); else a.movsxd_rm(RAX, base_reg, disp); }
                break;
            case TY_F32: a.movss_xm(XMM0, base_reg, disp); break;
            case TY_F64:
            case TY_F80: a.movsd_xm(XMM0, base_reg, disp); break;
            case TY_I64:
            case TY_U64:
            case TY_PTR:
            default:     a.mov_rm64(RAX, base_reg, disp); break;
        }
    }

    GPUCC_NOINLINE void emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0u) {
        TypeRec t = env->types[tid];
        if (IsArm64Darwin && t.kind == TY_VA_LIST) {
            a.mov_rm64(R11, RAX, 0);
            a.mov_mr64(base_reg, disp, R11);
            return;
        }
        if (ty_is_agg(t)) {
            if (t.size == 0u) return;
            if (t.kind == TY_I128 || t.kind == TY_U128) {
                if (base_reg == RAX && disp == 0) return;
                uint8_t t0 = (base_reg == RCX) ? RDX : RCX;
                uint8_t t1 = (base_reg == R11) ? RSI : R11;
                a.mov_rm64(t0, RAX, 0);
                a.mov_rm64(t1, RAX, 8);
                a.mov_mr64(base_reg, disp, t0);
                a.mov_mr64(base_reg, disp + 8, t1);
                return;
            }
            if (base_reg == RAX && disp == 0) return;
            a.mov_rr64(RSI, RAX);
            a.lea(RDI, base_reg, disp, t.size);
            a.mov_ri32(RCX, t.size);
            a.rep_movsb();
            return;
        }
        if (seg != 0u) a.set_next_seg(seg);
        switch (t.kind) {
            case TY_BOOL:
            case TY_I8:
            case TY_U8:  a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I16:
            case TY_U16: a.mov_mr16(base_reg, disp, RAX); break;
            case TY_I32:
            case TY_U32: a.mov_mr32(base_reg, disp, RAX); break;
            case TY_ENUM:
                if (t.size == 1u) a.mov_mr8(base_reg, disp, RAX);
                else if (t.size == 2u) a.mov_mr16(base_reg, disp, RAX);
                else if (t.size == 8u) a.mov_mr64(base_reg, disp, RAX);
                else a.mov_mr32(base_reg, disp, RAX);
                break;
            case TY_F32: a.movss_mx(base_reg, disp, XMM0); break;
            case TY_F64:
            case TY_F80: a.movsd_mx(base_reg, disp, XMM0); break;
            default:     a.mov_mr64(base_reg, disp, RAX); break;
        }
    }

    GPUCC_NOINLINE void emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width) {
        if (bit_width == 0u || bit_width >= 64u) return;
        TypeRec t = env->types[tid];
        uint8_t lsh = (uint8_t)(64u - (uint32_t)bit_off - (uint32_t)bit_width);
        uint8_t rsh = (uint8_t)(64u - (uint32_t)bit_width);
        if (lsh > 0u) a.shl_i64(RAX, lsh);
        if (t.is_unsigned) a.shr_i64(RAX, rsh);
        else a.sar_i64(RAX, rsh);
    }

    GPUCC_NOINLINE void emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0u) {
        TypeRec t = env->types[tid];
        uint64_t mask = (bit_width >= 64u) ? UINT64_MAX : ((1ull << bit_width) - 1ull);
        a.mov_rr64(R11, dst_reg);
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);
        a.mov_rr64(RDX, RAX); // masked new val saved in RDX
        if (bit_off > 0u) a.shl_i64(RAX, bit_off);
        a.mov_rr64(R10, RAX); // shifted new val in R10
        // Load existing storage unit into RAX
        uint32_t raw_tid = (t.size <= 1u) ? TID_U8 : ((t.size <= 2u) ? TID_U16 : ((t.size <= 4u) ? TID_U32 : TID_U64));
        emit_load(raw_tid, R11, 0, seg);
        uint64_t clr_mask = ~(mask << bit_off);
        a.mov_ri64(RCX, clr_mask);
        a.and_rr64(RAX, RCX);
        a.or_rr64(RAX, R10);
        emit_store(raw_tid, R11, 0, seg);
        // Leave normalized stored value in RAX (for chained assignment `a = b.bf = v`)
        a.mov_rr64(RAX, RDX);
        if (!t.is_unsigned && bit_width < 64u) {
            uint8_t s = (uint8_t)(64u - bit_width);
            a.shl_i64(RAX, s);
            a.sar_i64(RAX, s);
        }
    }

    // NON-RECURSIVE cast helper
    GPUCC_NOINLINE void emit_cast(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        TypeRec f = env->types[from_tid];
        TypeRec t = env->types[to_tid];
        if (t.kind == TY_VOID) return;

        bool f128 = (f.kind == TY_I128 || f.kind == TY_U128);
        bool t128 = (t.kind == TY_I128 || t.kind == TY_U128);
        if (f128 && t128) return;
        if (t128 && !f128) {
            if (f.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (f.kind == TY_U8 || f.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (f.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (f.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (f.kind == TY_I32) a.movsxd_rr(RAX, RAX);
            else if (f.kind == TY_U32) a.mov_rr32(RAX, RAX);
            else if (ty_is_float(f)) {
                if (f.kind == TY_F32) a.cvttss2si64(RAX, XMM0);
                else a.cvttsd2si64(RAX, XMM0);
            }
            int32_t s = alloc_stack(16u, 16u);
            a.mov_mr64(RBP, s, RAX);
            if (t.kind == TY_U128) { a.xor_rr32(RCX, RCX); a.mov_mr64(RBP, s + 8, RCX); }
            else { a.cqo(); a.mov_mr64(RBP, s + 8, RDX); }
            a.lea(RAX, RBP, s, 16u);
            return;
        }
        if (f128 && !t128) {
            if (t.kind == TY_BOOL) {
                a.mov_rm64(RCX, RAX, 8);
                a.mov_rm64(RAX, RAX, 0);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
                return;
            }
            a.mov_rm64(RAX, RAX, 0);
            f = env->types[TID_U64];
            from_tid = TID_U64;
        }
        if (ty_is_agg(t) || t.kind == TY_ARRAY) return;

        bool ff = ty_is_float(f);
        bool tf = ty_is_float(t);

        if (t.kind == TY_BOOL) {
            if (ff) {
                a.pxor_xx(XMM1, XMM1);
                if (f.kind == TY_F32) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_NE, RAX);
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
            }
            return;
        }

        if (!ff && !tf) {
            switch (t.kind) {
                case TY_I8:  a.movsx_rr8(RAX, RAX); break;
                case TY_U8:  a.movzx_rr8(RAX, RAX); break;
                case TY_I16: a.movsx_rr16(RAX, RAX); break;
                case TY_U16: a.movzx_rr16(RAX, RAX); break;
                case TY_I32: if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); break;
                case TY_U32: a.mov_rr32(RAX, RAX); break;
                case TY_ENUM:
                    if (t.size == 1u) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                    else if (t.size == 2u) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                    else if (t.size == 8u) {}
                    else { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                    break;
                default: break;
            }
            return;
        }

        if (!ff && tf) {
            if (f.kind == TY_U64) {
                a.test_rr64(RAX, RAX);
                uint32_t j_neg = a.jcc_rel32(CC_S);
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_neg, a.pos);
                a.mov_rr64(RCX, RAX);
                a.shr_i64(RAX, 1u);
                a.and_ri64(RCX, 1);
                a.or_rr64(RAX, RCX);
                if (t.kind == TY_F32) { a.cvtsi2ss64(XMM0, RAX); a.addss(XMM0, XMM0); }
                else { a.cvtsi2sd64(XMM0, RAX); a.addsd(XMM0, XMM0); }
                a.patch_branch(j_done, a.pos);
            } else {
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
            }
            return;
        }

        if (ff && !tf) {
            if (t.kind == TY_U64) {
                if (f.kind == TY_F32) a.cvtss2sd(XMM0, XMM0);
                a.mov_ri64(RCX, 0x43E0000000000000ull); // 2^63
                a.movq_xr(XMM1, RCX);
                a.ucomisd(XMM0, XMM1);
                uint32_t j_big = a.jcc_rel32(CC_AE);
                a.cvttsd2si64(RAX, XMM0);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_big, a.pos);
                a.subsd(XMM0, XMM1);
                a.cvttsd2si64(RAX, XMM0);
                a.mov_ri64(RCX, 0x8000000000000000ull);
                a.xor_rr64(RAX, RCX);
                a.patch_branch(j_end, a.pos);
            } else {
                if (f.kind == TY_F32) a.cvttss2si64(RAX, XMM0);
                else a.cvttsd2si64(RAX, XMM0);
                if (t.kind == TY_I8) a.movsx_rr8(RAX, RAX);
                else if (t.kind == TY_U8) a.movzx_rr8(RAX, RAX);
                else if (t.kind == TY_I16) a.movsx_rr16(RAX, RAX);
                else if (t.kind == TY_U16) a.movzx_rr16(RAX, RAX);
                else if (t.kind == TY_I32) a.movsxd_rr(RAX, RAX);
                else if (t.kind == TY_U32) a.mov_rr32(RAX, RAX);
            }
            return;
        }

        // float <-> double
        if (f.kind == TY_F32 && t.kind != TY_F32) a.cvtss2sd(XMM0, XMM0);
        else if (f.kind != TY_F32 && t.kind == TY_F32) a.cvtsd2ss(XMM0, XMM0);
    }

    // NON-RECURSIVE binary op helper (LHS in RCX/XMM1, RHS in RAX/XMM0)
    GPUCC_NOINLINE uint32_t emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        TypeRec lt = env->types[ltid];
        TypeRec rt = env->types[rtid];

        bool l128 = (lt.kind == TY_I128 || lt.kind == TY_U128);
        bool r128 = (rt.kind == TY_I128 || rt.kind == TY_U128);
        if (l128 || r128) {
            uint32_t res128 = (lt.kind == TY_U128 || rt.kind == TY_U128) ? TID_U128 : TID_I128;
            if (op == TK_STAR) {
                if (l128) a.mov_rm64(RCX, RCX, 0);
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mul64(RCX);
                int32_t s = alloc_stack(16u, 16u);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16u);
                return res128;
            }
            if (op == TK_SHR && l128) {
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mov_rr64(R10, RCX);
                a.mov_rr64(RCX, RAX);
                a.cmp_ri64(RCX, 64);
                uint32_t j_ge64 = a.jcc_rel32(CC_AE);
                a.mov_rm64(RAX, R10, 0);
                a.shr_cl64(RAX);
                a.mov_rm64(RDX, R10, 8);
                a.shr_cl64(RDX);
                a.test_rr64(RCX, RCX);
                uint32_t j_done1 = a.jcc_rel32(CC_E);
                a.mov_ri64(R11, 64ull);
                a.sub_rr64(R11, RCX);
                a.mov_rr64(RCX, R11);
                a.mov_rm64(R11, R10, 8);
                a.shl_cl64(R11);
                a.or_rr64(RAX, R11);
                uint32_t j_done2 = a.jmp_rel32();
                a.patch_branch(j_ge64, a.pos);
                a.sub_ri64(RCX, 64);
                a.mov_rm64(RAX, R10, 8);
                a.shr_cl64(RAX);
                a.xor_rr32(RDX, RDX);
                a.patch_branch(j_done1, a.pos);
                a.patch_branch(j_done2, a.pos);
                int32_t s = alloc_stack(16u, 16u);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16u);
                return res128;
            }
            if (l128) { a.mov_rm64(RCX, RCX, 0); ltid = (lt.kind == TY_U128) ? TID_U64 : TID_I64; lt = env->types[ltid]; }
            if (r128) { a.mov_rm64(RAX, RAX, 0); rtid = (rt.kind == TY_U128) ? TID_U64 : TID_I64; rt = env->types[rtid]; }
            // Fall through directly into 64-bit integer path (NO recursion!)
            bool is_cmp = (op >= TK_LT && op <= TK_NE);
            if (!is_cmp) {
                // Handle basic 64-bit add/sub/and/or/xor/shl/shr inline
                if (op == TK_PLUS) a.add_rr64(RAX, RCX);
                else if (op == TK_MINUS) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else if (op == TK_AMP) a.and_rr64(RAX, RCX);
                else if (op == TK_PIPE) a.or_rr64(RAX, RCX);
                else if (op == TK_CARET) a.xor_rr64(RAX, RCX);
                else if (op == TK_SHL) { a.mov_rr64(RDX, RAX); a.mov_rr64(RAX, RCX); a.mov_rr64(RCX, RDX); a.shl_cl64(RAX); }
                else if (op == TK_SHR) { a.mov_rr64(RDX, RAX); a.mov_rr64(RAX, RCX); a.mov_rr64(RCX, RDX); if (res128 == TID_U128) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                int32_t s = alloc_stack(16u, 16u);
                a.mov_mr64(RBP, s, RAX);
                if (res128 == TID_U128) { a.xor_rr32(RCX, RCX); a.mov_mr64(RBP, s + 8, RCX); }
                else { a.cqo(); a.mov_mr64(RBP, s + 8, RDX); }
                a.lea(RAX, RBP, s, 16u);
                return res128;
            }
        }

        // Pointer arithmetic
        if (op == TK_PLUS && (lt.kind == TY_PTR || rt.kind == TY_PTR)) {
            if (lt.kind == TY_PTR) {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return ltid;
            } else {
                uint32_t esz = env->types[rt.base].size;
                if (esz > 1u) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rtid;
            }
        }
        if (op == TK_MINUS && lt.kind == TY_PTR) {
            if (rt.kind == TY_PTR) {
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1u) {
                    a.mov_ri64(RCX, (uint64_t)esz);
                    a.cqo();
                    a.idiv64(RCX);
                }
                return TID_I64;
            } else {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                return ltid;
            }
        }

        // Floating-point arithmetic & NaN-safe comparisons
        if (ty_is_float(lt) || ty_is_float(rt)) {
            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
            bool is_f32 = (env->types[ctid].kind == TY_F32);
            if (!ty_is_float(rt)) {
                a.movsd_rr(XMM2, XMM1);
                emit_cast(rtid, ctid);
                a.movsd_rr(XMM1, XMM2);
            } else if (rtid != ctid) {
                emit_cast(rtid, ctid);
            }
            if (!ty_is_float(lt)) {
                a.movsd_rr(XMM2, XMM0);
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, ctid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            } else if (ltid != ctid) {
                a.movsd_rr(XMM2, XMM0);
                a.movsd_rr(XMM0, XMM1);
                emit_cast(ltid, ctid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            }
            switch (op) {
                case TK_PLUS:  if (is_f32) { a.addss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.addsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_MINUS: if (is_f32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_STAR:  if (is_f32) { a.mulss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.mulsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_SLASH: if (is_f32) { a.divss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.divsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_EQ:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); return TID_I32;
                case TK_NE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); return TID_I32;
                case TK_LT:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_LE:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                    a.setcc(CC_AE, RAX); return TID_I32;
                case TK_GT:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_GE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_AE, RAX); return TID_I32;
                default: return ctid;
            }
        }

        // Shifts (result type is promoted LHS)
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            a.mov_rr64(RDX, RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(ltid, pt);
            a.mov_rr64(RCX, RDX);
            bool is64 = (env->types[pt].size == 8u);
            bool is_u = (env->types[pt].is_unsigned != 0u);
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
            return pt;
        }

        uint32_t ctid = (lt.kind == TY_PTR || rt.kind == TY_PTR) ? TID_U64 : ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8u);
        bool is_u = (env->types[ctid].is_unsigned != 0u);
        if (is64) {
            if (!lt.is_unsigned && lt.size < 8u) a.movsxd_rr(RCX, RCX);
            if (!rt.is_unsigned && rt.size < 8u) a.movsxd_rr(RAX, RAX);
        }

        switch (op) {
            case TK_PLUS:
                if (is64) a.add_rr64(RAX, RCX);
                else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_MINUS:
                if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_STAR:
                if (is64) a.imul_rr64(RAX, RCX);
                else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_SLASH:
            case TK_PERCENT:
                a.mov_rr64(R10, RAX);
                a.mov_rr64(RAX, RCX);
                if (is64) {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div64(R10); }
                    else { a.cqo(); a.idiv64(R10); }
                    if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
                } else {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div32(R10); }
                    else { a.cdq(); a.idiv32(R10); }
                    if (op == TK_PERCENT) a.mov_rr32(RAX, RDX);
                    if (!is_u) a.movsxd_rr(RAX, RAX);
                }
                return ctid;
            case TK_AMP:
                if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_PIPE:
                if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_CARET:
                if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_EQ:
            case TK_NE:
            case TK_LT:
            case TK_GT:
            case TK_LE:
            case TK_GE: {
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B : CC_L;
                else if (op == TK_GT) cc = is_u ? CC_A : CC_G;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
            default: return ctid;
        }
    }

    GPUCC_NOINLINE uint32_t emit_branch_cond(uint32_t tid, bool jump_if_false) {
        TypeRec t = env->types[tid];
        if (ty_is_float(t)) {
            a.pxor_xx(XMM1, XMM1);
            if (t.kind == TY_F32) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            a.setcc(CC_NE, RAX);
            a.setcc(CC_P, RCX);
            a.or_rr64(RAX, RCX);
        } else if (t.kind == TY_I128 || t.kind == TY_U128) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
        }
        a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_false ? CC_E : CC_NE);
    }

    inline void emit_push_val(uint32_t tid) {
        TypeRec t = env->types[tid];
        if (ty_is_float(t)) {
            a.sub_ri64(RSP, 16);
            if (t.kind == TY_F32) a.movss_mx(RSP, 0, XMM0);
            else a.movsd_mx(RSP, 0, XMM0);
        } else {
            a.push(RAX);
        }
    }

    inline void emit_pop_lhs(uint32_t tid) {
        TypeRec t = env->types[tid];
        if (ty_is_float(t)) {
            if (t.kind == TY_F32) a.movss_xm(XMM1, RSP, 0);
            else a.movsd_xm(XMM1, RSP, 0);
            a.add_ri64(RSP, 16);
        } else {
            a.pop(RCX);
        }
    }

    inline void emit_narrow_int(uint32_t tid) {
        TypeRec t = env->types[tid];
        switch (t.kind) {
            case TY_BOOL: a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); break;
            case TY_I8:   a.movsx_rr8(RAX, RAX); break;
            case TY_U8:   a.movzx_rr8(RAX, RAX); break;
            case TY_I16:  a.movsx_rr16(RAX, RAX); break;
            case TY_U16:  a.movzx_rr16(RAX, RAX); break;
            case TY_I32:  if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); break;
            case TY_U32:  a.mov_rr32(RAX, RAX); break;
            case TY_ENUM:
                if (t.size == 1u) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (t.size == 2u) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (t.size == 4u) { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                break;
            default: break;
        }
    }

    GPUCC_NOINLINE void emit_inc_dec(uint32_t tid, uint8_t bit_off, uint8_t bit_width, uint8_t seg, bool is_inc, bool is_post) {
        // RAX holds lvalue address on entry
        a.mov_rr64(R10, RAX);
        TypeRec t = env->types[tid];
        emit_load(tid, R10, 0, seg);
        if (bit_width > 0u) emit_bitfield_extract(tid, bit_off, bit_width);

        if (ty_is_float(t)) {
            bool is_f32 = (t.kind == TY_F32);
            if (is_post) a.movsd_rr(XMM2, XMM0);
            if (is_f32) {
                a.mov_ri32(RCX, 0x3F800000u); // 1.0f
                a.movd_xr(XMM1, RCX);
                if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
            } else {
                a.mov_ri64(RCX, 0x3FF0000000000000ull); // 1.0
                a.movq_xr(XMM1, RCX);
                if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
            }
            emit_store(tid, R10, 0, seg);
            if (is_post) a.movsd_rr(XMM0, XMM2);
            return;
        }

        int32_t step = 1;
        if (t.kind == TY_PTR) {
            uint32_t esz = env->types[t.base].size;
            step = (esz > 0u) ? (int32_t)esz : 1;
        }
        if (is_post) a.mov_rr64(R11, RAX);
        if (is_inc) a.add_ri64(RAX, step);
        else a.sub_ri64(RAX, step);
        if (bit_width > 0u) {
            a.push(R11);
            emit_bitfield_store(tid, R10, bit_off, bit_width, seg);
            a.pop(R11);
        } else {
            emit_narrow_int(tid);
            emit_store(tid, R10, 0, seg);
        }
        if (is_post) a.mov_rr64(RAX, R11);
    }

    GPUCC_NOINLINE void emit_local_inc_dec(uint32_t tid, int32_t slot, bool is_inc, bool is_post) {
        TypeRec t = env->types[tid];
        emit_load(tid, RBP, slot);
        if (is_post) a.mov_rr64(R10, RAX);
        int32_t step = 1;
        if (t.kind == TY_PTR) {
            uint32_t esz = env->types[t.base].size;
            step = (esz > 0u) ? (int32_t)esz : 1;
        }
        if (is_inc) a.add_ri64(RAX, step);
        else a.sub_ri64(RAX, step);
        emit_narrow_int(tid);
        emit_store(tid, RBP, slot);
        if (is_post) a.mov_rr64(RAX, R10);
    }

    GPUCC_NOINLINE void emit_call_ret_val(device CallState& cs) {
        TypeRec rt = env->types[cs.rtid];
        if (ty_is_agg(rt) && rt.size > 0u) {
            if (!cs.ret_mem) {
                if (IsArm64Darwin) {
                    A64HfaInfo hfa = classify_a64_hfa(*env, cs.rtid);
                    if (hfa.is_hfa) {
                        uint32_t esz = hfa.is_f32 ? 4u : 8u;
                        for (uint32_t c = 0u; c < hfa.count; c++) {
                            if (hfa.is_f32) a.movss_mx(RBP, cs.ret_slot + int32_t(c * esz), (uint8_t)c);
                            else a.movsd_mx(RBP, cs.ret_slot + int32_t(c * esz), (uint8_t)c);
                        }
                    } else {
                        a.mov_mr64(RBP, cs.ret_slot, uint8_t(FC_A64_PHYS | 0u));
                        if (rt.size > 8u) a.mov_mr64(RBP, cs.ret_slot + 8, uint8_t(FC_A64_PHYS | 1u));
                    }
                } else {
                    SysvClass rc = classify_sysv_agg(*env, cs.rtid);
                    int gp_r = 0, fp_r = 0;
                    if (rc.lo == SYSV_INT) { a.mov_mr64(RBP, cs.ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                    else if (rc.lo == SYSV_SSE) { a.movsd_mx(RBP, cs.ret_slot, (uint8_t)fp_r++); }
                    if (rc.n_eightbytes == 2u) {
                        if (rc.hi == SYSV_INT) { a.mov_mr64(RBP, cs.ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                        else if (rc.hi == SYSV_SSE) { a.movsd_mx(RBP, cs.ret_slot + 8, (uint8_t)fp_r++); }
                    }
                }
            }
            a.lea(RAX, RBP, cs.ret_slot, rt.size);
        } else {
            if (rt.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (rt.kind == TY_U8 || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (rt.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (rt.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (rt.kind == TY_I32) a.movsxd_rr(RAX, RAX);
            else if (rt.kind == TY_U32) a.mov_rr32(RAX, RAX);
            else if (rt.kind == TY_ENUM) {
                if (rt.size == 1u) { if (rt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (rt.size == 2u) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (rt.size == 4u) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            }
        }
    }

    GPUCC_NOINLINE void emit_call_finish(device CallState& cs) {
        if (IsArm64Darwin) {
            uint8_t a64_gp[8] = {
                uint8_t(FC_A64_PHYS | 0u), uint8_t(FC_A64_PHYS | 1u),
                uint8_t(FC_A64_PHYS | 2u), uint8_t(FC_A64_PHYS | 3u),
                uint8_t(FC_A64_PHYS | 4u), uint8_t(FC_A64_PHYS | 5u),
                uint8_t(FC_A64_PHYS | 6u), uint8_t(FC_A64_PHYS | 7u)
            };
            int32_t fn_ptr_slot = 0;
            if (cs.direct_sym < 0) {
                fn_ptr_slot = alloc_call_temp(8u, 8u);
                a.pop(RAX);
                a.mov_mr64(RBP, fn_ptr_slot, RAX);
                a.mark_last_no_promote();
            }
            int gp_idx = 0, fp_idx = 0, stack_qwords = 0;
            bool on_stack[FC_MAX_CALL_ARGS];
            uint8_t arg_reg_base[FC_MAX_CALL_ARGS];
            uint32_t n = cs.nargs;
            for (uint32_t i = 0u; i < n; i++) {
                on_stack[i] = false;
                arg_reg_base[i] = 0u;
                bool is_va_arg_i = cs.is_var && (i >= cs.nparams);
                TypeRec at = env->types[cs.args[i].tid];
                if (is_va_arg_i) {
                    on_stack[i] = true;
                    stack_qwords += (ty_is_agg(at) && at.size > 0u && at.size <= 16u) ? (int)((at.size + 7u) / 8u) : 1;
                } else if (ty_is_agg(at)) {
                    A64HfaInfo hfa = classify_a64_hfa(*env, cs.args[i].tid);
                    if (hfa.is_hfa) {
                        if (fp_idx + hfa.count <= 8) { arg_reg_base[i] = (uint8_t)fp_idx; fp_idx += hfa.count; }
                        else { on_stack[i] = true; stack_qwords += (int)((at.size + 7u) / 8u); }
                    } else if (at.size <= 16u) {
                        int ng = (at.size > 8u) ? 2 : 1;
                        if (gp_idx + ng <= 8) { arg_reg_base[i] = (uint8_t)gp_idx; gp_idx += ng; }
                        else { on_stack[i] = true; stack_qwords += ng; }
                    } else {
                        // >16B struct passed via pointer
                        if (gp_idx < 8) { arg_reg_base[i] = (uint8_t)gp_idx; gp_idx++; }
                        else { on_stack[i] = true; stack_qwords++; }
                    }
                } else if (ty_is_float(at)) {
                    if (fp_idx < 8) { arg_reg_base[i] = (uint8_t)fp_idx; fp_idx++; }
                    else { on_stack[i] = true; stack_qwords++; }
                } else {
                    if (gp_idx < 8) { arg_reg_base[i] = (uint8_t)gp_idx; gp_idx++; }
                    else { on_stack[i] = true; stack_qwords++; }
                }
            }

            int32_t stack_bytes = ((stack_qwords * 8 + 15) & ~15);
            if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

            int32_t stk_off = 0;
            for (uint32_t i = 0u; i < n; i++) {
                if (!on_stack[i]) continue;
                TypeRec at = env->types[cs.args[i].tid];
                if (ty_is_agg(at) && at.size > 16u) {
                    a.lea(RAX, RBP, cs.args[i].rbp_off, at.size);
                    a.mov_mr64(RSP, stk_off, RAX);
                    stk_off += 8;
                } else if (ty_is_agg(at)) {
                    int nq = (int)((at.size + 7u) / 8u);
                    if (nq < 1) nq = 1;
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(RAX, RBP, cs.args[i].rbp_off + q * 8);
                        a.mov_mr64(RSP, stk_off + q * 8, RAX);
                    }
                    stk_off += nq * 8;
                } else {
                    a.mov_rm64(RAX, RBP, cs.args[i].rbp_off);
                    a.mark_last_no_promote();
                    a.mov_mr64(RSP, stk_off, RAX);
                    stk_off += 8;
                }
            }

            if (cs.ret_mem) {
                uint32_t rsz = env->types[cs.rtid].size;
                a.lea(uint8_t(FC_A64_PHYS | 8u), RBP, cs.ret_slot, rsz ? rsz : 8u);
            }
            // Reverse load order when stack_bytes==0 and direct call so the last arg's store & load are adjacent for Step 1E!
            bool rev = (stack_bytes == 0 && cs.direct_sym >= 0 && !cs.ret_mem && n > 0u);
            for (uint32_t k = 0u; k < n; k++) {
                uint32_t i = rev ? (n - 1u - k) : k;
                if (on_stack[i]) continue;
                uint8_t rb = arg_reg_base[i];
                TypeRec at = env->types[cs.args[i].tid];
                if (ty_is_agg(at)) {
                    A64HfaInfo hfa = classify_a64_hfa(*env, cs.args[i].tid);
                    if (hfa.is_hfa) {
                        uint32_t esz = hfa.is_f32 ? 4u : 8u;
                        for (uint32_t c = 0u; c < hfa.count; c++) {
                            if (hfa.is_f32) a.movss_xm((uint8_t)(rb + c), RBP, cs.args[i].rbp_off + int32_t(c * esz));
                            else a.movsd_xm((uint8_t)(rb + c), RBP, cs.args[i].rbp_off + int32_t(c * esz));
                        }
                    } else if (at.size <= 16u) {
                        a.mov_rm64(a64_gp[rb], RBP, cs.args[i].rbp_off);
                        if (at.size > 8u) a.mov_rm64(a64_gp[rb + 1u], RBP, cs.args[i].rbp_off + 8);
                    } else {
                        a.lea(a64_gp[rb], RBP, cs.args[i].rbp_off, at.size);
                    }
                } else if (ty_is_float(at)) {
                    if (at.kind == TY_F32) a.movss_xm(rb, RBP, cs.args[i].rbp_off);
                    else a.movsd_xm(rb, RBP, cs.args[i].rbp_off);
                    a.mark_last_no_promote();
                } else {
                    a.mov_rm64(a64_gp[rb], RBP, cs.args[i].rbp_off);
                    a.mark_last_no_promote();
                }
            }

            if (cs.direct_sym >= 0) a.call_sym((uint32_t)cs.direct_sym);
            else { a.mov_rm64(R10, RBP, fn_ptr_slot); a.mark_last_no_promote(); a.call_r64(R10); }

            if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);

            emit_call_ret_val(cs);
            if (non_call_allocs == cs.saved_non_call_allocs) frame_used = cs.f_before_args;
            return;
        }
        uint8_t gp_regs[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int32_t fn_ptr_slot = 0;
        if (cs.direct_sym < 0) {
            fn_ptr_slot = alloc_call_temp(8u, 8u);
            a.pop(RAX);
            a.mov_mr64(RBP, fn_ptr_slot, RAX);
            a.mark_last_no_promote();
        }

        int gp_idx = cs.ret_mem ? 1 : 0;
        int fp_idx = 0;
        int stack_qwords = 0;
        bool on_stack[FC_MAX_CALL_ARGS];
        uint32_t n = cs.nargs;
        for (uint32_t i = 0u; i < n; i++) {
            on_stack[i] = false;
            TypeRec at = env->types[cs.args[i].tid];
            if (ty_is_agg(at)) {
                if (cs.args[i].is_agg_mem) {
                    on_stack[i] = true;
                    stack_qwords += (int)((at.size + 7u) / 8u);
                } else {
                    int ng = (cs.args[i].cls_lo == SYSV_INT ? 1 : 0) + (cs.args[i].n_eb == 2u && cs.args[i].cls_hi == SYSV_INT ? 1 : 0);
                    int nf = (cs.args[i].cls_lo == SYSV_SSE ? 1 : 0) + (cs.args[i].n_eb == 2u && cs.args[i].cls_hi == SYSV_SSE ? 1 : 0);
                    if (gp_idx + ng <= 6 && fp_idx + nf <= 8) { gp_idx += ng; fp_idx += nf; }
                    else { on_stack[i] = true; stack_qwords += (int)((at.size + 7u) / 8u); }
                }
            } else if (ty_is_float(at)) {
                if (fp_idx < 8) fp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            } else {
                if (gp_idx < 6) gp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            }
        }

        int32_t stack_bytes = ((stack_qwords * 8 + 15) & ~15);
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11);
        if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

        int32_t stk_off = 0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!on_stack[i]) continue;
            TypeRec at = env->types[cs.args[i].tid];
            if (ty_is_agg(at)) {
                int nq = (int)((at.size + 7u) / 8u);
                for (int q = 0; q < nq; q++) {
                    a.mov_rm64(RAX, RBP, cs.args[i].rbp_off + q * 8);
                    a.mov_mr64(RSP, stk_off + q * 8, RAX);
                }
                stk_off += nq * 8;
            } else {
                a.mov_rm64(RAX, RBP, cs.args[i].rbp_off);
                a.mark_last_no_promote();
                a.mov_mr64(RSP, stk_off, RAX);
                stk_off += 8;
            }
        }

        gp_idx = 0;
        fp_idx = 0;
        if (cs.ret_mem) {
            uint32_t rsz = env->types[cs.rtid].size;
            a.lea(gp_regs[gp_idx++], RBP, cs.ret_slot, rsz ? rsz : 8u);
        }
        for (uint32_t i = 0u; i < n; i++) {
            if (on_stack[i]) continue;
            TypeRec at = env->types[cs.args[i].tid];
            if (ty_is_agg(at)) {
                if (cs.args[i].cls_lo == SYSV_INT) a.mov_rm64(gp_regs[gp_idx++], RBP, cs.args[i].rbp_off);
                else if (cs.args[i].cls_lo == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, cs.args[i].rbp_off);
                if (cs.args[i].n_eb == 2u) {
                    if (cs.args[i].cls_hi == SYSV_INT) a.mov_rm64(gp_regs[gp_idx++], RBP, cs.args[i].rbp_off + 8);
                    else if (cs.args[i].cls_hi == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, cs.args[i].rbp_off + 8);
                }
            } else if (ty_is_float(at)) {
                if (at.kind == TY_F32) a.movss_xm((uint8_t)fp_idx++, RBP, cs.args[i].rbp_off);
                else a.movsd_xm((uint8_t)fp_idx++, RBP, cs.args[i].rbp_off);
                a.mark_last_no_promote();
            } else {
                a.mov_rm64(gp_regs[gp_idx++], RBP, cs.args[i].rbp_off);
                a.mark_last_no_promote();
            }
        }

        if (cs.is_var || cs.nparams == 0u) a.mov_ri32(RAX, (uint32_t)fp_idx);

        if (cs.direct_sym >= 0) a.call_sym((uint32_t)cs.direct_sym);
        else { a.mov_rm64(R10, RBP, fn_ptr_slot); a.mark_last_no_promote(); a.call_r64(R10); }

        if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);
        a.mov_rm64(RSP, RSP, 0);

        emit_call_ret_val(cs);
        if (non_call_allocs == cs.saved_non_call_allocs) frame_used = cs.f_before_args;
    }

    GPUCC_NOINLINE void emit_emit_call_arg_store(device CallState& cs, uint32_t atid) {
        TypeRec ft = env->types[cs.fn_tid];
        uint32_t idx = cs.nargs;
        if (idx < cs.nparams && ft.members_start + idx < env->max_params) {
            uint32_t ptid = env->params[ft.members_start + idx].type_id;
            TypeRec pt = env->types[ptid];
            if (!ty_is_agg(pt) || pt.kind == TY_I128 || pt.kind == TY_U128) {
                emit_cast(atid, ptid);
                atid = ptid;
            }
        } else {
            TypeRec at = env->types[atid];
            if (at.kind == TY_F32) { emit_cast(atid, TID_F64); atid = TID_F64; }
            else if (ty_is_int(at) && at.size < 4u) {
                uint32_t p = ty_int_promote(*env, atid);
                emit_cast(atid, p);
                atid = p;
            }
        }
        if (idx < FC_MAX_CALL_ARGS) {
            ArgSlot as = {};
            as.tid = atid;
            TypeRec at = env->types[atid];
            if (ty_is_agg(at)) {
                uint32_t sz = at.size ? ((at.size + 7u) & ~7u) : 8u;
                as.rbp_off = alloc_call_temp(sz, 8u);
                emit_store(atid, RBP, as.rbp_off);
                SysvClass sc_cls = classify_sysv_agg(*env, atid);
                as.cls_lo = sc_cls.lo; as.cls_hi = sc_cls.hi; as.n_eb = sc_cls.n_eightbytes;
                as.is_agg_mem = (sc_cls.n_eightbytes == 0u && at.size > 0u) ? 1u : 0u;
            } else {
                as.rbp_off = alloc_call_temp(8u, 8u);
                if (ty_is_float(at)) {
                    if (at.kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                    else a.movsd_mx(RBP, as.rbp_off, XMM0);
                } else {
                    a.mov_mr64(RBP, as.rbp_off, RAX);
                }
                a.mark_last_no_promote();
            }
            cs.args[idx] = as;
            cs.nargs = idx + 1u;
        }
    }

    GPUCC_NOINLINE void emit_begin_call(uint32_t fn_tid, int32_t direct_sym) {
        if (call_sp >= FC_MAX_CALLS) { err_code = -12; return; }
        TypeRec ft = env->types[fn_tid];
        uint32_t rtid = (ft.kind == TY_FUNC) ? ft.base : TID_I32;
        uint32_t nparams = (ft.kind == TY_FUNC) ? ft.members_count : 0u;
        bool is_var = (ft.kind == TY_FUNC) && (ft.is_variadic != 0u);
        TypeRec rt = env->types[rtid];
        bool ret_mem = false;
        int32_t ret_slot = 0;
        if (ty_is_agg(rt) && rt.size > 0u) {
            uint32_t rslot_sz = (rt.size + 7u) & ~7u;
            uint32_t rslot_al = (rt.align > 8u) ? rt.align : 8u;
            ret_slot = alloc_stack(rslot_sz, rslot_al);
            if (IsArm64Darwin) {
                A64HfaInfo hfa = classify_a64_hfa(*env, rtid);
                if (!hfa.is_hfa && rt.size > 16u) ret_mem = true;
            } else {
                if (classify_sysv_agg(*env, rtid).n_eightbytes == 0u) ret_mem = true;
            }
        }
        device CallState& cs = sc->call_stack[call_sp++];
        cs.fn_tid = fn_tid;
        cs.rtid = rtid;
        cs.direct_sym = direct_sym;
        cs.ret_slot = ret_slot;
        cs.f_before_args = frame_used;
        cs.nparams = nparams;
        cs.nargs = 0u;
        cs.ret_mem = ret_mem ? 1u : 0u;
        cs.is_var = is_var ? 1u : 0u;
        cs.saved_non_call_allocs = non_call_allocs;
    }

    inline bool is_builtin_tok(uint8_t k) const {
        return (k >= TK_BUILTIN_VA_START && k <= TK_BUILTIN_ALLOCA)
            || k == TK_BUILTIN_OFFSETOF;
    }

    // Check if token span [s, e) is a pure compile-time constant expression (no runtime identifiers/calls)
    GPUCC_NOINLINE bool is_pure_const_arg_span(uint32_t s, uint32_t e) const {
        if (s >= e) return false;
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_INT || k == TK_CHAR || k == TK_FLOAT || k == TK_STR ||
                k == TK_LPAREN || k == TK_RPAREN ||
                k == TK_PLUS || k == TK_MINUS || k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
                k == TK_SHL || k == TK_SHR || k == TK_LT || k == TK_GT || k == TK_LE || k == TK_GE ||
                k == TK_EQ || k == TK_NE || k == TK_AMP || k == TK_CARET || k == TK_PIPE ||
                k == TK_LAND || k == TK_LOR || k == TK_BANG || k == TK_TILDE ||
                k == TK_QUEST || k == TK_COLON) {
                continue;
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OBJ_SIZE) {
                if (p + 1u < e && cur.kinds[p + 1u] == TK_LPAREN) {
                    int pd = 1;
                    p += 2u;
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
                int32_t li = find_local(h, cur.src + no, nl);
                if (li >= 0) {
                    if (sc->locals[li].kind == 3u || sc->locals[li].known_kind == 1u) continue;
                    return false;
                }
                int32_t sid = find_global_sym_cached(h, cur.src + no, nl);
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) continue;
                if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2u &&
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

    // Non-recursive helper: evaluate a single atomic constant cond span [s, e) (no top-level && / || splitting)
    GPUCC_NOINLINE bool try_eval_const_cond_atom(uint32_t s, uint32_t e, thread int64_t& out_val) const {
        bool inv = false;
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
            if (s < e && cur.kinds[s] == TK_BANG) {
                bool has_binop = false;
                int bpd = 0;
                for (uint32_t bp = s + 1u; bp < e; bp++) {
                    uint8_t bk = cur.kinds[bp];
                    if (bk == TK_LPAREN || bk == TK_LBRACK || bk == TK_LBRACE) bpd++;
                    else if (bk == TK_RPAREN || bk == TK_RBRACK || bk == TK_RBRACE) { if (bpd > 0) bpd--; }
                    else if (bpd == 0 && (bk == TK_LOR || bk == TK_LAND || bk == TK_QUEST ||
                                          bk == TK_PIPE || bk == TK_CARET || bk == TK_EQ || bk == TK_NE ||
                                          bk == TK_LT || bk == TK_LE || bk == TK_GT || bk == TK_GE ||
                                          bk == TK_SHL || bk == TK_SHR || bk == TK_SLASH || bk == TK_PERCENT ||
                                          (bp > s + 1u && (bk == TK_PLUS || bk == TK_MINUS || bk == TK_STAR || bk == TK_AMP)))) {
                        has_binop = true; break;
                    }
                }
                if (!has_binop) {
                    while (s < e && cur.kinds[s] == TK_BANG) { inv = !inv; s++; peeled = true; }
                }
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
        if (s < e && cur.kinds[s] == TK_BUILTIN_CONSTANT_P && s + 1u < e && cur.kinds[s + 1u] == TK_LPAREN) {
            uint32_t p = s + 2u; int pd = 1;
            while (p < e && pd > 0) {
                if (cur.kinds[p] == TK_LPAREN) pd++;
                else if (cur.kinds[p] == TK_RPAREN) pd--;
                p++;
            }
            if (p == e) {
                int64_t v = is_pure_const_arg_span(s + 2u, e - 1u) ? 1ll : 0ll;
                out_val = inv ? (v == 0ll ? 1ll : 0ll) : v;
                return true;
            }
        }
        if (s < e && cur.kinds[s] == TK_BUILTIN_TYPES_COMPAT && s + 1u < e && cur.kinds[s + 1u] == TK_LPAREN) {
            uint32_t p = s + 2u; int pd = 1;
            while (p < e && pd > 0) {
                if (cur.kinds[p] == TK_LPAREN) pd++;
                else if (cur.kinds[p] == TK_RPAREN) pd--;
                p++;
            }
            if (p == e) {
                TokCursor cc = cur;
                cc.pos = s + 2u; cc.end = e;
                LocalTypedefTable lt = get_ltabs();
                uint32_t t1 = fc_parse_type_name(cc, *env, &lt);
                cc.match(TK_COMMA);
                uint32_t t2 = fc_parse_type_name(cc, *env, &lt);
                cc.match(TK_RPAREN);
                int64_t v = ty_are_compatible(*env, t1, t2) ? 1ll : 0ll;
                out_val = inv ? (v == 0ll ? 1ll : 0ll) : v;
                return true;
            }
        }
        {
            LocalTypedefTable lt = get_ltabs();
            int64_t v = 0ll;
            if (eval_const_ternary_span(cur, *env, &lt, s, e, v)) {
                out_val = inv ? (v == 0ll ? 1ll : 0ll) : v;
                return true;
            }
        }
        return false;
    }

    // Try to evaluate a simple compile-time constant condition span [s, e) (supports !, __builtin_expect, __builtin_constant_p(...), __builtin_types_compatible_p(...), const exprs/ternary, chained top-level && / ||)
    GPUCC_NOINLINE bool try_eval_const_cond(uint32_t s, uint32_t e, thread int64_t& out_val) const {
        if (try_eval_const_cond_atom(s, e, out_val)) return true;
        // Strip outer parens / __builtin_expect wrapping the whole expression; only peel `!` if `!(...)` wraps the whole expression!
        bool inv = false;
        while (s < e) {
            if (cur.kinds[s] == TK_LPAREN && cur.kinds[e - 1u] == TK_RPAREN) {
                int pd = 0; bool wraps = true;
                for (uint32_t p = s; p + 1u < e; p++) {
                    if (cur.kinds[p] == TK_LPAREN) pd++;
                    else if (cur.kinds[p] == TK_RPAREN) { pd--; if (pd == 0) { wraps = false; break; } }
                }
                if (wraps) { s++; e--; continue; }
            }
            if (cur.kinds[s] == TK_BANG) {
                uint32_t nb = (s + 1u < e && cur.kinds[s + 1u] == TK_BANG) ? 2u : 1u;
                if (s + nb + 1u < e && cur.kinds[s + nb] == TK_LPAREN && cur.kinds[e - 1u] == TK_RPAREN) {
                    int pd = 0; bool wraps = true;
                    for (uint32_t p = s + nb; p + 1u < e; p++) {
                        if (cur.kinds[p] == TK_LPAREN) pd++;
                        else if (cur.kinds[p] == TK_RPAREN) { pd--; if (pd == 0) { wraps = false; break; } }
                    }
                    if (wraps) { if (nb == 1u) inv = !inv; s += nb + 1u; e--; continue; }
                }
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
                    s = s + 2u; e = comma; continue;
                }
            }
            break;
        }
        // Check if there are any top-level || or &&
        bool has_lor = false, has_land = false;
        {
            int pd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = cur.kinds[p];
                if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) pd++;
                else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (pd > 0) pd--; }
                else if (pd == 0) {
                    if (k == TK_LOR) has_lor = true;
                    else if (k == TK_LAND) has_land = true;
                }
            }
        }
        if (!has_lor && !has_land) return false;
        // Evaluate top-level OR of ANDs iteratively (exact C precedence: && tighter than ||)
        bool all_or_known = true;
        uint32_t or_s = s;
        while (or_s <= e) {
            int pd = 0;
            uint32_t or_e = e;
            for (uint32_t p = or_s; p < e; p++) {
                uint8_t k = cur.kinds[p];
                if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) pd++;
                else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (pd > 0) pd--; }
                else if (pd == 0 && k == TK_LOR) { or_e = p; break; }
            }
            // Evaluate AND chain [or_s, or_e)
            bool any_and_false = false;
            bool all_and_known = true;
            uint32_t and_s = or_s;
            while (and_s <= or_e) {
                int pd2 = 0;
                uint32_t and_e = or_e;
                for (uint32_t p = and_s; p < or_e; p++) {
                    uint8_t k = cur.kinds[p];
                    if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) pd2++;
                    else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (pd2 > 0) pd2--; }
                    else if (pd2 == 0 && k == TK_LAND) { and_e = p; break; }
                }
                int64_t av = 0ll;
                if (try_eval_const_cond_atom(and_s, and_e, av)) {
                    if (av == 0ll) { any_and_false = true; break; }
                } else {
                    all_and_known = false;
                }
                if (and_e >= or_e) break;
                and_s = and_e + 1u;
            }
            if (!any_and_false && all_and_known) {
                out_val = inv ? 0ll : 1ll;
                return true;
            }
            if (!any_and_false && !all_and_known) all_or_known = false;
            if (or_e >= e) break;
            or_s = or_e + 1u;
        }
        if (all_or_known) {
            out_val = inv ? 1ll : 0ll;
            return true;
        }
        return false;
    }

    GPUCC_NOINLINE void clear_all_known_const_locals() {
        for (uint32_t i = fn_local_base; i < num_locals; i++) {
            if (sc->locals[i].kind == 0u && (sc->locals[i].known_kind == 1u || sc->locals[i].known_kind == 2u)) {
                sc->locals[i].known_kind = 0u;
            }
        }
    }

    GPUCC_NOINLINE void invalidate_mutated_locals(uint32_t span_s, uint32_t span_e) {
        if (span_e > cur.end) span_e = cur.end;
        bool any_known = false;
        for (uint32_t i = fn_local_base; i < num_locals; i++) {
            if (sc->locals[i].kind == 0u && (sc->locals[i].known_kind == 1u || sc->locals[i].known_kind == 2u)) { any_known = true; break; }
        }
        if (!any_known) return;
        for (uint32_t p = span_s; p < span_e; p++) {
            if (cur.kinds[p] != TK_IDENT) continue;
            bool mut = false;
            if (p + 1u < span_e) {
                uint8_t nk = cur.kinds[p + 1u];
                if (fc_is_assign_op(nk) || nk == TK_INC || nk == TK_DEC) mut = true;
            }
            if (!mut && p > span_s) {
                uint8_t pk = cur.kinds[p - 1u];
                if (pk == TK_AMP || pk == TK_INC || pk == TK_DEC) mut = true;
                else if (pk == TK_LPAREN && p >= span_s + 2u && cur.kinds[p - 2u] == TK_AMP) mut = true;
            }
            if (!mut) continue;
            int32_t li = find_local(cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
            if (li >= 0 && (uint32_t)li >= fn_local_base && sc->locals[li].kind == 0u &&
                (sc->locals[li].known_kind == 1u || sc->locals[li].known_kind == 2u)) {
                sc->locals[li].known_kind = 0u;
            }
        }
    }

    GPUCC_NOINLINE bool try_eval_scalar_const_init(uint32_t s, uint32_t e, uint32_t target_tid, thread int64_t& out_val) const {
        if (target_tid >= env->max_types) return false;
        TypeRec tt = env->types[target_tid];
        if (!ty_is_int(tt)) return false;
        LocalTypedefTable lt = get_ltabs();
        bool ok = eval_const_ternary_span(cur, *env, &lt, s, e, out_val);
        if (!ok && tt.kind == TY_BOOL) ok = try_eval_const_cond(s, e, out_val);
        if (ok && tt.kind == TY_BOOL) out_val = (out_val != 0ll) ? 1ll : 0ll;
        return ok;
    }

    GPUCC_NOINLINE void skip_stmt_tokens() {
        uint32_t guard = 0u;
        uint32_t open_ifs = 0u;
        uint32_t open_dos = 0u;
        while (cur.pos < cur.end && cur.kind() != TK_EOF && guard++ < 65536u) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACE || k == TK_SEMI) {
                if (k == TK_LBRACE) {
                    uint32_t m = cur.ts->d_match[cur.pos];
                    if (m != UINT32_MAX && m < cur.end) cur.pos = m + 1u;
                    else cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                } else {
                    cur.pos++;
                }
                while (open_dos > 0u && cur.kind() == TK_WHILE) {
                    open_dos--;
                    cur.pos++;
                    if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    cur.match(TK_SEMI);
                }
                if (open_ifs > 0u && cur.match(TK_ELSE)) {
                    open_ifs--;
                    continue;
                }
                break;
            }
            if (k == TK_IF) {
                open_ifs++;
                cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                continue;
            }
            if (k == TK_DO) {
                open_dos++;
                cur.pos++;
                continue;
            }
            if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
                cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                continue;
            }
            if (k == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
            cur.pos++;
        }
    }

    GPUCC_NOINLINE void skip_expr_to_delim(uint8_t d1, uint8_t d2) {
        int pd = 0, bd = 0, kd = 0;
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd == 0 && (d1 == TK_RPAREN || d2 == TK_RPAREN)) return; if (pd > 0) pd--; }
            else if (k == TK_LBRACE) bd++;
            else if (k == TK_RBRACE) { if (bd == 0) return; bd--; }
            else if (k == TK_LBRACK) kd++;
            else if (k == TK_RBRACK) { if (kd > 0) kd--; }
            else if (pd == 0 && bd == 0 && kd == 0 && (k == d1 || k == d2 || k == TK_SEMI)) return;
            cur.pos++;
        }
    }

    GPUCC_NOINLINE void emit_zero_mem(int32_t rbp_off, uint32_t sz) {
        if (sz == 0u) return;
        if (sz <= 32u) {
            a.xor_rr32(RAX, RAX);
            uint32_t o = 0u;
            while (o + 8u <= sz) { a.mov_mr64(RBP, rbp_off + (int32_t)o, RAX); o += 8u; }
            while (o + 4u <= sz) { a.mov_mr32(RBP, rbp_off + (int32_t)o, RAX); o += 4u; }
            while (o + 2u <= sz) { a.mov_mr16(RBP, rbp_off + (int32_t)o, RAX); o += 2u; }
            while (o < sz)       { a.mov_mr8(RBP, rbp_off + (int32_t)o, RAX); o++; }
        } else {
            a.xor_rr32(RAX, RAX);
            a.lea(RDI, RBP, rbp_off, sz);
            a.mov_ri32(RCX, sz);
            a.rep_stosb();
        }
    }

    GPUCC_NOINLINE void emit_str_to_local(uint32_t tok_pos, int32_t rbp_off, uint32_t arr_sz) {
        uint32_t save_p = cur.pos;
        cur.pos = tok_pos;
        bool is_wide = (cur.tok_flags() & TF_WIDE) != 0u;
        uint32_t w = 0u;
        while (cur.kind() == TK_STR) {
            device const char* s = cur.tok_str();
            uint32_t l = cur.tok_len();
            uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e && w < arr_sz) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (uchar)s[i++];
                if (is_wide) {
                    if (w + 4u <= arr_sz) {
                        a.mov_ri32(RAX, (uint32_t)ch);
                        a.mov_mr32(RBP, rbp_off + (int32_t)w, RAX);
                    }
                    w += 4u;
                } else {
                    a.mov_ri32(RAX, (uint32_t)(ch & 0xFF));
                    a.mov_mr8(RBP, rbp_off + (int32_t)w, RAX);
                    w++;
                }
            }
            cur.pos++;
        }
        cur.pos = save_p;
    }

    GPUCC_NOINLINE void emit_sym_addr(uint8_t dst_reg, uint32_t sid) {
        if (!IsArm64Darwin && (env->compile_flags & CF_KERNEL_MODEL) != 0u) {
            a.mov_sym_32s(dst_reg, sid);
        } else {
            a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM);
        }
    }

    GPUCC_NOINLINE void emit_ident_load(uint32_t tok_pos, bool want_addr, thread ExprVal& out_ev) {
        uint64_t h = cur.ts->d_val[tok_pos];
        uint32_t noff = cur.ts->d_off[tok_pos];
        uint32_t nlen = cur.ts->d_len[tok_pos];
        device const char* nm = cur.src + noff;

        // __func__ / __FUNCTION__ / __PRETTY_FUNCTION__
        if ((nlen == 8u && dev_streq_cstr(nm, 8u, "__func__")) ||
            (nlen == 12u && dev_streq_cstr(nm, 12u, "__FUNCTION__")) ||
            (nlen == 19u && dev_streq_cstr(nm, 19u, "__PRETTY_FUNCTION__"))) {
            SymRec fs = env->syms[func_sym_id];
            uint32_t ro = add_dev_cstr_rodata(tu_str_ptr(*env, cur.src, fs.name_off), fs.name_len);
            if (!sizeof_depth) a.lea_rip_reloc(RAX, ro, 0, REL_RODATA);
            uint32_t arr_tid = tu_make_array(*env, TID_I8, fs.name_len + 1u, true);
            out_ev = ExprVal{sizeof_depth ? arr_tid : TID_CHARPTR, 0u, 0u, 0u, 0u};
            return;
        }

        int32_t li = find_local(h, nm, nlen);
        if (li >= 0) {
            LocalVar lv = sc->locals[li];
            if (lv.kind == 3u) { // local enumval
                if (!sizeof_depth) a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                out_ev = ExprVal{TID_I32, 0u, 0u, 0u, 0u};
                return;
            }
            if (lv.kind == 1u) { // local static var (sym_id in rbp_off)
                uint32_t sid = (uint32_t)lv.rbp_off;
                TypeRec vt = env->types[lv.type_id];
                uint8_t as = ty_get_as(vt);
                if (want_addr || vt.kind == TY_ARRAY || ty_is_agg(vt) || vt.kind == TY_FUNC) {
                    if (!sizeof_depth) emit_sym_addr(RAX, sid);
                    out_ev = ExprVal{lv.type_id, (uint8_t)(vt.kind != TY_FUNC), 0u, 0u, as};
                } else {
                    if (!sizeof_depth) {
                        emit_sym_addr(RAX, sid);
                        emit_load(lv.type_id, RAX, 0, as);
                    }
                    out_ev = ExprVal{lv.type_id, 1u, 0u, 0u, as};
                }
                return;
            }
            if (lv.kind == 4u) { // VLA ptr stored in stack slot
                if (!sizeof_depth) a.mov_rm64(RAX, RBP, lv.rbp_off);
                out_ev = ExprVal{lv.type_id, 0u, 0u, 0u, 0u};
                return;
            }
            // Normal stack local / param
            TypeRec vt = env->types[lv.type_id];
            uint8_t as = ty_get_as(vt);
            if (want_addr || vt.kind == TY_ARRAY || ty_is_agg(vt) || vt.kind == TY_VA_LIST) {
                if (!sizeof_depth) {
                    if (lv.known_kind <= 2u) sc->locals[li].known_kind = 5u;
                    a.lea(RAX, RBP, lv.rbp_off, vt.size ? vt.size : 8u);
                }
                out_ev = ExprVal{lv.type_id, 1u, 0u, 0u, as};
            } else {
                if (!sizeof_depth) emit_load(lv.type_id, RBP, lv.rbp_off, as);
                out_ev = ExprVal{lv.type_id, 1u, 0u, 0u, as};
            }
            return;
        }

        // Global / enum / function symbol
        int32_t sid = find_global_sym_cached(h, nm, nlen);
        if (sid >= 0) {
            SymRec sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL) {
                if (!sizeof_depth) a.mov_ri64(RAX, (uint64_t)sr.val);
                out_ev = ExprVal{TID_I32, 0u, 0u, 0u, 0u};
                return;
            }
            if (sr.kind == SYM_FUNC) {
                if (!sizeof_depth) emit_sym_addr(RAX, (uint32_t)sid);
                out_ev = ExprVal{sr.type_id, 0u, 0u, 0u, 0u};
                return;
            }
            if (sr.section == SEC_REGVAR) {
                uint8_t rr = RSP;
                if (sr.asm_name_len > 0u) {
                    device const char* rn = tu_str_ptr(*env, cur.src, sr.asm_name_off);
                    uint32_t rl = sr.asm_name_len;
                    if (rl > 0u && rn[0] == '%') { rn++; rl--; }
                    if (asm_streq_cstr(rn, rl, "rbp") || asm_streq_cstr(rn, rl, "ebp")) rr = RBP;
                    else if (asm_streq_cstr(rn, rl, "rbx") || asm_streq_cstr(rn, rl, "ebx")) rr = RBX;
                    else rr = RSP;
                }
                if (!sizeof_depth) a.mov_rr64(RAX, rr);
                out_ev = ExprVal{sr.type_id, 0u, 0u, 0u, 0u};
                return;
            }
            TypeRec vt = env->types[sr.type_id];
            uint8_t as = ty_get_as(vt);
            if (want_addr || vt.kind == TY_ARRAY || ty_is_agg(vt) || vt.kind == TY_VA_LIST) {
                if (!sizeof_depth) emit_sym_addr(RAX, (uint32_t)sid);
                out_ev = ExprVal{sr.type_id, 1u, 0u, 0u, as};
            } else {
                if (!sizeof_depth) {
                    emit_sym_addr(RAX, (uint32_t)sid);
                    emit_load(sr.type_id, RAX, 0, as);
                }
                out_ev = ExprVal{sr.type_id, 1u, 0u, 0u, as};
            }
            return;
        }

        // Implicit extern function declaration (C89 fallback)
        TypeRec ft = {};
        ft.kind = TY_FUNC; ft.is_complete = 1u; ft.base = TID_I32; ft.is_variadic = 1u;
        uint32_t ftid = tu_alloc_type(*env, ft);
        SymRec nsr = {};
        nsr.name_hash = h; nsr.name_off = tag_cur_off(noff); nsr.name_len = nlen;
        nsr.type_id = ftid; nsr.kind = SYM_FUNC; nsr.linkage = LINK_EXTERN; nsr.section = SEC_UNDEF;
        int32_t nsid = tu_add_sym(*env, env->sym_hash, nsr);
        if (!sizeof_depth && nsid >= 0) emit_sym_addr(RAX, (uint32_t)nsid);
        out_ev = ExprVal{ftid, 0u, 0u, 0u, 0u};
    }

    inline int32_t lookup_direct_func_sym(uint32_t tok_pos) const {
        uint64_t h = cur.ts->d_val[tok_pos];
        uint32_t noff = cur.ts->d_off[tok_pos];
        uint32_t nlen = cur.ts->d_len[tok_pos];
        device const char* nm = cur.src + noff;
        if (find_local(h, nm, nlen) >= 0) return -1;
        int32_t sid = find_global_sym_cached(h, nm, nlen);
        if (sid >= 0 && env->syms[sid].kind == SYM_FUNC) return sid;
        if (sid < 0) return -2; // implicit extern
        return -1;
    }

    // ---- Main Zero-Recursion Continuation-VM Loop ----
    GPUCC_NOINLINE void vm_step_stmt() {
        switch (0) { default: {

                if (cur.pos >= cur.end || cur.kind() == TK_EOF || cur.kind() == TK_RBRACE) break;
                uint8_t k = cur.kind();
                if (k == TK_SEMI) { cur.pos++; break; }
                if (k == TK_STATIC_ASSERT) {
                    cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); break;
                }
                if (k == TK_ASM) {
                    if (!IsArm64Darwin) {
                        vm_push(FuncVmFrame{VM_ASM, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        cur.pos++;
                        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
                        if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        cur.match(TK_SEMI);
                    }
                    break;
                }
                if (try_parse_pragma_pack(cur, *env)) break;

                // Compound block `{ ... }`
                if (k == TK_LBRACE) {
                    cur.pos++;
                    push_scope();
                    vm_push(FuncVmFrame{VM_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // Label `ident:`
                if (k == TK_IDENT && cur.kind(1u) == TK_COLON) {
                    uint64_t lr_h = cur.tok_val();
                    uint32_t lr_o = cur.tok_off();
                    uint32_t lr_l = cur.tok_len();
                    bool has_fwd_goto = false;
                    for (uint32_t g = 0u; g < num_gotos; g++) {
                        GotoPatch gp = sc->gotos[g];
                        if (gp.inline_id == cur_inline_id && gp.hash == lr_h && gp.len == lr_l &&
                            dev_streq(cur.src + lr_o, lr_l, tu_str_ptr(*env, cur.src, gp.off), gp.len)) {
                            has_fwd_goto = true;
                            break;
                        }
                    }
                    if (has_fwd_goto) clear_all_known_const_locals();
                    else invalidate_mutated_locals(cur.pos, cur.end);
                    stmt_returned = false;
                    uint32_t lo_t = tag_cur_off(cur.tok_off());
                    if (num_labels < FC_MAX_LABELS) {
                        sc->labels[num_labels++] = LabelRec{cur.tok_val(), lo_t, cur.tok_len(), a.pos, cur_inline_id};
                    }
                    a.clabel(lo_t, cur.tok_len(), cur_inline_id);
                    cur.pos += 2u;
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // GNU `__label__ a, b;`
                if (k == TK_IDENT && dev_streq_cstr(cur.tok_str(), cur.tok_len(), "__label__")) {
                    while (cur.pos < cur.end && cur.kind() != TK_SEMI) cur.pos++;
                    cur.match(TK_SEMI);
                    break;
                }

                // `case expr:` / `case lo ... hi:`
                if (k == TK_CASE) {
                    clear_all_known_const_locals();
                    stmt_returned = false;
                    cur.pos++;
                    LocalTypedefTable lt = get_ltabs();
                    int64_t lo = eval_const_expr_lt(cur, *env, &lt);
                    int64_t hi = lo;
                    uint8_t is_rng = 0u;
                    if (cur.match(TK_ELLIPSIS)) {
                        hi = eval_const_expr_lt(cur, *env, &lt);
                        is_rng = 1u;
                    }
                    cur.match(TK_COLON);
                    if (switch_depth > 0u && num_cases < FC_MAX_CASES) {
                        sc->cases[num_cases++] = SwitchCaseRec{lo, hi, a.pos, 0u, is_rng, 0u};
                        sc->switches[switch_depth - 1u].case_count++;
                    }
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `default:`
                if (k == TK_DEFAULT) {
                    clear_all_known_const_locals();
                    stmt_returned = false;
                    cur.pos++; cur.match(TK_COLON);
                    if (switch_depth > 0u) {
                        sc->switches[switch_depth - 1u].default_pos = (int32_t)a.pos;
                    }
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `if (cond) stmt [else stmt]`
                if (k == TK_IF) {
                    cur.pos++; cur.match(TK_LPAREN);
                    uint32_t cs = cur.pos;
                    int pd = 1; uint32_t ce = cs;
                    while (ce < cur.end && pd > 0) {
                        uint8_t tk = cur.kinds[ce];
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { pd--; if (pd == 0) break; }
                        ce++;
                    }
                    uint8_t top_if = (par_in_chunk && par_ifchain_top && vm_sp == 0u) ? 1u : 0u;
                    if (top_if) par_ifchain_top = false;
                    int64_t cv = 0;
                    if (!top_if && pd == 0 && try_eval_const_cond(cs, ce, cv)) {
                        uint32_t save_after_cond = ce + 1u;
                        cur.pos = save_after_cond;
                        if (cv != 0) {
                            vm_push(FuncVmFrame{VM_IF, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        } else {
                            skip_stmt_tokens();
                            uint32_t body_e = cur.pos;
                            bool has_lbl = false;
                            for (uint32_t lp = save_after_cond; lp + 1u < body_e; lp++) {
                                if (cur.kinds[lp] == TK_IDENT && cur.kinds[lp + 1u] == TK_COLON) {
                                    uint8_t pk = (lp > save_after_cond) ? cur.kinds[lp - 1u] : TK_LBRACE;
                                    if (pk == TK_LBRACE || pk == TK_SEMI || pk == TK_RBRACE || pk == TK_COLON) {
                                        has_lbl = true;
                                        break;
                                    }
                                }
                            }
                            if (!has_lbl) {
                                if (cur.match(TK_ELSE)) {
                                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                }
                                break;
                            }
                            cur.pos = cs;
                        }
                    }
                    vm_push(FuncVmFrame{VM_IF, 0u, 0u, top_if, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `while (cond) stmt`
                if (k == TK_WHILE) {
                    {
                        uint32_t save_p = cur.pos;
                        cur.pos = save_p + 1u;
                        if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        skip_stmt_tokens();
                        invalidate_mutated_locals(save_p, cur.pos);
                        cur.pos = save_p;
                    }
                    cur.pos++; cur.match(TK_LPAREN);
                    uint32_t top = a.pos;
                    if (loop_depth < FC_MAX_LOOPS) {
                        sc->loops[loop_depth++] = LoopFrame{num_breaks, num_conts, num_locals, 0u, {0u, 0u, 0u}};
                    }
                    uint32_t j_cont = num_conts;
                    if (num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = UINT32_MAX;
                    if (runtime_cf_depth < 255u) runtime_cf_depth++;
                    vm_push(FuncVmFrame{VM_WHILE, 0u, 1u, 0u, top, 0u, j_cont, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `do stmt while (cond);`
                if (k == TK_DO) {
                    {
                        uint32_t save_p = cur.pos;
                        cur.pos++;
                        skip_stmt_tokens();
                        if (cur.match(TK_WHILE) && cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        invalidate_mutated_locals(save_p, cur.pos);
                        cur.pos = save_p;
                    }
                    cur.pos++;
                    uint32_t top = a.pos;
                    if (loop_depth < FC_MAX_LOOPS) {
                        sc->loops[loop_depth++] = LoopFrame{num_breaks, num_conts, num_locals, 0u, {0u, 0u, 0u}};
                    }
                    if (runtime_cf_depth < 255u) runtime_cf_depth++;
                    vm_push(FuncVmFrame{VM_DO, 0u, 1u, 0u, top, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `for (init; cond; step) stmt`
                if (k == TK_FOR) {
                    {
                        uint32_t save_p = cur.pos;
                        cur.pos++;
                        if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        skip_stmt_tokens();
                        invalidate_mutated_locals(save_p, cur.pos);
                        cur.pos = save_p;
                    }
                    cur.pos++; cur.match(TK_LPAREN);
                    push_scope();
                    if (loop_depth < FC_MAX_LOOPS) {
                        sc->loops[loop_depth++] = LoopFrame{num_breaks, num_conts, num_locals, 0u, {0u, 0u, 0u}};
                    }
                    if (runtime_cf_depth < 255u) runtime_cf_depth++;
                    if (cur.match(TK_SEMI)) {
                        vm_push(FuncVmFrame{VM_FOR, 1u, 1u, 0u, a.pos, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        LocalTypedefTable lt = get_ltabs();
                        if (fc_is_type_name_start(cur, *env, &lt)) {
                            vm_push(FuncVmFrame{VM_FOR, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_DECL_INIT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else {
                            vm_push(FuncVmFrame{VM_FOR, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                    }
                    break;
                }

                // `switch (expr) stmt` (with compile-time constant switch pruning for kernel cmpxchg/xchg/etc.!)
                if (k == TK_SWITCH) {
                    if (cur.kind(1u) == TK_LPAREN) {
                        uint32_t cond_s = cur.pos + 2u;
                        uint32_t p = cond_s; int pd = 1;
                        while (p < cur.end && pd > 0) {
                            uint8_t tk = cur.kinds[p];
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { pd--; if (pd == 0) break; }
                            p++;
                        }
                        int64_t sw_val = 0;
                        if (pd == 0 && p + 1u < cur.end && cur.kinds[p + 1u] == TK_LBRACE &&
                            is_range_pure_const(cond_s, p, sw_val)) {
                            uint32_t body_lbrace = p + 1u;
                            uint32_t body_rbrace = (cur.ts->d_match[body_lbrace] != UINT32_MAX && cur.ts->d_match[body_lbrace] < cur.end)
                                                   ? cur.ts->d_match[body_lbrace] : cur.end;
                            uint32_t pick = find_const_switch_arm(body_lbrace, body_rbrace, sw_val);
                            uint32_t after_rb = (body_rbrace < cur.end) ? (body_rbrace + 1u) : cur.end;
                            if (pick == UINT32_MAX) { cur.pos = after_rb; break; }
                            uint32_t b_start = num_breaks;
                            if (loop_depth < FC_MAX_LOOPS) {
                                sc->loops[loop_depth++] = LoopFrame{b_start, num_conts, num_locals, 1u, {0u, 0u, 0u}};
                            }
                            push_scope();
                            uint32_t saved_end = cur.end;
                            cur.pos = pick;
                            cur.end = body_rbrace;
                            vm_push(FuncVmFrame{VM_SWITCH, 2u, 0u, 0u, saved_end, after_rb, b_start, num_rets, 0, 0, {}});
                            break;
                        }
                    }
                    cur.pos++; cur.match(TK_LPAREN);
                    vm_push(FuncVmFrame{VM_SWITCH, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }

                // `break;`
                if (k == TK_BREAK) {
                    cur.pos++; cur.match(TK_SEMI);
                    if (loop_depth > 0u && has_cleanup_in(sc->loops[loop_depth - 1u].local_base)) {
                        emit_cleanups_down_to(sc->loops[loop_depth - 1u].local_base);
                    }
                    if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = a.jmp_rel32();
                    break;
                }

                // `continue;`
                if (k == TK_CONTINUE) {
                    cur.pos++; cur.match(TK_SEMI);
                    if (loop_depth > 0u) {
                        for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
                            if (!sc->loops[li].is_switch) {
                                if (has_cleanup_in(sc->loops[li].local_base)) emit_cleanups_down_to(sc->loops[li].local_base);
                                break;
                            }
                        }
                    }
                    if (num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = a.jmp_rel32();
                    break;
                }

                // `goto label;`
                if (k == TK_GOTO) {
                    cur.pos++;
                    if (cur.kind() == TK_IDENT) {
                        uint32_t j = a.jmp_rel32();
                        if (num_gotos < FC_MAX_GOTOS) {
                            sc->gotos[num_gotos++] = GotoPatch{cur.tok_val(), tag_cur_off(cur.tok_off()), cur.tok_len(), j, cur_inline_id};
                        }
                        cur.pos++;
                    }
                    cur.match(TK_SEMI);
                    break;
                }

                // `return [expr];`
                if (k == TK_RETURN) {
                    cur.pos++;
                    if (cur.match(TK_SEMI)) {
                        if (has_cleanup_in(fn_local_base)) emit_cleanups_down_to(fn_local_base);
                        if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = a.jmp_rel32();
                        stmt_returned = true;
                    } else {
                        vm_push(FuncVmFrame{VM_RETURN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                    break;
                }

                // Local declaration vs expression statement
                LocalTypedefTable lt = get_ltabs();
                if (fc_is_type_name_start(cur, *env, &lt)) {
                    vm_push(FuncVmFrame{VM_DECL_INIT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}}); // flag=1 -> consume ';' and discard val
                }
                break;
            
        } break; }
    }

    GPUCC_NOINLINE void vm_step_ctrl(FuncVmFrame fr) {
        switch (fr.kind) {
        case VM_BLOCK: {

                if (cur.pos >= cur.end || cur.kind() == TK_EOF || cur.kind() == TK_RBRACE) {
                    cur.match(TK_RBRACE);
                    pop_scope();
                } else if (par_desc != nullptr &&
                           (par_desc->mode == PAR_SEQ || par_desc->mode == PAR_IFCHAIN) &&
                           !par_desc->skel_ok && cur.pos == par_desc->seq_start_tok) {
                    par_desc->hole_ir_pos     = a.pos;
                    par_desc->suffix_skel_pos = a.pos;
                    par_desc->skel_frame_used = max_frame_used;
                    par_desc->skel_cont_pos   = UINT32_MAX;
                    par_desc->skel_brk_pos    = UINT32_MAX;
                    if (loop_depth > 0u) {
                        par_desc->has_outer_loop = 1u;
                        par_outer_loop_depth = (int32_t)loop_depth;
                    }
                    snapshot_par_state(*par_desc);
                    par_desc->skel_ok = 1u;
                    cur.pos = par_desc->seq_end_tok;
                    vm_push(FuncVmFrame{VM_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    if (stmt_returned && cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                        // Sound dead-code skip after unconditional return: stop at closing '}' or any label/case/default (never mistake ternary `:` for a label!)
                        uint32_t sp_pos = cur.pos;
                        int bd = 0, qd = 0;
                        bool hit_lbl = false;
                        while (sp_pos < cur.end) {
                            uint8_t pk = cur.kinds[sp_pos];
                            if (pk == TK_EOF) break;
                            if (pk == TK_LBRACE) { bd++; sp_pos++; continue; }
                            if (pk == TK_RBRACE) {
                                if (bd == 0) break;
                                bd--; sp_pos++; continue;
                            }
                            if (pk == TK_QUEST) { qd++; sp_pos++; continue; }
                            if (pk == TK_COLON && qd > 0) { qd--; sp_pos++; continue; }
                            if (pk == TK_CASE || pk == TK_DEFAULT ||
                                (qd == 0 && pk == TK_IDENT && sp_pos + 1u < cur.end && cur.kinds[sp_pos + 1u] == TK_COLON)) {
                                hit_lbl = true;
                                break;
                            }
                            sp_pos++;
                        }
                        if (!hit_lbl) {
                            cur.pos = sp_pos;
                            stmt_returned = false;
                            vm_push(FuncVmFrame{VM_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        } else if (bd == 0) {
                            cur.pos = sp_pos;
                            stmt_returned = false;
                        }
                    }
                    stmt_returned = false;
                    vm_push(FuncVmFrame{VM_BLOCK, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                }
                break;
            
        } break;
        case VM_IF: {

                if (fr.phase == 0u) {
                    ExprVal cv = val_pop();
                    cur.match(TK_RPAREN);
                    stmt_returned = false;
                    uint8_t cf_inc = 0u;
                    if (!par_in_chunk && runtime_cf_depth < 255u) { runtime_cf_depth++; cf_inc = 1u; }
                    uint32_t j_else = emit_branch_cond(ty_decay(*env, cv.type_id), true);
                    vm_push(FuncVmFrame{VM_IF, 1u, cf_inc, fr.flag, j_else, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    stmt_returned = false;
                    if (par_in_chunk && fr.flag != 0u && par_chunk_res != nullptr) {
                        if (cur.pos < cur.end && cur.kind() == TK_ELSE) {
                            cur.pos++;
                            uint32_t j_end = a.jmp_rel32();
                            if (par_chunk_res->num_exits < 128u) {
                                par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                            } else {
                                par_chunk_abort = true;
                            }
                            a.patch_branch(fr.u0, a.pos);
                            if (cur.kind() == TK_IF) par_ifchain_top = true;
                            vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else if (cur.pos >= cur.end && par_ifchain_has_more) {
                            uint32_t j_end = a.jmp_rel32();
                            if (par_chunk_res->num_exits < 128u) {
                                par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                            } else {
                                par_chunk_abort = true;
                            }
                            a.patch_branch(fr.u0, a.pos);
                        } else {
                            a.patch_branch(fr.u0, a.pos);
                        }
                    } else if (cur.match(TK_ELSE)) {
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(fr.u0, a.pos);
                        vm_push(FuncVmFrame{VM_IF, 2u, fr.op, 0u, j_end, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                        a.patch_branch(fr.u0, a.pos);
                    }
                } else if (fr.phase == 2u) {
                    stmt_returned = false;
                    if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                    a.patch_branch(fr.u0, a.pos);
                } else if (fr.phase == 3u) {
                    // Constant-true `if`: skip untaken `else` branch without referencing dead symbols
                    if (cur.match(TK_ELSE)) skip_stmt_tokens();
                }
                break;
            
        } break;
        case VM_WHILE: {

                if (fr.phase == 0u) {
                    ExprVal cv = val_pop();
                    cur.match(TK_RPAREN);
                    uint32_t j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);
                    vm_push(FuncVmFrame{VM_WHILE, 1u, fr.op, 0u, fr.u0, j_exit, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    stmt_returned = false;
                    if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                    if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                        par_desc->skel_cont_pos = fr.u0;
                    }
                    a.patch_branch(a.jmp_rel32(), fr.u0);
                    a.patch_branch(fr.u1, a.pos);
                    if (loop_depth > 0u) {
                        if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                            par_desc->skel_brk_pos = a.pos;
                            par_outer_loop_depth = -1;
                        }
                        LoopFrame lf = sc->loops[--loop_depth];
                        for (uint32_t i = lf.break_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], a.pos);
                        for (uint32_t i = lf.cont_start; i < num_conts; i++) {
                            if (sc->cont_patches[i] != UINT32_MAX) a.patch_branch(sc->cont_patches[i], fr.u0);
                        }
                        num_breaks = lf.break_start;
                        num_conts = lf.cont_start;
                    }
                }
                break;
            
        } break;
        case VM_DO: {

                if (fr.phase == 0u) {
                    uint32_t cond_pos = a.pos;
                    if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                        par_desc->skel_cont_pos = cond_pos;
                    }
                    if (loop_depth > 0u) {
                        LoopFrame lf = sc->loops[loop_depth - 1u];
                        for (uint32_t i = lf.cont_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cond_pos);
                        num_conts = lf.cont_start;
                    }
                    cur.match(TK_WHILE);
                    cur.match(TK_LPAREN);
                    vm_push(FuncVmFrame{VM_DO, 1u, fr.op, 0u, fr.u0, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    stmt_returned = false;
                    if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                    ExprVal cv = val_pop();
                    cur.match(TK_RPAREN);
                    cur.match(TK_SEMI);
                    uint32_t j_back = emit_branch_cond(ty_decay(*env, cv.type_id), false);
                    a.patch_branch(j_back, fr.u0);
                    if (loop_depth > 0u) {
                        if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                            par_desc->skel_brk_pos = a.pos;
                            par_outer_loop_depth = -1;
                        }
                        LoopFrame lf = sc->loops[--loop_depth];
                        for (uint32_t i = lf.break_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], a.pos);
                        num_breaks = lf.break_start;
                        num_conts = lf.cont_start;
                    }
                }
                break;
            
        } break;
        case VM_FOR: {

                if (fr.phase == 0u) {
                    if (fr.flag) { val_pop(); cur.match(TK_SEMI); }
                    vm_push(FuncVmFrame{VM_FOR, 1u, fr.op, 0u, a.pos, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    uint32_t cond_top = a.pos;
                    if (cur.match(TK_SEMI)) {
                        // Infinite loop until break
                        uint32_t step_tok = cur.pos;
                        int pd = 0;
                        while (cur.pos < cur.end) {
                            uint8_t tk = cur.kind();
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                            cur.pos++;
                        }
                        uint32_t body_tok = cur.pos + (cur.kind() == TK_RPAREN ? 1u : 0u);
                        cur.pos = body_tok;
                        vm_push(FuncVmFrame{VM_FOR, 4u, fr.op, 0u, cond_top, UINT32_MAX, step_tok, body_tok, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        vm_push(FuncVmFrame{VM_FOR, 2u, fr.op, 0u, cond_top, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else if (fr.phase == 2u) {
                    ExprVal cv = val_pop();
                    cur.match(TK_SEMI);
                    uint32_t j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);
                    uint32_t step_tok = cur.pos;
                    // Skip step to find body token
                    int pd = 0;
                    while (cur.pos < cur.end) {
                        uint8_t tk = cur.kind();
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        cur.pos++;
                    }
                    uint32_t body_tok = cur.pos + (cur.kind() == TK_RPAREN ? 1u : 0u);
                    cur.pos = body_tok;
                    vm_push(FuncVmFrame{VM_FOR, 4u, fr.op, 0u, fr.u0, j_exit, step_tok, body_tok, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 4u) {
                    // After body: patch continue -> step_pos, compile step, jump back to cond_top
                    uint32_t after_body_tok = cur.pos;
                    uint32_t step_pos = a.pos;
                    if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                        par_desc->skel_cont_pos = step_pos;
                    }
                    if (loop_depth > 0u) {
                        LoopFrame lf = sc->loops[loop_depth - 1u];
                        for (uint32_t i = lf.cont_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], step_pos);
                        num_conts = lf.cont_start;
                    }
                    cur.pos = fr.u2;
                    if (cur.kind() != TK_RPAREN) {
                        vm_push(FuncVmFrame{VM_FOR, 3u, fr.op, 0u, fr.u0, fr.u1, after_body_tok, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        stmt_returned = false;
                        if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                        cur.pos = after_body_tok;
                        a.patch_branch(a.jmp_rel32(), fr.u0);
                        if (fr.u1 != UINT32_MAX) a.patch_branch(fr.u1, a.pos);
                        if (loop_depth > 0u) {
                            if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                                par_desc->skel_brk_pos = a.pos;
                                par_outer_loop_depth = -1;
                            }
                            LoopFrame lf = sc->loops[--loop_depth];
                            for (uint32_t i = lf.break_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], a.pos);
                            num_breaks = lf.break_start;
                            num_conts = lf.cont_start;
                        }
                        pop_scope();
                    }
                } else {
                    // phase 3: after step expr
                    stmt_returned = false;
                    if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                    val_pop();
                    cur.pos = fr.u2;
                    a.patch_branch(a.jmp_rel32(), fr.u0);
                    if (fr.u1 != UINT32_MAX) a.patch_branch(fr.u1, a.pos);
                    if (loop_depth > 0u) {
                        if (par_desc != nullptr && par_outer_loop_depth > 0 && loop_depth == (uint32_t)par_outer_loop_depth) {
                            par_desc->skel_brk_pos = a.pos;
                            par_outer_loop_depth = -1;
                        }
                        LoopFrame lf = sc->loops[--loop_depth];
                        for (uint32_t i = lf.break_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], a.pos);
                        num_breaks = lf.break_start;
                        num_conts = lf.cont_start;
                    }
                    pop_scope();
                }
                break;
            
        } break;
        case VM_SWITCH: {

                if (fr.phase == 2u) {
                    bool done = (cur.pos >= cur.end || cur.kind() == TK_EOF || cur.kind() == TK_RBRACE);
                    if (!done && cur.kind() == TK_BREAK) {
                        cur.pos++; cur.match(TK_SEMI);
                        if (loop_depth > 0u && has_cleanup_in(sc->loops[loop_depth - 1u].local_base)) {
                            emit_cleanups_down_to(sc->loops[loop_depth - 1u].local_base);
                        }
                        done = true;
                    } else if (!done && (cur.kind() == TK_CASE || cur.kind() == TK_DEFAULT) &&
                               (num_breaks > fr.u2 || num_rets > fr.u3)) {
                        done = true;
                    }
                    if (done) {
                        stmt_returned = false;
                        pop_scope();
                        if (loop_depth > 0u) loop_depth--;
                        uint32_t exit_pos = a.pos;
                        for (uint32_t bi = fr.u2; bi < num_breaks; bi++) {
                            a.patch_branch(sc->break_patches[bi], exit_pos);
                        }
                        num_breaks = fr.u2;
                        cur.end = fr.u0;
                        cur.pos = fr.u1;
                        break;
                    }
                    if (cur.kind() == TK_CASE) {
                        cur.pos++;
                        LocalTypedefTable lt = get_ltabs();
                        eval_const_expr_lt(cur, *env, &lt);
                        if (cur.match(TK_ELLIPSIS)) eval_const_expr_lt(cur, *env, &lt);
                        cur.match(TK_COLON);
                        vm_push(fr);
                        break;
                    }
                    if (cur.kind() == TK_DEFAULT) {
                        cur.pos++; cur.match(TK_COLON);
                        vm_push(fr);
                        break;
                    }
                    vm_push(FuncVmFrame{VM_SWITCH, 2u, 0u, 0u, fr.u0, fr.u1, fr.u2, num_rets, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                if (fr.phase == 0u) {
                    ExprVal ev = val_pop();
                    cur.match(TK_RPAREN);
                    uint32_t etid = ty_int_promote(*env, ty_decay(*env, ev.type_id));
                    emit_cast(ev.type_id, etid);
                    int32_t slot = alloc_stack(8u, 8u);
                    a.mov_mr64(RBP, slot, RAX);
                    uint32_t dj = a.jmp_rel32();
                    if (par_desc != nullptr && par_desc->mode == PAR_SWITCH &&
                        !par_desc->skel_ok && cur.pos == par_desc->split_lbrace) {
                        par_desc->sw_j_disp       = dj;
                        par_desc->sw_expr_slot    = slot;
                        par_desc->sw_expr_tid     = etid;
                        par_desc->hole_ir_pos     = a.pos;
                        par_desc->suffix_skel_pos = a.pos;
                        par_desc->skel_frame_used = max_frame_used;
                        par_desc->skel_cont_pos   = UINT32_MAX;
                        par_desc->skel_brk_pos    = UINT32_MAX;
                        if (loop_depth > 0u) {
                            par_desc->has_outer_loop = 1u;
                            par_outer_loop_depth = (int32_t)loop_depth;
                        }
                        snapshot_par_state(*par_desc);
                        par_desc->skel_ok = 1u;
                        cur.pos = par_desc->split_rbrace + 1u;
                        break;
                    }
                    if (switch_depth < FC_MAX_SWITCHES) {
                        sc->switches[switch_depth++] = SwitchFrame{dj, num_cases, 0u, -1, num_breaks, etid, slot};
                    }
                    uint8_t cf_inc = 0u;
                    if (runtime_cf_depth < 255u) { runtime_cf_depth++; cf_inc = 1u; }
                    vm_push(FuncVmFrame{VM_SWITCH, 1u, cf_inc, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    stmt_returned = false;
                    if (fr.op != 0u && runtime_cf_depth > 0u) runtime_cf_depth--;
                    uint32_t j_end = a.jmp_rel32();
                    if (switch_depth > 0u) {
                        SwitchFrame sw = sc->switches[--switch_depth];
                        a.patch_branch(sw.dispatch_jmp, a.pos);
                        bool is64 = (env->types[sw.expr_tid].size == 8u);
                        a.mov_rm64(RAX, RBP, sw.expr_slot);
                        bool has_range = false;
                        uint32_t non_def_cnt = 0u;
                        int64_t min_val = 0ll, max_val = 0ll;
                        for (uint32_t i = 0u; i < sw.case_count; i++) {
                            SwitchCaseRec c = sc->cases[sw.case_start + i];
                            if (c.is_default) continue;
                            if (c.is_range) { has_range = true; continue; }
                            if (non_def_cnt == 0u) { min_val = max_val = c.val; }
                            else {
                                if (c.val < min_val) min_val = c.val;
                                if (c.val > max_val) max_val = c.val;
                            }
                            non_def_cnt++;
                        }
                        bool use_jt = (!has_range && non_def_cnt >= 8u &&
                                       min_val >= -2147483648ll && max_val <= 2147483647ll &&
                                       (max_val - min_val) >= 0ll && (max_val - min_val) < 512ll &&
                                       (uint64_t)(max_val - min_val + 1ll) <= (uint64_t)non_def_cnt * 4ull);
                        if (use_jt) {
                            uint32_t span = (uint32_t)(max_val - min_val + 1ll);
                            if (min_val != 0ll) a.sub_ri64(RAX, (int32_t)min_val);
                            a.cmp_ri64(RAX, (int32_t)span);
                            uint32_t j_def = a.jcc_rel32(CC_AE);
                            a.jt_br();
                            uint32_t jt_base = a.emit_jt_slot(0u);
                            uint32_t def_tgt = (sw.default_pos >= 0) ? (uint32_t)sw.default_pos : a.jt_end_pos(jt_base, span);
                            a.patch_jt_slot(jt_base, 0u, def_tgt);
                            for (uint32_t k = 1u; k < span; k++) a.emit_jt_slot(def_tgt);
                            for (uint32_t i = 0u; i < sw.case_count; i++) {
                                SwitchCaseRec c = sc->cases[sw.case_start + i];
                                if (c.is_default) continue;
                                a.patch_jt_slot(jt_base, (uint32_t)(c.val - min_val), c.target_pos);
                            }
                            a.patch_branch(j_def, def_tgt);
                        } else {
                            for (uint32_t i = 0u; i < sw.case_count; i++) {
                                SwitchCaseRec c = sc->cases[sw.case_start + i];
                                if (c.is_default) continue;
                                if (!c.is_range) {
                                    bool fits_i32 = (c.val >= -2147483648ll && c.val <= 2147483647ll);
                                    if (fits_i32) {
                                        if (is64) a.cmp_ri64(RAX, (int32_t)c.val);
                                        else a.cmp_ri32(RAX, (int32_t)c.val);
                                    } else if (is64) { a.mov_ri64(RCX, (uint64_t)c.val); a.cmp_rr64(RAX, RCX); }
                                    else { a.mov_ri32(RCX, (uint32_t)(int32_t)c.val); a.cmp_rr32(RAX, RCX); }
                                    a.patch_branch(a.jcc_rel32(CC_E), c.target_pos);
                                } else {
                                    a.mov_ri64(RCX, (uint64_t)c.val);
                                    a.cmp_rr64(RAX, RCX);
                                    uint32_t j_skip = a.jcc_rel32(CC_L);
                                    a.mov_ri64(RCX, (uint64_t)c.hi_val);
                                    a.cmp_rr64(RAX, RCX);
                                    a.patch_branch(a.jcc_rel32(CC_LE), c.target_pos);
                                    a.patch_branch(j_skip, a.pos);
                                }
                            }
                            if (sw.default_pos >= 0) {
                                a.patch_branch(a.jmp_rel32(), (uint32_t)sw.default_pos);
                            }
                        }
                        a.patch_branch(j_end, a.pos);
                        for (uint32_t i = sw.break_start; i < num_breaks; i++) {
                            a.patch_branch(sc->break_patches[i], a.pos);
                        }
                        num_breaks = sw.break_start;
                        num_cases = sw.case_start;
                    } else {
                        a.patch_branch(j_end, a.pos);
                    }
                }
                break;
            
        } break;
        case VM_RETURN: {

                ExprVal rv = val_pop();
                cur.match(TK_SEMI);
                stmt_returned = true;
                TypeRec rt = env->types[ret_tid];
                if (rt.kind != TY_VOID) {
                    if (ty_is_agg(rt) && rt.size > 0u) {
                        if (sret_rbp_off != 0) {
                            a.mov_rm64(RDI, RBP, sret_rbp_off);
                            a.mov_rr64(RSI, RAX);
                            a.mov_ri32(RCX, rt.size);
                            a.rep_movsb();
                            a.mov_rm64(RAX, RBP, sret_rbp_off);
                        } else if (IsArm64Darwin) {
                            a.mov_rr64(R10, RAX);
                            A64HfaInfo hfa = classify_a64_hfa(*env, ret_tid);
                            if (hfa.is_hfa) {
                                uint32_t esz = hfa.is_f32 ? 4u : 8u;
                                for (uint32_t c = 0u; c < hfa.count; c++) {
                                    if (hfa.is_f32) a.movss_xm((uint8_t)c, R10, int32_t(c * esz));
                                    else a.movsd_xm((uint8_t)c, R10, int32_t(c * esz));
                                }
                            } else {
                                a.mov_rm64(uint8_t(FC_A64_PHYS | 0u), R10, 0);
                                if (rt.size > 8u) a.mov_rm64(uint8_t(FC_A64_PHYS | 1u), R10, 8);
                            }
                        } else {
                            SysvClass rc = classify_sysv_agg(*env, ret_tid);
                            a.mov_rr64(R10, RAX);
                            int gp_r = 0, fp_r = 0;
                            if (rc.lo == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 0); gp_r++; }
                            else if (rc.lo == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 0); }
                            if (rc.n_eightbytes == 2u) {
                                if (rc.hi == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 8); gp_r++; }
                                else if (rc.hi == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 8); }
                            }
                        }
                    } else {
                        emit_cast(ty_decay(*env, rv.type_id), ret_tid);
                    }
                }
                if (has_cleanup_in(fn_local_base)) {
                    if (rt.kind != TY_VOID && !ty_is_agg(rt)) {
                        int32_t rtmp = alloc_stack(8u, 8u);
                        if (ty_is_float(rt)) a.movsd_mx(RBP, rtmp, 0u);
                        else a.mov_mr64(RBP, rtmp, RAX);
                        emit_cleanups_down_to(fn_local_base);
                        if (ty_is_float(rt)) a.movsd_xm(0u, RBP, rtmp);
                        else a.mov_rm64(RAX, RBP, rtmp);
                    } else if (rt.kind == TY_VOID) {
                        emit_cleanups_down_to(fn_local_base);
                    } else if (IsArm64Darwin) {
                        int32_t r0 = alloc_stack(8u, 8u), r1 = alloc_stack(8u, 8u);
                        a.mov_mr64(RBP, r0, uint8_t(FC_A64_PHYS | 0u));
                        if (rt.size > 8u) a.mov_mr64(RBP, r1, uint8_t(FC_A64_PHYS | 1u));
                        emit_cleanups_down_to(fn_local_base);
                        a.mov_rm64(uint8_t(FC_A64_PHYS | 0u), RBP, r0);
                        if (rt.size > 8u) a.mov_rm64(uint8_t(FC_A64_PHYS | 1u), RBP, r1);
                    } else {
                        int32_t r0 = alloc_stack(8u, 8u), r1 = alloc_stack(8u, 8u);
                        a.mov_mr64(RBP, r0, RAX); a.mov_mr64(RBP, r1, RDX);
                        emit_cleanups_down_to(fn_local_base);
                        a.mov_rm64(RAX, RBP, r0); a.mov_rm64(RDX, RBP, r1);
                    }
                }
                if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = a.jmp_rel32();
                break;
            
        } break;
        default: break;
        }
    }

    GPUCC_NOINLINE void vm_step_decl_init(FuncVmFrame fr) {
        switch (0) { default: {

                uint32_t base_tid = fr.u0;
                uint16_t dflags = (uint16_t)(fr.u1 & 0xFFFFu);
                uint16_t dalign = (uint16_t)(fr.u1 >> 16);
                if (fr.phase == 0u) {
                    // GNU `__auto_type x = expr;`
                    if (cur.kind() == TK_AUTO_TYPE || (cur.kind() == TK_CONST && cur.kind(1u) == TK_AUTO_TYPE)) {
                        if (cur.kind() == TK_CONST) cur.pos++;
                        cur.pos++; // consume __auto_type
                        if (cur.kind() == TK_IDENT) {
                            uint32_t nt = cur.pos++;
                            cur.match(TK_ASSIGN);
                            vm_push(FuncVmFrame{VM_DECL_INIT, 5u, 0u, 0u, 0u, 0u, 0u, nt, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else {
                            cur.match(TK_SEMI);
                        }
                        break;
                    }
                    LocalTypedefTable lt = get_ltabs();
                    DeclAttrInfo battr = {};
                    base_tid = decl_parse_type_spec_iter(cur, *env, dflags, dalign, &lt, &battr);
                    if (cur.match(TK_SEMI)) break;
                    int32_t base_csid = -1;
                    if (battr.cleanup_len > 0u) {
                        base_csid = find_global_sym_cached(battr.cleanup_hash,
                                                           cur.src + battr.cleanup_off, battr.cleanup_len);
                    }
                    fr.u0 = base_tid;
                    fr.u1 = (uint32_t)dflags | ((uint32_t)dalign << 16);
                    fr.i1 = base_csid;
                    fr.phase = 1u;
                }
                if (fr.phase == 5u) {
                    // Complete `__auto_type ident = rhs;`
                    ExprVal rhs = val_pop();
                    uint32_t nt = fr.u3;
                    uint32_t dtid = ty_decay(*env, rhs.type_id);
                    TypeRec vt = env->types[dtid];
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8u, vt.align ? vt.align : 8u);
                    if (!sizeof_depth) emit_store(dtid, RBP, slot);
                    add_local(cur.ts->d_val[nt], cur.ts->d_off[nt], cur.ts->d_len[nt], dtid, slot, 0u);
                    cur.match(TK_SEMI);
                    break;
                }
                if (fr.phase == 2u) {
                    ExprVal iv = val_pop();
                    int32_t slot = fr.i0;
                    uint32_t dtid = fr.u3;
                    emit_cast(ty_decay(*env, iv.type_id), dtid);
                    emit_store(dtid, RBP, slot);
                    if (cur.match(TK_COMMA)) {
                        vm_push(FuncVmFrame{VM_DECL_INIT, 1u, 0u, 0u, fr.u0, fr.u1, 0u, 0u, 0, fr.i1, {}});
                    } else {
                        cur.match(TK_SEMI);
                    }
                    break;
                }
                if (fr.phase == 3u) {
                    // After VLA length expression
                    ExprVal nv = val_pop(); (void)nv;
                    uint32_t elem_sz = env->types[fr.u2].size;
                    if (elem_sz > 1u) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                    a.add_ri64(RAX, 15);
                    a.and_ri64(RAX, -16);
                    a.sub_rr64(RSP, RAX);
                    int32_t slot = alloc_stack(8u, 8u);
                    a.mov_mr64(RBP, slot, RSP);
                    uint32_t ptid = tu_make_ptr(*env, fr.u2);
                    uint32_t nt = fr.u3;
                    if (nt != UINT32_MAX) {
                        add_local(cur.ts->d_val[nt], cur.ts->d_off[nt], cur.ts->d_len[nt], ptid, slot, 4u);
                    }
                    if (cur.match(TK_COMMA)) {
                        vm_push(FuncVmFrame{VM_DECL_INIT, 1u, 0u, 0u, fr.u0, fr.u1, 0u, 0u, 0, fr.i1, {}});
                    } else {
                        cur.match(TK_SEMI);
                    }
                    break;
                }
                if (fr.phase == 4u) {
                    // After VM_LOCAL_INIT
                    if (cur.match(TK_COMMA)) {
                        vm_push(FuncVmFrame{VM_DECL_INIT, 1u, 0u, 0u, fr.u0, fr.u1, 0u, 0u, 0, fr.i1, {}});
                    } else {
                        cur.match(TK_SEMI);
                    }
                    break;
                }
                // phase 1: parse one declarator
                if (cur.pos >= cur.end || cur.kind() == TK_SEMI || cur.kind() == TK_EOF) { cur.match(TK_SEMI); break; }
                uint32_t name_tok = UINT32_MAX;
                uint16_t lf = dflags, la = dalign;
                DeclAttrInfo dattr = {};
                LocalTypedefTable lt = get_ltabs();
                // Check for VLA pattern `ident [ expr ]` where expr is not compile-time constant
                uint32_t save_p = cur.pos;
                uint32_t dtid = decl_parse_declarator_iter(cur, *env, base_tid, name_tok, false, &lt, &lf, &la, &dattr);
                skip_gnu_attrs(cur, *env, lf, la, &dattr.asm_off, &dattr.asm_len, &dattr);

                if (name_tok != UINT32_MAX && !(lf & SF_TYPEDEF) && !(lf & SF_STATIC) && !(lf & SF_EXTERN)) {
                    TypeRec dt = env->types[dtid];
                    if (dt.kind == TY_ARRAY && (ty_get_vla(dt) || (dt.array_len == 0u && cur.kind() != TK_ASSIGN))) {
                        // Re-parse inside `[ ... ]` to emit runtime VLA size!
                        uint32_t lp = save_p;
                        while (lp < cur.pos && cur.kinds[lp] != TK_LBRACK) lp++;
                        if (lp < cur.pos && cur.kinds[lp + 1u] != TK_RBRACK) {
                            cur.pos = lp + 1u;
                            vm_push(FuncVmFrame{VM_DECL_INIT, 3u, 0u, 0u, fr.u0, fr.u1, dt.base, name_tok, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 2u, cur.pos, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        }
                    }
                }

                if (name_tok != UINT32_MAX) {
                    uint64_t nh = cur.ts->d_val[name_tok];
                    uint32_t no = cur.ts->d_off[name_tok];
                    uint32_t nl = cur.ts->d_len[name_tok];
                    if (lf & SF_TYPEDEF) {
                        add_local_typedef(nh, no, nl, dtid);
                    } else if (lf & SF_EXTERN) {
                        // Ensure sym exists in global env
                        if (find_global_sym_cached(nh, cur.src + no, nl) < 0) {
                            SymRec sr = {}; sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                            sr.type_id = dtid; sr.kind = (env->types[dtid].kind == TY_FUNC) ? SYM_FUNC : SYM_VAR;
                            sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                            tu_add_sym(*env, env->sym_hash, sr);
                        }
                    } else if (lf & SF_STATIC) {
                        bool has_init = cur.match(TK_ASSIGN);
                        if (has_init && env->types[dtid].kind == TY_ARRAY && !env->types[dtid].is_complete) {
                            uint32_t cnt = count_init_array_len(cur, *env);
                            dtid = tu_make_array(*env, env->types[dtid].base, cnt, true);
                        }
                        TypeRec vt = env->types[dtid];
                        uint32_t al = (la > vt.align) ? la : (vt.align ? vt.align : 1u);
                        uint32_t sz = vt.size ? vt.size : 8u;
                        uint8_t vsec = has_init ? SEC_DATA : SEC_BSS;
                        uint32_t doff = has_init ? tu_alloc_data(*env, sz, al) : tu_alloc_bss(*env, sz, al);
                        int32_t sid = add_local_static_sym(dtid, doff, vsec);
                        if (has_init) emit_global_init(cur, *env, doff, dtid, SEC_DATA, sid, nh, no, nl);
                        if (sid >= 0) add_local(nh, no, nl, dtid, sid, 1u);
                    } else {
                        bool has_init = cur.match(TK_ASSIGN);
                        if (has_init && env->types[dtid].kind == TY_ARRAY && !env->types[dtid].is_complete) {
                            uint32_t cnt = count_init_array_len(cur, *env);
                            dtid = tu_make_array(*env, env->types[dtid].base, cnt, true);
                        }
                        TypeRec vt = env->types[dtid];
                        uint32_t sz = vt.size ? vt.size : 8u;
                        uint32_t al = (la > vt.align) ? la : (vt.align ? vt.align : 1u);
                        int32_t slot = alloc_stack(sz, al);
                        add_local(nh, no, nl, dtid, slot, 0u);
                        if (num_locals > 0u) {
                            int32_t csid = fr.i1;
                            if (dattr.cleanup_len > 0u) {
                                csid = find_global_sym_cached(dattr.cleanup_hash,
                                                              cur.src + dattr.cleanup_off, dattr.cleanup_len);
                            }
                            if (csid >= 0) {
                                sc->locals[num_locals - 1u].known_kind = 4u;
                                sc->locals[num_locals - 1u].known_sym_id = csid;
                                has_any_cleanup = true;
                            } else if ((lf & SF_REGISTER) && dattr.asm_len > 0u) {
                                device const char* rtxt = tu_str_ptr(*env, cur.src, dattr.asm_off);
                                uint32_t rp = 0u; uint8_t rreg = 0u, rsz = 0u;
                                if (rtxt[0] == '%' && asm_parse_reg(rtxt, dattr.asm_len, rp, rreg, rsz)) {
                                    sc->locals[num_locals - 1u].known_kind = 3u;
                                    sc->locals[num_locals - 1u].known_sym_id = (int32_t)rreg;
                                } else {
                                    uint32_t rlen = dattr.asm_len;
                                    uint8_t c0 = (rlen > 0u) ? (uint8_t)rtxt[0] : 0u;
                                    uint8_t c1 = (rlen > 1u) ? (uint8_t)rtxt[1] : 0u;
                                    uint8_t c2 = (rlen > 2u) ? (uint8_t)rtxt[2] : 0u;
                                    rreg = 255u;
                                    if (c0 == 'r' && c1 >= '8' && c1 <= '9' && rlen <= 3u) rreg = uint8_t(c1 - '0');
                                    else if (c0 == 'r' && c1 == '1' && c2 >= '0' && c2 <= '5' && rlen <= 4u) rreg = uint8_t(10 + (c2 - '0'));
                                    else if ((rlen == 3u && (c0 == 'r' || c0 == 'e')) || rlen == 2u) {
                                        uint8_t a1 = (rlen == 3u) ? c1 : c0;
                                        uint8_t a2 = (rlen == 3u) ? c2 : c1;
                                        if (a1 == 'a' && (a2 == 'x' || a2 == 'l')) rreg = RAX;
                                        else if (a1 == 'c' && (a2 == 'x' || a2 == 'l')) rreg = RCX;
                                        else if (a1 == 'd' && (a2 == 'x' || a2 == 'l')) rreg = RDX;
                                        else if (a1 == 'b' && (a2 == 'x' || a2 == 'l')) rreg = RBX;
                                        else if (a1 == 's' && a2 == 'p') rreg = RSP;
                                        else if (a1 == 'b' && a2 == 'p') rreg = RBP;
                                        else if (a1 == 's' && a2 == 'i') rreg = RSI;
                                        else if (a1 == 'd' && a2 == 'i') rreg = RDI;
                                    }
                                    if (rreg != 255u) {
                                        sc->locals[num_locals - 1u].known_kind = 3u;
                                        sc->locals[num_locals - 1u].known_sym_id = (int32_t)rreg;
                                    }
                                }
                            }
                        }
                        if (has_init) {
                            if (cur.kind() == TK_LBRACE || (vt.kind == TY_ARRAY && cur.kind() == TK_STR)) {
                                emit_zero_mem(slot, sz);
                                if (vt.kind == TY_ARRAY && cur.kind() == TK_STR) {
                                    emit_str_to_local(cur.pos, slot, sz);
                                    while (cur.kind() == TK_STR) cur.pos++;
                                } else {
                                    uint32_t rb = (cur.ts->d_match && cur.ts->d_match[cur.pos] != UINT32_MAX)
                                                  ? cur.ts->d_match[cur.pos] : cur.end;
                                    cur.pos++; // skip '{'
                                    vm_push(FuncVmFrame{VM_DECL_INIT, 4u, 0u, 0u, fr.u0, fr.u1, 0u, 0u, 0, fr.i1, {}});
                                    vm_push(FuncVmFrame{VM_LOCAL_INIT, 0u, 0u, 1u, dtid, 0u, rb, 0u, slot, 0, {}});
                                    break;
                                }
                            } else {
                                if (!sizeof_depth && runtime_cf_depth == 0u && !(lf & SF_VOLATILE) &&
                                    num_locals > 0u && sc->locals[num_locals - 1u].known_kind == 0u) {
                                    uint32_t ie = cur.pos; int ipd = 0, ibd = 0, ikd = 0;
                                    while (ie < cur.end) {
                                        uint8_t ik = cur.kinds[ie];
                                        if (ik == TK_EOF) break;
                                        if (ik == TK_LPAREN) ipd++;
                                        else if (ik == TK_RPAREN) { if (ipd == 0) break; ipd--; }
                                        else if (ik == TK_LBRACE) ibd++;
                                        else if (ik == TK_RBRACE) { if (ibd == 0) break; ibd--; }
                                        else if (ik == TK_LBRACK) ikd++;
                                        else if (ik == TK_RBRACK) { if (ikd == 0) break; ikd--; }
                                        else if (ipd == 0 && ibd == 0 && ikd == 0 && (ik == TK_COMMA || ik == TK_SEMI)) break;
                                        ie++;
                                    }
                                    int64_t cv = 0ll;
                                    if (ie > cur.pos && try_eval_scalar_const_init(cur.pos, ie, dtid, cv)) {
                                        sc->locals[num_locals - 1u].known_kind = 1u;
                                        sc->locals[num_locals - 1u].enum_val = cv;
                                    } else if (ie > cur.pos && dtid < env->max_types && env->types[dtid].kind == TY_PTR) {
                                        uint32_t gsid = 0u; int64_t gadd = 0ll;
                                        if (try_extract_global_sym_expr(cur.pos, ie, false, gsid, gadd)) {
                                            sc->locals[num_locals - 1u].known_kind = 2u;
                                            sc->locals[num_locals - 1u].known_sym_id = (int32_t)gsid;
                                            sc->locals[num_locals - 1u].enum_val = gadd;
                                        }
                                    }
                                }
                                vm_push(FuncVmFrame{VM_DECL_INIT, 2u, 0u, 0u, fr.u0, fr.u1, 0u, dtid, slot, fr.i1, {}});
                                vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                break;
                            }
                        }
                    }
                }
                if (cur.match(TK_COMMA)) {
                    vm_push(FuncVmFrame{VM_DECL_INIT, 1u, 0u, 0u, fr.u0, fr.u1, 0u, 0u, 0, fr.i1, {}});
                } else {
                    cur.match(TK_SEMI);
                }
                break;
            
        } break; }
    }

    GPUCC_NOINLINE void vm_step_local_init(FuncVmFrame fr) {
        switch (0) { default: {

                if (fr.phase == 1u) {
                    ExprVal iv = val_pop();
                    emit_cast(ty_decay(*env, iv.type_id), fr.u3);
                    if (fr.flag & 4u) {
                        uint32_t cnt = fr.u1;
                        uint32_t esz = fr.u2;
                        if (cnt <= 1u) {
                            emit_store(fr.u3, RBP, fr.i1);
                        } else {
                            int32_t tslot = alloc_stack(esz ? esz : 8u, 8u);
                            emit_store(fr.u3, RBP, tslot);
                            for (uint32_t k = 0u; k < cnt && k < 1024u; k++) {
                                emit_load(fr.u3, RBP, tslot);
                                emit_store(fr.u3, RBP, fr.i1 + (int32_t)(k * esz));
                            }
                        }
                    } else if (fr.flag & 2u) {
                        uint8_t bo = (uint8_t)(fr.u2 & 0xFFu);
                        uint8_t bw = (uint8_t)((fr.u2 >> 8) & 0xFFu);
                        a.lea(R10, RBP, fr.i1, 8u);
                        emit_bitfield_store(fr.u3, R10, bo, bw, 0u);
                    } else {
                        emit_store(fr.u3, RBP, fr.i1);
                    }
                    cur.match(TK_COMMA);
                    break;
                }
                // phase 0: consume next element from `{ ... }`
                cur.match(TK_COMMA);
                if (cur.pos >= fr.u2 || cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) {
                    if (cur.pos <= fr.u2) cur.pos = (fr.u2 < cur.end) ? (fr.u2 + 1u) : fr.u2;
                    break;
                }
                TypeRec t = env->types[fr.u0];
                uint32_t idx = fr.u1;
                uint32_t f_tid = fr.u0;
                int32_t f_off = fr.i0;
                uint8_t f_bo = 0u, f_bw = 0u;

                uint32_t rng_cnt = 1u;
                uint32_t rng_esz = 0u;
                if (t.kind == TY_ARRAY) {
                    if (cur.kind() == TK_LBRACK) {
                        cur.pos++;
                        LocalTypedefTable lt = get_ltabs();
                        int64_t lo = eval_const_expr_lt(cur, *env, &lt);
                        int64_t hi = lo;
                        if (cur.match(TK_ELLIPSIS)) {
                            hi = eval_const_expr_lt(cur, *env, &lt);
                        }
                        cur.match(TK_RBRACK); cur.match(TK_ASSIGN);
                        if (lo < 0) lo = 0;
                        idx = (uint32_t)lo;
                        if (hi > lo) rng_cnt = (uint32_t)(hi - lo + 1);
                    }
                    f_tid = t.base;
                    uint32_t esz = env->types[f_tid].size;
                    rng_esz = esz;
                    f_off = fr.i0 + (int32_t)(idx * esz);
                    idx += rng_cnt;
                } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
                    if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                        uint32_t cur_tid = fr.u0;
                        int32_t  cur_off = fr.i0;
                        bool first_d = true;
                        while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                            if (cur.kind() == TK_DOT) {
                                cur.pos++;
                                if (cur.kind() == TK_IDENT) {
                                    FieldRec frec = {}; uint32_t ex = 0u;
                                    if (find_field_cached(cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), frec, ex)) {
                                        cur_off += (int32_t)(frec.offset + ex);
                                        cur_tid = frec.type_id;
                                        f_bo = frec.bit_offset;
                                        f_bw = frec.bit_width;
                                        if (first_d) {
                                            for (uint32_t m = 0u; m < t.members_count; m++) {
                                                if (env->fields[t.members_start + m].name_hash == cur.tok_val()) { idx = m + 1u; break; }
                                            }
                                        }
                                    }
                                    cur.pos++;
                                }
                            } else if (cur.kind() == TK_LBRACK) {
                                cur.pos++;
                                LocalTypedefTable lt = get_ltabs();
                                int64_t aidx = eval_const_expr_lt(cur, *env, &lt);
                                int64_t ahi = aidx;
                                if (cur.match(TK_ELLIPSIS)) {
                                    ahi = eval_const_expr_lt(cur, *env, &lt);
                                }
                                cur.match(TK_RBRACK);
                                if (cur_tid < env->max_types && env->types[cur_tid].kind == TY_ARRAY) {
                                    cur_tid = env->types[cur_tid].base;
                                    uint32_t esz = env->types[cur_tid].size;
                                    rng_esz = esz;
                                    cur_off += (int32_t)(aidx * (int64_t)esz);
                                    if (ahi > aidx) rng_cnt = (uint32_t)(ahi - aidx + 1);
                                }
                                f_bo = 0u; f_bw = 0u;
                            }
                            first_d = false;
                        }
                        f_off = cur_off;
                        f_tid = cur_tid;
                        cur.match(TK_ASSIGN);
                    } else if (idx < t.members_count) {
                        FieldRec frec = env->fields[t.members_start + idx];
                        f_off = fr.i0 + (int32_t)frec.offset;
                        f_tid = frec.type_id;
                        f_bo = frec.bit_offset;
                        f_bw = frec.bit_width;
                        idx++;
                    } else {
                        cur.pos = (fr.u2 < cur.end) ? (fr.u2 + 1u) : fr.u2;
                        break;
                    }
                } else {
                    idx++;
                }

                // Re-push continuation for remaining items in this braced list
                vm_push(FuncVmFrame{VM_LOCAL_INIT, 0u, 0u, 1u, fr.u0, idx, fr.u2, 0u, fr.i0, 0, {}});

                TypeRec ft = env->types[f_tid];
                if (cur.kind() == TK_LBRACE) {
                    uint32_t rb = (cur.ts->d_match && cur.ts->d_match[cur.pos] != UINT32_MAX)
                                  ? cur.ts->d_match[cur.pos] : cur.end;
                    cur.pos++;
                    vm_push(FuncVmFrame{VM_LOCAL_INIT, 0u, 0u, 1u, f_tid, 0u, rb, 0u, f_off, 0, {}});
                } else if (ft.kind == TY_ARRAY && cur.kind() == TK_STR) {
                    emit_str_to_local(cur.pos, f_off, ft.size);
                    while (cur.kind() == TK_STR) cur.pos++;
                    cur.match(TK_COMMA);
                } else if (ft.kind == TY_STRUCT || ft.kind == TY_UNION || ft.kind == TY_ARRAY) {
                    // Brace-elided scalar for first leaf: push one non-braced item? Or evaluate assign directly if scalar
                    vm_push(FuncVmFrame{VM_LOCAL_INIT, 1u, 0u, 0u, fr.u0, 0u, 0u, f_tid, 0, f_off, {}});
                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    if (rng_cnt > 1u && f_bw == 0u) {
                        vm_push(FuncVmFrame{VM_LOCAL_INIT, 1u, 0u, 4u, fr.u0, rng_cnt, rng_esz, f_tid, 0, f_off, {}});
                    } else {
                        uint8_t sflag = (f_bw > 0u) ? 2u : 0u;
                        uint32_t bpack = (uint32_t)f_bo | ((uint32_t)f_bw << 8);
                        vm_push(FuncVmFrame{VM_LOCAL_INIT, 1u, 0u, sflag, fr.u0, 0u, bpack, f_tid, 0, f_off, {}});
                    }
                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                }
                break;
            
        } break; }
    }

    GPUCC_NOINLINE void vm_step_expr_ops(FuncVmFrame fr) {
        switch (fr.kind) {
        case VM_EXPR: {

                if (fr.phase == 0u) {
                    vm_push(FuncVmFrame{VM_EXPR, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    if (cur.match(TK_COMMA)) {
                        val_pop();
                        vm_push(FuncVmFrame{VM_EXPR, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else if (fr.flag == 1u) {
                        val_pop();
                        cur.match(TK_SEMI);
                    } else if (fr.flag == 2u) {
                        cur.match(TK_RBRACK);
                    }
                }
                break;
            
        } break;
        case VM_ASSIGN: {

                if (fr.phase == 0u) {
                    // Direct stack-local scalar assignment fast-path (`x = rhs` / `(x) = rhs` / `x op= rhs` / `(x) op= rhs`)
                    // Eliminates IR_LEA [RBP+slot] & outer PUSH/POP -> unlocks RegAlloc for every local!
                    uint32_t id_pos = UINT32_MAX, op_pos = UINT32_MAX;
                    uint8_t k0 = cur.kind();
                    if (k0 == TK_IDENT && fc_is_assign_op(cur.kind(1u))) {
                        id_pos = cur.pos;
                        op_pos = cur.pos + 1u;
                    } else if (k0 == TK_LPAREN && cur.kind(1u) == TK_IDENT && cur.kind(2u) == TK_RPAREN &&
                               fc_is_assign_op(cur.kind(3u))) {
                        id_pos = cur.pos + 1u;
                        op_pos = cur.pos + 3u;
                    }
                    if (id_pos != UINT32_MAX) {
                        int32_t li = find_local(cur.vals[id_pos], cur.src + cur.offs[id_pos], cur.lens[id_pos]);
                        if (li >= 0 && sc->locals[li].kind == 0u) {
                            uint32_t ltid = sc->locals[li].type_id;
                            TypeRec lt = env->types[ltid];
                            if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                                lt.kind != TY_FUNC && lt.kind != TY_VOID) {
                                uint8_t op = cur.kinds[op_pos];
                                int32_t slot = sc->locals[li].rbp_off;
                                uint8_t old_kk = sc->locals[li].known_kind;
                                bool was_known = (old_kk == 1u || old_kk == 2u);
                                int64_t old_val = sc->locals[li].enum_val;
                                if (was_known) sc->locals[li].known_kind = 0u;
                                if (!sizeof_depth && old_kk <= 2u && (op == TK_ASSIGN || op == TK_AND_ASSIGN)) {
                                    uint32_t rs = op_pos + 1u, re = rs;
                                    int rpd = 0, rbd = 0, rkd = 0;
                                    while (re < cur.end) {
                                        uint8_t rk = cur.kinds[re];
                                        if (rk == TK_EOF) break;
                                        if (rk == TK_LPAREN) rpd++;
                                        else if (rk == TK_RPAREN) { if (rpd == 0) break; rpd--; }
                                        else if (rk == TK_LBRACE) rbd++;
                                        else if (rk == TK_RBRACE) { if (rbd == 0) break; rbd--; }
                                        else if (rk == TK_LBRACK) rkd++;
                                        else if (rk == TK_RBRACK) { if (rkd == 0) break; rkd--; }
                                        else if (rpd == 0 && rbd == 0 && rkd == 0 && (rk == TK_COMMA || rk == TK_SEMI)) break;
                                        re++;
                                    }
                                    int64_t cv = 0ll;
                                    if (op == TK_ASSIGN && re > rs && try_eval_scalar_const_init(rs, re, ltid, cv) &&
                                        (runtime_cf_depth == 0u || (old_kk == 1u && cv == old_val))) {
                                        sc->locals[li].known_kind = 1u;
                                        sc->locals[li].enum_val = cv;
                                    } else if (op == TK_ASSIGN && runtime_cf_depth == 0u && re > rs &&
                                               ltid < env->max_types && env->types[ltid].kind == TY_PTR) {
                                        uint32_t gsid = 0u; int64_t gadd = 0ll;
                                        if (try_extract_global_sym_expr(rs, re, false, gsid, gadd)) {
                                            sc->locals[li].known_kind = 2u;
                                            sc->locals[li].known_sym_id = (int32_t)gsid;
                                            sc->locals[li].enum_val = gadd;
                                        }
                                    } else if (op == TK_AND_ASSIGN && re > rs &&
                                               (try_eval_const_cond(rs, re, cv) || try_eval_scalar_const_init(rs, re, ltid, cv)) &&
                                               cv == 0ll && (runtime_cf_depth == 0u || (old_kk == 1u && old_val == 0ll))) {
                                        sc->locals[li].known_kind = 1u;
                                        sc->locals[li].enum_val = 0ll;
                                    }
                                }
                                cur.pos = op_pos + 1u;
                                if (op == TK_ASSIGN) {
                                    vm_push(FuncVmFrame{VM_ASSIGN, 3u, TK_ASSIGN, 0u, ltid, 0u, 0u, 0u, slot, li, {}});
                                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                } else {
                                    if (!sizeof_depth) {
                                        emit_load(ltid, RBP, slot);
                                        emit_push_val(ltid);
                                    }
                                    vm_push(FuncVmFrame{VM_ASSIGN, 4u, op, 0u, ltid, 0u, 0u, 0u, slot, li, {}});
                                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                }
                                break;
                            }
                        }
                    }
                    if (scan_has_top_assign(cur.pos)) {
                        vm_push(FuncVmFrame{VM_ASSIGN, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        vm_push(FuncVmFrame{VM_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else if (fr.phase == 3u) {
                    ExprVal rv = val_pop();
                    uint32_t ltid = fr.u0;
                    int32_t slot = fr.i0;
                    if (!sizeof_depth) {
                        emit_cast(ty_decay(*env, rv.type_id), ltid);
                        emit_store(ltid, RBP, slot);
                    }
                    val_push(ExprVal{ltid, 0u, 0u, 0u, 0u});
                } else if (fr.phase == 4u) {
                    ExprVal rv = val_pop();
                    uint32_t ltid = fr.u0;
                    int32_t slot = fr.i0;
                    if (!sizeof_depth) {
                        emit_pop_lhs(ltid);
                        uint32_t res_tid = emit_binary_op(fc_compound_to_bin(fr.op), ltid, ty_decay(*env, rv.type_id));
                        emit_cast(res_tid, ltid);
                        emit_store(ltid, RBP, slot);
                    }
                    val_push(ExprVal{ltid, 0u, 0u, 0u, 0u});
                } else if (fr.phase == 1u) {
                    ExprVal lv = val_pop();
                    uint8_t op = cur.kind();
                    if (!fc_is_assign_op(op)) {
                        // Shouldn't happen, fallback: load value
                        if (!sizeof_depth && lv.is_lval) {
                            emit_load(lv.type_id, RAX, 0, lv.addr_space);
                            if (lv.bit_width > 0u) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                        }
                        val_push(lv);
                        break;
                    }
                    cur.pos++;
                    if (!sizeof_depth) a.push(RAX); // save LHS addr
                    vm_push(FuncVmFrame{VM_ASSIGN, 2u, op, 0u, 0u, 0u, 0u, 0u, 0, 0, lv});
                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    ExprVal rv = val_pop();
                    ExprVal lv = fr.ev;
                    uint8_t op = fr.op;
                    if (!sizeof_depth) {
                        if (op == TK_ASSIGN) {
                            emit_cast(ty_decay(*env, rv.type_id), lv.type_id);
                            a.pop(R10); // LHS addr
                            if (lv.bit_width > 0u) {
                                emit_bitfield_store(lv.type_id, R10, lv.bit_off, lv.bit_width, lv.addr_space);
                            } else {
                                emit_store(lv.type_id, R10, 0, lv.addr_space);
                            }
                        } else {
                            // Compound assignment `lhs op= rhs`
                            uint8_t bop = fc_compound_to_bin(op);
                            uint32_t rtid = ty_decay(*env, rv.type_id);
                            // Save RHS, pop LHS addr, load LHS
                            emit_push_val(rtid);
                            a.mov_rm64(R10, RSP, (IsArm64Darwin || ty_is_float(env->types[rtid])) ? 16 : 8);
                            // Wait: simpler sequence using a stack slot for LHS addr!
                            int32_t saved_fu = frame_used;
                            uint16_t saved_nca = non_call_allocs;
                            int32_t addr_slot = alloc_call_temp(8u, 8u);
                            a.mov_mr64(RBP, addr_slot, R10);
                            a.mark_last_no_promote();
                            emit_load(lv.type_id, R10, 0, lv.addr_space);
                            if (lv.bit_width > 0u) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                            if (ty_is_float(env->types[lv.type_id])) a.movsd_rr(XMM1, XMM0);
                            else a.mov_rr64(RCX, RAX);
                            // Pop RHS back into RAX/XMM0
                            if (ty_is_float(env->types[rtid])) {
                                if (env->types[rtid].kind == TY_F32) a.movss_xm(XMM0, RSP, 0);
                                else a.movsd_xm(XMM0, RSP, 0);
                                a.add_ri64(RSP, 16);
                            } else {
                                a.pop(RAX);
                            }
                            a.pop(R10); // discard saved LHS addr from phase 1
                            uint32_t res_tid = emit_binary_op(bop, lv.type_id, rtid);
                            emit_cast(res_tid, lv.type_id);
                            a.mov_rm64(R10, RBP, addr_slot);
                            a.mark_last_no_promote();
                            if (lv.bit_width > 0u) {
                                emit_bitfield_store(lv.type_id, R10, lv.bit_off, lv.bit_width, lv.addr_space);
                            } else {
                                emit_store(lv.type_id, R10, 0, lv.addr_space);
                            }
                            if (non_call_allocs == saved_nca) frame_used = saved_fu;
                        }
                    }
                    val_push(ExprVal{lv.type_id, 0u, 0u, 0u, 0u});
                }
                break;
            
        } break;
        case VM_COND: {

                if (fr.phase == 0u) {
                    // Check for compile-time constant ternary `const_cond ? a : b` (eliminates dead branch!)
                    uint32_t cs = cur.pos, qp = cs;
                    int pd = 0, bd = 0, kd = 0;
                    while (qp < cur.end) {
                        uint8_t tk = cur.kinds[qp];
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        else if (tk == TK_LBRACE) bd++;
                        else if (tk == TK_RBRACE) { if (bd == 0) break; bd--; }
                        else if (tk == TK_LBRACK) kd++;
                        else if (tk == TK_RBRACK) { if (kd == 0) break; kd--; }
                        else if (pd == 0 && bd == 0 && kd == 0) {
                            if (tk == TK_QUEST || tk == TK_COMMA || tk == TK_SEMI || tk == TK_COLON) break;
                        }
                        qp++;
                    }
                    int64_t cv = 0;
                    if (qp < cur.end && cur.kinds[qp] == TK_QUEST && try_eval_const_cond(cs, qp, cv)) {
                        cur.pos = qp + 1u;
                        if (cv != 0) {
                            vm_push(FuncVmFrame{VM_COND, 4u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else {
                            int tpd = 0, tqd = 0;
                            while (cur.pos < cur.end) {
                                uint8_t tk = cur.kind();
                                if (tk == TK_LPAREN) tpd++;
                                else if (tk == TK_RPAREN) { if (tpd > 0) tpd--; else break; }
                                else if (tk == TK_QUEST && tpd == 0) tqd++;
                                else if (tk == TK_COLON && tpd == 0) { if (tqd == 0) { cur.pos++; break; } tqd--; }
                                cur.pos++;
                            }
                            vm_push(FuncVmFrame{VM_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                        break;
                    }
                    vm_push(FuncVmFrame{VM_COND, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_LOR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 4u) {
                    if (cur.match(TK_COLON)) skip_expr_to_delim(TK_COMMA, TK_RPAREN);
                    break;
                } else if (fr.phase == 1u) {
                    if (!cur.match(TK_QUEST)) break; // leave LOR result on val_stack
                    ExprVal cv = val_pop();
                    uint32_t ctid = ty_decay(*env, cv.type_id);
                    if (cur.match(TK_COLON)) {
                        // GNU elvis `c ?: f`
                        int32_t tmp = alloc_stack(8u, 8u);
                        if (!sizeof_depth) {
                            if (ty_is_float(env->types[ctid])) a.movsd_mx(RBP, tmp, XMM0);
                            else a.mov_mr64(RBP, tmp, RAX);
                        }
                        uint32_t j_false = sizeof_depth ? 0u : emit_branch_cond(ctid, true);
                        uint32_t j_end = sizeof_depth ? 0u : a.jmp_rel32();
                        if (!sizeof_depth) a.patch_branch(j_false, a.pos);
                        vm_push(FuncVmFrame{VM_COND, 3u, 0u, 1u, j_end, 0u, 0u, 0u, tmp, 0, cv});
                        vm_push(FuncVmFrame{VM_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        uint32_t j_false = sizeof_depth ? 0u : emit_branch_cond(ctid, true);
                        vm_push(FuncVmFrame{VM_COND, 2u, 0u, 0u, j_false, 0u, 0u, 0u, 0, 0, cv});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else if (fr.phase == 2u) {
                    ExprVal tv = val_pop();
                    cur.match(TK_COLON);
                    uint32_t j_end = sizeof_depth ? 0u : a.jmp_rel32();
                    if (!sizeof_depth) a.patch_branch(fr.u0, a.pos);
                    vm_push(FuncVmFrame{VM_COND, 3u, 0u, 0u, j_end, 0u, 0u, 0u, 0, 0, tv});
                    vm_push(FuncVmFrame{VM_COND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else {
                    ExprVal fv = val_pop();
                    ExprVal tv = fr.ev;
                    if (!sizeof_depth) a.patch_branch(fr.u0, a.pos);
                    uint32_t rtid = ty_decay(*env, tv.type_id);
                    uint32_t ftid = ty_decay(*env, fv.type_id);
                    if (ty_is_arith(env->types[rtid]) && ty_is_arith(env->types[ftid])) {
                        rtid = ty_usual_arith(*env, rtid, ftid);
                    } else if (env->types[rtid].kind == TY_VOID || env->types[ftid].kind == TY_VOID) {
                        rtid = TID_VOID;
                    } else if (env->types[rtid].kind == TY_PTR && env->types[ftid].kind == TY_PTR) {
                        // keep non-void pointer if other is void*
                        if (env->types[rtid].base == TID_VOID) rtid = ftid;
                    }
                    val_push(ExprVal{rtid, 0u, 0u, 0u, 0u});
                }
                break;
            
        } break;
        case VM_LOR: {

                if (fr.phase == 0u) {
                    vm_push(FuncVmFrame{VM_LOR, 1u, 0u, 0u, 0u, 0u, cur.pos, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_LAND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    if (cur.kind() != TK_LOR) break;
                    uint32_t lhs_end = cur.pos;
                    cur.pos++;
                    ExprVal lv = val_pop();
                    int64_t lv_c = 0ll;
                    if (fr.u1 != 0u || try_eval_const_cond(fr.u2, lhs_end, lv_c) && lv_c != 0ll) {
                        sizeof_depth++;
                        vm_push(FuncVmFrame{VM_LOR, 3u, 0u, 0u, 0u, 1u, fr.u2, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_LAND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        uint32_t j_true = sizeof_depth ? 0u : emit_branch_cond(ty_decay(*env, lv.type_id), false);
                        vm_push(FuncVmFrame{VM_LOR, 2u, 0u, 0u, j_true, 0u, fr.u2, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_LAND, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else if (fr.phase == 3u) {
                    val_pop();
                    if (sizeof_depth > 0u) sizeof_depth--;
                    if (!sizeof_depth) a.mov_ri32(RAX, 1u);
                    val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_LOR, 1u, 0u, 0u, 0u, 1u, fr.u2, 0u, 0, 0, {}});
                } else {
                    ExprVal rv = val_pop();
                    if (!sizeof_depth) {
                        emit_cast(ty_decay(*env, rv.type_id), TID_BOOL);
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(fr.u0, a.pos);
                        a.mov_ri32(RAX, 1u);
                        a.patch_branch(j_end, a.pos);
                    }
                    val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_LOR, 1u, 0u, 0u, 0u, 0u, fr.u2, 0u, 0, 0, {}});
                }
                break;
            
        } break;
        case VM_LAND: {

                if (fr.phase == 0u) {
                    vm_push(FuncVmFrame{VM_LAND, 1u, 0u, 0u, 0u, 0u, cur.pos, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_BINOP, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    if (cur.kind() != TK_LAND) break;
                    uint32_t lhs_end = cur.pos;
                    cur.pos++;
                    ExprVal lv = val_pop();
                    int64_t lv_c = 0ll;
                    if (fr.u1 != 0u || (try_eval_const_cond(fr.u2, lhs_end, lv_c) && lv_c == 0ll)) {
                        sizeof_depth++;
                        vm_push(FuncVmFrame{VM_LAND, 3u, 0u, 0u, 0u, 1u, fr.u2, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_BINOP, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        uint32_t j_false = sizeof_depth ? 0u : emit_branch_cond(ty_decay(*env, lv.type_id), true);
                        vm_push(FuncVmFrame{VM_LAND, 2u, 0u, 0u, j_false, 0u, fr.u2, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_BINOP, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else if (fr.phase == 3u) {
                    val_pop();
                    if (sizeof_depth > 0u) sizeof_depth--;
                    if (!sizeof_depth) a.xor_rr32(RAX, RAX);
                    val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_LAND, 1u, 0u, 0u, 0u, 1u, fr.u2, 0u, 0, 0, {}});
                } else {
                    ExprVal rv = val_pop();
                    if (!sizeof_depth) {
                        emit_cast(ty_decay(*env, rv.type_id), TID_BOOL);
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(fr.u0, a.pos);
                        a.xor_rr32(RAX, RAX);
                        a.patch_branch(j_end, a.pos);
                    }
                    val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_LAND, 1u, 0u, 0u, 0u, 0u, fr.u2, 0u, 0, 0, {}});
                }
                break;
            
        } break;
        case VM_BINOP: {

                if (fr.phase == 0u) {
                    vm_push(FuncVmFrame{VM_BINOP, 1u, 0u, 0u, fr.u0, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    uint8_t op = cur.kind();
                    int pr = fc_bin_prec(op);
                    if (pr < (int)fr.u0) break; // leave LHS on val_stack
                    cur.pos++;
                    ExprVal lv = val_pop();
                    lv.type_id = ty_decay(*env, lv.type_id);
                    if (!sizeof_depth) emit_push_val(lv.type_id);
                    vm_push(FuncVmFrame{VM_BINOP, 2u, op, 0u, fr.u0, 0u, 0u, 0u, 0, 0, lv});
                    vm_push(FuncVmFrame{VM_BINOP, 0u, 0u, 0u, (uint32_t)(pr + 1), 0u, 0u, 0u, 0, 0, {}});
                } else {
                    ExprVal rv = val_pop();
                    rv.type_id = ty_decay(*env, rv.type_id);
                    uint32_t res_tid = rv.type_id;
                    if (!sizeof_depth) {
                        emit_pop_lhs(fr.ev.type_id);
                        res_tid = emit_binary_op(fr.op, fr.ev.type_id, rv.type_id);
                    } else {
                        TypeRec lt = env->types[fr.ev.type_id], rt = env->types[rv.type_id];
                        if (fr.op >= TK_LT && fr.op <= TK_NE) res_tid = TID_I32;
                        else if (fr.op == TK_SHL || fr.op == TK_SHR) res_tid = ty_int_promote(*env, fr.ev.type_id);
                        else if (fr.op == TK_PLUS && lt.kind == TY_PTR) res_tid = fr.ev.type_id;
                        else if (fr.op == TK_PLUS && rt.kind == TY_PTR) res_tid = rv.type_id;
                        else if (fr.op == TK_MINUS && lt.kind == TY_PTR && rt.kind == TY_PTR) res_tid = TID_I64;
                        else if (fr.op == TK_MINUS && lt.kind == TY_PTR) res_tid = fr.ev.type_id;
                        else res_tid = ty_usual_arith(*env, fr.ev.type_id, rv.type_id);
                    }
                    val_push(ExprVal{res_tid, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_BINOP, 1u, 0u, 0u, fr.u0, 0u, 0u, 0u, 0, 0, {}});
                }
                break;
            
        } break;
        default: break;
        }
    }

    GPUCC_NOINLINE void vm_step_unary(FuncVmFrame fr) {
        switch (0) { default: {

                if (fr.phase == 0u) {
                    uint8_t k = cur.kind();
                    if (k == TK_EXTENSION) { cur.pos++; vm_push(fr); break; }
                    if (k == TK_PLUS)  { cur.pos++; vm_push(FuncVmFrame{VM_UNARY, 1u, k, 0u, 0u, 0u, 0u, 0u, 0, 0, {}}); vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}}); break; }
                    if (k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                        cur.pos++;
                        vm_push(FuncVmFrame{VM_UNARY, 1u, k, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_INC || k == TK_DEC) {
                        // Direct stack-local scalar `++x` / `--x` (zero IR_LEA, zero PUSH/POP -> unlocks RegAlloc!)
                        if (cur.kind(1u) == TK_IDENT) {
                            uint8_t k2 = cur.kind(2u);
                            if (k2 != TK_DOT && k2 != TK_ARROW && k2 != TK_LBRACK &&
                                k2 != TK_LPAREN && k2 != TK_INC && k2 != TK_DEC) {
                                int32_t li = find_local(cur.tok_val(1u), cur.tok_str(1u), cur.tok_len(1u));
                                if (li >= 0 && sc->locals[li].kind == 0u) {
                                    uint32_t ltid = sc->locals[li].type_id;
                                    TypeRec lt = env->types[ltid];
                                    if (ty_is_int(lt) || lt.kind == TY_PTR) {
                                        if (sc->locals[li].known_kind == 1u || sc->locals[li].known_kind == 2u) sc->locals[li].known_kind = 0u;
                                        cur.pos += 2u;
                                        if (!sizeof_depth) emit_local_inc_dec(ltid, sc->locals[li].rbp_off, k == TK_INC, false);
                                        val_push(ExprVal{ltid, 0u, 0u, 0u, 0u});
                                        break;
                                    }
                                }
                            }
                        }
                        cur.pos++;
                        vm_push(FuncVmFrame{VM_UNARY, 2u, k, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_AMP) {
                        cur.pos++;
                        vm_push(FuncVmFrame{VM_UNARY, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_STAR) {
                        cur.pos++;
                        vm_push(FuncVmFrame{VM_UNARY, 4u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_SIZEOF || k == TK_ALIGNOF) {
                        bool is_al = (k == TK_ALIGNOF);
                        cur.pos++;
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t save_lp = cur.pos;
                            cur.pos++;
                            LocalTypedefTable lt = get_ltabs();
                            if (fc_is_type_name_start(cur, *env, &lt)) {
                                uint32_t tid = fc_parse_type_name(cur, *env, &lt);
                                cur.match(TK_RPAREN);
                                if (cur.kind() == TK_LBRACE && !is_al) {
                                    // Compound literal `(T){ ... }`? No, sizeof((T){...})
                                    uint32_t sz = env->types[tid].size;
                                    cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                                    if (!sizeof_depth) a.mov_ri64(RAX, (uint64_t)sz);
                                    val_push(ExprVal{TID_U64, 0u, 0u, 0u, 0u});
                                } else {
                                    uint64_t v = is_al ? (uint64_t)(env->types[tid].align ? env->types[tid].align : 1u)
                                                       : (uint64_t)env->types[tid].size;
                                    if (!sizeof_depth) a.mov_ri64(RAX, v);
                                    val_push(ExprVal{TID_U64, 0u, 0u, 0u, 0u});
                                }
                                break;
                            }
                            cur.pos = save_lp;
                        }
                        sizeof_depth++;
                        vm_push(FuncVmFrame{VM_UNARY, 5u, uint8_t(is_al ? 1u : 0u), 0u, a.pos, a.num_relocs, a.overflow ? 1u : 0u, 0u, frame_used, 0, {}});
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    // Cast `(type-name) unary` vs compound literal `(type-name){ init }` vs parenthesized `(expr)`
                    if (k == TK_LPAREN) {
                        uint32_t save_p = cur.pos;
                        cur.pos++;
                        LocalTypedefTable lt = get_ltabs();
                        if (cur.kind() != TK_LBRACE && fc_is_type_name_start(cur, *env, &lt)) {
                            uint32_t tid = fc_parse_type_name(cur, *env, &lt);
                            if (cur.match(TK_RPAREN)) {
                                if (cur.kind() == TK_LBRACE) {
                                    // Compound literal `(T){ ... }`!
                                    uint32_t rb = (cur.ts->d_match && cur.ts->d_match[cur.pos] != UINT32_MAX)
                                                  ? cur.ts->d_match[cur.pos] : cur.end;
                                    TypeRec tt = env->types[tid];
                                    uint32_t sz = ty_is_agg(tt) ? tt.size : (tt.size ? tt.size : 8u);
                                    int32_t slot = alloc_stack(sz ? sz : 8u, tt.align ? tt.align : 8u);
                                    if (!sizeof_depth && sz > 0u) emit_zero_mem(slot, sz);
                                    cur.pos++; // skip '{'
                                    vm_push(FuncVmFrame{VM_UNARY, 7u, 0u, 0u, tid, 0u, 0u, 0u, slot, 0, {}});
                                    vm_push(FuncVmFrame{VM_LOCAL_INIT, 0u, 0u, 1u, tid, 0u, rb, 0u, slot, 0, {}});
                                    break;
                                }
                                if (tid == TID_VOID) {
                                    uint8_t k0 = cur.kind();
                                    if (k0 == TK_INT) {
                                        uint8_t k1 = cur.kind(1u);
                                        if (k1 != TK_LBRACK && k1 != TK_DOT && k1 != TK_ARROW &&
                                            k1 != TK_LPAREN && k1 != TK_INC && k1 != TK_DEC) {
                                            cur.pos++;
                                            val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                                            break;
                                        }
                                    } else if (k0 == TK_LPAREN && cur.kind(1u) == TK_INT && cur.kind(2u) == TK_RPAREN) {
                                        uint8_t k3 = cur.kind(3u);
                                        if (k3 != TK_LBRACK && k3 != TK_DOT && k3 != TK_ARROW &&
                                            k3 != TK_LPAREN && k3 != TK_INC && k3 != TK_DEC) {
                                            cur.pos += 3u;
                                            val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                                            break;
                                        }
                                    }
                                }
                                vm_push(FuncVmFrame{VM_UNARY, 6u, 0u, 0u, tid, 0u, 0u, 0u, 0, 0, {}});
                                vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                break;
                            }
                        }
                        cur.pos = save_p;
                    }
                    vm_push(FuncVmFrame{VM_POSTFIX, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                if (fr.phase == 1u) {
                    ExprVal v = val_pop();
                    uint32_t tid = ty_decay(*env, v.type_id);
                    if (fr.op == TK_BANG) {
                        if (!sizeof_depth) {
                            TypeRec t = env->types[tid];
                            if (ty_is_float(t)) {
                                a.pxor_xx(XMM1, XMM1);
                                if (t.kind == TY_F32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                                a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX);
                            } else {
                                a.test_rr64(RAX, RAX);
                                a.setcc(CC_E, RAX);
                            }
                        }
                        val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    } else if (fr.op == TK_MINUS) {
                        TypeRec t = env->types[tid];
                        if (ty_is_float(t)) {
                            if (!sizeof_depth) {
                                if (t.kind == TY_F32) {
                                    a.mov_ri32(RCX, 0x80000000u);
                                    a.movd_xr(XMM1, RCX);
                                    a.pxor_xx(XMM0, XMM1);
                                } else {
                                    a.mov_ri64(RCX, 0x8000000000000000ull);
                                    a.movq_xr(XMM1, RCX);
                                    a.pxor_xx(XMM0, XMM1);
                                }
                            }
                            val_push(ExprVal{tid, 0u, 0u, 0u, 0u});
                        } else {
                            uint32_t pt = ty_int_promote(*env, tid);
                            if (!sizeof_depth) {
                                emit_cast(tid, pt);
                                if (env->types[pt].size == 8u) a.neg64(RAX);
                                else { a.neg32(RAX); if (!env->types[pt].is_unsigned) a.movsxd_rr(RAX, RAX); }
                            }
                            val_push(ExprVal{pt, 0u, 0u, 0u, 0u});
                        }
                    } else if (fr.op == TK_TILDE) {
                        uint32_t pt = ty_int_promote(*env, tid);
                        if (!sizeof_depth) {
                            emit_cast(tid, pt);
                            if (env->types[pt].size == 8u) a.not64(RAX);
                            else { a.not32(RAX); if (!env->types[pt].is_unsigned) a.movsxd_rr(RAX, RAX); }
                        }
                        val_push(ExprVal{pt, 0u, 0u, 0u, 0u});
                    } else {
                        uint32_t pt = ty_is_float(env->types[tid]) ? tid : ty_int_promote(*env, tid);
                        if (!sizeof_depth && pt != tid) emit_cast(tid, pt);
                        val_push(ExprVal{pt, 0u, 0u, 0u, 0u});
                    }
                    break;
                }
                if (fr.phase == 2u) {
                    ExprVal lv = val_pop();
                    if (!sizeof_depth) emit_inc_dec(lv.type_id, lv.bit_off, lv.bit_width, lv.addr_space, fr.op == TK_INC, false);
                    val_push(ExprVal{lv.type_id, 0u, 0u, 0u, 0u});
                    break;
                }
                if (fr.phase == 3u) {
                    ExprVal lv = val_pop();
                    val_push(ExprVal{tu_make_ptr(*env, lv.type_id), 0u, 0u, 0u, lv.addr_space});
                    break;
                }
                if (fr.phase == 4u) {
                    ExprVal pv = val_pop();
                    uint32_t ptid = ty_decay(*env, pv.type_id);
                    uint32_t etid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                    if (!sizeof_depth) emit_load(etid, RAX, 0, pv.addr_space);
                    val_push(ExprVal{etid, 1u, 0u, 0u, pv.addr_space});
                    break;
                }
                if (fr.phase == 5u) {
                    ExprVal ev = val_pop();
                    if (sizeof_depth > 0u) sizeof_depth--;
                    a.pos = fr.u0;
                    a.num_relocs = fr.u1;
                    a.overflow = (fr.u2 != 0u);
                    frame_used = fr.i0;
                    TypeRec t = env->types[ev.type_id];
                    uint64_t val = (fr.op != 0u) ? (uint64_t)(t.align ? t.align : 1u) : (uint64_t)t.size;
                    if (!sizeof_depth) a.mov_ri64(RAX, val);
                    val_push(ExprVal{TID_U64, 0u, 0u, 0u, 0u});
                    break;
                }
                if (fr.phase == 6u) {
                    ExprVal v = val_pop();
                    if (!sizeof_depth) emit_cast(ty_decay(*env, v.type_id), fr.u0);
                    val_push(ExprVal{fr.u0, 0u, 0u, 0u, 0u});
                    break;
                }
                if (fr.phase == 7u) {
                    // Compound literal `(T){ ... }` result
                    TypeRec tt = env->types[fr.u0];
                    if (!sizeof_depth) {
                        if (ty_is_agg(tt) || tt.kind == TY_ARRAY) a.lea(RAX, RBP, fr.i0, tt.size ? tt.size : 8u);
                        else emit_load(fr.u0, RBP, fr.i0);
                    }
                    // Allow chained postfix ops like `(struct S){1,2}.x`
                    val_push(ExprVal{fr.u0, 1u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                break;
            
        } break; }
    }

    GPUCC_NOINLINE void vm_step_postfix_call(FuncVmFrame fr) {
        switch (fr.kind) {
        case VM_POSTFIX: {

                if (fr.phase == 0u) {
                    // Parenthesized lvalue followed by post-inc/dec: `(*expr)++` / `(expr)++`
                    if (cur.kind() == TK_LPAREN) {
                        uint32_t rp = cur.pos + 1u;
                        int pd = 1;
                        while (rp < cur.end && pd > 0) {
                            uint8_t pk = cur.kinds[rp];
                            if (pk == TK_LPAREN) pd++;
                            else if (pk == TK_RPAREN) { pd--; if (pd == 0) break; }
                            rp++;
                        }
                        if (pd == 0 && rp + 1u < cur.end &&
                            (cur.kinds[rp + 1u] == TK_INC || cur.kinds[rp + 1u] == TK_DEC)) {
                            cur.pos++; // skip '('
                            vm_push(FuncVmFrame{VM_POSTFIX, 3u, cur.kinds[rp + 1u], fr.flag, rp, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        }
                    }
                    // Direct post-inc/dec fast path: `ident++` / `ident--`
                    if (cur.kind() == TK_IDENT && (cur.kind(1u) == TK_INC || cur.kind(1u) == TK_DEC)) {
                        uint32_t tp = cur.pos;
                        uint8_t inc_k = cur.kind(1u);
                        int32_t li = find_local(cur.vals[tp], cur.src + cur.offs[tp], cur.lens[tp]);
                        if (li >= 0 && sc->locals[li].kind == 0u) {
                            uint32_t ltid = sc->locals[li].type_id;
                            TypeRec lt = env->types[ltid];
                            if (ty_is_int(lt) || lt.kind == TY_PTR) {
                                if (sc->locals[li].known_kind == 1u || sc->locals[li].known_kind == 2u) sc->locals[li].known_kind = 0u;
                                cur.pos += 2u;
                                if (!sizeof_depth) emit_local_inc_dec(ltid, sc->locals[li].rbp_off, inc_k == TK_INC, true);
                                val_push(ExprVal{ltid, 0u, 0u, 0u, 0u});
                                vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                break;
                            }
                        }
                        cur.pos += 2u;
                        ExprVal ev = {};
                        emit_ident_load(tp, true, ev);
                        if (!sizeof_depth) emit_inc_dec(ev.type_id, ev.bit_off, ev.bit_width, ev.addr_space, inc_k == TK_INC, true);
                        val_push(ExprVal{ev.type_id, 0u, 0u, 0u, 0u});
                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    // Direct call fast path: `ident(`
                    if (cur.kind() == TK_IDENT && cur.kind(1u) == TK_LPAREN) {
                        int32_t dsym = lookup_direct_func_sym(cur.pos);
                        if (dsym != -1) {
                            if (dsym >= 0 && (uint32_t)dsym < env->num_syms &&
                                env->syms[dsym].is_inline_asm == 3u && !env->syms[dsym].is_weak) {
                                uint32_t lp = cur.pos + 1u;
                                uint32_t rp = lp + 1u; int pd = 1;
                                while (rp < cur.end && pd > 0) {
                                    if (cur.kinds[rp] == TK_LPAREN) pd++;
                                    else if (cur.kinds[rp] == TK_RPAREN) { pd--; if (pd == 0) break; }
                                    rp++;
                                }
                                if (pd == 0) {
                                    bool pure = true;
                                    for (uint32_t ap = lp + 1u; ap < rp; ap++) {
                                        uint8_t ak = cur.kinds[ap];
                                        if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                                            (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { pure = false; break; }
                                        if (ak == TK_IDENT && ap + 1u < rp && cur.kinds[ap + 1u] == TK_LPAREN) {
                                            int32_t asid = find_global_sym_cached(cur.vals[ap],
                                                                                  cur.src + cur.offs[ap], cur.lens[ap]);
                                            if (asid < 0 || (env->syms[asid].is_inline_asm != 2u && env->syms[asid].is_inline_asm != 3u)) {
                                                pure = false; break;
                                            }
                                        }
                                    }
                                    if (pure) {
                                        cur.pos = rp + 1u;
                                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                                        break;
                                    }
                                }
                            }
                            if (!IsArm64Darwin && (env->compile_flags & CF_KERNEL_MODEL) != 0u &&
                                dsym >= 0 && (uint32_t)dsym < env->num_syms &&
                                dsym != (int32_t)func_sym_id &&
                                (env->syms[dsym].is_inline_asm == 1u || env->syms[dsym].is_inline_asm == 4u) &&
                                inline_depth < FC_MAX_INLINE_DEPTH) {
                                if (try_begin_inline_call(dsym, fr.flag)) break;
                            }
                            ExprVal fv = {};
                            uint32_t fn_pos = cur.pos;
                            cur.pos += 2u; // skip ident and '('
                            if (dsym == -2) {
                                emit_ident_load(fn_pos, false, fv);
                                dsym = find_global_sym_cached(cur.ts->d_val[fn_pos],
                                                              cur.src + cur.ts->d_off[fn_pos], cur.ts->d_len[fn_pos]);
                            } else {
                                fv.type_id = env->syms[dsym].type_id;
                            }
                            emit_begin_call(fv.type_id, dsym);
                            if (cur.match(TK_RPAREN)) {
                                if (!sizeof_depth && call_sp > 0u) emit_call_finish(sc->call_stack[--call_sp]);
                                else if (call_sp > 0u) call_sp--;
                                TypeRec ft = env->types[fv.type_id];
                                val_push(ExprVal{(ft.kind == TY_FUNC) ? ft.base : TID_I32, 0u, 0u, 0u, 0u});
                                vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                            } else {
                                vm_push(FuncVmFrame{VM_CALL, 0u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                                vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            }
                            break;
                        }
                    }
                    vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_PRIMARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                if (fr.phase == 1u) {
                    uint8_t k = cur.kind();
                    if (k == TK_LBRACK) {
                        ExprVal base = val_pop();
                        cur.pos++;
                        uint32_t btid = ty_decay(*env, base.type_id);
                        if (!sizeof_depth) a.push(RAX);
                        vm_push(FuncVmFrame{VM_POSTFIX, 2u, 0u, fr.flag, btid, 0u, 0u, 0u, 0, 0, base});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_DOT || k == TK_ARROW) {
                        ExprVal base = val_pop();
                        cur.pos++;
                        if (cur.kind() == TK_IDENT) {
                            uint32_t agg_tid = base.type_id;
                            if (k == TK_ARROW) {
                                uint32_t bt = ty_decay(*env, base.type_id);
                                agg_tid = (env->types[bt].kind == TY_PTR) ? env->types[bt].base : bt;
                            }
                            FieldRec frec = {}; uint32_t ex = 0u;
                            bool found = find_field_cached(agg_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), frec, ex);
                            cur.pos++;
                            uint32_t off = found ? (frec.offset + ex) : 0u;
                            uint32_t ftid = found ? frec.type_id : TID_I32;
                            uint8_t bo = found ? frec.bit_offset : 0u;
                            uint8_t bw = found ? frec.bit_width : 0u;
                            uint8_t nas = (base.addr_space != 0u) ? base.addr_space : ty_get_as(env->types[agg_tid]);
                            bool is_post_inc = (cur.kind() == TK_INC || cur.kind() == TK_DEC);
                            bool need_addr = (fr.flag != 0u && cur.kind() != TK_DOT && cur.kind() != TK_ARROW && cur.kind() != TK_LBRACK) || is_post_inc;
                            if (!sizeof_depth) {
                                TypeRec ft = env->types[ftid];
                                if (!need_addr && ft.kind != TY_ARRAY && !ty_is_agg(ft)) {
                                    emit_load(ftid, RAX, (int32_t)off, nas);
                                    if (bw > 0u) emit_bitfield_extract(ftid, bo, bw);
                                } else if (off > 0u) {
                                    a.add_ri64(RAX, (int32_t)off);
                                }
                            }
                            val_push(ExprVal{ftid, 1u, bo, bw, nas});
                        } else {
                            val_push(base);
                        }
                        vm_push(fr);
                        break;
                    }
                    if (k == TK_INC || k == TK_DEC) {
                        ExprVal v = val_pop();
                        cur.pos++;
                        if (!sizeof_depth && v.is_lval) {
                            emit_inc_dec(v.type_id, v.bit_off, v.bit_width, v.addr_space, k == TK_INC, true);
                        }
                        val_push(ExprVal{v.type_id, 0u, 0u, 0u, 0u});
                        vm_push(fr);
                        break;
                    }
                    if (k == TK_LPAREN) {
                        ExprVal fv = val_pop();
                        uint32_t ftid = ty_decay(*env, fv.type_id);
                        if (env->types[ftid].kind == TY_PTR) ftid = env->types[ftid].base;
                        cur.pos++;
                        if (!sizeof_depth) a.push(RAX); // indirect callee fn ptr
                        emit_begin_call(ftid, -1);
                        if (cur.match(TK_RPAREN)) {
                            if (!sizeof_depth && call_sp > 0u) emit_call_finish(sc->call_stack[--call_sp]);
                            else if (call_sp > 0u) call_sp--;
                            TypeRec ft = env->types[ftid];
                            val_push(ExprVal{(ft.kind == TY_FUNC) ? ft.base : TID_I32, 0u, 0u, 0u, 0u});
                            vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else {
                            vm_push(FuncVmFrame{VM_CALL, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                        break;
                    }
                    break;
                }
                if (fr.phase == 3u) {
                    ExprVal lv = val_pop();
                    cur.match(TK_RPAREN);
                    cur.pos++; // consume TK_INC / TK_DEC
                    if (!sizeof_depth && lv.is_lval) {
                        emit_inc_dec(lv.type_id, lv.bit_off, lv.bit_width, lv.addr_space, fr.op == TK_INC, true);
                    }
                    val_push(ExprVal{lv.type_id, 0u, 0u, 0u, 0u});
                    vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                if (fr.phase == 2u) {
                    ExprVal iv = val_pop();
                    cur.match(TK_RBRACK);
                    uint32_t btid = fr.u0;
                    uint32_t itid = ty_decay(*env, iv.type_id);
                    uint32_t etid = TID_I8;
                    uint8_t nas = fr.ev.addr_space;
                    if (env->types[btid].kind == TY_PTR) {
                        etid = env->types[btid].base;
                        if (!sizeof_depth) {
                            a.pop(RCX);
                            uint32_t esz = env->types[etid].size;
                            if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                            a.add_rr64(RAX, RCX);
                        }
                    } else if (env->types[itid].kind == TY_PTR) {
                        etid = env->types[itid].base;
                        if (!sizeof_depth) {
                            a.pop(RCX);
                            uint32_t esz = env->types[etid].size;
                            if (esz > 1u) a.imul_rri64(RCX, RCX, (int32_t)esz);
                            a.add_rr64(RAX, RCX);
                        }
                    } else if (!sizeof_depth) {
                        a.pop(RCX);
                        a.add_rr64(RAX, RCX);
                    }
                    bool is_post_inc = (cur.kind() == TK_INC || cur.kind() == TK_DEC);
                    bool need_addr = (fr.flag != 0u && cur.kind() != TK_DOT && cur.kind() != TK_ARROW && cur.kind() != TK_LBRACK) || is_post_inc;
                    TypeRec et = env->types[etid];
                    if (!sizeof_depth && !need_addr && et.kind != TY_ARRAY && !ty_is_agg(et)) {
                        emit_load(etid, RAX, 0, nas);
                    }
                    val_push(ExprVal{etid, 1u, 0u, 0u, nas});
                    vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                break;
            
        } break;
        case VM_CALL: {

                ExprVal av = val_pop();
                if (call_sp > 0u) {
                    device CallState& cs = sc->call_stack[call_sp - 1u];
                    if (!sizeof_depth && cs.nargs == 0u && cur.kind() != TK_COMMA &&
                        cs.direct_sym >= 0 && !cs.ret_mem && !cs.is_var) {
                        uint32_t atid = ty_decay(*env, av.type_id);
                        TypeRec ft = env->types[cs.fn_tid];
                        if (cs.nparams > 0u && ft.members_start < env->max_params) {
                            uint32_t ptid = env->params[ft.members_start].type_id;
                            TypeRec pt = env->types[ptid];
                            if (!ty_is_agg(pt) || pt.kind == TY_I128 || pt.kind == TY_U128) {
                                if (IsArm64Darwin && env->types[av.type_id].kind == TY_VA_LIST) a.mov_rm64(RAX, RAX, 0);
                                emit_cast(atid, ptid);
                                atid = ptid;
                            }
                        } else if (cs.nparams == 0u) {
                            TypeRec at0 = env->types[atid];
                            if (IsArm64Darwin && env->types[av.type_id].kind == TY_VA_LIST) a.mov_rm64(RAX, RAX, 0);
                            if (at0.kind == TY_F32) { emit_cast(atid, TID_F64); atid = TID_F64; }
                            else if (ty_is_int(at0) && at0.size < 4u) {
                                uint32_t p = ty_int_promote(*env, atid);
                                emit_cast(atid, p);
                                atid = p;
                            }
                        }
                        TypeRec at = env->types[atid];
                        if (!ty_is_agg(at)) {
                            cur.match(TK_RPAREN);
                            uint32_t rtid = cs.rtid;
                            if (IsArm64Darwin) {
                                a.call_sym((uint32_t)cs.direct_sym);
                            } else {
                                bool is_fp = ty_is_float(at);
                                a.mov_rr64(R11, RSP);
                                a.sub_ri64(RSP, 16);
                                a.and_ri64(RSP, -16);
                                a.mov_mr64(RSP, 0, R11);
                                if (!is_fp) a.mov_rr64(RDI, RAX);
                                if (cs.nparams == 0u) a.mov_ri32(RAX, is_fp ? 1u : 0u);
                                a.call_sym((uint32_t)cs.direct_sym);
                                a.mov_rm64(RSP, RSP, 0);
                            }
                            emit_call_ret_val(cs);
                            if (non_call_allocs == cs.saved_non_call_allocs) frame_used = cs.f_before_args;
                            call_sp--;
                            val_push(ExprVal{rtid, 0u, 0u, 0u, 0u});
                            vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        }
                    }
                    if (!sizeof_depth) {
                        if (IsArm64Darwin && env->types[av.type_id].kind == TY_VA_LIST) a.mov_rm64(RAX, RAX, 0);
                        emit_emit_call_arg_store(cs, ty_decay(*env, av.type_id));
                    }
                    if (cur.match(TK_COMMA)) {
                        vm_push(fr);
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        cur.match(TK_RPAREN);
                        uint32_t rtid = cs.rtid;
                        if (!sizeof_depth) emit_call_finish(cs);
                        call_sp--;
                        val_push(ExprVal{rtid, 0u, 0u, 0u, 0u});
                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                }
                break;
            
        } break;
        default: break;
        }
    }

    GPUCC_NOINLINE void vm_step_primary_addr(FuncVmFrame fr) {
        switch (fr.kind) {
        case VM_PRIMARY: {

                if (fr.phase == 1u) {
                    cur.match(TK_RPAREN);
                    break;
                }
                uint8_t k = cur.kind();
                if (k == TK_INT || k == TK_CHAR) {
                    uint64_t val = cur.tok_val();
                    uint16_t tf = cur.tok_flags();
                    cur.pos++;
                    uint32_t tid = TID_I32;
                    if (k == TK_INT) {
                        bool is_u = (tf & TF_UNSIGNED) != 0u;
                        bool is_l = (tf & (TF_LONG | TF_LLONG)) != 0u;
                        if (is_l) tid = is_u ? TID_U64 : TID_I64;
                        else if (is_u) tid = (val > 0xFFFFFFFFull) ? TID_U64 : TID_U32;
                        else if (val > 0x7FFFFFFFull) tid = (val <= 0xFFFFFFFFull) ? TID_U32 : TID_I64;
                    }
                    if (!sizeof_depth) a.mov_ri64(RAX, val);
                    val_push(ExprVal{tid, 0u, 0u, 0u, 0u});
                    break;
                }
                if (k == TK_FLOAT) {
                    uint64_t bits = cur.tok_val();
                    uint16_t tf = cur.tok_flags();
                    cur.pos++;
                    bool is_f32 = (tf & TF_FLOAT32) != 0u;
                    if (!sizeof_depth) {
                        if (is_f32) {
                            a.mov_ri64(RCX, bits);
                            a.movq_xr(XMM0, RCX);
                            a.cvtsd2ss(XMM0, XMM0);
                        } else {
                            a.mov_ri64(RCX, bits);
                            a.movq_xr(XMM0, RCX);
                        }
                    }
                    val_push(ExprVal{is_f32 ? TID_F32 : TID_F64, 0u, 0u, 0u, 0u});
                    break;
                }
                if (k == TK_STR) {
                    uint32_t sp_tok = cur.pos;
                    bool is_wide = (cur.tok_flags() & TF_WIDE) != 0u;
                    uint32_t slen = 0u;
                    if (sizeof_depth) {
                        while (cur.kind() == TK_STR) {
                            uint32_t l = cur.tok_len();
                            uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
                            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
                            device const char* s = cur.tok_str();
                            while (i < e) {
                                if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                                slen += is_wide ? 4u : 1u;
                            }
                            cur.pos++;
                        }
                        slen += is_wide ? 4u : 1u;
                        uint32_t arr_tid = tu_make_array(*env, is_wide ? TID_I32 : TID_I8, slen / (is_wide ? 4u : 1u), true);
                        val_push(ExprVal{arr_tid, 0u, 0u, 0u, 0u});
                    } else {
                        uint32_t ro = add_string_rodata(sp_tok, slen, is_wide);
                        while (cur.kind() == TK_STR) cur.pos++;
                        a.lea_rip_reloc(RAX, ro, 0, REL_RODATA);
                        val_push(ExprVal{is_wide ? tu_make_ptr(*env, TID_I32) : TID_CHARPTR, 0u, 0u, 0u, 0u});
                    }
                    break;
                }
                if (k == TK_IDENT) {
                    uint32_t tp = cur.pos++;
                    ExprVal ev = {};
                    emit_ident_load(tp, false, ev);
                    val_push(ev);
                    break;
                }
                if (k == TK_LPAREN) {
                    cur.pos++;
                    if (cur.kind() == TK_LBRACE) {
                        // GNU statement expression `({ stmt...; expr; })`
                        cur.pos++;
                        push_scope();
                        vm_push(FuncVmFrame{VM_STMT_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        vm_push(FuncVmFrame{VM_PRIMARY, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                    break;
                }
                if (is_builtin_tok(k)) {
                    vm_push(FuncVmFrame{VM_BUILTIN, 0u, k, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    break;
                }
                // Unknown primary fallback: emit 0
                cur.pos++;
                if (!sizeof_depth) a.xor_rr32(RAX, RAX);
                val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                break;
            
        } break;
        case VM_ADDR: {

                if (fr.phase == 0u) {
                    uint8_t k = cur.kind();
                    if (k == TK_STAR) {
                        cur.pos++;
                        vm_push(FuncVmFrame{VM_ADDR, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_AMP) {
                        // `(&expr)[i]` / `(&expr)->f` (e.g. SQLite `put2byte`): `&expr` yields pointer directly in RAX!
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_LPAREN) {
                        uint32_t save_p = cur.pos;
                        cur.pos++;
                        if (cur.kind() == TK_LBRACE) {
                            cur.pos = save_p;
                            vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_PRIMARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            break;
                        }
                        LocalTypedefTable lt = get_ltabs();
                        if (!fc_is_type_name_start(cur, *env, &lt)) {
                            uint32_t rp = save_p + 1u;
                            if (cur.ts->d_match && cur.ts->d_match[save_p] != UINT32_MAX && cur.ts->d_match[save_p] < cur.end) {
                                rp = cur.ts->d_match[save_p];
                            } else {
                                int pd = 1;
                                while (rp < cur.end && pd > 0) {
                                    uint8_t rk = cur.kinds[rp];
                                    if (rk == TK_LPAREN) pd++;
                                    else if (rk == TK_RPAREN) { pd--; if (pd == 0) break; }
                                    rp++;
                                }
                            }
                            uint32_t ar = rp + 1u;
                            uint8_t after_rp = (ar < cur.end) ? cur.kinds[ar] : TK_EOF;
                            if (after_rp == TK_ARROW || after_rp == TK_LBRACK || scan_has_top_assign(cur.pos)) {
                                vm_push(FuncVmFrame{VM_ADDR, 2u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            } else {
                                vm_push(FuncVmFrame{VM_ADDR, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                                vm_push(FuncVmFrame{VM_ADDR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            }
                            break;
                        }
                        cur.pos = save_p;
                        // Cast `(T*)p` or compound literal `(T){ ... }` as lvalue base
                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_UNARY, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (k == TK_IDENT && cur.kind(1u) != TK_LPAREN) {
                        uint32_t tp = cur.pos++;
                        uint8_t nk = cur.kind();
                        bool want_addr = (nk != TK_ARROW && nk != TK_LBRACK);
                        ExprVal ev = {};
                        emit_ident_load(tp, want_addr, ev);
                        val_push(ev);
                        // Chain postfix `.`, `->`, `[i]` with flag=1 (keep addr at end!)
                        if (nk == TK_DOT || nk == TK_ARROW || nk == TK_LBRACK) {
                            vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                        break;
                    }
                    // Fallback: evaluate as expression
                    vm_push(FuncVmFrame{VM_POSTFIX, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                } else if (fr.phase == 1u) {
                    ExprVal pv = val_pop();
                    uint32_t ptid = ty_decay(*env, pv.type_id);
                    uint32_t etid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                    uint8_t nk = cur.kind();
                    if (!sizeof_depth && (nk == TK_ARROW || (nk == TK_LBRACK && env->types[etid].kind == TY_PTR))) {
                        emit_load(etid, RAX, 0, pv.addr_space);
                    }
                    val_push(ExprVal{etid, 1u, 0u, 0u, pv.addr_space});
                    if (nk == TK_DOT || nk == TK_ARROW || nk == TK_LBRACK) {
                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else {
                    cur.match(TK_RPAREN);
                    uint8_t nk = cur.kind();
                    if (nk == TK_DOT || nk == TK_ARROW || nk == TK_LBRACK) {
                        if (fr.flag == 0u && !sizeof_depth && val_sp > 0u) {
                            ExprVal top = val_top();
                            if (top.is_lval != 0u && (nk == TK_ARROW || (nk == TK_LBRACK && env->types[top.type_id].kind == TY_PTR))) {
                                emit_load(top.type_id, RAX, 0, top.addr_space);
                            }
                        }
                        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, 1u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                }
                break;
            
        } break;
        case VM_STMT_EXPR: {

                if (fr.phase == 0u) {
                    if (cur.pos >= cur.end || cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) {
                        cur.match(TK_RBRACE);
                        cur.match(TK_RPAREN);
                        pop_scope();
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                        break;
                    }
                    // Look ahead to see if this is the final expression statement
                    uint32_t save_p = cur.pos;
                    LocalTypedefTable lt = get_ltabs();
                    bool is_ctrl = (cur.kind() == TK_IF || cur.kind() == TK_WHILE || cur.kind() == TK_FOR ||
                                    cur.kind() == TK_DO || cur.kind() == TK_SWITCH || cur.kind() == TK_RETURN ||
                                    cur.kind() == TK_GOTO || cur.kind() == TK_BREAK || cur.kind() == TK_CONTINUE ||
                                    cur.kind() == TK_LBRACE || cur.kind() == TK_ASM || cur.kind() == TK_STATIC_ASSERT ||
                                    cur.kind() == TK_SEMI || cur.kind() == TK_CASE || cur.kind() == TK_DEFAULT ||
                                    (cur.kind() == TK_IDENT && cur.kind(1u) == TK_COLON) ||
                                    (cur.kind() == TK_IDENT && dev_streq_cstr(cur.tok_str(), cur.tok_len(), "__label__")) ||
                                    fc_is_type_name_start(cur, *env, &lt));
                    if (!is_ctrl) {
                        vm_push(FuncVmFrame{VM_STMT_EXPR, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        cur.pos = save_p;
                        vm_push(FuncVmFrame{VM_STMT_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                } else {
                    cur.match(TK_SEMI);
                    if (cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) {
                        cur.match(TK_RBRACE);
                        cur.match(TK_RPAREN);
                        pop_scope();
                        // Keep value on val_stack!
                    } else {
                        val_pop();
                        vm_push(FuncVmFrame{VM_STMT_EXPR, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    }
                }
                break;
            
        } break;
        default: break;
        }
    }

    GPUCC_NOINLINE void vm_step_builtin(FuncVmFrame fr) {
        switch (0) { default: {

                uint8_t bk = fr.op;
                if (fr.phase == 0u) {
                    if (bk == TK_BUILTIN_VA_START) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_END || bk == TK_BUILTIN_PREFETCH) {
                        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_UNREACHABLE) {
                        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_TRAP) {
                        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        if (!sizeof_depth) a.ud2();
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_COPY) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_ARG) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_OFFSETOF) {
                        cur.pos++; cur.match(TK_LPAREN);
                        LocalTypedefTable lt = get_ltabs();
                        uint32_t cur_tid = fc_parse_type_name(cur, *env, &lt);
                        cur.match(TK_COMMA);
                        uint64_t off = 0ull;
                        while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                            if (cur.kind() == TK_DOT) cur.pos++;
                            if (cur.kind() == TK_IDENT) {
                                FieldRec frec = {}; uint32_t ex = 0u;
                                if (find_field_cached(cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), frec, ex)) {
                                    off += (uint64_t)(frec.offset + ex);
                                    cur_tid = frec.type_id;
                                }
                                cur.pos++;
                            } else if (cur.kind() == TK_LBRACK) {
                                cur.pos++;
                                uint32_t esz = 1u;
                                if (env->types[cur_tid].kind == TY_ARRAY) {
                                    cur_tid = env->types[cur_tid].base;
                                    esz = env->types[cur_tid].size;
                                }
                                int64_t idx = eval_const_expr_lt(cur, *env, &lt);
                                off += (uint64_t)(idx * (int64_t)esz);
                                cur.match(TK_RBRACK);
                            } else cur.pos++;
                        }
                        cur.match(TK_RPAREN);
                        if (!sizeof_depth) a.mov_ri64(RAX, off);
                        val_push(ExprVal{TID_U64, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_EXPECT) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_OBJ_SIZE) {
                        cur.pos++;
                        int64_t os_val = -1ll;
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
                            os_val = (os_type & 2ll) ? 0ll : -1ll;
                        }
                        if (!sizeof_depth) a.mov_ri64(RAX, (uint64_t)os_val);
                        val_push(ExprVal{TID_U64, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_CONSTANT_P) {
                        cur.pos++;
                        uint32_t as = cur.pos + (cur.kind() == TK_LPAREN ? 1u : 0u);
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        uint32_t ae = (cur.pos > as) ? (cur.pos - 1u) : as;
                        uint32_t cval = is_pure_const_arg_span(as, ae) ? 1u : 0u;
                        if (!sizeof_depth) {
                            if (cval) a.mov_ri32(RAX, 1u);
                            else a.xor_rr32(RAX, RAX);
                        }
                        val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_GENERIC) {
                        cur.pos++; cur.match(TK_LPAREN);
                        uint32_t save_szd = sizeof_depth;
                        uint32_t save_ap = a.pos, save_ar = a.num_relocs;
                        uint32_t save_aov = a.overflow ? 1u : 0u;
                        sizeof_depth++;
                        vm_push(FuncVmFrame{VM_BUILTIN, 4u, bk, (uint8_t)save_aov, save_szd, save_ap, save_ar, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_ADD_OVF || bk == TK_BUILTIN_SUB_OVF || bk == TK_BUILTIN_MUL_OVF) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_TYPES_COMPAT) {
                        cur.pos++; cur.match(TK_LPAREN);
                        LocalTypedefTable lt = get_ltabs();
                        uint32_t t1 = fc_parse_type_name(cur, *env, &lt);
                        cur.match(TK_COMMA);
                        uint32_t t2 = fc_parse_type_name(cur, *env, &lt);
                        cur.match(TK_RPAREN);
                        uint32_t res = ty_are_compatible(*env, t1, t2) ? 1u : 0u;
                        if (!sizeof_depth) a.mov_ri32(RAX, res);
                        val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_CHOOSE_EXPR) {
                        cur.pos++; cur.match(TK_LPAREN);
                        LocalTypedefTable lt = get_ltabs();
                        int64_t cv = eval_const_expr_lt(cur, *env, &lt);
                        cur.match(TK_COMMA);
                        if (cv != 0) {
                            vm_push(FuncVmFrame{VM_BUILTIN, 2u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        } else {
                            int pd = 0;
                            while (cur.pos < cur.end) {
                                uint8_t tk = cur.kind();
                                if (tk == TK_LPAREN) pd++;
                                else if (tk == TK_RPAREN) pd--;
                                else if (tk == TK_COMMA && pd == 0) { cur.pos++; break; }
                                cur.pos++;
                            }
                            vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                        break;
                    }
                    if (bk == TK_BUILTIN_INF) {
                        uint16_t tf = cur.tok_flags();
                        cur.pos++; if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        bool is_f32 = (tf & TF_FLOAT32) != 0u;
                        if (!sizeof_depth) {
                            if (is_f32) { a.mov_ri32(RCX, 0x7F800000u); a.movd_xr(XMM0, RCX); }
                            else { a.mov_ri64(RCX, 0x7FF0000000000000ull); a.movq_xr(XMM0, RCX); }
                        }
                        val_push(ExprVal{is_f32 ? TID_F32 : TID_F64, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_NAN) {
                        uint16_t tf = cur.tok_flags();
                        cur.pos++; if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        bool is_f32 = (tf & TF_FLOAT32) != 0u;
                        if (!sizeof_depth) {
                            if (is_f32) { a.mov_ri32(RCX, 0x7FC00000u); a.movd_xr(XMM0, RCX); }
                            else { a.mov_ri64(RCX, 0x7FF8000000000000ull); a.movq_xr(XMM0, RCX); }
                        }
                        val_push(ExprVal{is_f32 ? TID_F32 : TID_F64, 0u, 0u, 0u, 0u});
                        break;
                    }
                    // Single-arg bit/alloca builtins
                    if (bk == TK_BUILTIN_BSWAP16 || bk == TK_BUILTIN_BSWAP32 || bk == TK_BUILTIN_BSWAP64 ||
                        bk == TK_BUILTIN_CLZ || bk == TK_BUILTIN_CLZLL || bk == TK_BUILTIN_CTZ || bk == TK_BUILTIN_CTZLL ||
                        bk == TK_BUILTIN_POPCOUNT || bk == TK_BUILTIN_POPCOUNTLL || bk == TK_BUILTIN_FFS || bk == TK_BUILTIN_FFSLL ||
                        bk == TK_BUILTIN_ALLOCA) {
                        cur.pos++; cur.match(TK_LPAREN);
                        vm_push(FuncVmFrame{VM_BUILTIN, 1u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    // Fallback: emit call to libc symbol name (`memcpy`, `memset`, `memmove`, `memcmp`, `strlen`)
                    if (bk == TK_BUILTIN_MEMCPY || bk == TK_BUILTIN_MEMSET || bk == TK_BUILTIN_MEMMOVE ||
                        bk == TK_BUILTIN_MEMCMP || bk == TK_BUILTIN_STRLEN) {
                        constant const char* fn = "memcpy";
                        uint32_t flen = 6u;
                        uint32_t rtid = TID_VOIDPTR;
                        if (bk == TK_BUILTIN_MEMSET) { fn = "memset"; flen = 6u; }
                        else if (bk == TK_BUILTIN_MEMMOVE) { fn = "memmove"; flen = 7u; }
                        else if (bk == TK_BUILTIN_MEMCMP) { fn = "memcmp"; flen = 6u; rtid = TID_I32; }
                        else if (bk == TK_BUILTIN_STRLEN) { fn = "strlen"; flen = 6u; rtid = TID_U64; }
                        uint64_t h = 14695981039346656037ull;
                        for (uint32_t i = 0u; i < flen; i++) { h ^= (uint64_t)(uchar)fn[i]; h *= 1099511628211ull; }
                        int32_t sid = -1;
                        uint32_t cur_n = env->num_syms;
                        for (uint32_t i = 0u; i < cur_n; i++) {
                            if (env->syms[i].name_hash == h && env->syms[i].name_len == flen) { sid = (int32_t)i; break; }
                        }
                        if (sid < 0) {
                            uint32_t so = tu_alloc_synth(*env, flen);
                            if (so != UINT32_MAX) {
                                for (uint32_t i = 0u; i < flen; i++) env->synth_names[so + i] = fn[i];
                                TypeRec ft = {}; ft.kind = TY_FUNC; ft.is_complete = 1u; ft.base = rtid; ft.is_variadic = 1u;
                                uint32_t ftid = tu_alloc_type(*env, ft);
                                SymRec sr = {}; sr.name_hash = h; sr.name_off = so | 0x80000000u; sr.name_len = flen;
                                sr.type_id = ftid; sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                                sid = tu_add_sym(*env, env->sym_hash, sr);
                            }
                        }
                        cur.pos++; cur.match(TK_LPAREN);
                        uint32_t ftid = (sid >= 0) ? env->syms[sid].type_id : TID_VOIDPTR;
                        emit_begin_call(ftid, sid);
                        if (cur.match(TK_RPAREN)) {
                            if (!sizeof_depth && call_sp > 0u) emit_call_finish(sc->call_stack[--call_sp]);
                            else if (call_sp > 0u) call_sp--;
                            val_push(ExprVal{rtid, 0u, 0u, 0u, 0u});
                        } else {
                            vm_push(FuncVmFrame{VM_CALL, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                            vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        }
                        break;
                    }
                    // Other builtins: skip args and return 0
                    cur.pos++; if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    if (!sizeof_depth) a.xor_rr32(RAX, RAX);
                    val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    break;
                }
                if (fr.phase == 1u) {
                    if (bk == TK_BUILTIN_ADD_OVF || bk == TK_BUILTIN_SUB_OVF || bk == TK_BUILTIN_MUL_OVF) {
                        val_pop();
                        if (!sizeof_depth) a.push(RAX);
                        cur.match(TK_COMMA);
                        vm_push(FuncVmFrame{VM_BUILTIN, 2u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_START) {
                        val_pop();
                        cur.match(TK_COMMA);
                        int pd = 0;
                        while (cur.pos < cur.end) {
                            uint8_t tk = cur.kind();
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                            cur.pos++;
                        }
                        cur.match(TK_RPAREN);
                        if (!sizeof_depth) {
                            if (IsArm64Darwin) {
                                a.lea(RCX, RBP, va_overflow_off);
                                a.mov_mr64(RAX, 0, RCX);
                            } else {
                                a.mov_ri32(RCX, va_gp_start); a.mov_mr32(RAX, 0, RCX);
                                a.mov_ri32(RCX, va_fp_start); a.mov_mr32(RAX, 4, RCX);
                                a.lea(RCX, RBP, va_overflow_off); a.mov_mr64(RAX, 8, RCX);
                                a.lea(RCX, RBP, rsa_rbp_off, 176u); a.mov_mr64(RAX, 16, RCX);
                            }
                        }
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_COPY) {
                        val_pop();
                        if (!sizeof_depth) a.push(RAX);
                        cur.match(TK_COMMA);
                        vm_push(FuncVmFrame{VM_BUILTIN, 2u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_ARG) {
                        val_pop();
                        if (!sizeof_depth) a.push(RAX);
                        cur.match(TK_COMMA);
                        LocalTypedefTable lt = get_ltabs();
                        uint32_t vtid = fc_parse_type_name(cur, *env, &lt);
                        cur.match(TK_RPAREN);
                        if (!sizeof_depth) {
                            a.pop(R10);
                            TypeRec vt = env->types[vtid];
                            if (IsArm64Darwin) {
                                uint32_t step = (vt.size > 8u) ? ((vt.size + 7u) & ~7u) : 8u;
                                a.mov_rm64(RDX, R10, 0);
                                a.lea(RCX, RDX, (int32_t)step);
                                a.mov_mr64(R10, 0, RCX);
                                if (ty_is_agg(vt)) a.mov_rr64(RAX, RDX);
                                else emit_load(vtid, RDX, 0);
                            } else if (ty_is_float(vt)) {
                                a.mov_rm32(RCX, R10, 4);
                                a.cmp_ri32(RCX, 160);
                                uint32_t j_ovf = a.jcc_rel32(CC_A);
                                a.mov_rm64(RDX, R10, 16);
                                a.add_rr64(RDX, RCX);
                                a.add_ri64(RCX, 16);
                                a.mov_mr32(R10, 4, RCX);
                                uint32_t j_load = a.jmp_rel32();
                                a.patch_branch(j_ovf, a.pos);
                                a.mov_rm64(RDX, R10, 8);
                                a.lea(RCX, RDX, 8);
                                a.mov_mr64(R10, 8, RCX);
                                a.patch_branch(j_load, a.pos);
                                emit_load(vtid, RDX, 0);
                            } else if (!ty_is_agg(vt)) {
                                a.mov_rm32(RCX, R10, 0);
                                a.cmp_ri32(RCX, 40);
                                uint32_t j_ovf = a.jcc_rel32(CC_A);
                                a.mov_rm64(RDX, R10, 16);
                                a.add_rr64(RDX, RCX);
                                a.add_ri64(RCX, 8);
                                a.mov_mr32(R10, 0, RCX);
                                uint32_t j_load = a.jmp_rel32();
                                a.patch_branch(j_ovf, a.pos);
                                a.mov_rm64(RDX, R10, 8);
                                a.lea(RCX, RDX, 8);
                                a.mov_mr64(R10, 8, RCX);
                                a.patch_branch(j_load, a.pos);
                                emit_load(vtid, RDX, 0);
                            } else {
                                uint32_t step = (vt.size + 7u) & ~7u;
                                a.mov_rm64(RAX, R10, 8);
                                a.lea(RCX, RAX, (int32_t)step);
                                a.mov_mr64(R10, 8, RCX);
                            }
                        }
                        val_push(ExprVal{vtid, 0u, 0u, 0u, 0u});
                        break;
                    }
                    if (bk == TK_BUILTIN_EXPECT) {
                        cur.match(TK_COMMA);
                        int pd = 0;
                        while (cur.pos < cur.end) {
                            uint8_t tk = cur.kind();
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                            cur.pos++;
                        }
                        cur.match(TK_RPAREN);
                        break; // keep first arg's ExprVal on val_stack!
                    }
                    if (bk == TK_BUILTIN_CHOOSE_EXPR) {
                        cur.match(TK_RPAREN);
                        break;
                    }
                    // Single-arg bit/alloca builtins completion
                    ExprVal av = val_pop();
                    cur.match(TK_RPAREN);
                    uint32_t rtid = TID_I32;
                    if (bk == TK_BUILTIN_BSWAP16) {
                        if (!sizeof_depth) { a.movzx_rr16(RCX, RAX); a.shr_i64(RAX, 8u); a.shl_i64(RCX, 8u); a.or_rr64(RAX, RCX); a.movzx_rr16(RAX, RAX); }
                        rtid = TID_U16;
                    } else if (bk == TK_BUILTIN_BSWAP32) {
                        if (!sizeof_depth) a.bswap32(RAX);
                        rtid = TID_U32;
                    } else if (bk == TK_BUILTIN_BSWAP64) {
                        if (!sizeof_depth) a.bswap64(RAX);
                        rtid = TID_U64;
                    } else if (bk == TK_BUILTIN_CLZ) {
                        if (!sizeof_depth) { a.bsr32(RAX, RAX); a.xor_ri32(RAX, 31); }
                    } else if (bk == TK_BUILTIN_CLZLL) {
                        if (!sizeof_depth) { a.bsr64(RAX, RAX); a.xor_ri64(RAX, 63); }
                    } else if (bk == TK_BUILTIN_CTZ) {
                        if (!sizeof_depth) a.bsf32(RAX, RAX);
                    } else if (bk == TK_BUILTIN_CTZLL) {
                        if (!sizeof_depth) a.bsf64(RAX, RAX);
                    } else if (bk == TK_BUILTIN_POPCOUNT) {
                        if (!sizeof_depth) a.popcnt32(RAX, RAX);
                    } else if (bk == TK_BUILTIN_POPCOUNTLL) {
                        if (!sizeof_depth) a.popcnt64(RAX, RAX);
                    } else if (bk == TK_BUILTIN_FFS) {
                        if (!sizeof_depth) { a.test_rr32(RAX, RAX); uint32_t jz = a.jcc_rel32(CC_E); a.bsf32(RAX, RAX); a.add_ri32(RAX, 1); a.patch_branch(jz, a.pos); }
                    } else if (bk == TK_BUILTIN_FFSLL) {
                        if (!sizeof_depth) { a.test_rr64(RAX, RAX); uint32_t jz = a.jcc_rel32(CC_E); a.bsf64(RAX, RAX); a.add_ri32(RAX, 1); a.patch_branch(jz, a.pos); }
                    } else if (bk == TK_BUILTIN_ALLOCA) {
                        if (!sizeof_depth) { a.add_ri64(RAX, 15); a.and_ri64(RAX, -16); a.sub_rr64(RSP, RAX); a.mov_rr64(RAX, RSP); }
                        rtid = TID_VOIDPTR;
                    }
                    (void)av;
                    val_push(ExprVal{rtid, 0u, 0u, 0u, 0u});
                    break;
                }
                if (fr.phase == 2u) {
                    if (bk == TK_BUILTIN_ADD_OVF || bk == TK_BUILTIN_SUB_OVF || bk == TK_BUILTIN_MUL_OVF) {
                        val_pop();
                        if (!sizeof_depth) a.push(RAX);
                        cur.match(TK_COMMA);
                        vm_push(FuncVmFrame{VM_BUILTIN, 3u, bk, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        break;
                    }
                    if (bk == TK_BUILTIN_VA_COPY) {
                        val_pop();
                        if (!sizeof_depth) {
                            a.pop(RCX);
                            if (IsArm64Darwin) {
                                a.mov_rm64(RDX, RAX, 0);
                                a.mov_mr64(RCX, 0, RDX);
                            } else {
                                for (int off = 0; off < 24; off += 8) {
                                    a.mov_rm64(RDX, RAX, off);
                                    a.mov_mr64(RCX, off, RDX);
                                }
                            }
                        }
                        cur.match(TK_RPAREN);
                        val_push(ExprVal{TID_VOID, 0u, 0u, 0u, 0u});
                    } else if (bk == TK_BUILTIN_CHOOSE_EXPR) {
                        cur.match(TK_COMMA);
                        int pd = 0;
                        while (cur.pos < cur.end) {
                            uint8_t tk = cur.kind();
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                            cur.pos++;
                        }
                        cur.match(TK_RPAREN);
                    }
                } else if (fr.phase == 3u) {
                    if (bk == TK_BUILTIN_ADD_OVF || bk == TK_BUILTIN_SUB_OVF || bk == TK_BUILTIN_MUL_OVF) {
                        ExprVal vp = val_pop();
                        cur.match(TK_RPAREN);
                        if (!sizeof_depth) {
                            uint32_t dt = ty_decay(*env, vp.type_id);
                            uint32_t res_tid = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_U64;
                            TypeRec rt = env->types[res_tid];
                            bool is64 = (rt.size == 8u);
                            bool is_u = (rt.is_unsigned != 0u);
                            if (IsArm64Darwin) {
                                int32_t ps = alloc_stack(8u, 8u);
                                a.mov_mr64(RBP, ps, RAX); // save res_ptr
                                a.pop(R11);               // b
                                a.pop(R8);                // a
                                a.mov_rr64(RAX, R8);
                                if (bk == TK_BUILTIN_ADD_OVF) {
                                    if (is64) a.add_rr64(RAX, R11); else a.add_rr32(RAX, R11);
                                } else if (bk == TK_BUILTIN_SUB_OVF) {
                                    if (is64) a.sub_rr64(RAX, R11); else a.sub_rr32(RAX, R11);
                                } else {
                                    if (is64) a.imul_rr64(RAX, R11); else a.imul_rr32(RAX, R11);
                                }
                                a.mov_rm64(R10, RBP, ps);
                                emit_store(res_tid, R10, 0);
                                if (bk == TK_BUILTIN_ADD_OVF) {
                                    if (is_u) {
                                        if (is64) a.cmp_rr64(RAX, R8); else a.cmp_rr32(RAX, R8);
                                        a.setcc(CC_B, RCX);
                                    } else {
                                        a.mov_rr64(R9, RAX); a.xor_rr64(R9, R8);
                                        a.mov_rr64(R10, RAX); a.xor_rr64(R10, R11);
                                        a.and_rr64(R9, R10);
                                        if (is64) a.test_rr64(R9, R9); else a.test_rr32(R9, R9);
                                        a.setcc(CC_S, RCX);
                                    }
                                } else if (bk == TK_BUILTIN_SUB_OVF) {
                                    if (is_u) {
                                        if (is64) a.cmp_rr64(R8, R11); else a.cmp_rr32(R8, R11);
                                        a.setcc(CC_B, RCX);
                                    } else {
                                        a.mov_rr64(R9, R8); a.xor_rr64(R9, R11);
                                        a.mov_rr64(R10, R8); a.xor_rr64(R10, RAX);
                                        a.and_rr64(R9, R10);
                                        if (is64) a.test_rr64(R9, R9); else a.test_rr32(R9, R9);
                                        a.setcc(CC_S, RCX);
                                    }
                                } else {
                                    a.xor_rr32(RCX, RCX);
                                    if (is64) a.test_rr64(R8, R8); else a.test_rr32(R8, R8);
                                    uint32_t jz = a.jcc_rel32(CC_E);
                                    if (is_u) {
                                        if (is64) a.div64(R8); else a.div32(R8);
                                    } else {
                                        if (is64) { a.cqo(); a.idiv64(R8); } else { a.cdq(); a.idiv32(R8); }
                                    }
                                    if (is64) a.cmp_rr64(RAX, R11); else a.cmp_rr32(RAX, R11);
                                    a.setcc(CC_NE, RCX);
                                    a.patch_branch(jz, a.pos);
                                }
                                a.movzx_rr8(RAX, RCX);
                            } else {
                                a.mov_rr64(R10, RAX);
                                a.pop(R11);
                                a.pop(RAX);
                                if (bk == TK_BUILTIN_ADD_OVF) {
                                    if (is64) a.add_rr64(RAX, R11); else a.add_rr32(RAX, R11);
                                    a.setcc(is_u ? CC_B : CC_O, RCX);
                                } else if (bk == TK_BUILTIN_SUB_OVF) {
                                    if (is64) a.sub_rr64(RAX, R11); else a.sub_rr32(RAX, R11);
                                    a.setcc(is_u ? CC_B : CC_O, RCX);
                                } else {
                                    if (is64) a.imul_rr64(RAX, R11); else a.imul_rr32(RAX, R11);
                                    a.setcc(CC_O, RCX);
                                }
                                emit_store(res_tid, R10, 0);
                                a.movzx_rr8(RAX, RCX);
                            }
                        }
                        val_push(ExprVal{TID_BOOL, 0u, 0u, 0u, 0u});
                    }
                } else if (fr.phase == 4u) {
                    ExprVal ctrl = val_pop();
                    sizeof_depth = fr.u0;
                    a.pos = fr.u1;
                    a.num_relocs = fr.u2;
                    a.overflow = (fr.flag != 0u);
                    uint32_t ctrl_tid = ty_decay(*env, ctrl.type_id);
                    cur.match(TK_COMMA);
                    uint32_t matched_pos = UINT32_MAX, default_pos = UINT32_MAX;
                    LocalTypedefTable lt = get_ltabs();
                    while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                        bool is_def = cur.match(TK_DEFAULT);
                        uint32_t cand_tid = TID_VOID;
                        if (!is_def) cand_tid = fc_parse_type_name(cur, *env, &lt);
                        cur.match(TK_COLON);
                        uint32_t epos = cur.pos;
                        if (is_def) default_pos = epos;
                        else if (matched_pos == UINT32_MAX && ty_are_compatible(*env, ctrl_tid, cand_tid)) matched_pos = epos;
                        skip_expr_to_delim(TK_COMMA, TK_RPAREN);
                        if (!cur.match(TK_COMMA)) break;
                    }
                    cur.match(TK_RPAREN);
                    uint32_t after_g = cur.pos;
                    uint32_t pick = (matched_pos != UINT32_MAX) ? matched_pos : default_pos;
                    if (pick != UINT32_MAX) {
                        cur.pos = pick;
                        vm_push(FuncVmFrame{VM_BUILTIN, 5u, bk, 0u, after_g, 0u, 0u, 0u, 0, 0, {}});
                        vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    } else {
                        if (!sizeof_depth) a.xor_rr32(RAX, RAX);
                        val_push(ExprVal{TID_I32, 0u, 0u, 0u, 0u});
                    }
                } else if (fr.phase == 5u) {
                    cur.pos = fr.u0;
                }
                break;
            
        } break; }
    }

    // ---- GNU Extended Inline Assembly (Zero-Recursion Continuation-VM) ----
    GPUCC_NOINLINE uint32_t decode_asm_strs(thread uint32_t& pos, uint32_t end, device char* dst, uint32_t cap) const {
        uint32_t out = 0u;
        while (pos < end && cur.kinds[pos] == TK_STR) {
            device const char* s = cur.src + cur.offs[pos];
            uint32_t l = cur.lens[pos];
            uint32_t i = (cur.ts->d_flags[pos] & TF_WIDE) ? 2u : 1u;
            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
            while (i < e && out < cap) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (int)(uchar)s[i++];
                dst[out++] = (char)ch;
            }
            pos++;
        }
        if (out < cap) dst[out] = '\0';
        return out;
    }

    inline bool asm_streq_cstr(device const char* s, uint32_t l, constant const char* lit) const {
        uint32_t i = 0u;
        while (lit[i] != '\0') {
            if (i >= l || s[i] != lit[i]) return false;
            i++;
        }
        return i == l;
    }

    inline uint8_t parse_asm_cc_str(device const char* s, uint32_t l) const {
        if (asm_streq_cstr(s, l, "e") || asm_streq_cstr(s, l, "z")) return CC_E;
        if (asm_streq_cstr(s, l, "ne") || asm_streq_cstr(s, l, "nz")) return CC_NE;
        if (asm_streq_cstr(s, l, "c") || asm_streq_cstr(s, l, "b") || asm_streq_cstr(s, l, "nae")) return CC_B;
        if (asm_streq_cstr(s, l, "nc") || asm_streq_cstr(s, l, "nb") || asm_streq_cstr(s, l, "ae")) return CC_AE;
        if (asm_streq_cstr(s, l, "a") || asm_streq_cstr(s, l, "nbe")) return CC_A;
        if (asm_streq_cstr(s, l, "be") || asm_streq_cstr(s, l, "na")) return CC_BE;
        if (asm_streq_cstr(s, l, "s")) return CC_S;
        if (asm_streq_cstr(s, l, "ns")) return CC_NS;
        if (asm_streq_cstr(s, l, "o")) return CC_O;
        if (asm_streq_cstr(s, l, "no")) return CC_NO;
        if (asm_streq_cstr(s, l, "p") || asm_streq_cstr(s, l, "pe")) return CC_P;
        if (asm_streq_cstr(s, l, "np") || asm_streq_cstr(s, l, "po")) return CC_NP;
        if (asm_streq_cstr(s, l, "l") || asm_streq_cstr(s, l, "nge")) return CC_L;
        if (asm_streq_cstr(s, l, "ge") || asm_streq_cstr(s, l, "nl")) return CC_GE;
        if (asm_streq_cstr(s, l, "le") || asm_streq_cstr(s, l, "ng")) return CC_LE;
        if (asm_streq_cstr(s, l, "g") || asm_streq_cstr(s, l, "nle")) return CC_G;
        return CC_E;
    }

    GPUCC_NOINLINE uint32_t find_const_switch_arm(uint32_t body_lbrace, uint32_t body_rbrace, int64_t sw_val) const {
        uint32_t match_pos = UINT32_MAX, def_pos = UINT32_MAX;
        uint32_t p = body_lbrace + 1u;
        int bdep = 0;
        LocalTypedefTable lt = get_ltabs();
        while (p < body_rbrace) {
            uint8_t tk = cur.kinds[p];
            if (tk == TK_LBRACE) { bdep++; p++; continue; }
            if (tk == TK_RBRACE) { if (bdep > 0) bdep--; p++; continue; }
            if (bdep == 0 && tk == TK_CASE) {
                TokCursor cc = make_cursor(cur.ts, p + 1u, body_rbrace, cur.dscr);
                int64_t cv = eval_const_expr_lt(cc, *env, &lt);
                int64_t cv_hi = cv;
                if (cc.match(TK_ELLIPSIS)) cv_hi = eval_const_expr_lt(cc, *env, &lt);
                cc.match(TK_COLON);
                if (sw_val >= cv && sw_val <= cv_hi && match_pos == UINT32_MAX) match_pos = cc.pos;
                p = cc.pos;
                continue;
            }
            if (bdep == 0 && tk == TK_DEFAULT) {
                p++;
                if (p < body_rbrace && cur.kinds[p] == TK_COLON) p++;
                if (def_pos == UINT32_MAX) def_pos = p;
                continue;
            }
            p++;
        }
        return (match_pos != UINT32_MAX) ? match_pos : def_pos;
    }

    GPUCC_NOINLINE bool is_range_pure_const(uint32_t es, uint32_t ee, thread int64_t& out_val) const {
        if (es >= ee) return false;
        for (uint32_t p = es; p < ee; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OBJ_SIZE) {
                if (p + 1u < ee && cur.kinds[p + 1u] == TK_LPAREN) {
                    int pd = 1;
                    p += 2u;
                    bool has_brace = false, has_colon = false;
                    while (p < ee && pd > 0) {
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
                int32_t li = find_local(cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (li >= 0) {
                    if (sc->locals[li].kind == 2u || sc->locals[li].kind == 3u || sc->locals[li].known_kind == 1u) continue;
                    return false;
                }
                int32_t sid = find_global_sym_cached(cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) continue;
                if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2u &&
                    p + 1u < ee && cur.kinds[p + 1u] == TK_LPAREN) {
                    int pd = 1; p += 2u;
                    while (p < ee && pd > 0) {
                        if (cur.kinds[p] == TK_LPAREN) pd++;
                        else if (cur.kinds[p] == TK_RPAREN) pd--;
                        p++;
                    }
                    p--;
                    continue;
                }
                return false;
            }
            if (k == TK_STR || k == TK_FLOAT || k == TK_COMMA || k == TK_ASSIGN ||
                k == TK_INC || k == TK_DEC || k == TK_LBRACE || k == TK_RBRACE || k == TK_SEMI) return false;
        }
        TokCursor ec = make_cursor(cur.ts, es, ee, cur.dscr);
        LocalTypedefTable lt = get_ltabs();
        int64_t v = eval_const_expr_lt(ec, *env, &lt);
        if (ec.pos == ee) { out_val = v; return true; }
        return false;
    }

    GPUCC_NOINLINE bool try_extract_global_sym_expr(
        uint32_t es, uint32_t ee, bool allow_deref, thread uint32_t& out_sid, thread int64_t& out_add)
    {
        uint32_t p = es, e = ee;
        out_add = 0;
        if (p >= e) return false;
        bool had_outer_amp = false;
        while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1u && cur.kinds[e - 1u] == TK_RPAREN) {
            int d = 0; bool encloses = true;
            for (uint32_t k = p; k < e - 1u; k++) {
                if (cur.kinds[k] == TK_LPAREN) d++;
                else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { p++; e--; } else break;
        }
        if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; }
        int64_t trail_brack_idx = 0;
        bool has_trail_brack = false;
        if (had_outer_amp && e > p + 2u && cur.kinds[e - 1u] == TK_RBRACK) {
            int bd = 1;
            uint32_t lb = e - 2u;
            while (lb > p && bd > 0) {
                if (cur.kinds[lb] == TK_RBRACK) bd++;
                else if (cur.kinds[lb] == TK_LBRACK) { bd--; if (bd == 0) break; }
                lb--;
            }
            if (bd == 0 && cur.kinds[lb] == TK_LBRACK && is_range_pure_const(lb + 1u, e - 1u, trail_brack_idx)) {
                has_trail_brack = true;
                e = lb;
            }
        }
        uint32_t cast_elem_sz = 0u;
        bool stripped = true;
        while (stripped && p < e) {
            stripped = false;
            while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1u && cur.kinds[e - 1u] == TK_RPAREN) {
                int d = 0; bool encloses = true;
                for (uint32_t k = p; k < e - 1u; k++) {
                    if (cur.kinds[k] == TK_LPAREN) d++;
                    else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
                }
                if (encloses) { p++; e--; stripped = true; } else break;
            }
            if ((allow_deref || had_outer_amp) && p < e && cur.kinds[p] == TK_STAR) { p++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_LPAREN) {
                TokCursor pr = make_cursor(cur.ts, p + 1u, e, cur.dscr);
                LocalTypedefTable lt = get_ltabs();
                if (fc_is_type_name_start(pr, *env, &lt)) {
                    uint32_t ctid = fc_parse_type_name(pr, *env, &lt);
                    if (pr.match(TK_RPAREN) && pr.pos < e) {
                        if (cast_elem_sz == 0u && env->types[ctid].kind == TY_PTR) {
                            cast_elem_sz = env->types[env->types[ctid].base].size;
                            if (cast_elem_sz == 0u) cast_elem_sz = 1u;
                        }
                        p = pr.pos;
                        stripped = true;
                        continue;
                    }
                }
            }
        }
        if (p < e && cur.kinds[p] == TK_IDENT) {
            uint64_t h = cur.vals[p];
            device const char* nm = cur.src + cur.offs[p];
            uint32_t nl = cur.lens[p];
            int32_t li = find_local(h, nm, nl);
            int32_t sid = -1;
            bool from_known_ptr = false;
            if (li >= 0) {
                if (sc->locals[li].kind == 0u && sc->locals[li].known_kind == 2u) {
                    sid = sc->locals[li].known_sym_id;
                    out_add += sc->locals[li].enum_val;
                    from_known_ptr = true;
                } else if (sc->locals[li].kind == 1u) {
                    sid = sc->locals[li].rbp_off;
                } else {
                    return false;
                }
            } else {
                sid = find_global_sym_cached(h, nm, nl);
            }
            if (sid >= 0 && (env->syms[sid].kind == SYM_VAR || env->syms[sid].kind == SYM_FUNC)) {
                uint32_t ctid = env->syms[sid].type_id;
                p++;
                while (p < e) {
                    if (cur.kinds[p] == TK_DOT && p + 1u < e && cur.kinds[p + 1u] == TK_IDENT) {
                        FieldRec f = {}; uint32_t ex = 0u;
                        if (find_field_cached(ctid, cur.vals[p + 1u], cur.src + cur.offs[p + 1u], cur.lens[p + 1u], f, ex)) {
                            out_add += (int64_t)(f.offset + ex);
                            ctid = f.type_id;
                        }
                        p += 2u;
                    } else if (cur.kinds[p] == TK_LBRACK) {
                        uint32_t rb = p + 1u; int bd = 1;
                        while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                        int64_t bidx = 0;
                        if (bd == 0 && is_range_pure_const(p + 1u, rb - 1u, bidx)) {
                            uint32_t esz = (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1u;
                            if (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ctid = env->types[ctid].base;
                            out_add += bidx * (int64_t)(esz ? esz : 1u);
                            p = rb;
                        } else return false;
                    } else break;
                }
                if (has_trail_brack) {
                    uint32_t esz = cast_elem_sz ? cast_elem_sz :
                                   ((env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1u);
                    out_add += trail_brack_idx * (int64_t)(esz ? esz : 1u);
                }
                bool ok_addr = allow_deref || had_outer_amp || from_known_ptr ||
                               env->syms[sid].kind == SYM_FUNC ||
                               (ctid < env->max_types && env->types[ctid].kind == TY_ARRAY);
                if (!ok_addr) return false;
                if (p == e) { out_sid = (uint32_t)sid; return true; }
                if (p + 1u < e && (cur.kinds[p] == TK_PLUS || cur.kinds[p] == TK_MINUS)) {
                    int64_t delta = 0;
                    if (is_range_pure_const(p + 1u, e, delta)) {
                        out_sid = (uint32_t)sid;
                        out_add += (cur.kinds[p] == TK_MINUS) ? -delta : delta;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    static inline void asm_skip_ws_cmt(device const char* s, uint32_t len, thread uint32_t& p) {
        while (p < len) {
            if (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ';') { p++; continue; }
            if (p + 1u < len && s[p] == '/' && s[p + 1u] == '*') {
                p += 2u;
                while (p + 1u < len && !(s[p] == '*' && s[p + 1u] == '/')) p++;
                p = (p + 1u < len) ? (p + 2u) : len;
                continue;
            }
            break;
        }
    }

    GPUCC_NOINLINE bool asm_parse_reg(device const char* s, uint32_t len, thread uint32_t& p, thread uint8_t& reg, thread uint8_t& sz) const {
        while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
        if (p >= len || s[p] != '%') return false;
        p++;
        uint32_t rs = p;
        while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
        uint32_t rl = p - rs;
        device const char* r = s + rs;
        if (rl == 3u && r[0] == 'r') {
            if (r[1]=='a'&&r[2]=='x') { reg=0; sz=8; return true; }
            if (r[1]=='c'&&r[2]=='x') { reg=1; sz=8; return true; }
            if (r[1]=='d'&&r[2]=='x') { reg=2; sz=8; return true; }
            if (r[1]=='b'&&r[2]=='x') { reg=3; sz=8; return true; }
            if (r[1]=='s'&&r[2]=='p') { reg=4; sz=8; return true; }
            if (r[1]=='b'&&r[2]=='p') { reg=5; sz=8; return true; }
            if (r[1]=='s'&&r[2]=='i') { reg=6; sz=8; return true; }
            if (r[1]=='d'&&r[2]=='i') { reg=7; sz=8; return true; }
            if (r[1]=='1'&&r[2]>='0'&&r[2]<='5') { reg=uint8_t(10+(r[2]-'0')); sz=8; return true; }
        }
        if (rl == 2u && r[0] == 'r' && r[1] >= '8' && r[1] <= '9') { reg=uint8_t(r[1]-'0'); sz=8; return true; }
        if (rl == 3u && r[0] == 'e') {
            if (r[1]=='a'&&r[2]=='x') { reg=0; sz=4; return true; }
            if (r[1]=='c'&&r[2]=='x') { reg=1; sz=4; return true; }
            if (r[1]=='d'&&r[2]=='x') { reg=2; sz=4; return true; }
            if (r[1]=='b'&&r[2]=='x') { reg=3; sz=4; return true; }
            if (r[1]=='s'&&r[2]=='p') { reg=4; sz=4; return true; }
            if (r[1]=='b'&&r[2]=='p') { reg=5; sz=4; return true; }
            if (r[1]=='s'&&r[2]=='i') { reg=6; sz=4; return true; }
            if (r[1]=='d'&&r[2]=='i') { reg=7; sz=4; return true; }
        }
        if (rl == 3u && r[0] == 'r' && r[1] >= '8' && r[1] <= '9') {
            if (r[2] == 'd') { reg=uint8_t(r[1]-'0'); sz=4; return true; }
            if (r[2] == 'w') { reg=uint8_t(r[1]-'0'); sz=2; return true; }
            if (r[2] == 'b') { reg=uint8_t(r[1]-'0'); sz=1; return true; }
        }
        if (rl == 4u && r[0] == 'r' && r[1] == '1' && r[2] >= '0' && r[2] <= '5') {
            if (r[3] == 'd') { reg=uint8_t(10+(r[2]-'0')); sz=4; return true; }
            if (r[3] == 'w') { reg=uint8_t(10+(r[2]-'0')); sz=2; return true; }
            if (r[3] == 'b') { reg=uint8_t(10+(r[2]-'0')); sz=1; return true; }
        }
        if (rl == 2u) {
            if (r[0]=='a' && r[1]=='l') { reg=0; sz=1; return true; }
            if (r[0]=='a' && r[1]=='x') { reg=0; sz=2; return true; }
            if (r[0]=='c' && r[1]=='l') { reg=1; sz=1; return true; }
            if (r[0]=='c' && r[1]=='x') { reg=1; sz=2; return true; }
            if (r[0]=='d' && r[1]=='l') { reg=2; sz=1; return true; }
            if (r[0]=='d' && r[1]=='x') { reg=2; sz=2; return true; }
            if (r[0]=='b' && r[1]=='l') { reg=3; sz=1; return true; }
            if (r[0]=='b' && r[1]=='x') { reg=3; sz=2; return true; }
            if (r[0]=='s' && r[1]=='i') { reg=6; sz=2; return true; }
            if (r[0]=='d' && r[1]=='i') { reg=7; sz=2; return true; }
        }
        if (rl == 3u) {
            if (r[0]=='s' && r[1]=='i' && r[2]=='l') { reg=6; sz=1; return true; }
            if (r[0]=='d' && r[1]=='i' && r[2]=='l') { reg=7; sz=1; return true; }
        }
        return false;
    }

    GPUCC_NOINLINE bool asm_parse_mem_ind(device const char* s, uint32_t len, thread uint32_t& p, thread uint8_t& base) const {
        while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
        if (p >= len || s[p] != '(') return false;
        p++;
        uint8_t sz = 0u;
        if (!asm_parse_reg(s, len, p, base, sz) || sz != 8u) return false;
        while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
        if (p >= len || s[p] != ')') return false;
        p++;
        return true;
    }

    GPUCC_NOINLINE bool try_encode_simple_asm(device const char* s, uint32_t len, thread uint8_t out[16], thread uint8_t& olen) const {
        olen = 0u;
        uint32_t p = 0u;
        asm_skip_ws_cmt(s, len, p);
        if (p == len) return true;
        bool has_lock = false;
        if (p + 4u < len && asm_streq_cstr(s + p, 4u, "lock") &&
            (s[p + 4u] == ' ' || s[p + 4u] == '\t' || s[p + 4u] == ';' || s[p + 4u] == '\n')) {
            has_lock = true; p += 4u; asm_skip_ws_cmt(s, len, p);
        }
        uint32_t ms = p;
        while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
        uint32_t ml = p - ms;
        device const char* m = s + ms;
        if (ml == 0u) return false;
        if (!has_lock) {
            if (ml == 3u && asm_streq_cstr(m, 3u, "ud2"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0x0Bu; olen=2u; return true; }
            if (ml == 3u && asm_streq_cstr(m, 3u, "cli"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0xFAu; olen=1u; return true; }
            if (ml == 3u && asm_streq_cstr(m, 3u, "sti"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0xFBu; olen=1u; return true; }
            if (ml == 3u && asm_streq_cstr(m, 3u, "nop"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x90u; olen=1u; return true; }
            if (ml == 3u && asm_streq_cstr(m, 3u, "cld"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0xFCu; olen=1u; return true; }
            if (ml == 3u && asm_streq_cstr(m, 3u, "std"))    { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0xFDu; olen=1u; return true; }
            if (ml == 5u && asm_streq_cstr(m, 5u, "pause"))  { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0xF3u; out[1]=0x90u; olen=2u; return true; }
            if (ml == 5u && asm_streq_cstr(m, 5u, "cpuid"))  { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0xA2u; olen=2u; return true; }
            if (ml == 5u && asm_streq_cstr(m, 5u, "rdtsc"))  { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0x31u; olen=2u; return true; }
            if (ml == 6u && asm_streq_cstr(m, 6u, "lfence")) { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0xAEu; out[2]=0xE8u; olen=3u; return true; }
            if (ml == 6u && asm_streq_cstr(m, 6u, "mfence")) { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0xAEu; out[2]=0xF0u; olen=3u; return true; }
            if (ml == 6u && asm_streq_cstr(m, 6u, "sfence")) { asm_skip_ws_cmt(s,len,p); if (p!=len) return false; out[0]=0x0Fu; out[1]=0xAEu; out[2]=0xF8u; olen=3u; return true; }
        }
        uint8_t rs = 0u, sz = 0u, base = 0u;
        if (!asm_parse_reg(s, len, p, rs, sz)) return false;
        while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
        if (p >= len || s[p] != ',') return false;
        p++;
        if (!asm_parse_mem_ind(s, len, p, base)) return false;
        asm_skip_ws_cmt(s, len, p);
        if (p != len) return false;
        uint8_t want = (m[ml - 1u] == 'q') ? 8u : 4u;
        if (sz != want) return false;
        if (has_lock) out[olen++] = 0xF0u;
        uint8_t rex = uint8_t(0x40u | (want == 8u ? 8u : 0u) | ((rs >> 3) ? 4u : 0u) | ((base >> 3) ? 1u : 0u));
        if (rex != 0x40u) out[olen++] = rex;
        if (ml == 8u && (asm_streq_cstr(m, 8u, "cmpxchgl") || asm_streq_cstr(m, 8u, "cmpxchgq"))) {
            out[olen++] = 0x0Fu; out[olen++] = 0xB1u;
        } else if (ml == 5u && (asm_streq_cstr(m, 5u, "xaddl") || asm_streq_cstr(m, 5u, "xaddq"))) {
            out[olen++] = 0x0Fu; out[olen++] = 0xC1u;
        } else if (ml == 5u && (asm_streq_cstr(m, 5u, "xchgl") || asm_streq_cstr(m, 5u, "xchgq"))) {
            out[olen++] = 0x87u;
        } else if (ml == 4u && (asm_streq_cstr(m, 4u, "addl") || asm_streq_cstr(m, 4u, "addq"))) {
            out[olen++] = 0x01u;
        } else if (ml == 4u && (asm_streq_cstr(m, 4u, "subl") || asm_streq_cstr(m, 4u, "subq"))) {
            out[olen++] = 0x29u;
        } else if (ml == 4u && (asm_streq_cstr(m, 4u, "andl") || asm_streq_cstr(m, 4u, "andq"))) {
            out[olen++] = 0x21u;
        } else if (ml == 3u && (asm_streq_cstr(m, 3u, "orl") || asm_streq_cstr(m, 3u, "orq"))) {
            out[olen++] = 0x09u;
        } else if (ml == 4u && (asm_streq_cstr(m, 4u, "xorl") || asm_streq_cstr(m, 4u, "xorq"))) {
            out[olen++] = 0x31u;
        } else {
            return false;
        }
        uint8_t b3 = base & 7u;
        if (b3 == 5u) { out[olen++] = uint8_t((1u << 6) | ((rs & 7u) << 3) | 5u); out[olen++] = 0u; }
        else if (b3 == 4u) { out[olen++] = uint8_t(((rs & 7u) << 3) | 4u); out[olen++] = 0x24u; }
        else { out[olen++] = uint8_t(((rs & 7u) << 3) | b3); }
        return true;
    }

    GPUCC_NOINLINE void asm_parse_operand_list(bool is_out) {
        device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
        while (cur.pos < cur.end && cur.kind() != TK_COLON) {
            if (as.n_ops >= (int32_t)FC_MAX_ASM_OPS) {
                while (cur.pos < cur.end && cur.kind() != TK_COLON) cur.pos++;
                break;
            }
            device AsmOp& op = as.ops[as.n_ops];
            op = AsmOp{};
            op.fixed_reg = -1;
            op.tied_to = -1;
            op.is_output = is_out ? 1u : 0u;
            op.size_bytes = 8u;
            if (cur.match(TK_LBRACK)) {
                if (cur.kind() == TK_IDENT) {
                    op.name_hash = cur.tok_val();
                    op.name_off = tag_cur_off(cur.tok_off());
                    op.name_len = cur.tok_len();
                    cur.pos++;
                }
                cur.match(TK_RBRACK);
            }
            uint32_t clen = decode_asm_strs(cur.pos, cur.end, as.inst, 63u);
            uint32_t ci = 0u;
            while (ci < clen && as.inst[ci] != ',') {
                char ch = as.inst[ci++];
                if (ch == '=') { op.is_output = 1u; }
                else if (ch == '+') { op.is_output = 1u; op.is_rw = 1u; }
                else if (ch == '&') { op.is_early = 1u; }
                else if (ch == '@' && ci + 2u <= clen && as.inst[ci] == 'c' && as.inst[ci + 1u] == 'c') {
                    ci += 2u;
                    op.kind = 5u;
                    op.cc_code = parse_asm_cc_str(as.inst + ci, clen - ci);
                    break;
                }
                else if (ch == 'a') { op.fixed_reg = RAX; op.allow_reg = 1u; }
                else if (ch == 'b') { op.fixed_reg = RBX; op.allow_reg = 1u; }
                else if (ch == 'c') { op.fixed_reg = RCX; op.allow_reg = 1u; }
                else if (ch == 'd') { op.fixed_reg = RDX; op.allow_reg = 1u; }
                else if (ch == 'S') { op.fixed_reg = RSI; op.allow_reg = 1u; }
                else if (ch == 'D') { op.fixed_reg = RDI; op.allow_reg = 1u; }
                else if (ch == 'A') { op.fixed_reg = RAX; op.allow_reg = 1u; as.clobber_mask |= (1u << RDX); }
                else if (ch == 'q' || ch == 'Q') { op.allow_reg = 1u; op.want_qreg = 1u; }
                else if (ch == 'r' || ch == 'R' || ch == 'l' || ch == 'U') { op.allow_reg = 1u; }
                else if (ch == 'g') { op.allow_reg = 1u; op.allow_mem = 1u; op.allow_imm = 1u; }
                else if (ch == 'm' || ch == 'o' || ch == 'V') { op.allow_mem = 1u; }
                else if (ch == 'p') { op.allow_imm = 1u; op.allow_reg = 1u; }
                else if (ch == 'i' || ch == 'n' || ch == 'N' || ch == 'I' || ch == 'J' ||
                         ch == 'K' || ch == 'L' || ch == 'M' || ch == 'e' || ch == 'Z' || ch == 's') {
                    op.allow_imm = 1u;
                } else if (ch >= '0' && ch <= '9') {
                    int tidx = ch - '0';
                    while (ci < clen && as.inst[ci] >= '0' && as.inst[ci] <= '9') tidx = tidx * 10 + (as.inst[ci++] - '0');
                    if (tidx < as.n_outputs) op.tied_to = (int8_t)tidx;
                } else if (ch == '[') {
                    uint32_t ns = ci;
                    while (ci < clen && as.inst[ci] != ']') ci++;
                    uint32_t nl = ci - ns;
                    if (ci < clen) ci++;
                    uint64_t nh = fnv1a_hash(as.inst + ns, nl);
                    for (int k = 0; k < as.n_outputs; k++) {
                        if (as.ops[k].name_len == nl && as.ops[k].name_hash == nh &&
                            dev_streq(tu_str_ptr(*env, cur.src, as.ops[k].name_off), as.ops[k].name_len, as.inst + ns, nl)) {
                            op.tied_to = (int8_t)k; break;
                        }
                    }
                }
            }
            if (cur.kind() == TK_LPAREN) {
                op.expr_s = cur.pos + 1u;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                op.expr_e = (cur.pos > op.expr_s) ? (cur.pos - 1u) : op.expr_s;
            }
            as.n_ops++;
            if (is_out) as.n_outputs++;
            if (!cur.match(TK_COMMA)) break;
        }
    }

    GPUCC_NOINLINE void asm_parse_clobbers() {
        device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
        while (cur.pos < cur.end && cur.kind() != TK_COLON) {
            uint32_t cll = decode_asm_strs(cur.pos, cur.end, as.inst, 31u);
            device const char* r = (cll > 0u && as.inst[0] == '%') ? (as.inst + 1u) : as.inst;
            uint32_t rl = (cll > 0u && as.inst[0] == '%') ? (cll - 1u) : cll;
            if (asm_streq_cstr(r, rl, "rax") || asm_streq_cstr(r, rl, "eax") || asm_streq_cstr(r, rl, "ax") || asm_streq_cstr(r, rl, "al")) as.clobber_mask |= (1u << RAX);
            else if (asm_streq_cstr(r, rl, "rcx") || asm_streq_cstr(r, rl, "ecx") || asm_streq_cstr(r, rl, "cx") || asm_streq_cstr(r, rl, "cl")) as.clobber_mask |= (1u << RCX);
            else if (asm_streq_cstr(r, rl, "rdx") || asm_streq_cstr(r, rl, "edx") || asm_streq_cstr(r, rl, "dx") || asm_streq_cstr(r, rl, "dl")) as.clobber_mask |= (1u << RDX);
            else if (asm_streq_cstr(r, rl, "rbx") || asm_streq_cstr(r, rl, "ebx") || asm_streq_cstr(r, rl, "bx") || asm_streq_cstr(r, rl, "bl")) as.clobber_mask |= (1u << RBX);
            else if (asm_streq_cstr(r, rl, "rsi") || asm_streq_cstr(r, rl, "esi") || asm_streq_cstr(r, rl, "si")) as.clobber_mask |= (1u << RSI);
            else if (asm_streq_cstr(r, rl, "rdi") || asm_streq_cstr(r, rl, "edi") || asm_streq_cstr(r, rl, "di")) as.clobber_mask |= (1u << RDI);
            else if (asm_streq_cstr(r, rl, "r8") || asm_streq_cstr(r, rl, "r8d")) as.clobber_mask |= (1u << R8);
            else if (asm_streq_cstr(r, rl, "r9") || asm_streq_cstr(r, rl, "r9d")) as.clobber_mask |= (1u << R9);
            else if (asm_streq_cstr(r, rl, "r10") || asm_streq_cstr(r, rl, "r10d")) as.clobber_mask |= (1u << R10);
            else if (asm_streq_cstr(r, rl, "r11") || asm_streq_cstr(r, rl, "r11d")) as.clobber_mask |= (1u << R11);
            else if (asm_streq_cstr(r, rl, "r12") || asm_streq_cstr(r, rl, "r12d")) as.clobber_mask |= (1u << R12);
            else if (asm_streq_cstr(r, rl, "r13") || asm_streq_cstr(r, rl, "r13d")) as.clobber_mask |= (1u << R13);
            else if (asm_streq_cstr(r, rl, "r14") || asm_streq_cstr(r, rl, "r14d")) as.clobber_mask |= (1u << R14);
            else if (asm_streq_cstr(r, rl, "r15") || asm_streq_cstr(r, rl, "r15d")) as.clobber_mask |= (1u << R15);
            if (!cur.match(TK_COMMA)) break;
        }
    }

    GPUCC_NOINLINE void asm_classify_and_alloc() {
        device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
        // Pass 3a: local explicit register vars (`known_kind == 3`), global `SEC_REGVAR`, and fixed regs
        for (int i = 0; i < as.n_ops; i++) {
            device AsmOp& op = as.ops[i];
            if (op.kind == 5u || op.kind == 6u) continue;
            uint32_t es = op.expr_s, ee = op.expr_e;
            while (es + 1u < ee && cur.kinds[es] == TK_LPAREN && cur.kinds[ee - 1u] == TK_RPAREN) {
                int pd = 0; bool wraps = true;
                for (uint32_t k = es; k + 1u < ee; k++) {
                    if (cur.kinds[k] == TK_LPAREN) pd++;
                    else if (cur.kinds[k] == TK_RPAREN) { pd--; if (pd == 0) { wraps = false; break; } }
                }
                if (!wraps) break;
                es++; ee--;
            }
            if (es + 1u == ee && cur.kinds[es] == TK_IDENT) {
                uint32_t ep = es;
                int32_t li = find_local(cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                if (li >= 0 && sc->locals[li].kind == 0u && sc->locals[li].known_kind == 3u &&
                    op.fixed_reg < 0 && op.tied_to < 0 && op.allow_reg) {
                    op.fixed_reg = (int8_t)sc->locals[li].known_sym_id;
                } else if (li < 0) {
                    int32_t sid = find_global_sym_cached(cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                    if (sid >= 0 && env->syms[sid].section == SEC_REGVAR) {
                        uint8_t rr = RSP;
                        if (env->syms[sid].asm_name_len > 0u) {
                            device const char* rn = tu_str_ptr(*env, cur.src, env->syms[sid].asm_name_off);
                            uint32_t rl = env->syms[sid].asm_name_len;
                            if (rl > 0u && rn[0] == '%') { rn++; rl--; }
                            if (asm_streq_cstr(rn, rl, "rbp") || asm_streq_cstr(rn, rl, "ebp")) rr = RBP;
                            else if (asm_streq_cstr(rn, rl, "rbx") || asm_streq_cstr(rn, rl, "ebx")) rr = RBX;
                        }
                        op.kind = 0u; op.fixed_reg = (int8_t)rr; op.reg = rr;
                        op.size_bytes = 8u; op.is_reg_var = 1u;
                        as.used_regs |= (1u << rr);
                        continue;
                    }
                }
            }
            if (op.fixed_reg >= 0 && op.tied_to < 0) {
                op.kind = 0u; op.reg = (uint8_t)op.fixed_reg; as.used_regs |= (1u << op.reg);
            }
        }
        for (int i = 0; i < as.n_ops; i++) {
            device AsmOp& op = as.ops[i];
            if (op.kind == 5u || op.kind == 6u || op.fixed_reg >= 0 || op.tied_to >= 0) continue;
            if (!op.is_output && op.allow_imm) {
                int64_t iv = 0;
                if (is_range_pure_const(op.expr_s, op.expr_e, iv)) { op.kind = 3u; op.imm_val = iv; continue; }
                uint32_t gsid = 0u; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, false, gsid, gadd)) {
                    op.kind = 4u; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                uint32_t ss = op.expr_s, se = op.expr_e;
                while (ss + 1u < se && cur.kinds[ss] == TK_LPAREN && cur.kinds[se - 1u] == TK_RPAREN) { ss++; se--; }
                if (ss < se && cur.kinds[ss] == TK_STR) {
                    bool all_str = true;
                    for (uint32_t sp = ss; sp < se; sp++) if (cur.kinds[sp] != TK_STR) { all_str = false; break; }
                    if (all_str) {
                        TokCursor sc_str = make_cursor(cur.ts, ss, se, cur.dscr);
                        uint32_t slen = 0u;
                        op.kind = 7u; op.imm_val = (int64_t)emit_string_to_rodata(sc_str, *env, slen);
                        continue;
                    }
                }
                if (!op.allow_reg && !op.allow_mem) {
                    TokCursor ec = make_cursor(cur.ts, op.expr_s, op.expr_e, cur.dscr);
                    LocalTypedefTable lt = get_ltabs();
                    int64_t cv = eval_const_expr_lt(ec, *env, &lt);
                    if (ec.pos == op.expr_e) { op.kind = 3u; op.imm_val = cv; continue; }
                }
            }
            if (op.allow_mem && !op.allow_reg) {
                uint32_t gsid = 0u; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, true, gsid, gadd)) {
                    op.kind = 2u; op.sym_id = gsid; op.imm_val = gadd;
                    op.expr_tid = env->syms[gsid].type_id;
                    op.addr_space = ty_get_as(env->types[op.expr_tid]);
                    uint32_t sz = env->types[op.expr_tid].size;
                    op.size_bytes = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
                    continue;
                }
                op.kind = 1u;
            } else {
                op.kind = 0u;
            }
        }
        const uint8_t Q_POOL[14] = {RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};
        const uint8_t R_POOL[14] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, RBX, R12, R13, R14, R15};
        for (int i = 0; i < as.n_ops; i++) {
            device AsmOp& op = as.ops[i];
            if (op.tied_to >= 0 || op.fixed_reg >= 0) continue;
            if (op.kind != 0u && op.kind != 1u) continue;
            uint32_t avoid = as.used_regs | as.clobber_mask;
            int chosen = -1;
            for (int k = 0; k < 14; k++) {
                uint8_t r = op.want_qreg ? Q_POOL[k] : R_POOL[k];
                if (!(avoid & (1u << r))) { chosen = (int)r; break; }
            }
            if (chosen < 0) {
                for (int k = 0; k < 14; k++) {
                    uint8_t r = op.want_qreg ? Q_POOL[k] : R_POOL[k];
                    if (!(as.used_regs & (1u << r))) { chosen = (int)r; break; }
                }
            }
            op.reg = (chosen < 0) ? RAX : (uint8_t)chosen;
            as.used_regs |= (1u << op.reg);
        }
        for (int i = 0; i < as.n_ops; i++) {
            if (as.ops[i].tied_to >= 0) {
                int t = as.ops[i].tied_to;
                as.ops[i].kind = as.ops[t].kind;
                as.ops[i].reg = as.ops[t].reg;
                as.ops[i].sym_id = as.ops[t].sym_id;
                as.ops[i].imm_val = as.ops[t].imm_val;
            }
        }
    }

    static inline void asm_put_cstr(device char* dst, thread uint32_t& ipos, uint32_t icap, constant const char* s) {
        while (*s && ipos < icap) dst[ipos++] = *s++;
    }
    static inline void asm_put_dev(device char* dst, thread uint32_t& ipos, uint32_t icap, device const char* s, uint32_t l) {
        for (uint32_t k = 0u; k < l && ipos < icap; k++) dst[ipos++] = s[k];
    }
    static inline void asm_put_i64(device char* dst, thread uint32_t& ipos, uint32_t icap, int64_t v) {
        uint64_t u = 0ull;
        if (v < 0) { if (ipos < icap) dst[ipos++] = '-'; u = uint64_t(-(v + 1)) + 1ull; } else u = uint64_t(v);
        char tmp[24]; int k = 0;
        do { tmp[k++] = char('0' + char(u % 10ull)); u /= 10ull; } while (u);
        while (k-- > 0 && ipos < icap) dst[ipos++] = tmp[k];
    }
    GPUCC_NOINLINE void asm_put_reg(device char* dst, thread uint32_t& ipos, uint32_t icap, uint8_t r, char mod, uint8_t sz, bool no_pct) const {
        constant const char* R64[16] = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
        constant const char* R32[16] = {"eax","ecx","edx","ebx","esp","ebp","esi","edi","r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"};
        constant const char* R16[16] = {"ax","cx","dx","bx","sp","bp","si","di","r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"};
        constant const char* R8L[16] = {"al","cl","dl","bl","spl","bpl","sil","dil","r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"};
        constant const char* R8H[4]  = {"ah","ch","dh","bh"};
        if (!no_pct && ipos < icap) dst[ipos++] = '%';
        if (mod == 'h' && r < 4u) asm_put_cstr(dst, ipos, icap, R8H[r]);
        else if (mod == 'b' || (mod == 0 && sz == 1u)) asm_put_cstr(dst, ipos, icap, R8L[r & 15u]);
        else if (mod == 'w' || (mod == 0 && sz == 2u)) asm_put_cstr(dst, ipos, icap, R16[r & 15u]);
        else if (mod == 'k' || (mod == 0 && sz == 4u)) asm_put_cstr(dst, ipos, icap, R32[r & 15u]);
        else asm_put_cstr(dst, ipos, icap, R64[r & 15u]);
    }

    GPUCC_NOINLINE uint32_t asm_instantiate_template(uint32_t tpl_len) {
        device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
        uint32_t ipos = 0u;
        const uint32_t icap = 8190u;
        uint32_t uniq_id = func_sym_id * 1024u + (asm_seq++);
        uint32_t ti = 0u;
        bool in_dialect = false;
        while (ti < tpl_len) {
            char c = as.tpl[ti++];
            if (c == '{') {
                bool has_bar = false;
                for (uint32_t k = ti; k < tpl_len && as.tpl[k] != '}' && as.tpl[k] != '\n'; k++) {
                    if (as.tpl[k] == '|') { has_bar = true; break; }
                }
                if (has_bar) { in_dialect = true; continue; }
                if (ipos < icap) as.inst[ipos++] = c;
                continue;
            }
            if (c == '|' && in_dialect) {
                while (ti < tpl_len && as.tpl[ti] != '}') ti++;
                if (ti < tpl_len) ti++;
                in_dialect = false; continue;
            }
            if (c == '}' && in_dialect) { in_dialect = false; continue; }
            if (c != '%') { if (ipos < icap) as.inst[ipos++] = c; continue; }
            if (ti >= tpl_len) { if (ipos < icap) as.inst[ipos++] = '%'; break; }
            char nc = as.tpl[ti];
            if (nc == '%') { if (ipos < icap) as.inst[ipos++] = '%'; ti++; continue; }
            if (nc == '=') { asm_put_i64(as.inst, ipos, icap, (int64_t)uniq_id); ti++; continue; }
            if (nc == '{' || nc == '}' || nc == '|') { if (ipos < icap) as.inst[ipos++] = nc; ti++; continue; }
            char mod = 0;
            if (nc=='b'||nc=='h'||nc=='w'||nc=='k'||nc=='q'||nc=='c'||nc=='n'||nc=='P'||nc=='a'||nc=='l'||nc=='z'||nc=='V'||nc=='p') {
                mod = nc; ti++;
            }
            int op_idx = -1;
            if (ti < tpl_len && as.tpl[ti] == '[') {
                ti++; uint32_t ns = ti;
                while (ti < tpl_len && as.tpl[ti] != ']') ti++;
                uint32_t nl = ti - ns;
                if (ti < tpl_len) ti++;
                uint64_t nh = fnv1a_hash(as.tpl + ns, nl);
                for (int k = 0; k < as.n_ops; k++) {
                    if (as.ops[k].name_len == nl && as.ops[k].name_hash == nh &&
                        dev_streq(tu_str_ptr(*env, cur.src, as.ops[k].name_off), as.ops[k].name_len, as.tpl + ns, nl)) {
                        op_idx = k; break;
                    }
                }
            } else if (ti < tpl_len && as.tpl[ti] >= '0' && as.tpl[ti] <= '9') {
                int idx = as.tpl[ti++] - '0';
                if (ti < tpl_len && as.tpl[ti] >= '0' && as.tpl[ti] <= '9' && (idx * 10 + (as.tpl[ti] - '0')) < as.n_ops) {
                    idx = idx * 10 + (as.tpl[ti++] - '0');
                }
                if (idx < as.n_ops) op_idx = idx;
            }
            if (op_idx < 0) {
                if (ipos < icap) as.inst[ipos++] = '%';
                if (mod && ipos < icap) as.inst[ipos++] = mod;
                continue;
            }
            device const AsmOp& op = as.ops[op_idx];
            if (mod == 'z') {
                if (ipos < icap) as.inst[ipos++] = (op.size_bytes==1u)?'b':((op.size_bytes==2u)?'w':((op.size_bytes==4u)?'l':'q'));
                continue;
            }
            if (op.kind == 6u || mod == 'l') {
                asm_put_cstr(as.inst, ipos, icap, ".Lclbl_");
                asm_put_i64(as.inst, ipos, icap, (int64_t)func_sym_id);
                if (cur_inline_id > 0u) { asm_put_cstr(as.inst, ipos, icap, "_i"); asm_put_i64(as.inst, ipos, icap, (int64_t)cur_inline_id); }
                if (ipos < icap) as.inst[ipos++] = '_';
                asm_put_dev(as.inst, ipos, icap, tu_str_ptr(*env, cur.src, op.lbl_off), op.lbl_len);
            } else if (op.kind == 0u) {
                asm_put_reg(as.inst, ipos, icap, op.reg, (mod == 'V') ? 'q' : mod, op.size_bytes, mod == 'V');
            } else if (op.kind == 1u) {
                if (mod == 'a' || mod == 'P' || mod == 'c') asm_put_reg(as.inst, ipos, icap, op.reg, 'q', 8u, false);
                else {
                    if (op.addr_space == 1u) asm_put_cstr(as.inst, ipos, icap, "%gs:");
                    else if (op.addr_space == 2u) asm_put_cstr(as.inst, ipos, icap, "%fs:");
                    if (ipos < icap) as.inst[ipos++] = '(';
                    asm_put_reg(as.inst, ipos, icap, op.reg, 'q', 8u, false);
                    if (ipos < icap) as.inst[ipos++] = ')';
                }
            } else if (op.kind == 2u || op.kind == 4u) {
                if (op.kind == 2u && mod != 'c' && mod != 'P' && mod != 'a') {
                    if (op.addr_space == 1u) asm_put_cstr(as.inst, ipos, icap, "%gs:");
                    else if (op.addr_space == 2u) asm_put_cstr(as.inst, ipos, icap, "%fs:");
                } else if (op.kind == 4u && mod != 'c' && mod != 'P' && mod != 'a') {
                    if (ipos < icap) as.inst[ipos++] = '$';
                }
                SymRec sr = env->syms[op.sym_id];
                if (sr.asm_name_len > 0u) asm_put_dev(as.inst, ipos, icap, tu_str_ptr(*env, cur.src, sr.asm_name_off), sr.asm_name_len);
                else asm_put_dev(as.inst, ipos, icap, tu_str_ptr(*env, cur.src, sr.name_off), sr.name_len);
                if (op.imm_val > 0) { if (ipos < icap) as.inst[ipos++] = '+'; asm_put_i64(as.inst, ipos, icap, op.imm_val); }
                else if (op.imm_val < 0) { asm_put_i64(as.inst, ipos, icap, op.imm_val); }
                if (op.kind == 2u && mod != 'c' && mod != 'P' && mod != 'a') asm_put_cstr(as.inst, ipos, icap, "(%rip)");
            } else if (op.kind == 3u) {
                int64_t v = (mod == 'n') ? -op.imm_val : op.imm_val;
                if (mod != 'c' && mod != 'n' && mod != 'P' && mod != 'a' && ipos < icap) as.inst[ipos++] = '$';
                asm_put_i64(as.inst, ipos, icap, v);
            } else if (op.kind == 7u) {
                if (mod != 'c' && mod != 'P' && mod != 'a' && ipos < icap) as.inst[ipos++] = '$';
                asm_put_cstr(as.inst, ipos, icap, "__gpucc_rodata");
                if (op.imm_val > 0) { if (ipos < icap) as.inst[ipos++] = '+'; asm_put_i64(as.inst, ipos, icap, op.imm_val); }
            }
        }
        if (ipos < icap) as.inst[ipos++] = '\n';
        return ipos;
    }

    GPUCC_NOINLINE void asm_emit_phase3() {
        device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
        if (as.is_goto == 2u) {
            // Pure GPU IR tied-copy empty-template asm (`asm("" : "=r"(y) : "0"(x))`, ZERO GAS!)
            for (int i = 0; i < as.n_ops; i++) {
                device const AsmOp& op = as.ops[i];
                if (op.is_output && op.kind == 0u && op.val_slot != 0 && op.addr_slot != 0) {
                    a.mov_rm64(RCX, RBP, op.addr_slot);
                    a.mov_rm64(RAX, RBP, op.val_slot);
                    emit_store(op.expr_tid, RCX, 0, op.addr_space);
                }
            }
            a.asm_barrier();
            cur.end = as.saved_end;
            cur.pos = as.after_semi;
            if (asm_depth > 0u) asm_depth--;
            return;
        }
        atomicOr(&env->has_real_asm, 1u);
        const uint8_t CALLEE_R[5] = {RBX, R12, R13, R14, R15};
        uint32_t touch_mask = as.used_regs | as.clobber_mask;
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                as.csave_slot[r] = alloc_stack(8u, 8u);
                a.mov_mr64(RBP, as.csave_slot[r], CALLEE_R[r]);
            }
        }
        for (int i = 0; i < as.n_ops; i++) {
            device const AsmOp& op = as.ops[i];
            if (op.is_reg_var) continue;
            if (op.kind == 0u && (!op.is_output || op.is_rw)) a.mov_rm64(op.reg, RBP, op.val_slot);
            else if (op.kind == 1u) a.mov_rm64(op.reg, RBP, op.val_slot);
        }
        uint32_t tp_s = as.tpl_tok_s;
        uint32_t tpl_len = decode_asm_strs(tp_s, as.tpl_tok_e, as.tpl, 4095u);
        for (int i = 0; i < as.n_ops; i++) {
            if ((as.ops[i].kind == 2u || as.ops[i].kind == 4u) && as.ops[i].sym_id < env->num_syms) {
                env->syms[as.ops[i].sym_id].is_referenced |= 2u;
            }
        }
        uint32_t ipos = asm_instantiate_template(tpl_len);
        uint8_t raw_b[16]; uint8_t raw_len = 0u;
        if (!as.is_goto && try_encode_simple_asm(as.inst, ipos, raw_b, raw_len)) {
            if (raw_len > 0u) a.raw_bytes(raw_b, raw_len);
        } else {
            has_inline_asm = true;
            uint32_t aoff = tu_alloc_asm_text(*env, ipos + 1u);
            if (aoff != UINT32_MAX) {
                for (uint32_t k = 0u; k < ipos; k++) env->asm_text[aoff + k] = as.inst[k];
                env->asm_text[aoff + ipos] = '\0';
                a.inline_asm(aoff, ipos);
            }
        }
        for (int i = 0; i < as.n_ops; i++) {
            device const AsmOp& op = as.ops[i];
            if (op.is_output && op.kind == 5u) { a.setcc(op.cc_code, R11); a.mov_mr64(RBP, op.val_slot, R11); }
        }
        for (int i = 0; i < as.n_ops; i++) {
            device const AsmOp& op = as.ops[i];
            if (op.is_output && op.kind == 0u && !op.is_reg_var) a.mov_mr64(RBP, op.val_slot, op.reg);
        }
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) a.mov_rm64(CALLEE_R[r], RBP, as.csave_slot[r]);
        }
        for (int i = 0; i < as.n_ops; i++) {
            device const AsmOp& op = as.ops[i];
            if (op.is_output && (op.kind == 0u || op.kind == 5u) && !op.is_reg_var) {
                a.mov_rm64(RCX, RBP, op.addr_slot);
                a.mov_rm64(RAX, RBP, op.val_slot);
                emit_store(op.expr_tid, RCX, 0, op.addr_space);
            }
        }
        a.asm_barrier();
        cur.end = as.saved_end;
        cur.pos = as.after_semi;
        if (asm_depth > 0u) asm_depth--;
    }

    GPUCC_NOINLINE void vm_step_asm(FuncVmFrame fr) {
        if (IsArm64Darwin) return;
        if (fr.phase == 0u) {
            if (asm_depth < 2u) asm_depth++;
            device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
            cur.pos++;
            bool is_goto = false;
            while (cur.pos < cur.end) {
                uint8_t qk = cur.kind();
                if (qk == TK_VOLATILE || qk == TK_CONST || qk == TK_INLINE) { cur.pos++; continue; }
                if (qk == TK_GOTO) { is_goto = true; cur.pos++; continue; }
                break;
            }
            if (cur.kind() != TK_LPAREN) { cur.match(TK_SEMI); if (asm_depth > 0u) asm_depth--; return; }
            uint32_t save_lp = cur.pos;
            uint32_t rp = save_lp + 1u;
            int pd = 1;
            while (rp < cur.end && pd > 0) {
                uint8_t pk = cur.kinds[rp];
                if (pk == TK_LPAREN) pd++;
                else if (pk == TK_RPAREN) { pd--; if (pd == 0) break; }
                rp++;
            }
            uint32_t after_semi = (rp < cur.end) ? (rp + 1u) : cur.end;
            if (after_semi < cur.end && cur.kinds[after_semi] == TK_SEMI) after_semi++;
            as.saved_end = cur.end; as.after_semi = after_semi; as.is_goto = is_goto ? 1u : 0u;
            as.clobber_mask = 0u; as.used_regs = 0u; as.n_ops = 0; as.n_outputs = 0; as.cur_op = 0;
            for (int r = 0; r < 5; r++) as.csave_slot[r] = 0;
            cur.pos = save_lp + 1u; cur.end = rp;
            as.tpl_tok_s = cur.pos;
            uint32_t tlen = decode_asm_strs(cur.pos, cur.end, as.tpl, 4095u);
            as.tpl_tok_e = cur.pos;
            bool all_ws = true;
            for (uint32_t k = 0u; k < tlen; k++) {
                char c = as.tpl[k];
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { all_ws = false; break; }
            }
            if (all_ws && !is_goto) {
                if (cur.match(TK_COLON)) {
                    asm_parse_operand_list(true);
                    if (cur.match(TK_COLON)) asm_parse_operand_list(false);
                    bool any_tied = false;
                    for (int i = 0; i < as.n_ops; i++) {
                        if (!as.ops[i].is_output && as.ops[i].tied_to >= 0) {
                            int t = as.ops[i].tied_to;
                            as.ops[i].kind = 0u; as.ops[t].kind = 0u;
                            any_tied = true;
                        }
                    }
                    if (any_tied) {
                        as.is_goto = 2u;
                        vm_push(FuncVmFrame{VM_ASM, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                        return;
                    }
                }
                a.asm_barrier();
                cur.end = as.saved_end; cur.pos = as.after_semi; if (asm_depth > 0u) asm_depth--; return;
            }
            if (cur.kind() != TK_COLON) {
                if (tlen > 0u) {
                    atomicOr(&env->has_real_asm, 1u);
                    uint8_t raw_b[16]; uint8_t raw_len = 0u;
                    if (!is_goto && try_encode_simple_asm(as.tpl, tlen, raw_b, raw_len)) {
                        if (raw_len > 0u) a.raw_bytes(raw_b, raw_len);
                    } else {
                        has_inline_asm = true;
                        uint32_t aoff = tu_alloc_asm_text(*env, tlen + 2u);
                        if (aoff != UINT32_MAX) {
                            for (uint32_t k = 0u; k < tlen; k++) env->asm_text[aoff + k] = as.tpl[k];
                            env->asm_text[aoff + tlen] = '\n'; env->asm_text[aoff + tlen + 1u] = '\0';
                            a.inline_asm(aoff, tlen + 1u);
                        }
                    }
                }
                cur.end = as.saved_end; cur.pos = as.after_semi; if (asm_depth > 0u) asm_depth--; return;
            }
            if (cur.match(TK_COLON)) {
                asm_parse_operand_list(true);
                if (cur.match(TK_COLON)) {
                    asm_parse_operand_list(false);
                    if (cur.match(TK_COLON)) {
                        asm_parse_clobbers();
                        if (cur.match(TK_COLON)) {
                            while (cur.pos < cur.end && as.n_ops < (int32_t)FC_MAX_ASM_OPS) {
                                if (cur.kind() == TK_IDENT) {
                                    device AsmOp& op = as.ops[as.n_ops++];
                                    op = AsmOp{}; op.kind = 6u;
                                    op.name_hash = cur.tok_val(); op.name_off = tag_cur_off(cur.tok_off()); op.name_len = cur.tok_len();
                                    op.lbl_off = tag_cur_off(cur.tok_off()); op.lbl_len = cur.tok_len();
                                    op.fixed_reg = -1; op.tied_to = -1; cur.pos++;
                                }
                                if (!cur.match(TK_COMMA)) break;
                            }
                        }
                    }
                }
            }
            asm_classify_and_alloc();
            vm_push(FuncVmFrame{VM_ASM, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
            return;
        }
        if (fr.phase == 1u) {
            device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
            while (as.cur_op < as.n_ops) {
                device AsmOp& op = as.ops[as.cur_op];
                if (op.kind != 6u && op.kind != 2u && op.kind != 3u && op.kind != 4u && op.kind != 7u &&
                    !op.is_reg_var && op.expr_s < op.expr_e) {
                    cur.pos = op.expr_s; cur.end = op.expr_e;
                    vm_push(FuncVmFrame{VM_ASM, 2u, 0u, 0u, (uint32_t)as.cur_op, 0u, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{(op.is_output || op.kind == 1u) ? VM_ADDR : VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    return;
                }
                as.cur_op++;
            }
            vm_push(FuncVmFrame{VM_ASM, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
            return;
        }
        if (fr.phase == 2u) {
            device AsmScratch& as = sc->asm_st[(asm_depth > 1u) ? 1u : 0u];
            ExprVal v = val_pop();
            int32_t idx = (int32_t)fr.u0;
            device AsmOp& op = as.ops[idx];
            if (op.is_output) {
                op.expr_tid = v.type_id; op.addr_space = v.addr_space;
                uint32_t sz = env->types[v.type_id].size;
                op.size_bytes = (sz==1u||sz==2u||sz==4u||sz==8u) ? (uint8_t)sz : 8u;
                op.addr_slot = alloc_stack(8u, 8u); a.mov_mr64(RBP, op.addr_slot, RAX);
                op.val_slot = alloc_stack(8u, 8u);
                if (op.kind == 1u) a.mov_mr64(RBP, op.val_slot, RAX);
                else if (op.is_rw && op.kind == 0u) { emit_load(v.type_id, RAX, 0, v.addr_space); a.mov_mr64(RBP, op.val_slot, RAX); }
            } else if (op.kind == 0u) {
                uint32_t dt = ty_decay(*env, v.type_id);
                op.expr_tid = dt;
                uint32_t sz = env->types[dt].size;
                op.size_bytes = (sz==1u||sz==2u||sz==4u||sz==8u) ? (uint8_t)sz : 8u;
                if (op.tied_to >= 0) { a.mov_mr64(RBP, as.ops[op.tied_to].val_slot, RAX); op.val_slot = as.ops[op.tied_to].val_slot; }
                else { op.val_slot = alloc_stack(8u, 8u); a.mov_mr64(RBP, op.val_slot, RAX); }
            } else if (op.kind == 1u) {
                op.expr_tid = v.type_id; op.addr_space = v.addr_space;
                uint32_t sz = env->types[v.type_id].size;
                op.size_bytes = (sz==1u||sz==2u||sz==4u||sz==8u) ? (uint8_t)sz : 8u;
                op.val_slot = alloc_stack(8u, 8u); a.mov_mr64(RBP, op.val_slot, RAX);
            }
            as.cur_op = idx + 1;
            vm_push(FuncVmFrame{VM_ASM, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
            return;
        }
        asm_emit_phase3();
    }

    GPUCC_NOINLINE bool try_begin_inline_call(int32_t dsym, uint8_t post_flag) {
        if (IsArm64Darwin) return false;
        SymRec hs = env->syms[dsym];
        if (hs.type_id >= env->max_types) return false;
        TypeRec hft = env->types[hs.type_id];
        if (hft.kind != TY_FUNC || hft.is_variadic || ty_is_agg(env->types[hft.base])) return false;
        uint32_t nparams = hft.members_count;
        if (nparams > 16u) return false;
        uint32_t save_pos = cur.pos;
        uint32_t lp = cur.pos + 1u;
        uint32_t p = lp + 1u;
        device InlineCallFrame& inf = sc->inline_stack[inline_depth];
        uint32_t nargs = 0u;
        while (p < cur.end && cur.kinds[p] != TK_RPAREN && cur.kinds[p] != TK_EOF) {
            uint32_t as_pos = p;
            int pd = 0, bd = 0;
            while (p < cur.end) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                else if (tk == TK_COMMA && pd == 0 && bd == 0) break;
                p++;
            }
            if (nargs < 16u) { inf.arg_s[nargs] = as_pos; inf.arg_e[nargs] = p; nargs++; }
            if (p < cur.end && cur.kinds[p] == TK_COMMA) p++;
            else break;
        }
        if (p >= cur.end || cur.kinds[p] != TK_RPAREN) { cur.pos = save_pos; return false; }
        uint32_t after_rp = p + 1u;
        bool do_inline = (hs.is_inline_asm == 1u);
        if (!do_inline && hs.is_inline_asm == 4u && inline_depth == 0u) {
            uint32_t pmask = (hs.val != 0) ? (uint32_t)hs.val : 0xFFu;
            for (uint32_t i = 0u; i < nparams && i < nargs; i++) {
                if (i < 8u && !(pmask & (1u << i))) continue;
                int64_t dummy = 0;
                if (inf.arg_s[i] < inf.arg_e[i] && try_eval_const_cond(inf.arg_s[i], inf.arg_e[i], dummy)) {
                    do_inline = true; break;
                }
            }
        }
        if (!do_inline) { cur.pos = save_pos; return false; }
        inf.saved_pos = after_rp;
        inf.saved_end = cur.end;
        inf.saved_ret_tid = ret_tid;
        inf.saved_ret_base = num_rets;
        inf.saved_fn_lbase = fn_local_base;
        inf.saved_inline_id = cur_inline_id;
        inf.saved_sret = sret_rbp_off;
        inf.callee_tid = hs.type_id;
        inf.callee_rtid = hft.base;
        inf.callee_bs = hs.body_start;
        inf.callee_be = hs.body_end;
        inf.nparams = nparams;
        inf.nargs = nargs;
        inf.cur_arg = 0u;
        inf.pstart = hft.members_start;
        for (uint32_t i = 0u; i < nparams; i++) {
            inf.pknown[i] = 0u; inf.pksym[i] = -1; inf.pcval[i] = 0; inf.pslot[i] = 0; inf.ptids[i] = TID_I64;
        }
        inline_depth++;
        vm_push(FuncVmFrame{VM_INLINE_CALL, 0u, 0u, post_flag, inline_depth - 1u, 0u, 0u, 0u, 0, 0, {}});
        return true;
    }

    GPUCC_NOINLINE void vm_step_inline_call(FuncVmFrame fr) {
        if (IsArm64Darwin) return;
        uint32_t slot_idx = fr.u0;
        device InlineCallFrame& inf = sc->inline_stack[slot_idx];
        if (fr.phase == 0u) {
            while (inf.cur_arg < inf.nparams) {
                uint32_t i = inf.cur_arg;
                if (inf.pstart + i >= env->max_params) break;
                FuncParamRec pr = env->params[inf.pstart + i];
                inf.ptids[i] = pr.type_id;
                TypeRec pt = env->types[pr.type_id];
                inf.pslot[i] = alloc_stack(pt.size ? pt.size : 8u, pt.align ? pt.align : 8u);
                if (i < inf.nargs && inf.arg_s[i] < inf.arg_e[i]) {
                    int64_t cv = 0; uint32_t gsid = 0u; int64_t gadd = 0;
                    if (!ty_is_agg(pt) && is_range_pure_const(inf.arg_s[i], inf.arg_e[i], cv)) {
                        a.mov_ri64(RAX, (uint64_t)cv);
                        emit_store(pr.type_id, RBP, inf.pslot[i]);
                        inf.pknown[i] = 1u; inf.pcval[i] = cv;
                        inf.cur_arg++; continue;
                    }
                    if (!ty_is_agg(pt) && try_extract_global_sym_expr(inf.arg_s[i], inf.arg_e[i], false, gsid, gadd)) {
                        emit_sym_addr(RAX, gsid);
                        if (gadd != 0) a.add_ri64(RAX, (int32_t)gadd);
                        emit_store(pr.type_id, RBP, inf.pslot[i]);
                        inf.pknown[i] = 2u; inf.pksym[i] = (int32_t)gsid; inf.pcval[i] = gadd;
                        inf.cur_arg++; continue;
                    }
                    cur.pos = inf.arg_s[i]; cur.end = inf.arg_e[i];
                    vm_push(FuncVmFrame{VM_INLINE_CALL, 1u, 0u, fr.flag, slot_idx, i, 0u, 0u, 0, 0, {}});
                    vm_push(FuncVmFrame{VM_ASSIGN, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                    return;
                }
                inf.cur_arg++;
            }
            push_scope();
            for (uint32_t i = 0u; i < inf.nparams && (inf.pstart + i) < env->max_params; i++) {
                FuncParamRec pr = env->params[inf.pstart + i];
                if (pr.name_len > 0u) {
                    add_local(pr.name_hash, pr.name_off, pr.name_len, inf.ptids[i], inf.pslot[i], 0u, inf.pcval[i]);
                    if (num_locals > 0u && inf.pknown[i] != 0u) {
                        sc->locals[num_locals - 1u].known_kind = inf.pknown[i];
                        sc->locals[num_locals - 1u].known_sym_id = inf.pksym[i];
                    }
                }
            }
            ret_tid = inf.callee_rtid;
            fn_local_base = num_locals;
            cur_inline_id = ++inline_seq;
            sret_rbp_off = 0;
            inf.pad0 = (uint32_t)runtime_cf_depth | ((pch_ts != nullptr && cur.ts == pch_ts) ? 256u : 0u);
            runtime_cf_depth = 0u;
            device const TokenStreamSoA* cts = ((inf.callee_bs & 0x80000000u) != 0u && pch_ts != nullptr)
                                               ? pch_ts : (wave_ts != nullptr ? wave_ts : cur.ts);
            cur = make_cursor(cts, inf.callee_bs & 0x7FFFFFFFu, inf.callee_be + 1u, cur.dscr);
            stmt_returned = false;
            vm_push(FuncVmFrame{VM_INLINE_CALL, 2u, 0u, fr.flag, slot_idx, 0u, 0u, 0u, 0, 0, {}});
            vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
            return;
        }
        if (fr.phase == 1u) {
            ExprVal av = val_pop();
            uint32_t i = fr.u1;
            uint32_t dt = ty_decay(*env, av.type_id);
            if (!ty_is_agg(env->types[inf.ptids[i]])) emit_cast(dt, inf.ptids[i]);
            emit_store(inf.ptids[i], RBP, inf.pslot[i]);
            inf.cur_arg = i + 1u;
            vm_push(FuncVmFrame{VM_INLINE_CALL, 0u, 0u, fr.flag, slot_idx, 0u, 0u, 0u, 0, 0, {}});
            return;
        }
        // phase 2: finish inlined body
        uint32_t end_pos = a.pos;
        for (uint32_t ri = inf.saved_ret_base; ri < num_rets; ri++) {
            a.patch_branch(sc->ret_patches[ri], end_pos);
        }
        num_rets = inf.saved_ret_base;
        ret_tid = inf.saved_ret_tid;
        fn_local_base = inf.saved_fn_lbase;
        cur_inline_id = inf.saved_inline_id;
        sret_rbp_off = inf.saved_sret;
        pop_scope(false);
        device const TokenStreamSoA* rts = ((inf.pad0 & 256u) != 0u && pch_ts != nullptr)
                                           ? pch_ts : (wave_ts != nullptr ? wave_ts : cur.ts);
        cur = make_cursor(rts, inf.saved_pos, inf.saved_end, cur.dscr);
        runtime_cf_depth = (uint8_t)(inf.pad0 & 0xFFu);
        stmt_returned = false;
        if (inline_depth > 0u) inline_depth--;
        val_push(ExprVal{inf.callee_rtid, 0u, 0u, 0u, 0u});
        vm_push(FuncVmFrame{VM_POSTFIX, 1u, 0u, fr.flag, 0u, 0u, 0u, 0u, 0, 0, {}});
    }

    GPUCC_NOINLINE void run_vm() {
        uint32_t guard = 0u;
        uint32_t max_steps = ((cur.end > cur.pos) ? (cur.end - cur.pos) : 0u) * 64u + 65536u;
        if (max_steps > 4000000u) max_steps = 4000000u;
        uint32_t prev_pos = cur.pos, prev_sp = vm_sp, stall = 0u;
        while (vm_sp > 0u && err_code == 0) {
            if (++guard > max_steps) { err_code = -97; break; }
            FuncVmFrame fr = vm_pop();
            switch (fr.kind) {
            case VM_STMT:       vm_step_stmt(); break;
            case VM_BLOCK:
            case VM_IF:
            case VM_WHILE:
            case VM_DO:
            case VM_FOR:
            case VM_SWITCH:
            case VM_RETURN:     vm_step_ctrl(fr); break;
            case VM_DECL_INIT:  vm_step_decl_init(fr); break;
            case VM_LOCAL_INIT: vm_step_local_init(fr); break;
            case VM_EXPR:
            case VM_ASSIGN:
            case VM_COND:
            case VM_LOR:
            case VM_LAND:
            case VM_BINOP:      vm_step_expr_ops(fr); break;
            case VM_UNARY:      vm_step_unary(fr); break;
            case VM_POSTFIX:
            case VM_CALL:       vm_step_postfix_call(fr); break;
            case VM_PRIMARY:
            case VM_ADDR:
            case VM_STMT_EXPR:  vm_step_primary_addr(fr); break;
            case VM_BUILTIN:    vm_step_builtin(fr); break;
            case VM_ASM:        vm_step_asm(fr); break;
            case VM_INLINE_CALL: vm_step_inline_call(fr); break;
            default: break;
            }
            if (cur.pos == prev_pos && vm_sp == prev_sp) {
                if (++stall > 64u) { err_code = -97; break; }
            } else {
                stall = 0u;
                prev_pos = cur.pos;
                prev_sp = vm_sp;
            }
        }
    }

    // ---- Top-Level Function Compilation Entry ----
    GPUCC_NOINLINE void compile_function() {
        TypeRec ft = env->types[func_type_id];
        ret_tid = ft.base;
        frame_used = 0;
        max_frame_used = 0;
        non_call_allocs = 0u;
        num_locals = num_ltypedefs = scope_depth = num_breaks = num_conts = num_cases = 0u;
        switch_depth = loop_depth = num_labels = num_gotos = num_rets = 0u;
        sret_rbp_off = rsa_rbp_off = 0;
        va_gp_start = va_fp_start = 0u;
        va_overflow_off = 16;
        static_seq = 0u;
        cur_inline_id = 0u;
        inline_depth = 0u;
        inline_seq = 0u;
        fn_local_base = 0u;
        sizeof_depth = 0u;
        err_code = 0;
        asm_seq = 0u;
        asm_depth = 0u;
        runtime_cf_depth = 0u;
        has_inline_asm = false;
        has_any_cleanup = false;
        stmt_returned = false;
        vm_sp = val_sp = call_sp = 0u;
        par_root_scope_depth = 0u;
        par_outer_loop_depth = -1;
        par_in_chunk = false;
        par_chunk_abort = false;
        par_ifchain_top = false;
        par_ifchain_has_more = false;
        par_chunk_res = nullptr;
        bump_cache_epoch();
        if (UseTgCache) {
            tg->dev_lh_synced = 0u;
            for (uint32_t b = 0u; b < 256u; b++) tg->local_hash[b] = -1;
        } else {
            for (uint32_t b = 0u; b < 256u; b++) sc->local_hash[b] = -1;
        }

        // Prologue
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.rex(true, 0u, 0u, RSP); a.emit8(0x81); a.modrm(3u, 5u, RSP); // sub rsp, imm32
        uint32_t frame_imm_at = a.pos;
        a.emit32(0u);

        // Save 176B Register Save Area for variadic functions (SysV x86-64 only)
        if (!IsArm64Darwin && ft.is_variadic) {
            rsa_rbp_off = alloc_stack(176u, 16u);
            a.mov_mr64(RBP, rsa_rbp_off + 0,  RDI);
            a.mov_mr64(RBP, rsa_rbp_off + 8,  RSI);
            a.mov_mr64(RBP, rsa_rbp_off + 16, RDX);
            a.mov_mr64(RBP, rsa_rbp_off + 24, RCX);
            a.mov_mr64(RBP, rsa_rbp_off + 32, R8);
            a.mov_mr64(RBP, rsa_rbp_off + 40, R9);
            if (!(env->compile_flags & CF_NO_SSE)) {
                for (int x = 0; x < 8; x++) a.movsd_mx(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x);
            }
        }

        if (IsArm64Darwin) {
            uint8_t a64_gp[8] = {
                uint8_t(FC_A64_PHYS | 0u), uint8_t(FC_A64_PHYS | 1u),
                uint8_t(FC_A64_PHYS | 2u), uint8_t(FC_A64_PHYS | 3u),
                uint8_t(FC_A64_PHYS | 4u), uint8_t(FC_A64_PHYS | 5u),
                uint8_t(FC_A64_PHYS | 6u), uint8_t(FC_A64_PHYS | 7u)
            };
            int gp_idx = 0, fp_idx = 0;
            int32_t caller_stk_off = 32; // stp x29,x30,[sp,#-32]!; str x28,[sp,#16]; mov x29,sp
            TypeRec rt = env->types[ret_tid];
            if (ty_is_agg(rt) && rt.size > 0u) {
                A64HfaInfo rhfa = classify_a64_hfa(*env, ret_tid);
                if (!rhfa.is_hfa && rt.size > 16u) {
                    sret_rbp_off = alloc_stack(8u, 8u);
                    a.mov_mr64(RBP, sret_rbp_off, uint8_t(FC_A64_PHYS | 8u));
                }
            }
            for (uint32_t i = 0u; i < ft.members_count && ft.members_start + i < env->max_params; i++) {
                FuncParamRec pr = env->params[ft.members_start + i];
                TypeRec pt = env->types[pr.type_id];
                uint32_t slot_sz = ty_is_agg(pt) ? ((pt.size + 7u) & ~7u) : pt.size;
                uint32_t slot_al = ty_is_agg(pt) ? ((pt.align > 8u) ? pt.align : 8u) : (pt.align ? pt.align : 8u);
                int32_t slot = alloc_stack(slot_sz ? slot_sz : 8u, slot_al);
                if (ty_is_agg(pt)) {
                    A64HfaInfo hfa = classify_a64_hfa(*env, pr.type_id);
                    if (hfa.is_hfa) {
                        uint32_t esz = hfa.is_f32 ? 4u : 8u;
                        if (fp_idx + hfa.count <= 8) {
                            for (uint32_t c = 0u; c < hfa.count; c++) {
                                if (hfa.is_f32) a.movss_mx(RBP, slot + int32_t(c * esz), (uint8_t)fp_idx++);
                                else a.movsd_mx(RBP, slot + int32_t(c * esz), (uint8_t)fp_idx++);
                            }
                        } else {
                            int nq = (int)((pt.size + 7u) / 8u);
                            for (int q = 0; q < nq; q++) {
                                a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                                a.mov_mr64(RBP, slot + q * 8, R10);
                            }
                            caller_stk_off += nq * 8;
                        }
                    } else if (pt.size <= 16u) {
                        int ng = (pt.size > 8u) ? 2 : 1;
                        if (gp_idx + ng <= 8) {
                            a.mov_mr64(RBP, slot, a64_gp[gp_idx++]);
                            if (ng == 2) a.mov_mr64(RBP, slot + 8, a64_gp[gp_idx++]);
                        } else {
                            for (int q = 0; q < ng; q++) {
                                a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                                a.mov_mr64(RBP, slot + q * 8, R10);
                            }
                            caller_stk_off += ng * 8;
                        }
                    } else {
                        // >16B struct passed by pointer: copy into local slot
                        if (gp_idx < 8) a.mov_rr64(RSI, a64_gp[gp_idx++]);
                        else { a.mov_rm64(RSI, RBP, caller_stk_off); caller_stk_off += 8; }
                        a.lea(RDI, RBP, slot, pt.size);
                        a.mov_ri32(RCX, pt.size);
                        a.rep_movsb();
                    }
                } else if (ty_is_float(pt)) {
                    if (fp_idx < 8) {
                        if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
                        else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                    } else {
                        a.mov_rm64(R10, RBP, caller_stk_off);
                        a.mov_mr64(RBP, slot, R10);
                        caller_stk_off += 8;
                    }
                } else {
                    if (gp_idx < 8) {
                        uint8_t r = a64_gp[gp_idx++];
                        if (pt.size == 1u) a.mov_mr8(RBP, slot, r);
                        else if (pt.size == 2u) a.mov_mr16(RBP, slot, r);
                        else if (pt.size == 4u) a.mov_mr32(RBP, slot, r);
                        else a.mov_mr64(RBP, slot, r);
                    } else {
                        a.mov_rm64(R10, RBP, caller_stk_off);
                        if (pt.size == 1u) a.mov_mr8(RBP, slot, R10);
                        else if (pt.size == 2u) a.mov_mr16(RBP, slot, R10);
                        else if (pt.size == 4u) a.mov_mr32(RBP, slot, R10);
                        else a.mov_mr64(RBP, slot, R10);
                        caller_stk_off += 8;
                    }
                }
                if (pr.name_len > 0u) add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0u);
            }
            va_gp_start = 0u;
            va_fp_start = 0u;
            va_overflow_off = caller_stk_off;
        } else {
        uint8_t gp_regs[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int gp_idx = 0, fp_idx = 0;
        int32_t caller_stk_off = 16;

        TypeRec rt = env->types[ret_tid];
        if (ty_is_agg(rt) && rt.size > 0u && classify_sysv_agg(*env, ret_tid).n_eightbytes == 0u) {
            sret_rbp_off = alloc_stack(8u, 8u);
            a.mov_mr64(RBP, sret_rbp_off, gp_regs[gp_idx++]);
        }

        for (uint32_t i = 0u; i < ft.members_count && ft.members_start + i < env->max_params; i++) {
            FuncParamRec pr = env->params[ft.members_start + i];
            TypeRec pt = env->types[pr.type_id];
            uint32_t slot_sz = ty_is_agg(pt) ? ((pt.size + 7u) & ~7u) : pt.size;
            uint32_t slot_al = ty_is_agg(pt) ? ((pt.align > 8u) ? pt.align : 8u) : (pt.align ? pt.align : 8u);
            int32_t slot = alloc_stack(slot_sz ? slot_sz : 8u, slot_al);

            if (ty_is_agg(pt)) {
                SysvClass pc = classify_sysv_agg(*env, pr.type_id);
                int need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2u && pc.hi == SYSV_INT ? 1 : 0);
                int need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2u && pc.hi == SYSV_SSE ? 1 : 0);
                if (pc.n_eightbytes > 0u && gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                    if (pc.lo == SYSV_INT) a.mov_mr64(RBP, slot, gp_regs[gp_idx++]);
                    else if (pc.lo == SYSV_SSE) a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                    if (pc.n_eightbytes == 2u) {
                        if (pc.hi == SYSV_INT) a.mov_mr64(RBP, slot + 8, gp_regs[gp_idx++]);
                        else if (pc.hi == SYSV_SSE) a.movsd_mx(RBP, slot + 8, (uint8_t)fp_idx++);
                    }
                } else {
                    int nq = (int)((pt.size + 7u) / 8u);
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                        a.mov_mr64(RBP, slot + q * 8, R10);
                    }
                    caller_stk_off += nq * 8;
                }
            } else if (ty_is_float(pt)) {
                if (fp_idx < 8) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
                    else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            } else {
                if (gp_idx < 6) {
                    uint8_t r = gp_regs[gp_idx++];
                    if (pt.size == 1u) a.mov_mr8(RBP, slot, r);
                    else if (pt.size == 2u) a.mov_mr16(RBP, slot, r);
                    else if (pt.size == 4u) a.mov_mr32(RBP, slot, r);
                    else a.mov_mr64(RBP, slot, r);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    if (pt.size == 1u) a.mov_mr8(RBP, slot, R10);
                    else if (pt.size == 2u) a.mov_mr16(RBP, slot, R10);
                    else if (pt.size == 4u) a.mov_mr32(RBP, slot, R10);
                    else a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            }

            if (pr.name_len > 0u) add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0u);
        }

        va_gp_start = (uint32_t)(gp_idx * 8);
        va_fp_start = (uint32_t)(48 + fp_idx * 16);
        va_overflow_off = caller_stk_off;
        }

        // Run zero-recursion Continuation-VM over function body `{ ... }`
        vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
        run_vm();

        // Patch all gotos
        for (uint32_t g = 0u; g < num_gotos; g++) {
            GotoPatch gp = sc->gotos[g];
            for (uint32_t l = 0u; l < num_labels; l++) {
                LabelRec lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.src, lr.off), lr.len, tu_str_ptr(*env, cur.src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Epilogue
        uint32_t epilogue_pos = a.pos;
        for (uint32_t r = 0u; r < num_rets; r++) a.patch_branch(sc->ret_patches[r], epilogue_pos);
        a.leave();
        a.ret();

        uint32_t aligned_frame = (uint32_t)((max_frame_used + 15) & ~15);
        a.patch32(frame_imm_at, aligned_frame);

        if (par_desc != nullptr && par_desc->skel_ok) {
            par_desc->frame_imm_at = frame_imm_at;
            par_desc->skel_epi_pos = epilogue_pos;
            par_desc->skel_ir_len  = a.pos;
            if (max_frame_used > par_desc->skel_frame_used) {
                par_desc->skel_frame_used = max_frame_used;
            }
            if (a.overflow || err_code != 0 || num_labels > FC_MAX_LABELS || num_gotos > FC_MAX_GOTOS) {
                par_desc->skel_ok = 0u;
                if (err_code == 0) err_code = -96;
            } else {
                par_desc->skel_num_labels = num_labels;
                for (uint32_t l = 0u; l < num_labels; l++) par_desc->skel_labels[l] = sc->labels[l];
                uint32_t ug = 0u;
                for (uint32_t g = 0u; g < num_gotos; g++) {
                    if (a.is_branch_unresolved(sc->gotos[g].jmp_disp_at)) {
                        par_desc->skel_gotos[ug++] = sc->gotos[g];
                    }
                }
                par_desc->skel_num_gotos = ug;
            }
        }
    }

    GPUCC_NOINLINE void snapshot_par_state(device ParFuncDesc& pd) {
        clear_all_known_const_locals();
        pd.ret_tid            = ret_tid;
        pd.sret_rbp_off       = sret_rbp_off;
        pd.rsa_rbp_off        = rsa_rbp_off;
        pd.va_gp_start        = va_gp_start;
        pd.va_fp_start        = va_fp_start;
        pd.va_overflow_off    = va_overflow_off;
        pd.snap_num_locals    = num_locals;
        pd.snap_num_ltypedefs = num_ltypedefs;
        pd.snap_scope_depth   = scope_depth;
        for (uint32_t i = 0u; i < num_locals; i++) pd.snap_locals[i] = sc->locals[i];
        if (UseTgCache) {
            for (uint32_t b = 0u; b < 256u; b++) pd.snap_local_hash[b] = tg->local_hash[b];
        } else {
            for (uint32_t b = 0u; b < 256u; b++) pd.snap_local_hash[b] = sc->local_hash[b];
        }
        for (uint32_t i = 0u; i < num_ltypedefs; i++) pd.snap_ltypedefs[i] = sc->ltypedefs[i];
        for (uint32_t i = 0u; i < scope_depth; i++) {
            pd.snap_scope_base[i]       = sc->scope_base[i];
            pd.snap_ltypedef_base[i]    = sc->ltypedef_base[i];
            pd.snap_scope_frame_base[i] = sc->scope_frame_base[i];
            pd.snap_scope_label_base[i] = sc->scope_label_base[i];
        }
    }

    GPUCC_NOINLINE void compile_par_chunk(device const ParFuncDesc& pd, device ParChunkResult& res) {
        ret_tid              = pd.ret_tid;
        sret_rbp_off         = pd.sret_rbp_off;
        rsa_rbp_off          = pd.rsa_rbp_off;
        va_gp_start          = pd.va_gp_start;
        va_fp_start          = pd.va_fp_start;
        va_overflow_off      = pd.va_overflow_off;
        frame_used           = pd.skel_frame_used;
        max_frame_used       = pd.skel_frame_used;
        non_call_allocs      = 0u;
        num_locals           = pd.snap_num_locals;
        num_ltypedefs        = pd.snap_num_ltypedefs;
        scope_depth          = pd.snap_scope_depth;
        num_breaks = num_conts = num_cases = num_labels = num_gotos = num_rets = 0u;
        switch_depth = loop_depth = 0u;
        static_seq           = (res.chunk_idx + 1u) * 10000u;
        cur_inline_id        = 0u;
        inline_depth         = 0u;
        inline_seq           = (res.chunk_idx + 1u) * 10000u;
        fn_local_base        = 0u;
        sizeof_depth         = 0u;
        err_code             = 0;
        asm_seq              = (res.chunk_idx + 1u) * 1000u;
        asm_depth            = 0u;
        runtime_cf_depth     = 1u;
        has_inline_asm       = false;
        has_any_cleanup      = false;
        stmt_returned        = false;
        vm_sp = val_sp = call_sp = 0u;
        par_desc             = nullptr;
        par_chunk_res        = &res;
        par_root_scope_depth = scope_depth;
        par_outer_loop_depth = -1;
        par_in_chunk         = true;
        par_chunk_abort      = false;
        par_ifchain_top      = (pd.mode == PAR_IFCHAIN) && (cur.kind() == TK_IF);
        par_ifchain_has_more = (pd.mode == PAR_IFCHAIN) && (res.chunk_idx + 1u < pd.num_chunks);

        bump_cache_epoch();
        for (uint32_t i = 0u; i < num_locals; i++) sc->locals[i] = pd.snap_locals[i];
        if (UseTgCache) {
            tg->dev_lh_synced = 0u;
            for (uint32_t b = 0u; b < 256u; b++) tg->local_hash[b] = pd.snap_local_hash[b];
        } else {
            for (uint32_t b = 0u; b < 256u; b++) sc->local_hash[b] = pd.snap_local_hash[b];
        }
        for (uint32_t i = 0u; i < num_ltypedefs; i++) sc->ltypedefs[i] = pd.snap_ltypedefs[i];
        for (uint32_t i = 0u; i < scope_depth; i++) {
            sc->scope_base[i]       = pd.snap_scope_base[i];
            sc->ltypedef_base[i]    = pd.snap_ltypedef_base[i];
            sc->scope_frame_base[i] = pd.snap_scope_frame_base[i];
            sc->scope_label_base[i] = 0u;
        }

        res.num_exits   = 0u;
        res.default_pos = -1;
        res.abort_flag  = 0u;

        if (pd.mode == PAR_SWITCH) {
            switch_depth = 1u;
            sc->switches[0] = SwitchFrame{UINT32_MAX, 0u, 0u, -1, 0u, pd.sw_expr_tid, pd.sw_expr_slot};
        }

        if (pd.mode == PAR_IFCHAIN) {
            vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
            run_vm();
            if (cur.pos < cur.end) par_chunk_abort = true;
        } else {
            while (cur.pos < cur.end && cur.kind() != TK_EOF && !par_chunk_abort && err_code == 0) {
                uint32_t before = cur.pos;
                uint8_t k = cur.kind();
                if (k == TK_SEMI) { cur.pos++; continue; }
                if (k == TK_CASE || k == TK_DEFAULT || (k == TK_IDENT && cur.kind(1u) == TK_COLON)) {
                    stmt_returned = false;
                }
                // Abort chunk cleanly if a bare declaration appears at split root scope
                if (scope_depth == par_root_scope_depth && k != TK_CASE && k != TK_DEFAULT &&
                    k != TK_LBRACE && !(k == TK_IDENT && cur.kind(1u) == TK_COLON)) {
                    LocalTypedefTable lt = get_ltabs();
                    if (fc_is_type_name_start(cur, *env, &lt)) {
                        par_chunk_abort = true;
                        break;
                    }
                }
                vm_push(FuncVmFrame{VM_STMT, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0, 0, {}});
                run_vm();
                if (cur.pos == before) cur.pos++;
            }
        }

        // Resolve intra-chunk gotos immediately
        for (uint32_t g = 0u; g < num_gotos; g++) {
            GotoPatch gp = sc->gotos[g];
            for (uint32_t l = 0u; l < num_labels; l++) {
                LabelRec lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.src, lr.off), lr.len, tu_str_ptr(*env, cur.src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Collect unresolved gotos
        uint32_t ug = 0u;
        for (uint32_t g = 0u; g < num_gotos; g++) {
            if (a.is_branch_unresolved(sc->gotos[g].jmp_disp_at)) {
                if (ug < 256u) res.gotos[ug++] = sc->gotos[g];
                else { par_chunk_abort = true; break; }
            }
        }

        uint32_t nc = (pd.mode == PAR_SWITCH) ? num_cases : 0u;
        if (UseTgCache) {
            for (uint32_t b = 0u; b < 256u; b++) tg->local_hash[b] = -1;
        } else {
            for (uint32_t b = 0u; b < 256u; b++) sc->local_hash[b] = -1;
        }

        if (par_chunk_abort || has_inline_asm || a.overflow || err_code != 0 ||
            nc > 256u || num_breaks > 256u || num_conts > 128u || num_rets > 128u || num_labels > 128u) {
            res.abort_flag = 1u;
            res.ir_len     = 0u;
            res.err_code   = a.overflow ? -98 : err_code;
            return;
        }

        res.ir_len      = a.pos;
        res.frame_used  = max_frame_used;
        res.default_pos = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_pos : -1;
        res.num_cases   = nc;
        res.num_breaks  = num_breaks;
        res.num_conts   = num_conts;
        res.num_rets    = num_rets;
        res.num_labels  = num_labels;
        res.num_gotos   = ug;
        res.err_code    = 0;
        for (uint32_t i = 0u; i < nc; i++) res.cases[i] = sc->cases[i];
        for (uint32_t i = 0u; i < num_breaks; i++) res.break_patches[i] = sc->break_patches[i];
        for (uint32_t i = 0u; i < num_conts; i++) res.cont_patches[i] = sc->cont_patches[i];
        for (uint32_t i = 0u; i < num_rets; i++) res.ret_patches[i] = sc->ret_patches[i];
        for (uint32_t i = 0u; i < num_labels; i++) res.labels[i] = sc->labels[i];
    }
};

using FuncCompiler = FuncCompilerT<X64Asm, false>;
