#pragma once
#include "gpu_func_codegen.metal.h"

// ============================================================
// Architecture D: Compact Typed Micro-Op IR (16 bytes/op)
// + GPU Peephole Optimizer, Compare-Branch Fusion, & Callee-Saved RegAlloc
// + 32-Lane SIMDgroup-Cooperative Parallel x86-64 Lowering
// Zero recursion, zero `double`, GPUCC_NOINLINE on large helpers!
// ============================================================

enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CALL_SYM,     // imm = sym_id
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,
    IR_CLABEL,
    IR_RAW_BYTES,
    IR_JT_BR
};

struct IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = is_branch_target, bit 1 = cbz/cbnz, bit 2 = cmp flags live, bit 3 = fp cc, bits 4..5 = seg prefix, bit 6 = call temp (no_promote)
    uint32_t aux;     // addend or secondary field (e.g. LEA obj_sz)
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};

constant uint8_t IR_CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
constant uint8_t IR_CALLEE_REGS_ALL[9] = {
    RBX, R12, R13, R14, R15,
    uint8_t(0x40u | 24u), uint8_t(0x40u | 25u), uint8_t(0x40u | 26u), uint8_t(0x40u | 27u)
};
constant constexpr uint64_t IR_H_SETJMP    = 0xAF67E54D5E1166C6ull;
constant constexpr uint64_t IR_H__SETJMP   = 0x490CCE899CD389B1ull;
constant constexpr uint64_t IR_H_SIGSETJMP = 0x22498DC55D9E0417ull;

// ============================================================
// X64IrRec: Drop-in IR Recorder matching X64Asm's API for Arch D
// ============================================================
struct X64IrRec {
    device IrOp* ops;
    uint32_t     pos;
    uint32_t     cap;
    uint32_t     num_relocs;
    bool         overflow;
    uint8_t      next_seg; // 0=none, 1=%gs:, 2=%fs:
    bool         last_cmp_fp;

    inline void set_next_seg(uint8_t seg) { next_seg = seg; }

    inline uint32_t emit_ir(uint8_t op, uint8_t r1 = 0u, uint8_t r2 = 0u, uint64_t imm = 0ull, uint32_t aux = 0u) {
        uint32_t idx = pos;
        uint8_t fl = uint8_t((next_seg & 3u) << 4);
        next_seg = 0u;
        if (op == IR_UCOMISD || op == IR_UCOMISS) {
            last_cmp_fp = true;
        } else if (op == IR_SETCC || op == IR_JCC) {
            if (last_cmp_fp) fl |= 0x08u;
        } else if ((op >= IR_ADD_RR64 && op <= IR_CMP_RI32) ||
                   (op >= IR_IMUL_RR64 && op <= IR_SAR_I64) ||
                   (op >= IR_BSR32 && op <= IR_POPCNT64)) {
            last_cmp_fp = false;
        }
        if (pos < cap) {
            ops[pos] = IrOp{op, r1, r2, fl, aux, imm};
        } else {
            overflow = true;
        }
        pos++;
        return idx;
    }

    // Special raw-byte hooks used only by prologue `sub rsp, imm32` in compile_function()
    inline void emit8(uint8_t) {}
    inline void rex(bool, uint8_t, uint8_t, uint8_t) {}
    inline void modrm(uint8_t, uint8_t, uint8_t) {}
    inline void emit32(uint32_t imm) { emit_ir(IR_PROLOGUE_SUB_RSP, RSP, 0u, uint64_t(imm)); }
    inline void patch32(uint32_t at, uint32_t v) {
        if (at < cap) ops[at].imm = uint64_t(v);
    }
    inline bool try_get_single_imm(uint32_t start_pos, thread int64_t& out_val) const {
        if (!overflow && pos == start_pos + 1u && start_pos < cap) {
            const IrOp o = ops[start_pos];
            if ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.r1 == RAX) {
                out_val = (int64_t)o.imm;
                return true;
            }
        }
        return false;
    }
    inline bool try_pop_rax_load(uint32_t start_pos) {
        if (!overflow && pos > start_pos && pos <= cap) {
            const IrOp o = ops[pos - 1u];
            if (((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) &&
                 o.r1 == RAX && o.r2 == RAX && o.imm == 0ull) ||
                ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) &&
                 o.r1 == XMM0 && o.r2 == RAX && o.imm == 0ull)) {
                pos--;
                return true;
            }
        }
        return false;
    }

    inline void nop()   { emit_ir(IR_NOP); }
    inline void ud2()   { emit_ir(IR_UD2); }
    inline void asm_barrier() { emit_ir(IR_ASM_BARRIER); }
    inline void inline_asm(uint32_t off, uint32_t len) {
        emit_ir(IR_INLINE_ASM, 0u, 0u, (uint64_t(len) << 32) | uint64_t(off));
    }
    inline void clabel(uint32_t off, uint32_t len, uint32_t inline_id = 0u) {
        emit_ir(IR_CLABEL, 0u, 0u, (uint64_t(len) << 32) | uint64_t(off), inline_id);
    }
    inline void ret()   { emit_ir(IR_RET); }
    inline void leave() { emit_ir(IR_LEAVE); }
    inline void push(uint8_t r) { emit_ir(IR_PUSH, r); }
    inline void pop(uint8_t r)  { emit_ir(IR_POP, r); }

    inline void mov_rr64(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR64, d, s); }
    inline void mov_rr32(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR32, d, s); }
    inline void mov_ri64(uint8_t d, uint64_t imm) { emit_ir(IR_MOV_RI64, d, 0u, imm); }
    inline void mov_ri32(uint8_t d, uint32_t imm) { emit_ir(IR_MOV_RI32, d, 0u, uint64_t(imm)); }

    inline void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM64, d, b, uint64_t(int64_t(disp))); }
    inline void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM32, d, b, uint64_t(int64_t(disp))); }
    inline void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSXD_RM, d, b, uint64_t(int64_t(disp))); }
    inline void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSX_RM8, d, b, uint64_t(int64_t(disp))); }
    inline void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVZX_RM8, d, b, uint64_t(int64_t(disp))); }
    inline void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSX_RM16, d, b, uint64_t(int64_t(disp))); }
    inline void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVZX_RM16, d, b, uint64_t(int64_t(disp))); }

    inline void mov_mr64(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR64, b, s, uint64_t(int64_t(disp))); }
    inline void mov_mr32(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR32, b, s, uint64_t(int64_t(disp))); }
    inline void mov_mr16(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR16, b, s, uint64_t(int64_t(disp))); }
    inline void mov_mr8(uint8_t b, int32_t disp, uint8_t s)  { emit_ir(IR_MOV_MR8,  b, s, uint64_t(int64_t(disp))); }

    inline void movsx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSX_RR8, d, s); }
    inline void movzx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVZX_RR8, d, s); }
    inline void movsx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVSX_RR16, d, s); }
    inline void movzx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVZX_RR16, d, s); }
    inline void movsxd_rr(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSXD_RR, d, s); }

    inline void lea(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz = 0u) {
        emit_ir(IR_LEA, d, b, uint64_t(int64_t(disp)), obj_sz);
    }
    inline void lea_rip_reloc(uint8_t d, uint32_t tid, int32_t addend, uint8_t tkind) {
        emit_ir(IR_LEA_RIP_RELOC, d, tkind, uint64_t(tid), uint32_t(addend));
    }
    inline void mov_rip_got(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_RIP_GOT, d, 0u, uint64_t(sym_id)); }
    inline void mov_sym_32s(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_SYM_32S, d, 0u, uint64_t(sym_id)); }

    inline void add_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR64, d, s); }
    inline void sub_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR64, d, s); }
    inline void and_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR64, d, s); }
    inline void or_rr64(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR64, d, s); }
    inline void xor_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR64, d, s); }
    inline void cmp_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR64, d, s); }
    inline void test_rr64(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR64, d, s); }

    inline void add_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR32, d, s); }
    inline void sub_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR32, d, s); }
    inline void and_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR32, d, s); }
    inline void or_rr32(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR32, d, s); }
    inline void xor_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR32, d, s); }
    inline void cmp_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR32, d, s); }
    inline void test_rr32(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR32, d, s); }

    inline void add_ri64(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI64, d, 0u, uint64_t(int64_t(imm))); }
    inline void or_ri64(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI64,  d, 0u, uint64_t(int64_t(imm))); }
    inline void and_ri64(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI64, d, 0u, uint64_t(int64_t(imm))); }
    inline void sub_ri64(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI64, d, 0u, uint64_t(int64_t(imm))); }
    inline void xor_ri64(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI64, d, 0u, uint64_t(int64_t(imm))); }
    inline void cmp_ri64(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI64, d, 0u, uint64_t(int64_t(imm))); }
    inline void add_ri32(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI32, d, 0u, uint64_t(int64_t(imm))); }
    inline void or_ri32(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI32,  d, 0u, uint64_t(int64_t(imm))); }
    inline void and_ri32(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI32, d, 0u, uint64_t(int64_t(imm))); }
    inline void sub_ri32(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI32, d, 0u, uint64_t(int64_t(imm))); }
    inline void xor_ri32(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI32, d, 0u, uint64_t(int64_t(imm))); }
    inline void cmp_ri32(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI32, d, 0u, uint64_t(int64_t(imm))); }

    inline void imul_rr64(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR64, d, s); }
    inline void imul_rr32(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR32, d, s); }
    inline void imul_rri64(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI64, d, s, uint64_t(int64_t(imm))); }

    inline void cqo() { emit_ir(IR_CQO); }
    inline void cdq() { emit_ir(IR_CDQ); }
    inline void idiv64(uint8_t r) { emit_ir(IR_IDIV64, r); }
    inline void div64(uint8_t r)  { emit_ir(IR_DIV64, r); }
    inline void mul64(uint8_t r)  { emit_ir(IR_MUL64, r); }
    inline void idiv32(uint8_t r) { emit_ir(IR_IDIV32, r); }
    inline void div32(uint8_t r)  { emit_ir(IR_DIV32, r); }
    inline void neg64(uint8_t r)  { emit_ir(IR_NEG64, r); }
    inline void not64(uint8_t r)  { emit_ir(IR_NOT64, r); }
    inline void neg32(uint8_t r)  { emit_ir(IR_NEG32, r); }
    inline void not32(uint8_t r)  { emit_ir(IR_NOT32, r); }

    inline void shl_cl64(uint8_t d) { emit_ir(IR_SHL_CL64, d); }
    inline void shr_cl64(uint8_t d) { emit_ir(IR_SHR_CL64, d); }
    inline void sar_cl64(uint8_t d) { emit_ir(IR_SAR_CL64, d); }
    inline void shl_cl32(uint8_t d) { emit_ir(IR_SHL_CL32, d); }
    inline void shr_cl32(uint8_t d) { emit_ir(IR_SHR_CL32, d); }
    inline void sar_cl32(uint8_t d) { emit_ir(IR_SAR_CL32, d); }
    inline void shl_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I64, d, i); }
    inline void shr_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I64, d, i); }
    inline void sar_i64(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I64, d, i); }

    inline void setcc(uint8_t cc, uint8_t d) { emit_ir(IR_SETCC, cc, d); }
    inline uint32_t jmp_rel32(int32_t = 0) { return emit_ir(IR_JMP, 0u, 0u, uint64_t(UINT32_MAX)); }
    inline uint32_t jcc_rel32(uint8_t cc, int32_t = 0) { return emit_ir(IR_JCC, cc, 0u, uint64_t(UINT32_MAX)); }
    inline void patch_branch(uint32_t br_idx, uint32_t target_ir_idx) {
        if (br_idx < cap) ops[br_idx].imm = uint64_t(target_ir_idx);
    }
    inline bool is_branch_unresolved(uint32_t br_idx) const {
        return br_idx < cap && ops[br_idx].imm == uint64_t(UINT32_MAX);
    }
    inline void mark_last_no_promote() {
        if (pos > 0u && pos - 1u < cap) ops[pos - 1u].flags |= 0x40u;
    }
    inline void jt_br() { emit_ir(IR_JT_BR); }
    inline uint32_t emit_jt_slot(uint32_t def_tgt) {
        return emit_ir(IR_JMP, 1u, 0u, uint64_t(def_tgt));
    }
    inline void patch_jt_slot(uint32_t jt_base, uint32_t idx, uint32_t tgt) {
        patch_branch(jt_base + idx, tgt);
    }
    inline uint32_t jt_end_pos(uint32_t jt_base, uint32_t span) const {
        return jt_base + span;
    }
    inline void call_sym(uint32_t sym_id) { emit_ir(IR_CALL_SYM, 0u, 0u, uint64_t(sym_id)); }
    inline void call_r64(uint8_t r) { emit_ir(IR_CALL_R64, r); }
    inline void rep_movsb() { emit_ir(IR_REP_MOVSB); }
    inline void rep_stosb() { emit_ir(IR_REP_STOSB); }

    inline void bswap32(uint8_t r) { emit_ir(IR_BSWAP32, r); }
    inline void bswap64(uint8_t r) { emit_ir(IR_BSWAP64, r); }
    inline void bsr32(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s); }
    inline void bsr64(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s); }
    inline void bsf32(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s); }
    inline void bsf64(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s); }
    inline void popcnt32(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT32, d, s); }
    inline void popcnt64(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT64, d, s); }

    inline void movsd_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSD_RR, d, s); }
    inline void movss_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSS_RR, d, s); }
    inline void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSD_XM, d, b, uint64_t(int64_t(disp))); }
    inline void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSD_MX, b, s, uint64_t(int64_t(disp))); }
    inline void movss_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSS_XM, d, b, uint64_t(int64_t(disp))); }
    inline void movss_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSS_MX, b, s, uint64_t(int64_t(disp))); }
    inline void movq_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_XR, d, s); }
    inline void movq_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_RX, d, s); }
    inline void movd_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_XR, d, s); }
    inline void movd_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_RX, d, s); }
    inline void addsd(uint8_t d, uint8_t s) { emit_ir(IR_ADDSD, d, s); }
    inline void subsd(uint8_t d, uint8_t s) { emit_ir(IR_SUBSD, d, s); }
    inline void mulsd(uint8_t d, uint8_t s) { emit_ir(IR_MULSD, d, s); }
    inline void divsd(uint8_t d, uint8_t s) { emit_ir(IR_DIVSD, d, s); }
    inline void addss(uint8_t d, uint8_t s) { emit_ir(IR_ADDSS, d, s); }
    inline void subss(uint8_t d, uint8_t s) { emit_ir(IR_SUBSS, d, s); }
    inline void mulss(uint8_t d, uint8_t s) { emit_ir(IR_MULSS, d, s); }
    inline void divss(uint8_t d, uint8_t s) { emit_ir(IR_DIVSS, d, s); }
    inline void ucomisd(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISD, d, s); }
    inline void ucomiss(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISS, d, s); }
    inline void pxor_xx(uint8_t d, uint8_t s) { emit_ir(IR_PXOR_XX, d, s); }
    inline void cvtss2sd(uint8_t d, uint8_t s) { emit_ir(IR_CVTSS2SD, d, s); }
    inline void cvtsd2ss(uint8_t d, uint8_t s) { emit_ir(IR_CVTSD2SS, d, s); }
    inline void cvtsi2sd64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SD64, d, s); }
    inline void cvtsi2ss64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SS64, d, s); }
    inline void cvttsd2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSD2SI64, d, s); }
    inline void cvttss2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSS2SI64, d, s); }

    template <typename P>
    inline void raw_bytes(P b, uint8_t n) {
        uint8_t p = 0u;
        while (p < n) {
            uint8_t chunk = (n - p > 8u) ? 8u : (n - p);
            uint64_t v = 0ull;
            for (uint8_t k = 0u; k < chunk; k++) v |= uint64_t(uint8_t(b[p + k])) << (k * 8u);
            emit_ir(IR_RAW_BYTES, chunk, 0u, v);
            p += chunk;
        }
    }
};

using FuncCompilerIr = FuncCompilerT<X64IrRec>;

// ============================================================
// Kernel D2: GPU Peephole Optimizer + Compare-Branch Fusion + Hot-Local RegAlloc
// ============================================================
struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint16_t used_callee_mask; // bits 0..4=RBX,R12..R15; bits 5..8=ARM64 x24..x27
    uint16_t pad;
    int32_t  callee_save_base; // negative rbp offset where callee-saved regs are stored
};

struct OptWarpSmem {
    int32_t  ht_disp[256];
    uint32_t ht_state[256];
    int32_t  ht_lea_span[256];
    uint32_t loop_bits[64];
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
};

inline bool ir_is_tgt(device const IrOp* ops, uint32_t idx) {
    return (ops[idx].flags & 1u) != 0u;
}

inline bool ir_is_prom_reg(uint8_t r) {
    return r == RBX || r == R12 || r == R13 || r == R14 || r == R15 ||
           (r >= uint8_t(0x40u | 24u) && r <= uint8_t(0x40u | 27u));
}

inline bool ir_is_pure_no_dst(IrOp o, uint8_t dst) {
    uint8_t op = o.op;
    if (op == IR_NOP) return true;
    if (op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
        op == IR_LEA_RIP_RELOC || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
        op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64 ||
        op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32 ||
        op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64 ||
        op == IR_NEG64 || op == IR_NOT64 || op == IR_NEG32 || op == IR_NOT32 ||
        op == IR_BSWAP32 || op == IR_BSWAP64) {
        return o.r1 != dst && o.r1 != RSP;
    }
    if ((op >= IR_MOV_RM64 && op <= IR_MOVZX_RM16) ||
        op == IR_MOV_RR64 || op == IR_MOV_RR32 ||
        (op >= IR_MOVSX_RR8 && op <= IR_MOVSXD_RR) ||
        op == IR_LEA || op == IR_IMUL_RRI64) {
        return o.r1 != dst && o.r1 != RSP && o.r2 != dst && o.r2 != RSP;
    }
    return false;
}

inline bool ir_is_simple_rax_load(IrOp o, uint8_t forbid_reg) {
    uint8_t op = o.op;
    if (o.r1 != RAX || (o.flags & 0x30u) != 0u) return false;
    if (op == IR_MOV_RI64 || op == IR_MOV_RI32 || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S || op == IR_LEA_RIP_RELOC) return true;
    if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
        (op >= IR_MOV_RM64 && op <= IR_MOVZX_RM16) || op == IR_LEA) {
        return o.r2 != forbid_reg;
    }
    return false;
}

inline bool ir_is_load_from_prom(IrOp o) {
    return (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
           o.r1 == RAX && ir_is_prom_reg(o.r2);
}

inline int ir_ht_find_or_add(threadgroup OptWarpSmem& ws, int32_t d, bool allow_insert) {
    uint32_t h = ((uint32_t(-d) >> 2) * 2654435761u) & 255u;
    for (uint32_t step = 0u; step < 16u; step++) {
        uint32_t p = (h + step) & 255u;
        int32_t cur_d = atomic_load_explicit((threadgroup atomic_int*)&ws.ht_disp[p], memory_order_relaxed);
        if (cur_d == d) return int(p);
        if (cur_d == 0) {
            if (!allow_insert) return -1;
            uint32_t cnt = atomic_load_explicit((threadgroup atomic_uint*)&ws.ht_count, memory_order_relaxed);
            if (cnt >= 192u) return -1;
            int32_t prev = atomicCAS(&ws.ht_disp[p], 0, d);
            if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return int(p); }
            if (prev == d) return int(p);
        }
    }
    return -1;
}

template <bool IsArm64 = false>
GPUCC_NOINLINE void opt_regalloc_warp(
    uint32_t jid,
    uint32_t lane,
    threadgroup OptWarpSmem& ws,
    device const FuncJob* d_jobs,
    device const TuEnv* d_envs,
    device IrOp* d_ir_arena,
    device IrFuncMeta* d_meta)
{
    if (d_jobs[jid].func_flags & 512u) return;
    device IrFuncMeta& fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    if (n < 4u) return;
    device IrOp* ops = d_ir_arena + fm.ir_off;

    // Clear threadgroup tables cooperatively
    ws.loop_bits[lane]       = 0u;
    ws.loop_bits[lane + 32u] = 0u;
    for (uint32_t s = lane; s < 256u; s += 32u) {
        ws.ht_disp[s]     = 0;
        ws.ht_state[s]    = 0u;
        ws.ht_lea_span[s] = 0;
    }
    if (lane == 0u) { ws.n_leas = 0u; ws.lea_ovf = 0u; ws.ht_count = 0u; }

    // Step 0a: clear flags (preserve segment bits 4..5), detect inline asm & setjmp
    device const TuEnv& env = d_envs[d_jobs[jid].tu_id];
    uint32_t my_asm = 0u, my_sj = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        ops[i].flags &= 0x78u; // preserve FP cond bit (3), segment prefix bits (4..5), and no_promote bit (6)
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) my_asm = 1u;
        else if (op == IR_CALL_SYM) {
            uint32_t sid = uint32_t(ops[i].imm);
            if (sid < nsyms) {
                uint64_t nh = env.syms[sid].name_hash;
                if (nh == IR_H_SETJMP || nh == IR_H__SETJMP || nh == IR_H_SIGSETJMP) my_sj = 1u;
            }
        }
    }
    bool has_asm    = __any_sync(0xFFFFFFFFu, my_asm != 0u);
    bool has_setjmp = __any_sync(0xFFFFFFFFu, my_sj != 0u);
    __syncwarp();

    // Step 0b: mark branch targets (bit 0) & loop-bucket bitmask
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = uint32_t(ops[i].imm);
            if (tgt < n) ops[tgt].flags |= 1u;
            if (!has_asm && !has_setjmp && tgt < i && i - tgt <= 2048u) {
                uint32_t b0 = tgt >> 6;
                uint32_t b1 = i >> 6;
                if (b1 >= 2048u) b1 = 2047u;
                for (uint32_t b = b0; b <= b1; b++) {
                    atomicOr(&ws.loop_bits[b >> 5], 1u << (b & 31u));
                }
            }
        }
    }
    __syncwarp();
    if (has_asm) return;

    // Step 1: L1-tiled chunk-parallel Peephole Push/Pop & Assignment Fusion + Compare-Branch Fusion
    uint32_t tile_stride = (n < 256u) ? n : (32u * 256u);
    uint32_t lane_chunk  = (n < 256u) ? n : 256u;
    for (uint32_t tbase = 0u; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0u) continue;
            if ((ops[i].flags & 0x08u) != 0u) continue;
            if (op != IR_PUSH && op != IR_LEA && op != IR_ADD_RI64 && op != IR_SUB_RI64 && op != IR_MOV_RR64 &&
                op != IR_CMP_RR64 && op != IR_CMP_RR32 && op != IR_CMP_RI64 && op != IR_CMP_RI32 &&
                op != IR_TEST_RR64 && op != IR_TEST_RR32 && op != IR_MOV_MR64 &&
                op != IR_MOVSXD_RM && op != IR_MOVSXD_RR && op != IR_MOVSX_RM8 && op != IR_MOVSX_RM16 &&
                op != IR_MOVZX_RM8 && op != IR_MOVZX_RM16 && op != IR_SETCC && op != IR_MOV_RI64) continue;

            // 1E: Call-arg spill elimination (`str x0, [x29, #-s]; ldr rd, [x29, #-s]` -> `mov rd, x0` or NOP)
            if (op == IR_MOV_MR64 && ops[i].r1 == RBP && ops[i].r2 == RAX && (ops[i].flags & 0x40u) &&
                i + 1u < c_e && !ir_is_tgt(ops, i+1u) &&
                ops[i+1u].op == IR_MOV_RM64 && ops[i+1u].r2 == RBP && ops[i+1u].imm == ops[i].imm &&
                (ops[i+1u].flags & 0x40u)) {
                uint8_t rd = ops[i+1u].r1;
                ops[i].op = IR_NOP;
                if (rd == RAX || (IsArm64 && rd == uint8_t(0x40u | 0u))) {
                    ops[i+1u].op = IR_NOP;
                } else {
                    ops[i+1u] = IrOp{IR_MOV_RR64, rd, RAX, 0u, 0u, 0ull};
                }
                continue;
            }

            // 1A: Eliminate no-op add/sub/mov, redundant sxtw, & fold ADD_RI64 RAX, d1 + MOV_RM* RAX, RAX, d2
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && ops[i].imm == 0ull) {
                ops[i].op = IR_NOP; continue;
            }
            if (i + 1u < c_e && !ir_is_tgt(ops, i+1u) &&
                ops[i+1u].op == IR_MOVSXD_RR && ops[i+1u].r1 == RAX && ops[i+1u].r2 == RAX) {
                bool already_sext32 =
                    (((op == IR_MOVSXD_RM || op == IR_MOVSXD_RR || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                       op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) && ops[i].r1 == RAX) ||
                     (op == IR_SETCC && ops[i].r2 == RAX) ||
                     (op == IR_MOV_RI64 && ops[i].r1 == RAX &&
                      int64_t(ops[i].imm) >= -2147483648ll && int64_t(ops[i].imm) <= 2147483647ll));
                if (already_sext32) {
                    ops[i+1u].op = IR_NOP;
                }
            }
            if (op == IR_ADD_RI64 && ops[i].r1 == RAX && i + 1u < c_e && !ir_is_tgt(ops, i+1u)) {
                uint8_t n_op = ops[i+1u].op;
                if ((n_op >= IR_MOV_RM64 && n_op <= IR_MOVZX_RM16) &&
                    ops[i+1u].r1 == RAX && ops[i+1u].r2 == RAX && (ops[i+1u].flags & 0x30u) == 0u) {
                    int64_t sum = int64_t(ops[i].imm) + int64_t(ops[i+1u].imm);
                    if (sum >= -2147483648ll && sum <= 2147483647ll) {
                        ops[i].op = IR_NOP;
                        ops[i+1u].imm = uint64_t(sum);
                        continue;
                    }
                }
            }
            if (op == IR_MOV_RR64 && ops[i].r1 == ops[i].r2) {
                ops[i].op = IR_NOP; continue;
            }

            // 1B: Direct local assignment fusion (accepts POP RCX or POP R10!)
            if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4u < c_e &&
                !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) && !ir_is_tgt(ops, i+4u) &&
                ops[i+1u].op == IR_PUSH && ops[i+1u].r1 == RAX &&
                ops[i+3u].op == IR_POP  && (ops[i+3u].r1 == RCX || ops[i+3u].r1 == R10) &&
                (ops[i+4u].op == IR_MOV_MR64 || ops[i+4u].op == IR_MOV_MR32 || ops[i+4u].op == IR_MOV_MR16 || ops[i+4u].op == IR_MOV_MR8) &&
                (ops[i+4u].flags & 0x30u) == 0u &&
                ops[i+4u].r1 == ops[i+3u].r1 && ops[i+4u].r2 == RAX && ops[i+4u].imm == 0ull)
            {
                uint8_t mid = ops[i+2u].op;
                bool safe_mid = (mid == IR_MOV_RI64 || mid == IR_MOV_RI32 || mid == IR_MOV_RM64 ||
                                 mid == IR_MOV_RM32 || mid == IR_MOVSXD_RM || mid == IR_MOVZX_RM8 ||
                                 mid == IR_MOVSX_RM8 || mid == IR_MOVZX_RM16 || mid == IR_MOVSX_RM16 ||
                                 mid == IR_LEA || mid == IR_LEA_RIP_RELOC || mid == IR_MOV_RIP_GOT || mid == IR_MOV_SYM_32S);
                if (safe_mid && ops[i+2u].r1 == RAX) {
                    uint64_t disp = ops[i].imm;
                    ops[i].op = IR_NOP;
                    ops[i+1u].op = IR_NOP;
                    ops[i+3u].op = IR_NOP;
                    ops[i+4u].r1 = RBP;
                    ops[i+4u].imm = disp;
                    continue;
                }
            }

            // 1C: Binary push/pop elimination + immediate-RHS ALU fusion
            if (op == IR_PUSH && ops[i].r1 == RAX && i + 3u < c_e &&
                !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) &&
                ops[i+2u].op == IR_POP && ops[i+2u].r1 == RCX)
            {
                uint8_t m = ops[i+1u].op;
                bool simple_load = (m == IR_MOV_RI64 || m == IR_MOV_RI32 ||
                                    ((m == IR_MOV_RM64 || m == IR_MOV_RM32 || m == IR_MOVSXD_RM ||
                                      m == IR_MOVSX_RM8 || m == IR_MOVZX_RM8 || m == IR_MOVSX_RM16 || m == IR_MOVZX_RM16) &&
                                     ops[i+1u].r2 == RBP && (ops[i+1u].flags & 0x30u) == 0u));
                uint8_t alu = ops[i+3u].op;
                if (simple_load && ops[i+1u].r1 == RAX) {
                    uint8_t fl3 = ops[i+3u].flags;
                    ops[i] = IrOp{IR_MOV_RR64, RCX, RAX, ops[i].flags, 0u, 0ull};
                    ops[i+2u].op = IR_NOP;
                    if ((m == IR_MOV_RI64 || m == IR_MOV_RI32) &&
                        int64_t(ops[i+1u].imm) >= -2147483648ll && int64_t(ops[i+1u].imm) <= 2147483647ll) {
                        uint64_t imm = ops[i+1u].imm;
                        if (alu == IR_CMP_RR64 && ops[i+3u].r1 == RCX && ops[i+3u].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_CMP_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_CMP_RR32 && ops[i+3u].r1 == RCX && ops[i+3u].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_CMP_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_ADD_RR64 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_ADD_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_AND_RR64 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_AND_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_OR_RR64 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_OR_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_XOR_RR64 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_XOR_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_IMUL_RR64 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_IMUL_RRI64, RAX, RAX, fl3, 0u, imm};
                        } else if (alu == IR_SUB_RR64 && ops[i+3u].r1 == RCX && ops[i+3u].r2 == RAX &&
                                   i + 4u < c_e && !ir_is_tgt(ops, i+4u) && ops[i+4u].op == IR_MOV_RR64 &&
                                   ops[i+4u].r1 == RAX && ops[i+4u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP; ops[i+4u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_SUB_RI64, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_ADD_RR32 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_ADD_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_AND_RR32 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_AND_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_OR_RR32 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_OR_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_XOR_RR32 && ops[i+3u].r1 == RAX && ops[i+3u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_XOR_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (alu == IR_SUB_RR32 && ops[i+3u].r1 == RCX && ops[i+3u].r2 == RAX &&
                                   i + 4u < c_e && !ir_is_tgt(ops, i+4u) && ops[i+4u].op == IR_MOV_RR32 &&
                                   ops[i+4u].r1 == RAX && ops[i+4u].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP; ops[i+4u].op = IR_NOP;
                            ops[i+3u] = IrOp{IR_SUB_RI32, RAX, 0u, fl3, 0u, imm};
                        } else if (imm < 64ull && alu == IR_MOV_RR64 && ops[i+3u].r1 == RDX && ops[i+3u].r2 == RAX &&
                                   i + 6u < c_e && !ir_is_tgt(ops, i+4u) && !ir_is_tgt(ops, i+5u) && !ir_is_tgt(ops, i+6u) &&
                                   ops[i+4u].op == IR_MOV_RR64 && ops[i+4u].r1 == RAX && ops[i+4u].r2 == RCX &&
                                   ops[i+5u].op == IR_MOV_RR64 && ops[i+5u].r1 == RCX && ops[i+5u].r2 == RDX &&
                                   (ops[i+6u].op == IR_SHL_CL64 || ops[i+6u].op == IR_SHR_CL64 || ops[i+6u].op == IR_SAR_CL64) &&
                                   ops[i+6u].r1 == RAX) {
                            uint8_t sh_op = (ops[i+6u].op == IR_SHL_CL64) ? IR_SHL_I64 :
                                            (ops[i+6u].op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64;
                            uint8_t fl6 = ops[i+6u].flags;
                            ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                            ops[i+3u].op = IR_NOP; ops[i+4u].op = IR_NOP; ops[i+5u].op = IR_NOP;
                            ops[i+6u] = IrOp{sh_op, RAX, uint8_t(imm), fl6, 0u, 0ull};
                        }
                    }
                    continue;
                }
            }

            // 1C-gen: General 1..4 pure-op push/pop elimination (PUSH RAX; <pure>; POP RCX/R10 -> MOV RCX/R10, RAX; <pure>)
            if (op == IR_PUSH && ops[i].r1 == RAX) {
                uint32_t lim = (i + 5u < c_e) ? (i + 5u) : (c_e - 1u);
                for (uint32_t p = i + 1u; p <= lim; p++) {
                    if (ir_is_tgt(ops, p)) break;
                    if (ops[p].op == IR_POP && (ops[p].r1 == RCX || ops[p].r1 == R10)) {
                        uint8_t dst = ops[p].r1;
                        bool pure = (p > i + 1u);
                        for (uint32_t k = i + 1u; k < p; k++) {
                            if (!ir_is_pure_no_dst(ops[k], dst)) { pure = false; break; }
                        }
                        if (pure) {
                            ops[i] = IrOp{IR_MOV_RR64, dst, RAX, ops[i].flags, 0u, 0ull};
                            ops[p].op = IR_NOP;
                        }
                        break;
                    }
                }
            }

            // 1D: Compare/Test + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops!)
            if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32 ||
                 op == IR_TEST_RR64 || op == IR_TEST_RR32) &&
                i + 3u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) &&
                ops[i+1u].op == IR_SETCC && ops[i+1u].r2 == RAX &&
                ops[i+2u].op == IR_TEST_RR64 && ops[i+2u].r1 == RAX && ops[i+2u].r2 == RAX &&
                ops[i+3u].op == IR_JCC && (ops[i+3u].r1 == CC_E || ops[i+3u].r1 == CC_NE))
            {
                uint8_t cc = ops[i+1u].r1;
                if (ops[i+3u].r1 == CC_E) cc ^= 1u;
                ops[i].flags |= 4u;
                ops[i+1u].op = IR_NOP;
                ops[i+2u].op = IR_NOP;
                ops[i+3u].r1 = cc;
                continue;
            }
        }
    }
    __syncwarp();
    if (has_setjmp) return;

    // Step 2A: Collect candidates & stack LEAs into threadgroup hash table
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
        int32_t d = int32_t(int64_t(o.imm));
        if (d >= 0) continue;
        uint8_t req_k = 0u;
        int32_t lea_sp = 0;
        if (op == IR_LEA && o.r2 == RBP) {
            req_k = 255u;
            lea_sp = o.aux ? int32_t(o.aux) : 1024;
        } else if ((o.flags & 0x40u) != 0u &&
                   (((op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 ||
                      op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                      op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) ||
                    ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                      op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP))) req_k = 255u;
        else if (op == IR_MOV_RM64 && o.r2 == RBP) req_k = 1u;
        else if (op == IR_MOV_MR64 && o.r1 == RBP) req_k = 1u;
        else if (op == IR_MOVSXD_RM && o.r2 == RBP) req_k = 2u;
        else if (op == IR_MOV_RM32 && o.r2 == RBP) req_k = 3u;
        else if (op == IR_MOV_MR32 && o.r1 == RBP) req_k = 4u;
        else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                  op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) req_k = 255u;
        else if ((op == IR_MOV_MR8 || op == IR_MOV_MR16 || op == IR_MOVSD_MX || op == IR_MOVSS_MX) &&
                 o.r1 == RBP) req_k = 255u;
        else continue;

        int slot = ir_ht_find_or_add(ws, d, lea_sp == 0);
        if (lea_sp > 0) {
            if (slot >= 0) {
                int32_t cur_sp = atomic_load_explicit((threadgroup atomic_int*)&ws.ht_lea_span[slot], memory_order_relaxed);
                if (cur_sp < lea_sp) atomicMax(&ws.ht_lea_span[slot], lea_sp);
                uint32_t cur_st = atomic_load_explicit((threadgroup atomic_uint*)&ws.ht_state[slot], memory_order_relaxed);
                if ((cur_st >> 24) != 255u) atomicOr(&ws.ht_state[slot], 255u << 24);
            } else {
                uint32_t nl = atomic_load_explicit((threadgroup atomic_uint*)&ws.n_leas, memory_order_relaxed);
                bool dup = false;
                for (uint32_t l = 0u; l < nl && l < 128u; l++) {
                    if (ws.lea_disp[l] == d && ws.lea_span[l] >= lea_sp) { dup = true; break; }
                }
                if (!dup) {
                    uint32_t li = atomicAdd(&ws.n_leas, 1u);
                    if (li < 128u) { ws.lea_disp[li] = d; ws.lea_span[li] = lea_sp; }
                    else atomic_store_explicit((threadgroup atomic_uint*)&ws.lea_ovf, 1u, memory_order_relaxed);
                }
            }
            continue;
        }
        if (slot < 0) continue;
        uint32_t b = i >> 6;
        uint32_t w = (b < 2048u && (ws.loop_bits[b >> 5] & (1u << (b & 31u)))) ? 8u : 1u;
        uint32_t old = atomic_load_explicit((threadgroup atomic_uint*)&ws.ht_state[slot], memory_order_relaxed);
        while (true) {
            uint8_t cur_k = uint8_t(old >> 24);
            uint32_t cur_u = old & 0x00FFFFFFu;
            uint8_t new_k = cur_k;
            if (cur_k == 255u || req_k == 255u) new_k = 255u;
            else if (cur_k == 0u) new_k = req_k;
            else if (cur_k == 4u && (req_k == 2u || req_k == 3u)) new_k = req_k;
            else if (req_k == 4u && (cur_k == 2u || cur_k == 3u)) new_k = cur_k;
            else if (cur_k != req_k) new_k = 255u;
            uint32_t new_u = (new_k == 255u) ? 0u : ((cur_u + w > 65000u) ? 65000u : (cur_u + w));
            uint32_t nv = (uint32_t(new_k) << 24) | new_u;
            if (nv == old) break;
            uint32_t prev = atomicCAS(&ws.ht_state[slot], old, nv);
            if (prev == old) break;
            old = prev;
        }
    }
    __syncwarp();

    // Step 2B: Compact unique deduplicated LEAs & invalidate overlapping slots
    if (ws.lea_ovf == 0u) {
        for (uint32_t s = lane; s < 256u; s += 32u) {
            int32_t sp = ws.ht_lea_span[s];
            if (sp > 0) {
                uint32_t li = atomicAdd(&ws.n_leas, 1u);
                if (li < 128u) {
                    ws.lea_disp[li] = ws.ht_disp[s];
                    ws.lea_span[li] = sp;
                } else {
                    atomic_store_explicit((threadgroup atomic_uint*)&ws.lea_ovf, 1u, memory_order_relaxed);
                }
            }
        }
        __syncwarp();
        if (ws.lea_ovf == 0u) {
            uint32_t nleas = ws.n_leas;
            if (nleas > 0u) {
                for (uint32_t s = lane; s < 256u; s += 32u) {
                    int32_t cd = ws.ht_disp[s];
                    if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
                        for (uint32_t l = 0u; l < nleas; l++) {
                            if (cd < ws.lea_disp[l] + ws.lea_span[l] && cd + 8 > ws.lea_disp[l]) {
                                ws.ht_state[s] = (255u << 24);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if (ws.lea_ovf != 0u) {
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            if (o.op == IR_LEA && o.r2 == RBP) {
                int32_t bd = int32_t(int64_t(o.imm));
                if (bd < 0) {
                    int32_t span = o.aux ? int32_t(o.aux) : 1024;
                    for (uint32_t s = 0u; s < 256u; s++) {
                        int32_t cd = ws.ht_disp[s];
                        if (cd < 0 && cd < bd + span && cd + 8 > bd) {
                            atomicOr(&ws.ht_state[s], 255u << 24);
                        }
                    }
                }
            }
        }
    }
    __syncwarp();

    // Step 2C: Pick hottest eligible locals (x86-64: 5 regs RBX,R12..R15; ARM64: 9 regs x19..x27)
    constexpr int MAX_PROM = IsArm64 ? 9 : 5;
    int32_t prom_disp[9];
    uint8_t prom_kind[9];
    int nprom = 0;

    for (int r = 0; r < MAX_PROM; r++) {
        uint32_t best_u = 2u;
        int32_t  best_s = -1;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            if (ws.ht_disp[s] < 0) {
                uint32_t st = ws.ht_state[s];
                uint8_t k = uint8_t(st >> 24);
                uint32_t u = st & 0x00FFFFFFu;
                if (k >= 1u && k <= 3u && u > best_u) {
                    best_u = u;
                    best_s = int32_t(s);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, best_u, off);
            int32_t  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (os >= 0 && (best_s < 0 || ou > best_u || (ou == best_u && os < best_s))) {
                best_u = ou;
                best_s = os;
            }
        }
        if (best_s < 0) break;
        prom_disp[nprom] = ws.ht_disp[best_s];
        prom_kind[nprom] = uint8_t(ws.ht_state[best_s] >> 24);
        if (lane == 0u) ws.ht_state[best_s] = (254u << 24);
        __syncwarp();
        nprom++;
    }
    if (nprom == 0) return;

    uint32_t used_mask = 0u;
    if (lane == 0u) {
        for (uint32_t i = 0u; i < 8u && i < n; i++) {
            if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                uint32_t orig_frame = uint32_t(ops[i].imm);
                uint32_t save_bytes = (uint32_t(nprom) * 8u + 15u) & ~15u;
                ops[i].imm = uint64_t(orig_frame + save_bytes);
                fm.callee_save_base = -int32_t(orig_frame + 8u);
                used_mask = (1u << nprom) - 1u;
                fm.used_callee_mask = uint16_t(used_mask);
                break;
            }
        }
    }
    used_mask = __shfl_sync(0xFFFFFFFFu, used_mask, 0);
    if (used_mask == 0u) return;

    // Step 2D: Rewrite promoted local accesses
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if ((o.flags & 0x30u) != 0u) continue;
        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
            int32_t d = int32_t(int64_t(o.imm));
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = IR_CALLEE_REGS_ALL[r];
                    if (op == IR_MOV_RM64 || (op == IR_MOVSXD_RM && prom_kind[r] == 2u))
                        ops[i] = IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0u, 0ull};
                    else if (op == IR_MOVSXD_RM) ops[i] = IrOp{IR_MOVSXD_RR, o.r1, preg, o.flags, 0u, 0ull};
                    else ops[i] = IrOp{IR_MOV_RR32, o.r1, preg, o.flags, 0u, 0ull};
                    break;
                }
            }
        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
            int32_t d = int32_t(int64_t(o.imm));
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = IR_CALLEE_REGS_ALL[r];
                    if (op == IR_MOV_MR64) ops[i] = IrOp{IR_MOV_RR64, preg, o.r2, o.flags, 0u, 0ull};
                    else if (prom_kind[r] == 2u) ops[i] = IrOp{IR_MOVSXD_RR, preg, o.r2, o.flags, 0u, 0ull};
                    else ops[i] = IrOp{IR_MOV_RR32, preg, o.r2, o.flags, 0u, 0ull};
                    break;
                }
            }
        }
    }
    __syncwarp();

    // Step 3: Post-RegAlloc Peephole Pass
    for (uint32_t tbase = 0u; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0u) continue;
            if ((ops[i].flags & 0x08u) != 0u) continue;
            if (op != IR_MOV_RR64 && op != IR_MOV_RR32 && op != IR_MOVSXD_RR && op != IR_JMP && op != IR_TEST_RR64) continue;

            // 3F: Eliminate trivial fallthrough JMP (over NOPs only; never touch jump-table slots r1!=0!)
            if (op == IR_JMP) {
                if (ops[i].r1 != 0u) continue;
                uint32_t tgt = uint32_t(ops[i].imm);
                if (tgt > i && tgt <= i + 8u && tgt < n) {
                    bool all_nop = true;
                    for (uint32_t k = i + 1u; k < tgt; k++) {
                        if (ops[k].op != IR_NOP) { all_nop = false; break; }
                    }
                    if (all_nop) ops[i].op = IR_NOP;
                }
                continue;
            }

            // 3B2 (ARM64): TEST_RR64 r, r + JCC CC_E/CC_NE -> CBZ/CBNZ r, tgt
            if (IsArm64 && op == IR_TEST_RR64 && ops[i].r1 == ops[i].r2 &&
                i + 1u < c_e && !ir_is_tgt(ops, i+1u) &&
                ops[i+1u].op == IR_JCC && (ops[i+1u].r1 == CC_E || ops[i+1u].r1 == CC_NE) &&
                (ops[i+1u].flags & 0x08u) == 0u) {
                uint8_t r = ops[i].r1;
                ops[i].op = IR_NOP;
                ops[i+1u].r2 = r;
                ops[i+1u].flags |= 0x02u;
                continue;
            }
            if (IsArm64 && op == IR_MOV_RR64 && ops[i].r1 == RAX && ir_is_prom_reg(ops[i].r2) &&
                i + 2u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) &&
                ops[i+1u].op == IR_TEST_RR64 && ops[i+1u].r1 == RAX && ops[i+1u].r2 == RAX &&
                ops[i+2u].op == IR_JCC && (ops[i+2u].r1 == CC_E || ops[i+2u].r1 == CC_NE) &&
                (ops[i+2u].flags & 0x08u) == 0u) {
                uint8_t p = ops[i].r2;
                ops[i].op = IR_NOP;
                ops[i+1u].op = IR_NOP;
                ops[i+2u].r2 = p;
                ops[i+2u].flags |= 0x02u;
                continue;
            }

            // 3A0-store: Direct field/deref store for promoted pointers (`p->field = simple` / `*p = simple`)
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && ir_is_prom_reg(ops[i].r2)) {
                uint8_t p = ops[i].r2;
                if (i + 4u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) && !ir_is_tgt(ops, i+4u) &&
                    ops[i+1u].op == IR_ADD_RI64 && ops[i+1u].r1 == RAX &&
                    ops[i+2u].op == IR_MOV_RR64 && ops[i+2u].r1 == R10 && ops[i+2u].r2 == RAX &&
                    ir_is_simple_rax_load(ops[i+3u], R10) &&
                    (ops[i+4u].op == IR_MOV_MR64 || ops[i+4u].op == IR_MOV_MR32 || ops[i+4u].op == IR_MOV_MR16 || ops[i+4u].op == IR_MOV_MR8) &&
                    ops[i+4u].r1 == R10 && ops[i+4u].r2 == RAX && ops[i+4u].imm == 0ull && (ops[i+4u].flags & 0x30u) == 0u) {
                    int64_t off = int64_t(ops[i+1u].imm);
                    if (off >= -2147483648ll && off <= 2147483647ll) {
                        ops[i].op = IR_NOP;
                        ops[i+1u].op = IR_NOP;
                        ops[i+2u].op = IR_NOP;
                        ops[i+4u].r1 = p;
                        ops[i+4u].imm = uint64_t(off);
                        continue;
                    }
                }
                if (i + 3u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) &&
                    ops[i+1u].op == IR_MOV_RR64 && ops[i+1u].r1 == R10 && ops[i+1u].r2 == RAX &&
                    ir_is_simple_rax_load(ops[i+2u], R10) &&
                    (ops[i+3u].op == IR_MOV_MR64 || ops[i+3u].op == IR_MOV_MR32 || ops[i+3u].op == IR_MOV_MR16 || ops[i+3u].op == IR_MOV_MR8) &&
                    ops[i+3u].r1 == R10 && ops[i+3u].r2 == RAX && ops[i+3u].imm == 0ull && (ops[i+3u].flags & 0x30u) == 0u) {
                    ops[i].op = IR_NOP;
                    ops[i+1u].op = IR_NOP;
                    ops[i+3u].r1 = p;
                    ops[i+3u].imm = 0ull;
                    continue;
                }
            }

            // 3A0: Base+offset fusion for promoted pointers (`mov rax, p; ldr rax, [rax, d]` -> `ldr rax, [p, d]`)
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && ir_is_prom_reg(ops[i].r2) &&
                i + 1u < c_e && !ir_is_tgt(ops, i+1u)) {
                uint8_t n_op = ops[i+1u].op;
                if ((n_op >= IR_MOV_RM64 && n_op <= IR_MOVZX_RM16) &&
                    ops[i+1u].r1 == RAX && ops[i+1u].r2 == RAX && (ops[i+1u].flags & 0x30u) == 0u) {
                    ops[i].op = IR_NOP;
                    ops[i+1u].r2 = ops[i].r2;
                    continue;
                }
            }

            // 3A: Store-reload / copy-back elimination
            if (i + 1u < c_e && !ir_is_tgt(ops, i+1u) &&
                ((op == IR_MOV_RR64 && ops[i+1u].op == IR_MOV_RR64) ||
                 (op == IR_MOV_RR32 && ops[i+1u].op == IR_MOV_RR32)) &&
                ops[i].r1 == ops[i+1u].r2 && ops[i].r2 == ops[i+1u].r1) {
                ops[i+1u].op = IR_NOP;
                continue;
            }

            // 3B: `MOV RAX, p; CMP_RI64/32 RAX, imm` (flags&4) -> `CMP_RI p, imm`
            if (ir_is_load_from_prom(ops[i]) && i + 1u < c_e && !ir_is_tgt(ops, i+1u) &&
                (ops[i+1u].op == IR_CMP_RI64 || ops[i+1u].op == IR_CMP_RI32) &&
                ops[i+1u].r1 == RAX && (ops[i+1u].flags & 4u)) {
                uint8_t p = ops[i].r2;
                ops[i].op = IR_NOP;
                ops[i+1u].r1 = p;
                continue;
            }

            // 3C/3D: Promoted-register binary compare/ALU fusion
            if (ir_is_load_from_prom(ops[i]) && i + 4u < c_e &&
                !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) && !ir_is_tgt(ops, i+3u) && !ir_is_tgt(ops, i+4u) &&
                ops[i+1u].op == IR_MOV_RR64 && ops[i+1u].r1 == RCX && ops[i+1u].r2 == RAX &&
                ir_is_load_from_prom(ops[i+2u]) && ops[i+3u].op == IR_NOP) {
                uint8_t p1 = ops[i].r2;
                uint8_t p2 = ops[i+2u].r2;
                uint8_t op4 = ops[i+4u].op;
                if ((op4 == IR_CMP_RR64 || op4 == IR_CMP_RR32) &&
                    ops[i+4u].r1 == RCX && ops[i+4u].r2 == RAX && (ops[i+4u].flags & 4u)) {
                    ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP; ops[i+2u].op = IR_NOP;
                    ops[i+4u].r1 = p1; ops[i+4u].r2 = p2;
                    continue;
                }
                if ((op4 == IR_ADD_RR64 || op4 == IR_ADD_RR32 || op4 == IR_AND_RR64 || op4 == IR_AND_RR32 ||
                     op4 == IR_OR_RR64  || op4 == IR_OR_RR32  || op4 == IR_XOR_RR64 || op4 == IR_XOR_RR32 ||
                     op4 == IR_IMUL_RR64 || op4 == IR_IMUL_RR32) &&
                    ops[i+4u].r1 == RAX && ops[i+4u].r2 == RCX) {
                    ops[i].op = IR_NOP; ops[i+1u].op = IR_NOP;
                    ops[i+4u].r2 = p1;
                    continue;
                }
                if (i + 5u < c_e && !ir_is_tgt(ops, i+5u) &&
                    ((op4 == IR_SUB_RR64 && ops[i+5u].op == IR_MOV_RR64) ||
                     (op4 == IR_SUB_RR32 && ops[i+5u].op == IR_MOV_RR32)) &&
                    ops[i+4u].r1 == RCX && ops[i+4u].r2 == RAX &&
                    ops[i+5u].r1 == RAX && ops[i+5u].r2 == RCX) {
                    ops[i+1u].op = IR_NOP; ops[i+2u].op = IR_NOP; ops[i+5u].op = IR_NOP;
                    ops[i+4u].r1 = RAX; ops[i+4u].r2 = p2;
                    continue;
                }
            }

            // 3E: Direct in-place promoted-register update (64-bit & 32-bit int/uint)
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && ir_is_prom_reg(ops[i].r2) &&
                i + 2u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) &&
                (ops[i+1u].op == IR_ADD_RI64 || ops[i+1u].op == IR_SUB_RI64) && ops[i+1u].r1 == RAX &&
                ops[i+2u].op == IR_MOV_RR64 && ops[i+2u].r1 == ops[i].r2 && ops[i+2u].r2 == RAX) {
                uint8_t p = ops[i].r2;
                uint8_t aop = ops[i+1u].op;
                uint64_t imm = ops[i+1u].imm;
                ops[i]   = IrOp{aop, p, 0u, ops[i].flags, 0u, imm};
                ops[i+1u] = IrOp{IR_MOV_RR64, RAX, p, 0u, 0u, 0ull};
                ops[i+2u].op = IR_NOP;
                continue;
            }
            if ((op == IR_MOVSXD_RR || op == IR_MOV_RR32) && ops[i].r1 == RAX && ir_is_prom_reg(ops[i].r2) &&
                i + 2u < c_e && !ir_is_tgt(ops, i+1u) && !ir_is_tgt(ops, i+2u) &&
                (ops[i+1u].op == IR_ADD_RI64 || ops[i+1u].op == IR_SUB_RI64) && ops[i+1u].r1 == RAX &&
                (ops[i+2u].op == op) && ops[i+2u].r1 == ops[i].r2 && ops[i+2u].r2 == RAX) {
                uint8_t p = ops[i].r2;
                uint8_t aop = (ops[i+1u].op == IR_ADD_RI64) ? IR_ADD_RI32 : IR_SUB_RI32;
                uint64_t imm = ops[i+1u].imm;
                ops[i]    = IrOp{aop, p, 0u, ops[i].flags, 0u, imm};
                ops[i+1u] = IrOp{op, p, p, 0u, 0u, 0ull};
                ops[i+2u] = IrOp{IR_MOV_RR64, RAX, p, 0u, 0u, 0ull};
                continue;
            }
        }
    }
    __syncwarp();
}

// ============================================================
// Kernel D3: 32-Lane SIMDgroup-Cooperative x86-64 Lowering
// ============================================================
GPUCC_NOINLINE void emit_one_ir_op(IrOp o, IrFuncMeta fm, thread X64Asm& a) {
    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_INLINE_ASM:
        case IR_CLABEL: break;
        case IR_RAW_BYTES:
            for (uint8_t k = 0u; k < o.r1; k++) a.emit8(uint8_t(o.imm >> (k * 8u)));
            break;
        case IR_UD2: a.ud2(); break;
        case IR_RET: a.ret(); break;
        case IR_LEAVE:
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 5; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mov_rm64(IR_CALLEE_REGS[r], RBP, fm.callee_save_base - slot * 8);
                        slot++;
                    }
                }
            }
            a.leave();
            break;
        case IR_PROLOGUE_SUB_RSP:
            if (o.imm != 0ull) {
                a.rex(true, 0u, 0u, RSP); a.emit8(0x81); a.modrm(3u, 5u, RSP); a.emit32(uint32_t(o.imm));
            }
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 5; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mov_mr64(RBP, fm.callee_save_base - slot * 8, IR_CALLEE_REGS[r]);
                        slot++;
                    }
                }
            }
            break;
        case IR_PUSH: a.push(o.r1); break;
        case IR_POP:  a.pop(o.r1); break;
        case IR_MOV_RR64: a.mov_rr64(o.r1, o.r2); break;
        case IR_MOV_RR32: a.mov_rr32(o.r1, o.r2); break;
        case IR_MOV_RI64: a.mov_ri64(o.r1, o.imm); break;
        case IR_MOV_RI32: a.mov_ri32(o.r1, uint32_t(o.imm)); break;
        case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm64(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm32(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsxd_rm(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm8(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm8(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm16(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm16(o.r1, o.r2, int32_t(int64_t(o.imm))); break; }
        case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr64(o.r1, int32_t(int64_t(o.imm)), o.r2); break; }
        case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr32(o.r1, int32_t(int64_t(o.imm)), o.r2); break; }
        case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr16(o.r1, int32_t(int64_t(o.imm)), o.r2); break; }
        case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr8(o.r1,  int32_t(int64_t(o.imm)), o.r2); break; }
        case IR_MOVSX_RR8:  a.movsx_rr8(o.r1, o.r2); break;
        case IR_MOVZX_RR8:  a.movzx_rr8(o.r1, o.r2); break;
        case IR_MOVSX_RR16: a.movsx_rr16(o.r1, o.r2); break;
        case IR_MOVZX_RR16: a.movzx_rr16(o.r1, o.r2); break;
        case IR_MOVSXD_RR:  a.movsxd_rr(o.r1, o.r2); break;
        case IR_LEA:        a.lea(o.r1, o.r2, int32_t(int64_t(o.imm))); break;
        case IR_LEA_RIP_RELOC: a.lea_rip_reloc(o.r1, uint32_t(o.imm), int32_t(o.aux), o.r2); break;
        case IR_MOV_RIP_GOT:   a.mov_rip_got(o.r1, uint32_t(o.imm)); break;
        case IR_MOV_SYM_32S:   a.mov_sym_32s(o.r1, uint32_t(o.imm)); break;
        case IR_ADD_RR64: a.add_rr64(o.r1, o.r2); break;
        case IR_SUB_RR64: a.sub_rr64(o.r1, o.r2); break;
        case IR_AND_RR64: a.and_rr64(o.r1, o.r2); break;
        case IR_OR_RR64:  a.or_rr64(o.r1, o.r2); break;
        case IR_XOR_RR64: a.xor_rr64(o.r1, o.r2); break;
        case IR_CMP_RR64: a.cmp_rr64(o.r1, o.r2); break;
        case IR_TEST_RR64: a.test_rr64(o.r1, o.r2); break;
        case IR_ADD_RR32: a.add_rr32(o.r1, o.r2); break;
        case IR_SUB_RR32: a.sub_rr32(o.r1, o.r2); break;
        case IR_AND_RR32: a.and_rr32(o.r1, o.r2); break;
        case IR_OR_RR32:  a.or_rr32(o.r1, o.r2); break;
        case IR_XOR_RR32: a.xor_rr32(o.r1, o.r2); break;
        case IR_CMP_RR32: a.cmp_rr32(o.r1, o.r2); break;
        case IR_TEST_RR32: a.test_rr32(o.r1, o.r2); break;
        case IR_ADD_RI64: a.add_ri64(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_OR_RI64:  a.or_ri64(o.r1,  int32_t(int64_t(o.imm))); break;
        case IR_AND_RI64: a.and_ri64(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_SUB_RI64: a.sub_ri64(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_XOR_RI64: a.xor_ri64(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_CMP_RI64: a.cmp_ri64(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_ADD_RI32: a.add_ri32(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_OR_RI32:  a.or_ri32(o.r1,  int32_t(int64_t(o.imm))); break;
        case IR_AND_RI32: a.and_ri32(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_SUB_RI32: a.sub_ri32(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_XOR_RI32: a.xor_ri32(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_CMP_RI32: a.cmp_ri32(o.r1, int32_t(int64_t(o.imm))); break;
        case IR_IMUL_RR64: a.imul_rr64(o.r1, o.r2); break;
        case IR_IMUL_RR32: a.imul_rr32(o.r1, o.r2); break;
        case IR_IMUL_RRI64: a.imul_rri64(o.r1, o.r2, int32_t(int64_t(o.imm))); break;
        case IR_CQO: a.cqo(); break;
        case IR_CDQ: a.cdq(); break;
        case IR_IDIV64: a.idiv64(o.r1); break;
        case IR_DIV64:  a.div64(o.r1); break;
        case IR_MUL64:  a.mul64(o.r1); break;
        case IR_IDIV32: a.idiv32(o.r1); break;
        case IR_DIV32:  a.div32(o.r1); break;
        case IR_NEG64:  a.neg64(o.r1); break;
        case IR_NOT64:  a.not64(o.r1); break;
        case IR_NEG32:  a.neg32(o.r1); break;
        case IR_NOT32:  a.not32(o.r1); break;
        case IR_SHL_CL64: a.shl_cl64(o.r1); break;
        case IR_SHR_CL64: a.shr_cl64(o.r1); break;
        case IR_SAR_CL64: a.sar_cl64(o.r1); break;
        case IR_SHL_CL32: a.shl_cl32(o.r1); break;
        case IR_SHR_CL32: a.shr_cl32(o.r1); break;
        case IR_SAR_CL32: a.sar_cl32(o.r1); break;
        case IR_SHL_I64:  a.shl_i64(o.r1, o.r2); break;
        case IR_SHR_I64:  a.shr_i64(o.r1, o.r2); break;
        case IR_SAR_I64:  a.sar_i64(o.r1, o.r2); break;
        case IR_SETCC:    a.setcc(o.r1, o.r2); break;
        case IR_JMP:      a.jmp_rel32(0); break;
        case IR_JCC:      a.jcc_rel32(o.r1, 0); break;
        case IR_JT_BR:    a.jt_br(); break;
        case IR_CALL_SYM: a.call_sym(uint32_t(o.imm)); break;
        case IR_CALL_R64: a.call_r64(o.r1); break;
        case IR_REP_MOVSB: a.rep_movsb(); break;
        case IR_REP_STOSB: a.rep_stosb(); break;
        case IR_BSWAP32:  a.bswap32(o.r1); break;
        case IR_BSWAP64:  a.bswap64(o.r1); break;
        case IR_BSR32:    a.bsr32(o.r1, o.r2); break;
        case IR_BSR64:    a.bsr64(o.r1, o.r2); break;
        case IR_BSF32:    a.bsf32(o.r1, o.r2); break;
        case IR_BSF64:    a.bsf64(o.r1, o.r2); break;
        case IR_POPCNT32: a.popcnt32(o.r1, o.r2); break;
        case IR_POPCNT64: a.popcnt64(o.r1, o.r2); break;
        case IR_MOVSD_RR: a.movsd_rr(o.r1, o.r2); break;
        case IR_MOVSS_RR: a.movss_rr(o.r1, o.r2); break;
        case IR_MOVSD_XM: a.movsd_xm(o.r1, o.r2, int32_t(int64_t(o.imm))); break;
        case IR_MOVSD_MX: a.movsd_mx(o.r1, int32_t(int64_t(o.imm)), o.r2); break;
        case IR_MOVSS_XM: a.movss_xm(o.r1, o.r2, int32_t(int64_t(o.imm))); break;
        case IR_MOVSS_MX: a.movss_mx(o.r1, int32_t(int64_t(o.imm)), o.r2); break;
        case IR_MOVQ_XR:  a.movq_xr(o.r1, o.r2); break;
        case IR_MOVQ_RX:  a.movq_rx(o.r1, o.r2); break;
        case IR_MOVD_XR:  a.movd_xr(o.r1, o.r2); break;
        case IR_MOVD_RX:  a.movd_rx(o.r1, o.r2); break;
        case IR_ADDSD:    a.addsd(o.r1, o.r2); break;
        case IR_SUBSD:    a.subsd(o.r1, o.r2); break;
        case IR_MULSD:    a.mulsd(o.r1, o.r2); break;
        case IR_DIVSD:    a.divsd(o.r1, o.r2); break;
        case IR_ADDSS:    a.addss(o.r1, o.r2); break;
        case IR_SUBSS:    a.subss(o.r1, o.r2); break;
        case IR_MULSS:    a.mulss(o.r1, o.r2); break;
        case IR_DIVSS:    a.divss(o.r1, o.r2); break;
        case IR_UCOMISD:  a.ucomisd(o.r1, o.r2); break;
        case IR_UCOMISS:  a.ucomiss(o.r1, o.r2); break;
        case IR_PXOR_XX:  a.pxor_xx(o.r1, o.r2); break;
        case IR_CVTSS2SD: a.cvtss2sd(o.r1, o.r2); break;
        case IR_CVTSD2SS: a.cvtsd2ss(o.r1, o.r2); break;
        case IR_CVTSI2SD64: a.cvtsi2sd64(o.r1, o.r2); break;
        case IR_CVTSI2SS64: a.cvtsi2ss64(o.r1, o.r2); break;
        case IR_CVTTSD2SI64: a.cvttsd2si64(o.r1, o.r2); break;
        case IR_CVTTSS2SI64: a.cvttss2si64(o.r1, o.r2); break;
    }
}

GPUCC_NOINLINE void lower_x86_warp(
    uint32_t jid,
    uint32_t lane,
    device FuncJob* d_jobs,
    device const IrOp* d_ir_arena,
    device const IrFuncMeta* d_meta,
    device uint32_t* d_ir_to_byte,
    device uint8_t* d_code_arena,
    device uint32_t* d_code_bump,
    uint32_t code_arena_cap,
    device RelocRec* d_reloc_arena,
    device uint32_t* d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    device FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 512u) return;
    if (((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) || (fj.func_flags & 64u)) {
        if (lane == 0u) { fj.code_len = 0u; fj.reloc_count = 0u; }
        return;
    }
    const IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    device const IrOp* ops = d_ir_arena + fm.ir_off;
    device uint32_t* ir_pos = d_ir_to_byte + fm.ir_off;

    uint32_t c_s = 0u, c_e = 0u;
    if (n < 128u) {
        if (lane == 0u) { c_s = 0u; c_e = n; }
    } else {
        uint32_t chunk = (n + 31u) >> 5;
        c_s = lane * chunk;
        c_e = (c_s + chunk < n) ? (c_s + chunk) : n;
    }

    // Pass 1A: Exact sizing per lane chunk (cap == 0 => zero writes)
    X64Asm sizer{nullptr, 0u, 0u, nullptr, 0u, 0u, false};
    for (uint32_t i = c_s; i < c_e; i++) emit_one_ir_op(ops[i], fm, sizer);
    uint32_t my_cb = sizer.pos;
    uint32_t my_rc = sizer.num_relocs;

    // Warp inclusive prefix sum (all 32 lanes execute uniformly)
    uint32_t inc_cb = simd_prefix_inclusive_sum(my_cb);
    uint32_t inc_rc = simd_prefix_inclusive_sum(my_rc);
    uint32_t my_code_off = inc_cb - my_cb;
    uint32_t my_rel_off  = inc_rc - my_rc;
    uint32_t tot_code    = __shfl_sync(0xFFFFFFFFu, inc_cb, 31);
    uint32_t tot_rel     = __shfl_sync(0xFFFFFFFFu, inc_rc, 31);

    uint32_t code_off = 0u, rel_off = 0u;
    if (lane == 0u) {
        code_off = atomicAdd(d_code_bump, (tot_code + 15u) & ~15u);
        rel_off  = atomicAdd(d_reloc_bump, tot_rel);
    }
    code_off = __shfl_sync(0xFFFFFFFFu, code_off, 0);
    rel_off  = __shfl_sync(0xFFFFFFFFu, rel_off, 0);
    if (code_off + tot_code > code_arena_cap || rel_off + tot_rel > reloc_arena_cap) {
        if (lane == 0u) fj.error_code = -99;
        return;
    }

    // Pass 1B: Parallel emit into disjoint slices
    X64Asm a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
    for (uint32_t i = c_s; i < c_e; i++) {
        ir_pos[i] = a.pos;
        emit_one_ir_op(ops[i], fm, a);
    }
    __syncwarp();

    // Pass 2: Parallel JMP / JCC patching
    X64Asm pa{d_code_arena + code_off, tot_code, tot_code, nullptr, 0u, 0u, false};
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt_ir = uint32_t(ops[i].imm);
            uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
            uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
            pa.patch_branch(disp_at, tgt_byte);
        }
    }
    __syncwarp();

    if (lane == 0u) {
        fj.code_off    = code_off;
        fj.code_len    = tot_code;
        fj.reloc_off   = rel_off;
        fj.reloc_count = tot_rel;
        fj.error_code  = 0;
    }
}
