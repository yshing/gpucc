#pragma once
#include "gpu_ir.metal.h"
#include "gpu_arm64_enc.metal.h"

// ============================================================
// ARM64 Lowering Backend (from Arch D 16B/op IR -> AArch64 Machine Code)
// Reuses opt_regalloc_warp directly!
// 32-lane SIMDgroup-cooperative 2-pass parallel lowering + branch patching.
// ============================================================

inline uint8_t a64_map_reg(uint8_t vr) {
    if (vr & A64_PHYS_TAG) return vr & 0x1Fu; // direct AAPCS64 arg/sret reg (x0..x8)
    switch (vr) {
        case RAX: return A64_X0;
        case RCX: return A64_X9;
        case RDX: return A64_X10;
        case RBX: return A64_X19;
        case RSP: return A64_SP;
        case RBP: return A64_FP;
        case RSI: return A64_X11;
        case RDI: return A64_X12;
        case R8:  return A64_X13;
        case R9:  return A64_X14;
        case R10: return A64_X15;
        case R11: return A64_X28;
        case R12: return A64_X20;
        case R13: return A64_X21;
        case R14: return A64_X22;
        case R15: return A64_X23;
        default:  return A64_X0;
    }
}

inline uint8_t a64_map_cc(uint8_t x86_cc, bool is_fp) {
    if (is_fp) {
        switch (x86_cc) {
            case CC_E:  return A64_EQ;
            case CC_NE: return A64_NE;
            case CC_P:  return A64_VS; // unordered (NaN)
            case CC_NP: return A64_VC; // ordered
            case CC_A:  return A64_GT; // ordered >
            case CC_AE: return A64_GE; // ordered >=
            case CC_B:  return A64_MI; // ordered <
            case CC_BE: return A64_LS; // ordered <=
            default:    return A64_EQ;
        }
    }
    switch (x86_cc) {
        case CC_O:  return A64_VS;
        case CC_NO: return A64_VC;
        case CC_B:  return A64_CC;
        case CC_AE: return A64_CS;
        case CC_E:  return A64_EQ;
        case CC_NE: return A64_NE;
        case CC_BE: return A64_LS;
        case CC_A:  return A64_HI;
        case CC_S:  return A64_MI;
        case CC_NS: return A64_PL;
        case CC_P:  return A64_VS;
        case CC_NP: return A64_VC;
        case CC_L:  return A64_LT;
        case CC_GE: return A64_GE;
        case CC_LE: return A64_LE;
        case CC_G:  return A64_GT;
        default:    return A64_EQ;
    }
}

GPUCC_NOINLINE void emit_one_arm64_op(IrOp o, IrFuncMeta fm, device const TuEnv& env, thread Arm64Asm& a) {
    bool is_fp_cc = (o.flags & 0x08u) != 0u;
    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_INLINE_ASM:
        case IR_CLABEL:
        case IR_CQO:
        case IR_CDQ:
        case IR_RAW_BYTES:
            break;
        case IR_UD2: a.brk(); break;
        case IR_RET: a.ret(); break;
        case IR_PROLOGUE_SUB_RSP:
            // Note: on ARM64, the 1st op of the function prologue is IR_PUSH RBP, followed by
            // IR_MOV_RR64 RBP, RSP, followed by IR_PROLOGUE_SUB_RSP.
            // We emit the AAPCS64 frame setup right inside IR_PUSH RBP? No — keep 1-to-1 clean:
            // IR_PROLOGUE_SUB_RSP allocates local stack + saves callee-saved regs (x19..x23).
            if (o.imm != 0ull) {
                uint64_t fsz = (o.imm + 15ull) & ~15ull;
                a.add_imm64(A64_SP, A64_SP, -int64_t(fsz));
            }
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 9; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mem_op(10u, a64_map_reg(IR_CALLEE_REGS_ALL[r]), A64_FP, fm.callee_save_base - slot * 8);
                        slot++;
                    }
                }
            }
            break;
        case IR_PUSH:
            // Detect function entry `push rbp` (handled specially via IR_MOV_RR64 RBP, RSP below!)
            if (o.r1 == RBP) {
                // stp x29, x30, [sp, #-32]! ; str x28, [sp, #16]
                a.emit32(0xA9BE7BFDu); // stp x29, x30, [sp, #-32]!
                a.emit32(0xF9000BFCu); // str x28, [sp, #16]
            } else {
                a.push16(a64_map_reg(o.r1));
            }
            break;
        case IR_POP:
            a.pop16(a64_map_reg(o.r1));
            break;
        case IR_LEAVE:
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 9; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mem_op(6u, a64_map_reg(IR_CALLEE_REGS_ALL[r]), A64_FP, fm.callee_save_base - slot * 8);
                        slot++;
                    }
                }
            }
            a.mov_rr64(A64_SP, A64_FP);
            a.emit32(0xF9400BFCu); // ldr x28, [sp, #16]
            a.emit32(0xA8C27BFDu); // ldp x29, x30, [sp], #32
            break;

        case IR_MOV_RR64: a.mov_rr64(a64_map_reg(o.r1), a64_map_reg(o.r2)); break;
        case IR_MOV_RR32: a.mov_rr32(a64_map_reg(o.r1), a64_map_reg(o.r2)); break;
        case IR_MOV_RI64: a.mov_imm64(a64_map_reg(o.r1), o.imm); break;
        case IR_MOV_RI32: a.mov_imm32(a64_map_reg(o.r1), uint32_t(o.imm)); break;

        case IR_MOV_RM64:   a.mem_op(6u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOV_RM32:   a.mem_op(4u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVSXD_RM:  a.mem_op(5u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVSX_RM8:  a.mem_op(1u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVZX_RM8:  a.mem_op(0u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVSX_RM16: a.mem_op(3u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVZX_RM16: a.mem_op(2u, a64_map_reg(o.r1), a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;

        case IR_MOV_MR64:   a.mem_op(10u, a64_map_reg(o.r2), a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;
        case IR_MOV_MR32:   a.mem_op(9u,  a64_map_reg(o.r2), a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;
        case IR_MOV_MR16:   a.mem_op(8u,  a64_map_reg(o.r2), a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;
        case IR_MOV_MR8:    a.mem_op(7u,  a64_map_reg(o.r2), a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;

        case IR_MOVSX_RR8:  a.emit32(0x93401C00u | (uint32_t(a64_map_reg(o.r2)) << 5) | a64_map_reg(o.r1)); break; // sxtb xD, xS
        case IR_MOVZX_RR8:  a.emit32(0xD3401C00u | (uint32_t(a64_map_reg(o.r2)) << 5) | a64_map_reg(o.r1)); break; // uxtb xD, xS
        case IR_MOVSX_RR16: a.emit32(0x93403C00u | (uint32_t(a64_map_reg(o.r2)) << 5) | a64_map_reg(o.r1)); break; // sxth xD, xS
        case IR_MOVZX_RR16: a.emit32(0xD3403C00u | (uint32_t(a64_map_reg(o.r2)) << 5) | a64_map_reg(o.r1)); break; // uxth xD, xS
        case IR_MOVSXD_RR:  a.emit32(0x93407C00u | (uint32_t(a64_map_reg(o.r2)) << 5) | a64_map_reg(o.r1)); break; // sxtw xD, xS

        case IR_LEA:
            a.add_imm64(a64_map_reg(o.r1), a64_map_reg(o.r2), int64_t(int32_t(int64_t(o.imm))));
            break;
        case IR_LEA_RIP_RELOC: {
            uint8_t rd = a64_map_reg(o.r1);
            uint32_t tid = uint32_t(o.imm);
            int32_t addend = int32_t(o.aux);
            uint8_t tkind = o.r2;
            bool use_got = false;
            if (tkind == REL_SYM && tid < env.num_syms) {
                SymRec sr = env.syms[tid];
                if (sr.is_defined == 0u) use_got = true;
            }
            if (use_got) a.adrp_got_load(rd, tid, addend);
            else a.adrp_add(rd, tid, addend, tkind);
            break;
        }
        case IR_MOV_RIP_GOT:
            a.adrp_got_load(a64_map_reg(o.r1), uint32_t(o.imm), 0);
            break;
        case IR_MOV_SYM_32S:
            a.adrp_add(a64_map_reg(o.r1), uint32_t(o.imm), 0, REL_SYM);
            break;

        case IR_ADD_RR64: {
            uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2);
            if (d == A64_SP || s == A64_SP) a.emit32(0x8B206000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d);
            else a.emit32(0x8B000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d);
            break;
        }
        case IR_SUB_RR64: {
            uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2);
            if (d == A64_SP || s == A64_SP) a.emit32(0xCB206000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d);
            else a.emit32(0xCB000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d);
            break;
        }
        case IR_AND_RR64: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x8A000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_OR_RR64:  { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xAA000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_XOR_RR64: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xCA000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_CMP_RR64: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xEB00001Fu | (uint32_t(s) << 16) | (uint32_t(d) << 5)); break; }
        case IR_TEST_RR64:{ uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xEA00001Fu | (uint32_t(s) << 16) | (uint32_t(d) << 5)); break; }

        case IR_ADD_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x0B000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_SUB_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x4B000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_AND_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x0A000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_OR_RR32:  { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x2A000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_XOR_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x4A000000u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_CMP_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x6B00001Fu | (uint32_t(s) << 16) | (uint32_t(d) << 5)); break; }
        case IR_TEST_RR32:{ uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x6A00001Fu | (uint32_t(s) << 16) | (uint32_t(d) << 5)); break; }

        case IR_ADD_RI64: a.add_imm64(a64_map_reg(o.r1), a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), false, false); break;
        case IR_SUB_RI64: a.add_imm64(a64_map_reg(o.r1), a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), false, true); break;
        case IR_CMP_RI64: a.add_imm64(A64_XZR, a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), true, true); break;
        case IR_OR_RI64:  { uint8_t d = a64_map_reg(o.r1); a.mov_imm64(A64_X16, uint64_t(int64_t(int32_t(int64_t(o.imm))))); a.emit32(0xAA100000u | (uint32_t(d) << 5) | d); break; }
        case IR_AND_RI64: {
            uint8_t d = a64_map_reg(o.r1);
            a.mov_imm64(A64_X16, uint64_t(int64_t(int32_t(int64_t(o.imm)))));
            if (d == A64_SP) {
                a.mov_rr64(A64_X17, A64_SP);
                a.emit32(0x8A100231u); // and x17, x17, x16
                a.mov_rr64(A64_SP, A64_X17);
            } else {
                a.emit32(0x8A100000u | (uint32_t(d) << 5) | d);
            }
            break;
        }
        case IR_XOR_RI64: { uint8_t d = a64_map_reg(o.r1); a.mov_imm64(A64_X16, uint64_t(int64_t(int32_t(int64_t(o.imm))))); a.emit32(0xCA100000u | (uint32_t(d) << 5) | d); break; }

        case IR_ADD_RI32: a.add_imm32(a64_map_reg(o.r1), a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), false, false); break;
        case IR_SUB_RI32: a.add_imm32(a64_map_reg(o.r1), a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), false, true); break;
        case IR_CMP_RI32: a.add_imm32(A64_XZR, a64_map_reg(o.r1), int64_t(int32_t(int64_t(o.imm))), true, true); break;
        case IR_OR_RI32:  { uint8_t d = a64_map_reg(o.r1); a.mov_imm32(A64_X16, uint32_t(o.imm)); a.emit32(0x2A100000u | (uint32_t(d) << 5) | d); break; }
        case IR_AND_RI32: { uint8_t d = a64_map_reg(o.r1); a.mov_imm32(A64_X16, uint32_t(o.imm)); a.emit32(0x0A100000u | (uint32_t(d) << 5) | d); break; }
        case IR_XOR_RI32: { uint8_t d = a64_map_reg(o.r1); a.mov_imm32(A64_X16, uint32_t(o.imm)); a.emit32(0x4A100000u | (uint32_t(d) << 5) | d); break; }

        case IR_IMUL_RR64: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x9B007C00u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_IMUL_RR32: { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x1B007C00u | (uint32_t(s) << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_IMUL_RRI64: {
            uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2);
            if (o.imm > 0ull && (o.imm & (o.imm - 1ull)) == 0ull) {
                uint32_t sh = 0u;
                uint64_t v = o.imm;
                while ((v & 1ull) == 0ull && sh < 63u) { v >>= 1; sh++; }
                if (sh == 0u) a.mov_rr64(d, s);
                else a.emit32(0xD3400000u | (((64u - sh) & 63u) << 16) | ((63u - sh) << 10) | (uint32_t(s) << 5) | d);
            } else {
                a.mov_imm64(A64_X16, uint64_t(int64_t(int32_t(int64_t(o.imm)))));
                a.emit32(0x9B107C00u | (uint32_t(s) << 5) | d);
            }
            break;
        }
        case IR_IDIV64: {
            uint8_t s = a64_map_reg(o.r1);
            a.mov_rr64(A64_X16, A64_X0); // save dividend
            a.emit32(0x9AC00C00u | (uint32_t(s) << 16) | A64_X0); // sdiv x0, x0, xS
            a.emit32(0x9B008000u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 10) | (uint32_t(A64_X0) << 5) | A64_X10); // msub x10, x0, xS, x16
            break;
        }
        case IR_DIV64: {
            uint8_t s = a64_map_reg(o.r1);
            a.mov_rr64(A64_X16, A64_X0);
            a.emit32(0x9AC00800u | (uint32_t(s) << 16) | A64_X0); // udiv x0, x0, xS
            a.emit32(0x9B008000u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 10) | (uint32_t(A64_X0) << 5) | A64_X10); // msub x10, x0, xS, x16
            break;
        }
        case IR_MUL64: {
            uint8_t s = a64_map_reg(o.r1);
            a.mov_rr64(A64_X16, A64_X0);
            a.emit32(0x9B007C00u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 5) | A64_X0); // mul x0, x16, xS
            a.emit32(0x9BC07C00u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 5) | A64_X10); // umulh x10, x16, xS
            break;
        }
        case IR_IDIV32: {
            uint8_t s = a64_map_reg(o.r1);
            a.mov_rr32(A64_X16, A64_X0);
            a.emit32(0x1AC00C00u | (uint32_t(s) << 16) | A64_X0); // sdiv w0, w0, wS
            a.emit32(0x1B008000u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 10) | (uint32_t(A64_X0) << 5) | A64_X10); // msub w10, w0, wS, w16
            break;
        }
        case IR_DIV32: {
            uint8_t s = a64_map_reg(o.r1);
            a.mov_rr32(A64_X16, A64_X0);
            a.emit32(0x1AC00800u | (uint32_t(s) << 16) | A64_X0); // udiv w0, w0, wS
            a.emit32(0x1B008000u | (uint32_t(s) << 16) | (uint32_t(A64_X16) << 10) | (uint32_t(A64_X0) << 5) | A64_X10); // msub w10, w0, wS, w16
            break;
        }

        case IR_NEG64: { uint8_t d = a64_map_reg(o.r1); a.emit32(0xCB0003E0u | (uint32_t(d) << 16) | d); break; } // sub xD, xzr, xD
        case IR_NOT64: { uint8_t d = a64_map_reg(o.r1); a.emit32(0xAA2003E0u | (uint32_t(d) << 16) | d); break; } // orn xD, xzr, xD
        case IR_NEG32: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x4B0003E0u | (uint32_t(d) << 16) | d); break; }
        case IR_NOT32: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x2A2003E0u | (uint32_t(d) << 16) | d); break; }

        case IR_SHL_CL64: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x9AC92000u | (uint32_t(d) << 5) | d); break; } // lslv xD, xD, x9
        case IR_SHR_CL64: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x9AC92400u | (uint32_t(d) << 5) | d); break; } // lsrv xD, xD, x9
        case IR_SAR_CL64: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x9AC92800u | (uint32_t(d) << 5) | d); break; } // asrv xD, xD, x9
        case IR_SHL_CL32: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x1AC92000u | (uint32_t(d) << 5) | d); break; }
        case IR_SHR_CL32: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x1AC92400u | (uint32_t(d) << 5) | d); break; }
        case IR_SAR_CL32: { uint8_t d = a64_map_reg(o.r1); a.emit32(0x1AC92800u | (uint32_t(d) << 5) | d); break; }
        case IR_SHL_I64:  { uint8_t d = a64_map_reg(o.r1); uint32_t s = o.r2 & 63u; if (s) a.emit32(0xD3400000u | (((64u - s) & 63u) << 16) | ((63u - s) << 10) | (uint32_t(d) << 5) | d); break; }
        case IR_SHR_I64:  { uint8_t d = a64_map_reg(o.r1); uint32_t s = o.r2 & 63u; if (s) a.emit32(0xD340FC00u | (s << 16) | (uint32_t(d) << 5) | d); break; }
        case IR_SAR_I64:  { uint8_t d = a64_map_reg(o.r1); uint32_t s = o.r2 & 63u; if (s) a.emit32(0x9340FC00u | (s << 16) | (uint32_t(d) << 5) | d); break; }

        case IR_SETCC:    a.cset(a64_map_reg(o.r2), a64_map_cc(o.r1, is_fp_cc)); break;
        case IR_JMP:      a.b_rel(); break;
        case IR_JCC:
            if (o.flags & 0x02u) {
                uint8_t rd = a64_map_reg(o.r2);
                a.emit32(((o.r1 == CC_E) ? 0xB4000000u : 0xB5000000u) | rd); // cbz / cbnz xD, #0
            } else {
                a.b_cond(a64_map_cc(o.r1, is_fp_cc));
            }
            break;
        case IR_JT_BR:
            a.emit32(0x10000070u); // adr x16, .+12
            a.emit32(0x8B000A10u); // add x16, x16, x0, lsl #2
            a.emit32(0xD61F0200u); // br  x16
            break;
        case IR_CALL_SYM: a.bl_sym(uint32_t(o.imm)); break;
        case IR_CALL_R64: a.blr(a64_map_reg(o.r1)); break;

        case IR_REP_MOVSB:
            // 8-byte word loop while x9 >= 8
            a.emit32(0xF100213Fu); // cmp x9, #8
            a.emit32(0x540000A3u); // b.lo +20
            a.emit32(0xF8408570u); // ldr x16, [x11], #8
            a.emit32(0xF8008590u); // str x16, [x12], #8
            a.emit32(0xD1002129u); // sub x9, x9, #8
            a.emit32(0x17FFFFFBu); // b -20
            // 1-byte tail while (x9 != 0) { *x12++ = *x11++; x9--; }
            a.emit32(0xB40000A9u); // cbz x9, +20
            a.emit32(0x38401570u); // ldrb w16, [x11], #1
            a.emit32(0x38001590u); // strb w16, [x12], #1
            a.emit32(0xF1000529u); // subs x9, x9, #1
            a.emit32(0x54FFFFA1u); // b.ne -12
            break;
        case IR_REP_STOSB:
            // 8-byte broadcast + word loop while x9 >= 8
            a.emit32(0xF100213Fu); // cmp x9, #8
            a.emit32(0x54000123u); // b.lo +36
            a.emit32(0xD3401C10u); // uxtb x16, w0
            a.emit32(0xAA102210u); // orr x16, x16, x16, lsl #8
            a.emit32(0xAA104210u); // orr x16, x16, x16, lsl #16
            a.emit32(0xAA108210u); // orr x16, x16, x16, lsl #32
            a.emit32(0xF8008590u); // str x16, [x12], #8
            a.emit32(0xD1002129u); // sub x9, x9, #8
            a.emit32(0xF100213Fu); // cmp x9, #8
            a.emit32(0x54FFFFA2u); // b.hs -12
            // 1-byte tail while (x9 != 0) { *x12++ = w0; x9--; }
            a.emit32(0xB4000089u); // cbz x9, +16
            a.emit32(0x38001580u); // strb w0, [x12], #1
            a.emit32(0xF1000529u); // subs x9, x9, #1
            a.emit32(0x54FFFFC1u); // b.ne -8
            break;

        case IR_BSWAP32:  { uint8_t d = a64_map_reg(o.r1); a.emit32(0x5AC00800u | (uint32_t(d) << 5) | d); break; }
        case IR_BSWAP64:  { uint8_t d = a64_map_reg(o.r1); a.emit32(0xDAC00C00u | (uint32_t(d) << 5) | d); break; }
        case IR_BSR32:    { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x5AC01000u | (uint32_t(s) << 5) | A64_X16); a.mov_imm32(d, 31u); a.emit32(0x4B100000u | (uint32_t(d) << 5) | d); break; }
        case IR_BSR64:    { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xDAC01000u | (uint32_t(s) << 5) | A64_X16); a.mov_imm64(d, 63ull); a.emit32(0xCB100000u | (uint32_t(d) << 5) | d); break; }
        case IR_BSF32:    { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0x5AC00000u | (uint32_t(s) << 5) | A64_X16); a.emit32(0x5AC01200u | d); break; }
        case IR_BSF64:    { uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2); a.emit32(0xDAC00000u | (uint32_t(s) << 5) | A64_X16); a.emit32(0xDAC01200u | d); break; }
        case IR_POPCNT32: {
            uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2);
            a.mov_rr32(A64_X16, s);
            a.fmov_d_r(16u, A64_X16);
            a.emit32(0x0E205A10u); // cnt v16.8b, v16.8b
            a.emit32(0x0E31BA10u); // addv b16, v16.8b
            a.emit32(0x0E013E00u | d); // umov wD, v16.b[0]
            break;
        }
        case IR_POPCNT64: {
            uint8_t d = a64_map_reg(o.r1), s = a64_map_reg(o.r2);
            a.fmov_d_r(16u, s);
            a.emit32(0x0E205A10u); // cnt v16.8b, v16.8b
            a.emit32(0x0E31BA10u); // addv b16, v16.8b
            a.emit32(0x0E013E00u | d); // umov wD, v16.b[0]
            break;
        }

        // Scalar FP
        case IR_MOVSD_RR: a.fmov_dd(o.r1, o.r2); break;
        case IR_MOVSS_RR: a.fmov_ss(o.r1, o.r2); break;
        case IR_MOVSD_XM: a.mem_op(13u, o.r1, a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVSD_MX: a.mem_op(14u, o.r2, a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;
        case IR_MOVSS_XM: a.mem_op(11u, o.r1, a64_map_reg(o.r2), int32_t(int64_t(o.imm))); break;
        case IR_MOVSS_MX: a.mem_op(12u, o.r2, a64_map_reg(o.r1), int32_t(int64_t(o.imm))); break;
        case IR_MOVQ_XR:  a.fmov_d_r(o.r1, a64_map_reg(o.r2)); break;
        case IR_MOVQ_RX:  a.fmov_r_d(a64_map_reg(o.r1), o.r2); break;
        case IR_MOVD_XR:  a.fmov_s_w(o.r1, a64_map_reg(o.r2)); break;
        case IR_MOVD_RX:  a.fmov_w_s(a64_map_reg(o.r1), o.r2); break;
        case IR_ADDSD:    a.fadd_d(o.r1, o.r1, o.r2); break;
        case IR_SUBSD:    a.fsub_d(o.r1, o.r1, o.r2); break;
        case IR_MULSD:    a.fmul_d(o.r1, o.r1, o.r2); break;
        case IR_DIVSD:    a.fdiv_d(o.r1, o.r1, o.r2); break;
        case IR_ADDSS:    a.fadd_s(o.r1, o.r1, o.r2); break;
        case IR_SUBSS:    a.fsub_s(o.r1, o.r1, o.r2); break;
        case IR_MULSS:    a.fmul_s(o.r1, o.r1, o.r2); break;
        case IR_DIVSS:    a.fdiv_s(o.r1, o.r1, o.r2); break;
        case IR_UCOMISD:  a.fcmp_d(o.r1, o.r2); break;
        case IR_UCOMISS:  a.fcmp_s(o.r1, o.r2); break;
        case IR_PXOR_XX:
            if (o.r1 == o.r2) a.fmov_d_r(o.r1, A64_XZR);
            else a.emit32(0x6E201C00u | (uint32_t(o.r2) << 16) | (uint32_t(o.r1) << 5) | o.r1);
            break;
        case IR_CVTSS2SD:    a.fcvt_d_s(o.r1, o.r2); break;
        case IR_CVTSD2SS:    a.fcvt_s_d(o.r1, o.r2); break;
        case IR_CVTSI2SD64:  a.scvtf_d_x(o.r1, a64_map_reg(o.r2)); break;
        case IR_CVTSI2SS64:  a.scvtf_s_x(o.r1, a64_map_reg(o.r2)); break;
        case IR_CVTTSD2SI64: a.fcvtzs_x_d(a64_map_reg(o.r1), o.r2); break;
        case IR_CVTTSS2SI64: a.fcvtzs_x_s(a64_map_reg(o.r1), o.r2); break;
    }
}

GPUCC_NOINLINE void lower_arm64_warp(
    uint32_t jid,
    uint32_t lane,
    device FuncJob* d_jobs,
    device const TuEnv* d_envs,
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
    device const TuEnv& env = d_envs[fj.tu_id];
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

    Arm64Asm sizer{nullptr, 0u, 0u, nullptr, 0u, 0u, false};
    for (uint32_t i = c_s; i < c_e; i++) emit_one_arm64_op(ops[i], fm, env, sizer);
    uint32_t my_cb = sizer.pos;
    uint32_t my_rc = sizer.num_relocs;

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

    Arm64Asm a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
    for (uint32_t i = c_s; i < c_e; i++) {
        ir_pos[i] = a.pos;
        emit_one_arm64_op(ops[i], fm, env, a);
    }
    __syncwarp();

    // Pass 2: Parallel B / B.cond patching
    Arm64Asm pa{d_code_arena + code_off, tot_code, tot_code, nullptr, 0u, 0u, false};
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt_ir = uint32_t(ops[i].imm);
            uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
            pa.patch_insn_branch(ir_pos[i], tgt_byte, op == IR_JCC);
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
