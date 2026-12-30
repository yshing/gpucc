#pragma once
#include <cstdint>
#include <cstddef>

// ============================================================
// Host-side mirror of Metal IR / x86-64 definitions used by
// src/host_mini_x86_asm.hpp and src/host_asm_emit.hpp when
// compiling with GPUCC_METAL (macOS / Apple Silicon).
// MUST match src/metal/{gpu_x86_enc,gpu_types,gpu_ir}.metal.h!
// ============================================================

#ifndef GPUCC_METAL_IR_HOST_DEFS_HPP
#define GPUCC_METAL_IR_HOST_DEFS_HPP

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum X64CC : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3,
    CC_E  = 0x4, CC_NE = 0x5,
    CC_BE = 0x6, CC_A  = 0x7,
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD,
    CC_LE = 0xE, CC_G  = 0xF
};

enum ElfRelocType : uint8_t {
    R_X86_64_NONE          = 0,
    R_X86_64_64            = 1,
    R_X86_64_PC32          = 2,
    R_X86_64_PLT32         = 4,
    R_X86_64_GOTPCREL      = 9,
    R_X86_64_32            = 10,
    R_X86_64_32S           = 11,
    R_X86_64_REX_GOTPCRELX = 42
};

enum RelocTargetKind : uint8_t {
    REL_SYM    = 0,
    REL_RODATA = 1,
    REL_DATA   = 2,
    REL_BSS    = 3
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0,
    LINK_GLOBAL = 1,
    LINK_STATIC = 2,
    LINK_LOCAL  = 3
};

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
    IR_JMP,
    IR_JCC,
    IR_CALL_SYM,
    IR_CALL_R64,
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    IR_PROLOGUE_SUB_RSP,
    IR_ASM_BARRIER,
    IR_INLINE_ASM,
    IR_CLABEL,
    IR_RAW_BYTES,
    IR_JT_BR
};

struct IrOp {
    uint8_t  op;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  flags;
    uint32_t aux;
    uint64_t imm;
};
static_assert(sizeof(IrOp) == 16, "IrOp size mismatch");

#endif // GPUCC_METAL_IR_HOST_DEFS_HPP
