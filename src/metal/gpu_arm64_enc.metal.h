#pragma once
#include "gpu_x86_enc.metal.h"

// ============================================================
// ARM64 (AArch64) + Scalar FP/SIMD Encoder for Apple Silicon (Mach-O 64-bit)
// Zero recursion, zero `double`, fixed 32-bit instructions!
// NEVER touches x18 (reserved by Apple Darwin ABI).
// Reserves x16, x17 strictly as internal encoder scratch registers.
// ============================================================

enum Arm64Reg : uint8_t {
    A64_X0  = 0,  A64_X1  = 1,  A64_X2  = 2,  A64_X3  = 3,
    A64_X4  = 4,  A64_X5  = 5,  A64_X6  = 6,  A64_X7  = 7,
    A64_X8  = 8,  A64_X9  = 9,  A64_X10 = 10, A64_X11 = 11,
    A64_X12 = 12, A64_X13 = 13, A64_X14 = 14, A64_X15 = 15,
    A64_X16 = 16, A64_X17 = 17, // reserved IP0/IP1 encoder scratch
    // x18 forbidden on Darwin!
    A64_X19 = 19, A64_X20 = 20, A64_X21 = 21, A64_X22 = 22, A64_X23 = 23,
    A64_X28 = 28, // R11 (saved/restored in prologue/epilogue)
    A64_FP  = 29, // RBP
    A64_LR  = 30, // Link register
    A64_SP  = 31, // Stack pointer (context-dependent: SP in base/add/sub, XZR otherwise)
    A64_XZR = 31,
};

// ARM64 condition codes
enum Arm64CC : uint8_t {
    A64_EQ = 0x0, A64_NE = 0x1,
    A64_CS = 0x2, A64_CC = 0x3, // HS / LO (unsigned >= / <)
    A64_MI = 0x4, A64_PL = 0x5,
    A64_VS = 0x6, A64_VC = 0x7,
    A64_HI = 0x8, A64_LS = 0x9, // unsigned > / <=
    A64_GE = 0xA, A64_LT = 0xB, // signed >= / <
    A64_GT = 0xC, A64_LE = 0xD, // signed > / <=
    A64_AL = 0xE,
};

// Mach-O ARM64 relocation types (stored in RelocRec::type for Mach-O emitter)
enum MachOArm64RelocType : uint8_t {
    MO_ARM64_UNSIGNED            = 0,
    MO_ARM64_BRANCH26            = 2,
    MO_ARM64_PAGE21              = 3,
    MO_ARM64_PAGEOFF12           = 4,
    MO_ARM64_GOT_LOAD_PAGE21     = 5,
    MO_ARM64_GOT_LOAD_PAGEOFF12  = 6,
};

// Direct physical register marker used by FuncCompilerT<X64IrRec, true>
constant constexpr uint8_t A64_PHYS_TAG = 0x40u;

struct Arm64Asm {
    device uint8_t*  buf;
    uint32_t         pos;
    uint32_t         cap;
    device RelocRec* relocs;
    uint32_t         num_relocs;
    uint32_t         max_relocs;
    bool             overflow;

    inline void emit32(uint32_t insn) {
        if (pos + 4u <= cap) {
            buf[pos + 0u] = uint8_t(insn & 0xFFu);
            buf[pos + 1u] = uint8_t((insn >> 8) & 0xFFu);
            buf[pos + 2u] = uint8_t((insn >> 16) & 0xFFu);
            buf[pos + 3u] = uint8_t((insn >> 24) & 0xFFu);
        } else {
            overflow = true;
        }
        pos += 4u;
    }

    inline void add_reloc(uint32_t off, uint32_t target_id, int32_t addend, uint8_t type, uint8_t tkind) {
        if (num_relocs < max_relocs) {
            relocs[num_relocs] = RelocRec{off, target_id, addend, type, tkind, 0u, 0u};
        } else {
            overflow = true;
        }
        num_relocs++;
    }

    inline void patch_insn_branch(uint32_t at, uint32_t target, bool is_cond) {
        if (at + 4u > cap) return;
        uint32_t insn = uint32_t(buf[at]) | (uint32_t(buf[at + 1u]) << 8) |
                        (uint32_t(buf[at + 2u]) << 16) | (uint32_t(buf[at + 3u]) << 24);
        int32_t delta = (int32_t(target) - int32_t(at)) >> 2;
        if (is_cond) {
            insn = (insn & 0xFF00001Fu) | ((uint32_t(delta) & 0x7FFFFu) << 5);
        } else {
            insn = (insn & 0xFC000000u) | (uint32_t(delta) & 0x03FFFFFFu);
        }
        buf[at + 0u] = uint8_t(insn & 0xFFu);
        buf[at + 1u] = uint8_t((insn >> 8) & 0xFFu);
        buf[at + 2u] = uint8_t((insn >> 16) & 0xFFu);
        buf[at + 3u] = uint8_t((insn >> 24) & 0xFFu);
    }

    // ---- Basic instructions ----
    inline void nop() { emit32(0xD503201Fu); }
    inline void brk() { emit32(0xD4200000u); }
    inline void ret() { emit32(0xD65F03C0u); }

    // MOVZ/MOVK/MOVN immediate loader (optimal 1..4 instructions)
    GPUCC_NOINLINE void mov_imm64(uint8_t rd, uint64_t imm) {
        if (imm == 0ull) {
            emit32(0xD2800000u | rd); // movz xD, #0
            return;
        }
        uint16_t h0 = uint16_t(imm & 0xFFFFu);
        uint16_t h1 = uint16_t((imm >> 16) & 0xFFFFu);
        uint16_t h2 = uint16_t((imm >> 32) & 0xFFFFu);
        uint16_t h3 = uint16_t((imm >> 48) & 0xFFFFu);
        int nz = (h0 != 0u) + (h1 != 0u) + (h2 != 0u) + (h3 != 0u);
        int nff = (h0 != 0xFFFFu) + (h1 != 0xFFFFu) + (h2 != 0xFFFFu) + (h3 != 0xFFFFu);
        if (nff < nz) {
            // MOVN + MOVK
            bool first = true;
            uint16_t hs[4] = {h0, h1, h2, h3};
            for (int i = 0; i < 4; i++) {
                if (hs[i] == 0xFFFFu) continue;
                if (first) {
                    emit32(0x92800000u | (uint32_t(i) << 21) | (uint32_t(uint16_t(~hs[i])) << 5) | rd);
                    first = false;
                } else {
                    emit32(0xF2800000u | (uint32_t(i) << 21) | (uint32_t(hs[i]) << 5) | rd);
                }
            }
            if (first) emit32(0x92800000u | rd); // movn xD, #0 == -1
        } else {
            bool first = true;
            uint16_t hs[4] = {h0, h1, h2, h3};
            for (int i = 0; i < 4; i++) {
                if (hs[i] == 0u) continue;
                if (first) {
                    emit32(0xD2800000u | (uint32_t(i) << 21) | (uint32_t(hs[i]) << 5) | rd);
                    first = false;
                } else {
                    emit32(0xF2800000u | (uint32_t(i) << 21) | (uint32_t(hs[i]) << 5) | rd);
                }
            }
        }
    }

    inline void mov_imm32(uint8_t rd, uint32_t imm) {
        uint16_t h0 = uint16_t(imm & 0xFFFFu);
        uint16_t h1 = uint16_t((imm >> 16) & 0xFFFFu);
        if (h1 == 0u) {
            emit32(0x52800000u | (uint32_t(h0) << 5) | rd); // movz wD, #h0
        } else if (h0 == 0u) {
            emit32(0x52A00000u | (uint32_t(h1) << 5) | rd); // movz wD, #h1, lsl #16
        } else {
            emit32(0x52800000u | (uint32_t(h0) << 5) | rd);
            emit32(0x72A00000u | (uint32_t(h1) << 5) | rd);
        }
    }

    inline void mov_rr64(uint8_t rd, uint8_t rs) {
        if (rd == rs) return;
        if (rd == A64_SP || rs == A64_SP) {
            emit32(0x91000000u | (uint32_t(rs) << 5) | rd); // add xD|sp, xS|sp, #0
        } else {
            emit32(0xAA0003E0u | (uint32_t(rs) << 16) | rd); // orr xD, xzr, xS
        }
    }

    inline void mov_rr32(uint8_t rd, uint8_t rs) {
        emit32(0x2A0003E0u | (uint32_t(rs) << 16) | rd); // orr wD, wzr, wS (zero-extends!)
    }

    // 16-byte aligned push / pop matching x86 stack semantics
    inline void push16(uint8_t r) {
        emit32(0xF81F0FE0u | r); // str xR, [sp, #-16]!
    }
    inline void pop16(uint8_t r) {
        emit32(0xF84107E0u | r); // ldr xR, [sp], #16
    }

    // Helper: add/sub arbitrary signed 64-bit imm to/from base (handles SP and CMP #0 safely!)
    inline void add_imm64(uint8_t rd, uint8_t rn, int64_t imm, bool setflags = false, bool force_sub = false) {
        if (imm == 0 && !setflags) { mov_rr64(rd, rn); return; }
        bool is_sub = force_sub ? (imm >= 0) : (imm < 0);
        uint64_t uimm = force_sub
            ? (imm >= 0 ? uint64_t(imm) : uint64_t(0ull - uint64_t(imm)))
            : (imm < 0 ? uint64_t(0ull - uint64_t(imm)) : uint64_t(imm));
        if (uimm <= 0xFFFull) {
            uint32_t op = is_sub ? (setflags ? 0xF1000000u : 0xD1000000u)
                                 : (setflags ? 0xB1000000u : 0x91000000u);
            emit32(op | (uint32_t(uimm) << 10) | (uint32_t(rn) << 5) | rd);
            return;
        }
        if ((uimm & 0xFFFull) == 0ull && (uimm >> 12) <= 0xFFFull) {
            uint32_t op = is_sub ? (setflags ? 0xF1400000u : 0xD1400000u)
                                 : (setflags ? 0xB1400000u : 0x91400000u);
            emit32(op | (uint32_t(uimm >> 12) << 10) | (uint32_t(rn) << 5) | rd);
            return;
        }
        mov_imm64(A64_X16, uimm);
        if (rd == A64_SP || rn == A64_SP) {
            // ADD/SUB (extended register) UXTX #0 supports SP
            uint32_t op = is_sub ? (setflags ? 0xEB206000u : 0xCB206000u)
                                 : (setflags ? 0xAB206000u : 0x8B206000u);
            emit32(op | (uint32_t(A64_X16) << 16) | (uint32_t(rn) << 5) | rd);
        } else {
            uint32_t op = is_sub ? (setflags ? 0xEB000000u : 0xCB000000u)
                                 : (setflags ? 0xAB000000u : 0x8B000000u);
            emit32(op | (uint32_t(A64_X16) << 16) | (uint32_t(rn) << 5) | rd);
        }
    }

    inline void add_imm32(uint8_t rd, uint8_t rn, int64_t imm, bool setflags = false, bool force_sub = false) {
        if (imm == 0 && !setflags) { mov_rr32(rd, rn); return; }
        bool is_sub = force_sub ? (imm >= 0) : (imm < 0);
        uint32_t uimm = uint32_t(force_sub ? (imm >= 0 ? imm : -imm) : (imm < 0 ? -imm : imm));
        if (uimm <= 0xFFFu) {
            uint32_t op = is_sub ? (setflags ? 0x71000000u : 0x51000000u)
                                 : (setflags ? 0x31000000u : 0x11000000u);
            emit32(op | (uimm << 10) | (uint32_t(rn) << 5) | rd);
            return;
        }
        mov_imm32(A64_X16, uimm);
        uint32_t op = is_sub ? (setflags ? 0x6B000000u : 0x4B000000u)
                             : (setflags ? 0x2B000000u : 0x0B000000u);
        emit32(op | (uint32_t(A64_X16) << 16) | (uint32_t(rn) << 5) | rd);
    }

    // Memory access with arbitrary signed 32-bit disp using x16 when out of range
    // kind: 0=ldrb, 1=ldrsb(64), 2=ldrh, 3=ldrsh(64), 4=ldr32, 5=ldrsw(64), 6=ldr64,
    //       7=strb, 8=strh, 9=str32, 10=str64, 11=ldr_s, 12=str_s, 13=ldr_d, 14=str_d
    GPUCC_NOINLINE void mem_op(uint8_t kind, uint8_t rt, uint8_t base, int32_t disp) {
        uint32_t sz_bytes = 8u;
        uint32_t u_op = 0u, s_op = 0u;
        switch (kind) {
            case 0:  sz_bytes = 1u; u_op = 0x39400000u; s_op = 0x38400000u; break; // ldrb
            case 1:  sz_bytes = 1u; u_op = 0x39800000u; s_op = 0x38800000u; break; // ldrsb x
            case 2:  sz_bytes = 2u; u_op = 0x79400000u; s_op = 0x78400000u; break; // ldrh
            case 3:  sz_bytes = 2u; u_op = 0x79800000u; s_op = 0x78800000u; break; // ldrsh x
            case 4:  sz_bytes = 4u; u_op = 0xB9400000u; s_op = 0xB8400000u; break; // ldr w
            case 5:  sz_bytes = 4u; u_op = 0xB9800000u; s_op = 0xB8800000u; break; // ldrsw x
            case 6:  sz_bytes = 8u; u_op = 0xF9400000u; s_op = 0xF8400000u; break; // ldr x
            case 7:  sz_bytes = 1u; u_op = 0x39000000u; s_op = 0x38000000u; break; // strb
            case 8:  sz_bytes = 2u; u_op = 0x79000000u; s_op = 0x78000000u; break; // strh
            case 9:  sz_bytes = 4u; u_op = 0xB9000000u; s_op = 0xB8000000u; break; // str w
            case 10: sz_bytes = 8u; u_op = 0xF9000000u; s_op = 0xF8000000u; break; // str x
            case 11: sz_bytes = 4u; u_op = 0xBD400000u; s_op = 0xBC400000u; break; // ldr s
            case 12: sz_bytes = 4u; u_op = 0xBD000000u; s_op = 0xBC000000u; break; // str s
            case 13: sz_bytes = 8u; u_op = 0xFD400000u; s_op = 0xFC400000u; break; // ldr d
            case 14: sz_bytes = 8u; u_op = 0xFD000000u; s_op = 0xFC000000u; break; // str d
        }
        bool is_ldr64_to_sp = (kind == 6u && rt == A64_SP);
        bool is_str64_from_sp = (kind == 10u && rt == A64_SP);
        uint8_t dst_rt = is_ldr64_to_sp ? A64_X16 : (is_str64_from_sp ? A64_X17 : rt);
        if (is_str64_from_sp) {
            mov_rr64(A64_X17, A64_SP);
        }
        if (disp >= 0 && (uint32_t(disp) & (sz_bytes - 1u)) == 0u && (uint32_t(disp) / sz_bytes) <= 4095u) {
            uint32_t imm12 = uint32_t(disp) / sz_bytes;
            emit32(u_op | (imm12 << 10) | (uint32_t(base) << 5) | dst_rt);
        } else if (disp >= -256 && disp <= 255) {
            uint32_t imm9 = uint32_t(disp) & 0x1FFu;
            emit32(s_op | (imm9 << 12) | (uint32_t(base) << 5) | dst_rt);
        } else {
            add_imm64(A64_X16, base, int64_t(disp));
            emit32(u_op | (uint32_t(A64_X16) << 5) | dst_rt);
        }
        if (is_ldr64_to_sp) {
            mov_rr64(A64_SP, A64_X16);
        }
    }

    // Relocated address load: ADRP + ADD (local/func) or ADRP + LDR (GOT for external dylib vars)
    inline void adrp_add(uint8_t rd, uint32_t target_id, int32_t addend, uint8_t tkind) {
        add_reloc(pos, target_id, addend, MO_ARM64_PAGE21, tkind);
        emit32(0x90000000u | rd); // adrp xD, sym@PAGE
        add_reloc(pos, target_id, addend, MO_ARM64_PAGEOFF12, tkind);
        emit32(0x91000000u | (uint32_t(rd) << 5) | rd); // add xD, xD, sym@PAGEOFF
    }

    inline void adrp_got_load(uint8_t rd, uint32_t sym_id, int32_t addend = 0) {
        add_reloc(pos, sym_id, 0, MO_ARM64_GOT_LOAD_PAGE21, REL_SYM);
        emit32(0x90000000u | rd); // adrp xD, sym@GOTPAGE
        add_reloc(pos, sym_id, 0, MO_ARM64_GOT_LOAD_PAGEOFF12, REL_SYM);
        emit32(0xF9400000u | (uint32_t(rd) << 5) | rd); // ldr xD, [xD, sym@GOTPAGEOFF]
        if (addend != 0) add_imm64(rd, rd, int64_t(addend));
    }

    inline void bl_sym(uint32_t sym_id) {
        add_reloc(pos, sym_id, 0, MO_ARM64_BRANCH26, REL_SYM);
        emit32(0x94000000u); // bl sym
    }
    inline void blr(uint8_t rn) { emit32(0xD63F0000u | (uint32_t(rn) << 5)); }
    inline void b_rel() { emit32(0x14000000u); }
    inline void b_cond(uint8_t cc) { emit32(0x54000000u | cc); }
    inline void cset(uint8_t rd, uint8_t cc) {
        // CSINC xD, xzr, xzr, invert(cc)
        emit32(0x9A9F07E0u | (uint32_t(cc ^ 1u) << 12) | rd);
    }

    // FP / SIMD helpers (v0..v15 for scalar FP, v16 scratch)
    inline void fmov_d_r(uint8_t vd, uint8_t xn) { emit32(0x9E670000u | (uint32_t(xn) << 5) | vd); }
    inline void fmov_r_d(uint8_t xd, uint8_t vn) { emit32(0x9E660000u | (uint32_t(vn) << 5) | xd); }
    inline void fmov_s_w(uint8_t vd, uint8_t wn) { emit32(0x1E270000u | (uint32_t(wn) << 5) | vd); }
    inline void fmov_w_s(uint8_t wd, uint8_t vn) { emit32(0x1E260000u | (uint32_t(vn) << 5) | wd); }
    inline void fmov_dd(uint8_t vd, uint8_t vn)  { if (vd != vn) emit32(0x1E604000u | (uint32_t(vn) << 5) | vd); }
    inline void fmov_ss(uint8_t vd, uint8_t vn)  { if (vd != vn) emit32(0x1E204000u | (uint32_t(vn) << 5) | vd); }
    inline void fadd_d(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E602800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fsub_d(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E603800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fmul_d(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E600800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fdiv_d(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E601800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fadd_s(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E202800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fsub_s(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E203800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fmul_s(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E200800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fdiv_s(uint8_t vd, uint8_t vn, uint8_t vm) { emit32(0x1E201800u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5) | vd); }
    inline void fcmp_d(uint8_t vn, uint8_t vm) { emit32(0x1E602000u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5)); }
    inline void fcmp_s(uint8_t vn, uint8_t vm) { emit32(0x1E202000u | (uint32_t(vm) << 16) | (uint32_t(vn) << 5)); }
    inline void fcvt_d_s(uint8_t vd, uint8_t vn) { emit32(0x1E22C000u | (uint32_t(vn) << 5) | vd); }
    inline void fcvt_s_d(uint8_t vd, uint8_t vn) { emit32(0x1E624000u | (uint32_t(vn) << 5) | vd); }
    inline void scvtf_d_x(uint8_t vd, uint8_t xn) { emit32(0x9E620000u | (uint32_t(xn) << 5) | vd); }
    inline void scvtf_s_x(uint8_t vd, uint8_t xn) { emit32(0x9E220000u | (uint32_t(xn) << 5) | vd); }
    inline void fcvtzs_x_d(uint8_t xd, uint8_t vn) { emit32(0x9E780000u | (uint32_t(vn) << 5) | xd); }
    inline void fcvtzs_x_s(uint8_t xd, uint8_t vn) { emit32(0x9E380000u | (uint32_t(vn) << 5) | xd); }
};
