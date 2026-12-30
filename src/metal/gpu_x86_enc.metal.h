#pragma once
#include "common_types.metal.h"

// ============================================================
// GPU x86-64 + SSE2 Machine Code Encoder (SysV AMD64 ABI) - Metal
// ============================================================

enum X64Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum X64Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15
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

struct RelocRec {
    uint32_t offset;
    uint32_t target_id;
    int32_t  addend;
    uint8_t  type;
    uint8_t  target_kind;
    uint8_t  src_sec;
    uint8_t  pad;
};

struct X64Asm {
    device uint8_t*  buf;
    uint32_t         pos;
    uint32_t         cap;
    device RelocRec* relocs;
    uint32_t         num_relocs;
    uint32_t         max_relocs;
    bool             overflow;

    inline void emit8(uint8_t b) {
        if (pos < cap) buf[pos] = b;
        else overflow = true;
        pos++;
    }
    inline void set_next_seg(uint8_t seg) {
        if (seg == 1u) emit8(0x65);
        else if (seg == 2u) emit8(0x64);
    }
    inline void emit16(uint16_t v) {
        emit8((uint8_t)(v & 0xFFu));
        emit8((uint8_t)((v >> 8) & 0xFFu));
    }
    inline void emit32(uint32_t v) {
        emit8((uint8_t)(v & 0xFFu));
        emit8((uint8_t)((v >> 8) & 0xFFu));
        emit8((uint8_t)((v >> 16) & 0xFFu));
        emit8((uint8_t)((v >> 24) & 0xFFu));
    }
    inline void emit64(uint64_t v) {
        emit32((uint32_t)(v & 0xFFFFFFFFull));
        emit32((uint32_t)(v >> 32));
    }
    inline void patch32(uint32_t at, uint32_t v) {
        if (at + 4u <= cap) {
            buf[at]      = (uint8_t)(v & 0xFFu);
            buf[at + 1u] = (uint8_t)((v >> 8) & 0xFFu);
            buf[at + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            buf[at + 3u] = (uint8_t)((v >> 24) & 0xFFu);
        }
    }
    inline bool try_get_single_imm(uint32_t, thread int64_t&) const { return false; }
    inline bool try_pop_rax_load(uint32_t) { return false; }
    inline void add_reloc(uint32_t off, uint32_t target_id, int32_t addend, uint8_t type, uint8_t tkind) {
        if (num_relocs < max_relocs) {
            relocs[num_relocs] = RelocRec{off, target_id, addend, type, tkind, 0u, 0u};
        } else {
            overflow = true;
        }
        num_relocs++;
    }

    inline void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40u | (w ? 8u : 0u) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40u) emit8(v);
    }
    inline void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40u | (w ? 8u : 0u) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        emit8(v);
    }
    inline void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        emit8((uint8_t)((mod << 6) | ((reg & 7u) << 3) | (rm & 7u)));
    }
    inline void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        emit8((uint8_t)((scale << 6) | ((idx & 7u) << 3) | (base & 7u)));
    }
    inline void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp) {
        uint8_t b3 = base & 7u;
        if (disp == 0 && b3 != 5u) {
            modrm(0u, reg_field, base);
            if (b3 == 4u) sib(0u, 4u, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1u, reg_field, base);
            if (b3 == 4u) sib(0u, 4u, base);
            emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2u, reg_field, base);
            if (b3 == 4u) sib(0u, 4u, base);
            emit32((uint32_t)disp);
        }
    }

    inline void nop() { emit8(0x90); }
    inline void ud2() { emit8(0x0F); emit8(0x0B); }
    inline void asm_barrier() {}
    inline void inline_asm(uint32_t, uint32_t) {}
    inline void clabel(uint32_t, uint32_t, uint32_t = 0u) {}
    inline void ret() { emit8(0xC3); }
    inline void leave() { emit8(0xC9); }
    inline void push(uint8_t r) { if (r >= 8u) emit8(0x41); emit8(0x50u + (r & 7u)); }
    inline void pop(uint8_t r)  { if (r >= 8u) emit8(0x41); emit8(0x58u + (r & 7u)); }

    inline void mov_rr64(uint8_t dst, uint8_t src) { rex(true, src, 0u, dst); emit8(0x89); modrm(3u, src, dst); }
    inline void mov_rr32(uint8_t dst, uint8_t src) { rex(false, src, 0u, dst); emit8(0x89); modrm(3u, src, dst); }
    inline void mov_ri64(uint8_t dst, uint64_t imm) {
        if (imm == 0ull) {
            rex(false, dst, 0u, dst); emit8(0x31); modrm(3u, dst, dst);
        } else if (imm <= 0x7FFFFFFFull) {
            rex(false, 0u, 0u, dst); emit8(0xB8u + (dst & 7u)); emit32((uint32_t)imm);
        } else if ((int64_t)imm >= -2147483648ll && (int64_t)imm <= 2147483647ll) {
            rex(true, 0u, 0u, dst); emit8(0xC7); modrm(3u, 0u, dst); emit32((uint32_t)(int32_t)imm);
        } else {
            rex(true, 0u, 0u, dst); emit8(0xB8u + (dst & 7u)); emit64(imm);
        }
    }
    inline void mov_ri32(uint8_t dst, uint32_t imm) {
        if (imm == 0u) { rex(false, dst, 0u, dst); emit8(0x31); modrm(3u, dst, dst); }
        else { rex(false, 0u, 0u, dst); emit8(0xB8u + (dst & 7u)); emit32(imm); }
    }

    inline void mov_rm64(uint8_t dst, uint8_t base, int32_t disp) { rex(true, dst, 0u, base); emit8(0x8B); emit_mem_disp(dst, base, disp); }
    inline void mov_rm32(uint8_t dst, uint8_t base, int32_t disp) { rex(false, dst, 0u, base); emit8(0x8B); emit_mem_disp(dst, base, disp); }
    inline void movsxd_rm(uint8_t dst, uint8_t base, int32_t disp) { rex(true, dst, 0u, base); emit8(0x63); emit_mem_disp(dst, base, disp); }
    inline void movsx_rm8(uint8_t dst, uint8_t base, int32_t disp) { rex(true, dst, 0u, base); emit8(0x0F); emit8(0xBE); emit_mem_disp(dst, base, disp); }
    inline void movzx_rm8(uint8_t dst, uint8_t base, int32_t disp) { rex(false, dst, 0u, base); emit8(0x0F); emit8(0xB6); emit_mem_disp(dst, base, disp); }
    inline void movsx_rm16(uint8_t dst, uint8_t base, int32_t disp) { rex(true, dst, 0u, base); emit8(0x0F); emit8(0xBF); emit_mem_disp(dst, base, disp); }
    inline void movzx_rm16(uint8_t dst, uint8_t base, int32_t disp) { rex(false, dst, 0u, base); emit8(0x0F); emit8(0xB7); emit_mem_disp(dst, base, disp); }

    inline void mov_mr64(uint8_t base, int32_t disp, uint8_t src) { rex(true, src, 0u, base); emit8(0x89); emit_mem_disp(src, base, disp); }
    inline void mov_mr32(uint8_t base, int32_t disp, uint8_t src) { rex(false, src, 0u, base); emit8(0x89); emit_mem_disp(src, base, disp); }
    inline void mov_mr16(uint8_t base, int32_t disp, uint8_t src) { emit8(0x66); rex(false, src, 0u, base); emit8(0x89); emit_mem_disp(src, base, disp); }
    inline void mov_mr8(uint8_t base, int32_t disp, uint8_t src) { if (src >= 4u || base >= 8u) rex_force(false, src, 0u, base); emit8(0x88); emit_mem_disp(src, base, disp); }

    inline void movsx_rr8(uint8_t dst, uint8_t src) { rex(true, dst, 0u, src); emit8(0x0F); emit8(0xBE); modrm(3u, dst, src); }
    inline void movzx_rr8(uint8_t dst, uint8_t src) { if (src >= 4u || dst >= 8u) rex_force(false, dst, 0u, src); emit8(0x0F); emit8(0xB6); modrm(3u, dst, src); }
    inline void movsx_rr16(uint8_t dst, uint8_t src) { rex(true, dst, 0u, src); emit8(0x0F); emit8(0xBF); modrm(3u, dst, src); }
    inline void movzx_rr16(uint8_t dst, uint8_t src) { rex(false, dst, 0u, src); emit8(0x0F); emit8(0xB7); modrm(3u, dst, src); }
    inline void movsxd_rr(uint8_t dst, uint8_t src) { rex(true, dst, 0u, src); emit8(0x63); modrm(3u, dst, src); }

    inline void lea(uint8_t dst, uint8_t base, int32_t disp, uint32_t = 0u) { rex(true, dst, 0u, base); emit8(0x8D); emit_mem_disp(dst, base, disp); }
    inline void lea_rip_reloc(uint8_t dst, uint32_t target_id, int32_t addend, uint8_t tkind) {
        rex(true, dst, 0u, 0u); emit8(0x8D); modrm(0u, dst, 5u);
        add_reloc(pos, target_id, addend - 4, R_X86_64_PC32, tkind);
        emit32(0u);
    }
    inline void mov_rip_got(uint8_t dst, uint32_t sym_id) {
        rex(true, dst, 0u, 0u); emit8(0x8B); modrm(0u, dst, 5u);
        add_reloc(pos, sym_id, -4, R_X86_64_GOTPCREL, REL_SYM);
        emit32(0u);
    }
    inline void mov_sym_32s(uint8_t dst, uint32_t sym_id) {
        rex(true, 0u, 0u, dst); emit8(0xC7); modrm(3u, 0u, dst);
        add_reloc(pos, sym_id, 0, R_X86_64_32S, REL_SYM);
        emit32(0u);
    }

    inline void alu_rr64(uint8_t op, uint8_t dst, uint8_t src) { rex(true, src, 0u, dst); emit8(op); modrm(3u, src, dst); }
    inline void alu_rr32(uint8_t op, uint8_t dst, uint8_t src) { rex(false, src, 0u, dst); emit8(op); modrm(3u, src, dst); }
    inline void alu_ri64(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(true, 0u, 0u, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3u, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3u, ext, dst); emit32((uint32_t)imm); }
    }
    inline void alu_ri32(uint8_t ext, uint8_t dst, int32_t imm) {
        rex(false, 0u, 0u, dst);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3u, ext, dst); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3u, ext, dst); emit32((uint32_t)imm); }
    }

    inline void add_rr64(uint8_t d, uint8_t s) { alu_rr64(0x01, d, s); }
    inline void sub_rr64(uint8_t d, uint8_t s) { alu_rr64(0x29, d, s); }
    inline void and_rr64(uint8_t d, uint8_t s) { alu_rr64(0x21, d, s); }
    inline void or_rr64(uint8_t d, uint8_t s)  { alu_rr64(0x09, d, s); }
    inline void xor_rr64(uint8_t d, uint8_t s) { alu_rr64(0x31, d, s); }
    inline void cmp_rr64(uint8_t d, uint8_t s) { alu_rr64(0x39, d, s); }
    inline void test_rr64(uint8_t d, uint8_t s){ alu_rr64(0x85, d, s); }

    inline void add_rr32(uint8_t d, uint8_t s) { alu_rr32(0x01, d, s); }
    inline void sub_rr32(uint8_t d, uint8_t s) { alu_rr32(0x29, d, s); }
    inline void and_rr32(uint8_t d, uint8_t s) { alu_rr32(0x21, d, s); }
    inline void or_rr32(uint8_t d, uint8_t s)  { alu_rr32(0x09, d, s); }
    inline void xor_rr32(uint8_t d, uint8_t s) { alu_rr32(0x31, d, s); }
    inline void cmp_rr32(uint8_t d, uint8_t s) { alu_rr32(0x39, d, s); }
    inline void test_rr32(uint8_t d, uint8_t s){ alu_rr32(0x85, d, s); }

    inline void add_ri64(uint8_t d, int32_t imm) { alu_ri64(0u, d, imm); }
    inline void or_ri64(uint8_t d, int32_t imm)  { alu_ri64(1u, d, imm); }
    inline void and_ri64(uint8_t d, int32_t imm) { alu_ri64(4u, d, imm); }
    inline void sub_ri64(uint8_t d, int32_t imm) { alu_ri64(5u, d, imm); }
    inline void xor_ri64(uint8_t d, int32_t imm) { alu_ri64(6u, d, imm); }
    inline void cmp_ri64(uint8_t d, int32_t imm) { alu_ri64(7u, d, imm); }
    inline void add_ri32(uint8_t d, int32_t imm) { alu_ri32(0u, d, imm); }
    inline void or_ri32(uint8_t d, int32_t imm)  { alu_ri32(1u, d, imm); }
    inline void and_ri32(uint8_t d, int32_t imm) { alu_ri32(4u, d, imm); }
    inline void sub_ri32(uint8_t d, int32_t imm) { alu_ri32(5u, d, imm); }
    inline void xor_ri32(uint8_t d, int32_t imm) { alu_ri32(6u, d, imm); }
    inline void cmp_ri32(uint8_t d, int32_t imm) { alu_ri32(7u, d, imm); }

    inline void imul_rr64(uint8_t dst, uint8_t src) { rex(true, dst, 0u, src); emit8(0x0F); emit8(0xAF); modrm(3u, dst, src); }
    inline void imul_rr32(uint8_t dst, uint8_t src) { rex(false, dst, 0u, src); emit8(0x0F); emit8(0xAF); modrm(3u, dst, src); }
    inline void imul_rri64(uint8_t dst, uint8_t src, int32_t imm) {
        rex(true, dst, 0u, src);
        if (imm >= -128 && imm <= 127) { emit8(0x6B); modrm(3u, dst, src); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x69); modrm(3u, dst, src); emit32((uint32_t)imm); }
    }

    inline void cqo() { emit8(0x48); emit8(0x99); }
    inline void cdq() { emit8(0x99); }
    inline void idiv64(uint8_t r) { rex(true, 0u, 0u, r); emit8(0xF7); modrm(3u, 7u, r); }
    inline void div64(uint8_t r)  { rex(true, 0u, 0u, r); emit8(0xF7); modrm(3u, 6u, r); }
    inline void mul64(uint8_t r)  { rex(true, 0u, 0u, r); emit8(0xF7); modrm(3u, 4u, r); }
    inline void idiv32(uint8_t r) { rex(false, 0u, 0u, r); emit8(0xF7); modrm(3u, 7u, r); }
    inline void div32(uint8_t r)  { rex(false, 0u, 0u, r); emit8(0xF7); modrm(3u, 6u, r); }
    inline void neg64(uint8_t r)  { rex(true, 0u, 0u, r); emit8(0xF7); modrm(3u, 3u, r); }
    inline void not64(uint8_t r)  { rex(true, 0u, 0u, r); emit8(0xF7); modrm(3u, 2u, r); }
    inline void neg32(uint8_t r)  { rex(false, 0u, 0u, r); emit8(0xF7); modrm(3u, 3u, r); }
    inline void not32(uint8_t r)  { rex(false, 0u, 0u, r); emit8(0xF7); modrm(3u, 2u, r); }

    inline void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0u, 0u, d); emit8(0xD3); modrm(3u, ext, d); }
    inline void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0u, 0u, d); emit8(0xD3); modrm(3u, ext, d); }
    inline void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0u, 0u, d); emit8(0xC1); modrm(3u, ext, d); emit8(imm); }
    inline void shift_i32(uint8_t ext, uint8_t d, uint8_t imm) { rex(false, 0u, 0u, d); emit8(0xC1); modrm(3u, ext, d); emit8(imm); }
    inline void shl_cl64(uint8_t d) { shift_cl64(4u, d); }
    inline void shr_cl64(uint8_t d) { shift_cl64(5u, d); }
    inline void sar_cl64(uint8_t d) { shift_cl64(7u, d); }
    inline void shl_cl32(uint8_t d) { shift_cl32(4u, d); }
    inline void shr_cl32(uint8_t d) { shift_cl32(5u, d); }
    inline void sar_cl32(uint8_t d) { shift_cl32(7u, d); }
    inline void shl_i64(uint8_t d, uint8_t i) { shift_i64(4u, d, i); }
    inline void shr_i64(uint8_t d, uint8_t i) { shift_i64(5u, d, i); }
    inline void sar_i64(uint8_t d, uint8_t i) { shift_i64(7u, d, i); }

    inline void setcc(uint8_t cc, uint8_t dst) {
        if (dst >= 4u) rex_force(false, 0u, 0u, dst);
        emit8(0x0F); emit8(0x90u + cc); modrm(3u, 0u, dst);
        movzx_rr8(dst, dst);
    }

    inline uint32_t jmp_rel32(int32_t disp = 0) { emit8(0xE9); uint32_t at = pos; emit32((uint32_t)disp); return at; }
    inline uint32_t jcc_rel32(uint8_t cc, int32_t disp = 0) { emit8(0x0F); emit8(0x80u + cc); uint32_t at = pos; emit32((uint32_t)disp); return at; }
    inline void patch_branch(uint32_t disp_at, uint32_t target_pos) {
        int32_t rel = (int32_t)target_pos - (int32_t)(disp_at + 4u);
        patch32(disp_at, (uint32_t)rel);
    }
    inline bool is_branch_unresolved(uint32_t) const { return false; }
    inline void mark_last_no_promote() {}
    inline void jt_br() {
        // lea rcx, [rip + 9] ; lea rcx, [rcx + rax*4] ; add rcx, rax ; jmp rcx (16 bytes total)
        emit8(0x48); emit8(0x8D); emit8(0x0D); emit32(9u);
        emit8(0x48); emit8(0x8D); emit8(0x0C); emit8(0x81);
        emit8(0x48); emit8(0x01); emit8(0xC1);
        emit8(0xFF); emit8(0xE1);
    }
    inline uint32_t emit_jt_slot(uint32_t def_tgt) {
        uint32_t d = jmp_rel32(0);
        patch_branch(d, def_tgt);
        return d;
    }
    inline void patch_jt_slot(uint32_t jt_base, uint32_t idx, uint32_t tgt) {
        patch_branch(jt_base + idx * 5u, tgt);
    }
    inline uint32_t jt_end_pos(uint32_t jt_base, uint32_t span) const {
        return (jt_base - 1u) + span * 5u;
    }
    inline void call_sym(uint32_t sym_id) { emit8(0xE8); add_reloc(pos, sym_id, -4, R_X86_64_PLT32, REL_SYM); emit32(0u); }
    inline void call_r64(uint8_t r) { rex(false, 0u, 0u, r); emit8(0xFF); modrm(3u, 2u, r); }

    inline void rep_movsb() { emit8(0xF3); emit8(0xA4); }
    inline void rep_stosb() { emit8(0xF3); emit8(0xAA); }

    inline void bswap32(uint8_t r) { rex(false, 0u, 0u, r); emit8(0x0F); emit8(0xC8u + (r & 7u)); }
    inline void bswap64(uint8_t r) { rex(true,  0u, 0u, r); emit8(0x0F); emit8(0xC8u + (r & 7u)); }
    inline void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0u, s); emit8(0x0F); emit8(0xBD); modrm(3u, d, s); }
    inline void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0u, s); emit8(0x0F); emit8(0xBD); modrm(3u, d, s); }
    inline void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0u, s); emit8(0x0F); emit8(0xBC); modrm(3u, d, s); }
    inline void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0u, s); emit8(0x0F); emit8(0xBC); modrm(3u, d, s); }
    inline void popcnt32(uint8_t d, uint8_t s) { emit8(0xF3); rex(false, d, 0u, s); emit8(0x0F); emit8(0xB8); modrm(3u, d, s); }
    inline void popcnt64(uint8_t d, uint8_t s) { emit8(0xF3); rex(true,  d, 0u, s); emit8(0x0F); emit8(0xB8); modrm(3u, d, s); }

    inline void sse_rr(uint8_t pfx, uint8_t op, uint8_t dst, uint8_t src) {
        if (pfx) emit8(pfx);
        rex(false, dst, 0u, src); emit8(0x0F); emit8(op); modrm(3u, dst, src);
    }
    inline void movsd_rr(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x10, d, s); }
    inline void movss_rr(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x10, d, s); }
    inline void movsd_xm(uint8_t d, uint8_t base, int32_t disp) { emit8(0xF2); rex(false, d, 0u, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp); }
    inline void movsd_mx(uint8_t base, int32_t disp, uint8_t s) { emit8(0xF2); rex(false, s, 0u, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp); }
    inline void movss_xm(uint8_t d, uint8_t base, int32_t disp) { emit8(0xF3); rex(false, d, 0u, base); emit8(0x0F); emit8(0x10); emit_mem_disp(d, base, disp); }
    inline void movss_mx(uint8_t base, int32_t disp, uint8_t s) { emit8(0xF3); rex(false, s, 0u, base); emit8(0x0F); emit8(0x11); emit_mem_disp(s, base, disp); }
    inline void movq_xr(uint8_t xd, uint8_t rs) { emit8(0x66); rex(true, xd, 0u, rs); emit8(0x0F); emit8(0x6E); modrm(3u, xd, rs); }
    inline void movq_rx(uint8_t rd, uint8_t xs) { emit8(0x66); rex(true, xs, 0u, rd); emit8(0x0F); emit8(0x7E); modrm(3u, xs, rd); }
    inline void movd_xr(uint8_t xd, uint8_t rs) { emit8(0x66); rex(false, xd, 0u, rs); emit8(0x0F); emit8(0x6E); modrm(3u, xd, rs); }
    inline void movd_rx(uint8_t rd, uint8_t xs) { emit8(0x66); rex(false, xs, 0u, rd); emit8(0x0F); emit8(0x7E); modrm(3u, xs, rd); }
    inline void addsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x58, d, s); }
    inline void subsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5C, d, s); }
    inline void mulsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x59, d, s); }
    inline void divsd(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5E, d, s); }
    inline void addss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x58, d, s); }
    inline void subss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5C, d, s); }
    inline void mulss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x59, d, s); }
    inline void divss(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5E, d, s); }
    inline void ucomisd(uint8_t d, uint8_t s) { sse_rr(0x66, 0x2E, d, s); }
    inline void ucomiss(uint8_t d, uint8_t s) { sse_rr(0x00, 0x2E, d, s); }
    inline void pxor_xx(uint8_t d, uint8_t s) { sse_rr(0x66, 0xEF, d, s); }
    inline void cvtss2sd(uint8_t d, uint8_t s) { sse_rr(0xF3, 0x5A, d, s); }
    inline void cvtsd2ss(uint8_t d, uint8_t s) { sse_rr(0xF2, 0x5A, d, s); }
    inline void cvtsi2sd64(uint8_t xd, uint8_t rs) { emit8(0xF2); rex(true, xd, 0u, rs); emit8(0x0F); emit8(0x2A); modrm(3u, xd, rs); }
    inline void cvtsi2ss64(uint8_t xd, uint8_t rs) { emit8(0xF3); rex(true, xd, 0u, rs); emit8(0x0F); emit8(0x2A); modrm(3u, xd, rs); }
    inline void cvttsd2si64(uint8_t rd, uint8_t xs) { emit8(0xF2); rex(true, rd, 0u, xs); emit8(0x0F); emit8(0x2C); modrm(3u, rd, xs); }
    inline void cvttss2si64(uint8_t rd, uint8_t xs) { emit8(0xF3); rex(true, rd, 0u, xs); emit8(0x0F); emit8(0x2C); modrm(3u, rd, xs); }
    template <typename P>
    inline void raw_bytes(P b, uint8_t n) {
        for (uint8_t i = 0u; i < n; i++) emit8(b[i]);
    }
};
