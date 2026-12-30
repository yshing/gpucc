#pragma once
#include "gpu_types.metal.h"
#include "gpu_arm64_enc.metal.h"

// ============================================================
// Parallel GPU Mach-O 64-bit ARM64 Relocatable Object (.o) Emitter
// Sections: __TEXT,__text, __TEXT,__const, __DATA,__data, __DATA,__bss
// Zero recursion, zero `double`!
// ============================================================

constant constexpr uint32_t MO_MH_MAGIC_64     = 0xFEEDFACFu;
constant constexpr uint32_t MO_CPU_TYPE_ARM64  = 0x0100000Cu;
constant constexpr uint32_t MO_CPU_SUBTYPE_ALL = 0u;
constant constexpr uint32_t MO_MH_OBJECT       = 1u;

constant constexpr uint32_t MO_LC_SEGMENT_64   = 0x19u;
constant constexpr uint32_t MO_LC_SYMTAB       = 0x02u;
constant constexpr uint32_t MO_LC_DYSYMTAB     = 0x0Bu;
constant constexpr uint32_t MO_LC_BUILD_VER    = 0x32u;
constant constexpr uint32_t MO_PLATFORM_MACOS  = 1u;

constant constexpr uint32_t MO_S_REGULAR       = 0x0u;
constant constexpr uint32_t MO_S_ZEROFILL      = 0x1u;
constant constexpr uint32_t MO_S_ATTR_PURE_INS = 0x80000000u;
constant constexpr uint32_t MO_S_ATTR_SOME_INS = 0x00000400u;

constant constexpr uint8_t  MO_N_UNDF          = 0x00u;
constant constexpr uint8_t  MO_N_SECT          = 0x0Eu;
constant constexpr uint8_t  MO_N_EXT           = 0x01u;

constant constexpr uint32_t MO_RELOC_ADDEND    = 10u;

// Helper writers
inline void mo_w16(device uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v); p[1] = uint8_t(v >> 8);
}
inline void mo_w32(device uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
}
inline void mo_w64(device uint8_t* p, uint64_t v) {
    mo_w32(p, uint32_t(v)); mo_w32(p + 4u, uint32_t(v >> 32));
}
inline void mo_wstr16(device uint8_t* p, constant const char* s) {
    uint32_t i = 0u;
    for (; i < 16u && s[i] != '\0'; i++) p[i] = uint8_t(s[i]);
    for (; i < 16u; i++) p[i] = 0u;
}
inline void mo_write_reloc(device uint8_t* p, int32_t addr, uint32_t symnum, uint32_t pcrel, uint32_t len, uint32_t ext, uint32_t rtype) {
    uint32_t info = (symnum & 0x00FFFFFFu) | ((pcrel & 1u) << 24) | ((len & 3u) << 25) | ((ext & 1u) << 27) | ((rtype & 0xFu) << 28);
    if (((ulong)p & 7ull) == 0ull) {
        *((device uint64_t*)p) = uint64_t(uint32_t(addr)) | (uint64_t(info) << 32);
    } else {
        mo_w32(p, uint32_t(addr));
        mo_w32(p + 4u, info);
    }
}
inline void mo_write_nlist64(device uint8_t* p, uint32_t strx, uint8_t ntype, uint8_t nsect, uint16_t ndesc, uint64_t nval) {
    if (((ulong)p & 7ull) == 0ull) {
        device uint64_t* dst = (device uint64_t*)p;
        dst[0] = uint64_t(strx) | (uint64_t(ntype) << 32) | (uint64_t(nsect) << 40) | (uint64_t(ndesc) << 48);
        dst[1] = nval;
    } else {
        mo_w32(p, strx);
        p[4] = ntype;
        p[5] = nsect;
        mo_w16(p + 6u, ndesc);
        mo_w64(p + 8u, nval);
    }
}

inline void mo_copy_strided(
    device uint8_t* dst, device const uint8_t* src, uint32_t len, uint32_t tid, uint32_t stride)
{
    if ((((ulong)dst | (ulong)src) & 3ull) == 0ull) {
        uint32_t nwords = len >> 2;
        device uint32_t* dst32 = (device uint32_t*)dst;
        device const uint32_t* src32 = (device const uint32_t*)src;
        for (uint32_t i = tid; i < nwords; i += stride) dst32[i] = src32[i];
        uint32_t tail = nwords << 2;
        for (uint32_t i = tail + tid; i < len; i += stride) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < len; i += stride) dst[i] = src[i];
    }
}

inline uint32_t mo_tg_exc_sum_256(
    uint32_t v, uint32_t tid, threadgroup uint32_t* s_warp, thread uint32_t& block_total)
{
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    uint32_t ws   = simd_prefix_exclusive_sum(v);
    uint32_t wtot = simd_sum(v);
    if (lane == 31u) s_warp[wid] = wtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint32_t x  = (lane < 8u) ? s_warp[lane] : 0u;
        uint32_t xp = simd_prefix_exclusive_sum(x);
        uint32_t xt = simd_sum(x);
        if (lane < 8u) s_warp[lane] = xp;
        if (lane == 0u) s_warp[8] = xt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    block_total = s_warp[8];
    return s_warp[wid] + ws;
}

// Compute effective Mach-O symbol name length (prepends '_' unless asm_name starts with '_' or is set)
inline uint32_t mo_sym_name_len(SymRec s, device const TuEnv& env, device const char* d_src) {
    if (s.asm_name_len > 0u) return s.asm_name_len;
    (void)env; (void)d_src;
    return s.name_len + 1u; // prepend '_'
}

inline uint32_t mo_copy_sym_name(device uint8_t* dst, SymRec s, device const TuEnv& env, device const char* d_src) {
    if (s.asm_name_len > 0u) {
        device const char* nm = tu_str_ptr(env, d_src, s.asm_name_off);
        for (uint32_t i = 0u; i < s.asm_name_len; i++) dst[i] = uint8_t(nm[i]);
        dst[s.asm_name_len] = 0u;
        return s.asm_name_len + 1u;
    }
    dst[0] = uint8_t('_');
    device const char* nm = tu_str_ptr(env, d_src, s.name_off);
    for (uint32_t i = 0u; i < s.name_len; i++) dst[1u + i] = uint8_t(nm[i]);
    dst[1u + s.name_len] = 0u;
    return s.name_len + 2u;
}

inline uint32_t mo_align(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

// Count how many 8-byte Mach-O relocation_info entries a RelocRec expands to
inline uint32_t mo_reloc_entries_for_text(RelocRec rr) {
    if (rr.type == MO_ARM64_BRANCH26 || rr.type == MO_ARM64_GOT_LOAD_PAGE21 || rr.type == MO_ARM64_GOT_LOAD_PAGEOFF12) {
        return 1u;
    }
    int32_t eff_add = (rr.target_kind == REL_SYM) ? rr.addend : (rr.addend + int32_t(rr.target_id));
    return (eff_add != 0) ? 2u : 1u;
}

struct MachoLayoutDesc {
    uint32_t out_off;
    uint32_t out_size;
    uint32_t text_off;
    uint32_t text_size;
    uint32_t const_off;
    uint32_t const_size;
    uint32_t data_off;
    uint32_t data_size;
    uint32_t bss_size;
    uint32_t text_rel_off;
    uint32_t text_rel_cnt;
    uint32_t data_rel_off;
    uint32_t data_rel_cnt;
    uint32_t symtab_off;
    uint32_t n_local;
    uint32_t n_extdef;
    uint32_t n_undef;
    uint32_t strtab_off;
    uint32_t strtab_size;
    uint32_t pad;
};

struct MachoLayoutArgs {
    device const TuDesc*   d_tus;
    device TuEnv*          d_envs;
    device FuncJob*        d_jobs;
    device const RelocRec* d_reloc_arena;
    device const char*     d_src;
    device MachoLayoutDesc* d_out;
    device uint32_t*       d_tu_sizes;
    device uint32_t*       d_func_rel_off;
    uint32_t               num_tus;
    uint32_t               total_jobs;
};

struct MachoEmitTusArgs {
    device const TuDesc*    d_tus;
    device TuEnv*           d_envs;
    device const FuncJob*   d_jobs;
    device const uint8_t*   d_code_arena;
    device const RelocRec*  d_reloc_arena;
    device const char*      d_src;
    device MachoLayoutDesc* d_out;
    device const uint32_t*  d_tu_offsets;
    device uint8_t*         d_buf;
    device uint32_t*        d_sym_to_idx;
    uint32_t                num_tus;
    uint32_t                max_syms_per_tu;
};

struct MachoEmitFuncsArgs {
    device const TuEnv*     d_envs;
    device const FuncJob*   d_jobs;
    device const uint8_t*   d_code_arena;
    device const RelocRec*  d_reloc_arena;
    device const MachoLayoutDesc* d_out;
    device uint8_t*         d_buf;
    device const uint32_t*  d_sym_to_idx;
    device const uint32_t*  d_func_rel_off;
    uint32_t                num_jobs;
    uint32_t                max_syms_per_tu;
};

// Fixed header size: mach_header_64(32) + LC_SEGMENT_64(72 + 4*80 = 392) + LC_BUILD_VERSION(24) + LC_SYMTAB(24) + LC_DYSYMTAB(80) = 552 -> align16 = 560
constant constexpr uint32_t MO_CMDS_SIZE   = 392u + 24u + 24u + 80u; // 520
constant constexpr uint32_t MO_HEADER_END  = 32u + MO_CMDS_SIZE;     // 552
constant constexpr uint32_t MO_TEXT_START  = 560u;                   // 16-byte aligned!

// Local section anchor symbols (always slots 0, 1, 2 in nlist64 table!)
// 0 = l__rodata (__TEXT,__const, val=const_vmaddr)
// 1 = l__data   (__DATA,__data,  val=data_vmaddr)
// 2 = l__bss    (__DATA,__bss,   val=bss_vmaddr)
constant constexpr uint32_t MO_SEC_SYM_RODATA = 0u;
constant constexpr uint32_t MO_SEC_SYM_DATA   = 1u;
constant constexpr uint32_t MO_SEC_SYM_BSS    = 2u;

kernel void k_macho_layout_tus(
    constant MachoLayoutArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (bid >= a.num_tus) return;
    uint32_t tu = bid;
    TuDesc td = a.d_tus[tu];
    device TuEnv& env = a.d_envs[tu];

    threadgroup uint32_t s_warp0[9];
    threadgroup uint32_t s_warp1[9];
    threadgroup uint32_t s_big_list[256];
    threadgroup uint32_t s_big_cnt;
    threadgroup uint32_t s_text_off;
    threadgroup uint32_t s_text_rel_cnt;
    threadgroup uint32_t s_n_local;
    threadgroup uint32_t s_n_extdef;
    threadgroup uint32_t s_n_undef;
    threadgroup uint32_t s_str_sz;
    threadgroup uint32_t s_any_alias;

    if (tid == 0u) {
        s_big_cnt      = 0u;
        s_text_off     = 0u;
        s_text_rel_cnt = 0u;
        s_n_local      = 3u; // 3 section anchors
        s_n_extdef     = 0u;
        s_n_undef      = 0u;
        // strtab starts with "\0l__rodata\0l__data\0l__bss\0" = 27 bytes
        s_str_sz       = 1u + 10u + 8u + 7u;
        s_any_alias    = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel __TEXT,__text layout & expanded relocation counting across chunks of 256 functions
    uint32_t fc = td.func_count;
    uint32_t fs_base = td.func_start;
    for (uint32_t base = 0u; base < fc; base += 256u) {
        uint32_t j = base + tid;
        bool active = false;
        uint32_t clen = 0u;
        uint32_t rcnt_exp = 0u;
        uint32_t sym_id = 0u;
        if (j < fc) {
            device FuncJob& fj = a.d_jobs[fs_base + j];
            uint32_t ff = fj.func_flags;
            if (!(ff & 16u)) {
                sym_id = fj.sym_id;
                if (ff & 64u) {
                    env.syms[sym_id].is_defined = 0u;
                    env.syms[sym_id].section = SEC_UNDEF;
                } else {
                    active = true;
                    clen = fj.code_len;
                    uint32_t rcnt = fj.reloc_count;
                    if (rcnt <= 128u) {
                        uint32_t roff = fj.reloc_off;
                        for (uint32_t r = 0u; r < rcnt; r++) {
                            rcnt_exp += mo_reloc_entries_for_text(a.d_reloc_arena[roff + r]);
                        }
                    } else {
                        uint32_t slot = atomicAdd(&s_big_cnt, 1u);
                        s_big_list[slot] = tid;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively count expanded relocs for any large functions (rcnt > 128)
        uint32_t nb = s_big_cnt;
        for (uint32_t bi = 0u; bi < nb; bi++) {
            uint32_t bt = s_big_list[bi];
            FuncJob bfj = a.d_jobs[fs_base + base + bt];
            uint32_t part = 0u;
            uint32_t brcnt = bfj.reloc_count;
            uint32_t broff = bfj.reloc_off;
            for (uint32_t r = tid; r < brcnt; r += 256u) {
                part += mo_reloc_entries_for_text(a.d_reloc_arena[broff + r]);
            }
            uint32_t wp = simd_sum(part);
            if ((tid & 31u) == 0u) s_warp0[tid >> 5] = wp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == bt) {
                uint32_t tot = 0u;
                for (uint32_t w = 0u; w < 8u; w++) tot += s_warp0[w];
                rcnt_exp = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint32_t cur_text = mo_align(s_text_off, 4u);
        uint32_t cur_trel = s_text_rel_cnt;
        uint32_t alen = active ? mo_align(clen, 4u) : 0u;
        uint32_t tot_a = 0u, tot_r = 0u;
        uint32_t ex_a = mo_tg_exc_sum_256(alen, tid, s_warp0, tot_a);
        uint32_t ex_r = mo_tg_exc_sum_256(rcnt_exp, tid, s_warp1, tot_r);

        uint32_t my_end = 0u;
        if (active) {
            uint32_t my_off = cur_text + ex_a;
            my_end = my_off + clen;
            a.d_jobs[fs_base + j].text_sec_off = my_off;
            a.d_func_rel_off[fs_base + j] = cur_trel + ex_r; // expanded entry index!
            device SymRec& fs = env.syms[sym_id];
            fs.val = int64_t(my_off);
            fs.section = SEC_TEXT;
            fs.is_defined = 1u;
        }
        uint32_t wmax = simd_max(my_end);
        if ((tid & 31u) == 0u && wmax > 0u) atomicMax(&s_text_off, wmax);
        if (tid == 0u) {
            s_text_rel_cnt = cur_trel + tot_r;
            s_big_cnt = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Ensure function symbol updates in device memory are visible across the threadgroup
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Parallel alias resolution (read-only hash lookup to avoid racing hot_cache) + symbol counting
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t my_loc = 0u, my_ext = 0u, my_und = 0u, my_str = 0u, my_alias = 0u;
    for (uint32_t i = tid; i < nsyms; i += 256u) {
        device SymRec& s = env.syms[i];
        if (s.is_alias && s.alias_len > 0u) {
            my_alias = 1u;
            device const char* anm = tu_str_ptr(env, a.d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, a.d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section = env.syms[tsid].section; s.val = env.syms[tsid].val; s.is_defined = 1u;
            } else {
                s.is_defined = 0u; s.section = SEC_UNDEF;
            }
        }
        SymRec sr = s;
        if ((sr.kind != SYM_VAR && sr.kind != SYM_FUNC) || sr.linkage == LINK_LOCAL) continue;
        if (sr.is_defined && sr.section != SEC_UNDEF) {
            if (sr.linkage == LINK_STATIC) my_loc++;
            else my_ext++;
        } else {
            if (sr.linkage == LINK_STATIC) my_loc++;
            else my_und++;
        }
        my_str += mo_sym_name_len(sr, env, a.d_src) + 1u;
    }

    if (my_alias) atomicOr(&s_any_alias, 1u);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (s_any_alias) {
        // Resolve chained aliases and recount cleanly
        for (uint32_t i = tid; i < nsyms; i += 256u) {
            device SymRec& s = env.syms[i];
            if (!s.is_alias || s.alias_len == 0u || s.is_defined) continue;
            device const char* anm = tu_str_ptr(env, a.d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, a.d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section = env.syms[tsid].section; s.val = env.syms[tsid].val; s.is_defined = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        my_loc = 0u; my_ext = 0u; my_und = 0u; my_str = 0u;
        for (uint32_t i = tid; i < nsyms; i += 256u) {
            SymRec sr = env.syms[i];
            if ((sr.kind != SYM_VAR && sr.kind != SYM_FUNC) || sr.linkage == LINK_LOCAL) continue;
            if (sr.is_defined && sr.section != SEC_UNDEF) {
                if (sr.linkage == LINK_STATIC) my_loc++;
                else my_ext++;
            } else {
                if (sr.linkage == LINK_STATIC) my_loc++;
                else my_und++;
            }
            my_str += mo_sym_name_len(sr, env, a.d_src) + 1u;
        }
    }

    uint32_t w_loc = simd_sum(my_loc);
    uint32_t w_ext = simd_sum(my_ext);
    uint32_t w_und = simd_sum(my_und);
    uint32_t w_str = simd_sum(my_str);
    if ((tid & 31u) == 0u) {
        if (w_loc) atomicAdd(&s_n_local, w_loc);
        if (w_ext) atomicAdd(&s_n_extdef, w_ext);
        if (w_und) atomicAdd(&s_n_undef, w_und);
        if (w_str) atomicAdd(&s_str_sz, w_str);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t text_off     = s_text_off;
        uint32_t text_rel_cnt = s_text_rel_cnt;
        uint32_t n_local      = s_n_local;
        uint32_t n_extdef     = s_n_extdef;
        uint32_t n_undef      = s_n_undef;
        uint32_t str_sz       = s_str_sz;

        uint32_t text_sz      = mo_align(text_off, 16u);
        uint32_t const_sz     = mo_align(env.rodata_size, 16u);
        uint32_t data_sz      = mo_align(env.data_size, 16u);
        uint32_t bss_sz       = mo_align(env.bss_size, 16u);
        uint32_t data_rel_cnt = env.num_data_relocs;

        uint32_t cur = MO_TEXT_START;
        uint32_t f_text   = cur; cur += text_sz;
        uint32_t f_const  = cur; cur += const_sz;
        uint32_t f_data   = cur; cur += data_sz;
        uint32_t f_trel   = cur; cur += text_rel_cnt * 8u;
        uint32_t f_drel   = cur; cur += data_rel_cnt * 8u;
        cur = mo_align(cur, 8u);
        uint32_t f_symtab = cur; cur += (n_local + n_extdef + n_undef) * 16u;
        uint32_t f_strtab = cur; cur += mo_align(str_sz, 8u);

        MachoLayoutDesc d = {};
        d.out_size     = cur;
        d.text_off     = f_text;
        d.text_size    = text_off;
        d.const_off    = f_const;
        d.const_size   = env.rodata_size;
        d.data_off     = f_data;
        d.data_size    = env.data_size;
        d.bss_size     = bss_sz;
        d.text_rel_off = f_trel;
        d.text_rel_cnt = text_rel_cnt;
        d.data_rel_off = f_drel;
        d.data_rel_cnt = data_rel_cnt;
        d.symtab_off   = f_symtab;
        d.n_local      = n_local;
        d.n_extdef     = n_extdef;
        d.n_undef      = n_undef;
        d.strtab_off   = f_strtab;
        d.strtab_size  = mo_align(str_sz, 8u);
        a.d_out[tu]    = d;
        a.d_tu_sizes[tu] = cur;
    }
}

kernel void k_macho_emit_tus(
    constant MachoEmitTusArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bsz [[threads_per_threadgroup]])
{
    uint32_t tu = bid;
    if (tu >= a.num_tus) return;
    device TuEnv& env = a.d_envs[tu];
    MachoLayoutDesc d = a.d_out[tu];
    uint32_t out_off = a.d_tu_offsets[tu];
    if (tid == 0u) a.d_out[tu].out_off = out_off;

    device uint8_t* base = a.d_buf + out_off;
    device uint32_t* sym_map = a.d_sym_to_idx + (size_t)tu * a.max_syms_per_tu;

    // Virtual addresses inside the object file (contiguous layout)
    uint64_t vm_text  = 0ull;
    uint64_t vm_const = mo_align(d.text_size, 16u);
    uint64_t vm_data  = vm_const + mo_align(d.const_size, 16u);
    uint64_t vm_bss   = vm_data + mo_align(d.data_size, 16u);
    uint64_t vm_total = vm_bss + d.bss_size;

    threadgroup uint32_t s_warp0[9];
    threadgroup uint32_t s_warp1[9];

    // Copy __TEXT,__const and __DATA,__data in parallel (word-aligned fast path)
    mo_copy_strided(base + d.const_off, env.rodata, d.const_size, tid, bsz);
    mo_copy_strided(base + d.data_off,  env.data,   d.data_size,  tid, bsz);

    device uint8_t* strp = base + d.strtab_off;
    device uint8_t* symp = base + d.symtab_off;

    if (tid == 0u) {
        // mach_header_64 (32 bytes)
        mo_w32(base + 0u,  MO_MH_MAGIC_64);
        mo_w32(base + 4u,  MO_CPU_TYPE_ARM64);
        mo_w32(base + 8u,  MO_CPU_SUBTYPE_ALL);
        mo_w32(base + 12u, MO_MH_OBJECT);
        mo_w32(base + 16u, 4u);            // ncmds
        mo_w32(base + 20u, MO_CMDS_SIZE);  // sizeofcmds
        mo_w32(base + 24u, 0u);            // flags
        mo_w32(base + 28u, 0u);            // reserved

        // LC_SEGMENT_64 (72 + 4*80 = 392 bytes)
        device uint8_t* seg = base + 32u;
        mo_w32(seg + 0u,  MO_LC_SEGMENT_64);
        mo_w32(seg + 4u,  392u);
        mo_wstr16(seg + 8u, "");
        mo_w64(seg + 24u, 0ull);
        mo_w64(seg + 32u, vm_total);
        mo_w64(seg + 40u, uint64_t(MO_TEXT_START));
        mo_w64(seg + 48u, uint64_t((d.data_off + mo_align(d.data_size, 16u)) - MO_TEXT_START));
        mo_w32(seg + 56u, 7u); // maxprot rwx
        mo_w32(seg + 60u, 7u); // initprot rwx
        mo_w32(seg + 64u, 4u); // nsects
        mo_w32(seg + 68u, 0u); // flags

        // Section 1: __TEXT,__text
        device uint8_t* s1 = seg + 72u;
        mo_wstr16(s1 + 0u,  "__text");
        mo_wstr16(s1 + 16u, "__TEXT");
        mo_w64(s1 + 32u, vm_text);
        mo_w64(s1 + 40u, uint64_t(d.text_size));
        mo_w32(s1 + 48u, d.text_off);
        mo_w32(s1 + 52u, 4u); // align 2^4 = 16
        mo_w32(s1 + 56u, d.text_rel_cnt > 0u ? d.text_rel_off : 0u);
        mo_w32(s1 + 60u, d.text_rel_cnt);
        mo_w32(s1 + 64u, MO_S_REGULAR | MO_S_ATTR_PURE_INS | MO_S_ATTR_SOME_INS);

        // Section 2: __TEXT,__const
        device uint8_t* s2 = s1 + 80u;
        mo_wstr16(s2 + 0u,  "__const");
        mo_wstr16(s2 + 16u, "__TEXT");
        mo_w64(s2 + 32u, vm_const);
        mo_w64(s2 + 40u, uint64_t(d.const_size));
        mo_w32(s2 + 48u, d.const_off);
        mo_w32(s2 + 52u, 4u);
        mo_w32(s2 + 56u, 0u);
        mo_w32(s2 + 60u, 0u);
        mo_w32(s2 + 64u, MO_S_REGULAR);

        // Section 3: __DATA,__data
        device uint8_t* s3 = s2 + 80u;
        mo_wstr16(s3 + 0u,  "__data");
        mo_wstr16(s3 + 16u, "__DATA");
        mo_w64(s3 + 32u, vm_data);
        mo_w64(s3 + 40u, uint64_t(d.data_size));
        mo_w32(s3 + 48u, d.data_off);
        mo_w32(s3 + 52u, 4u);
        mo_w32(s3 + 56u, d.data_rel_cnt > 0u ? d.data_rel_off : 0u);
        mo_w32(s3 + 60u, d.data_rel_cnt);
        mo_w32(s3 + 64u, MO_S_REGULAR);

        // Section 4: __DATA,__bss
        device uint8_t* s4 = s3 + 80u;
        mo_wstr16(s4 + 0u,  "__bss");
        mo_wstr16(s4 + 16u, "__DATA");
        mo_w64(s4 + 32u, vm_bss);
        mo_w64(s4 + 40u, uint64_t(d.bss_size));
        mo_w32(s4 + 48u, 0u);
        mo_w32(s4 + 52u, 4u);
        mo_w32(s4 + 56u, 0u);
        mo_w32(s4 + 60u, 0u);
        mo_w32(s4 + 64u, MO_S_ZEROFILL);

        // LC_BUILD_VERSION (24 bytes)
        device uint8_t* bv = seg + 392u;
        mo_w32(bv + 0u,  MO_LC_BUILD_VER);
        mo_w32(bv + 4u,  24u);
        mo_w32(bv + 8u,  MO_PLATFORM_MACOS);
        mo_w32(bv + 12u, 0x000E0000u); // minos 14.0.0
        mo_w32(bv + 16u, 0x000E0000u); // sdk   14.0.0
        mo_w32(bv + 20u, 0u);          // ntools

        // LC_SYMTAB (24 bytes)
        uint32_t total_syms = d.n_local + d.n_extdef + d.n_undef;
        device uint8_t* st = bv + 24u;
        mo_w32(st + 0u,  MO_LC_SYMTAB);
        mo_w32(st + 4u,  24u);
        mo_w32(st + 8u,  d.symtab_off);
        mo_w32(st + 12u, total_syms);
        mo_w32(st + 16u, d.strtab_off);
        mo_w32(st + 20u, d.strtab_size);

        // LC_DYSYMTAB (80 bytes)
        device uint8_t* dst = st + 24u;
        mo_w32(dst + 0u,  MO_LC_DYSYMTAB);
        mo_w32(dst + 4u,  80u);
        mo_w32(dst + 8u,  0u);                       // ilocalsym
        mo_w32(dst + 12u, d.n_local);                // nlocalsym
        mo_w32(dst + 16u, d.n_local);                // iextdefsym
        mo_w32(dst + 20u, d.n_extdef);               // nextdefsym
        mo_w32(dst + 24u, d.n_local + d.n_extdef);   // iundefsym
        mo_w32(dst + 28u, d.n_undef);                // nundefsym

        // 3 local section anchor symbols + leading string table entries
        strp[0] = 0u;
        uint32_t str_pos = 1u;
        constant const char* s_ro = "l__rodata";
        constant const char* s_da = "l__data";
        constant const char* s_bs = "l__bss";
        uint32_t o_ro = str_pos; for (uint32_t i = 0u; i < 10u; i++) strp[str_pos++] = uint8_t(s_ro[i]);
        uint32_t o_da = str_pos; for (uint32_t i = 0u; i < 8u; i++)  strp[str_pos++] = uint8_t(s_da[i]);
        uint32_t o_bs = str_pos; for (uint32_t i = 0u; i < 7u; i++)  strp[str_pos++] = uint8_t(s_bs[i]);
        mo_write_nlist64(symp + MO_SEC_SYM_RODATA * 16u, o_ro, MO_N_SECT, 2u, 0u, vm_const);
        mo_write_nlist64(symp + MO_SEC_SYM_DATA   * 16u, o_da, MO_N_SECT, 3u, 0u, vm_data);
        mo_write_nlist64(symp + MO_SEC_SYM_BSS    * 16u, o_bs, MO_N_SECT, 4u, 0u, vm_bss);
    }

    // Parallel string table + nlist64 emission in strict Mach-O order: locals, extdefs, undefs
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t loc_cur = 3u;
    uint32_t ext_cur = d.n_local;
    uint32_t und_cur = d.n_local + d.n_extdef;
    uint32_t str_cur = 1u + 10u + 8u + 7u;

    for (uint32_t base_i = 0u; base_i < nsyms; base_i += 256u) {
        uint32_t i = base_i + tid;
        bool keep = false;
        uint32_t cls = 0u; // 0 = loc, 1 = ext, 2 = und
        uint32_t nlen = 0u;
        SymRec s = {};
        if (i < nsyms) {
            s = env.syms[i];
            if ((s.kind == SYM_VAR || s.kind == SYM_FUNC) && s.linkage != LINK_LOCAL) {
                keep = true;
                nlen = mo_sym_name_len(s, env, a.d_src);
                if (s.is_defined && s.section != SEC_UNDEF) {
                    cls = (s.linkage == LINK_STATIC) ? 0u : 1u;
                } else {
                    cls = (s.linkage == LINK_STATIC) ? 0u : 2u;
                }
            }
        }
        // Pack 3 counts into one uint32_t (10 bits each; max chunk sum is 256 < 1024)
        uint32_t pack_in = keep ? (cls == 0u ? (1u << 20) : (cls == 1u ? (1u << 10) : 1u)) : 0u;
        uint32_t slen_in = keep ? (nlen + 1u) : 0u;
        uint32_t pack_tot = 0u, str_tot = 0u;
        uint32_t pack_ex = mo_tg_exc_sum_256(pack_in, tid, s_warp0, pack_tot);
        uint32_t str_ex  = mo_tg_exc_sum_256(slen_in, tid, s_warp1, str_tot);

        if (i < nsyms) {
            if (!keep) {
                sym_map[i] = 0u;
            } else {
                uint32_t so = str_cur + str_ex;
                mo_copy_sym_name(strp + so, s, env, a.d_src);
                uint32_t mi = 0u;
                uint8_t ntype = 0u, nsect = 0u;
                uint64_t val = 0ull;
                if (s.is_defined && s.section != SEC_UNDEF) {
                    nsect = 1u;
                    val = uint64_t(s.val);
                    if (s.section == SEC_TEXT)        { nsect = 1u; val += vm_text; }
                    else if (s.section == SEC_RODATA) { nsect = 2u; val += vm_const; }
                    else if (s.section == SEC_DATA)   { nsect = 3u; val += vm_data; }
                    else if (s.section == SEC_BSS)    { nsect = 4u; val += vm_bss; }
                    else if (s.section >= SEC_FIRST_CUSTOM) {
                        if (s.kind == SYM_FUNC) { nsect = 1u; val += vm_text; }
                        else { nsect = 3u; val += vm_data; }
                    }
                    if (cls == 0u) {
                        mi = loc_cur + (pack_ex >> 20);
                        ntype = MO_N_SECT;
                    } else {
                        mi = ext_cur + ((pack_ex >> 10) & 0x3FFu);
                        ntype = MO_N_SECT | MO_N_EXT;
                    }
                } else if (cls == 0u) {
                    mi = loc_cur + (pack_ex >> 20);
                    ntype = MO_N_UNDF;
                } else {
                    mi = und_cur + (pack_ex & 0x3FFu);
                    ntype = MO_N_UNDF | MO_N_EXT;
                }
                sym_map[i] = mi;
                mo_write_nlist64(symp + mi * 16u, so, ntype, nsect, 0u, val);
            }
        }
        loc_cur += (pack_tot >> 20);
        ext_cur += ((pack_tot >> 10) & 0x3FFu);
        und_cur += (pack_tot & 0x3FFu);
        str_cur += str_tot;
    }

    // Ensure env.data copy and sym_map writes are visible before emitting data relocations
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Parallel __DATA,__data relocations (ARM64_RELOC_UNSIGNED, length=3 -> 8 bytes, addend inline in data!)
    for (uint32_t r = tid; r < d.data_rel_cnt; r += bsz) {
        RelocRec rr = env.data_relocs[r];
        uint32_t symnum = 0u;
        int64_t inline_add = int64_t(rr.addend);
        if (rr.target_kind == REL_SYM) {
            symnum = sym_map[rr.target_id];
        } else if (rr.target_kind == REL_RODATA) {
            symnum = MO_SEC_SYM_RODATA;
            inline_add += int64_t(rr.target_id);
        } else if (rr.target_kind == REL_DATA) {
            symnum = MO_SEC_SYM_DATA;
            inline_add += int64_t(rr.target_id);
        } else if (rr.target_kind == REL_BSS) {
            symnum = MO_SEC_SYM_BSS;
            inline_add += int64_t(rr.target_id);
        }
        if (rr.offset + 8u <= d.data_size) {
            mo_w64(base + d.data_off + rr.offset, uint64_t(inline_add));
        }
        mo_write_reloc(base + d.data_rel_off + r * 8u, int32_t(rr.offset), symnum, 0u, 3u, 1u, MO_ARM64_UNSIGNED);
    }
}

kernel void k_macho_emit_funcs(
    constant MachoEmitFuncsArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint ngr [[threadgroups_per_grid]])
{
    uint32_t lane = tid & 31u;
    uint32_t w_stride = ngr * 4u;
    for (uint32_t gid = bid * 4u + (tid >> 5); gid < a.num_jobs; gid += w_stride) {
        FuncJob fj = a.d_jobs[gid];
        if ((fj.func_flags & 16u) || (fj.func_flags & 64u)) continue;
        uint32_t tu = fj.tu_id;
        MachoLayoutDesc d = a.d_out[tu];
        device uint8_t* base = a.d_buf + d.out_off;
        device const uint32_t* sym_map = a.d_sym_to_idx + (size_t)tu * a.max_syms_per_tu;

        // Cooperative 32-lane machine code copy (4-byte word fast path when aligned)
        mo_copy_strided(base + d.text_off + fj.text_sec_off, a.d_code_arena + fj.code_off, fj.code_len, lane, 32u);

        // Cooperative 32-lane expanded Mach-O relocation_info emission
        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t wr = a.d_func_rel_off[gid];
            device uint8_t* trel_base = base + d.text_rel_off;
            uint32_t f_tso = fj.text_sec_off;
            uint32_t f_roff = fj.reloc_off;
            for (uint32_t rbase = 0u; rbase < rcnt; rbase += 32u) {
                uint32_t r = rbase + lane;
                bool valid = (r < rcnt);
                RelocRec rr = {};
                uint32_t entries = 0u;
                if (valid) {
                    rr = a.d_reloc_arena[f_roff + r];
                    entries = mo_reloc_entries_for_text(rr);
                }
                uint32_t ex = simd_prefix_exclusive_sum(entries);
                uint32_t wtot = simd_sum(entries);
                if (valid) {
                    uint32_t roff = f_tso + rr.offset;
                    uint32_t symnum = 0u;
                    int32_t addend = rr.addend;
                    if (rr.target_kind == REL_SYM) {
                        symnum = sym_map[rr.target_id];
                    } else if (rr.target_kind == REL_RODATA) {
                        symnum = MO_SEC_SYM_RODATA;
                        addend += int32_t(rr.target_id);
                    } else if (rr.target_kind == REL_DATA) {
                        symnum = MO_SEC_SYM_DATA;
                        addend += int32_t(rr.target_id);
                    } else if (rr.target_kind == REL_BSS) {
                        symnum = MO_SEC_SYM_BSS;
                        addend += int32_t(rr.target_id);
                    }
                    device uint8_t* rp = trel_base + (wr + ex) * 8u;
                    if (rr.type == MO_ARM64_BRANCH26) {
                        mo_write_reloc(rp, int32_t(roff), symnum, 1u, 2u, 1u, MO_ARM64_BRANCH26);
                    } else if (rr.type == MO_ARM64_GOT_LOAD_PAGE21) {
                        mo_write_reloc(rp, int32_t(roff), symnum, 1u, 2u, 1u, MO_ARM64_GOT_LOAD_PAGE21);
                    } else if (rr.type == MO_ARM64_GOT_LOAD_PAGEOFF12) {
                        mo_write_reloc(rp, int32_t(roff), symnum, 0u, 2u, 1u, MO_ARM64_GOT_LOAD_PAGEOFF12);
                    } else if (rr.type == MO_ARM64_PAGE21) {
                        if (addend != 0) {
                            mo_write_reloc(rp, int32_t(roff), uint32_t(addend), 0u, 2u, 0u, MO_RELOC_ADDEND);
                            rp += 8u;
                        }
                        mo_write_reloc(rp, int32_t(roff), symnum, 1u, 2u, 1u, MO_ARM64_PAGE21);
                    } else if (rr.type == MO_ARM64_PAGEOFF12) {
                        if (addend != 0) {
                            mo_write_reloc(rp, int32_t(roff), uint32_t(addend), 0u, 2u, 0u, MO_RELOC_ADDEND);
                            rp += 8u;
                        }
                        mo_write_reloc(rp, int32_t(roff), symnum, 0u, 2u, 1u, MO_ARM64_PAGEOFF12);
                    }
                }
                wr += wtot;
            }
        }
    }
}
