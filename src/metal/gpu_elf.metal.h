#pragma once
#include "gpu_x86_enc.metal.h"
#include "gpu_types.metal.h"

// ============================================================
// Parallel GPU ELF64 Relocatable Object (.o) Builder - Metal
// ============================================================

struct __attribute__((packed)) Elf64_Ehdr_Dev {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct __attribute__((packed)) Elf64_Shdr_Dev {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct __attribute__((packed)) Elf64_Sym_Dev {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

struct __attribute__((packed)) Elf64_Rela_Dev {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
};

enum ElfSecIdx : uint16_t {
    ELF_SHN_UNDEF  = 0,
    ELF_SEC_TEXT   = 1,
    ELF_SEC_RODATA = 2,
    ELF_SEC_DATA   = 3,
    ELF_SEC_BSS    = 4,
};

struct ElfOutputDesc {
    uint32_t out_off;
    uint32_t out_size;
    uint32_t text_size;
    uint32_t text_reloc_count;
    uint32_t data_reloc_count;
    uint32_t sym_local_cnt;
    uint32_t sym_total_cnt;
    uint32_t strtab_size;
    uint32_t text_off;
    uint32_t relat_off;
    uint32_t has_cust_exec;
    uint32_t pad;
};

inline uint32_t elf_tg_exc_sum_256(
    uint32_t v, uint32_t tid, threadgroup uint32_t* s_warp, thread uint32_t& block_total)
{
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;
    uint32_t ws = simd_prefix_exclusive_sum(v);
    uint32_t wtot = simd_sum(v);
    if (lane == 31u) s_warp[wid] = wtot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint32_t x = (lane < 8u) ? s_warp[lane] : 0u;
        uint32_t xp = simd_prefix_exclusive_sum(x);
        uint32_t xt = simd_sum(x);
        if (lane < 8u) s_warp[lane] = xp;
        if (lane == 0u) s_warp[8] = xt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    block_total = s_warp[8];
    return s_warp[wid] + ws;
}

inline uint32_t elf_tg_or_256(bool pred, uint32_t tid, threadgroup uint32_t* s_flag) {
    if (tid == 0u) *s_flag = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pred) atomicOr(s_flag, 1u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *s_flag;
}

inline void elf_write_sym_64(
    device Elf64_Sym_Dev* base, uint32_t idx,
    uint32_t st_name, uint8_t st_info, uint8_t st_other, uint16_t st_shndx,
    uint64_t st_value, uint64_t st_size)
{
    device uint64_t* dst64 = (device uint64_t*)(base + idx);
    uint64_t w0 = (uint64_t)st_name
                | ((uint64_t)st_info  << 32)
                | ((uint64_t)st_other << 40)
                | ((uint64_t)st_shndx << 48);
    dst64[0] = w0;
    dst64[1] = st_value;
    dst64[2] = st_size;
}

inline void elf_write_rela_64(
    device Elf64_Rela_Dev* base, uint32_t idx,
    uint64_t r_offset, uint64_t r_info, int64_t r_addend)
{
    device uint64_t* dst64 = (device uint64_t*)(base + idx);
    dst64[0] = r_offset;
    dst64[1] = r_info;
    dst64[2] = (uint64_t)r_addend;
}

inline void elf_resolve_reloc(
    const RelocRec rr, device const uint32_t* sym_map,
    thread uint32_t& elf_sym, thread int64_t& addend)
{
    elf_sym = 0u;
    addend = rr.addend;
    if (rr.target_kind == REL_SYM) {
        elf_sym = sym_map[rr.target_id];
    } else if (rr.target_kind == REL_RODATA) {
        elf_sym = ELF_SEC_RODATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        elf_sym = ELF_SEC_DATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        elf_sym = ELF_SEC_BSS;
        addend += (int64_t)rr.target_id;
    }
}

inline void elf_copy_strided(
    device uint8_t* dst, device const uint8_t* src, uint32_t len, uint32_t tid, uint32_t stride)
{
    for (uint32_t i = tid; i < len; i += stride) {
        dst[i] = src[i];
    }
}

inline uint32_t elf_align16(uint32_t v) { return (v + 15u) & ~15u; }

struct ElfLayoutArgs {
    device const TuDesc*  d_tus;
    device TuEnv*         d_envs;
    device FuncJob*       d_jobs;
    device const char*    d_src;
    device ElfOutputDesc* d_out;
    device uint32_t*      d_tu_elf_sizes;
    uint32_t              num_tus;
    uint32_t              num_jobs;
};

kernel void k_elf_layout_tus(
    constant ElfLayoutArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tu  [[threadgroup_position_in_grid]])
{
    if (tu >= a.num_tus) return;
    TuDesc td = a.d_tus[tu];
    device TuEnv& env = a.d_envs[tu];
    if (env.has_real_asm == 2u) {
        if (tid == 0u) {
            a.d_out[tu] = ElfOutputDesc{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            a.d_tu_elf_sizes[tu] = 0u;
        }
        return;
    }

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    threadgroup uint32_t s_warp[9];
    threadgroup uint32_t s_flag;
    threadgroup uint32_t s_text_off;
    threadgroup uint32_t s_trelocs;
    threadgroup uint32_t s_drelocs;
    threadgroup uint32_t s_has_cust_exec;
    threadgroup uint32_t s_any_alias;
    threadgroup uint32_t s_csec_size[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_csec_reloc[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_csec_align[MAX_CUSTOM_SECS_TU];
    threadgroup uint8_t  s_csec_exec[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_fn_len[256];
    threadgroup uint32_t s_fn_rcnt[256];
    threadgroup uint32_t s_fn_off[256];
    threadgroup uint32_t s_fn_roff[256];
    threadgroup uint8_t  s_fn_sec[256];
    threadgroup uint32_t s_tot_loc, s_tot_glb, s_tot_str;

    if (tid == 0u) {
        s_text_off = 0u; s_trelocs = 0u; s_drelocs = 0u;
        s_has_cust_exec = 0u; s_any_alias = 0u;
    }
    for (uint32_t c = tid; c < nc; c += 256u) {
        s_csec_size[c]  = 0u;
        s_csec_reloc[c] = 0u;
        s_csec_align[c] = env.custom_secs[c].align;
        s_csec_exec[c]  = env.custom_secs[c].is_exec;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t fc = td.func_count;
    uint32_t fs_base = td.func_start;
    for (uint32_t base = 0u; base < fc; base += 256u) {
        uint32_t j = base + tid;
        uint32_t sym_id = 0u, clen = 0u, rcnt = 0u;
        uint8_t  fsec = 0u;
        if (j < fc) {
            device FuncJob& fj = a.d_jobs[fs_base + j];
            uint32_t ff = fj.func_flags;
            if (!(ff & 16u)) {
                sym_id = fj.sym_id;
                if (ff & 64u) {
                    env.syms[sym_id].is_defined = 0u;
                    env.syms[sym_id].section = SEC_UNDEF;
                } else {
                    clen = fj.code_len;
                    rcnt = fj.reloc_count;
                    uint8_t sec = env.syms[sym_id].section;
                    fsec = (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) ? sec : SEC_TEXT;
                }
            }
        }

        uint32_t any_cust = elf_tg_or_256(fsec >= SEC_FIRST_CUSTOM, tid, &s_flag);
        if (!any_cust) {
            uint32_t cur_base     = elf_align16(s_text_off);
            uint32_t trelocs_base = s_trelocs;
            uint32_t alen  = (fsec == SEC_TEXT) ? elf_align16(clen) : 0u;
            uint32_t rc_in = (fsec == SEC_TEXT) ? rcnt : 0u;
            uint32_t tot_a = 0u, tot_r = 0u;
            uint32_t ex_a = elf_tg_exc_sum_256(alen, tid, s_warp, tot_a);
            uint32_t ex_r = elf_tg_exc_sum_256(rc_in, tid, s_warp, tot_r);

            uint32_t my_end = 0u;
            if (fsec == SEC_TEXT) {
                uint32_t my_off = cur_base + ex_a;
                my_end = my_off + clen;
                device FuncJob& fj = a.d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)(trelocs_base + ex_r);
                device SymRec& fs = env.syms[sym_id];
                fs.val = (int64_t)my_off;
                fs.section = SEC_TEXT;
                fs.is_defined = 1u;
            }
            uint32_t wmax = simd_max(my_end);
            if ((tid & 31u) == 0u && wmax > 0u) atomicMax(&s_text_off, wmax);
            if (tid == 0u) s_trelocs = trelocs_base + tot_r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            s_fn_sec[tid]  = fsec;
            s_fn_len[tid]  = clen;
            s_fn_rcnt[tid] = rcnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint32_t chunk_n = (fc - base < 256u) ? (fc - base) : 256u;
                uint32_t toff = s_text_off;
                uint32_t trel = s_trelocs;
                for (uint32_t k = 0u; k < chunk_n; k++) {
                    uint8_t sc = s_fn_sec[k];
                    if (sc == 0u) continue;
                    if (sc >= SEC_FIRST_CUSTOM) {
                        uint32_t cidx = (uint32_t)(sc - SEC_FIRST_CUSTOM);
                        uint32_t al = (s_csec_align[cidx] >= 16u) ? s_csec_align[cidx] : 16u;
                        uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
                        s_fn_off[k]  = sz;
                        s_fn_roff[k] = s_csec_reloc[cidx];
                        s_csec_size[cidx]  = sz + s_fn_len[k];
                        s_csec_reloc[cidx] += s_fn_rcnt[k];
                        s_csec_exec[cidx]  = 1u;
                        if (s_csec_align[cidx] < 16u) s_csec_align[cidx] = 16u;
                        s_has_cust_exec = 1u;
                    } else {
                        toff = elf_align16(toff);
                        s_fn_off[k]  = toff;
                        s_fn_roff[k] = trel;
                        toff += s_fn_len[k];
                        trel += s_fn_rcnt[k];
                    }
                }
                s_text_off = toff;
                s_trelocs  = trel;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (fsec != 0u) {
                uint32_t my_off = s_fn_off[tid];
                device FuncJob& fj = a.d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)s_fn_roff[tid];
                device SymRec& fs = env.syms[sym_id];
                fs.val = (int64_t)my_off;
                fs.section = fsec;
                fs.is_defined = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    if (ncd > 0u && tid == 0u) {
        for (uint32_t i = 0u; i < ncd; i++) {
            device CustomDataItem& it = env.cdata_items[i];
            if (it.sec_idx >= nc) continue;
            uint32_t cidx = it.sec_idx;
            uint32_t al = it.align ? it.align : 1u;
            if (al > s_csec_align[cidx]) s_csec_align[cidx] = al;
            uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
            it.sec_off = sz;
            if (it.sym_id < env.num_syms) env.syms[it.sym_id].val = (int64_t)sz;
            s_csec_size[cidx] = sz + it.size;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t ndr = env.num_data_relocs;
    if (nc == 0u) {
        if (tid == 0u) s_drelocs = ndr;
    } else if (ndr > 0u) {
        uint32_t my_dr = 0u;
        for (uint32_t r = tid; r < ndr; r += 256u) {
            device RelocRec& rr = env.data_relocs[r];
            if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                uint8_t cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                atomicAdd(&s_csec_reloc[cidx], 1u);
                for (uint32_t i = 0u; i < ncd; i++) {
                    CustomDataItem it = env.cdata_items[i];
                    if (it.sec_idx == cidx && it.data_off != UINT32_MAX &&
                        rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                        rr.offset = it.sec_off + (rr.offset - it.data_off);
                        break;
                    }
                }
            } else {
                my_dr++;
            }
        }
        uint32_t wdr = simd_sum(my_dr);
        if ((tid & 31u) == 0u && wdr > 0u) atomicAdd(&s_drelocs, wdr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t c = tid; c < nc; c += 256u) {
        env.custom_secs[c].size      = s_csec_size[c];
        env.custom_secs[c].reloc_cnt = s_csec_reloc[c];
        env.custom_secs[c].align     = s_csec_align[c];
        env.custom_secs[c].is_exec   = s_csec_exec[c];
    }

    uint32_t nsyms = env.num_syms;
    uint32_t my_loc = 0u, my_glb = 0u, my_str = 0u, my_alias = 0u;
    for (uint32_t i = tid; i < nsyms; i += 256u) {
        device SymRec& s = env.syms[i];
        if (s.is_alias && s.alias_len > 0u) {
            my_alias = 1u;
            device const char* anm = tu_str_ptr(env, a.d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, a.d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid < 0) {
                for (uint32_t k = 0u; k < nsyms; k++) {
                    if (env.syms[k].asm_name_len == s.alias_len) {
                        device const char* knm = tu_str_ptr(env, a.d_src, env.syms[k].asm_name_off);
                        if (dev_streq(knm, env.syms[k].asm_name_len, anm, s.alias_len)) { tsid = (int32_t)k; break; }
                    }
                }
            }
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section = env.syms[tsid].section; s.val = env.syms[tsid].val; s.is_defined = 1u;
            } else {
                s.is_defined = 0u; s.section = SEC_UNDEF;
            }
        }
        uint8_t kind = s.kind, link = s.linkage;
        if ((kind != SYM_VAR && kind != SYM_FUNC) || link == LINK_LOCAL) continue;
        if (link == LINK_STATIC) my_loc++; else my_glb++;
        uint32_t nlen = (s.asm_name_len > 0u) ? s.asm_name_len : s.name_len;
        my_str += nlen + 1u;
    }

    if (my_alias) atomicOr(&s_any_alias, 1u);
    uint32_t w_loc = simd_sum(my_loc);
    uint32_t w_glb = simd_sum(my_glb);
    uint32_t w_str = simd_sum(my_str);
    if (tid == 0u) { s_tot_loc = 0u; s_tot_glb = 0u; s_tot_str = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) {
        if (w_loc) atomicAdd(&s_tot_loc, w_loc);
        if (w_glb) atomicAdd(&s_tot_glb, w_glb);
        if (w_str) atomicAdd(&s_tot_str, w_str);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_any_alias) {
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
    }

    if (tid == 0u) {
        uint32_t text_off   = s_text_off;
        uint32_t trelocs    = s_trelocs;
        uint32_t drelocs    = s_drelocs;
        uint32_t n_local    = 5u + nc + s_tot_loc;
        uint32_t n_elf_syms = n_local + s_tot_glb;
        uint32_t strtab_sz  = 1u + s_tot_str;
        uint32_t shstr_sz   = 90u;
        uint32_t n_crelas   = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            shstr_sz += env.custom_secs[c].name_len + 1u;
            if (s_csec_reloc[c] > 0u) { n_crelas++; shstr_sz += 5u + env.custom_secs[c].name_len + 1u; }
        }
        uint32_t num_elf_secs = 11u + nc + n_crelas;

        uint32_t sz = (uint32_t)sizeof(Elf64_Ehdr_Dev);
        sz = elf_align16(sz) + text_off;
        sz = elf_align16(sz) + env.rodata_size;
        sz = elf_align16(sz) + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = s_csec_align[c];
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                sz = ((sz + al - 1u) & ~(al - 1u)) + s_csec_size[c];
            }
        }
        sz = elf_align16(sz) + n_elf_syms * (uint32_t)sizeof(Elf64_Sym_Dev);
        sz = elf_align16(sz) + strtab_sz;
        sz = elf_align16(sz) + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        sz = elf_align16(sz) + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        for (uint32_t c = 0u; c < nc; c++) {
            if (s_csec_reloc[c] > 0u) sz = elf_align16(sz) + s_csec_reloc[c] * (uint32_t)sizeof(Elf64_Rela_Dev);
        }
        sz = elf_align16(sz) + shstr_sz;
        sz = elf_align16(sz) + num_elf_secs * (uint32_t)sizeof(Elf64_Shdr_Dev);

        a.d_out[tu] = ElfOutputDesc{0u, sz, text_off, trelocs, drelocs, n_local, n_elf_syms, strtab_sz, 0u, 0u, s_has_cust_exec, 0u};
        a.d_tu_elf_sizes[tu] = sz;
    }
}

struct ElfEmitTusArgs {
    device const TuDesc*   d_tus;
    device const TuEnv*    d_envs;
    device const FuncJob*  d_jobs;
    device const uint8_t*  d_code_arena;
    device const RelocRec* d_reloc_arena;
    device const char*     d_src;
    device ElfOutputDesc*  d_out;
    device const uint32_t* d_tu_elf_offs;
    device uint8_t*        d_elf_buf;
    device uint32_t*       d_sym_to_elf_all;
    uint32_t               num_tus;
    uint32_t               max_syms_per_tu;
    uint32_t               emit_text_inline;
    uint32_t               _pad;
};

kernel void k_elf_emit_tus(
    constant ElfEmitTusArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tu  [[threadgroup_position_in_grid]])
{
    if (tu >= a.num_tus) return;
    TuDesc td = a.d_tus[tu];
    device const TuEnv& env = a.d_envs[tu];
    ElfOutputDesc eo = a.d_out[tu];
    uint32_t base_off = a.d_tu_elf_offs[tu];
    if (tid == 0u) a.d_out[tu].out_off = base_off;
    if (eo.out_size == 0u) return;

    device uint8_t* out = a.d_elf_buf + base_off;
    device uint32_t* sym_map = a.d_sym_to_elf_all + (size_t)tu * a.max_syms_per_tu;

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    threadgroup uint32_t s_warp[9];
    threadgroup uint32_t s_flag;
    threadgroup uint32_t s_text_off, s_rodata_off, s_data_off;
    threadgroup uint32_t s_csec_off[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_crela_off[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_csec_shname[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_crela_shname[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_crpos[MAX_CUSTOM_SECS_TU];
    threadgroup uint32_t s_symtab_off, s_strtab_off;
    threadgroup uint32_t s_relat_off, s_relad_off, s_shstr_off, s_shdr_off;
    threadgroup uint8_t  s_dr_cidx[256];
    threadgroup uint32_t s_dr_pos[256];

    if (tid == 0u) {
        uint32_t text_sz   = eo.text_size;
        uint32_t trelocs   = eo.text_reloc_count;
        uint32_t drelocs   = eo.data_reloc_count;
        uint32_t n_local   = eo.sym_local_cnt;
        uint32_t n_total   = eo.sym_total_cnt;
        uint32_t strtab_sz = eo.strtab_size;
        uint32_t symtab_sz = n_total * (uint32_t)sizeof(Elf64_Sym_Dev);

        uint32_t sec_symtab = 5u + nc;
        uint32_t sec_strtab = 6u + nc;
        uint32_t sec_relat  = 7u + nc;
        uint32_t sec_relad  = 8u + nc;
        uint32_t sec_shstr  = 9u + nc;
        uint32_t sec_gnustk = 10u + nc;

        uint32_t cur = (uint32_t)sizeof(Elf64_Ehdr_Dev);
        s_text_off   = elf_align16(cur); cur = s_text_off + text_sz;
        s_rodata_off = elf_align16(cur); cur = s_rodata_off + env.rodata_size;
        s_data_off   = elf_align16(cur); cur = s_data_off + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = env.custom_secs[c].align;
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                cur = (cur + al - 1u) & ~(al - 1u);
                s_csec_off[c] = cur;
                cur += env.custom_secs[c].size;
            } else {
                s_csec_off[c] = cur;
            }
            s_crpos[c] = 0u;
        }
        s_symtab_off = elf_align16(cur); cur = s_symtab_off + symtab_sz;
        s_strtab_off = elf_align16(cur); cur = s_strtab_off + strtab_sz;
        s_relat_off  = elf_align16(cur); cur = s_relat_off  + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        s_relad_off  = elf_align16(cur); cur = s_relad_off  + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                s_crela_off[c] = elf_align16(cur);
                cur = s_crela_off[c] + env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev);
                n_crelas++;
            } else s_crela_off[c] = 0u;
        }

        s_shstr_off = elf_align16(cur);
        const char base_shstr[] = "\0.text\0.rodata\0.data\0.bss\0.symtab\0.strtab\0.rela.text\0.rela.data\0.shstrtab\0.note.GNU-stack";
        uint32_t shstr_pos = (uint32_t)sizeof(base_shstr);
        for (uint32_t k = 0u; k < shstr_pos; k++) out[s_shstr_off + k] = (uint8_t)base_shstr[k];
        for (uint32_t c = 0u; c < nc; c++) {
            CustomSecRec cs = env.custom_secs[c];
            device const char* cnm = tu_str_ptr(env, a.d_src, cs.name_off);
            s_csec_shname[c] = shstr_pos;
            for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
            out[s_shstr_off + shstr_pos++] = 0u;
            if (cs.reloc_cnt > 0u) {
                s_crela_shname[c] = shstr_pos;
                const char pfx[] = ".rela";
                for (int k = 0; k < 5; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)pfx[k];
                for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
                out[s_shstr_off + shstr_pos++] = 0u;
            }
        }
        s_shdr_off = elf_align16(s_shstr_off + shstr_pos);
        a.d_out[tu].text_off  = s_text_off;
        a.d_out[tu].relat_off = s_relat_off;

        uint32_t num_elf_secs = 11u + nc + n_crelas;
        device Elf64_Ehdr_Dev* eh = (device Elf64_Ehdr_Dev*)out;
        eh->e_ident[0] = 0x7Fu; eh->e_ident[1] = 'E'; eh->e_ident[2] = 'L'; eh->e_ident[3] = 'F';
        eh->e_ident[4] = 2u; eh->e_ident[5] = 1u; eh->e_ident[6] = 1u;
        eh->e_type = 1u; eh->e_machine = 62u; eh->e_version = 1u;
        eh->e_shoff = s_shdr_off; eh->e_ehsize = sizeof(Elf64_Ehdr_Dev);
        eh->e_shentsize = sizeof(Elf64_Shdr_Dev); eh->e_shnum = (uint16_t)num_elf_secs; eh->e_shstrndx = (uint16_t)sec_shstr;

        device Elf64_Shdr_Dev* sh = (device Elf64_Shdr_Dev*)(out + s_shdr_off);
        sh[1] = Elf64_Shdr_Dev{1u,  1u, 6ull, 0ull, s_text_off,   text_sz,         0u, 0u, 16ull, 0ull};
        sh[2] = Elf64_Shdr_Dev{7u,  1u, 2ull, 0ull, s_rodata_off, env.rodata_size, 0u, 0u, 16ull, 0ull};
        sh[3] = Elf64_Shdr_Dev{15u, 1u, 3ull, 0ull, s_data_off,   env.data_size,   0u, 0u, 16ull, 0ull};
        sh[4] = Elf64_Shdr_Dev{21u, 8u, 3ull, 0ull, s_data_off + env.data_size, env.bss_size, 0u, 0u, 16ull, 0ull};
        for (uint32_t c = 0u; c < nc; c++) {
            CustomSecRec cs = env.custom_secs[c];
            uint32_t shtype = cs.is_nobits ? 8u : 1u;
            uint64_t shflags = cs.is_exec ? 6ull : (cs.is_write ? 3ull : 2ull);
            uint64_t shalign = cs.align ? (uint64_t)cs.align : 1ull;
            sh[5u + c] = Elf64_Shdr_Dev{s_csec_shname[c], shtype, shflags, 0ull, s_csec_off[c], cs.size, 0u, 0u, shalign, 0ull};
        }
        sh[sec_symtab] = Elf64_Shdr_Dev{26u, 2u, 0ull,    0ull, s_symtab_off, symtab_sz, sec_strtab, n_local, 8ull, sizeof(Elf64_Sym_Dev)};
        sh[sec_strtab] = Elf64_Shdr_Dev{34u, 3u, 0ull,    0ull, s_strtab_off, strtab_sz, 0u, 0u, 1ull, 0ull};
        sh[sec_relat]  = Elf64_Shdr_Dev{42u, 4u, 0x40ull, 0ull, s_relat_off,  trelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_TEXT, 8ull, sizeof(Elf64_Rela_Dev)};
        sh[sec_relad]  = Elf64_Shdr_Dev{53u, 4u, 0x40ull, 0ull, s_relad_off,  drelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_DATA, 8ull, sizeof(Elf64_Rela_Dev)};
        sh[sec_shstr]  = Elf64_Shdr_Dev{64u, 3u, 0ull,    0ull, s_shstr_off,  shstr_pos, 0u, 0u, 1ull, 0ull};
        sh[sec_gnustk] = Elf64_Shdr_Dev{74u, 1u, 0ull,    0ull, s_shdr_off,   0ull,      0u, 0u, 1ull, 0ull};

        uint32_t rsec_idx = 11u + nc;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                sh[rsec_idx++] = Elf64_Shdr_Dev{s_crela_shname[c], 4u, 0x40ull, 0ull, s_crela_off[c],
                                                env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev),
                                                sec_symtab, 5u + c, 8ull, sizeof(Elf64_Rela_Dev)};
            }
        }
        device Elf64_Sym_Dev* esyms = (device Elf64_Sym_Dev*)(out + s_symtab_off);
        for (uint16_t sec = 1u; sec < (uint16_t)(5u + nc); sec++) {
            elf_write_sym_64(esyms, sec, 0u, 3u, 0u, sec, 0ull, 0ull);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device Elf64_Sym_Dev* esyms = (device Elf64_Sym_Dev*)(out + s_symtab_off);
    device char* strtab = (device char*)(out + s_strtab_off);
    uint32_t nsyms = env.num_syms;
    uint32_t loc_cur = 5u + nc;
    uint32_t glb_cur = eo.sym_local_cnt;
    uint32_t str_cur = 1u;

    for (uint32_t base = 0u; base < nsyms; base += 256u) {
        uint32_t i = base + tid;
        bool keep = false, is_local = false;
        uint32_t nlen = 0u, name_off_sel = 0u;
        uint8_t kind = 0u;
        if (i < nsyms) {
            SymRec s = env.syms[i];
            kind = s.kind;
            uint8_t link = s.linkage;
            if ((kind == SYM_VAR || kind == SYM_FUNC) && link != LINK_LOCAL) {
                keep = true; is_local = (link == LINK_STATIC);
                if (s.asm_name_len > 0u) { name_off_sel = s.asm_name_off; nlen = s.asm_name_len; }
                else { name_off_sel = s.name_off; nlen = s.name_len; }
            }
        }
        uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
        uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
        uint32_t packed_tot = 0u, str_tot = 0u;
        uint32_t packed_ex = elf_tg_exc_sum_256(packed_in, tid, s_warp, packed_tot);
        uint32_t str_ex    = elf_tg_exc_sum_256(slen_in, tid, s_warp, str_tot);

        if (i < nsyms) {
            if (!keep) {
                sym_map[i] = 0u;
            } else {
                SymRec s = env.syms[i];
                uint32_t eidx = is_local ? (loc_cur + (packed_ex >> 16)) : (glb_cur + (packed_ex & 0xFFFFu));
                uint32_t name_idx = str_cur + str_ex;
                sym_map[i] = eidx;
                device const char* nm = tu_str_ptr(env, a.d_src, name_off_sel);
                device char* dst_s = strtab + name_idx;
                for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = nm[k];
                dst_s[nlen] = '\0';

                uint8_t bind = is_local ? 0u : (s.is_weak ? 2u : 1u);
                uint8_t stt  = s.is_defined ? ((kind == SYM_FUNC) ? 2u : 1u) : 0u;
                uint16_t shndx = ELF_SHN_UNDEF;
                if (s.is_defined) {
                    if (s.section >= 1u && s.section <= 4u) shndx = s.section;
                    else if (s.section >= SEC_FIRST_CUSTOM && (uint32_t)(s.section - SEC_FIRST_CUSTOM) < nc) shndx = s.section;
                }
                uint64_t st_val = s.is_defined ? (uint64_t)s.val : 0ull;
                uint64_t st_sz  = (s.is_defined && kind == SYM_VAR && s.type_id < env.num_types)
                                  ? (uint64_t)env.types[s.type_id].size : 0ull;
                elf_write_sym_64(esyms, eidx, name_idx, (uint8_t)((bind << 4) | stt), 0u, shndx, st_val, st_sz);
            }
        }
        loc_cur += (packed_tot >> 16);
        glb_cur += (packed_tot & 0xFFFFu);
        str_cur += str_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (eo.has_cust_exec || a.emit_text_inline) {
        uint32_t fc = td.func_count;
        uint32_t fs_base = td.func_start;
        for (uint32_t j = 0u; j < fc; j++) {
            FuncJob fj = a.d_jobs[fs_base + j];
            if (fj.func_flags & (16u | 64u)) continue;
            uint8_t fsec = env.syms[fj.sym_id].section;
            bool is_cust = (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc);
            if (!a.emit_text_inline && !is_cust) continue;
            uint32_t base_sec_off = is_cust ? s_csec_off[fsec - SEC_FIRST_CUSTOM] : s_text_off;
            elf_copy_strided(out + base_sec_off + fj.text_sec_off, a.d_code_arena + fj.code_off, fj.code_len, tid, 256u);
            uint32_t rcnt = fj.reloc_count;
            if (rcnt > 0u) {
                uint32_t rbase_off = is_cust ? s_crela_off[fsec - SEC_FIRST_CUSTOM] : s_relat_off;
                uint32_t rsec_off = (uint32_t)fj.error_code;
                device Elf64_Rela_Dev* rdst = (device Elf64_Rela_Dev*)(out + rbase_off) + rsec_off;
                for (uint32_t k = tid; k < rcnt; k += 256u) {
                    RelocRec rr = a.d_reloc_arena[fj.reloc_off + k];
                    uint32_t esym = 0u; int64_t add = 0;
                    elf_resolve_reloc(rr, sym_map, esym, add);
                    elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                      ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                }
                if (is_cust && tid == 0u) {
                    uint32_t cidx = fsec - SEC_FIRST_CUSTOM;
                    if (rsec_off + rcnt > s_crpos[cidx]) s_crpos[cidx] = rsec_off + rcnt;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t ndr = env.num_data_relocs;
    device Elf64_Rela_Dev* rdata = (device Elf64_Rela_Dev*)(out + s_relad_off);
    if (nc == 0u) {
        for (uint32_t k = tid; k < ndr; k += 256u) {
            RelocRec rr = env.data_relocs[k];
            uint32_t esym = 0u; int64_t add = 0;
            elf_resolve_reloc(rr, sym_map, esym, add);
            elf_write_rela_64(rdata, k, (uint64_t)rr.offset, ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
        }
    } else if (ndr > 0u) {
        uint32_t rdpos = 0u;
        for (uint32_t base = 0u; base < ndr; base += 256u) {
            uint32_t k = base + tid;
            uint8_t cidx = 0xFFu;
            bool is_std = false;
            RelocRec rr = {};
            if (k < ndr) {
                rr = env.data_relocs[k];
                if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                else is_std = true;
            }
            uint32_t any_cust = elf_tg_or_256(cidx != 0xFFu, tid, &s_flag);
            uint32_t std_tot = 0u;
            uint32_t std_ex = elf_tg_exc_sum_256(is_std ? 1u : 0u, tid, s_warp, std_tot);
            if (any_cust) {
                s_dr_cidx[tid] = cidx;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint32_t cn = (ndr - base < 256u) ? (ndr - base) : 256u;
                    for (uint32_t m = 0u; m < cn; m++) {
                        uint8_t ci = s_dr_cidx[m];
                        if (ci != 0xFFu) s_dr_pos[m] = s_crpos[ci]++;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (k < ndr) {
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                if (is_std) {
                    elf_write_rela_64(rdata, rdpos + std_ex, (uint64_t)rr.offset, ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                } else {
                    device Elf64_Rela_Dev* rcd = (device Elf64_Rela_Dev*)(out + s_crela_off[cidx]);
                    elf_write_rela_64(rcd, s_dr_pos[tid], (uint64_t)rr.offset, ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
                }
            }
            rdpos += std_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    elf_copy_strided(out + s_rodata_off, env.rodata, env.rodata_size, tid, 256u);
    elf_copy_strided(out + s_data_off,   env.data,   env.data_size,   tid, 256u);
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    for (uint32_t m = 0u; m < ncd; m++) {
        CustomDataItem it = env.cdata_items[m];
        if (it.sec_idx >= nc || it.data_off == UINT32_MAX || env.custom_secs[it.sec_idx].is_nobits) continue;
        elf_copy_strided(out + s_csec_off[it.sec_idx] + it.sec_off, env.data + it.data_off, it.size, tid, 256u);
    }
}

struct ElfEmitFuncsArgs {
    device const TuEnv*         d_envs;
    device const FuncJob*       d_jobs;
    device const uint8_t*       d_code_arena;
    device const RelocRec*      d_reloc_arena;
    device const ElfOutputDesc* d_out;
    device uint8_t*             d_elf_buf;
    device const uint32_t*      d_sym_to_elf_all;
    uint32_t                    num_jobs;
    uint32_t                    max_syms_per_tu;
};

kernel void k_elf_emit_funcs(
    constant ElfEmitFuncsArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint ngr [[threadgroups_per_grid]])
{
    uint32_t lane = tid & 31u;
    uint32_t w_stride = ngr * 4u;
    for (uint32_t j = bid * 4u + (tid >> 5); j < a.num_jobs; j += w_stride) {
        FuncJob fj = a.d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        uint32_t tu = fj.tu_id;
        ElfOutputDesc eo = a.d_out[tu];
        if (eo.out_size == 0u) continue;
        device const TuEnv& env = a.d_envs[tu];
        if (env.syms[fj.sym_id].section != SEC_TEXT) continue;

        device uint8_t* out = a.d_elf_buf + eo.out_off;
        elf_copy_strided(out + eo.text_off + fj.text_sec_off, a.d_code_arena + fj.code_off, fj.code_len, lane, 32u);

        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t rsec_off = (uint32_t)fj.error_code;
            device Elf64_Rela_Dev* rdst = (device Elf64_Rela_Dev*)(out + eo.relat_off) + rsec_off;
            device const uint32_t* sym_map = a.d_sym_to_elf_all + (size_t)tu * a.max_syms_per_tu;
            for (uint32_t k = lane; k < rcnt; k += 32u) {
                RelocRec rr = a.d_reloc_arena[fj.reloc_off + k];
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add);
                elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                  ((uint64_t)esym << 32) | (uint64_t)rr.type, add);
            }
        }
    }
}
