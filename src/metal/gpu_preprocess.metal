#include <metal_stdlib>
#include "common_types.metal.h"
using namespace metal;

// ============================================================
// Clean 2-Pass Parallel GPU Metal Preprocessor (C99 + GNU-C)
// ZERO recursion. 100% iterative explicit stacks in device memory.
// ============================================================

constant constexpr uint32_t PP_BLOOM_WORDS     = 2048u; // 8 KB (65,536 bits)
constant constexpr uint32_t PP_BLOOM_MASK      = (PP_BLOOM_WORDS * 32u) - 1u;
constant constexpr uint32_t PP_HASH_CAP        = 8192u; // power of 2
constant constexpr uint32_t PP_HASH_MASK       = PP_HASH_CAP - 1u;
constant constexpr uint32_t PP_HASH_EMPTY      = 0xFFFFu;
constant constexpr uint32_t PP_MAX_INC_DEPTH   = 32u;
constant constexpr uint32_t PP_MAX_IF_DEPTH    = 128u;
constant constexpr uint32_t PP_MAX_PARAMS      = 64u;
constant constexpr uint32_t PP_MAX_HIDESET     = 16u;
constant constexpr uint32_t PP_MAX_EXP_FRAMES  = 32u;
constant constexpr uint32_t PP_CHUNK_TARGET    = 4096u;
constant constexpr uint32_t PP_GAP_MAX_COPY    = 65536u;
constant constexpr uint32_t VFS_DFA_CHUNK      = 256u;

enum VfsDirKind : uint8_t {
    VDIR_EOF          = 0,
    VDIR_OTHER        = 1,
    VDIR_DEFINE       = 2,
    VDIR_UNDEF        = 3,
    VDIR_INCLUDE      = 4,
    VDIR_INCLUDE_NEXT = 5,
    VDIR_IFDEF        = 6,
    VDIR_IFNDEF       = 7,
    VDIR_IF           = 8,
    VDIR_ELIF         = 9,
    VDIR_ELSE         = 10,
    VDIR_ENDIF        = 11,
    VDIR_PRAGMA_ONCE  = 12,
    VDIR_PRAGMA_PACK  = 13,
};

constant constexpr uint8_t  GAP_WS_ONLY     = 1u << 0;
constant constexpr uint8_t  GAP_CLEAN       = 1u << 1;
constant constexpr uint8_t  GAP_UNBAL_PAREN = 1u << 2;

constant constexpr uint32_t CHK_VERBATIM    = 1u << 0;
constant constexpr uint32_t CHK_IN_VFS      = 1u << 1;
constant constexpr uint32_t CHK_CLEAN       = 1u << 2;

struct VfsDirEntry {
    uint32_t global_start;  // byte offset of line start in vfs.d_data
    uint32_t global_hash;   // byte offset of '#' (or file_end for VDIR_EOF)
    uint32_t global_end;    // byte offset just past directive's terminating '\n'
    uint32_t global_nl;     // global newline count at global_hash
    uint32_t end_global_nl; // global newline count at global_end
    uint32_t skip_next;     // file-local dir idx of next #elif/#else/#endif (UINT32_MAX if none)
    uint32_t skip_endif;    // file-local dir idx of matching #endif (UINT32_MAX if none)
    uint8_t  kind;          // VfsDirKind
    uint8_t  gap_flags;     // GAP_* for gap [prev_end, global_start)
    int16_t  paren_delta;   // net '(' - ')' in gap [prev_end, global_start)
};

struct VfsFileIndex {
    uint32_t dir_start;
    uint32_t dir_count;     // includes synthetic trailing VDIR_EOF (>= 1)
    uint32_t base_nl;
    uint32_t _pad;
};

enum PpMacroFlags : uint8_t {
    PMF_NONE      = 0,
    PMF_FUNC      = 1 << 0,
    PMF_VARIADIC  = 1 << 1,
    PMF_GNU_VA    = 1 << 2,
    PMF_HAS_HASH  = 1 << 3,
    PMF_HAS_PASTE = 1 << 4,
};

struct PpMacroDef {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t body_off;
    uint32_t body_len;
    uint32_t param_off;    // index in param_names[]
    int16_t  num_params;   // -1 = object-like, >=0 = func-like (excluding ... if variadic)
    uint8_t  flags;
    uint8_t  _pad;
    uint32_t def_epoch;
    uint32_t undef_epoch;  // UINT32_MAX while active
    uint16_t next;         // hash chain index (PP_HASH_EMPTY = end)
    uint16_t _pad2;
};

struct PpParamSpan {
    uint32_t off;
    uint32_t len;
    uint64_t hash;
};

struct PpChunk {
    uint32_t tu_id;
    uint32_t gap_off;      // offset in TU's cleaned gap buffer (or text buffer if raw)
    uint32_t gap_len;
    uint32_t epoch;
    uint32_t base_line;
    uint32_t file_id;
    uint32_t out_off;      // byte offset in d_stage_buf (or 16-byte unit * 16)
    uint32_t out_len;
    uint32_t flags;        // bit 0: verbatim (e.g. #pragma pack), bit 1: in gap_buf
};

struct PpIncFrame {
    int32_t  file_id;
    uint32_t dir_idx;
    uint32_t dir_end;
    uint32_t prev_end;
    uint32_t prev_nl;
    uint32_t base_nl;
    uint32_t if_sp_base;
    uint32_t _pad;
};

struct PpIfFrame {
    uint8_t parent_active;
    uint8_t cur_active;
    uint8_t taken;
    uint8_t saw_else;
};

struct PpTuMem {
    device PpMacroDef*  macros;
    uint32_t            max_macros;
    device uint16_t*    hash_head;     // [PP_HASH_CAP]
    device PpParamSpan* params;
    uint32_t            max_params;
    device char*        text;          // macro names, param names, bodies
    uint32_t            text_cap;
    device uint32_t*    bloom;         // [PP_BLOOM_WORDS]
    device uint32_t*    once_bits;     // [once_words]
    uint32_t            once_words;
    device char*        gap_buf;       // cleaned, spliced, comment-stripped code bytes
    uint32_t            gap_cap;
    device PpChunk*     chunks;        // per-TU chunk output array
    uint32_t            max_chunks;
    device PpIncFrame*  inc_stk;       // [PP_MAX_INC_DEPTH]
    device PpIfFrame*   if_stk;        // [PP_MAX_IF_DEPTH]
    device char*        line_buf;      // [131072] scratch for logical line splicing
    uint32_t            line_cap;
    device char*        tmp_buf;       // [131072] scratch for #if/#include expansion
    uint32_t            tmp_cap;
    uint32_t            num_macros;
    uint32_t            num_params;
    uint32_t            text_pos;
    uint32_t            gap_pos;
    uint32_t            num_chunks;
    uint32_t            epoch;
    uint32_t            counter;       // __COUNTER__
    int32_t             err_code;
    uint32_t            _pad;
};

struct PpExpFrame {
    uint32_t src_off;      // offset in worker's work_buf
    uint32_t src_len;
    uint32_t pos;
    uint32_t hides[PP_MAX_HIDESET];
    uint8_t  num_hides;
    uint8_t  mode;         // 0 = emit to out_buf, 1 = pre-expand arg to work_buf[arg_out_start..]
    uint8_t  _pad[2];
    uint32_t arg_out_start;
    uint32_t arg_out_pos;
    int32_t  call_idx;     // index in pending_calls when mode == 1
};

struct PpPendingCall {
    uint32_t mid;
    uint32_t nfixed;
    uint32_t next_arg;
    uint32_t max_arg;
    uint32_t saved_hides[PP_MAX_HIDESET];
    uint8_t  saved_nh;
    uint8_t  is_var;
    uint8_t  caller_mode;
    uint8_t  _pad;
    int32_t  caller_cidx;
    uint32_t caller_arg_start;
    uint32_t caller_arg_pos;
    uint32_t arg_offs[PP_MAX_PARAMS * 2];      // raw (off, len) in work_buf
    uint32_t arg_exp_offs[PP_MAX_PARAMS * 2];  // expanded (off, len) in work_buf
    uint8_t  arg_need_exp[PP_MAX_PARAMS];
};

struct PpWorkerScratch {
    device char*          work_buf;      // input/intermediate text buffers for macro expansion
    uint32_t              work_cap;
    device char*          out_buf;       // expanded chunk output scratch
    uint32_t              out_cap;
    device char*          clean_buf;     // parallel comment/splice strip scratch for CHK_IN_VFS
    uint32_t              clean_cap;
    device PpExpFrame*    frames;        // [PP_MAX_EXP_FRAMES]
    device PpPendingCall* calls;         // [16] pending macro calls awaiting arg pre-expansion
    uint32_t              counter;
    uint32_t              _pad_ws;
};

// ============================================================
// Bloom Filter Helpers
// ============================================================
inline void pp_bloom_set(device uint32_t* bloom, uint64_t h) {
    uint32_t b1 = (uint32_t)(h & PP_BLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 21) & PP_BLOOM_MASK);
    bloom[b1 >> 5] |= (1u << (b1 & 31u));
    bloom[b2 >> 5] |= (1u << (b2 & 31u));
}

inline bool pp_bloom_test(device const uint32_t* bloom, uint64_t h) {
    uint32_t b1 = (uint32_t)(h & PP_BLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 21) & PP_BLOOM_MASK);
    return ((bloom[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u &&
           ((bloom[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u;
}

// ============================================================
// VFS Path Normalization & Lookup
// ============================================================
template <typename DirP, typename RelP>
inline uint32_t pp_norm_join_path(
    DirP dir, uint32_t dir_len,
    RelP rel, uint32_t rel_len,
    thread char* out, uint32_t out_cap)
{
    char tmp[384];
    uint32_t tlen = 0u;
    if (rel_len > 0u && rel[0] == '/') {
        for (uint32_t i = 0u; i < rel_len && tlen + 1u < 384u; i++) tmp[tlen++] = rel[i];
    } else {
        for (uint32_t i = 0u; i < dir_len && tlen + 1u < 384u; i++) tmp[tlen++] = dir[i];
        if (tlen > 0u && tmp[tlen - 1u] != '/' && tlen + 1u < 384u) tmp[tlen++] = '/';
        for (uint32_t i = 0u; i < rel_len && tlen + 1u < 384u; i++) tmp[tlen++] = rel[i];
    }
    uint16_t seg_s[32], seg_l[32];
    int nseg = 0;
    bool abs = (tlen > 0u && tmp[0] == '/');
    uint32_t i = 0u;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint32_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint32_t sl = j - i;
        if (sl > 0u) {
            if (sl == 1u && tmp[i] == '.') {
            } else if (sl == 2u && tmp[i] == '.' && tmp[i + 1u] == '.') {
                if (nseg > 0) nseg--;
            } else if (nseg < 32) {
                seg_s[nseg] = (uint16_t)i;
                seg_l[nseg] = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }
    uint32_t o = 0u;
    if (abs && o < out_cap) out[o++] = '/';
    for (int k = 0; k < nseg; k++) {
        if (k > 0 && o < out_cap) out[o++] = '/';
        for (uint32_t c = 0u; c < seg_l[k] && o < out_cap; c++) out[o++] = tmp[seg_s[k] + c];
    }
    return o;
}

inline int32_t pp_vfs_lookup_path(thread const GpuVfs& vfs, thread const char* path, uint32_t len) {
    if (vfs.hash_cap == 0u) return -1;
    uint64_t h = fnv1a_hash(path, len);
    uint32_t mask = vfs.hash_cap - 1u;
    uint32_t slot = (uint32_t)(h & mask);
    for (uint32_t probe = 0u; probe < vfs.hash_cap; probe++) {
        VfsLookupSlot s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            dev_streq(vfs.d_paths + s.key_off, s.key_len, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1u) & mask;
    }
    return -1;
}

template <typename RelP>
inline int32_t pp_vfs_resolve_include(
    thread const GpuVfs& vfs, int32_t cur_file_id,
    RelP rel, uint32_t rel_len, bool is_quoted, bool is_next)
{
    char cand[384];
    int32_t cur_inc_dir = (cur_file_id >= 0) ? vfs.d_files[cur_file_id].include_dir_id : -1;
    if (is_quoted && !is_next && cur_file_id >= 0) {
        VfsFileEntry cf = vfs.d_files[cur_file_id];
        uint32_t clen = pp_norm_join_path(vfs.d_paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 384u);
        int32_t id = pp_vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }
    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        device const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        uint32_t clen = pp_norm_join_path(idir, ilen, rel, rel_len, cand, 384u);
        int32_t id = pp_vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }
    return -1;
}

// ============================================================
// Macro Table Operations (Epoch-Versioned)
// ============================================================
template <typename NameP>
inline int32_t pp_find_macro(
    device const PpTuMem& tm, NameP name, uint32_t len, uint64_t h, uint32_t epoch)
{
    if (!pp_bloom_test(tm.bloom, h)) return -1;
    uint16_t cur = tm.hash_head[(uint32_t)(h & PP_HASH_MASK)];
    while (cur != PP_HASH_EMPTY) {
        PpMacroDef m = tm.macros[cur];
        if (m.def_epoch <= epoch && epoch < m.undef_epoch &&
            m.name_hash == h && m.name_len == len &&
            dev_streq(tm.text + m.name_off, m.name_len, name, len)) {
            return (int32_t)cur;
        }
        cur = m.next;
    }
    return -1;
}

template <typename NameP>
inline void pp_undef_macro(device PpTuMem& tm, NameP name, uint32_t len, uint64_t h, uint32_t epoch) {
    if (!pp_bloom_test(tm.bloom, h)) return;
    uint16_t cur = tm.hash_head[(uint32_t)(h & PP_HASH_MASK)];
    while (cur != PP_HASH_EMPTY) {
        if (tm.macros[cur].def_epoch <= epoch && epoch < tm.macros[cur].undef_epoch &&
            tm.macros[cur].name_hash == h && tm.macros[cur].name_len == len &&
            dev_streq(tm.text + tm.macros[cur].name_off, tm.macros[cur].name_len, name, len)) {
            tm.macros[cur].undef_epoch = epoch;
            return;
        }
        cur = tm.macros[cur].next;
    }
}

inline uint32_t pp_store_text(device PpTuMem& tm, device const char* s, uint32_t len) {
    if (tm.text_pos + len + 1u > tm.text_cap) {
        tm.err_code = 10;
        return 0u;
    }
    uint32_t off = tm.text_pos;
    for (uint32_t i = 0u; i < len; i++) tm.text[off + i] = s[i];
    tm.text[off + len] = '\0';
    tm.text_pos += len + 1u;
    return off;
}

inline bool pp_hides_contains(device const PpExpFrame* frames, int sp, uint32_t mid) {
    for (int f = 0; f < sp; f++) {
        uint8_t nh = frames[f].num_hides;
        for (uint8_t k = 0u; k < nh; k++) {
            if (frames[f].hides[k] == mid) return true;
        }
    }
    return false;
}

inline uint32_t pp_u32_to_str(uint32_t v, thread char* buf) {
    if (v == 0u) { buf[0] = '0'; return 1u; }
    char tmp[16];
    uint32_t n = 0u;
    while (v > 0u) { tmp[n++] = (char)('0' + (v % 10u)); v /= 10u; }
    for (uint32_t i = 0u; i < n; i++) buf[i] = tmp[n - 1u - i];
    return n;
}

inline bool pp_is_hws(uchar c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

inline bool pp_arg_might_expand(device const PpTuMem& tm, device const char* s, uint32_t len) {
    for (uint32_t i = 0u; i < len; ) {
        uchar c = (uchar)s[i];
        if (c == '"' || c == '\'') {
            uchar q = c; i++;
            while (i < len) {
                if (s[i] == '\\' && i + 1u < len) { i += 2u; continue; }
                if ((uchar)s[i] == q) { i++; break; }
                i++;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint32_t is = i;
            uint64_t h = 14695981039346656037ull;
            while (i < len && is_ident_cont_ch((uchar)s[i])) {
                h ^= (uchar)s[i++]; h *= 1099511628211ull;
            }
            if (h == 0ull) h = 1ull;
            uint32_t il = i - is;
            if (pp_bloom_test(tm.bloom, h) || (il >= 8u && s[is] == '_' && s[is + 1u] == '_')) {
                return true;
            }
            continue;
        }
        i++;
    }
    return false;
}

inline uint32_t pp_substitute_func_call(
    device const PpTuMem& tm,
    device const PpPendingCall& pc,
    device PpWorkerScratch& ws,
    thread uint32_t& wb_pos,
    uint32_t wb_limit)
{
    PpMacroDef md = tm.macros[pc.mid];
    uint32_t sub_off = wb_pos;
    device const char* mb = tm.text + md.body_off;
    uint32_t bl = md.body_len;
    uint32_t nfixed = pc.nfixed;
    bool is_var = (pc.is_var != 0u);
    uint32_t bi = 0u;
    bool paste_next = false;

    while (bi < bl && wb_pos + 16u < wb_limit) {
        uchar bc = (uchar)mb[bi];
        if (bc == '"' || bc == '\'') {
            uchar q = bc;
            ws.work_buf[wb_pos++] = (char)q; bi++;
            while (bi < bl && wb_pos + 2u < wb_limit) {
                uchar qc = (uchar)mb[bi++];
                ws.work_buf[wb_pos++] = (char)qc;
                if (qc == '\\' && bi < bl) ws.work_buf[wb_pos++] = mb[bi++];
                else if (qc == q) break;
            }
            paste_next = false;
            continue;
        }
        // GNU comma elision: `, ## __VA_ARGS__` (or named variadic)
        if (bc == ',' && is_var && (md.flags & PMF_HAS_PASTE)) {
            uint32_t tj = bi + 1u;
            while (tj < bl && pp_is_hws((uchar)mb[tj])) tj++;
            if (tj + 1u < bl && mb[tj] == '#' && mb[tj + 1u] == '#') {
                uint32_t tk = tj + 2u;
                while (tk < bl && pp_is_hws((uchar)mb[tk])) tk++;
                if (tk < bl && is_ident_start_ch((uchar)mb[tk])) {
                    uint32_t ps = tk;
                    uint64_t ph = 14695981039346656037ull;
                    while (tk < bl && is_ident_cont_ch((uchar)mb[tk])) {
                        ph ^= (uchar)mb[tk++]; ph *= 1099511628211ull;
                    }
                    uint32_t pl = tk - ps;
                    bool is_va = (pl == 11u && dev_streq_cstr(mb + ps, 11u, "__VA_ARGS__"));
                    if (!is_va && (md.flags & PMF_GNU_VA)) {
                        PpParamSpan vps = tm.params[md.param_off + nfixed];
                        is_va = (vps.len == pl && dev_streq(tm.text + vps.off, vps.len, mb + ps, pl));
                    }
                    if (is_va) {
                        uint32_t va_len = (nfixed < PP_MAX_PARAMS) ? pc.arg_offs[nfixed * 2u + 1u] : 0u;
                        uint32_t va_off = (nfixed < PP_MAX_PARAMS) ? pc.arg_offs[nfixed * 2u] : 0u;
                        if (va_len == 0u) { bi = tk; continue; }
                        ws.work_buf[wb_pos++] = ',';
                        ws.work_buf[wb_pos++] = ' ';
                        for (uint32_t q = 0u; q < va_len && wb_pos + 2u < wb_limit; q++) {
                            ws.work_buf[wb_pos++] = ws.work_buf[va_off + q];
                        }
                        bi = tk;
                        paste_next = false;
                        continue;
                    }
                }
            }
        }
        // Token paste '##'
        if (bc == '#' && bi + 1u < bl && mb[bi + 1u] == '#') {
            while (wb_pos > sub_off && pp_is_hws((uchar)ws.work_buf[wb_pos - 1u])) wb_pos--;
            bi += 2u;
            while (bi < bl && pp_is_hws((uchar)mb[bi])) bi++;
            paste_next = true;
            continue;
        }
        // Stringification '#'
        if (bc == '#' && (md.flags & PMF_HAS_HASH)) {
            uint32_t tj = bi + 1u;
            while (tj < bl && pp_is_hws((uchar)mb[tj])) tj++;
            if (tj < bl && is_ident_start_ch((uchar)mb[tj])) {
                uint32_t ps = tj;
                uint64_t ph = 14695981039346656037ull;
                while (tj < bl && is_ident_cont_ch((uchar)mb[tj])) {
                    ph ^= (uchar)mb[tj++]; ph *= 1099511628211ull;
                }
                uint32_t pl = tj - ps;
                int pidx = -1;
                for (uint32_t q = 0u; q < nfixed; q++) {
                    PpParamSpan psp = tm.params[md.param_off + q];
                    if (psp.hash == ph && psp.len == pl && dev_streq(tm.text + psp.off, psp.len, mb + ps, pl)) {
                        pidx = (int)q; break;
                    }
                }
                if (pidx < 0 && is_var) {
                    if (pl == 11u && dev_streq_cstr(mb + ps, 11u, "__VA_ARGS__")) pidx = (int)nfixed;
                    else if (md.flags & PMF_GNU_VA) {
                        PpParamSpan vps = tm.params[md.param_off + nfixed];
                        if (vps.hash == ph && vps.len == pl && dev_streq(tm.text + vps.off, vps.len, mb + ps, pl)) pidx = (int)nfixed;
                    }
                }
                if (pidx >= 0) {
                    uint32_t ao = pc.arg_offs[(uint32_t)pidx * 2u];
                    uint32_t al = pc.arg_offs[(uint32_t)pidx * 2u + 1u];
                    ws.work_buf[wb_pos++] = '"';
                    bool in_str = false;
                    uchar qch = 0;
                    bool last_sp = false;
                    for (uint32_t q = 0u; q < al && wb_pos + 4u < wb_limit; q++) {
                        uchar ch = (uchar)ws.work_buf[ao + q];
                        if (!in_str) {
                            if (is_space_ch(ch)) {
                                if (!last_sp) { ws.work_buf[wb_pos++] = ' '; last_sp = true; }
                                continue;
                            }
                            last_sp = false;
                            if (ch == '"' || ch == '\'') {
                                in_str = true; qch = ch;
                                if (ch == '"') ws.work_buf[wb_pos++] = '\\';
                                ws.work_buf[wb_pos++] = (char)ch;
                            } else {
                                ws.work_buf[wb_pos++] = (char)ch;
                            }
                        } else {
                            if (ch == '\\' || ch == '"') ws.work_buf[wb_pos++] = '\\';
                            ws.work_buf[wb_pos++] = (char)ch;
                            if (ch == '\\' && q + 1u < al) {
                                q++;
                                uchar e2 = (uchar)ws.work_buf[ao + q];
                                if (e2 == '\\' || e2 == '"') ws.work_buf[wb_pos++] = '\\';
                                ws.work_buf[wb_pos++] = (char)e2;
                            } else if (ch == qch) {
                                in_str = false;
                            }
                        }
                    }
                    ws.work_buf[wb_pos++] = '"';
                    bi = tj;
                    paste_next = false;
                    continue;
                }
            }
        }
        if (is_ident_start_ch(bc)) {
            uint32_t ps = bi;
            uint64_t ph = 14695981039346656037ull;
            while (bi < bl && is_ident_cont_ch((uchar)mb[bi])) {
                ph ^= (uchar)mb[bi++]; ph *= 1099511628211ull;
            }
            uint32_t pl = bi - ps;
            int pidx = -1;
            for (uint32_t q = 0u; q < nfixed; q++) {
                PpParamSpan psp = tm.params[md.param_off + q];
                if (psp.hash == ph && psp.len == pl && dev_streq(tm.text + psp.off, psp.len, mb + ps, pl)) {
                    pidx = (int)q; break;
                }
            }
            if (pidx < 0 && is_var) {
                if (pl == 11u && dev_streq_cstr(mb + ps, 11u, "__VA_ARGS__")) pidx = (int)nfixed;
                else if (md.flags & PMF_GNU_VA) {
                    PpParamSpan vps = tm.params[md.param_off + nfixed];
                    if (vps.hash == ph && vps.len == pl && dev_streq(tm.text + vps.off, vps.len, mb + ps, pl)) pidx = (int)nfixed;
                }
            }
            if (pidx >= 0) {
                // Check if followed by '##' -> use RAW arg per C99 §6.10.3.3
                uint32_t look = bi;
                while (look < bl && pp_is_hws((uchar)mb[look])) look++;
                bool before_paste = (look + 1u < bl && mb[look] == '#' && mb[look + 1u] == '#');
                bool use_raw = (paste_next || before_paste || !pc.arg_need_exp[(uint32_t)pidx]);
                uint32_t ao = use_raw ? pc.arg_offs[(uint32_t)pidx * 2u] : pc.arg_exp_offs[(uint32_t)pidx * 2u];
                uint32_t al = use_raw ? pc.arg_offs[(uint32_t)pidx * 2u + 1u] : pc.arg_exp_offs[(uint32_t)pidx * 2u + 1u];
                for (uint32_t q = 0u; q < al && wb_pos + 2u < wb_limit; q++) {
                    ws.work_buf[wb_pos++] = ws.work_buf[ao + q];
                }
            } else {
                for (uint32_t q = 0u; q < pl && wb_pos + 2u < wb_limit; q++) {
                    ws.work_buf[wb_pos++] = mb[ps + q];
                }
            }
            paste_next = false;
            continue;
        }
        ws.work_buf[wb_pos++] = (char)bc;
        if (!pp_is_hws(bc)) paste_next = false;
        bi++;
    }
    return sub_off;
}

// ============================================================
// Iterative Macro Expander (C99 §6.10.3 exact, ZERO recursion!)
// ============================================================
inline uint32_t pp_expand_iterative(
    device const PpTuMem& tm,
    thread const GpuVfs& vfs,
    device const char* src,
    uint32_t src_len,
    uint32_t epoch,
    uint32_t base_line,
    uint32_t file_id,
    bool protect_defined,
    device PpWorkerScratch& ws,
    device char* out,
    uint32_t out_cap)
{
    uint32_t wb_pos = 0u;
    uint32_t out_pos = 0u;
    uint32_t cur_line = base_line;
    // Partition work_buf into immutable [0, wb_limit) and 16 disjoint 8 KB arg-output slots [wb_limit, work_cap)
    const uint32_t PP_ARG_SLOT_SZ = 8192u;
    uint32_t wb_limit = (ws.work_cap > 16u * PP_ARG_SLOT_SZ) ? (ws.work_cap - 16u * PP_ARG_SLOT_SZ) : (ws.work_cap / 2u);

    if (src_len > wb_limit / 2u) {
        uint32_t n = min(src_len, out_cap);
        for (uint32_t i = 0u; i < n; i++) out[i] = src[i];
        return n;
    }
    for (uint32_t i = 0u; i < src_len; i++) ws.work_buf[i] = src[i];
    wb_pos = src_len;

    int sp = 1;
    int call_sp = 0;
    ws.frames[0].src_off = 0u;
    ws.frames[0].src_len = src_len;
    ws.frames[0].pos = 0u;
    ws.frames[0].num_hides = 0u;
    ws.frames[0].mode = 0u;
    ws.frames[0].call_idx = -1;

    bool expect_defined_arg = false;
    int iter_guard = 0;

    while (sp > 0 && iter_guard < 3000000) {
        iter_guard++;
        device PpExpFrame& fr = ws.frames[sp - 1];
        device char* cur_out = (fr.mode == 0u) ? out : ws.work_buf;
        uint32_t cur_cap = (fr.mode == 0u) ? out_cap : (wb_limit + ((uint32_t)fr.call_idx + 1u) * PP_ARG_SLOT_SZ);
        uint32_t cur_opos = (fr.mode == 0u) ? out_pos : fr.arg_out_pos;

        if (fr.pos >= fr.src_len) {
            uint8_t fmode = fr.mode;
            int32_t cidx = fr.call_idx;
            uint32_t arg_s = fr.arg_out_start;
            uint32_t arg_e = fr.arg_out_pos;
            sp--;
            if (fmode == 2u) {
                if (sp > 0) ws.frames[sp - 1].arg_out_pos = arg_e;
                continue;
            }
            if (fmode == 1u && cidx >= 0 && cidx < call_sp) {
                device PpPendingCall& pc = ws.calls[cidx];
                uint32_t finished_arg = pc.next_arg;
                uint32_t alen = (arg_e >= arg_s) ? (arg_e - arg_s) : 0u;
                // Copy expanded arg from its disjoint slot into immutable [0, wb_limit)
                if (alen > 0u && wb_pos + alen < wb_limit) {
                    uint32_t copy_off = wb_pos;
                    for (uint32_t q = 0u; q < alen; q++) ws.work_buf[copy_off + q] = ws.work_buf[arg_s + q];
                    wb_pos += alen;
                    pc.arg_exp_offs[finished_arg * 2u] = copy_off;
                    pc.arg_exp_offs[finished_arg * 2u + 1u] = alen;
                } else {
                    pc.arg_exp_offs[finished_arg * 2u] = arg_s;
                    pc.arg_exp_offs[finished_arg * 2u + 1u] = 0u;
                }
                // Find next arg needing pre-expansion
                uint32_t nx = finished_arg + 1u;
                while (nx < pc.max_arg && !pc.arg_need_exp[nx]) nx++;
                if (nx < pc.max_arg && sp < (int)PP_MAX_EXP_FRAMES && wb_pos + 128u < wb_limit) {
                    uint32_t slot_s = wb_limit + (uint32_t)cidx * PP_ARG_SLOT_SZ;
                    pc.next_arg = nx;
                    ws.frames[sp].src_off = pc.arg_offs[nx * 2u];
                    ws.frames[sp].src_len = pc.arg_offs[nx * 2u + 1u];
                    ws.frames[sp].pos = 0u;
                    ws.frames[sp].num_hides = 0u;
                    ws.frames[sp].mode = 1u;
                    ws.frames[sp].arg_out_start = slot_s;
                    ws.frames[sp].arg_out_pos = slot_s;
                    ws.frames[sp].call_idx = cidx;
                    sp++;
                } else {
                    // All args pre-expanded! Substitute body into immutable [0, wb_limit) & push frame
                    uint32_t sub_off = pp_substitute_func_call(tm, pc, ws, wb_pos, wb_limit);
                    uint32_t sub_len = wb_pos - sub_off;
                    uint32_t p_mid = pc.mid;
                    uint8_t p_nh = pc.saved_nh;
                    uint8_t p_cmode = pc.caller_mode;
                    int32_t p_ccidx = pc.caller_cidx;
                    uint32_t p_cstart = pc.caller_arg_start;
                    uint32_t p_cpos = pc.caller_arg_pos;
                    uint32_t p_hides[PP_MAX_HIDESET];
                    for (uint8_t q = 0u; q < p_nh; q++) p_hides[q] = pc.saved_hides[q];
                    call_sp--;
                    if (sub_len > 0u && sp < (int)PP_MAX_EXP_FRAMES) {
                        if (sp > 0 && ws.frames[sp - 1].mode == 0u && out_pos > 0u && out_pos < out_cap &&
                            is_ident_cont_ch((uchar)out[out_pos - 1u]) &&
                            is_ident_cont_ch((uchar)ws.work_buf[sub_off])) {
                            out[out_pos++] = ' ';
                        }
                        ws.frames[sp].src_off = sub_off;
                        ws.frames[sp].src_len = sub_len;
                        ws.frames[sp].pos = 0u;
                        uint8_t nh = 0u;
                        ws.frames[sp].hides[nh++] = p_mid;
                        for (uint8_t q = 0u; q < p_nh && nh < PP_MAX_HIDESET; q++) {
                            ws.frames[sp].hides[nh++] = p_hides[q];
                        }
                        ws.frames[sp].num_hides = nh;
                        ws.frames[sp].mode = (p_cmode == 0u) ? 0u : 2u;
                        ws.frames[sp].arg_out_start = p_cstart;
                        ws.frames[sp].arg_out_pos = p_cpos;
                        ws.frames[sp].call_idx = p_ccidx;
                        sp++;
                    }
                }
            }
            continue;
        }

        device const char* cur_s = ws.work_buf + fr.src_off;
        uint32_t p = fr.pos;
        uint32_t n = fr.src_len;
        uchar c = (uchar)cur_s[p];

        if (c == '\n') {
            if (fr.mode == 0u && sp == 1) cur_line++;
            if (cur_opos < cur_cap) cur_out[cur_opos++] = '\n';
            fr.pos = p + 1u;
            if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
            continue;
        }
        if (c == '"' || c == '\'') {
            uchar q = c;
            if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)q;
            p++;
            while (p < n) {
                uchar cc = (uchar)cur_s[p++];
                if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)cc;
                if (cc == '\n' && fr.mode == 0u && sp == 1) cur_line++;
                if (cc == '\\' && p < n) {
                    uchar esc = (uchar)cur_s[p++];
                    if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)esc;
                    if (esc == '\n' && fr.mode == 0u && sp == 1) cur_line++;
                } else if (cc == q) {
                    break;
                }
            }
            fr.pos = p;
            if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint32_t id_s = p;
            uint64_t h = 14695981039346656037ull;
            while (p < n && is_ident_cont_ch((uchar)cur_s[p])) {
                h ^= (uchar)cur_s[p++];
                h *= 1099511628211ull;
            }
            uint32_t id_l = p - id_s;
            if (h == 0ull) h = 1ull;

            if (protect_defined && fr.mode == 0u) {
                if (id_l == 7u && cur_s[id_s] == 'd' && dev_streq_cstr(cur_s + id_s, 7u, "defined")) {
                    for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                    fr.pos = p; out_pos = cur_opos;
                    expect_defined_arg = true;
                    continue;
                }
                if (expect_defined_arg) {
                    for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                    fr.pos = p; out_pos = cur_opos;
                    expect_defined_arg = false;
                    continue;
                }
            }

            // Dynamic built-in macros
            if (id_l >= 8u && cur_s[id_s] == '_' && cur_s[id_s + 1u] == '_') {
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__LINE__")) {
                    char nb[16]; uint32_t nl = pp_u32_to_str(cur_line, nb);
                    for (uint32_t k = 0u; k < nl && cur_opos < cur_cap; k++) cur_out[cur_opos++] = nb[k];
                    fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                if (id_l == 11u && dev_streq_cstr(cur_s + id_s, 11u, "__COUNTER__")) {
                    char nb[16]; uint32_t nl = pp_u32_to_str(ws.counter++, nb);
                    for (uint32_t k = 0u; k < nl && cur_opos < cur_cap; k++) cur_out[cur_opos++] = nb[k];
                    fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__FILE__")) {
                    if (cur_opos < cur_cap) cur_out[cur_opos++] = '"';
                    if (file_id < vfs.num_files) {
                        VfsFileEntry fe = vfs.d_files[file_id];
                        for (uint32_t k = 0u; k < fe.path_len && cur_opos + 2u < cur_cap; k++) {
                            char fc = vfs.d_paths[fe.path_off + k];
                            if (fc == '\\' || fc == '"') cur_out[cur_opos++] = '\\';
                            cur_out[cur_opos++] = fc;
                        }
                    }
                    if (cur_opos < cur_cap) cur_out[cur_opos++] = '"';
                    fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__DATE__")) {
                    constant const char* dt = "\"Dec 30 2026\"";
                    for (uint32_t k = 0u; k < 13u && cur_opos < cur_cap; k++) cur_out[cur_opos++] = dt[k];
                    fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__TIME__")) {
                    constant const char* tm_s = "\"00:00:00\"";
                    for (uint32_t k = 0u; k < 10u && cur_opos < cur_cap; k++) cur_out[cur_opos++] = tm_s[k];
                    fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
            }

            int32_t mid = pp_find_macro(tm, cur_s + id_s, id_l, h, epoch);
            if (mid < 0 || pp_hides_contains(ws.frames, sp, (uint32_t)mid)) {
                for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                continue;
            }

            PpMacroDef md = tm.macros[mid];
            if (!(md.flags & PMF_FUNC)) {
                fr.pos = p;
                if (md.body_len == 0u) {
                    if (cur_opos < cur_cap && cur_opos > 0u && cur_out[cur_opos - 1u] != ' ') cur_out[cur_opos++] = ' ';
                    if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                if (sp >= (int)PP_MAX_EXP_FRAMES || wb_pos + md.body_len + 64u > wb_limit) {
                    for (uint32_t k = 0u; k < md.body_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = tm.text[md.body_off + k];
                    if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                    continue;
                }
                uint32_t new_off = wb_pos;
                if (!(md.flags & PMF_HAS_PASTE)) {
                    for (uint32_t k = 0u; k < md.body_len; k++) ws.work_buf[wb_pos++] = tm.text[md.body_off + k];
                } else {
                    device const char* mb = tm.text + md.body_off;
                    uint32_t bi = 0u;
                    while (bi < md.body_len && wb_pos + 2u < wb_limit) {
                        if (mb[bi] == '#' && bi + 1u < md.body_len && mb[bi + 1u] == '#') {
                            while (wb_pos > new_off && pp_is_hws((uchar)ws.work_buf[wb_pos - 1u])) wb_pos--;
                            bi += 2u;
                            while (bi < md.body_len && pp_is_hws((uchar)mb[bi])) bi++;
                        } else {
                            ws.work_buf[wb_pos++] = mb[bi++];
                        }
                    }
                }
                uint32_t new_len = wb_pos - new_off;
                if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                    new_len > 0u && is_ident_cont_ch((uchar)ws.work_buf[new_off])) {
                    cur_out[cur_opos++] = ' ';
                }
                if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                ws.frames[sp].src_off = new_off;
                ws.frames[sp].src_len = new_len;
                ws.frames[sp].pos = 0u;
                ws.frames[sp].num_hides = 1u;
                ws.frames[sp].hides[0] = (uint32_t)mid;
                ws.frames[sp].mode = (fr.mode == 0u) ? 0u : 2u;
                ws.frames[sp].arg_out_start = fr.arg_out_start;
                ws.frames[sp].arg_out_pos = fr.arg_out_pos;
                ws.frames[sp].call_idx = fr.call_idx;
                sp++;
                continue;
            }

            // Function-like macro: peek for '('
            uint32_t lp = p;
            while (lp < n && is_space_ch((uchar)cur_s[lp])) lp++;
            bool found_lp = (lp < n && cur_s[lp] == '(');
            int lp_frame = sp - 1;
            uint32_t saved_parent_pos = 0u;
            if (!found_lp && lp >= n) {
                for (int pf = sp - 2; pf >= 0; pf--) {
                    if ((ws.frames[pf].mode == 0u) != (fr.mode == 0u) || ws.frames[pf].call_idx != fr.call_idx) break;
                    device const char* ps = ws.work_buf + ws.frames[pf].src_off;
                    uint32_t pp = ws.frames[pf].pos;
                    uint32_t pn = ws.frames[pf].src_len;
                    while (pp < pn && is_space_ch((uchar)ps[pp])) pp++;
                    if (pp < pn) {
                        if (ps[pp] == '(') {
                            found_lp = true;
                            lp_frame = pf;
                            saved_parent_pos = pp;
                        }
                        break;
                    }
                }
            }
            if (!found_lp) {
                for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                continue;
            }

            if (call_sp >= 16 || sp >= (int)PP_MAX_EXP_FRAMES - 1) {
                for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                fr.pos = p; if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
                continue;
            }

            // Collect raw arguments into ws.calls[call_sp]
            uint8_t call_mode = fr.mode;
            int32_t call_parent_cidx = fr.call_idx;
            uint32_t call_arg_out_start = fr.arg_out_start;
            uint32_t call_arg_out_pos = fr.arg_out_pos;
            uint32_t arg_src_off = ws.frames[lp_frame].src_off;
            uint32_t arg_src_len = ws.frames[lp_frame].src_len;
            device const char* asrc = ws.work_buf + arg_src_off;
            uint32_t ap = (lp_frame == sp - 1) ? (lp + 1u) : (saved_parent_pos + 1u);

            device PpPendingCall& pc = ws.calls[call_sp];
            pc.mid = (uint32_t)mid;
            pc.nfixed = (uint32_t)((md.num_params > 0) ? md.num_params : 0);
            pc.is_var = (md.flags & PMF_VARIADIC) ? 1u : 0u;
            uint32_t max_arg = pc.is_var ? (pc.nfixed + 1u) : pc.nfixed;
            if (max_arg > PP_MAX_PARAMS) max_arg = PP_MAX_PARAMS;
            pc.max_arg = max_arg;
            for (uint32_t k = 0u; k < PP_MAX_PARAMS; k++) {
                pc.arg_offs[k * 2u] = 0u; pc.arg_offs[k * 2u + 1u] = 0u;
                pc.arg_exp_offs[k * 2u] = 0u; pc.arg_exp_offs[k * 2u + 1u] = 0u;
                pc.arg_need_exp[k] = 0u;
            }

            uint32_t arg_idx = 0u;
            uint32_t cur_as = ap;
            int pd = 1;
            while (ap < arg_src_len && pd > 0) {
                uchar ac = (uchar)asrc[ap];
                if (ac == '\n' && call_mode == 0u && lp_frame == 0) cur_line++;
                if (ac == '"' || ac == '\'') {
                    ap++;
                    while (ap < arg_src_len) {
                        uchar qc = (uchar)asrc[ap++];
                        if (qc == '\n' && call_mode == 0u && lp_frame == 0) cur_line++;
                        if (qc == '\\' && ap < arg_src_len) {
                            if (asrc[ap] == '\n' && call_mode == 0u && lp_frame == 0) cur_line++;
                            ap++;
                        } else if (qc == ac) break;
                    }
                    continue;
                }
                if (ac == '(') { pd++; ap++; continue; }
                if (ac == ')') {
                    pd--;
                    if (pd == 0) {
                        uint32_t s0 = cur_as, e0 = ap;
                        while (s0 < e0 && is_space_ch((uchar)asrc[s0])) s0++;
                        while (e0 > s0 && is_space_ch((uchar)asrc[e0 - 1u])) e0--;
                        if (arg_idx < PP_MAX_PARAMS) {
                            pc.arg_offs[arg_idx * 2u] = arg_src_off + s0;
                            pc.arg_offs[arg_idx * 2u + 1u] = e0 - s0;
                            pc.arg_exp_offs[arg_idx * 2u] = arg_src_off + s0;
                            pc.arg_exp_offs[arg_idx * 2u + 1u] = e0 - s0;
                        }
                        ap++;
                        break;
                    }
                    ap++;
                    continue;
                }
                if (ac == ',' && pd == 1 && (!pc.is_var || arg_idx < pc.nfixed)) {
                    uint32_t s0 = cur_as, e0 = ap;
                    while (s0 < e0 && is_space_ch((uchar)asrc[s0])) s0++;
                    while (e0 > s0 && is_space_ch((uchar)asrc[e0 - 1u])) e0--;
                    if (arg_idx < PP_MAX_PARAMS) {
                        pc.arg_offs[arg_idx * 2u] = arg_src_off + s0;
                        pc.arg_offs[arg_idx * 2u + 1u] = e0 - s0;
                        pc.arg_exp_offs[arg_idx * 2u] = arg_src_off + s0;
                        pc.arg_exp_offs[arg_idx * 2u + 1u] = e0 - s0;
                    }
                    arg_idx++;
                    ap++;
                    cur_as = ap;
                    continue;
                }
                ap++;
            }

            pc.saved_nh = 0u;
            if (lp_frame < sp - 1) {
                for (int f = sp - 1; f > lp_frame; f--) {
                    for (uint8_t h_i = 0u; h_i < ws.frames[f].num_hides && pc.saved_nh < PP_MAX_HIDESET; h_i++) {
                        pc.saved_hides[pc.saved_nh++] = ws.frames[f].hides[h_i];
                    }
                }
                sp = lp_frame + 1;
            }
            ws.frames[lp_frame].pos = ap;
            if (call_mode == 0u) out_pos = cur_opos; else ws.frames[lp_frame].arg_out_pos = cur_opos;

            pc.caller_mode = call_mode;
            pc.caller_cidx = call_parent_cidx;
            pc.caller_arg_start = call_arg_out_start;
            pc.caller_arg_pos = cur_opos;

            // Check which args contain expandable identifiers (supports nested calls up to call_sp < 15!)
            uint32_t first_exp = max_arg;
            if (call_sp < 15) {
                for (uint32_t k = 0u; k < max_arg; k++) {
                    uint32_t al = pc.arg_offs[k * 2u + 1u];
                    if (al > 0u && pp_arg_might_expand(tm, ws.work_buf + pc.arg_offs[k * 2u], al)) {
                        pc.arg_need_exp[k] = 1u;
                        if (first_exp == max_arg) first_exp = k;
                    }
                }
            }

            if (first_exp < max_arg && wb_pos + 256u < wb_limit) {
                int cidx = call_sp++;
                uint32_t slot_s = wb_limit + (uint32_t)cidx * PP_ARG_SLOT_SZ;
                pc.next_arg = first_exp;
                ws.frames[sp].src_off = pc.arg_offs[first_exp * 2u];
                ws.frames[sp].src_len = pc.arg_offs[first_exp * 2u + 1u];
                ws.frames[sp].pos = 0u;
                ws.frames[sp].num_hides = 0u;
                ws.frames[sp].mode = 1u;
                ws.frames[sp].arg_out_start = slot_s;
                ws.frames[sp].arg_out_pos = slot_s;
                ws.frames[sp].call_idx = cidx;
                sp++;
                continue;
            }

            // No pre-expansion needed: substitute immediately into immutable [0, wb_limit)!
            if (wb_pos + md.body_len + 256u > wb_limit) {
                for (uint32_t k = 0u; k < md.body_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = tm.text[md.body_off + k];
                if (call_mode == 0u) out_pos = cur_opos; else ws.frames[lp_frame].arg_out_pos = cur_opos;
                continue;
            }
            uint32_t sub_off = pp_substitute_func_call(tm, pc, ws, wb_pos, wb_limit);
            uint32_t sub_len = wb_pos - sub_off;
            if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                sub_len > 0u && is_ident_cont_ch((uchar)ws.work_buf[sub_off])) {
                cur_out[cur_opos++] = ' ';
            }
            if (call_mode == 0u) out_pos = cur_opos; else ws.frames[lp_frame].arg_out_pos = cur_opos;
            if (sub_len > 0u) {
                ws.frames[sp].src_off = sub_off;
                ws.frames[sp].src_len = sub_len;
                ws.frames[sp].pos = 0u;
                uint8_t nh = 0u;
                ws.frames[sp].hides[nh++] = (uint32_t)mid;
                for (uint8_t h_i = 0u; h_i < pc.saved_nh && nh < PP_MAX_HIDESET; h_i++) {
                    ws.frames[sp].hides[nh++] = pc.saved_hides[h_i];
                }
                ws.frames[sp].num_hides = nh;
                ws.frames[sp].mode = (call_mode == 0u) ? 0u : 2u;
                ws.frames[sp].arg_out_start = call_arg_out_start;
                ws.frames[sp].arg_out_pos = cur_opos;
                ws.frames[sp].call_idx = call_parent_cidx;
                sp++;
            }
            continue;
        }

        if (protect_defined && fr.mode == 0u && expect_defined_arg) {
            if (c != '(' && !pp_is_hws(c)) expect_defined_arg = false;
        }

        if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)c;
        fr.pos = p + 1u;
        if (fr.mode == 0u) out_pos = cur_opos; else fr.arg_out_pos = cur_opos;
    }
    return out_pos;
}

// ============================================================
// Iterative C99 #if / #elif Constant Integer Expression Evaluator
// Exact shunting-yard with short-circuit &&, ||, ?: and signed/unsigned 64-bit!
// ============================================================
enum PpIfOp : uint8_t {
    IOP_LPAREN = 0,
    IOP_TERN_Q = 1, IOP_TERN_C = 2,
    IOP_LOR    = 3, IOP_LAND   = 4,
    IOP_BOR    = 5, IOP_BXOR   = 6, IOP_BAND = 7,
    IOP_EQ     = 8, IOP_NE     = 9,
    IOP_LT     = 10, IOP_LE    = 11, IOP_GT  = 12, IOP_GE = 13,
    IOP_SHL    = 14, IOP_SHR   = 15,
    IOP_ADD    = 16, IOP_SUB   = 17,
    IOP_MUL    = 18, IOP_DIV   = 19, IOP_MOD = 20,
    IOP_UPLUS  = 21, IOP_UMINUS = 22, IOP_UBNOT = 23, IOP_ULNOT = 24
};

inline uint8_t pp_if_prec(uint8_t op) {
    switch (op) {
        case IOP_LPAREN: return 0u;
        case IOP_TERN_Q:
        case IOP_TERN_C: return 1u;
        case IOP_LOR:    return 2u;
        case IOP_LAND:   return 3u;
        case IOP_BOR:    return 4u;
        case IOP_BXOR:   return 5u;
        case IOP_BAND:   return 6u;
        case IOP_EQ:
        case IOP_NE:     return 7u;
        case IOP_LT:
        case IOP_LE:
        case IOP_GT:
        case IOP_GE:     return 8u;
        case IOP_SHL:
        case IOP_SHR:    return 9u;
        case IOP_ADD:
        case IOP_SUB:    return 10u;
        case IOP_MUL:
        case IOP_DIV:
        case IOP_MOD:    return 11u;
        default:         return 12u;
    }
}

inline bool pp_if_apply_top(
    thread int64_t* vals, thread uint8_t* isu, thread uint8_t* ops,
    thread int& vsp, thread int& osp)
{
    if (osp <= 0) return false;
    uint8_t op = ops[--osp];
    if (op == IOP_TERN_Q) return false;
    if (op == IOP_TERN_C) {
        if (vsp < 3) return false;
        int64_t fv = vals[--vsp]; uint8_t fu = isu[vsp];
        int64_t tv = vals[--vsp]; uint8_t tu = isu[vsp];
        int64_t cv = vals[vsp - 1];
        vals[vsp - 1] = cv ? tv : fv;
        isu[vsp - 1] = (tu | fu);
        return true;
    }
    if (op >= IOP_UPLUS) {
        if (vsp < 1) return false;
        int i = vsp - 1;
        if (op == IOP_UMINUS) vals[i] = -vals[i];
        else if (op == IOP_UBNOT) vals[i] = ~vals[i];
        else if (op == IOP_ULNOT) { vals[i] = (vals[i] == 0) ? 1 : 0; isu[i] = 0u; }
        return true;
    }
    if (vsp < 2) return false;
    int64_t r = vals[--vsp]; uint8_t ru = isu[vsp];
    int64_t l = vals[vsp - 1]; uint8_t lu = isu[vsp - 1];
    bool u = (lu | ru) != 0u;
    int64_t res = 0;
    uint8_t res_u = 0u;
    switch (op) {
        case IOP_LOR:  res = (l != 0 || r != 0) ? 1 : 0; break;
        case IOP_LAND: res = (l != 0 && r != 0) ? 1 : 0; break;
        case IOP_BOR:  res = l | r; res_u = u ? 1u : 0u; break;
        case IOP_BXOR: res = l ^ r; res_u = u ? 1u : 0u; break;
        case IOP_BAND: res = l & r; res_u = u ? 1u : 0u; break;
        case IOP_EQ:   res = (l == r) ? 1 : 0; break;
        case IOP_NE:   res = (l != r) ? 1 : 0; break;
        case IOP_LT:   res = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
        case IOP_LE:   res = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
        case IOP_GT:   res = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
        case IOP_GE:   res = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
        case IOP_SHL:  res = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
        case IOP_SHR:  res = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
        case IOP_ADD:  res = l + r; res_u = u ? 1u : 0u; break;
        case IOP_SUB:  res = l - r; res_u = u ? 1u : 0u; break;
        case IOP_MUL:  res = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u ? 1u : 0u; break;
        case IOP_DIV:  res = (r == 0) ? 0 : (u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r)); res_u = u ? 1u : 0u; break;
        case IOP_MOD:  res = (r == 0) ? 0 : (u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r)); res_u = u ? 1u : 0u; break;
        default: return false;
    }
    vals[vsp - 1] = res;
    isu[vsp - 1] = res_u;
    return true;
}

inline int64_t pp_eval_if_expr(
    device const PpTuMem& tm,
    thread const GpuVfs& vfs,
    int32_t cur_file_id,
    device const char* s, uint32_t n)
{
    int64_t vals[48];
    uint8_t isu[48];
    uint8_t ops[48];
    int vsp = 0, osp = 0;
    uint32_t p = 0u;
    bool expect_val = true;

    while (p < n) {
        while (p < n && is_space_ch((uchar)s[p])) p++;
        if (p >= n) break;
        uchar c = (uchar)s[p];

        if (expect_val) {
            if (c == '(') {
                if (osp < 48) ops[osp++] = IOP_LPAREN;
                p++; continue;
            }
            if (c == '+') { if (osp < 48) ops[osp++] = IOP_UPLUS; p++; continue; }
            if (c == '-') { if (osp < 48) ops[osp++] = IOP_UMINUS; p++; continue; }
            if (c == '~') { if (osp < 48) ops[osp++] = IOP_UBNOT; p++; continue; }
            if (c == '!' && (p + 1u >= n || s[p + 1u] != '=')) { if (osp < 48) ops[osp++] = IOP_ULNOT; p++; continue; }
            if (c == '\'') {
                p++; int64_t cv = 0;
                while (p < n && s[p] != '\'') {
                    int ch = (s[p] == '\\') ? (p++, decode_escape_char(s, p, n)) : (uchar)s[p++];
                    cv = (cv << 8) | (ch & 0xFF);
                }
                if (p < n && s[p] == '\'') p++;
                if (vsp < 48) { vals[vsp] = cv; isu[vsp] = 0u; vsp++; }
                expect_val = false;
                continue;
            }
            if (is_digit_ch(c)) {
                uint64_t v = 0ull; bool u = false;
                if (c == '0' && p + 1u < n && (s[p + 1u] == 'x' || s[p + 1u] == 'X')) {
                    p += 2u;
                    while (p < n && is_xdigit_ch((uchar)s[p])) {
                        char d = s[p++];
                        uint64_t dv = (d >= '0' && d <= '9') ? (uint64_t)(d - '0') : (d >= 'a' && d <= 'f') ? (uint64_t)(d - 'a' + 10) : (uint64_t)(d - 'A' + 10);
                        v = (v << 4) | dv;
                    }
                } else if (c == '0' && p + 1u < n && (s[p + 1u] == 'b' || s[p + 1u] == 'B')) {
                    p += 2u;
                    while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (uint64_t)(s[p++] - '0');
                } else if (c == '0') {
                    p++;
                    while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (uint64_t)(s[p++] - '0');
                } else {
                    while (p < n && is_digit_ch((uchar)s[p])) v = v * 10ull + (uint64_t)(s[p++] - '0');
                }
                while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                    if (s[p] == 'u' || s[p] == 'U') u = true;
                    p++;
                }
                if (!u && v > 0x7FFFFFFFFFFFFFFFull) u = true;
                if (vsp < 48) { vals[vsp] = (int64_t)v; isu[vsp] = u ? 1u : 0u; vsp++; }
                expect_val = false;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ull;
                while (p < n && is_ident_cont_ch((uchar)s[p])) { h ^= (uchar)s[p++]; h *= 1099511628211ull; }
                uint32_t nl = p - ns;
                if (nl == 7u && dev_streq_cstr(s + ns, 7u, "defined")) {
                    while (p < n && is_space_ch((uchar)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((uchar)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ull;
                    while (p < n && is_ident_cont_ch((uchar)s[p])) { mh ^= (uchar)s[p++]; mh *= 1099511628211ull; }
                    uint32_t ml = p - ms;
                    if (par) { while (p < n && is_space_ch((uchar)s[p])) p++; if (p < n && s[p] == ')') p++; }
                    bool is_def = (ml > 0u && pp_find_macro(tm, s + ms, ml, mh ? mh : 1ull, tm.epoch) >= 0) ||
                                  (ml == 8u && (dev_streq_cstr(s + ms, 8u, "__LINE__") || dev_streq_cstr(s + ms, 8u, "__FILE__")));
                    if (vsp < 48) { vals[vsp] = is_def ? 1 : 0; isu[vsp] = 0u; vsp++; }
                    expect_val = false;
                    continue;
                }
                if ((nl == 13u && dev_streq_cstr(s + ns, 13u, "__has_include")) ||
                    (nl == 18u && dev_streq_cstr(s + ns, 18u, "__has_include_next"))) {
                    bool is_next = (nl == 18u);
                    while (p < n && is_space_ch((uchar)s[p])) p++;
                    int64_t found = 0;
                    if (p < n && s[p] == '(') {
                        p++;
                        while (p < n && is_space_ch((uchar)s[p])) p++;
                        if (p < n && (s[p] == '"' || s[p] == '<')) {
                            uchar endq = (s[p] == '"') ? '"' : '>';
                            bool is_q = (s[p] == '"');
                            p++;
                            uint32_t rs = p;
                            while (p < n && (uchar)s[p] != endq) p++;
                            if (pp_vfs_resolve_include(vfs, cur_file_id, s + rs, p - rs, is_q, is_next) >= 0) found = 1;
                            if (p < n) p++;
                        }
                        int d = 1;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                    }
                    if (vsp < 48) { vals[vsp] = found; isu[vsp] = 0u; vsp++; }
                    expect_val = false;
                    continue;
                }
                // Check __has_builtin / __has_attribute / __has_feature / __has_extension / unknown func-like -> 0
                while (p < n && is_space_ch((uchar)s[p])) p++;
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                // Unknown identifier evaluates to 0 per C99 §6.10.1
                if (vsp < 48) { vals[vsp] = 0; isu[vsp] = 0u; vsp++; }
                expect_val = false;
                continue;
            }
            // Unknown char in value position: push 0 and advance
            if (vsp < 48) { vals[vsp] = 0; isu[vsp] = 0u; vsp++; }
            p++;
            expect_val = false;
            continue;
        }

        // Operator position
        if (c == ')') {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) break;
            }
            if (osp > 0 && ops[osp - 1] == IOP_LPAREN) osp--;
            p++;
            continue;
        }
        uint8_t op = 0xFFu;
        uint32_t oplen = 1u;
        uchar c1 = (p + 1u < n) ? (uchar)s[p + 1u] : 0u;
        if (c == '?') op = IOP_TERN_Q;
        else if (c == ':') op = IOP_TERN_C;
        else if (c == '|' && c1 == '|') { op = IOP_LOR; oplen = 2u; }
        else if (c == '&' && c1 == '&') { op = IOP_LAND; oplen = 2u; }
        else if (c == '|') op = IOP_BOR;
        else if (c == '^') op = IOP_BXOR;
        else if (c == '&') op = IOP_BAND;
        else if (c == '=' && c1 == '=') { op = IOP_EQ; oplen = 2u; }
        else if (c == '!' && c1 == '=') { op = IOP_NE; oplen = 2u; }
        else if (c == '<' && c1 == '<') { op = IOP_SHL; oplen = 2u; }
        else if (c == '>' && c1 == '>') { op = IOP_SHR; oplen = 2u; }
        else if (c == '<' && c1 == '=') { op = IOP_LE; oplen = 2u; }
        else if (c == '>' && c1 == '=') { op = IOP_GE; oplen = 2u; }
        else if (c == '<') op = IOP_LT;
        else if (c == '>') op = IOP_GT;
        else if (c == '+') op = IOP_ADD;
        else if (c == '-') op = IOP_SUB;
        else if (c == '*') op = IOP_MUL;
        else if (c == '/') op = IOP_DIV;
        else if (c == '%') op = IOP_MOD;
        else { p++; continue; }

        p += oplen;
        if (op == IOP_TERN_Q) {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN && pp_if_prec(ops[osp - 1]) > pp_if_prec(IOP_TERN_Q)) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) break;
            }
            if (osp < 48) ops[osp++] = IOP_TERN_Q;
            expect_val = true;
            continue;
        }
        if (op == IOP_TERN_C) {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN && ops[osp - 1] != IOP_TERN_Q) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) break;
            }
            if (osp > 0 && ops[osp - 1] == IOP_TERN_Q) ops[osp - 1] = IOP_TERN_C;
            expect_val = true;
            continue;
        }
        uint8_t prec = pp_if_prec(op);
        while (osp > 0 && ops[osp - 1] != IOP_LPAREN && ops[osp - 1] != IOP_TERN_Q &&
               pp_if_prec(ops[osp - 1]) >= prec) {
            if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) break;
        }
        if (osp < 48) ops[osp++] = op;
        expect_val = true;
    }

    while (osp > 0) {
        if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) break;
    }
    return (vsp > 0) ? vals[vsp - 1] : 0;
}

// ============================================================
// Pass 1 Helper: Parse & Install #define Directive
// ============================================================
inline void pp_parse_define(device PpTuMem& tm, device const char* line, uint32_t len, uint32_t epoch) {
    uint32_t p = 0u;
    while (p < len && pp_is_hws((uchar)line[p])) p++;
    if (p >= len || !is_ident_start_ch((uchar)line[p])) return;
    uint32_t ns = p;
    uint64_t nh = 14695981039346656037ull;
    while (p < len && is_ident_cont_ch((uchar)line[p])) { nh ^= (uchar)line[p++]; nh *= 1099511628211ull; }
    uint32_t nl = p - ns;
    if (nh == 0ull) nh = 1ull;

    int16_t num_params = -1;
    uint8_t flags = PMF_NONE;
    uint32_t param_off = tm.num_params;

    // Function-like macro iff '(' immediately follows name (no whitespace!)
    if (p < len && line[p] == '(') {
        flags |= PMF_FUNC;
        num_params = 0;
        p++;
        while (p < len) {
            while (p < len && pp_is_hws((uchar)line[p])) p++;
            if (p < len && line[p] == ')') { p++; break; }
            if (p + 2u < len && line[p] == '.' && line[p + 1u] == '.' && line[p + 2u] == '.') {
                flags |= PMF_VARIADIC;
                p += 3u;
                while (p < len && pp_is_hws((uchar)line[p])) p++;
                if (p < len && line[p] == ')') p++;
                break;
            }
            if (p < len && is_ident_start_ch((uchar)line[p])) {
                uint32_t ps = p;
                uint64_t ph = 14695981039346656037ull;
                while (p < len && is_ident_cont_ch((uchar)line[p])) { ph ^= (uchar)line[p++]; ph *= 1099511628211ull; }
                uint32_t pl = p - ps;
                if (ph == 0ull) ph = 1ull;
                while (p < len && pp_is_hws((uchar)line[p])) p++;
                // Check GNU named variadic: args...
                if (p + 2u < len && line[p] == '.' && line[p + 1u] == '.' && line[p + 2u] == '.') {
                    flags |= (PMF_VARIADIC | PMF_GNU_VA);
                    if (tm.num_params < tm.max_params) {
                        uint32_t toff = pp_store_text(tm, line + ps, pl);
                        tm.params[tm.num_params++] = PpParamSpan{toff, pl, ph};
                    }
                    p += 3u;
                    while (p < len && pp_is_hws((uchar)line[p])) p++;
                    if (p < len && line[p] == ')') p++;
                    break;
                }
                if (tm.num_params < tm.max_params) {
                    uint32_t toff = pp_store_text(tm, line + ps, pl);
                    tm.params[tm.num_params++] = PpParamSpan{toff, pl, ph};
                    num_params++;
                }
                if (p < len && line[p] == ',') { p++; continue; }
                if (p < len && line[p] == ')') { p++; break; }
            } else {
                p++;
            }
        }
    }

    // Body: trim leading/trailing horizontal whitespace
    while (p < len && pp_is_hws((uchar)line[p])) p++;
    uint32_t be = len;
    while (be > p && pp_is_hws((uchar)line[be - 1u])) be--;
    uint32_t bl = be - p;

    // Scan body for '#' and '##' (outside strings/chars)
    for (uint32_t i = p; i < be; i++) {
        uchar bc = (uchar)line[i];
        if (bc == '"' || bc == '\'') {
            uchar q = bc; i++;
            while (i < be) {
                if (line[i] == '\\' && i + 1u < be) { i += 2u; continue; }
                if ((uchar)line[i] == q) break;
                i++;
            }
            continue;
        }
        if (bc == '#') {
            if (i + 1u < be && line[i + 1u] == '#') { flags |= PMF_HAS_PASTE; i++; }
            else flags |= PMF_HAS_HASH;
        }
    }

    if (tm.num_macros >= tm.max_macros) { tm.err_code = 11; return; }

    // Supersede any existing active macro with same name
    pp_undef_macro(tm, line + ns, nl, nh, epoch);

    uint32_t mid = tm.num_macros++;
    uint32_t noff = pp_store_text(tm, line + ns, nl);
    uint32_t boff = (bl > 0u) ? pp_store_text(tm, line + p, bl) : 0u;
    uint32_t bkt = (uint32_t)(nh & PP_HASH_MASK);

    PpMacroDef md;
    md.name_hash   = nh;
    md.name_off    = noff;
    md.name_len    = nl;
    md.body_off    = boff;
    md.body_len    = bl;
    md.param_off   = param_off;
    md.num_params  = num_params;
    md.flags       = flags;
    md._pad        = 0u;
    md.def_epoch   = epoch;
    md.undef_epoch = UINT32_MAX;
    md.next        = tm.hash_head[bkt];
    md._pad2       = 0u;
    tm.macros[mid] = md;
    tm.hash_head[bkt] = (uint16_t)mid;
    pp_bloom_set(tm.bloom, nh);
}

// Read one logical line (splicing \\\n and \\\r\n, stripping // and /* */ comments)
// Returns true if a line was read; advances `pos` and `line`.
inline bool pp_read_logical_line(
    device const char* src, uint32_t src_len,
    thread uint32_t& pos, thread uint32_t& line_no, thread uint8_t& in_bcom,
    device char* out, uint32_t out_cap,
    thread uint32_t& out_len, thread uint32_t& out_start_line,
    thread bool& out_is_dir, thread uint32_t& out_dir_hash_pos,
    thread int& out_paren_delta)
{
    if (pos >= src_len) return false;
    out_start_line = line_no;
    out_is_dir = false;
    out_dir_hash_pos = 0u;
    out_paren_delta = 0;

    uint32_t o = 0u;
    bool only_ws = true;
    bool in_str = false;
    uchar str_q = 0u;

    while (pos < src_len) {
        uchar c = (uchar)src[pos];
        if (c == '\0') { pos++; break; }

        if (in_bcom) {
            if (c == '*' && pos + 1u < src_len && src[pos + 1u] == '/') {
                in_bcom = 0u;
                pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
            if (c == '\n') {
                line_no++;
                pos++;
                // Continue logical line inside block comment only if inside directive or emit newline
                if (o < out_cap) out[o++] = '\n';
                break;
            }
            pos++;
            continue;
        }

        // Backslash-newline splicing
        if (c == '\\') {
            if (pos + 1u < src_len && src[pos + 1u] == '\n') {
                pos += 2u;
                line_no++;
                continue;
            }
            if (pos + 2u < src_len && src[pos + 1u] == '\r' && src[pos + 2u] == '\n') {
                pos += 3u;
                line_no++;
                continue;
            }
        }

        if (in_str) {
            if (o < out_cap) out[o++] = (char)c;
            pos++;
            if (c == '\\' && pos < src_len) {
                uchar e = (uchar)src[pos++];
                if (o < out_cap) out[o++] = (char)e;
                if (e == '\n') { line_no++; break; }
            } else if (c == str_q) {
                in_str = false;
            } else if (c == '\n') {
                in_str = false;
                line_no++;
                break;
            }
            continue;
        }

        if (c == '\n') {
            pos++;
            line_no++;
            break;
        }
        if (c == '\r') { pos++; continue; }

        // Comments
        if (c == '/' && pos + 1u < src_len) {
            if (src[pos + 1u] == '/') {
                pos += 2u;
                while (pos < src_len && src[pos] != '\n' && src[pos] != '\0') pos++;
                continue;
            }
            if (src[pos + 1u] == '*') {
                in_bcom = 1u;
                pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
        }

        if (c == '"' || c == '\'') {
            only_ws = false;
            in_str = true;
            str_q = c;
            if (o < out_cap) out[o++] = (char)c;
            pos++;
            continue;
        }

        if (only_ws && !pp_is_hws(c)) {
            only_ws = false;
            if (c == '#') {
                out_is_dir = true;
                out_dir_hash_pos = o;
            }
        }
        if (c == '(') out_paren_delta++;
        else if (c == ')') out_paren_delta--;

        if (o < out_cap) out[o++] = (char)c;
        pos++;
    }
    out_len = o;
    return true;
}

inline void pp_flush_gap_chunk(
    device PpTuMem& tm, uint32_t tu_id,
    thread uint32_t& cur_gap_start, thread uint32_t& cur_gap_line,
    uint32_t cur_file_id)
{
    uint32_t len = tm.gap_pos - cur_gap_start;
    if (len == 0u) return;
    if (tm.num_chunks < tm.max_chunks) {
        PpChunk ch;
        ch.tu_id     = tu_id;
        ch.gap_off   = cur_gap_start;
        ch.gap_len   = len;
        ch.epoch     = tm.epoch;
        ch.base_line = cur_gap_line;
        ch.file_id   = cur_file_id;
        ch.out_off   = 0u;
        ch.out_len   = 0u;
        ch.flags     = 0u;
        tm.chunks[tm.num_chunks++] = ch;
    } else {
        tm.err_code = 12;
    }
    cur_gap_start = tm.gap_pos;
}

// ============================================================
// Pass 0 Helpers & Kernels (Parallel VFS DFA + Directive Index + O(1) Skip Links)
// ============================================================
inline uint32_t pp_clean_slice(
    device const char* src, uint32_t src_len,
    device char* out, uint32_t out_cap)
{
    uint32_t o = 0u, pos = 0u;
    bool in_bcom = false, in_str = false;
    uchar str_q = 0u;
    while (pos < src_len) {
        uchar c = (uchar)src[pos];
        if (c == '\0') break;
        if (in_bcom) {
            if (c == '*' && pos + 1u < src_len && src[pos + 1u] == '/') {
                in_bcom = false;
                pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
            pos++;
            continue;
        }
        if (c == '\\') {
            if (pos + 1u < src_len && src[pos + 1u] == '\n') { pos += 2u; continue; }
            if (pos + 2u < src_len && src[pos + 1u] == '\r' && src[pos + 2u] == '\n') { pos += 3u; continue; }
        }
        if (in_str) {
            if (o < out_cap) out[o++] = (char)c;
            pos++;
            if (c == '\\' && pos < src_len) {
                uchar e = (uchar)src[pos++];
                if (o < out_cap) out[o++] = (char)e;
                if (e == '\n') in_str = false;
            } else if (c == str_q || c == '\n') {
                in_str = false;
            }
            continue;
        }
        if (c == '\n') break;
        if (c == '\r') { pos++; continue; }
        if (c == '/' && pos + 1u < src_len) {
            if (src[pos + 1u] == '/') break;
            if (src[pos + 1u] == '*') {
                in_bcom = true;
                pos += 2u;
                continue;
            }
        }
        if (c == '"' || c == '\'') {
            in_str = true;
            str_q = c;
        }
        if (o < out_cap) out[o++] = (char)c;
        pos++;
    }
    return o;
}

inline uint32_t pp_clean_gap_preserve_nl(
    device const char* src, uint32_t src_len,
    device char* out, uint32_t out_cap)
{
    uint32_t o = 0u, pos = 0u;
    bool in_bcom = false, in_str = false;
    uchar str_q = 0u;
    while (pos < src_len) {
        uchar c = (uchar)src[pos];
        if (c == '\0') break;
        if (in_bcom) {
            if (c == '*' && pos + 1u < src_len && src[pos + 1u] == '/') {
                in_bcom = false;
                pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
            if (c == '\n' && o < out_cap) out[o++] = '\n';
            pos++;
            continue;
        }
        if (c == '\\') {
            if (pos + 1u < src_len && src[pos + 1u] == '\n') { pos += 2u; continue; }
            if (pos + 2u < src_len && src[pos + 1u] == '\r' && src[pos + 2u] == '\n') { pos += 3u; continue; }
        }
        if (in_str) {
            if (o < out_cap) out[o++] = (char)c;
            pos++;
            if (c == '\\' && pos < src_len) {
                uchar e = (uchar)src[pos++];
                if (o < out_cap) out[o++] = (char)e;
                if (e == '\n') in_str = false;
            } else if (c == str_q || c == '\n') {
                in_str = false;
            }
            continue;
        }
        if (c == '\r') { pos++; continue; }
        if (c == '/' && pos + 1u < src_len) {
            if (src[pos + 1u] == '/') {
                pos += 2u;
                while (pos < src_len && src[pos] != '\n' && src[pos] != '\0') pos++;
                continue;
            }
            if (src[pos + 1u] == '*') {
                in_bcom = true;
                pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
        }
        if (c == '"' || c == '\'') {
            in_str = true;
            str_q = c;
        }
        if (o < out_cap) out[o++] = (char)c;
        pos++;
    }
    return o;
}

inline bool vfs_is_dir_hash(device const char* data, uint32_t i, thread uint32_t& out_ls) {
    uint32_t ls = i;
    while (ls > 0u) {
        char prev = data[ls - 1u];
        if (prev == '\n' || prev == '\0') break;
        if (prev == ' ' || prev == '\t' || prev == '\v' || prev == '\f') {
            ls--;
            continue;
        }
        // Allow inline block comment before '#' on the same line
        if (prev == '/' && ls >= 2u && data[ls - 2u] == '*') {
            uint32_t q = ls - 2u;
            bool found = false;
            while (q >= 2u) {
                if (data[q - 1u] == '\n' || data[q - 1u] == '\0') break;
                if (data[q - 2u] == '/' && data[q - 1u] == '*') {
                    ls = q - 2u;
                    found = true;
                    break;
                }
                q--;
            }
            if (found) continue;
        }
        return false;
    }
    if (ls >= 2u && data[ls - 1u] == '\n' && data[ls - 2u] == '\\') return false;
    if (ls >= 3u && data[ls - 1u] == '\n' && data[ls - 2u] == '\r' && data[ls - 3u] == '\\') return false;
    out_ls = ls;
    return true;
}

inline uint8_t vfs_decode_dir_kind(device const char* data, uint32_t hash_pos, uint32_t end_pos) {
    uint32_t p = hash_pos + 1u;
    auto skip_ws = [&]() {
        while (p < end_pos) {
            uchar c = (uchar)data[p];
            if (c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r') { p++; continue; }
            if (c == '\\' && p + 1u < end_pos && data[p + 1u] == '\n') { p += 2u; continue; }
            if (c == '\\' && p + 2u < end_pos && data[p + 1u] == '\r' && data[p + 2u] == '\n') { p += 3u; continue; }
            if (c == '/' && p + 1u < end_pos && data[p + 1u] == '*') {
                p += 2u;
                while (p + 1u < end_pos && !(data[p] == '*' && data[p + 1u] == '/')) p++;
                if (p + 1u < end_pos) p += 2u;
                continue;
            }
            break;
        }
    };
    skip_ws();
    char name[16];
    uint32_t nl = 0u;
    while (p < end_pos) {
        uchar c = (uchar)data[p];
        if (c == '\\' && p + 1u < end_pos && data[p + 1u] == '\n') { p += 2u; continue; }
        if (c == '\\' && p + 2u < end_pos && data[p + 1u] == '\r' && data[p + 2u] == '\n') { p += 3u; continue; }
        if (!is_ident_cont_ch(c)) break;
        if (nl < 15u) name[nl++] = (char)c;
        else nl = 16u;
        p++;
    }
    if (nl == 2u && name[0] == 'i' && name[1] == 'f') return VDIR_IF;
    if (nl == 4u) {
        if (name[0] == 'e' && name[1] == 'l' && name[2] == 'i' && name[3] == 'f') return VDIR_ELIF;
        if (name[0] == 'e' && name[1] == 'l' && name[2] == 's' && name[3] == 'e') return VDIR_ELSE;
        return VDIR_OTHER;
    }
    if (nl == 5u) {
        if (name[0] == 'i' && name[1] == 'f' && name[2] == 'd' && name[3] == 'e' && name[4] == 'f') return VDIR_IFDEF;
        if (name[0] == 'e' && name[1] == 'n' && name[2] == 'd' && name[3] == 'i' && name[4] == 'f') return VDIR_ENDIF;
        if (name[0] == 'u' && name[1] == 'n' && name[2] == 'd' && name[3] == 'e' && name[4] == 'f') return VDIR_UNDEF;
        return VDIR_OTHER;
    }
    if (nl == 6u) {
        if (name[0] == 'd' && name[1] == 'e' && name[2] == 'f' && name[3] == 'i' && name[4] == 'n' && name[5] == 'e') return VDIR_DEFINE;
        if (name[0] == 'i' && name[1] == 'f' && name[2] == 'n' && name[3] == 'd' && name[4] == 'e' && name[5] == 'f') return VDIR_IFNDEF;
        if (name[0] == 'p' && name[1] == 'r' && name[2] == 'a' && name[3] == 'g' && name[4] == 'm' && name[5] == 'a') {
            skip_ws();
            char arg[8];
            uint32_t al = 0u;
            while (p < end_pos) {
                uchar c = (uchar)data[p];
                if (c == '\\' && p + 1u < end_pos && data[p + 1u] == '\n') { p += 2u; continue; }
                if (!is_ident_cont_ch(c)) break;
                if (al < 7u) arg[al++] = (char)c;
                else al = 8u;
                p++;
            }
            if (al == 4u && arg[0] == 'o' && arg[1] == 'n' && arg[2] == 'c' && arg[3] == 'e') return VDIR_PRAGMA_ONCE;
            if (al == 4u && arg[0] == 'p' && arg[1] == 'a' && arg[2] == 'c' && arg[3] == 'k') return VDIR_PRAGMA_PACK;
        }
        return VDIR_OTHER;
    }
    if (nl == 7u && name[0] == 'i' && name[1] == 'n' && name[2] == 'c' && name[3] == 'l' &&
        name[4] == 'u' && name[5] == 'd' && name[6] == 'e') return VDIR_INCLUDE;
    if (nl == 12u && name[0] == 'i' && name[1] == 'n' && name[2] == 'c' && name[3] == 'l' &&
        name[4] == 'u' && name[5] == 'd' && name[6] == 'e' && name[7] == '_' &&
        name[8] == 'n' && name[9] == 'e' && name[10] == 'x' && name[11] == 't') return VDIR_INCLUDE_NEXT;
    return VDIR_OTHER;
}

struct VfsDfaReduceArgs {
    device const char* data;
    device uint64_t*   chunk_trans;
    device uint32_t*   chunk_nl;
    uint32_t           n;
    uint32_t           num_chunks;
};

kernel void k_vfs_dfa_reduce(
    constant VfsDfaReduceArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_buf[4096]; // 16 KB = 64 * 256B
    uint32_t block_byte0 = (bid * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < a.n) ? (a.n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    device const uint32_t* src32 = (device const uint32_t*)(a.data + block_byte0);
    for (uint32_t w = tid; w < full_words; w += 64u) s_buf[w] = src32[w];
    if (tid == 0u && (rem & 3u)) {
        uint32_t tail = 0u;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0u; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(uchar)a.data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t cid = bid * 64u + tid;
    if (cid >= a.num_chunks) return;
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= a.n) ? VFS_DFA_CHUNK : (a.n - s);
    threadgroup const uchar* chunk = (threadgroup const uchar*)s_buf + tid * VFS_DFA_CHUNK;
    uint64_t acc = DFA_IDENTITY;
    uint32_t nl = 0u;
    bool prev_def = false;
    for (uint32_t i = 0u; i < len; i++) {
        uchar c = chunk[i];
        if (c > '\\' || (c != '/' && c != '*' && c != '"' && c != '\'' && c != '\\' && c != '\n' && c != '\0')) {
            if (!prev_def) {
                acc = dfa_compose(acc, dfa_char_trans(c));
                prev_def = true;
            }
        } else {
            acc = dfa_compose(acc, dfa_char_trans(c));
            prev_def = false;
            if (c == '\n') nl++;
        }
    }
    a.chunk_trans[cid] = acc;
    a.chunk_nl[cid] = nl;
}

struct VfsDirCountArgs {
    device const char*     data;
    device const uint64_t* chunk_dfa_pre;
    device uint32_t*       chunk_dcnt;
    device uint8_t*        chunk_st_out;
    uint32_t               n;
    uint32_t               num_chunks;
};

kernel void k_vfs_dir_count(
    constant VfsDirCountArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_buf[4096];
    uint32_t block_byte0 = (bid * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < a.n) ? (a.n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    device const uint32_t* src32 = (device const uint32_t*)(a.data + block_byte0);
    for (uint32_t w = tid; w < full_words; w += 64u) s_buf[w] = src32[w];
    if (tid == 0u && (rem & 3u)) {
        uint32_t tail = 0u;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0u; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(uchar)a.data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t cid = bid * 64u + tid;
    if (cid >= a.num_chunks) return;
    uint8_t st = dfa_apply(a.chunk_dfa_pre[cid], S_CODE);
    a.chunk_st_out[cid] = st;

    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= a.n) ? VFS_DFA_CHUNK : (a.n - s);
    // 8-byte SWAR quick-reject for '#' (0x23)
    if (len == VFS_DFA_CHUNK) {
        threadgroup const uint64_t* w64 = (threadgroup const uint64_t*)(s_buf + tid * 64u);
        uint64_t has_h = 0ull;
        for (uint32_t k = 0u; k < 32u; k++) {
            uint64_t x = w64[k] ^ 0x2323232323232323ull;
            has_h |= (x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull;
        }
        if (has_h == 0ull) {
            a.chunk_dcnt[cid] = 0u;
            return;
        }
    }
    threadgroup const uchar* chunk = (threadgroup const uchar*)s_buf + tid * VFS_DFA_CHUNK;
    uint32_t cnt = 0u;
    for (uint32_t off = 0u; off < len; off++) {
        uchar c = chunk[off];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = 0u;
            if (vfs_is_dir_hash(a.data, s + off, ls)) cnt++;
        }
        st = dfa_apply(dfa_char_trans(c), st);
    }
    a.chunk_dcnt[cid] = cnt;
}

struct VfsDirEmitArgs {
    device const char*     data;
    device const uint32_t* chunk_nl_pre;
    device const uint8_t*  chunk_st;
    device const uint32_t* chunk_dcnt;
    device const uint32_t* chunk_doff;
    device VfsDirEntry*    out_dirs;
    uint32_t               n;
    uint32_t               num_chunks;
};

kernel void k_vfs_dir_emit(
    constant VfsDirEmitArgs& a [[buffer(0)]],
    uint cid [[thread_position_in_grid]])
{
    if (cid >= a.num_chunks || a.chunk_dcnt[cid] == 0u) return;
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t e = s + VFS_DFA_CHUNK;
    if (e > a.n) e = a.n;
    uint8_t st = a.chunk_st[cid];
    uint32_t nl = a.chunk_nl_pre[cid];
    uint32_t out_base = a.chunk_doff[cid];
    uint32_t cnt = 0u;
    for (uint32_t i = s; i < e; i++) {
        uchar c = (uchar)a.data[i];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = 0u;
            if (vfs_is_dir_hash(a.data, i, ls)) {
                uint32_t end_p = i + 1u;
                uint32_t end_nl = nl;
                bool in_bcom = false, in_str = false, in_chr = false;
                while (end_p < a.n && a.data[end_p] != '\0') {
                    char ch = a.data[end_p];
                    if (in_bcom) {
                        if (ch == '\n') end_nl++;
                        if (ch == '*' && end_p + 1u < a.n && a.data[end_p + 1u] == '/') { in_bcom = false; end_p += 2u; continue; }
                        end_p++; continue;
                    }
                    if (ch == '\\' && end_p + 1u < a.n && a.data[end_p + 1u] == '\n') { end_nl++; end_p += 2u; continue; }
                    if (ch == '\\' && end_p + 2u < a.n && a.data[end_p + 1u] == '\r' && a.data[end_p + 2u] == '\n') { end_nl++; end_p += 3u; continue; }
                    if (ch == '\n') { end_nl++; end_p++; break; }
                    if (!in_str && !in_chr) {
                        if (ch == '/' && end_p + 1u < a.n && a.data[end_p + 1u] == '*') { in_bcom = true; end_p += 2u; continue; }
                        if (ch == '/' && end_p + 1u < a.n && a.data[end_p + 1u] == '/') {
                            end_p += 2u;
                            while (end_p < a.n && a.data[end_p] != '\n' && a.data[end_p] != '\0') {
                                if (a.data[end_p] == '\\' && end_p + 1u < a.n && a.data[end_p + 1u] == '\n') { end_nl++; end_p += 2u; }
                                else end_p++;
                            }
                            if (end_p < a.n && a.data[end_p] == '\n') { end_nl++; end_p++; }
                            break;
                        }
                        if (ch == '"') in_str = true;
                        else if (ch == '\'') in_chr = true;
                    } else if (in_str) {
                        if (ch == '\\' && end_p + 1u < a.n) { end_p += 2u; continue; }
                        if (ch == '"') in_str = false;
                    } else if (in_chr) {
                        if (ch == '\\' && end_p + 1u < a.n) { end_p += 2u; continue; }
                        if (ch == '\'') in_chr = false;
                    }
                    end_p++;
                }
                VfsDirEntry d;
                d.global_start  = ls;
                d.global_hash   = i;
                d.global_end    = end_p;
                d.global_nl     = nl;
                d.end_global_nl = end_nl;
                d.skip_next     = UINT32_MAX;
                d.skip_endif    = UINT32_MAX;
                d.kind          = vfs_decode_dir_kind(a.data, i, end_p);
                d.gap_flags     = 0u;
                d.paren_delta   = 0;
                a.out_dirs[out_base + cnt] = d;
                cnt++;
            }
        }
        st = dfa_apply(dfa_char_trans(c), st);
        if (c == '\n') nl++;
    }
}

struct VfsBuildFileIndexArgs {
    device const char*          data;
    device const VfsFileEntry*  files;
    device const uint32_t*      chunk_nl_pre;
    device const VfsDirEntry*   raw_dirs;
    device uint32_t*            file_raw_lo;
    device uint32_t*            file_dir_cnt;
    device uint32_t*            file_base_nl;
    uint32_t                    num_files;
    uint32_t                    total_raw_dirs;
};

kernel void k_vfs_build_file_index(
    constant VfsBuildFileIndexArgs& a [[buffer(0)]],
    uint f [[thread_position_in_grid]])
{
    if (f >= a.num_files) return;
    VfsFileEntry fe = a.files[f];
    uint32_t fs = fe.data_off;
    uint32_t fend = fe.data_off + fe.data_len;

    // Lower bound for global_hash >= fs
    uint32_t lo = 0u, hi = a.total_raw_dirs;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (a.raw_dirs[mid].global_hash < fs) lo = mid + 1u;
        else hi = mid;
    }
    uint32_t rlo = lo;
    // Lower bound for global_hash >= fend
    hi = a.total_raw_dirs;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (a.raw_dirs[mid].global_hash < fend) lo = mid + 1u;
        else hi = mid;
    }
    uint32_t rhi = lo;

    uint32_t cid = fs / VFS_DFA_CHUNK;
    uint32_t base_nl = a.chunk_nl_pre[cid];
    for (uint32_t p = cid * VFS_DFA_CHUNK; p < fs; p++) {
        if (a.data[p] == '\n') base_nl++;
    }
    a.file_raw_lo[f]  = rlo;
    a.file_dir_cnt[f] = (rhi - rlo) + 1u; // +1 for synthetic trailing VDIR_EOF
    a.file_base_nl[f] = base_nl;
}

struct VfsFinalizeFileDirsArgs {
    device const VfsFileEntry* files;
    device const VfsDirEntry*  raw_dirs;
    device const uint32_t*     file_raw_lo;
    device const uint32_t*     file_dir_cnt;
    device const uint32_t*     file_dir_off;
    device const uint32_t*     file_base_nl;
    device VfsDirEntry*        dirs;
    device uint32_t*           dir_gap_start;
    device VfsFileIndex*       file_index;
    uint32_t                   num_files;
    uint32_t                   _pad;
};

kernel void k_vfs_finalize_file_dirs(
    constant VfsFinalizeFileDirsArgs& a [[buffer(0)]],
    uint f [[thread_position_in_grid]])
{
    if (f >= a.num_files) return;
    VfsFileEntry fe = a.files[f];
    uint32_t f_start = fe.data_off;
    uint32_t f_end   = fe.data_off + fe.data_len;
    uint32_t rlo     = a.file_raw_lo[f];
    uint32_t dcnt    = a.file_dir_cnt[f];
    uint32_t raw_cnt = (dcnt > 0u) ? (dcnt - 1u) : 0u;
    uint32_t dbase   = a.file_dir_off[f];
    uint32_t base_nl = a.file_base_nl[f];

    uint32_t prev_end = f_start;
    for (uint32_t k = 0u; k < raw_cnt; k++) {
        VfsDirEntry d = a.raw_dirs[rlo + k];
        if (d.global_start < f_start) d.global_start = f_start;
        if (d.global_end > f_end) d.global_end = f_end;
        d.skip_next  = UINT32_MAX;
        d.skip_endif = UINT32_MAX;
        a.dirs[dbase + k] = d;
        a.dir_gap_start[dbase + k] = prev_end;
        prev_end = d.global_end;
    }

    // Synthetic trailing VDIR_EOF entry
    VfsDirEntry eof_d;
    eof_d.global_start  = f_end;
    eof_d.global_hash   = f_end;
    eof_d.global_end    = f_end;
    eof_d.global_nl     = base_nl;
    eof_d.end_global_nl = base_nl;
    eof_d.skip_next     = UINT32_MAX;
    eof_d.skip_endif    = UINT32_MAX;
    eof_d.kind          = VDIR_EOF;
    eof_d.gap_flags     = 0u;
    eof_d.paren_delta   = 0;
    a.dirs[dbase + raw_cnt] = eof_d;
    a.dir_gap_start[dbase + raw_cnt] = prev_end;

    // Build O(1) #if/#elif/#else/#endif skip-jump links (iterative stack, zero recursion!)
    uint32_t open_stk[PP_MAX_IF_DEPTH];
    uint32_t chain_stk[PP_MAX_IF_DEPTH];
    uint32_t sp = 0u;
    bool overflow = false;
    for (uint32_t k = 0u; k < raw_cnt; k++) {
        uint8_t kd = a.dirs[dbase + k].kind;
        if (kd == VDIR_IF || kd == VDIR_IFDEF || kd == VDIR_IFNDEF) {
            if (sp < PP_MAX_IF_DEPTH) {
                open_stk[sp]  = k;
                chain_stk[sp] = k;
                sp++;
            } else {
                overflow = true;
            }
        } else if (kd == VDIR_ELIF || kd == VDIR_ELSE) {
            if (sp > 0u && !overflow) {
                uint32_t prev_k = chain_stk[sp - 1u];
                a.dirs[dbase + prev_k].skip_next = k;
                chain_stk[sp - 1u] = k;
            }
        } else if (kd == VDIR_ENDIF) {
            if (sp > 0u && !overflow) {
                sp--;
                uint32_t last_k = chain_stk[sp];
                a.dirs[dbase + last_k].skip_next = k;
                // Walk forward along skip_next chain from open_stk[sp] to k to fill skip_endif
                uint32_t cur_k = open_stk[sp];
                uint32_t guard = 0u;
                while (cur_k != UINT32_MAX && cur_k != k && guard < raw_cnt + 2u) {
                    a.dirs[dbase + cur_k].skip_endif = k;
                    cur_k = a.dirs[dbase + cur_k].skip_next;
                    guard++;
                }
            } else if (overflow && sp > 0u) {
                overflow = false;
            }
        }
    }

    a.file_index[f] = VfsFileIndex{dbase, raw_cnt + 1u, base_nl, 0u};
}

struct VfsClassifyGapsArgs {
    device const char*     data;
    device const uint32_t* dir_gap_start;
    device VfsDirEntry*    dirs;
    uint32_t               total_dirs;
    uint32_t               _pad;
};

kernel void k_vfs_classify_gaps(
    constant VfsClassifyGapsArgs& a [[buffer(0)]],
    uint g [[thread_position_in_grid]])
{
    if (g >= a.total_dirs) return;
    uint32_t gs = a.dir_gap_start[g];
    uint32_t ge = a.dirs[g].global_start;
    if (ge <= gs) {
        a.dirs[g].gap_flags = GAP_WS_ONLY | GAP_CLEAN;
        a.dirs[g].paren_delta = 0;
        return;
    }

    bool has_nonws = false;
    bool has_special = false;
    bool in_bcom = false, in_lcom = false, in_str = false;
    uchar str_q = 0u;
    int32_t pdepth = 0;
    int32_t min_p = 0;

    for (uint32_t i = gs; i < ge; i++) {
        uchar c = (uchar)a.data[i];
        if (c == '\0') { has_special = true; break; }
        if (in_bcom) {
            if (c == '*' && i + 1u < ge && a.data[i + 1u] == '/') { in_bcom = false; i++; }
            continue;
        }
        if (in_lcom) {
            if (c == '\n') in_lcom = false;
            continue;
        }
        if (in_str) {
            if (c == '\\') { has_special = true; if (i + 1u < ge) i++; continue; }
            if (c == '\r') { has_special = true; continue; }
            if (c == str_q || c == '\n') in_str = false;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f') continue;
        if (c == '\r') { has_special = true; continue; }
        if (c == '/') {
            has_special = true;
            if (i + 1u < ge) {
                if (a.data[i + 1u] == '/') { in_lcom = true; i++; continue; }
                if (a.data[i + 1u] == '*') { in_bcom = true; i++; continue; }
            }
            has_nonws = true;
            continue;
        }
        if (c == '\\') { has_special = true; has_nonws = true; continue; }
        has_nonws = true;
        if (c == '"' || c == '\'') { in_str = true; str_q = c; continue; }
        if (c == '(') pdepth++;
        else if (c == ')') {
            pdepth--;
            if (pdepth < min_p) min_p = pdepth;
        }
    }

    uint8_t fl = 0u;
    if (!has_nonws) fl |= GAP_WS_ONLY;
    if (!has_special) fl |= GAP_CLEAN;
    if (pdepth != 0 || min_p < 0 || in_bcom || in_str || pdepth > 30000 || pdepth < -30000) {
        fl |= GAP_UNBAL_PAREN;
    }
    a.dirs[g].gap_flags = fl;
    a.dirs[g].paren_delta = (pdepth > 30000) ? int16_t(30000) : (pdepth < -30000) ? int16_t(-30000) : int16_t(pdepth);
}

// ============================================================
// Pass 1: Zero-Scan O(1) Directive-Jumping Skeleton
// ============================================================
inline void pp_emit_vfs_gap_chunk(
    device PpTuMem& tm, uint32_t tu_id,
    uint32_t gap_off, uint32_t gap_len,
    uint32_t base_line, uint32_t file_id, uint8_t gap_flags)
{
    if (gap_len == 0u) return;
    if (tm.num_chunks < tm.max_chunks) {
        PpChunk ch;
        ch.tu_id     = tu_id;
        ch.gap_off   = gap_off;
        ch.gap_len   = gap_len;
        ch.epoch     = tm.epoch;
        ch.base_line = base_line;
        ch.file_id   = file_id;
        ch.out_off   = 0u;
        ch.out_len   = 0u;
        ch.flags     = CHK_IN_VFS | ((gap_flags & GAP_CLEAN) ? CHK_CLEAN : 0u);
        tm.chunks[tm.num_chunks++] = ch;
    } else {
        tm.err_code = 12;
    }
}

inline void pp_process_file_stream(
    device PpTuMem& tm,
    thread const GpuVfs& vfs,
    device const VfsDirEntry* d_dirs,
    device const VfsFileIndex* d_file_index,
    uint32_t tu_id,
    int32_t init_file_id,
    device PpWorkerScratch& ws)
{
    if (init_file_id < 0 || (uint32_t)init_file_id >= vfs.num_files) return;
    VfsFileIndex f0 = d_file_index[init_file_id];
    VfsFileEntry fe0 = vfs.d_files[init_file_id];

    int inc_sp = 1;
    tm.inc_stk[0] = PpIncFrame{
        init_file_id,
        f0.dir_start,
        f0.dir_start + f0.dir_count,
        fe0.data_off,
        f0.base_nl,
        f0.base_nl,
        0u,
        0u
    };

    int if_sp = 0;
    uint32_t cur_gap_start = tm.gap_pos;
    uint32_t cur_gap_line = 1u;
    uint32_t cur_gap_fid = (uint32_t)init_file_id;
    int paren_depth = 0;

    while (inc_sp > 0 && tm.err_code == 0) {
        device PpIncFrame& ifr = tm.inc_stk[inc_sp - 1];
        if (ifr.dir_idx >= ifr.dir_end) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if_sp = (int)ifr.if_sp_base;
            inc_sp--;
            if (inc_sp > 0) {
                cur_gap_fid = (uint32_t)tm.inc_stk[inc_sp - 1].file_id;
                cur_gap_line = 1u + (tm.inc_stk[inc_sp - 1].prev_nl - tm.inc_stk[inc_sp - 1].base_nl);
            }
            continue;
        }

        VfsDirEntry d = d_dirs[ifr.dir_idx];
        uint32_t f_dir_start = d_file_index[ifr.file_id].dir_start;
        bool active = (if_sp == 0) || (tm.if_stk[if_sp - 1].cur_active != 0u);

        // Emit/accumulate gap [ifr.prev_end, d.global_start)
        if (active && d.global_start > ifr.prev_end && !(d.gap_flags & GAP_WS_ONLY)) {
            uint32_t g_off  = ifr.prev_end;
            uint32_t g_len  = d.global_start - ifr.prev_end;
            uint32_t g_line = 1u + (ifr.prev_nl - ifr.base_nl);
            uint32_t g_fid  = (uint32_t)ifr.file_id;
            if (paren_depth == 0 && tm.gap_pos == cur_gap_start && !(d.gap_flags & GAP_UNBAL_PAREN)) {
                // Zero-scan, zero-copy O(1) VFS chunk emission!
                pp_emit_vfs_gap_chunk(tm, tu_id, g_off, g_len, g_line, g_fid, d.gap_flags);
            } else {
                // Rare unbalanced-paren path: clean into tm.gap_buf
                if (tm.gap_pos == cur_gap_start) {
                    cur_gap_line = g_line;
                    cur_gap_fid  = g_fid;
                }
                if (tm.gap_pos + g_len + 2u > tm.gap_cap) {
                    tm.err_code = 13;
                    break;
                }
                uint32_t cl = (d.gap_flags & GAP_CLEAN) ? g_len
                    : pp_clean_gap_preserve_nl(vfs.d_data + g_off, g_len, tm.gap_buf + tm.gap_pos, tm.gap_cap - tm.gap_pos);
                if (d.gap_flags & GAP_CLEAN) {
                    for (uint32_t k = 0u; k < g_len; k++) tm.gap_buf[tm.gap_pos + k] = vfs.d_data[g_off + k];
                }
                tm.gap_pos += cl;
                if (tm.gap_pos < tm.gap_cap) tm.gap_buf[tm.gap_pos++] = '\n';
                paren_depth += (int)d.paren_delta;
                if (paren_depth < 0) paren_depth = 0;
                if (paren_depth == 0 && (tm.gap_pos - cur_gap_start) >= PP_CHUNK_TARGET) {
                    pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
                }
            }
        }

        uint32_t l_line = 1u + (d.global_nl - ifr.base_nl);
        ifr.prev_end = d.global_end;
        ifr.prev_nl  = d.end_global_nl;
        ifr.dir_idx++;

        if (d.kind == VDIR_EOF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if_sp = (int)ifr.if_sp_base;
            inc_sp--;
            if (inc_sp > 0) {
                cur_gap_fid = (uint32_t)tm.inc_stk[inc_sp - 1].file_id;
                cur_gap_line = 1u + (tm.inc_stk[inc_sp - 1].prev_nl - tm.inc_stk[inc_sp - 1].base_nl);
            }
            continue;
        }

        // O(1) skip for inactive conditional directives
        if (!active) {
            if (d.kind == VDIR_IF || d.kind == VDIR_IFDEF || d.kind == VDIR_IFNDEF) {
                if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
                tm.if_stk[if_sp++] = PpIfFrame{0u, 0u, 0u, 0u};
                if (d.skip_endif != UINT32_MAX) {
                    uint32_t tgt = f_dir_start + d.skip_endif;
                    ifr.dir_idx  = tgt;
                    ifr.prev_end = d_dirs[tgt].global_start;
                    ifr.prev_nl  = d_dirs[tgt].global_nl;
                }
            } else if (d.kind == VDIR_ELIF) {
                if (if_sp > (int)ifr.if_sp_base) {
                    device PpIfFrame& fr = tm.if_stk[if_sp - 1];
                    if (fr.parent_active && !fr.taken && !fr.saw_else) {
                        uint32_t l_len = pp_clean_slice(vfs.d_data + d.global_hash, d.global_end - d.global_hash, tm.line_buf, tm.line_cap);
                        uint32_t p = 1u;
                        while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;
                        while (p < l_len && is_ident_cont_ch((uchar)tm.line_buf[p])) p++;
                        while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;
                        uint32_t el = pp_expand_iterative(
                            tm, vfs, tm.line_buf + p, l_len - p, tm.epoch, l_line,
                            (uint32_t)ifr.file_id, true, ws, tm.tmp_buf, tm.tmp_cap);
                        bool cond = (pp_eval_if_expr(tm, vfs, ifr.file_id, tm.tmp_buf, el) != 0);
                        fr.cur_active = cond ? 1u : 0u;
                        if (cond) fr.taken = 1u;
                        else if (d.skip_next != UINT32_MAX) {
                            uint32_t tgt = f_dir_start + d.skip_next;
                            ifr.dir_idx  = tgt;
                            ifr.prev_end = d_dirs[tgt].global_start;
                            ifr.prev_nl  = d_dirs[tgt].global_nl;
                        }
                    } else if (d.skip_endif != UINT32_MAX) {
                        uint32_t tgt = f_dir_start + d.skip_endif;
                        ifr.dir_idx  = tgt;
                        ifr.prev_end = d_dirs[tgt].global_start;
                        ifr.prev_nl  = d_dirs[tgt].global_nl;
                    }
                }
            } else if (d.kind == VDIR_ELSE) {
                if (if_sp > (int)ifr.if_sp_base) {
                    device PpIfFrame& fr = tm.if_stk[if_sp - 1];
                    bool act = (fr.parent_active && !fr.taken && !fr.saw_else);
                    fr.cur_active = act ? 1u : 0u;
                    fr.taken = 1u;
                    fr.saw_else = 1u;
                    if (!act && d.skip_endif != UINT32_MAX) {
                        uint32_t tgt = f_dir_start + d.skip_endif;
                        ifr.dir_idx  = tgt;
                        ifr.prev_end = d_dirs[tgt].global_start;
                        ifr.prev_nl  = d_dirs[tgt].global_nl;
                    }
                }
            } else if (d.kind == VDIR_ENDIF) {
                if (if_sp > (int)ifr.if_sp_base) if_sp--;
            }
            continue;
        }

        // Fast skip for non-semantic directives (#line, #warning, #error, null '#')
        if (d.kind == VDIR_OTHER) continue;

        // Active #elif / #else / #endif when taken: O(1) jump straight to matching #endif!
        if (d.kind == VDIR_ELIF || d.kind == VDIR_ELSE) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp > (int)ifr.if_sp_base) {
                device PpIfFrame& fr = tm.if_stk[if_sp - 1];
                fr.cur_active = 0u;
                if (d.kind == VDIR_ELSE) { fr.taken = 1u; fr.saw_else = 1u; }
                if (d.skip_endif != UINT32_MAX) {
                    uint32_t tgt = f_dir_start + d.skip_endif;
                    ifr.dir_idx  = tgt;
                    ifr.prev_end = d_dirs[tgt].global_start;
                    ifr.prev_nl  = d_dirs[tgt].global_nl;
                }
            }
            continue;
        }
        if (d.kind == VDIR_ENDIF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp > (int)ifr.if_sp_base) if_sp--;
            continue;
        }

        // Clean ONLY the active directive line [d.global_hash, d.global_end)
        uint32_t l_len = pp_clean_slice(vfs.d_data + d.global_hash, d.global_end - d.global_hash, tm.line_buf, tm.line_cap);
        uint32_t p = 1u;
        while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;
        while (p < l_len && is_ident_cont_ch((uchar)tm.line_buf[p])) p++;
        while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;

        if (d.kind == VDIR_IFDEF || d.kind == VDIR_IFNDEF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
            bool defined = false;
            if (p < l_len && is_ident_start_ch((uchar)tm.line_buf[p])) {
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ull;
                while (p < l_len && is_ident_cont_ch((uchar)tm.line_buf[p])) { mh ^= (uchar)tm.line_buf[p++]; mh *= 1099511628211ull; }
                defined = pp_find_macro(tm, tm.line_buf + ms, p - ms, mh ? mh : 1ull, tm.epoch) >= 0;
            }
            bool cond = (d.kind == VDIR_IFDEF) ? defined : !defined;
            tm.if_stk[if_sp++] = PpIfFrame{1u, uint8_t(cond ? 1 : 0), uint8_t(cond ? 1 : 0), 0u};
            if (!cond && d.skip_next != UINT32_MAX) {
                uint32_t tgt = f_dir_start + d.skip_next;
                ifr.dir_idx  = tgt;
                ifr.prev_end = d_dirs[tgt].global_start;
                ifr.prev_nl  = d_dirs[tgt].global_nl;
            }
            continue;
        }
        if (d.kind == VDIR_IF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
            uint32_t el = pp_expand_iterative(
                tm, vfs, tm.line_buf + p, l_len - p, tm.epoch, l_line,
                (uint32_t)ifr.file_id, true, ws, tm.tmp_buf, tm.tmp_cap);
            bool cond = (pp_eval_if_expr(tm, vfs, ifr.file_id, tm.tmp_buf, el) != 0);
            tm.if_stk[if_sp++] = PpIfFrame{1u, uint8_t(cond ? 1 : 0), uint8_t(cond ? 1 : 0), 0u};
            if (!cond && d.skip_next != UINT32_MAX) {
                uint32_t tgt = f_dir_start + d.skip_next;
                ifr.dir_idx  = tgt;
                ifr.prev_end = d_dirs[tgt].global_start;
                ifr.prev_nl  = d_dirs[tgt].global_nl;
            }
            continue;
        }
        if (d.kind == VDIR_DEFINE) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            tm.epoch++;
            pp_parse_define(tm, tm.line_buf + p, l_len - p, tm.epoch);
            continue;
        }
        if (d.kind == VDIR_UNDEF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (p < l_len && is_ident_start_ch((uchar)tm.line_buf[p])) {
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ull;
                while (p < l_len && is_ident_cont_ch((uchar)tm.line_buf[p])) { mh ^= (uchar)tm.line_buf[p++]; mh *= 1099511628211ull; }
                tm.epoch++;
                pp_undef_macro(tm, tm.line_buf + ms, p - ms, mh ? mh : 1ull, tm.epoch);
            }
            continue;
        }
        if (d.kind == VDIR_INCLUDE || d.kind == VDIR_INCLUDE_NEXT) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            bool is_next = (d.kind == VDIR_INCLUDE_NEXT);
            device const char* isrc = tm.line_buf + p;
            uint32_t ilen = l_len - p;
            if (ilen > 0u && isrc[0] != '"' && isrc[0] != '<') {
                ilen = pp_expand_iterative(
                    tm, vfs, isrc, ilen, tm.epoch, l_line,
                    (uint32_t)ifr.file_id, false, ws, tm.tmp_buf, tm.tmp_cap);
                isrc = tm.tmp_buf;
                uint32_t s0 = 0u;
                while (s0 < ilen && is_space_ch((uchar)isrc[s0])) s0++;
                isrc += s0; ilen -= s0;
            }
            if (ilen > 0u && (isrc[0] == '"' || isrc[0] == '<')) {
                bool is_q = (isrc[0] == '"');
                uchar endq = is_q ? '"' : '>';
                uint32_t rs = 1u, re = 1u;
                while (re < ilen && (uchar)isrc[re] != endq) re++;
                int32_t nfid = pp_vfs_resolve_include(vfs, ifr.file_id, isrc + rs, re - rs, is_q, is_next);
                if (nfid >= 0 && (uint32_t)nfid < vfs.num_files) {
                    uint32_t ow = (uint32_t)nfid >> 5;
                    uint32_t ob = 1u << ((uint32_t)nfid & 31u);
                    if (ow < tm.once_words && (tm.once_bits[ow] & ob)) continue;
                    VfsFileEntry nfe = vfs.d_files[nfid];
                    if (nfe.guard_hash != 0ull && nfe.guard_len > 0u) {
                        if (pp_find_macro(tm, vfs.d_paths + nfe.guard_off, nfe.guard_len, nfe.guard_hash, tm.epoch) >= 0) {
                            continue;
                        }
                    }
                    if (inc_sp < (int)PP_MAX_INC_DEPTH) {
                        VfsFileIndex nfi = d_file_index[nfid];
                        tm.inc_stk[inc_sp++] = PpIncFrame{
                            nfid,
                            nfi.dir_start,
                            nfi.dir_start + nfi.dir_count,
                            nfe.data_off,
                            nfi.base_nl,
                            nfi.base_nl,
                            (uint32_t)if_sp,
                            0u
                        };
                        cur_gap_fid = (uint32_t)nfid;
                        cur_gap_line = 1u;
                    }
                }
            }
            continue;
        }
        if (d.kind == VDIR_PRAGMA_ONCE) {
            if (ifr.file_id >= 0) {
                uint32_t ow = (uint32_t)ifr.file_id >> 5;
                if (ow < tm.once_words) tm.once_bits[ow] |= (1u << ((uint32_t)ifr.file_id & 31u));
            }
            continue;
        }
        if (d.kind == VDIR_PRAGMA_PACK) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (tm.gap_pos + l_len + 2u <= tm.gap_cap) {
                uint32_t gs = tm.gap_pos;
                tm.gap_buf[tm.gap_pos++] = '\n';
                for (uint32_t k = 0u; k < l_len; k++) tm.gap_buf[tm.gap_pos++] = tm.line_buf[k];
                tm.gap_buf[tm.gap_pos++] = '\n';
                if (tm.num_chunks < tm.max_chunks) {
                    PpChunk ch;
                    ch.tu_id     = tu_id;
                    ch.gap_off   = gs;
                    ch.gap_len   = tm.gap_pos - gs;
                    ch.epoch     = tm.epoch;
                    ch.base_line = l_line;
                    ch.file_id   = (uint32_t)ifr.file_id;
                    ch.out_off   = 0u;
                    ch.out_len   = 0u;
                    ch.flags     = CHK_VERBATIM;
                    tm.chunks[tm.num_chunks++] = ch;
                }
                cur_gap_start = tm.gap_pos;
            }
            continue;
        }
    }
}

// ============================================================
// Kernel 1: Pass 1 Skeleton (1 thread per TU, parallel across TUs)
// ============================================================
struct PpPass1Args {
    GpuVfs                     vfs;
    device TuDesc*             d_tus;
    device PpTuMem*            d_tumems;
    device PpWorkerScratch*    d_ws;
    device const VfsDirEntry*  d_dirs;
    device const VfsFileIndex* d_file_index;
    uint32_t                   num_tus;
    uint32_t                   _pad;
};

kernel void k_pp_tu_skeleton(
    constant PpPass1Args& a [[buffer(0)]],
    uint tu [[thread_position_in_grid]])
{
    if (tu >= a.num_tus) return;
    device PpTuMem& tm = a.d_tumems[tu];
    device PpWorkerScratch& ws = a.d_ws[tu];

    for (uint32_t i = 0u; i < PP_HASH_CAP; i++) tm.hash_head[i] = PP_HASH_EMPTY;
    for (uint32_t i = 0u; i < PP_BLOOM_WORDS; i++) tm.bloom[i] = 0u;
    for (uint32_t i = 0u; i < tm.once_words; i++) tm.once_bits[i] = 0u;
    tm.num_macros = 0u;
    tm.num_params = 0u;
    tm.text_pos = 0u;
    tm.gap_pos = 0u;
    tm.num_chunks = 0u;
    tm.epoch = 1u;
    tm.counter = 0u;
    tm.err_code = 0;

    // 1. Parse CLI predefined macros
    if (a.vfs.d_predefs && a.vfs.predefs_len > 0u) {
        uint32_t p = 0u, line = 1u;
        uint8_t in_bc = 0u;
        while (p < a.vfs.predefs_len) {
            uint32_t ll = 0u, lln = 0u, hp = 0u;
            bool is_d = false; int pd = 0;
            if (!pp_read_logical_line(a.vfs.d_predefs, a.vfs.predefs_len, p, line, in_bc,
                                      tm.line_buf, tm.line_cap, ll, lln, is_d, hp, pd)) break;
            if (is_d) {
                uint32_t q = hp + 1u;
                while (q < ll && pp_is_hws((uchar)tm.line_buf[q])) q++;
                if (q + 6u <= ll && dev_streq_cstr(tm.line_buf + q, 6u, "define")) {
                    q += 6u;
                    while (q < ll && pp_is_hws((uchar)tm.line_buf[q])) q++;
                    pp_parse_define(tm, tm.line_buf + q, ll - q, tm.epoch);
                }
            }
        }
    }

    GpuVfs local_vfs = a.vfs;
    // 2. Process -include forced headers
    for (uint32_t k = 0u; k < local_vfs.num_force_inc; k++) {
        int32_t ffid = local_vfs.force_inc_fids[k];
        if (ffid >= 0 && (uint32_t)ffid < local_vfs.num_files) {
            pp_process_file_stream(tm, local_vfs, a.d_dirs, a.d_file_index, tu, ffid, ws);
        }
    }

    // 3. Process the TU source file itself
    int32_t fid = a.d_tus[tu].vfs_file_id;
    if (fid >= 0 && (uint32_t)fid < local_vfs.num_files) {
        pp_process_file_stream(tm, local_vfs, a.d_dirs, a.d_file_index, tu, fid, ws);
    } else {
        tm.err_code = 1;
    }

    if (tm.err_code != 0) a.d_tus[tu].error_code = tm.err_code;
}

// ============================================================
// Pass 1.5: Parallel Large-Gap Splitter (splits VFS gaps into ~4KB chunks!)
// ============================================================
inline uint32_t pp_split_vfs_chunk_impl(
    device const char* data, const PpChunk ch,
    bool emit, uint32_t out_base, device PpChunk* out_chunks)
{
    uint32_t gs = ch.gap_off;
    uint32_t ge = ch.gap_off + ch.gap_len;
    bool is_clean = (ch.flags & CHK_CLEAN) != 0u;
    uint32_t cur_s = gs;
    uint32_t cur_line = ch.base_line;
    uint32_t line_no = ch.base_line;
    uint8_t st = S_CODE;
    int32_t paren_depth = 0;
    uint32_t cnt = 0u;

    for (uint32_t i = gs; i < ge; i++) {
        uchar c = (uchar)data[i];
        if (!is_clean) {
            if (st == S_CODE) {
                if (c == '(') paren_depth++;
                else if (c == ')' && paren_depth > 0) paren_depth--;
            }
            st = dfa_apply(dfa_char_trans(c), st);
        } else {
            if (st == S_CODE) {
                if (c == '(') paren_depth++;
                else if (c == ')' && paren_depth > 0) paren_depth--;
                else if (c == '"') st = S_STR;
                else if (c == '\'') st = S_CHR;
            } else if (st == S_STR && c == '"') st = S_CODE;
            else if (st == S_CHR && c == '\'') st = S_CODE;
        }
        if (c == '\n') {
            line_no++;
            bool is_cont = !is_clean && (i > gs && (data[i - 1u] == '\\' || (i > gs + 1u && data[i - 1u] == '\r' && data[i - 2u] == '\\')));
            if (!is_cont && st == S_CODE && paren_depth == 0 && (i + 1u - cur_s) >= PP_CHUNK_TARGET) {
                if (emit) {
                    PpChunk sc = ch;
                    sc.gap_off   = cur_s;
                    sc.gap_len   = (i + 1u) - cur_s;
                    sc.base_line = cur_line;
                    out_chunks[out_base + cnt] = sc;
                }
                cnt++;
                cur_s = i + 1u;
                cur_line = line_no;
            }
        }
    }
    if (cur_s < ge || cnt == 0u) {
        if (emit) {
            PpChunk sc = ch;
            sc.gap_off   = cur_s;
            sc.gap_len   = ge - cur_s;
            sc.base_line = cur_line;
            out_chunks[out_base + cnt] = sc;
        }
        cnt++;
    }
    return cnt;
}

struct PpSplitArgs {
    device const char*     data;
    device const PpChunk*  raw_chunks;
    device uint32_t*       split_cnt;
    device const uint32_t* split_off;
    device PpChunk*        out_chunks;
    uint32_t               num_raw;
    uint32_t               _pad;
};

kernel void k_pp_split_count(
    constant PpSplitArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.raw_chunks[rid];
    if (!(ch.flags & CHK_IN_VFS) || ch.gap_len <= PP_CHUNK_TARGET) {
        a.split_cnt[rid] = 1u;
        return;
    }
    a.split_cnt[rid] = pp_split_vfs_chunk_impl(a.data, ch, false, 0u, nullptr);
}

kernel void k_pp_split_emit(
    constant PpSplitArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.raw_chunks[rid];
    uint32_t ob = a.split_off[rid];
    if (!(ch.flags & CHK_IN_VFS) || ch.gap_len <= PP_CHUNK_TARGET) {
        a.out_chunks[ob] = ch;
        return;
    }
    pp_split_vfs_chunk_impl(a.data, ch, true, ob, a.out_chunks);
}

// ============================================================
// Kernel 2: Pass 2 Parallel Chunk Macro Expander (work-stealing!)
// ============================================================
struct PpPass2Args {
    GpuVfs                  vfs;
    device const PpTuMem*   d_tumems;
    device PpChunk*         d_flat_chunks;
    device PpWorkerScratch* d_ws;
    device char*            d_stage_buf;
    device uint32_t*        d_stage_bump_16; // in 16-byte units!
    device uint32_t*        d_next_chunk;
    uint32_t                total_chunks;
    uint32_t                stage_cap_16;
};

kernel void k_pp_expand_chunks(
    constant PpPass2Args& a [[buffer(0)]],
    uint wid [[thread_position_in_grid]])
{
    device PpWorkerScratch& ws = a.d_ws[wid];
    while (true) {
        uint32_t cid = atomicAdd(a.d_next_chunk, 1u);
        if (cid >= a.total_chunks) break;

        PpChunk ch = a.d_flat_chunks[cid];
        device const PpTuMem& tm = a.d_tumems[ch.tu_id];
        device const char* src = nullptr;
        uint32_t slen = ch.gap_len;
        if (slen == 0u) {
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
            continue;
        }
        if (ch.flags & CHK_IN_VFS) {
            if (ch.flags & CHK_CLEAN) {
                src = a.vfs.d_data + ch.gap_off;
            } else {
                slen = pp_clean_gap_preserve_nl(a.vfs.d_data + ch.gap_off, ch.gap_len, ws.clean_buf, ws.clean_cap);
                src = ws.clean_buf;
            }
        } else {
            src = tm.gap_buf + ch.gap_off;
        }
        if (slen == 0u) {
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
            continue;
        }

        uint32_t elen = 0u;
        device const char* final_ptr = src;
        if (ch.flags & CHK_VERBATIM) {
            elen = slen;
            final_ptr = src;
        } else {
            // Fast Bloom-filter check: skip expansion completely if no identifier hits Bloom!
            bool might_expand = false;
            for (uint32_t i = 0u; i < slen; ) {
                uchar c = (uchar)src[i];
                if (c == '"' || c == '\'') {
                    uchar q = c; i++;
                    while (i < slen) {
                        if (src[i] == '\\' && i + 1u < slen) { i += 2u; continue; }
                        if ((uchar)src[i] == q) { i++; break; }
                        i++;
                    }
                    continue;
                }
                if (is_ident_start_ch(c)) {
                    uint32_t id_s = i;
                    uint64_t h = 14695981039346656037ull;
                    while (i < slen && is_ident_cont_ch((uchar)src[i])) {
                        h ^= (uchar)src[i++];
                        h *= 1099511628211ull;
                    }
                    if (h == 0ull) h = 1ull;
                    uint32_t id_l = i - id_s;
                    if (pp_bloom_test(tm.bloom, h) ||
                        (id_l >= 8u && src[id_s] == '_' && src[id_s + 1u] == '_')) {
                        might_expand = true;
                        break;
                    }
                    continue;
                }
                i++;
            }
            if (!might_expand) {
                elen = slen;
                final_ptr = src;
            } else {
                GpuVfs local_vfs = a.vfs;
                elen = pp_expand_iterative(
                    tm, local_vfs, src, slen, ch.epoch, ch.base_line, ch.file_id,
                    false, ws, ws.out_buf, ws.out_cap);
                final_ptr = ws.out_buf;
            }
        }

        uint32_t units = (elen + 15u) >> 4;
        if (units == 0u) units = 1u;
        uint32_t off16 = atomicAdd(a.d_stage_bump_16, units);
        if (off16 + units <= a.stage_cap_16) {
            uint32_t byte_off = off16 << 4;
            device char* dst = a.d_stage_buf + byte_off;
            if ((((uintptr_t)final_ptr) & 3u) == 0u) {
                device const uint32_t* s32 = (device const uint32_t*)final_ptr;
                device uint32_t* d32 = (device uint32_t*)dst;
                uint32_t nw = elen >> 2;
                for (uint32_t i = 0u; i < nw; i++) d32[i] = s32[i];
                for (uint32_t i = nw << 2; i < elen; i++) dst[i] = final_ptr[i];
            } else {
                for (uint32_t i = 0u; i < elen; i++) dst[i] = final_ptr[i];
            }
            a.d_flat_chunks[cid].out_off = byte_off;
            a.d_flat_chunks[cid].out_len = elen;
        } else {
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
        }
    }
}

// ============================================================
// Kernel 3: Gather Expanded Chunks into Contiguous TokenStreamSoA.d_src
// ============================================================
struct PpCompactChunksArgs {
    device const PpTuMem*    d_tumems;
    device const uint32_t*   d_tu_coff;
    device PpChunk*          d_flat_chunks;
    uint32_t                 num_tus;
    uint32_t                 _pad;
};

kernel void k_pp_compact_chunks(
    constant PpCompactChunksArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    if (bid >= a.num_tus) return;
    device const PpTuMem& tm = a.d_tumems[bid];
    uint32_t base = a.d_tu_coff[bid];
    uint32_t cnt  = tm.num_chunks;
    for (uint32_t i = tid; i < cnt; i += 128u) {
        a.d_flat_chunks[base + i] = tm.chunks[i];
    }
}

struct PpGatherArgs {
    device const PpChunk*  d_flat_chunks;
    device const uint32_t* d_chunk_dst_off; // prefix sum of (out_len + trailing '\0' for last chunk of TU)
    device const char*     d_stage_buf;
    device char*           d_out_src;
    device const uint32_t* d_tu_coff;
    device TuDesc*         d_tus;
    uint32_t               total_chunks;
    uint32_t               num_tus;
};

kernel void k_pp_gather_chunks(
    constant PpGatherArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    if (bid >= a.total_chunks) return;
    PpChunk ch = a.d_flat_chunks[bid];
    uint32_t dst_off = a.d_chunk_dst_off[bid];
    uint32_t len = ch.out_len;
    device const char* src = a.d_stage_buf + ch.out_off;
    device char* dst = a.d_out_src + dst_off;
    for (uint32_t i = tid; i < len; i += 128u) {
        dst[i] = src[i];
    }
    // Emit trailing '\0' TU separator at the end of the TU's last chunk
    uint32_t tu = ch.tu_id;
    if (tid == 0u && tu < a.num_tus) {
        uint32_t last_c = a.d_tu_coff[tu + 1u] - 1u;
        if (bid == last_c) {
            dst[len] = '\0';
        }
    }
}
