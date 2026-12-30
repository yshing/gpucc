#include <metal_stdlib>
#include "common_types.metal.h"
using namespace metal;

// ============================================================
// Clean 2-Pass Parallel GPU Metal Preprocessor (C99 + GNU-C)
// ZERO recursion. 100% iterative explicit stacks in device memory.
// ============================================================

constant constexpr uint32_t PP_BLOOM_WORDS     = 2048u; // 8 KB (65,536 bits)
constant constexpr uint32_t PP_BLOOM_MASK      = (PP_BLOOM_WORDS * 32u) - 1u;
constant constexpr uint32_t PP_GBLOOM_WORDS    = 16384u; // 64 KB (524,288 bits) VFS-wide
constant constexpr uint32_t PP_GBLOOM_MASK     = (PP_GBLOOM_WORDS * 32u) - 1u;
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
constant constexpr uint32_t PP_GIANT_MAX_SPLITS = 64u;
constant constexpr uint32_t PP_MAX_GIANT_CHUNKS = 512u;
constant constexpr uint32_t PP_LARGE_GAP_THRESH = 8192u;
constant constexpr uint32_t PP_GIANT_SPLIT_THRESH = 16384u;
constant constexpr uint32_t PP_GIANT_TILE_BYTES = 32768u;
constant constexpr uint32_t PP_MAX_TILE_CUTS    = 128u;
constant constexpr uint32_t PP_CCACHE_SIZE      = 128u;
constant constexpr uint32_t PP_CCACHE_MASK      = 127u;
constant constexpr uint32_t PP_CCACHE_TEXT_CAP  = 32768u;
constant constexpr uint32_t PP_HOT_STK_CAP      = 32u;
constant constexpr uint32_t PP_CC_REC_CAP       = 8u;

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
    VDIR_IF_0         = 14,
    VDIR_IF_1         = 15,
    VDIR_ELIF_0       = 16,
    VDIR_ELIF_1       = 17,
};

constant constexpr uint8_t  GAP_WS_ONLY     = 1u << 0;
constant constexpr uint8_t  GAP_CLEAN       = 1u << 1;
constant constexpr uint8_t  GAP_UNBAL_PAREN = 1u << 2;

constant constexpr uint32_t CHK_VERBATIM    = 1u << 0;
constant constexpr uint32_t CHK_IN_VFS      = 1u << 1;
constant constexpr uint32_t CHK_CLEAN       = 1u << 2;
constant constexpr uint32_t CHK_PASSTHROUGH = 1u << 3;
constant constexpr uint32_t CHK_HCACHE      = 1u << 4;
constant constexpr uint32_t CHK_RAW_SAFE    = 1u << 5;
constant constexpr uint32_t PP_MAX_CACHE_DEPS = 256u;

enum VmdFlags : uint8_t {
    VMD_NONE         = 0,
    VMD_EMPTY        = 1 << 0,
    VMD_SIMPLE_LIT   = 1 << 1,
    VMD_HAS_HASH     = 1 << 2,
    VMD_HAS_PASTE    = 1 << 3,
    VMD_SIMPLE_INT   = 1 << 4,
    VMD_INT_UNSIGNED = 1 << 5,
    VMD_VARIADIC     = 1 << 6,
    VMD_GNU_VA       = 1 << 7,
};

struct VfsDirEntry {
    uint64_t arg_hash;      // pre-hashed ident name for #define/#undef/#ifdef/#ifndef
    uint32_t global_start;  // byte offset of line start in vfs.d_data
    uint32_t global_hash;   // byte offset of '#' (or file_end for VDIR_EOF)
    uint32_t global_end;    // byte offset just past directive's terminating '\n'
    uint32_t global_nl;     // global newline count at global_hash
    uint32_t end_global_nl; // global newline count at global_end
    uint32_t skip_next;     // file-local dir idx of next #elif/#else/#endif (UINT32_MAX if none)
    uint32_t skip_endif;    // file-local dir idx of matching #endif (UINT32_MAX if none)
    uint32_t arg_off;       // byte offset in vfs.d_data of ident or #if expr
    uint32_t arg_len;       // length of ident or #if expr
    uint32_t macro_def_id;  // index in shared VfsMacroDef pool (for VDIR_DEFINE)
    int32_t  resolved_fid;  // pre-resolved file_id (-1 missing, -2 computed macro)
    uint8_t  kind;          // VfsDirKind
    uint8_t  gap_flags;     // GAP_* for gap [prev_end, global_start)
    int16_t  paren_delta;   // net '(' - ')' in gap [prev_end, global_start)
    uint8_t  expr_clean;    // 1 if #if/#elif expr has no '/', '\\', '\r'
    uint8_t  _pad3[7];
};

struct VfsFileIndex {
    uint32_t dir_start;
    uint32_t dir_count;     // includes synthetic trailing VDIR_EOF (>= 1)
    uint32_t base_nl;
    uint32_t _pad;
};

struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t body_off;
    uint32_t body_len;
    uint32_t param_off;
    int16_t  num_params;    // -1 = object-like, >=0 = fixed params
    uint8_t  flags;         // VmdFlags
    uint8_t  _pad;
    uint32_t _pad2;
    uint32_t _pad3;
};

struct PpMacroVer {
    uint32_t def_id;
    uint32_t def_epoch;
    uint32_t undef_epoch;   // UINT32_MAX while active
    uint16_t next;          // hash chain index (PP_HASH_EMPTY = end)
    uint16_t _pad;
};

struct PpSharedPool {
    device const VfsMacroDef* defs;
    device const struct PpParamSpan* params;
    device const char*        text;
    uint32_t                  num_defs;
    uint32_t                  _pad;
};

struct GiantSplitRec {
    uint32_t off;
    uint32_t line;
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
    uint32_t dir_id;       // Pass-0 VFS gap id (UINT32_MAX if not a direct VFS gap)
};

struct VfsSubChunk {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t flags;        // CHK_IN_VFS | optional CHK_CLEAN
};

struct GiantTileDesc {
    uint32_t gi;
    uint32_t gid;
    uint32_t tidx;
    uint32_t ts;
    uint32_t te;
};

struct GiantTileScan {
    int32_t  uc;
    int32_t  uo;
    uint32_t flags;        // bit0=dfa_bad
};

struct GiantGapMeta {
    uint32_t gs;
    uint32_t ge;
    uint32_t line0;
    uint32_t fbase;
    uint32_t target;
    uint32_t flags;        // bit0=dfa_bad, bit1=parent_clean
};

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4]; // 256-bit 2-hash bloom of macro `mid`s expanded inside call
    uint32_t def_id;
    uint32_t arg_len;      // UINT32_MAX for object-like macros
    uint32_t out_off;      // bit 31 = 1 -> out_buf + (off & 0x7FFFFFFF), bit 31 = 0 -> cc_text + off
    uint32_t out_len;
    uint32_t tag;          // chunk sequence counter -> O(1) invalidation between chunks!
    uint32_t _pad;
};

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};

struct PpCcRec {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4];
    uint32_t def_id;
    uint32_t arg_len;
    uint32_t slot;
    uint32_t res_start;
    uint32_t res_frame_sp;  // frame stack depth `sp` of substitution result frame (UINT32_MAX while pre-expanding args)
    uint32_t caller_max_f;  // hides at frame index <= caller_max_f are OUTER hides
    uint32_t call_idx;      // owning call_idx in ws.calls[] (UINT32_MAX for object-like / after arg pre-exp)
    uint8_t  is_out_buf;    // 1 if emitting to out_buf, 0 if emitting to work_buf
    uint8_t  dirty;         // 1 if uncacheable
    uint8_t  _pad[2];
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
    device PpMacroVer*  vers;
    uint32_t            max_vers;
    device uint16_t*    hash_head;     // [PP_HASH_CAP]
    device uint32_t*    bloom;         // [PP_BLOOM_WORDS]
    device uint32_t*    once_bits;     // [once_words]
    uint32_t            once_words;
    device char*        gap_buf;       // rare unbalanced-paren / #pragma pack bytes
    uint32_t            gap_cap;
    device PpChunk*     chunks;        // per-TU chunk output array
    uint32_t            max_chunks;
    device PpIncFrame*  inc_stk;       // [PP_MAX_INC_DEPTH]
    device PpIfFrame*   if_stk;        // [PP_MAX_IF_DEPTH]
    device char*        line_buf;      // scratch for rare directive cleaning
    uint32_t            line_cap;
    device char*        tmp_buf;       // scratch for rare #if/#include expansion
    uint32_t            tmp_cap;
    uint32_t            num_vers;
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

struct HdrCacheMeta {
    uint32_t out_off;
    uint32_t out_len;
    uint32_t gap_off;
    uint32_t gap_len;
    uint32_t base_line;
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint16_t _pad;
    uint32_t _pad2;
};

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;
    uint32_t _pad;
};

struct PpHdrCacheDev {
    device uint32_t*       state;        // [num_buckets * 2]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    device HdrCacheMeta*   meta;         // [num_buckets * 2]
    device HdrCacheDep*    deps;         // [deps_cap]
    device uint32_t*       deps_bump;
    uint32_t               deps_cap;
    uint32_t               _pad0;
    device char*           buf;          // [buf_cap_16 << 4]
    device uint32_t*       buf_bump_16;
    uint32_t               buf_cap_16;
    uint32_t               bucket_mask;  // num_buckets - 1 (power of 2)
    device const uint32_t* global_bloom; // VFS-wide macro Bloom filter
};

inline uint32_t hc_bucket_of(uint32_t gap_off, uint32_t gap_len, uint32_t mask) {
    uint64_t k = ((uint64_t)gap_off << 24) ^ ((uint64_t)gap_len * 0x9e3779b97f4a7c15ull);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    uint16_t htab[512];
    uint32_t cnt;
    uint32_t overflow;

    inline void reset() device {
        cnt = 0u;
        overflow = 0u;
        device uint32_t* p32 = (device uint32_t*)htab;
        for (uint32_t i = 0u; i < 256u; i++) p32[i] = 0xFFFFFFFFu;
    }

    inline void record(uint64_t h, uint32_t did) device {
        if (overflow) return;
        uint32_t slot = (uint32_t)(h ^ (h >> 17)) & 511u;
        for (uint32_t p = 0u; p < 512u; p++) {
            uint16_t idx = htab[(slot + p) & 511u];
            if (idx == 0xFFFFu) {
                if (cnt < PP_MAX_CACHE_DEPS) {
                    htab[(slot + p) & 511u] = (uint16_t)cnt;
                    hash[cnt] = h;
                    def_id[cnt] = did;
                    cnt++;
                } else {
                    overflow = 1u;
                }
                return;
            }
            if (hash[idx] == h) {
                if (def_id[idx] != did) overflow = 1u;
                return;
            }
        }
        overflow = 1u;
    }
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
    device PpDepLog*      dlog;          // per-worker dependency log for header cache fill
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

inline void pp_bloom_set_tg(threadgroup uint32_t* bloom, uint64_t h) {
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

inline bool pp_bloom_test_tg(threadgroup const uint32_t* bloom, uint64_t h) {
    uint32_t b1 = (uint32_t)(h & PP_BLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 21) & PP_BLOOM_MASK);
    return ((bloom[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u &&
           ((bloom[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u;
}

inline void pp_gbloom_set_atomic(device uint32_t* gbloom, uint64_t h) {
    uint32_t b1 = (uint32_t)(h & PP_GBLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 21) & PP_GBLOOM_MASK);
    atomic_fetch_or_explicit((device atomic_uint*)&gbloom[b1 >> 5], 1u << (b1 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit((device atomic_uint*)&gbloom[b2 >> 5], 1u << (b2 & 31u), memory_order_relaxed);
}

inline bool pp_gbloom_test(device const uint32_t* gbloom, uint64_t h) {
    uint32_t b1 = (uint32_t)(h & PP_GBLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 21) & PP_GBLOOM_MASK);
    return ((gbloom[b1 >> 5] >> (b1 & 31u)) & 1u) != 0u &&
           ((gbloom[b2 >> 5] >> (b2 & 31u)) & 1u) != 0u;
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
// Macro Table Operations (Shared VfsMacroDef Pool + Epoch-Versioned PpMacroVer)
// ============================================================
template <typename NameP>
inline int32_t pp_find_macro(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    NameP name, uint32_t len, uint64_t h, uint32_t epoch)
{
    if (!pp_bloom_test(tm.bloom, h)) return -1;
    uint16_t cur = tm.hash_head[(uint32_t)(h & PP_HASH_MASK)];
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer v = tm.vers[cur];
        if (v.def_epoch <= epoch && epoch < v.undef_epoch) {
            VfsMacroDef m = pool.defs[v.def_id];
            if (m.name_hash == h && m.name_len == len &&
                dev_streq(pool.text + m.name_off, m.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = v.next;
    }
    return -1;
}

template <typename NameP>
inline int32_t pp_find_macro_tg(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup const uint32_t* s_bloom,
    threadgroup const uint16_t* s_hash_head,
    NameP name, uint32_t len, uint64_t h, uint32_t epoch)
{
    if (!pp_bloom_test_tg(s_bloom, h)) return -1;
    uint16_t cur = s_hash_head[(uint32_t)(h & PP_HASH_MASK)];
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer v = tm.vers[cur];
        if (v.def_epoch <= epoch && epoch < v.undef_epoch) {
            VfsMacroDef m = pool.defs[v.def_id];
            if (m.name_hash == h && m.name_len == len &&
                dev_streq(pool.text + m.name_off, m.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = v.next;
    }
    return -1;
}

template <typename NameP>
inline void pp_undef_macro_tg(
    device PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup const uint32_t* s_bloom,
    threadgroup const uint16_t* s_hash_head,
    NameP name, uint32_t len, uint64_t h, uint32_t epoch)
{
    if (!pp_bloom_test_tg(s_bloom, h)) return;
    uint16_t cur = s_hash_head[(uint32_t)(h & PP_HASH_MASK)];
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer v = tm.vers[cur];
        if (v.def_epoch <= epoch && epoch < v.undef_epoch) {
            VfsMacroDef m = pool.defs[v.def_id];
            if (m.name_hash == h && m.name_len == len &&
                dev_streq(pool.text + m.name_off, m.name_len, name, len)) {
                tm.vers[cur].undef_epoch = epoch;
                return;
            }
        }
        cur = v.next;
    }
}

inline void pp_add_macro_ver_tg(
    device PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup uint32_t* s_bloom,
    threadgroup uint16_t* s_hash_head,
    uint32_t def_id, uint32_t epoch)
{
    if (def_id == UINT32_MAX || def_id >= pool.num_defs) return;
    if (tm.num_vers >= tm.max_vers) { tm.err_code = 11; return; }
    VfsMacroDef m = pool.defs[def_id];
    uint64_t nh = m.name_hash;
    // Supersede any existing active version with same name
    pp_undef_macro_tg(tm, pool, s_bloom, s_hash_head, pool.text + m.name_off, m.name_len, nh, epoch);
    uint32_t vid = tm.num_vers++;
    uint32_t bkt = (uint32_t)(nh & PP_HASH_MASK);
    tm.vers[vid] = PpMacroVer{def_id, epoch, UINT32_MAX, s_hash_head[bkt], 0u};
    s_hash_head[bkt] = (uint16_t)vid;
    tm.hash_head[bkt] = (uint16_t)vid; // write-through so rare Pass-1 bail stays coherent
    pp_bloom_set_tg(s_bloom, nh);
    pp_bloom_set(tm.bloom, nh);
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

// Hot threadgroup stack accessors (spills to ws.frames[] when idx >= PP_HOT_STK_CAP)
inline void pp_stk_load_frame(
    bool use_tg, threadgroup const PpExpFrame* tg_stk, device const PpExpFrame* dev_stk,
    int idx, thread PpExpFrame& dst)
{
    if (use_tg && idx < (int)PP_HOT_STK_CAP) dst = tg_stk[idx];
    else dst = dev_stk[idx];
}

inline void pp_stk_store_frame(
    bool use_tg, threadgroup PpExpFrame* tg_stk, device PpExpFrame* dev_stk,
    int idx, thread const PpExpFrame& src)
{
    if (use_tg && idx < (int)PP_HOT_STK_CAP) tg_stk[idx] = src;
    else dev_stk[idx] = src;
}

inline void pp_stk_set_pos(
    bool use_tg, threadgroup PpExpFrame* tg_stk, device PpExpFrame* dev_stk,
    int idx, uint32_t pos)
{
    if (use_tg && idx < (int)PP_HOT_STK_CAP) tg_stk[idx].pos = pos;
    else dev_stk[idx].pos = pos;
}

inline void pp_stk_set_arg_out_pos(
    bool use_tg, threadgroup PpExpFrame* tg_stk, device PpExpFrame* dev_stk,
    int idx, uint32_t opos)
{
    if (use_tg && idx < (int)PP_HOT_STK_CAP) tg_stk[idx].arg_out_pos = opos;
    else dev_stk[idx].arg_out_pos = opos;
}

inline int pp_hides_find_stk(
    bool use_tg, threadgroup const PpExpFrame* tg_stk, device const PpExpFrame* dev_stk,
    int sp, uint32_t mid)
{
    for (int f = 0; f < sp; f++) {
        if (use_tg && f < (int)PP_HOT_STK_CAP) {
            uint8_t nh = tg_stk[f].num_hides;
            for (uint8_t k = 0u; k < nh; k++) {
                if (tg_stk[f].hides[k] == mid) return f;
            }
        } else {
            uint8_t nh = dev_stk[f].num_hides;
            for (uint8_t k = 0u; k < nh; k++) {
                if (dev_stk[f].hides[k] == mid) return f;
            }
        }
    }
    return -1;
}

// Per-worker hideset-independent macro call memoization helpers (PpCallCache)
inline void pp_exp_bloom_clear_tg(threadgroup uint64_t* eb) {
    eb[0] = 0ull; eb[1] = 0ull; eb[2] = 0ull; eb[3] = 0ull;
}

inline void pp_exp_bloom_set_tg(threadgroup uint64_t* eb, uint32_t mid) {
    uint32_t b1 = mid & 255u;
    uint32_t b2 = ((mid * 2654435761u) >> 24) & 255u;
    eb[b1 >> 6] |= (1ull << (b1 & 63u));
    eb[b2 >> 6] |= (1ull << (b2 & 63u));
}

inline bool pp_exp_bloom_test_dev(device const uint64_t* eb, uint32_t mid) {
    uint32_t b1 = mid & 255u;
    uint32_t b2 = ((mid * 2654435761u) >> 24) & 255u;
    return (((eb[b1 >> 6] >> (b1 & 63u)) & 1ull) != 0ull) &&
           (((eb[b2 >> 6] >> (b2 & 63u)) & 1ull) != 0ull);
}

inline void pp_cc_mark_all_dirty(threadgroup PpCcRec* recs, int cc_sp) {
    for (int r = 0; r < cc_sp; r++) recs[r].dirty = 1u;
}

inline void pp_cc_bloom_set_all(threadgroup PpCcRec* recs, int cc_sp, uint32_t mid) {
    for (int r = 0; r < cc_sp; r++) pp_exp_bloom_set_tg(recs[r].exp_bloom, mid);
}

inline void pp_cc_bloom_or_all(threadgroup PpCcRec* recs, int cc_sp, device const uint64_t* eb) {
    for (int r = 0; r < cc_sp; r++) {
        recs[r].exp_bloom[0] |= eb[0];
        recs[r].exp_bloom[1] |= eb[1];
        recs[r].exp_bloom[2] |= eb[2];
        recs[r].exp_bloom[3] |= eb[3];
    }
}

inline void pp_cc_bloom_or_tg_all(threadgroup PpCcRec* recs, int cc_sp, threadgroup const uint64_t* eb, uint8_t dirty) {
    for (int r = 0; r < cc_sp; r++) {
        recs[r].exp_bloom[0] |= eb[0];
        recs[r].exp_bloom[1] |= eb[1];
        recs[r].exp_bloom[2] |= eb[2];
        recs[r].exp_bloom[3] |= eb[3];
        if (dirty) recs[r].dirty = 1u;
    }
}

inline void pp_cc_check_outer_hide(threadgroup PpCcRec* recs, int cc_sp, int hide_f) {
    for (int r = 0; r < cc_sp; r++) {
        if (hide_f <= (int)recs[r].caller_max_f) recs[r].dirty = 1u;
    }
}

inline void pp_cc_hash_obj(uint32_t def_id, thread uint64_t& out_h1, thread uint64_t& out_h2, thread uint32_t& out_slot) {
    uint32_t a1 = 2166136261u ^ def_id;
    uint32_t a2 = 5381u ^ 0xFFFFFFFFu;
    uint32_t b1 = 0x9e3779b9u ^ def_id;
    uint32_t b2 = 0x85ebca6bu ^ (def_id * 2654435761u);
    out_h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    out_h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    out_slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
}

inline void pp_cc_hash_call(
    uint32_t def_id, uint32_t max_arg, device const char* wb, device const uint32_t* arg_offs,
    thread uint64_t& out_h1, thread uint64_t& out_h2, thread uint32_t& out_arg_len,
    thread uint32_t& out_slot)
{
    uint32_t a1 = 2166136261u ^ max_arg;
    uint32_t a2 = 5381u ^ (max_arg * 131u);
    uint32_t b1 = 0x9e3779b9u ^ def_id;
    uint32_t b2 = 0x85ebca6bu ^ (max_arg * 2654435761u);
    uint32_t total_len = 0u;
    for (uint32_t k = 0u; k < max_arg; k++) {
        uint32_t ao = arg_offs[k * 2u];
        uint32_t al = arg_offs[k * 2u + 1u];
        total_len += al;
        // Delimit each arg with its length and a sentinel byte so (a,bc) != (ab,c)
        uint32_t d = al ^ 0xA5A5u;
        a1 = (a1 ^ d) * 16777619u;
        a2 = ((a2 << 5) + a2) ^ d;
        b1 = d + (b1 << 6) + (b1 << 16) - b1;
        b2 = (b2 ^ (d * 0x27d4eb2du)) * 2246822519u;
        for (uint32_t q = 0u; q < al; q++) {
            uint32_t ch = (uint32_t)(uchar)wb[ao + q];
            a1 = (a1 ^ ch) * 16777619u;
            a2 = ((a2 << 5) + a2) ^ ch;
            b1 = ch + (b1 << 6) + (b1 << 16) - b1;
            b2 = (b2 ^ (ch * 0x27d4eb2du)) * 2246822519u;
        }
    }
    out_h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    out_h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    out_arg_len = (total_len & 0x000FFFFFu) | (max_arg << 20);
    if (out_arg_len == UINT32_MAX) out_arg_len = UINT32_MAX - 1u;
    out_slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
}

inline bool pp_cc_hideset_ok(
    bool use_tg, threadgroup const PpExpFrame* tg_stk, device const PpExpFrame* dev_stk,
    int sp, device const uint64_t* exp_bloom)
{
    for (int f = 0; f < sp; f++) {
        if (use_tg && f < (int)PP_HOT_STK_CAP) {
            uint8_t nh = tg_stk[f].num_hides;
            for (uint8_t k = 0u; k < nh; k++) {
                if (pp_exp_bloom_test_dev(exp_bloom, tg_stk[f].hides[k])) return false;
            }
        } else {
            uint8_t nh = dev_stk[f].num_hides;
            for (uint8_t k = 0u; k < nh; k++) {
                if (pp_exp_bloom_test_dev(exp_bloom, dev_stk[f].hides[k])) return false;
            }
        }
    }
    return true;
}

inline bool pp_ccache_lookup_hit(
    device const PpCallCache* cc, device const char* cc_text, device const char* root_out,
    uint32_t slot, uint64_t h1, uint64_t h2, uint32_t def_id, uint32_t arg_len,
    bool use_tg, threadgroup const PpExpFrame* tg_stk, device const PpExpFrame* dev_stk, int sp,
    thread device const char*& out_ptr, thread uint32_t& out_len)
{
    device const PpCallCacheEntry& ce = cc->entries[slot];
    if (ce.tag != cc->seq || ce.def_id != def_id || ce.arg_len != arg_len || ce.h1 != h1 || ce.h2 != h2) {
        return false;
    }
    if (!pp_cc_hideset_ok(use_tg, tg_stk, dev_stk, sp, ce.exp_bloom)) {
        return false;
    }
    if (ce.out_len == 0u) {
        out_ptr = cc_text;
        out_len = 0u;
        return true;
    }
    if (ce.out_off & 0x80000000u) {
        if (!root_out) return false;
        out_ptr = root_out + (ce.out_off & 0x7FFFFFFFu);
    } else {
        if (!cc_text) return false;
        out_ptr = cc_text + ce.out_off;
    }
    out_len = ce.out_len;
    return true;
}

inline void pp_ccache_store_tg(
    device PpCallCache* cc, device char* cc_text, device const char* root_out,
    threadgroup const PpCcRec& rec, device const char* src_buf, uint32_t out_len)
{
    if (!cc) return;
    uint32_t stored_off = 0u;
    if (out_len == 0u) {
        stored_off = 0u;
    } else if (cc_text && out_len <= 1024u && cc->text_pos + out_len <= PP_CCACHE_TEXT_CAP) {
        uint32_t tp = cc->text_pos;
        device const char* sp = src_buf + rec.res_start;
        device char* dp = cc_text + tp;
        for (uint32_t k = 0u; k < out_len; k++) dp[k] = sp[k];
        cc->text_pos = (tp + out_len + 3u) & ~3u;
        stored_off = tp;
    } else if (rec.is_out_buf && root_out && rec.res_start < 0x80000000u) {
        stored_off = rec.res_start | 0x80000000u;
    } else {
        return;
    }
    device PpCallCacheEntry& ce = cc->entries[rec.slot];
    ce.h1 = rec.h1;
    ce.h2 = rec.h2;
    ce.exp_bloom[0] = rec.exp_bloom[0];
    ce.exp_bloom[1] = rec.exp_bloom[1];
    ce.exp_bloom[2] = rec.exp_bloom[2];
    ce.exp_bloom[3] = rec.exp_bloom[3];
    ce.def_id  = rec.def_id;
    ce.arg_len = rec.arg_len;
    ce.out_off = stored_off;
    ce.out_len = out_len;
    ce.tag     = cc->seq;
    ce._pad    = 0u;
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

inline bool pp_arg_might_expand(
    device const PpTuMem& tm,
    device const char* s,
    uint32_t len,
    device PpDepLog* dlog = nullptr,
    device const uint32_t* gbloom = nullptr)
{
    bool hit = false;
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
                hit = true;
                if (!dlog) return true;
                break;
            } else if (dlog && gbloom && pp_gbloom_test(gbloom, h)) {
                dlog->record(h, UINT32_MAX);
            }
            continue;
        }
        i++;
    }
    return hit;
}

GPUCC_NOINLINE uint32_t pp_substitute_func_call(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    device const PpPendingCall& pc,
    device PpWorkerScratch& ws,
    thread uint32_t& wb_pos,
    uint32_t wb_limit)
{
    PpMacroVer mv = tm.vers[pc.mid];
    VfsMacroDef md = pool.defs[mv.def_id];
    uint32_t sub_off = wb_pos;
    device const char* mb = pool.text + md.body_off;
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
        if (bc == ',' && is_var && (md.flags & VMD_HAS_PASTE)) {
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
                    if (!is_va && (md.flags & VMD_GNU_VA)) {
                        PpParamSpan vps = pool.params[md.param_off + nfixed];
                        is_va = (vps.len == pl && dev_streq(pool.text + vps.off, vps.len, mb + ps, pl));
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
        if (bc == '#' && (md.flags & VMD_HAS_HASH)) {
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
                    PpParamSpan psp = pool.params[md.param_off + q];
                    if (psp.hash == ph && psp.len == pl && dev_streq(pool.text + psp.off, psp.len, mb + ps, pl)) {
                        pidx = (int)q; break;
                    }
                }
                if (pidx < 0 && is_var) {
                    if (pl == 11u && dev_streq_cstr(mb + ps, 11u, "__VA_ARGS__")) pidx = (int)nfixed;
                    else if (md.flags & VMD_GNU_VA) {
                        PpParamSpan vps = pool.params[md.param_off + nfixed];
                        if (vps.hash == ph && vps.len == pl && dev_streq(pool.text + vps.off, vps.len, mb + ps, pl)) pidx = (int)nfixed;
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
                PpParamSpan psp = pool.params[md.param_off + q];
                if (psp.hash == ph && psp.len == pl && dev_streq(pool.text + psp.off, psp.len, mb + ps, pl)) {
                    pidx = (int)q; break;
                }
            }
            if (pidx < 0 && is_var) {
                if (pl == 11u && dev_streq_cstr(mb + ps, 11u, "__VA_ARGS__")) pidx = (int)nfixed;
                else if (md.flags & VMD_GNU_VA) {
                    PpParamSpan vps = pool.params[md.param_off + nfixed];
                    if (vps.hash == ph && vps.len == pl && dev_streq(pool.text + vps.off, vps.len, mb + ps, pl)) pidx = (int)nfixed;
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
GPUCC_NOINLINE uint32_t pp_emit_gpucc_stem(
    device const VfsFileEntry* d_files, device const char* d_paths, uint32_t num_files,
    uint32_t file_id, device char* out, uint32_t opos, uint32_t cap)
{
    if (opos < cap) out[opos++] = '"';
    if (file_id < num_files) {
        VfsFileEntry fe = d_files[file_id];
        device const char* fp = d_paths + fe.path_off;
        uint32_t s0 = 0u, e0 = fe.path_len;
        for (uint32_t q = 0u; q < fe.path_len; q++) if (fp[q] == '/') s0 = q + 1u;
        for (uint32_t q = fe.path_len; q > s0; q--) if (fp[q - 1u] == '.') { e0 = q - 1u; break; }
        for (uint32_t q = s0; q < e0 && opos + 1u < cap; q++) {
            char fc = fp[q];
            out[opos++] = (fc == '-') ? '_' : fc;
        }
    }
    if (opos < cap) out[opos++] = '"';
    return opos;
}

GPUCC_NOINLINE uint32_t pp_expand_iterative(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    thread const GpuVfs& vfs,
    device const char* src,
    uint32_t src_len,
    uint32_t epoch,
    uint32_t base_line,
    uint32_t file_id,
    bool protect_defined,
    device PpWorkerScratch& ws,
    device char* out,
    uint32_t out_cap,
    device PpDepLog* dlog = nullptr,
    device const uint32_t* gbloom = nullptr,
    bool use_tg_stk = false,
    threadgroup PpExpFrame* tg_stk = nullptr,
    device PpCallCache* cc = nullptr,
    device char* cc_text = nullptr,
    threadgroup PpCcRec* cc_recs = nullptr)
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

    const bool use_cc = (cc != nullptr && cc_recs != nullptr && use_tg_stk);
    int sp = 1;
    int call_sp = 0;
    int cc_sp = 0;
    {
        PpExpFrame f0;
        f0.src_off = 0u;
        f0.src_len = src_len;
        f0.pos = 0u;
        f0.num_hides = 0u;
        f0.mode = 0u;
        f0._pad[0] = 0u; f0._pad[1] = 0u;
        f0.arg_out_start = 0u;
        f0.arg_out_pos = 0u;
        f0.call_idx = -1;
        pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, 0, f0);
    }

    bool expect_defined_arg = false;
    int iter_guard = 0;

    while (sp > 0 && iter_guard < 3000000) {
        iter_guard++;
        if (sp == 1 && call_sp == 0) wb_pos = src_len;
        PpExpFrame fr;
        pp_stk_load_frame(use_tg_stk, tg_stk, ws.frames, sp - 1, fr);
        device char* cur_out = (fr.mode == 0u) ? out : ws.work_buf;
        uint32_t cur_cap = (fr.mode == 0u) ? out_cap : (wb_limit + ((uint32_t)fr.call_idx + 1u) * PP_ARG_SLOT_SZ);
        uint32_t cur_opos = (fr.mode == 0u) ? out_pos : fr.arg_out_pos;

        if (fr.pos >= fr.src_len) {
            uint8_t fmode = fr.mode;
            int32_t cidx = fr.call_idx;
            uint32_t arg_s = fr.arg_out_start;
            uint32_t arg_e = fr.arg_out_pos;
            int popped_sp = sp - 1;
            sp--;
            // Finalize any memoized macro call whose substitution frame just completed
            if (use_cc && cc_sp > 0 && cc_recs[cc_sp - 1].res_frame_sp == (uint32_t)popped_sp) {
                cc_sp--;
                threadgroup PpCcRec& rec = cc_recs[cc_sp];
                uint32_t res_end = rec.is_out_buf ? out_pos : arg_e;
                if (!rec.dirty && res_end >= rec.res_start) {
                    device const char* src_buf = rec.is_out_buf ? out : ws.work_buf;
                    pp_ccache_store_tg(cc, cc_text, out, rec, src_buf, res_end - rec.res_start);
                }
                pp_cc_bloom_or_tg_all(cc_recs, cc_sp, rec.exp_bloom, rec.dirty);
            }
            if (fmode == 2u) {
                if (sp > 0) pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, arg_e);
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
                    if (alen > 0u && use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    pc.arg_exp_offs[finished_arg * 2u] = arg_s;
                    pc.arg_exp_offs[finished_arg * 2u + 1u] = 0u;
                }
                // Find next arg needing pre-expansion
                uint32_t nx = finished_arg + 1u;
                while (nx < pc.max_arg && !pc.arg_need_exp[nx]) nx++;
                if (nx < pc.max_arg && sp < (int)PP_MAX_EXP_FRAMES && wb_pos + 128u < wb_limit) {
                    uint32_t slot_s = wb_limit + (uint32_t)cidx * PP_ARG_SLOT_SZ;
                    pc.next_arg = nx;
                    PpExpFrame nf;
                    nf.src_off = pc.arg_offs[nx * 2u];
                    nf.src_len = pc.arg_offs[nx * 2u + 1u];
                    nf.pos = 0u;
                    nf.num_hides = 0u;
                    nf.mode = 1u;
                    nf._pad[0] = 0u; nf._pad[1] = 0u;
                    nf.arg_out_start = slot_s;
                    nf.arg_out_pos = slot_s;
                    nf.call_idx = cidx;
                    pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, sp, nf);
                    sp++;
                } else {
                    // All args pre-expanded! Substitute body into immutable [0, wb_limit) & push frame
                    if (nx < pc.max_arg && use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    uint32_t sub_off = pp_substitute_func_call(tm, pool, pc, ws, wb_pos, wb_limit);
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
                        uint8_t prev_mode = 1u;
                        if (sp > 0) {
                            prev_mode = (use_tg_stk && (sp - 1) < (int)PP_HOT_STK_CAP)
                                        ? tg_stk[sp - 1].mode : ws.frames[sp - 1].mode;
                        }
                        if (sp > 0 && prev_mode == 0u && out_pos > 0u && out_pos < out_cap &&
                            is_ident_cont_ch((uchar)out[out_pos - 1u]) &&
                            is_ident_cont_ch((uchar)ws.work_buf[sub_off])) {
                            out[out_pos++] = ' ';
                        }
                        uint32_t call_res_start = (p_cmode == 0u) ? out_pos : p_cpos;
                        if (use_cc && cc_sp > 0 && cc_recs[cc_sp - 1].call_idx == (uint32_t)cidx) {
                            cc_recs[cc_sp - 1].res_start = call_res_start;
                            cc_recs[cc_sp - 1].res_frame_sp = (uint32_t)sp;
                            cc_recs[cc_sp - 1].call_idx = UINT32_MAX;
                        }
                        PpExpFrame nf;
                        nf.src_off = sub_off;
                        nf.src_len = sub_len;
                        nf.pos = 0u;
                        uint8_t nh = 0u;
                        nf.hides[nh++] = p_mid;
                        for (uint8_t q = 0u; q < p_nh && nh < PP_MAX_HIDESET; q++) {
                            nf.hides[nh++] = p_hides[q];
                        }
                        nf.num_hides = nh;
                        nf.mode = (p_cmode == 0u) ? 0u : 2u;
                        nf._pad[0] = 0u; nf._pad[1] = 0u;
                        nf.arg_out_start = p_cstart;
                        nf.arg_out_pos = call_res_start;
                        nf.call_idx = p_ccidx;
                        pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, sp, nf);
                        sp++;
                    } else if (use_cc && cc_sp > 0 && cc_recs[cc_sp - 1].call_idx == (uint32_t)cidx) {
                        cc_sp--;
                        threadgroup PpCcRec& rec = cc_recs[cc_sp];
                        if (sub_len == 0u && !rec.dirty) {
                            pp_ccache_store_tg(cc, cc_text, out, rec, out, 0u);
                        } else if (sub_len > 0u) {
                            rec.dirty = 1u;
                        }
                        pp_cc_bloom_or_tg_all(cc_recs, cc_sp, rec.exp_bloom, rec.dirty);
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
            else if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
            pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p + 1u);
            if (fr.mode == 0u) out_pos = cur_opos;
            else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
            continue;
        }
        if (c == '"' || c == '\'') {
            uchar q = c;
            if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)q;
            else if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
            p++;
            while (p < n) {
                uchar cc_ch = (uchar)cur_s[p++];
                if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)cc_ch;
                else if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                if (cc_ch == '\n' && fr.mode == 0u && sp == 1) cur_line++;
                if (cc_ch == '\\' && p < n) {
                    uchar esc = (uchar)cur_s[p++];
                    if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)esc;
                    else if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    if (esc == '\n' && fr.mode == 0u && sp == 1) cur_line++;
                } else if (cc_ch == q) {
                    break;
                }
            }
            pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
            if (fr.mode == 0u) out_pos = cur_opos;
            else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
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
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    out_pos = cur_opos;
                    expect_defined_arg = true;
                    continue;
                }
                if (expect_defined_arg) {
                    for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    out_pos = cur_opos;
                    expect_defined_arg = false;
                    continue;
                }
            }

            // Dynamic built-in macros (mark all active memoized calls dirty!)
            if (id_l >= 8u && cur_s[id_s] == '_' && cur_s[id_s + 1u] == '_') {
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__LINE__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    char nb[16]; uint32_t nl = pp_u32_to_str(cur_line, nb);
                    for (uint32_t k = 0u; k < nl && cur_opos < cur_cap; k++) cur_out[cur_opos++] = nb[k];
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                if (id_l == 11u && dev_streq_cstr(cur_s + id_s, 11u, "__COUNTER__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    if (dlog) dlog->overflow = 1u;
                    char nb[16]; uint32_t nl = pp_u32_to_str(ws.counter++, nb);
                    for (uint32_t k = 0u; k < nl && cur_opos < cur_cap; k++) cur_out[cur_opos++] = nb[k];
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__FILE__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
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
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                if (id_l == 14u && dev_streq_cstr(cur_s + id_s, 14u, "__GPUCC_STEM__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    cur_opos = pp_emit_gpucc_stem(vfs.d_files, vfs.d_paths, vfs.num_files, file_id, cur_out, cur_opos, cur_cap);
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__DATE__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    constant const char* dt = "\"Dec 30 2026\"";
                    for (uint32_t k = 0u; k < 13u && cur_opos < cur_cap; k++) cur_out[cur_opos++] = dt[k];
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                if (id_l == 8u && dev_streq_cstr(cur_s + id_s, 8u, "__TIME__")) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    constant const char* tm_s = "\"00:00:00\"";
                    for (uint32_t k = 0u; k < 10u && cur_opos < cur_cap; k++) cur_out[cur_opos++] = tm_s[k];
                    pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
            }

            int32_t mid = pp_find_macro(tm, pool, cur_s + id_s, id_l, h, epoch);
            if (dlog) {
                if (mid >= 0) dlog->record(h, tm.vers[mid].def_id);
                else if (gbloom && pp_gbloom_test(gbloom, h)) dlog->record(h, UINT32_MAX);
            }
            int hide_f = (mid >= 0) ? pp_hides_find_stk(use_tg_stk, tg_stk, ws.frames, sp, (uint32_t)mid) : -1;
            if (mid < 0 || hide_f >= 0) {
                if (use_cc && hide_f >= 0) pp_cc_check_outer_hide(cc_recs, cc_sp, hide_f);
                for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                continue;
            }

            PpMacroVer mv = tm.vers[mid];
            VfsMacroDef md = pool.defs[mv.def_id];
            if (md.num_params < 0) {
                pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                if (use_cc) pp_cc_bloom_set_all(cc_recs, cc_sp, (uint32_t)mid);
                if ((md.flags & VMD_EMPTY) || md.body_len == 0u) {
                    if (cur_opos < cur_cap && cur_opos > 0u && cur_out[cur_opos - 1u] != ' ') cur_out[cur_opos++] = ' ';
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                // Fast path: VMD_SIMPLE_LIT — direct emit, zero frame push, zero rescan!
                if (md.flags & VMD_SIMPLE_LIT) {
                    if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                        is_ident_cont_ch((uchar)pool.text[md.body_off])) {
                        cur_out[cur_opos++] = ' ';
                    }
                    for (uint32_t k = 0u; k < md.body_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = pool.text[md.body_off + k];
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                // Probe PpCallCache for non-simple object-like macros
                uint64_t oh1 = 0ull, oh2 = 0ull; uint32_t oslot = 0u;
                if (use_cc) {
                    pp_cc_hash_obj(mv.def_id, oh1, oh2, oslot);
                    device const char* hit_ptr = nullptr;
                    uint32_t hit_len = 0u;
                    if (pp_ccache_lookup_hit(cc, cc_text, out, oslot, oh1, oh2, mv.def_id, UINT32_MAX,
                                             use_tg_stk, tg_stk, ws.frames, sp, hit_ptr, hit_len)) {
                        pp_cc_bloom_or_all(cc_recs, cc_sp, cc->entries[oslot].exp_bloom);
                        if (hit_len > 0u) {
                            if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                                is_ident_cont_ch((uchar)hit_ptr[0])) {
                                cur_out[cur_opos++] = ' ';
                            }
                            if (cur_opos + hit_len <= cur_cap) {
                                for (uint32_t k = 0u; k < hit_len; k++) cur_out[cur_opos++] = hit_ptr[k];
                            } else {
                                for (uint32_t k = 0u; k < hit_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = hit_ptr[k];
                                pp_cc_mark_all_dirty(cc_recs, cc_sp);
                            }
                        }
                        if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                        continue;
                    }
                }
                if (sp >= (int)PP_MAX_EXP_FRAMES || wb_pos + md.body_len + 64u > wb_limit) {
                    if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                    for (uint32_t k = 0u; k < md.body_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = pool.text[md.body_off + k];
                    if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                    continue;
                }
                uint32_t new_off = wb_pos;
                if (!(md.flags & VMD_HAS_PASTE)) {
                    for (uint32_t k = 0u; k < md.body_len; k++) ws.work_buf[wb_pos++] = pool.text[md.body_off + k];
                } else {
                    device const char* mb = pool.text + md.body_off;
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
                if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                if (use_cc && cc_sp < (int)PP_CC_REC_CAP) {
                    threadgroup PpCcRec& rec = cc_recs[cc_sp++];
                    rec.h1 = oh1; rec.h2 = oh2;
                    pp_exp_bloom_clear_tg(rec.exp_bloom);
                    pp_exp_bloom_set_tg(rec.exp_bloom, (uint32_t)mid);
                    rec.def_id = mv.def_id;
                    rec.arg_len = UINT32_MAX;
                    rec.slot = oslot;
                    rec.res_start = cur_opos;
                    rec.res_frame_sp = (uint32_t)sp;
                    rec.caller_max_f = (uint32_t)(sp - 1);
                    rec.call_idx = UINT32_MAX;
                    rec.is_out_buf = (fr.mode == 0u) ? 1u : 0u;
                    rec.dirty = 0u;
                    rec._pad[0] = 0u; rec._pad[1] = 0u;
                }
                PpExpFrame nf;
                nf.src_off = new_off;
                nf.src_len = new_len;
                nf.pos = 0u;
                nf.num_hides = 1u;
                nf.hides[0] = (uint32_t)mid;
                nf.mode = (fr.mode == 0u) ? 0u : 2u;
                nf._pad[0] = 0u; nf._pad[1] = 0u;
                nf.arg_out_start = fr.arg_out_start;
                nf.arg_out_pos = cur_opos;
                nf.call_idx = fr.call_idx;
                pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, sp, nf);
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
                    PpExpFrame pfr;
                    pp_stk_load_frame(use_tg_stk, tg_stk, ws.frames, pf, pfr);
                    if ((pfr.mode == 0u) != (fr.mode == 0u) || pfr.call_idx != fr.call_idx) break;
                    device const char* ps = ws.work_buf + pfr.src_off;
                    uint32_t pp = pfr.pos;
                    uint32_t pn = pfr.src_len;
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
                pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                continue;
            }

            if (call_sp >= 16 || sp >= (int)PP_MAX_EXP_FRAMES - 1) {
                if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                for (uint32_t k = 0u; k < id_l && cur_opos < cur_cap; k++) cur_out[cur_opos++] = cur_s[id_s + k];
                pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p);
                if (fr.mode == 0u) out_pos = cur_opos; else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
                continue;
            }

            // Collect raw arguments into ws.calls[call_sp]
            uint8_t call_mode = fr.mode;
            int32_t call_parent_cidx = fr.call_idx;
            uint32_t call_arg_out_start = fr.arg_out_start;
            PpExpFrame lpf;
            pp_stk_load_frame(use_tg_stk, tg_stk, ws.frames, lp_frame, lpf);
            uint32_t arg_src_off = lpf.src_off;
            uint32_t arg_src_len = lpf.src_len;
            device const char* asrc = ws.work_buf + arg_src_off;
            uint32_t ap = (lp_frame == sp - 1) ? (lp + 1u) : (saved_parent_pos + 1u);

            device PpPendingCall& pc = ws.calls[call_sp];
            pc.mid = (uint32_t)mid;
            pc.nfixed = (uint32_t)((md.num_params > 0) ? md.num_params : 0);
            pc.is_var = (md.flags & VMD_VARIADIC) ? 1u : 0u;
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

            bool crossed_parent = (lp_frame < sp - 1);
            pc.saved_nh = 0u;
            if (crossed_parent) {
                if (use_cc) {
                    while (cc_sp > 0 && cc_recs[cc_sp - 1].res_frame_sp > (uint32_t)lp_frame &&
                           cc_recs[cc_sp - 1].res_frame_sp != UINT32_MAX) {
                        cc_sp--;
                        pp_cc_bloom_or_tg_all(cc_recs, cc_sp, cc_recs[cc_sp].exp_bloom, 1u);
                    }
                    pp_cc_mark_all_dirty(cc_recs, cc_sp);
                }
                for (int f = sp - 1; f > lp_frame; f--) {
                    PpExpFrame hf;
                    pp_stk_load_frame(use_tg_stk, tg_stk, ws.frames, f, hf);
                    for (uint8_t h_i = 0u; h_i < hf.num_hides && pc.saved_nh < PP_MAX_HIDESET; h_i++) {
                        pc.saved_hides[pc.saved_nh++] = hf.hides[h_i];
                    }
                }
                sp = lp_frame + 1;
            }
            pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, lp_frame, ap);
            if (call_mode == 0u) out_pos = cur_opos;
            else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, lp_frame, cur_opos);

            pc.caller_mode = call_mode;
            pc.caller_cidx = call_parent_cidx;
            pc.caller_arg_start = call_arg_out_start;
            pc.caller_arg_pos = cur_opos;

            if (use_cc) pp_cc_bloom_set_all(cc_recs, cc_sp, (uint32_t)mid);

            // Probe per-worker PpCallCache (only for non-cross-frame, well-formed calls)
            bool can_cc = (use_cc && !crossed_parent && pd == 0 && arg_idx < PP_MAX_PARAMS);
            uint64_t ch1 = 0ull, ch2 = 0ull; uint32_t carg_len = 0u, cslot = 0u;
            if (can_cc) {
                pp_cc_hash_call(mv.def_id, max_arg, ws.work_buf, pc.arg_offs, ch1, ch2, carg_len, cslot);
                device const char* hit_ptr = nullptr;
                uint32_t hit_len = 0u;
                if (pp_ccache_lookup_hit(cc, cc_text, out, cslot, ch1, ch2, mv.def_id, carg_len,
                                         use_tg_stk, tg_stk, ws.frames, sp, hit_ptr, hit_len)) {
                    pp_cc_bloom_or_all(cc_recs, cc_sp, cc->entries[cslot].exp_bloom);
                    if (hit_len > 0u) {
                        if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                            is_ident_cont_ch((uchar)hit_ptr[0])) {
                            cur_out[cur_opos++] = ' ';
                        }
                        if (cur_opos + hit_len <= cur_cap) {
                            for (uint32_t k = 0u; k < hit_len; k++) cur_out[cur_opos++] = hit_ptr[k];
                        } else {
                            for (uint32_t k = 0u; k < hit_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = hit_ptr[k];
                            pp_cc_mark_all_dirty(cc_recs, cc_sp);
                        }
                    }
                    if (call_mode == 0u) out_pos = cur_opos;
                    else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, lp_frame, cur_opos);
                    continue;
                }
            }

            // Check which args contain expandable identifiers (supports nested calls up to call_sp < 15!)
            uint32_t first_exp = max_arg;
            if (call_sp < 15) {
                for (uint32_t k = 0u; k < max_arg; k++) {
                    uint32_t al = pc.arg_offs[k * 2u + 1u];
                    if (al > 0u && pp_arg_might_expand(tm, ws.work_buf + pc.arg_offs[k * 2u], al, dlog, gbloom)) {
                        pc.arg_need_exp[k] = 1u;
                        if (first_exp == max_arg) first_exp = k;
                    }
                }
            }

            if (first_exp < max_arg && wb_pos + 256u < wb_limit) {
                int cidx = call_sp++;
                if (can_cc && cc_sp < (int)PP_CC_REC_CAP) {
                    threadgroup PpCcRec& rec = cc_recs[cc_sp++];
                    rec.h1 = ch1; rec.h2 = ch2;
                    pp_exp_bloom_clear_tg(rec.exp_bloom);
                    pp_exp_bloom_set_tg(rec.exp_bloom, (uint32_t)mid);
                    rec.def_id = mv.def_id;
                    rec.arg_len = carg_len;
                    rec.slot = cslot;
                    rec.res_start = UINT32_MAX;
                    rec.res_frame_sp = UINT32_MAX;
                    rec.caller_max_f = (uint32_t)(sp - 1);
                    rec.call_idx = (uint32_t)cidx;
                    rec.is_out_buf = (call_mode == 0u) ? 1u : 0u;
                    rec.dirty = 0u;
                    rec._pad[0] = 0u; rec._pad[1] = 0u;
                }
                uint32_t slot_s = wb_limit + (uint32_t)cidx * PP_ARG_SLOT_SZ;
                pc.next_arg = first_exp;
                PpExpFrame nf;
                nf.src_off = pc.arg_offs[first_exp * 2u];
                nf.src_len = pc.arg_offs[first_exp * 2u + 1u];
                nf.pos = 0u;
                nf.num_hides = 0u;
                nf.mode = 1u;
                nf._pad[0] = 0u; nf._pad[1] = 0u;
                nf.arg_out_start = slot_s;
                nf.arg_out_pos = slot_s;
                nf.call_idx = cidx;
                pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, sp, nf);
                sp++;
                continue;
            }

            // No pre-expansion needed: substitute immediately into immutable [0, wb_limit)!
            if (wb_pos + md.body_len + 256u > wb_limit) {
                if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
                for (uint32_t k = 0u; k < md.body_len && cur_opos < cur_cap; k++) cur_out[cur_opos++] = pool.text[md.body_off + k];
                if (call_mode == 0u) out_pos = cur_opos;
                else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, lp_frame, cur_opos);
                continue;
            }
            uint32_t sub_off = pp_substitute_func_call(tm, pool, pc, ws, wb_pos, wb_limit);
            uint32_t sub_len = wb_pos - sub_off;
            if (cur_opos > 0u && cur_opos < cur_cap && is_ident_cont_ch((uchar)cur_out[cur_opos - 1u]) &&
                sub_len > 0u && is_ident_cont_ch((uchar)ws.work_buf[sub_off])) {
                cur_out[cur_opos++] = ' ';
            }
            if (call_mode == 0u) out_pos = cur_opos;
            else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, lp_frame, cur_opos);
            if (sub_len > 0u) {
                if (can_cc && cc_sp < (int)PP_CC_REC_CAP) {
                    threadgroup PpCcRec& rec = cc_recs[cc_sp++];
                    rec.h1 = ch1; rec.h2 = ch2;
                    pp_exp_bloom_clear_tg(rec.exp_bloom);
                    pp_exp_bloom_set_tg(rec.exp_bloom, (uint32_t)mid);
                    rec.def_id = mv.def_id;
                    rec.arg_len = carg_len;
                    rec.slot = cslot;
                    rec.res_start = cur_opos;
                    rec.res_frame_sp = (uint32_t)sp;
                    rec.caller_max_f = (uint32_t)(sp - 1);
                    rec.call_idx = UINT32_MAX;
                    rec.is_out_buf = (call_mode == 0u) ? 1u : 0u;
                    rec.dirty = 0u;
                    rec._pad[0] = 0u; rec._pad[1] = 0u;
                }
                PpExpFrame nf;
                nf.src_off = sub_off;
                nf.src_len = sub_len;
                nf.pos = 0u;
                uint8_t nh = 0u;
                nf.hides[nh++] = (uint32_t)mid;
                for (uint8_t h_i = 0u; h_i < pc.saved_nh && nh < PP_MAX_HIDESET; h_i++) {
                    nf.hides[nh++] = pc.saved_hides[h_i];
                }
                nf.num_hides = nh;
                nf.mode = (call_mode == 0u) ? 0u : 2u;
                nf._pad[0] = 0u; nf._pad[1] = 0u;
                nf.arg_out_start = call_arg_out_start;
                nf.arg_out_pos = cur_opos;
                nf.call_idx = call_parent_cidx;
                pp_stk_store_frame(use_tg_stk, tg_stk, ws.frames, sp, nf);
                sp++;
            } else if (can_cc) {
                // Store empty function-like expansion immediately
                device PpCallCacheEntry& ce = cc->entries[cslot];
                ce.h1 = ch1; ce.h2 = ch2;
                ce.exp_bloom[0] = 0ull; ce.exp_bloom[1] = 0ull; ce.exp_bloom[2] = 0ull; ce.exp_bloom[3] = 0ull;
                ce.def_id = mv.def_id; ce.arg_len = carg_len;
                ce.out_off = 0u; ce.out_len = 0u; ce.tag = cc->seq; ce._pad = 0u;
            }
            continue;
        }

        if (protect_defined && fr.mode == 0u && expect_defined_arg) {
            if (c != '(' && !pp_is_hws(c)) expect_defined_arg = false;
        }

        if (cur_opos < cur_cap) cur_out[cur_opos++] = (char)c;
        else if (use_cc) pp_cc_mark_all_dirty(cc_recs, cc_sp);
        pp_stk_set_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, p + 1u);
        if (fr.mode == 0u) out_pos = cur_opos;
        else pp_stk_set_arg_out_pos(use_tg_stk, tg_stk, ws.frames, sp - 1, cur_opos);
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

GPUCC_NOINLINE int64_t pp_eval_if_expr(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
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
                    bool is_def = (ml > 0u && pp_find_macro(tm, pool, s + ms, ml, mh ? mh : 1ull, tm.epoch) >= 0) ||
                                  (ml == 8u && (dev_streq_cstr(s + ms, 8u, "__LINE__") || dev_streq_cstr(s + ms, 8u, "__FILE__"))) ||
                                  (ml == 14u && dev_streq_cstr(s + ms, 14u, "__GPUCC_STEM__"));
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
// Pass 0 Helper: Parse & Install #define into Shared VfsMacroDef Pool
// ============================================================
inline uint32_t pp_clean_slice_t(
    device const char* src, uint32_t src_len,
    thread char* out, uint32_t out_cap)
{
    uint32_t o = 0u, pos = 0u;
    bool in_bcom = false, in_str = false;
    uchar str_q = 0u;
    while (pos < src_len) {
        uchar c = (uchar)src[pos];
        if (c == '\0') break;
        if (in_bcom) {
            if (c == '*' && pos + 1u < src_len && src[pos + 1u] == '/') {
                in_bcom = false; pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
            pos++; continue;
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
            if (src[pos + 1u] == '*') { in_bcom = true; pos += 2u; continue; }
        }
        if (c == '"' || c == '\'') { in_str = true; str_q = c; }
        if (o < out_cap) out[o++] = (char)c;
        pos++;
    }
    return o;
}

inline uint32_t pp_clean_slice_d(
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
                in_bcom = false; pos += 2u;
                if (o < out_cap) out[o++] = ' ';
                continue;
            }
            pos++; continue;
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
            if (src[pos + 1u] == '*') { in_bcom = true; pos += 2u; continue; }
        }
        if (c == '"' || c == '\'') { in_str = true; str_q = c; }
        if (o < out_cap) out[o++] = (char)c;
        pos++;
    }
    return o;
}

inline uint32_t vfs_parse_define_shared(
    device const char* raw, uint32_t rlen,
    device VfsMacroDef* d_defs, device uint32_t* d_num_defs, uint32_t max_defs,
    device PpParamSpan* d_params, device uint32_t* d_num_params, uint32_t max_params,
    device char* d_text, device uint32_t* d_text_used, uint32_t max_text,
    device uint32_t* d_gbloom)
{
    bool need_strip = false;
    for (uint32_t i = 0u; i < rlen; i++) {
        char ch = raw[i];
        if (ch == '/' || ch == '\\' || ch == '\r') { need_strip = true; break; }
    }
    device const char* clean = raw;
    uint32_t clen = rlen;
    uint32_t tmp_off = UINT32_MAX;
    if (!need_strip) {
        while (clen > 0u && (clean[clen - 1u] == ' ' || clean[clen - 1u] == '\t' || clean[clen - 1u] == '\n')) clen--;
    } else {
        uint32_t alloc = rlen + 4u;
        uint32_t off = atomicAdd(d_text_used, alloc);
        if (off + alloc > max_text) return UINT32_MAX;
        tmp_off = off;
        clen = pp_clean_slice_d(raw, rlen, d_text + off, alloc);
        while (clen > 0u && pp_is_hws((uchar)d_text[off + clen - 1u])) clen--;
        clean = d_text + off;
    }

    uint32_t p = 0u;
    while (p < clen && pp_is_hws((uchar)clean[p])) p++;
    if (p >= clen || !is_ident_start_ch((uchar)clean[p])) return UINT32_MAX;
    uint32_t ns = p;
    uint64_t nh = 14695981039346656037ull;
    while (p < clen && is_ident_cont_ch((uchar)clean[p])) { nh ^= (uchar)clean[p++]; nh *= 1099511628211ull; }
    uint32_t nl = p - ns;
    if (nh == 0ull) nh = 1ull;

    int16_t num_params = -1;
    uint8_t flags = VMD_NONE;
    uint32_t plist_start = p;
    uint32_t pcnt = 0u;
    uint32_t ptxt_bytes = 0u;

    if (p < clen && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clen) {
            while (p < clen && pp_is_hws((uchar)clean[p])) p++;
            if (p < clen && clean[p] == ')') { p++; break; }
            if (p + 2u < clen && clean[p] == '.' && clean[p + 1u] == '.' && clean[p + 2u] == '.') {
                flags |= VMD_VARIADIC;
                p += 3u;
                while (p < clen && pp_is_hws((uchar)clean[p])) p++;
                if (p < clen && clean[p] == ')') p++;
                break;
            }
            if (p < clen && is_ident_start_ch((uchar)clean[p])) {
                uint32_t ps = p;
                while (p < clen && is_ident_cont_ch((uchar)clean[p])) p++;
                uint32_t pl = p - ps;
                while (p < clen && pp_is_hws((uchar)clean[p])) p++;
                if (p + 2u < clen && clean[p] == '.' && clean[p + 1u] == '.' && clean[p + 2u] == '.') {
                    flags |= (VMD_VARIADIC | VMD_GNU_VA);
                    if (pcnt < PP_MAX_PARAMS) { ptxt_bytes += pl + 1u; pcnt++; }
                    p += 3u;
                    while (p < clen && pp_is_hws((uchar)clean[p])) p++;
                    if (p < clen && clean[p] == ')') p++;
                    break;
                }
                if (pcnt < PP_MAX_PARAMS) { ptxt_bytes += pl + 1u; pcnt++; num_params++; }
                if (p < clen && clean[p] == ',') { p++; continue; }
                if (p < clen && clean[p] == ')') { p++; break; }
            } else {
                break;
            }
        }
    }

    while (p < clen && pp_is_hws((uchar)clean[p])) p++;
    uint32_t be = clen;
    while (be > p && pp_is_hws((uchar)clean[be - 1u])) be--;
    uint32_t bl = be - p;

    for (uint32_t i = p; i < be; i++) {
        uchar bc = (uchar)clean[i];
        if (bc == '"' || bc == '\'') {
            uchar q = bc; i++;
            while (i < be) {
                if (clean[i] == '\\' && i + 1u < be) { i += 2u; continue; }
                if ((uchar)clean[i] == q) break;
                i++;
            }
            continue;
        }
        if (bc == '#') {
            if (i + 1u < be && clean[i + 1u] == '#') { flags |= VMD_HAS_PASTE; i++; }
            else flags |= VMD_HAS_HASH;
        }
    }

    uint32_t def_id = atomicAdd(d_num_defs, 1u);
    if (def_id >= max_defs) return UINT32_MAX;

    bool reuse_body = (tmp_off != UINT32_MAX && bl > 0u);
    uint32_t total_txt = (nl + 1u) + ((bl > 0u && !reuse_body) ? (bl + 1u) : 0u) + ptxt_bytes;
    uint32_t tbase = atomicAdd(d_text_used, total_txt);
    if (tbase + total_txt > max_text) return UINT32_MAX;
    uint32_t tcur = tbase;

    uint32_t noff = tcur;
    for (uint32_t i = 0u; i < nl; i++) d_text[noff + i] = clean[ns + i];
    d_text[noff + nl] = '\0';
    tcur += nl + 1u;

    uint32_t boff = 0u;
    if (bl > 0u) {
        if (reuse_body) {
            d_text[tmp_off + be] = '\0';
            boff = tmp_off + p;
        } else {
            boff = tcur;
            for (uint32_t i = 0u; i < bl; i++) d_text[boff + i] = clean[p + i];
            d_text[boff + bl] = '\0';
            tcur += bl + 1u;
        }
    }

    uint32_t param_off = 0u;
    if (pcnt > 0u) {
        param_off = atomicAdd(d_num_params, pcnt);
        if (param_off + pcnt > max_params) return UINT32_MAX;
        uint32_t q = plist_start + 1u;
        uint32_t k = 0u;
        while (q < clen && k < pcnt) {
            while (q < clen && pp_is_hws((uchar)clean[q])) q++;
            if (q < clen && clean[q] == ')') break;
            if (q + 2u < clen && clean[q] == '.' && clean[q + 1u] == '.' && clean[q + 2u] == '.') break;
            if (q < clen && is_ident_start_ch((uchar)clean[q])) {
                uint32_t ps = q;
                uint64_t ph = 14695981039346656037ull;
                while (q < clen && is_ident_cont_ch((uchar)clean[q])) { ph ^= (uchar)clean[q++]; ph *= 1099511628211ull; }
                uint32_t pl = q - ps;
                if (ph == 0ull) ph = 1ull;
                uint32_t poff = tcur;
                for (uint32_t i = 0u; i < pl; i++) d_text[poff + i] = clean[ps + i];
                d_text[poff + pl] = '\0';
                tcur += pl + 1u;
                d_params[param_off + k] = PpParamSpan{poff, pl, ph};
                k++;
                while (q < clen && pp_is_hws((uchar)clean[q])) q++;
                if (q + 2u < clen && clean[q] == '.' && clean[q + 1u] == '.' && clean[q + 2u] == '.') break;
            }
            while (q < clen && pp_is_hws((uchar)clean[q])) q++;
            if (q < clen && clean[q] == ',') { q++; continue; }
            break;
        }
    }

    if (num_params < 0 && bl == 0u) flags |= VMD_EMPTY;

    VfsMacroDef md;
    md.name_hash      = nh;
    md.simple_int_val = 0;
    md.name_off       = noff;
    md.name_len       = nl;
    md.body_off       = boff;
    md.body_len       = bl;
    md.param_off      = param_off;
    md.num_params     = num_params;
    md.flags          = flags;
    md._pad           = 0u;
    md._pad2          = 0u;
    md._pad3          = 0u;
    d_defs[def_id] = md;
    pp_gbloom_set_atomic(d_gbloom, nh);
    return def_id;
}

inline bool pp_try_parse_simple_int(
    device const char* b, uint32_t bl,
    thread int64_t& out_val, thread bool& out_unsigned)
{
    uint32_t s = 0u, e = bl;
    while (s < e && pp_is_hws((uchar)b[s])) s++;
    while (e > s && pp_is_hws((uchar)b[e - 1u])) e--;
    int parens = 0;
    while (s + 1u < e && b[s] == '(' && b[e - 1u] == ')') {
        s++; e--; parens++;
        while (s < e && pp_is_hws((uchar)b[s])) s++;
        while (e > s && pp_is_hws((uchar)b[e - 1u])) e--;
    }
    if (parens > 4 || s >= e) return false;
    bool neg = false;
    if (b[s] == '+' || b[s] == '-') {
        neg = (b[s] == '-');
        s++;
        while (s < e && pp_is_hws((uchar)b[s])) s++;
    }
    if (s >= e || !is_digit_ch((uchar)b[s])) return false;
    uint64_t v = 0ull;
    bool u = false;
    uint32_t p = s;
    if (b[p] == '0' && p + 1u < e && (b[p + 1u] == 'x' || b[p + 1u] == 'X')) {
        p += 2u;
        if (p >= e || !is_xdigit_ch((uchar)b[p])) return false;
        while (p < e && is_xdigit_ch((uchar)b[p])) {
            char d = b[p++];
            uint64_t dv = (d >= '0' && d <= '9') ? (uint64_t)(d - '0') : (d >= 'a' && d <= 'f') ? (uint64_t)(d - 'a' + 10) : (uint64_t)(d - 'A' + 10);
            v = (v << 4) | dv;
        }
    } else if (b[p] == '0' && p + 1u < e && (b[p + 1u] == 'b' || b[p + 1u] == 'B')) {
        p += 2u;
        if (p >= e || (b[p] != '0' && b[p] != '1')) return false;
        while (p < e && (b[p] == '0' || b[p] == '1')) v = (v << 1) | (uint64_t)(b[p++] - '0');
    } else if (b[p] == '0') {
        p++;
        while (p < e && b[p] >= '0' && b[p] <= '7') v = (v << 3) | (uint64_t)(b[p++] - '0');
    } else {
        while (p < e && is_digit_ch((uchar)b[p])) v = v * 10ull + (uint64_t)(b[p++] - '0');
    }
    while (p < e && (b[p] == 'u' || b[p] == 'U' || b[p] == 'l' || b[p] == 'L')) {
        if (b[p] == 'u' || b[p] == 'U') u = true;
        p++;
    }
    if (p != e) return false;
    if (!u && v > 0x7FFFFFFFFFFFFFFFull) u = true;
    out_val = neg ? (-(int64_t)v) : (int64_t)v;
    out_unsigned = neg ? false : u;
    return true;
}

// Fast zero-buffer #if/#elif evaluator using on-chip s_bloom + s_hash_head + VMD_SIMPLE_INT!
// Returns false on ANY construct needing full pp_expand_iterative (func-like macro, non-int macro, __has_include, etc.)
inline bool pp_eval_if_fast(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup const uint32_t* s_bloom,
    threadgroup const uint16_t* s_hash_head,
    device const char* s, uint32_t n, uint32_t epoch,
    thread int64_t& out_val)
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
                if (osp >= 48) return false;
                ops[osp++] = IOP_LPAREN; p++; continue;
            }
            if (c == '!') { if (osp >= 48) return false; ops[osp++] = IOP_ULNOT; p++; continue; }
            if (c == '~') { if (osp >= 48) return false; ops[osp++] = IOP_UBNOT; p++; continue; }
            if (c == '+') { if (osp >= 48) return false; ops[osp++] = IOP_UPLUS; p++; continue; }
            if (c == '-') { if (osp >= 48) return false; ops[osp++] = IOP_UMINUS; p++; continue; }
            if (c == '\'') {
                p++; int64_t cv = 0;
                if (p < n && s[p] == '\\') {
                    p++;
                    if (p < n) {
                        char ec = s[p++];
                        if (ec == 'n') cv = '\n'; else if (ec == 't') cv = '\t';
                        else if (ec == 'r') cv = '\r'; else if (ec == '0') cv = 0;
                        else if (ec == 'a') cv = '\a'; else if (ec == 'b') cv = '\b';
                        else if (ec == 'f') cv = '\f'; else if (ec == 'v') cv = '\v';
                        else if (ec == 'x') {
                            int64_t xv = 0;
                            while (p < n && is_xdigit_ch((uchar)s[p])) {
                                char d = s[p++];
                                int dv = (d >= '0' && d <= '9') ? (d - '0') : (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                                xv = (xv << 4) | dv;
                            }
                            cv = xv;
                        } else cv = (int64_t)(uchar)ec;
                    }
                } else if (p < n) {
                    cv = (int64_t)(uchar)s[p++];
                }
                if (p >= n || s[p] != '\'') return false;
                p++;
                if (vsp >= 48) return false;
                vals[vsp] = cv; isu[vsp] = 0u; vsp++;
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
                if (vsp >= 48) return false;
                vals[vsp] = (int64_t)v; isu[vsp] = u ? 1u : 0u; vsp++;
                expect_val = false;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ull;
                while (p < n && is_ident_cont_ch((uchar)s[p])) { h ^= (uchar)s[p++]; h *= 1099511628211ull; }
                uint32_t nl = p - ns;
                if (h == 0ull) h = 1ull;
                if (nl == 7u && dev_streq_cstr(s + ns, 7u, "defined")) {
                    while (p < n && is_space_ch((uchar)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((uchar)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ull;
                    while (p < n && is_ident_cont_ch((uchar)s[p])) { mh ^= (uchar)s[p++]; mh *= 1099511628211ull; }
                    uint32_t ml = p - ms;
                    if (ml == 0u) return false;
                    if (par) {
                        while (p < n && is_space_ch((uchar)s[p])) p++;
                        if (p >= n || s[p] != ')') return false;
                        p++;
                    }
                    bool is_def = (pp_find_macro_tg(tm, pool, s_bloom, s_hash_head, s + ms, ml, mh ? mh : 1ull, epoch) >= 0) ||
                                  (ml == 8u && (dev_streq_cstr(s + ms, 8u, "__LINE__") || dev_streq_cstr(s + ms, 8u, "__FILE__"))) ||
                                  (ml == 14u && dev_streq_cstr(s + ms, 14u, "__GPUCC_STEM__"));
                    if (vsp >= 48) return false;
                    vals[vsp] = is_def ? 1 : 0; isu[vsp] = 0u; vsp++;
                    expect_val = false;
                    continue;
                }
                if (nl >= 2u && s[ns] == '_' && s[ns + 1u] == '_') {
                    uint32_t lp = p;
                    while (lp < n && is_space_ch((uchar)s[lp])) lp++;
                    if ((lp < n && s[lp] == '(') ||
                        (nl == 8u && (dev_streq_cstr(s + ns, 8u, "__LINE__") || dev_streq_cstr(s + ns, 8u, "__FILE__"))) ||
                        (nl == 11u && dev_streq_cstr(s + ns, 11u, "__COUNTER__")) ||
                        (nl == 14u && dev_streq_cstr(s + ns, 14u, "__GPUCC_STEM__"))) {
                        return false;
                    }
                }
                int32_t vid = pp_find_macro_tg(tm, pool, s_bloom, s_hash_head, s + ns, nl, h, epoch);
                if (vid >= 0) {
                    VfsMacroDef md = pool.defs[tm.vers[vid].def_id];
                    if (md.num_params < 0 && (md.flags & VMD_SIMPLE_INT)) {
                        if (vsp >= 48) return false;
                        vals[vsp] = md.simple_int_val;
                        isu[vsp]  = (md.flags & VMD_INT_UNSIGNED) ? 1u : 0u;
                        vsp++;
                        expect_val = false;
                        continue;
                    }
                    return false; // bail to full macro expansion
                }
                // Undefined identifier evaluates to 0 per C99 §6.10.1
                if (vsp >= 48) return false;
                vals[vsp] = 0; isu[vsp] = 0u; vsp++;
                expect_val = false;
                continue;
            }
            return false;
        }

        if (c == ')') {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) return false;
            }
            if (osp == 0) return false;
            osp--; p++; continue;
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
        else return false;

        p += oplen;
        if (op == IOP_TERN_Q) {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN && pp_if_prec(ops[osp - 1]) > pp_if_prec(IOP_TERN_Q)) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) return false;
            }
            if (osp >= 48) return false;
            ops[osp++] = IOP_TERN_Q;
            expect_val = true;
            continue;
        }
        if (op == IOP_TERN_C) {
            while (osp > 0 && ops[osp - 1] != IOP_LPAREN && ops[osp - 1] != IOP_TERN_Q) {
                if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) return false;
            }
            if (osp > 0 && ops[osp - 1] == IOP_TERN_Q) ops[osp - 1] = IOP_TERN_C;
            else return false;
            expect_val = true;
            continue;
        }
        while (osp > 0 && ops[osp - 1] != IOP_LPAREN && pp_if_prec(ops[osp - 1]) >= pp_if_prec(op)) {
            if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) return false;
        }
        if (osp >= 48) return false;
        ops[osp++] = op;
        expect_val = true;
    }
    while (osp > 0) {
        if (ops[osp - 1] == IOP_LPAREN) return false;
        if (!pp_if_apply_top(vals, isu, ops, vsp, osp)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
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
        ch.dir_id    = UINT32_MAX;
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
                d.arg_hash      = 0ull;
                d.global_start  = ls;
                d.global_hash   = i;
                d.global_end    = end_p;
                d.global_nl     = nl;
                d.end_global_nl = end_nl;
                d.skip_next     = UINT32_MAX;
                d.skip_endif    = UINT32_MAX;
                d.arg_off       = 0u;
                d.arg_len       = 0u;
                d.macro_def_id  = UINT32_MAX;
                d.resolved_fid  = -2;
                d.kind          = vfs_decode_dir_kind(a.data, i, end_p);
                d.gap_flags     = 0u;
                d.paren_delta   = 0;
                d.expr_clean    = 0u;
                for (int zp = 0; zp < 7; zp++) d._pad3[zp] = 0u;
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
    device int32_t*            dir_fid;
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
        a.dir_fid[dbase + k] = (int32_t)f;
        prev_end = d.global_end;
    }

    // Synthetic trailing VDIR_EOF entry
    VfsDirEntry eof_d;
    eof_d.arg_hash      = 0ull;
    eof_d.global_start  = f_end;
    eof_d.global_hash   = f_end;
    eof_d.global_end    = f_end;
    eof_d.global_nl     = base_nl;
    eof_d.end_global_nl = base_nl;
    eof_d.skip_next     = UINT32_MAX;
    eof_d.skip_endif    = UINT32_MAX;
    eof_d.arg_off       = 0u;
    eof_d.arg_len       = 0u;
    eof_d.macro_def_id  = UINT32_MAX;
    eof_d.resolved_fid  = -1;
    eof_d.kind          = VDIR_EOF;
    eof_d.gap_flags     = 0u;
    eof_d.paren_delta   = 0;
    eof_d.expr_clean    = 0u;
    for (int zp = 0; zp < 7; zp++) eof_d._pad3[zp] = 0u;
    a.dirs[dbase + raw_cnt] = eof_d;
    a.dir_gap_start[dbase + raw_cnt] = prev_end;
    a.dir_fid[dbase + raw_cnt] = (int32_t)f;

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

// ============================================================
// Pass 0b: Parallel Directive Pre-Decode + Shared Macro Pool + Classify
// ============================================================
struct VfsPredecodeArgs {
    GpuVfs                vfs;
    device VfsDirEntry*   d_dirs;
    device const int32_t* d_dir_fid;
    device VfsMacroDef*   d_defs;
    device uint32_t*      d_num_defs;
    device PpParamSpan*   d_params;
    device uint32_t*      d_num_params;
    device char*          d_text;
    device uint32_t*      d_text_used;
    device uint32_t*      d_gbloom;
    uint32_t              total_dirs;
    uint32_t              max_defs;
    uint32_t              max_params;
    uint32_t              max_text;
};

kernel void k_vfs_predecode_dirs(
    constant VfsPredecodeArgs& a [[buffer(0)]],
    uint did [[thread_position_in_grid]])
{
    if (did >= a.total_dirs) return;
    VfsDirEntry d = a.d_dirs[did];
    if (d.kind == VDIR_EOF || d.kind == VDIR_OTHER || d.kind == VDIR_ELSE ||
        d.kind == VDIR_ENDIF || d.kind == VDIR_PRAGMA_ONCE) {
        return;
    }
    int32_t fid = a.d_dir_fid[did];
    device const char* data = a.vfs.d_data;
    uint32_t dp = d.global_hash + 1u;
    uint32_t g_end = d.global_end;
    while (dp < g_end && pp_is_hws((uchar)data[dp])) dp++;
    // Skip keyword (handle line-splice inside keyword gracefully if present)
    while (dp < g_end) {
        uchar c = (uchar)data[dp];
        if (c == '\\' && dp + 1u < g_end && data[dp + 1u] == '\n') { dp += 2u; continue; }
        if (c == '/' && dp + 1u < g_end && data[dp + 1u] == '*') {
            dp += 2u;
            while (dp + 1u < g_end && !(data[dp] == '*' && data[dp + 1u] == '/')) dp++;
            if (dp + 1u < g_end) dp += 2u;
            continue;
        }
        if (!is_ident_cont_ch(c)) break;
        dp++;
    }
    uint32_t rest_s = dp, rest_e = g_end;
    if (rest_e > rest_s && data[rest_e - 1u] == '\n') rest_e--;
    uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0u;

    if (d.kind == VDIR_DEFINE) {
        uint32_t def_id = vfs_parse_define_shared(
            data + rest_s, rlen,
            a.d_defs, a.d_num_defs, a.max_defs,
            a.d_params, a.d_num_params, a.max_params,
            a.d_text, a.d_text_used, a.max_text,
            a.d_gbloom);
        d.macro_def_id = def_id;
        if (def_id != UINT32_MAX) d.arg_hash = a.d_defs[def_id].name_hash;
        a.d_dirs[did] = d;
        return;
    }

    if (d.kind == VDIR_UNDEF || d.kind == VDIR_IFDEF || d.kind == VDIR_IFNDEF) {
        uint32_t k = rest_s;
        while (k < rest_e && pp_is_hws((uchar)data[k])) k++;
        if (k < rest_e && is_ident_start_ch((uchar)data[k])) {
            uint32_t ns = k;
            uint64_t h = 14695981039346656037ull;
            while (k < rest_e && is_ident_cont_ch((uchar)data[k])) { h ^= (uchar)data[k++]; h *= 1099511628211ull; }
            d.arg_off  = ns;
            d.arg_len  = k - ns;
            d.arg_hash = h ? h : 1ull;
        }
        a.d_dirs[did] = d;
        return;
    }

    if (d.kind == VDIR_IF || d.kind == VDIR_ELIF) {
        bool clean_expr = true;
        for (uint32_t q = rest_s; q < rest_e; q++) {
            char ch = data[q];
            if (ch == '/' || ch == '\\' || ch == '\r') { clean_expr = false; break; }
        }
        if (rlen < 240u) {
            char cl[256];
            uint32_t cln = clean_expr ? 0u : pp_clean_slice_t(data + rest_s, rlen, cl, 256u);
            uint32_t k = 0u, ke = 0u;
            if (clean_expr) {
                k = rest_s; ke = rest_e;
                while (k < ke && pp_is_hws((uchar)data[k])) k++;
                while (ke > k && pp_is_hws((uchar)data[ke - 1u])) ke--;
                if (ke - k == 1u && data[k] == '0') {
                    d.kind = (d.kind == VDIR_IF) ? VDIR_IF_0 : VDIR_ELIF_0;
                    a.d_dirs[did] = d; return;
                }
                if (ke - k == 1u && data[k] == '1') {
                    d.kind = (d.kind == VDIR_IF) ? VDIR_IF_1 : VDIR_ELIF_1;
                    a.d_dirs[did] = d; return;
                }
                if (d.kind == VDIR_IF && ke - k >= 8u) {
                    uint32_t p2 = k;
                    bool neg = false;
                    if (data[p2] == '!') { neg = true; p2++; while (p2 < ke && pp_is_hws((uchar)data[p2])) p2++; }
                    if (ke - p2 >= 8u && dev_streq_cstr(data + p2, 7u, "defined") && !is_ident_cont_ch((uchar)data[p2 + 7u])) {
                        p2 += 7u;
                        while (p2 < ke && pp_is_hws((uchar)data[p2])) p2++;
                        bool par = false;
                        if (p2 < ke && data[p2] == '(') { par = true; p2++; while (p2 < ke && pp_is_hws((uchar)data[p2])) p2++; }
                        uint32_t ns = p2;
                        while (p2 < ke && is_ident_cont_ch((uchar)data[p2])) p2++;
                        uint32_t ne = p2;
                        if (par) { while (p2 < ke && pp_is_hws((uchar)data[p2])) p2++; if (p2 < ke && data[p2] == ')') p2++; else ne = ns; }
                        while (p2 < ke && pp_is_hws((uchar)data[p2])) p2++;
                        if (p2 == ke && ne > ns && is_ident_start_ch((uchar)data[ns])) {
                            uint64_t h = 14695981039346656037ull;
                            for (uint32_t qi = ns; qi < ne; qi++) { h ^= (uchar)data[qi]; h *= 1099511628211ull; }
                            d.kind     = neg ? VDIR_IFNDEF : VDIR_IFDEF;
                            d.arg_off  = ns;
                            d.arg_len  = ne - ns;
                            d.arg_hash = h ? h : 1ull;
                            a.d_dirs[did] = d;
                            return;
                        }
                    }
                }
            } else {
                k = 0u; ke = cln;
                while (k < ke && pp_is_hws((uchar)cl[k])) k++;
                while (ke > k && pp_is_hws((uchar)cl[ke - 1u])) ke--;
                if (ke - k == 1u && cl[k] == '0') {
                    d.kind = (d.kind == VDIR_IF) ? VDIR_IF_0 : VDIR_ELIF_0;
                    a.d_dirs[did] = d; return;
                }
                if (ke - k == 1u && cl[k] == '1') {
                    d.kind = (d.kind == VDIR_IF) ? VDIR_IF_1 : VDIR_ELIF_1;
                    a.d_dirs[did] = d; return;
                }
            }
        }
        d.arg_off    = rest_s;
        d.arg_len    = rlen;
        d.expr_clean = clean_expr ? 1u : 0u;
        a.d_dirs[did] = d;
        return;
    }

    if (d.kind == VDIR_INCLUDE || d.kind == VDIR_INCLUDE_NEXT) {
        bool is_next = (d.kind == VDIR_INCLUDE_NEXT);
        char cl[384];
        uint32_t cln = pp_clean_slice_t(data + rest_s, rlen, cl, 384u);
        uint32_t k = 0u;
        while (k < cln && pp_is_hws((uchar)cl[k])) k++;
        if (k < cln && (cl[k] == '"' || cl[k] == '<')) {
            bool quoted = (cl[k] == '"');
            char close = quoted ? '"' : '>';
            uint32_t e = k + 1u;
            while (e < cln && cl[e] != close) e++;
            if (e > k + 1u && e < cln) {
                GpuVfs lvfs = a.vfs;
                d.resolved_fid = pp_vfs_resolve_include(lvfs, fid, cl + k + 1u, e - (k + 1u), quoted, is_next);
            } else {
                d.resolved_fid = -1;
            }
        } else {
            d.resolved_fid = -2; // computed `#include MACRO`
        }
        a.d_dirs[did] = d;
        return;
    }
}

struct VfsParsePredefsArgs {
    device const char*  d_predefs;
    device VfsMacroDef* d_defs;
    device uint32_t*    d_num_defs;
    device PpParamSpan* d_params;
    device uint32_t*    d_num_params;
    device char*        d_text;
    device uint32_t*    d_text_used;
    device uint32_t*    d_gbloom;
    device uint32_t*    d_predef_ids;
    device uint32_t*    d_num_predefs;
    uint32_t            predefs_len;
    uint32_t            max_defs;
    uint32_t            max_params;
    uint32_t            max_text;
    uint32_t            max_predefs;
    uint32_t            _pad;
};

kernel void k_vfs_parse_predefs(
    constant VfsParsePredefsArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint32_t cnt = 0u, p = 0u;
    while (p < a.predefs_len) {
        uint32_t ls = p;
        while (p < a.predefs_len && a.d_predefs[p] != '\n') p++;
        uint32_t le = p;
        if (p < a.predefs_len) p++;
        if (le - ls > 8u && dev_streq_cstr(a.d_predefs + ls, 8u, "#define ")) {
            uint32_t id = vfs_parse_define_shared(
                a.d_predefs + ls + 8u, le - ls - 8u,
                a.d_defs, a.d_num_defs, a.max_defs,
                a.d_params, a.d_num_params, a.max_params,
                a.d_text, a.d_text_used, a.max_text,
                a.d_gbloom);
            if (id != UINT32_MAX && cnt < a.max_predefs) a.d_predef_ids[cnt++] = id;
        }
    }
    *a.d_num_predefs = cnt;
}

struct VfsClassifyMacrosArgs {
    device VfsMacroDef*    d_defs;
    device const uint32_t* d_num_defs;
    device const char*     d_text;
    device const uint32_t* d_gbloom;
    uint32_t               max_defs;
    uint32_t               _pad;
};

kernel void k_vfs_classify_macros(
    constant VfsClassifyMacrosArgs& a [[buffer(0)]],
    uint id [[thread_position_in_grid]])
{
    uint32_t nd = *a.d_num_defs;
    if (nd > a.max_defs) nd = a.max_defs;
    if (id >= nd) return;
    VfsMacroDef m = a.d_defs[id];
    if (m.num_params >= 0 || m.body_len == 0u) {
        if (m.num_params < 0) {
            m.flags |= VMD_EMPTY;
            a.d_defs[id] = m;
        }
        return;
    }
    device const char* b = a.d_text + m.body_off;
    uint32_t bl = m.body_len;
    bool simple = ((m.flags & (VMD_HAS_HASH | VMD_HAS_PASTE)) == 0u);
    if (simple) {
        for (uint32_t i = 0u; i < bl; ) {
            uchar c = (uchar)b[i];
            if (c == '"' || c == '\'') {
                uchar q = c; i++;
                while (i < bl) {
                    if (b[i] == '\\' && i + 1u < bl) { i += 2u; continue; }
                    if ((uchar)b[i] == q) { i++; break; }
                    i++;
                }
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t is = i;
                uint64_t h = 14695981039346656037ull;
                while (i < bl && is_ident_cont_ch((uchar)b[i])) { h ^= (uchar)b[i++]; h *= 1099511628211ull; }
                uint32_t il = i - is;
                if (h == 0ull) h = 1ull;
                if (pp_gbloom_test(a.d_gbloom, h) || (il >= 8u && b[is] == '_' && b[is + 1u] == '_')) {
                    simple = false;
                    break;
                }
                continue;
            }
            i++;
        }
        if (simple) m.flags |= VMD_SIMPLE_LIT;
    }
    int64_t ival = 0;
    bool iuns = false;
    if (pp_try_parse_simple_int(b, bl, ival, iuns)) {
        m.simple_int_val = ival;
        m.flags |= VMD_SIMPLE_INT;
        if (iuns) m.flags |= VMD_INT_UNSIGNED;
    }
    a.d_defs[id] = m;
}

struct VfsClassifyGapsArgs {
    device const char*     data;
    device const uint32_t* dir_gap_start;
    device const uint8_t*  chunk_st;
    device VfsDirEntry*    dirs;
    device uint32_t*       large_gaps;
    device uint32_t*       num_large;
    uint32_t               total_dirs;
    uint32_t               max_large;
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
    if (ge - gs > PP_LARGE_GAP_THRESH && a.large_gaps != nullptr) {
        uint32_t li = atomicAdd(a.num_large, 1u);
        if (li < a.max_large) {
            a.large_gaps[li] = g;
            return;
        }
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

// 64-thread parallel classifier for large gaps (> 8 KB) using exact 256B DFA entry states!
kernel void k_vfs_classify_gaps_large(
    constant VfsClassifyGapsArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup uint8_t s_nonws[64];
    threadgroup uint8_t s_spec[64];
    threadgroup uint8_t s_bad_end[64];
    threadgroup int32_t s_pd[64];
    threadgroup int32_t s_minp[64];

    uint32_t nlg = *a.num_large;
    if (nlg > a.max_large) nlg = a.max_large;
    if (bid >= nlg) return;
    uint32_t g = a.large_gaps[bid];
    uint32_t gs = a.dir_gap_start[g];
    uint32_t ge = a.dirs[g].global_start;

    uint32_t c0 = gs / VFS_DFA_CHUNK;
    uint32_t c1 = (ge + VFS_DFA_CHUNK - 1u) / VFS_DFA_CHUNK;
    uint32_t nc = (c1 > c0) ? (c1 - c0) : 1u;
    uint32_t tc0 = c0 + (nc * tid) / 64u;
    uint32_t tc1 = c0 + (nc * (tid + 1u)) / 64u;

    bool has_nonws = false, has_special = false, bad_end = false;
    int32_t pdepth = 0, min_p = 0;

    if (tc0 < tc1) {
        uint32_t ts = tc0 * VFS_DFA_CHUNK;
        uint32_t te = tc1 * VFS_DFA_CHUNK;
        if (ts < gs) ts = gs;
        if (te > ge) te = ge;
        uint8_t st = (ts == gs) ? S_CODE : a.chunk_st[tc0];
        for (uint32_t i = ts; i < te; i++) {
            uchar c = (uchar)a.data[i];
            if (c == '\0') { has_special = true; break; }
            if (st == S_CODE) {
                if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f') {
                    // ws
                } else if (c == '\r') {
                    has_special = true;
                } else if (c == '/' || c == '\\') {
                    has_special = true;
                    if (c == '\\') has_nonws = true;
                    else if (!(i + 1u < te && (a.data[i + 1u] == '/' || a.data[i + 1u] == '*'))) has_nonws = true;
                } else {
                    has_nonws = true;
                    if (c == '(') pdepth++;
                    else if (c == ')') { pdepth--; if (pdepth < min_p) min_p = pdepth; }
                }
            } else if (st == S_STR || st == S_CHR) {
                if (c == '\\' || c == '\r') has_special = true;
            }
            st = dfa_apply(dfa_char_trans(c), st);
        }
        if (te == ge && st != S_CODE && st != S_LCOM) bad_end = true;
    }

    s_nonws[tid]   = has_nonws ? 1u : 0u;
    s_spec[tid]    = has_special ? 1u : 0u;
    s_bad_end[tid] = bad_end ? 1u : 0u;
    s_pd[tid]      = pdepth;
    s_minp[tid]    = min_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        bool any_nonws = false, any_spec = false, any_bad = false;
        int32_t pref = 0, gmin = 0;
        for (uint32_t k = 0u; k < 64u; k++) {
            if (s_nonws[k]) any_nonws = true;
            if (s_spec[k]) any_spec = true;
            if (s_bad_end[k]) any_bad = true;
            int32_t lm = pref + s_minp[k];
            if (lm < gmin) gmin = lm;
            pref += s_pd[k];
        }
        uint8_t fl = 0u;
        if (!any_nonws) fl |= GAP_WS_ONLY;
        if (!any_spec) fl |= GAP_CLEAN;
        if (pref != 0 || gmin < 0 || any_bad || pref > 30000 || pref < -30000) fl |= GAP_UNBAL_PAREN;
        a.dirs[g].gap_flags = fl;
        a.dirs[g].paren_delta = (pref > 30000) ? int16_t(30000) : (pref < -30000) ? int16_t(-30000) : int16_t(pref);
    }
}

// ============================================================
// Pass 1: Zero-Scan O(1) Directive-Jumping Skeleton
// ============================================================
inline void pp_emit_vfs_gap_chunk(
    device PpTuMem& tm, uint32_t tu_id,
    uint32_t gap_off, uint32_t gap_len,
    uint32_t base_line, uint32_t file_id, uint8_t gap_flags, uint32_t dir_id)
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
        ch.dir_id    = dir_id;
        tm.chunks[tm.num_chunks++] = ch;
    } else {
        tm.err_code = 12;
    }
}

inline void pp_process_file_stream(
    device PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup uint32_t* s_bloom,
    threadgroup uint16_t* s_hash_head,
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
                pp_emit_vfs_gap_chunk(tm, tu_id, g_off, g_len, g_line, g_fid, d.gap_flags, ifr.dir_idx);
            } else {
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
            if (d.kind == VDIR_IF || d.kind == VDIR_IF_0 || d.kind == VDIR_IF_1 ||
                d.kind == VDIR_IFDEF || d.kind == VDIR_IFNDEF) {
                if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
                tm.if_stk[if_sp++] = PpIfFrame{0u, 0u, 0u, 0u};
                if (d.skip_endif != UINT32_MAX) {
                    uint32_t tgt = f_dir_start + d.skip_endif;
                    ifr.dir_idx  = tgt;
                    ifr.prev_end = d_dirs[tgt].global_start;
                    ifr.prev_nl  = d_dirs[tgt].global_nl;
                }
            } else if (d.kind == VDIR_ELIF || d.kind == VDIR_ELIF_0 || d.kind == VDIR_ELIF_1) {
                if (if_sp > (int)ifr.if_sp_base) {
                    device PpIfFrame& fr = tm.if_stk[if_sp - 1];
                    if (fr.parent_active && !fr.taken && !fr.saw_else) {
                        bool cond = false;
                        if (d.kind == VDIR_ELIF_0) {
                            cond = false;
                        } else if (d.kind == VDIR_ELIF_1) {
                            cond = true;
                        } else {
                            int64_t fval = 0;
                            if (d.expr_clean && pp_eval_if_fast(tm, pool, s_bloom, s_hash_head, vfs.d_data + d.arg_off, d.arg_len, tm.epoch, fval)) {
                                cond = (fval != 0);
                            } else {
                                device const char* es = vfs.d_data + d.arg_off;
                                uint32_t elen = d.arg_len;
                                if (!d.expr_clean) {
                                    elen = pp_clean_slice(es, elen, tm.line_buf, tm.line_cap);
                                    es = tm.line_buf;
                                }
                                uint32_t el = pp_expand_iterative(
                                    tm, pool, vfs, es, elen, tm.epoch, l_line,
                                    (uint32_t)ifr.file_id, true, ws, tm.tmp_buf, tm.tmp_cap);
                                cond = (pp_eval_if_expr(tm, pool, vfs, ifr.file_id, tm.tmp_buf, el) != 0);
                            }
                        }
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

        if (d.kind == VDIR_OTHER) continue;

        if (d.kind == VDIR_ELIF || d.kind == VDIR_ELIF_0 || d.kind == VDIR_ELIF_1 || d.kind == VDIR_ELSE) {
            if (paren_depth == 0) pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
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
            if (paren_depth == 0) pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp > (int)ifr.if_sp_base) if_sp--;
            continue;
        }

        if (d.kind == VDIR_IF_0 || d.kind == VDIR_IF_1) {
            if (paren_depth == 0) pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
            bool cond = (d.kind == VDIR_IF_1);
            tm.if_stk[if_sp++] = PpIfFrame{1u, uint8_t(cond ? 1 : 0), uint8_t(cond ? 1 : 0), 0u};
            if (!cond && d.skip_next != UINT32_MAX) {
                uint32_t tgt = f_dir_start + d.skip_next;
                ifr.dir_idx  = tgt;
                ifr.prev_end = d_dirs[tgt].global_start;
                ifr.prev_nl  = d_dirs[tgt].global_nl;
            }
            continue;
        }

        if (d.kind == VDIR_IFDEF || d.kind == VDIR_IFNDEF) {
            if (paren_depth == 0) pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
            bool defined = (d.arg_len > 0u) &&
                (pp_find_macro_tg(tm, pool, s_bloom, s_hash_head, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, tm.epoch) >= 0);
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
            if (paren_depth == 0) pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (if_sp >= (int)PP_MAX_IF_DEPTH) { tm.err_code = 14; break; }
            bool cond = false;
            int64_t fval = 0;
            if (d.expr_clean && pp_eval_if_fast(tm, pool, s_bloom, s_hash_head, vfs.d_data + d.arg_off, d.arg_len, tm.epoch, fval)) {
                cond = (fval != 0);
            } else {
                device const char* es = vfs.d_data + d.arg_off;
                uint32_t elen = d.arg_len;
                if (!d.expr_clean) {
                    elen = pp_clean_slice(es, elen, tm.line_buf, tm.line_cap);
                    es = tm.line_buf;
                }
                uint32_t el = pp_expand_iterative(
                    tm, pool, vfs, es, elen, tm.epoch, l_line,
                    (uint32_t)ifr.file_id, true, ws, tm.tmp_buf, tm.tmp_cap);
                cond = (pp_eval_if_expr(tm, pool, vfs, ifr.file_id, tm.tmp_buf, el) != 0);
            }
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
            pp_add_macro_ver_tg(tm, pool, s_bloom, s_hash_head, d.macro_def_id, tm.epoch);
            continue;
        }

        if (d.kind == VDIR_UNDEF) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            if (d.arg_len > 0u) {
                tm.epoch++;
                pp_undef_macro_tg(tm, pool, s_bloom, s_hash_head, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, tm.epoch);
            }
            continue;
        }

        if (d.kind == VDIR_INCLUDE || d.kind == VDIR_INCLUDE_NEXT) {
            pp_flush_gap_chunk(tm, tu_id, cur_gap_start, cur_gap_line, cur_gap_fid);
            int32_t nfid = d.resolved_fid;
            if (nfid == -2) {
                // Rare computed `#include MACRO`
                bool is_next = (d.kind == VDIR_INCLUDE_NEXT);
                uint32_t l_len = pp_clean_slice(vfs.d_data + d.global_hash, d.global_end - d.global_hash, tm.line_buf, tm.line_cap);
                uint32_t p = 1u;
                while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;
                while (p < l_len && is_ident_cont_ch((uchar)tm.line_buf[p])) p++;
                while (p < l_len && pp_is_hws((uchar)tm.line_buf[p])) p++;
                uint32_t ilen = pp_expand_iterative(
                    tm, pool, vfs, tm.line_buf + p, l_len - p, tm.epoch, l_line,
                    (uint32_t)ifr.file_id, false, ws, tm.tmp_buf, tm.tmp_cap);
                device const char* isrc = tm.tmp_buf;
                uint32_t s0 = 0u;
                while (s0 < ilen && is_space_ch((uchar)isrc[s0])) s0++;
                isrc += s0; ilen -= s0;
                if (ilen > 0u && (isrc[0] == '"' || isrc[0] == '<')) {
                    bool is_q = (isrc[0] == '"');
                    uchar endq = is_q ? '"' : '>';
                    uint32_t re = 1u;
                    while (re < ilen && (uchar)isrc[re] != endq) re++;
                    nfid = pp_vfs_resolve_include(vfs, ifr.file_id, isrc + 1u, re - 1u, is_q, is_next);
                } else {
                    nfid = -1;
                }
            }
            if (nfid >= 0 && (uint32_t)nfid < vfs.num_files) {
                uint32_t ow = (uint32_t)nfid >> 5;
                uint32_t ob = 1u << ((uint32_t)nfid & 31u);
                if (ow < tm.once_words && (tm.once_bits[ow] & ob)) continue;
                VfsFileEntry nfe = vfs.d_files[nfid];
                if (nfe.guard_hash != 0ull && nfe.guard_len > 0u) {
                    if (pp_find_macro_tg(tm, pool, s_bloom, s_hash_head, vfs.d_paths + nfe.guard_off, nfe.guard_len, nfe.guard_hash, tm.epoch) >= 0) {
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
            uint32_t l_len = pp_clean_slice(vfs.d_data + d.global_hash, d.global_end - d.global_hash, tm.line_buf, tm.line_cap);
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
                    ch.dir_id    = UINT32_MAX;
                    tm.chunks[tm.num_chunks++] = ch;
                }
                cur_gap_start = tm.gap_pos;
            }
            continue;
        }
    }
}

// ============================================================
// Kernel 1: Pass 1 Skeleton (1 TG of 128 threads per TU, 24KB on-chip SRAM!)
// ============================================================
struct PpPass1Args {
    GpuVfs                     vfs;
    device TuDesc*             d_tus;
    device PpTuMem*            d_tumems;
    device PpWorkerScratch*    d_ws;
    device const VfsDirEntry*  d_dirs;
    device const VfsFileIndex* d_file_index;
    device const VfsMacroDef*  d_defs;
    device const PpParamSpan*  d_params;
    device const char*         d_vmd_text;
    device const uint32_t*     d_num_defs;
    device const uint32_t*     d_predef_ids;
    device const uint32_t*     d_num_predefs;
    device const PpTuMem*      d_pch_tumems;
    device const int8_t*       d_tu_pch_id;
    uint32_t                   num_tus;
    uint32_t                   max_defs;
};

kernel void k_pp_tu_skeleton(
    constant PpPass1Args& a [[buffer(0)]],
    uint tu [[threadgroup_position_in_grid]])
{
    alignas(16) threadgroup uint32_t s_bloom[PP_BLOOM_WORDS];   // 8 KB
    alignas(16) threadgroup uint16_t s_hash_head[PP_HASH_CAP];  // 16 KB (total 24 KB <= 32 KB)

    if (tu >= a.num_tus) return;
    device PpTuMem& tm = a.d_tumems[tu];

    int8_t pid = (a.d_tu_pch_id != nullptr && a.d_pch_tumems != nullptr) ? a.d_tu_pch_id[tu] : int8_t(-1);
    if (pid >= 0) {
        device const PpTuMem& psrc = a.d_pch_tumems[(uint32_t)pid];
        device const uint4* psrc_h4 = (device const uint4*)psrc.hash_head;
        device uint4* tm_h4         = (device uint4*)tm.hash_head;
        threadgroup uint4* s_h4     = (threadgroup uint4*)s_hash_head;
        for (uint32_t i = 0u; i < (PP_HASH_CAP / 8u); i++) {
            uint4 hv = psrc_h4[i];
            s_h4[i] = hv;
            tm_h4[i] = hv;
        }
        device const uint4* psrc_b4 = (device const uint4*)psrc.bloom;
        device uint4* tm_b4         = (device uint4*)tm.bloom;
        threadgroup uint4* s_b4     = (threadgroup uint4*)s_bloom;
        for (uint32_t i = 0u; i < (PP_BLOOM_WORDS / 4u); i++) {
            uint4 bv = psrc_b4[i];
            s_b4[i] = bv;
            tm_b4[i] = bv;
        }
        uint32_t cow = (psrc.once_words < tm.once_words) ? psrc.once_words : tm.once_words;
        for (uint32_t i = 0u; i < cow; i++) tm.once_bits[i] = psrc.once_bits[i];
        for (uint32_t i = cow; i < tm.once_words; i++) tm.once_bits[i] = 0u;
        uint32_t cnv = (psrc.num_vers < tm.max_vers) ? psrc.num_vers : tm.max_vers;
        for (uint32_t i = 0u; i < cnv; i++) tm.vers[i] = psrc.vers[i];

        device PpWorkerScratch& ws = a.d_ws[tu];
        tm.num_vers = cnv;
        tm.gap_pos = 0u;
        tm.num_chunks = 0u;
        tm.epoch = psrc.epoch;
        tm.counter = 0u;
        tm.err_code = 0;

        uint32_t nd = *a.d_num_defs;
        if (nd > a.max_defs) nd = a.max_defs;
        PpSharedPool pool{a.d_defs, a.d_params, a.d_vmd_text, nd, 0u};

        GpuVfs local_vfs = a.vfs;
        int32_t cfid = a.d_tus[tu].vfs_file_id;
        if (cfid >= 0 && (uint32_t)cfid < local_vfs.num_files) {
            pp_process_file_stream(tm, pool, s_bloom, s_hash_head, local_vfs, a.d_dirs, a.d_file_index, tu, cfid, ws);
        } else {
            tm.err_code = 1;
        }
        if (tm.err_code != 0) a.d_tus[tu].error_code = tm.err_code;
        return;
    }

    const uint4 empty4 = uint4(0xFFFFFFFFu);
    device uint4* tm_h4     = (device uint4*)tm.hash_head;
    threadgroup uint4* s_h4 = (threadgroup uint4*)s_hash_head;
    for (uint32_t i = 0u; i < (PP_HASH_CAP / 8u); i++) {
        s_h4[i] = empty4;
        tm_h4[i] = empty4;
    }
    const uint4 zero4 = uint4(0u);
    device uint4* tm_b4     = (device uint4*)tm.bloom;
    threadgroup uint4* s_b4 = (threadgroup uint4*)s_bloom;
    for (uint32_t i = 0u; i < (PP_BLOOM_WORDS / 4u); i++) {
        s_b4[i] = zero4;
        tm_b4[i] = zero4;
    }
    for (uint32_t i = 0u; i < tm.once_words; i++) tm.once_bits[i] = 0u;

    device PpWorkerScratch& ws = a.d_ws[tu];
    tm.num_vers = 0u;
    tm.gap_pos = 0u;
    tm.num_chunks = 0u;
    tm.epoch = 1u;
    tm.counter = 0u;
    tm.err_code = 0;

    uint32_t nd = *a.d_num_defs;
    if (nd > a.max_defs) nd = a.max_defs;
    PpSharedPool pool{a.d_defs, a.d_params, a.d_vmd_text, nd, 0u};

    // 1. Seed CLI predefined macros in O(1) each
    uint32_t np = *a.d_num_predefs;
    for (uint32_t k = 0u; k < np; k++) {
        pp_add_macro_ver_tg(tm, pool, s_bloom, s_hash_head, a.d_predef_ids[k], tm.epoch);
    }

    GpuVfs local_vfs = a.vfs;
    // 2. Process -include forced headers followed by the TU source file (single call site!)
    uint32_t total_steps = local_vfs.num_force_inc + 1u;
    for (uint32_t step = 0u; step < total_steps; step++) {
        int32_t cfid = (step < local_vfs.num_force_inc)
                       ? local_vfs.force_inc_fids[step]
                       : a.d_tus[tu].vfs_file_id;
        if (cfid >= 0 && (uint32_t)cfid < local_vfs.num_files) {
            pp_process_file_stream(tm, pool, s_bloom, s_hash_head, local_vfs, a.d_dirs, a.d_file_index, tu, cfid, ws);
        } else if (step == local_vfs.num_force_inc) {
            tm.err_code = 1;
        }
    }

    if (tm.err_code != 0) a.d_tus[tu].error_code = tm.err_code;
}

struct PpSavePchArgs {
    device const PpTuMem* d_src_tumems;
    device PpTuMem*       d_pch_tumems;
    uint32_t              num_pchs;
    uint32_t              _pad;
};

kernel void k_pp_save_pch_tumems(
    constant PpSavePchArgs& a [[buffer(0)]],
    uint k [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (k >= a.num_pchs) return;
    device const PpTuMem& src = a.d_src_tumems[k];
    device PpTuMem& dst = a.d_pch_tumems[k];

    for (uint32_t i = tid; i < PP_HASH_CAP; i += 128u) dst.hash_head[i] = src.hash_head[i];
    for (uint32_t i = tid; i < PP_BLOOM_WORDS; i += 128u) dst.bloom[i] = src.bloom[i];
    uint32_t cow = (src.once_words < dst.once_words) ? src.once_words : dst.once_words;
    for (uint32_t i = tid; i < cow; i += 128u) dst.once_bits[i] = src.once_bits[i];
    for (uint32_t i = cow + tid; i < dst.once_words; i += 128u) dst.once_bits[i] = 0u;
    uint32_t cnv = (src.num_vers < dst.max_vers) ? src.num_vers : dst.max_vers;
    for (uint32_t i = tid; i < cnv; i += 128u) dst.vers[i] = src.vers[i];
    if (tid == 0u) {
        dst.num_vers = cnv;
        dst.epoch    = src.epoch;
        dst.err_code = src.err_code;
    }
}

// ============================================================
// Pass 1.5: Parallel Large-Gap Splitter (64-thread giant tile plan + inline small!)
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
    device const uint8_t*  chunk_st;
    device const PpChunk*  raw_chunks;
    device uint32_t*       split_cnt;
    device const uint32_t* split_off;
    device PpChunk*        out_chunks;
    device uint32_t*       giant_rids;
    device uint32_t*       raw_giant_idx;
    device uint32_t*       num_giants;
    device GiantSplitRec*  giant_splits; // [max_giants * PP_GIANT_MAX_SPLITS]
    uint32_t               num_raw;
    uint32_t               max_giants;
};

kernel void k_pp_split_count(
    constant PpSplitArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.raw_chunks[rid];
    a.raw_giant_idx[rid] = UINT32_MAX;
    if (!(ch.flags & CHK_IN_VFS) || ch.gap_len <= PP_CHUNK_TARGET) {
        a.split_cnt[rid] = 1u;
        return;
    }
    if (ch.gap_len > PP_GIANT_SPLIT_THRESH) {
        uint32_t gi = atomicAdd(a.num_giants, 1u);
        if (gi < a.max_giants) {
            a.giant_rids[gi] = rid;
            a.raw_giant_idx[rid] = gi;
            a.split_cnt[rid] = 1u;
            return;
        }
    }
    a.split_cnt[rid] = pp_split_vfs_chunk_impl(a.data, ch, false, 0u, nullptr);
}

kernel void k_pp_split_giant_plan(
    constant PpSplitArgs& a [[buffer(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup uint32_t s_nl[64];
    threadgroup int32_t  s_pd[64];
    threadgroup uint32_t s_nl_pre[64];
    threadgroup int32_t  s_pd_pre[64];
    threadgroup uint32_t s_first_off[64];
    threadgroup uint32_t s_first_line[64];

    uint32_t ng = *a.num_giants;
    if (ng > a.max_giants) ng = a.max_giants;
    if (bid >= ng) return;

    uint32_t rid = a.giant_rids[bid];
    PpChunk ch = a.raw_chunks[rid];
    uint32_t gs = ch.gap_off;
    uint32_t ge = ch.gap_off + ch.gap_len;
    bool is_clean = (ch.flags & CHK_CLEAN) != 0u;

    uint32_t tgt = PP_CHUNK_TARGET;
    if (ch.gap_len > tgt * (PP_GIANT_MAX_SPLITS - 2u)) {
        tgt = (ch.gap_len + (PP_GIANT_MAX_SPLITS - 3u)) / (PP_GIANT_MAX_SPLITS - 2u);
    }

    uint32_t c0 = gs / VFS_DFA_CHUNK;
    uint32_t c1 = (ge + VFS_DFA_CHUNK - 1u) / VFS_DFA_CHUNK;
    uint32_t nc = (c1 > c0) ? (c1 - c0) : 1u;
    uint32_t tc0 = c0 + (nc * tid) / 64u;
    uint32_t tc1 = c0 + (nc * (tid + 1u)) / 64u;

    uint32_t my_nl = 0u;
    int32_t my_pd = 0;
    if (tc0 < tc1) {
        uint32_t ts = tc0 * VFS_DFA_CHUNK;
        uint32_t te = tc1 * VFS_DFA_CHUNK;
        if (ts < gs) ts = gs;
        if (te > ge) te = ge;
        uint8_t st = (ts == gs) ? S_CODE : a.chunk_st[tc0];
        for (uint32_t i = ts; i < te; i++) {
            uchar c = (uchar)a.data[i];
            if (st == S_CODE) {
                if (c == '(') my_pd++;
                else if (c == ')') my_pd--;
            }
            if (c == '\n') my_nl++;
            st = dfa_apply(dfa_char_trans(c), st);
        }
    }
    s_nl[tid] = my_nl;
    s_pd[tid] = my_pd;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t acc_nl = 0u;
        int32_t acc_pd = 0;
        for (uint32_t k = 0u; k < 64u; k++) {
            s_nl_pre[k] = acc_nl;
            s_pd_pre[k] = acc_pd;
            acc_nl += s_nl[k];
            acc_pd += s_pd[k];
            if (acc_pd < 0) acc_pd = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t f_off = 0u, f_line = 0u;
    if (tc0 < tc1) {
        uint32_t ts = tc0 * VFS_DFA_CHUNK;
        uint32_t te = tc1 * VFS_DFA_CHUNK;
        if (ts < gs) ts = gs;
        if (te > ge) te = ge;
        uint8_t st = (ts == gs) ? S_CODE : a.chunk_st[tc0];
        int32_t pd = s_pd_pre[tid];
        uint32_t ln = ch.base_line + s_nl_pre[tid];
        for (uint32_t i = ts; i < te; i++) {
            uchar c = (uchar)a.data[i];
            if (st == S_CODE) {
                if (c == '(') pd++;
                else if (c == ')' && pd > 0) pd--;
            }
            st = dfa_apply(dfa_char_trans(c), st);
            if (c == '\n') {
                ln++;
                bool is_cont = !is_clean && (i > gs && (a.data[i - 1u] == '\\' || (i > gs + 1u && a.data[i - 1u] == '\r' && a.data[i - 2u] == '\\')));
                if (!is_cont && st == S_CODE && pd == 0 && f_off == 0u && (i + 1u) < ge) {
                    f_off = i + 1u;
                    f_line = ln;
                }
            }
        }
    }
    s_first_off[tid]  = f_off;
    s_first_line[tid] = f_line;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        device GiantSplitRec* out = a.giant_splits + (size_t)bid * PP_GIANT_MAX_SPLITS;
        out[0] = GiantSplitRec{gs, ch.base_line};
        uint32_t cnt = 1u;
        uint32_t cur_s = gs;
        for (uint32_t k = 0u; k < 64u && cnt < PP_GIANT_MAX_SPLITS; k++) {
            uint32_t so = s_first_off[k];
            if (so != 0u && (so - cur_s) >= tgt) {
                out[cnt++] = GiantSplitRec{so, s_first_line[k]};
                cur_s = so;
            }
        }
        a.split_cnt[rid] = cnt;
    }
}

kernel void k_pp_split_emit(
    constant PpSplitArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.raw_chunks[rid];
    uint32_t ob = a.split_off[rid];
    uint32_t gi = a.raw_giant_idx[rid];
    if (gi != UINT32_MAX) {
        uint32_t cnt = a.split_cnt[rid];
        uint32_t ge = ch.gap_off + ch.gap_len;
        device const GiantSplitRec* sp = a.giant_splits + (size_t)gi * PP_GIANT_MAX_SPLITS;
        for (uint32_t k = 0u; k < cnt; k++) {
            PpChunk sc = ch;
            uint32_t s_off = sp[k].off;
            uint32_t e_off = (k + 1u < cnt) ? sp[k + 1u].off : ge;
            sc.gap_off   = s_off;
            sc.gap_len   = e_off - s_off;
            sc.base_line = sp[k].line;
            a.out_chunks[ob + k] = sc;
        }
        return;
    }
    if (!(ch.flags & CHK_IN_VFS) || ch.gap_len <= PP_CHUNK_TARGET) {
        a.out_chunks[ob] = ch;
        return;
    }
    pp_split_vfs_chunk_impl(a.data, ch, true, ob, a.out_chunks);
}

// ============================================================
// Pass 0 Static VFS Gap Pre-Splitting + O(1) Zero-Scan Pass 1.5
// ============================================================
inline uint32_t pp_vfs_line_at(
    device const char* data, device const uint32_t* d_chunk_nl_pre,
    uint32_t file_base_nl, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint32_t nl = d_chunk_nl_pre[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) {
        if (data[p] == '\n') nl++;
    }
    return (nl - file_base_nl) + 1u;
}

inline uint8_t pp_vfs_dfa_state_at(
    device const char* data, device const uint8_t* d_chunk_st, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint8_t st = d_chunk_st[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) {
        st = dfa_apply(dfa_char_trans((uchar)data[p]), st);
    }
    return st;
}

inline uint32_t pp_subchunk_classify_flags(
    device const char* data, uint32_t s, uint32_t e,
    bool parent_clean, bool gbloom_complete, device const uint32_t* d_gbloom)
{
    bool is_clean = parent_clean;
    if (!is_clean) {
        is_clean = true;
        for (uint32_t p = s; p < e; p++) {
            uchar c = (uchar)data[p];
            if (c == '/' || c == '\\' || c == '\r' || c == '\0') { is_clean = false; break; }
        }
    }
    uint32_t fl = CHK_IN_VFS | (is_clean ? CHK_CLEAN : 0u);
    if (is_clean && gbloom_complete && d_gbloom != nullptr) {
        bool raw_safe = true;
        uint32_t p = s;
        while (p < e) {
            uchar c = (uchar)data[p];
            if (c == '"' || c == '\'') {
                uchar q = c; p++;
                while (p < e && (uchar)data[p] != q) {
                    if (data[p] == '\\' && p + 1u < e) p += 2u;
                    else p++;
                }
                if (p < e) p++;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t id_s = p;
                uint64_t h = 14695981039346656037ull;
                while (p < e && is_ident_cont_ch((uchar)data[p])) {
                    h ^= (uchar)data[p++];
                    h *= 1099511628211ull;
                }
                if (h == 0ull) h = 1ull;
                uint32_t id_l = p - id_s;
                if ((id_l >= 8u && data[id_s] == '_' && data[id_s + 1u] == '_') ||
                    pp_gbloom_test(d_gbloom, h)) {
                    raw_safe = false;
                    break;
                }
                continue;
            }
            p++;
        }
        if (raw_safe) fl |= CHK_RAW_SAFE;
    }
    return fl;
}

inline uint32_t pp_vfs_split_small_scan(
    device const char* data, uint32_t gs, uint32_t ge, uint32_t line0,
    bool is_clean, bool gbloom_complete, device const uint32_t* d_gbloom,
    bool emit, uint32_t out_base, device VfsSubChunk* out)
{
    uint32_t cur_s = gs;
    uint32_t cur_line = line0;
    uint32_t line_no = line0;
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
                    uint32_t se = i + 1u;
                    uint32_t fl = pp_subchunk_classify_flags(data, cur_s, se, is_clean, gbloom_complete, d_gbloom);
                    out[out_base + cnt] = VfsSubChunk{cur_s, se - cur_s, cur_line, fl};
                }
                cnt++;
                cur_s = i + 1u;
                cur_line = line_no;
            }
        }
    }
    if (cur_s < ge || cnt == 0u) {
        if (emit) {
            uint32_t fl = pp_subchunk_classify_flags(data, cur_s, ge, is_clean, gbloom_complete, d_gbloom);
            out[out_base + cnt] = VfsSubChunk{cur_s, ge - cur_s, cur_line, fl};
        }
        cnt++;
    }
    return cnt;
}

struct VfsPresplitArgs {
    device const char*          data;
    device const VfsDirEntry*   d_dirs;
    device const uint32_t*      d_dir_gap_start;
    device const int32_t*       d_dir_fid;
    device const VfsFileIndex*  d_file_index;
    device const uint8_t*       d_chunk_st;
    device const uint32_t*      d_chunk_nl_pre;
    device const uint32_t*      d_gbloom;
    device const uint32_t*      d_num_defs;
    device uint32_t*            d_gap_sub_cnt;
    device const uint32_t*      d_gap_sub_off;
    device uint32_t*            d_giant_gids;
    device uint32_t*            d_num_giants;
    device VfsSubChunk*         d_subchunks;
    uint32_t                    num_gaps;
    uint32_t                    max_defs;
};

kernel void k_vfs_presplit_small_count(
    constant VfsPresplitArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.num_gaps) return;
    int32_t fid = a.d_dir_fid[gid];
    if (fid < 0) { a.d_gap_sub_cnt[gid] = 0u; return; }
    uint32_t gs = a.d_dir_gap_start[gid];
    VfsDirEntry d = a.d_dirs[gid];
    uint32_t ge = d.global_start;
    if (ge <= gs || (d.gap_flags & GAP_WS_ONLY) || (d.gap_flags & GAP_UNBAL_PAREN)) {
        a.d_gap_sub_cnt[gid] = 0u;
        return;
    }
    uint32_t glen = ge - gs;
    if (glen <= PP_CHUNK_TARGET) {
        a.d_gap_sub_cnt[gid] = 1u;
        return;
    }
    if (glen > PP_GIANT_SPLIT_THRESH) {
        a.d_gap_sub_cnt[gid] = 0u;
        uint32_t gi = atomicAdd(a.d_num_giants, 1u);
        a.d_giant_gids[gi] = gid;
        return;
    }
    VfsFileIndex fi = a.d_file_index[fid];
    uint32_t line0 = (gid == fi.dir_start) ? 1u : (1u + (a.d_dirs[gid - 1u].end_global_nl - fi.base_nl));
    bool is_clean = (d.gap_flags & GAP_CLEAN) != 0u;
    a.d_gap_sub_cnt[gid] = pp_vfs_split_small_scan(a.data, gs, ge, line0, is_clean, false, nullptr, false, 0u, nullptr);
}

kernel void k_vfs_presplit_small_emit(
    constant VfsPresplitArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.num_gaps) return;
    int32_t fid = a.d_dir_fid[gid];
    if (fid < 0) return;
    uint32_t gs = a.d_dir_gap_start[gid];
    VfsDirEntry d = a.d_dirs[gid];
    uint32_t ge = d.global_start;
    if (ge <= gs || (d.gap_flags & GAP_WS_ONLY) || (d.gap_flags & GAP_UNBAL_PAREN)) return;
    uint32_t glen = ge - gs;
    if (glen > PP_GIANT_SPLIT_THRESH) return;

    VfsFileIndex fi = a.d_file_index[fid];
    uint32_t line0 = (gid == fi.dir_start) ? 1u : (1u + (a.d_dirs[gid - 1u].end_global_nl - fi.base_nl));
    bool is_clean = (d.gap_flags & GAP_CLEAN) != 0u;
    bool gbloom_complete = (a.d_num_defs != nullptr && (*a.d_num_defs < a.max_defs));
    uint32_t out_base = a.d_gap_sub_off[gid];
    if (glen <= PP_CHUNK_TARGET) {
        uint32_t fl = pp_subchunk_classify_flags(a.data, gs, ge, is_clean, gbloom_complete, a.d_gbloom);
        a.d_subchunks[out_base] = VfsSubChunk{gs, glen, line0, fl};
        return;
    }
    pp_vfs_split_small_scan(a.data, gs, ge, line0, is_clean, gbloom_complete, a.d_gbloom, true, out_base, a.d_subchunks);
}

struct VfsGiantArgs {
    device const char*          data;
    device const VfsDirEntry*   d_dirs;
    device const uint32_t*      d_dir_gap_start;
    device const int32_t*       d_dir_fid;
    device const VfsFileIndex*  d_file_index;
    device const uint8_t*       d_chunk_st;
    device const uint32_t*      d_chunk_nl_pre;
    device const uint32_t*      d_gbloom;
    device const uint32_t*      d_num_defs;
    device const uint32_t*      d_giant_gids;
    device uint32_t*            d_gtile_cnt;
    device const uint32_t*      d_gtile_off;
    device GiantGapMeta*        d_ggap_meta;
    device GiantTileDesc*       d_tiles;
    device GiantTileScan*       d_scans;
    device int32_t*             d_tile_pbal;
    device uint32_t*            d_tile_cut_cnt;
    device const uint32_t*      d_tile_cut_off;
    device uint32_t*            d_tile_cuts;
    device uint32_t*            d_flat_cuts;
    device uint32_t*            d_gap_sub_cnt;
    device const uint32_t*      d_gap_sub_off;
    device VfsSubChunk*         d_subchunks;
    uint32_t                    num_giants;
    uint32_t                    num_tiles;
    uint32_t                    max_defs;
    uint32_t                    _pad;
};

kernel void k_vfs_giant_count_tiles(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint gi [[thread_position_in_grid]])
{
    if (gi >= a.num_giants) return;
    uint32_t gid = a.d_giant_gids[gi];
    int32_t fid = a.d_dir_fid[gid];
    uint32_t gs = a.d_dir_gap_start[gid];
    VfsDirEntry d = a.d_dirs[gid];
    uint32_t ge = d.global_start;
    VfsFileIndex fi = a.d_file_index[fid];
    uint32_t line0 = (gid == fi.dir_start) ? 1u : (1u + (a.d_dirs[gid - 1u].end_global_nl - fi.base_nl));
    uint32_t L = (ge > gs) ? (ge - gs) : 0u;
    bool dfa_ok = (L > 0u) && (pp_vfs_dfa_state_at(a.data, a.d_chunk_st, gs) == S_CODE);
    uint32_t nt = 1u;
    if (dfa_ok) {
        nt = (L + PP_GIANT_TILE_BYTES - 1u) / PP_GIANT_TILE_BYTES;
        if (nt < 1u) nt = 1u;
        if (nt > 256u) nt = 256u;
    }
    uint32_t fl = (dfa_ok ? 0u : 1u) | ((d.gap_flags & GAP_CLEAN) ? 2u : 0u);
    a.d_gtile_cnt[gi] = nt;
    a.d_ggap_meta[gi] = GiantGapMeta{gs, ge, line0, fi.base_nl, PP_CHUNK_TARGET, fl};
}

kernel void k_vfs_giant_build_tiles(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint gi [[thread_position_in_grid]])
{
    if (gi >= a.num_giants) return;
    uint32_t gid = a.d_giant_gids[gi];
    uint32_t nt  = a.d_gtile_cnt[gi];
    uint32_t off = a.d_gtile_off[gi];
    GiantGapMeta gm = a.d_ggap_meta[gi];
    uint32_t L = gm.ge - gm.gs;
    uint32_t step = ((L + nt - 1u) / nt + 255u) & ~255u;
    if (step < 256u) step = 256u;
    for (uint32_t t = 0u; t < nt; t++) {
        uint32_t ts = (t == 0u) ? gm.gs : ((gm.gs + t * step) & ~255u);
        if (ts < gm.gs) ts = gm.gs;
        if (ts > gm.ge) ts = gm.ge;
        uint32_t te = (t + 1u == nt) ? gm.ge : ((gm.gs + (t + 1u) * step) & ~255u);
        if (te < ts) te = ts;
        if (te > gm.ge) te = gm.ge;
        a.d_tiles[off + t] = GiantTileDesc{gi, gid, t, ts, te};
    }
}

kernel void k_vfs_giant_tile_scan(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup int32_t s_uc[128];
    threadgroup int32_t s_uo[128];
    if (ti >= a.num_tiles) return;

    GiantTileDesc td = a.d_tiles[ti];
    GiantGapMeta  gm = a.d_ggap_meta[td.gi];
    if (gm.flags & 1u) {
        if (tid == 0u) a.d_scans[ti] = GiantTileScan{0, 0, 1u};
        return;
    }

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t step = (L + 127u) >> 7;
    if (step < 256u) step = 256u;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : ((ts + tid * step) & ~255u);
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 127u) ? te : ((ts + (tid + 1u) * step) & ~255u);
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : a.d_chunk_st[s_t >> 8];
    int32_t uc = 0, uo = 0;
    uint8_t st = entry_st;
    for (uint32_t p = s_t; p < e_t; p++) {
        uchar ch = (uchar)a.data[p];
        if (st == S_CODE) {
            if (ch == '(') uo++;
            else if (ch == ')') { if (uo > 0) uo--; else uc++; }
        }
        st = dfa_apply(dfa_char_trans(ch), st);
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int32_t t_uc = 0, t_uo = 0;
        for (int k = 0; k < 128; k++) {
            int32_t m = (t_uo < s_uc[k]) ? t_uo : s_uc[k];
            t_uc += (s_uc[k] - m);
            t_uo = (t_uo - m) + s_uo[k];
        }
        a.d_scans[ti] = GiantTileScan{t_uc, t_uo, 0u};
    }
}

kernel void k_vfs_giant_reduce(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint gi [[thread_position_in_grid]])
{
    if (gi >= a.num_giants) return;
    GiantGapMeta gm = a.d_ggap_meta[gi];
    uint32_t nt  = a.d_gtile_cnt[gi];
    uint32_t off = a.d_gtile_off[gi];
    if (gm.flags & 1u) {
        a.d_tile_pbal[off] = 0;
        return;
    }
    int32_t bal = 0;
    for (uint32_t t = 0u; t < nt; t++) {
        a.d_tile_pbal[off + t] = bal;
        GiantTileScan sc = a.d_scans[off + t];
        bal -= sc.uc;
        if (bal < 0) bal = 0;
        bal += sc.uo;
    }
    gm.target = PP_CHUNK_TARGET;
    a.d_ggap_meta[gi] = gm;
}

kernel void k_vfs_giant_tile_split(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup int32_t  s_uc[64];
    threadgroup int32_t  s_uo[64];
    threadgroup int32_t  s_pbal[64];
    threadgroup uint32_t s_cnt[64];
    threadgroup uint32_t s_off[64];
    if (ti >= a.num_tiles) return;

    GiantTileDesc td = a.d_tiles[ti];
    GiantGapMeta  gm = a.d_ggap_meta[td.gi];
    device uint32_t* my_cuts_out = a.d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;
    if (gm.flags & 1u) {
        if (tid == 0u) a.d_tile_cut_cnt[ti] = 0u;
        return;
    }

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t target = gm.target;
    uint32_t step = (L + 63u) >> 6;
    if (step < target) step = target;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : ((ts + tid * step) & ~255u);
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 63u) ? te : ((ts + (tid + 1u) * step) & ~255u);
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : a.d_chunk_st[s_t >> 8];
    int32_t uc = 0, uo = 0;
    {
        uint8_t st = entry_st;
        for (uint32_t p = s_t; p < e_t; p++) {
            uchar ch = (uchar)a.data[p];
            if (st == S_CODE) {
                if (ch == '(') uo++;
                else if (ch == ')') { if (uo > 0) uo--; else uc++; }
            }
            st = dfa_apply(dfa_char_trans(ch), st);
        }
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int32_t bal = a.d_tile_pbal[ti];
        for (int k = 0; k < 64; k++) {
            s_pbal[k] = bal;
            bal -= s_uc[k];
            if (bal < 0) bal = 0;
            bal += s_uo[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_clean = (gm.flags & 2u) != 0u;
    uint32_t my_sp[16];
    uint32_t my_cnt = 0u;
    if (s_t < e_t) {
        uint8_t st = entry_st;
        int32_t pdepth = s_pbal[tid];
        uint32_t last_cut = s_t;
        bool allow_first = (s_t > gm.gs);
        for (uint32_t p = s_t; p < e_t; p++) {
            uchar ch = (uchar)a.data[p];
            if (st == S_CODE) {
                if (ch == '(') pdepth++;
                else if (ch == ')' && pdepth > 0) pdepth--;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            if (ch == '\n') {
                bool is_cont = !is_clean && (p > gm.gs && (a.data[p - 1u] == '\\' || (p > gm.gs + 1u && a.data[p - 1u] == '\r' && a.data[p - 2u] == '\\')));
                if (!is_cont && st == S_CODE && pdepth == 0 && (p + 1u) < gm.ge &&
                    (allow_first || (p + 1u - last_cut >= target))) {
                    if (my_cnt < 16u) my_sp[my_cnt++] = p + 1u;
                    last_cut = p + 1u;
                    allow_first = false;
                }
            }
        }
    }
    s_cnt[tid] = my_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint32_t acc = 0u;
        for (int k = 0; k < 64; k++) {
            s_off[k] = acc;
            acc += s_cnt[k];
        }
        if (acc > PP_MAX_TILE_CUTS) acc = PP_MAX_TILE_CUTS;
        a.d_tile_cut_cnt[ti] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t wbase = s_off[tid];
    for (uint32_t k = 0u; k < my_cnt; k++) {
        if (wbase + k < PP_MAX_TILE_CUTS) my_cuts_out[wbase + k] = my_sp[k];
    }
}

kernel void k_vfs_giant_fill_gap_cnt(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint gi [[thread_position_in_grid]])
{
    if (gi >= a.num_giants) return;
    uint32_t t0 = a.d_gtile_off[gi];
    uint32_t t1 = t0 + a.d_gtile_cnt[gi];
    uint32_t ncuts = a.d_tile_cut_off[t1] - a.d_tile_cut_off[t0];
    a.d_gap_sub_cnt[a.d_giant_gids[gi]] = ncuts + 1u;
}

kernel void k_vfs_giant_compact_cuts(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (ti >= a.num_tiles) return;
    uint32_t cnt = a.d_tile_cut_cnt[ti];
    uint32_t dst = a.d_tile_cut_off[ti];
    device const uint32_t* src = a.d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;
    for (uint32_t i = tid; i < cnt; i += 64u) {
        a.d_flat_cuts[dst + i] = src[i];
    }
}

kernel void k_vfs_giant_tile_emit(
    constant VfsGiantArgs& a [[buffer(0)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (ti >= a.num_tiles) return;
    GiantTileDesc td = a.d_tiles[ti];
    GiantGapMeta  gm = a.d_ggap_meta[td.gi];
    uint32_t nt       = a.d_gtile_cnt[td.gi];
    uint32_t gap_t0   = a.d_gtile_off[td.gi];
    uint32_t gap_c0   = a.d_tile_cut_off[gap_t0];
    uint32_t gap_c1   = a.d_tile_cut_off[gap_t0 + nt];
    uint32_t total_c  = gap_c1 - gap_c0;
    uint32_t my_c0    = a.d_tile_cut_off[ti] - gap_c0;
    uint32_t my_cnt   = a.d_tile_cut_cnt[ti];
    bool is_last_tile = (td.tidx + 1u == nt);
    uint32_t emit_n   = my_cnt + (is_last_tile ? 1u : 0u);
    uint32_t out_base = a.d_gap_sub_off[td.gid];
    bool parent_clean = (gm.flags & 2u) != 0u;
    bool gbloom_complete = (a.d_num_defs != nullptr && (*a.d_num_defs < a.max_defs));

    for (uint32_t j = tid; j < emit_n; j += 64u) {
        uint32_t k = my_c0 + j;
        uint32_t ss = (k == 0u) ? gm.gs : a.d_flat_cuts[gap_c0 + k - 1u];
        uint32_t se = (k == total_c) ? gm.ge : a.d_flat_cuts[gap_c0 + k];
        uint32_t ls = (k == 0u) ? gm.line0 : pp_vfs_line_at(a.data, a.d_chunk_nl_pre, gm.fbase, ss);
        uint32_t fl = pp_subchunk_classify_flags(a.data, ss, se, parent_clean, gbloom_complete, a.d_gbloom);
        a.d_subchunks[out_base + k] = VfsSubChunk{ss, (se > ss) ? (se - ss) : 0u, ls, fl};
    }
}

// Zero-scan O(1) Pass 1.5: expand raw VFS gaps using Pass-0 pre-split VfsSubChunk table!
struct PpPresplitLookupArgs {
    device const PpChunk*     d_raw_chunks;
    device const uint32_t*    d_gap_sub_cnt;
    device const uint32_t*    d_gap_sub_off;
    device const VfsSubChunk* d_vfs_subchunks;
    device uint32_t*          d_split_cnt;
    device const uint32_t*    d_split_off;
    device PpChunk*           d_out_chunks;
    uint32_t                  num_raw;
    uint32_t                  num_gaps;
};

kernel void k_pp_presplit_count(
    constant PpPresplitLookupArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.d_raw_chunks[rid];
    bool use_pre = (ch.dir_id < a.num_gaps) && (ch.flags & CHK_IN_VFS) && !(ch.flags & CHK_VERBATIM);
    uint32_t sc = use_pre ? a.d_gap_sub_cnt[ch.dir_id] : 1u;
    a.d_split_cnt[rid] = (sc > 0u) ? sc : 1u;
}

kernel void k_pp_presplit_emit(
    constant PpPresplitLookupArgs& a [[buffer(0)]],
    uint rid [[thread_position_in_grid]])
{
    if (rid >= a.num_raw) return;
    PpChunk ch = a.d_raw_chunks[rid];
    uint32_t ob = a.d_split_off[rid];
    bool use_pre = (ch.dir_id < a.num_gaps) && (ch.flags & CHK_IN_VFS) && !(ch.flags & CHK_VERBATIM);
    if (!use_pre) {
        a.d_out_chunks[ob] = ch;
        return;
    }
    uint32_t scnt = a.d_gap_sub_cnt[ch.dir_id];
    if (scnt == 0u) {
        a.d_out_chunks[ob] = ch;
        return;
    }
    uint32_t soff = a.d_gap_sub_off[ch.dir_id];
    for (uint32_t k = 0u; k < scnt; k++) {
        VfsSubChunk sc = a.d_vfs_subchunks[soff + k];
        PpChunk pc = ch;
        pc.gap_off   = sc.src_off;
        pc.gap_len   = sc.src_len;
        pc.base_line = sc.line_start;
        pc.flags     = sc.flags;
        pc.dir_id    = UINT32_MAX;
        a.d_out_chunks[ob + k] = pc;
    }
}

// ============================================================
// Header Cache Validation Helpers (Dependency-Tracked, 100% Sound)
// ============================================================
inline bool hc_bloom_test_dev(device const uint32_t* bloom, uint64_t h) {
    return pp_bloom_test(bloom, h);
}
inline bool hc_bloom_test_tg(threadgroup const uint32_t* bloom, uint64_t h) {
    return pp_bloom_test_tg(bloom, h);
}

inline bool pp_validate_hdr_cache_tg(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    threadgroup const uint32_t* s_bloom,
    thread const PpChunk& ch,
    thread const HdrCacheMeta& m,
    device const HdrCacheDep* all_deps)
{
    if (m.gap_off != ch.gap_off || m.gap_len != ch.gap_len || m.base_line != ch.base_line) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t ep = ch.epoch;
    for (uint32_t k = 0u; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (hc_bloom_test_tg(s_bloom, dep.hash)) {
                uint16_t cur = tm.hash_head[(uint32_t)(dep.hash & PP_HASH_MASK)];
                while (cur != PP_HASH_EMPTY) {
                    PpMacroVer v = tm.vers[cur];
                    if (v.def_epoch <= ep && ep < v.undef_epoch) {
                        if (pool.defs[v.def_id].name_hash == dep.hash) return false;
                    }
                    cur = v.next;
                }
            }
        } else {
            if (!hc_bloom_test_tg(s_bloom, dep.hash)) return false;
            uint16_t cur = tm.hash_head[(uint32_t)(dep.hash & PP_HASH_MASK)];
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                PpMacroVer v = tm.vers[cur];
                if (v.def_epoch <= ep && ep < v.undef_epoch && v.def_id == dep.def_id) {
                    found = true;
                    break;
                }
                cur = v.next;
            }
            if (!found) return false;
        }
    }
    return true;
}

inline bool pp_validate_hdr_cache_dev(
    device const PpTuMem& tm,
    thread const PpSharedPool& pool,
    device const uint32_t* bloom,
    thread const PpChunk& ch,
    thread const HdrCacheMeta& m,
    device const HdrCacheDep* all_deps)
{
    if (m.gap_off != ch.gap_off || m.gap_len != ch.gap_len || m.base_line != ch.base_line) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t ep = ch.epoch;
    for (uint32_t k = 0u; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (hc_bloom_test_dev(bloom, dep.hash)) {
                uint16_t cur = tm.hash_head[(uint32_t)(dep.hash & PP_HASH_MASK)];
                while (cur != PP_HASH_EMPTY) {
                    PpMacroVer v = tm.vers[cur];
                    if (v.def_epoch <= ep && ep < v.undef_epoch) {
                        if (pool.defs[v.def_id].name_hash == dep.hash) return false;
                    }
                    cur = v.next;
                }
            }
        } else {
            if (!hc_bloom_test_dev(bloom, dep.hash)) return false;
            uint16_t cur = tm.hash_head[(uint32_t)(dep.hash & PP_HASH_MASK)];
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                PpMacroVer v = tm.vers[cur];
                if (v.def_epoch <= ep && ep < v.undef_epoch && v.def_id == dep.def_id) {
                    found = true;
                    break;
                }
                cur = v.next;
            }
            if (!found) return false;
        }
    }
    return true;
}

// ============================================================
// Kernel 2A: Cooperative Fast-Resolve (128 thr/TG, 8KB s_bloom, HCACHE + PASSTHROUGH!)
// ============================================================
struct PpFastResolveArgs {
    device const char*        d_vfs_data;
    device const PpTuMem*     d_tumems;
    device const uint32_t*    d_tu_coff;
    device PpChunk*           d_flat_chunks;
    device const VfsMacroDef* d_defs;
    device const PpParamSpan* d_params;
    device const char*        d_vmd_text;
    device const uint32_t*    d_num_defs;
    PpHdrCacheDev             hc;
    device uint32_t*          d_miss_cids;
    device uint32_t*          d_num_misses;
    device uint32_t*          d_stats; // [0]=hc_hits [1]=raw_hits [2]=hc_fills [3]=dlog_ovf [4]=hc_full
    uint32_t                  num_tus;
    uint32_t                  max_defs;
};

kernel void k_pp_fast_resolve(
    constant PpFastResolveArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tu_id [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_bloom[PP_BLOOM_WORDS]; // 8 KB on-chip Bloom!
    if (tu_id >= a.num_tus) return;

    device const PpTuMem& tm = a.d_tumems[tu_id];
    for (uint32_t i = tid; i < PP_BLOOM_WORDS; i += 128u) {
        s_bloom[i] = tm.bloom[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t nd = *a.d_num_defs;
    if (nd > a.max_defs) nd = a.max_defs;
    PpSharedPool pool{a.d_defs, a.d_params, a.d_vmd_text, nd, 0u};

    uint32_t base = a.d_tu_coff[tu_id];
    uint32_t end  = a.d_tu_coff[tu_id + 1u];
    for (uint32_t cid = base + tid; cid < end; cid += 128u) {
        PpChunk ch = a.d_flat_chunks[cid];
        uint32_t slen = ch.gap_len;
        if (slen == 0u) {
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
            a.d_flat_chunks[cid].flags = ch.flags | CHK_PASSTHROUGH;
            continue;
        }
        bool is_vfs   = (ch.flags & CHK_IN_VFS) != 0u;
        bool is_clean = (ch.flags & CHK_CLEAN) != 0u;
        bool is_verb  = (ch.flags & CHK_VERBATIM) != 0u;

        if (is_vfs && (ch.flags & CHK_RAW_SAFE)) {
            a.d_flat_chunks[cid].out_off = ch.gap_off;
            a.d_flat_chunks[cid].out_len = slen;
            a.d_flat_chunks[cid].flags = ch.flags | CHK_PASSTHROUGH;
            if (a.d_stats) atomicAdd(a.d_stats + 1, 1u);
            continue;
        }

        if (is_vfs && is_clean && is_verb) {
            a.d_flat_chunks[cid].out_off = ch.gap_off;
            a.d_flat_chunks[cid].out_len = slen;
            a.d_flat_chunks[cid].flags = ch.flags | CHK_PASSTHROUGH;
            if (a.d_stats) atomicAdd(a.d_stats + 1, 1u);
            continue;
        }

        // Cross-TU dependency-validated header chunk cache probe (4 x 2-way)
        if (a.hc.state && is_vfs && !is_verb) {
            uint32_t b0 = hc_bucket_of(ch.gap_off, ch.gap_len, a.hc.bucket_mask);
            bool hit = false;
            for (uint32_t p = 0u; p < 4u && !hit; p++) {
                uint32_t bbase = ((b0 + p) & a.hc.bucket_mask) * 2u;
                for (uint32_t w = 0u; w < 2u; w++) {
                    uint32_t slot = bbase + w;
                    uint32_t stv = atomic_load_explicit((device atomic_uint*)(a.hc.state + slot), memory_order_relaxed);
                    if (stv == 2u) {
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        HdrCacheMeta m = a.hc.meta[slot];
                        if (m.gap_off == ch.gap_off && m.gap_len == ch.gap_len && m.base_line == ch.base_line &&
                            pp_validate_hdr_cache_tg(tm, pool, s_bloom, ch, m, a.hc.deps)) {
                            a.d_flat_chunks[cid].out_off = m.out_off;
                            a.d_flat_chunks[cid].out_len = m.out_len;
                            a.d_flat_chunks[cid].flags = ch.flags | CHK_HCACHE;
                            if (a.d_stats) atomicAdd(a.d_stats + 0, 1u);
                            hit = true;
                            break;
                        }
                    } else if (stv == 0u) {
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
        }

        if (is_vfs && is_clean && !is_verb) {
            device const char* src = a.d_vfs_data + ch.gap_off;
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
                    if (pp_bloom_test_tg(s_bloom, h) ||
                        (id_l >= 8u && src[id_s] == '_' && src[id_s + 1u] == '_')) {
                        might_expand = true;
                        break;
                    }
                    continue;
                }
                i++;
            }
            if (!might_expand) {
                a.d_flat_chunks[cid].out_off = ch.gap_off;
                a.d_flat_chunks[cid].out_len = slen;
                a.d_flat_chunks[cid].flags = ch.flags | CHK_PASSTHROUGH;
                if (a.d_stats) atomicAdd(a.d_stats + 1, 1u);
                continue;
            }
        }

        uint32_t mpos = atomicAdd(a.d_num_misses, 1u);
        a.d_miss_cids[mpos] = cid;
    }
}

// ============================================================
// Kernel 2A-dedup: Partition misses into unique (fill first) & duplicate chunks
// ============================================================
struct PpDedupArgs {
    device const PpChunk*  d_flat_chunks;
    device const uint32_t* d_miss_cids;
    device uint32_t*       d_dedup_ht; // [65536] zeroed
    device uint32_t*       d_uniq_cids;
    device uint32_t*       d_uniq_cnt;
    device uint32_t*       d_dup_cids;
    device uint32_t*       d_dup_cnt;
    uint32_t               num_misses;
    uint32_t               _pad;
};

kernel void k_pp_dedup_misses(
    constant PpDedupArgs& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= a.num_misses) return;
    uint32_t cid = a.d_miss_cids[idx];
    PpChunk ch = a.d_flat_chunks[cid];
    if ((ch.flags & CHK_IN_VFS) && !(ch.flags & CHK_VERBATIM)) {
        uint32_t slot = hc_bucket_of(ch.gap_off, ch.gap_len, 65535u);
        uint32_t key = (ch.gap_off ^ (ch.gap_len * 2654435761u) ^ (ch.base_line * 40503u)) | 1u;
        uint32_t prev = atomicCAS(a.d_dedup_ht + slot, 0u, key);
        if (prev == key) {
            a.d_dup_cids[atomicAdd(a.d_dup_cnt, 1u)] = cid;
            return;
        }
    }
    a.d_uniq_cids[atomicAdd(a.d_uniq_cnt, 1u)] = cid;
}

// ============================================================
// Kernel 2A-recheck: Re-check duplicate chunks against freshly populated header cache
// ============================================================
struct PpRecheckDupsArgs {
    device const PpTuMem*     d_tumems;
    device PpChunk*           d_flat_chunks;
    device const VfsMacroDef* d_defs;
    device const PpParamSpan* d_params;
    device const char*        d_vmd_text;
    device const uint32_t*    d_num_defs;
    PpHdrCacheDev             hc;
    device const uint32_t*    d_dup_cids;
    device uint32_t*          d_rem_cids;
    device uint32_t*          d_rem_cnt;
    device uint32_t*          d_stats;
    uint32_t                  num_dups;
    uint32_t                  max_defs;
};

kernel void k_pp_recheck_dups(
    constant PpRecheckDupsArgs& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= a.num_dups) return;
    uint32_t cid = a.d_dup_cids[idx];
    PpChunk ch = a.d_flat_chunks[cid];
    device const PpTuMem& tm = a.d_tumems[ch.tu_id];
    uint32_t nd = *a.d_num_defs;
    if (nd > a.max_defs) nd = a.max_defs;
    PpSharedPool pool{a.d_defs, a.d_params, a.d_vmd_text, nd, 0u};

    if (a.hc.state) {
        uint32_t b0 = hc_bucket_of(ch.gap_off, ch.gap_len, a.hc.bucket_mask);
        for (uint32_t p = 0u; p < 4u; p++) {
            uint32_t bbase = ((b0 + p) & a.hc.bucket_mask) * 2u;
            for (uint32_t w = 0u; w < 2u; w++) {
                uint32_t slot = bbase + w;
                uint32_t stv = atomic_load_explicit((device atomic_uint*)(a.hc.state + slot), memory_order_relaxed);
                if (stv == 2u) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    HdrCacheMeta m = a.hc.meta[slot];
                    if (m.gap_off == ch.gap_off && m.gap_len == ch.gap_len && m.base_line == ch.base_line &&
                        pp_validate_hdr_cache_dev(tm, pool, tm.bloom, ch, m, a.hc.deps)) {
                        a.d_flat_chunks[cid].out_off = m.out_off;
                        a.d_flat_chunks[cid].out_len = m.out_len;
                        a.d_flat_chunks[cid].flags = ch.flags | CHK_HCACHE;
                        if (a.d_stats) atomicAdd(a.d_stats + 0, 1u);
                        return;
                    }
                } else if (stv == 0u) {
                    p = 4u; break;
                }
            }
        }
    }
    a.d_rem_cids[atomicAdd(a.d_rem_cnt, 1u)] = cid;
}

// ============================================================
// Kernel 2A-sort: 2-pass GPU TU-grouper for L2/SLC locality in k_pp_expand_chunks
// ============================================================
struct PpTuSortArgs {
    device const PpChunk*  d_flat_chunks;
    device const uint32_t* d_cids;
    device uint32_t*       d_tu_cnt;
    device const uint32_t* d_tu_off;
    device uint32_t*       d_tu_pos;
    device uint32_t*       d_sorted_cids;
    uint32_t               num_cids;
    uint32_t               _pad;
};

kernel void k_pp_count_tu_misses(
    constant PpTuSortArgs& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= a.num_cids) return;
    uint32_t tu = a.d_flat_chunks[a.d_cids[idx]].tu_id;
    atomicAdd(a.d_tu_cnt + tu, 1u);
}

kernel void k_pp_scatter_tu_misses(
    constant PpTuSortArgs& a [[buffer(0)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= a.num_cids) return;
    uint32_t cid = a.d_cids[idx];
    uint32_t tu = a.d_flat_chunks[cid].tu_id;
    uint32_t dst = a.d_tu_off[tu] + atomicAdd(a.d_tu_pos + tu, 1u);
    a.d_sorted_cids[dst] = cid;
}

// ============================================================
// Kernel 2B: High-Occupancy Chunk Macro Expander (uniform wid, staticTG=0, TU-sorted, hc fill!)
// ============================================================
struct PpPass2Args {
    GpuVfs                    vfs;
    device const PpTuMem*     d_tumems;
    device PpChunk*           d_flat_chunks;
    device PpWorkerScratch*   d_ws;
    device char*              d_stage_buf;
    device uint32_t*          d_stage_bump_16; // in 16-byte units!
    device uint32_t*          d_next_chunk;
    device const VfsMacroDef* d_defs;
    device const PpParamSpan* d_params;
    device const char*        d_vmd_text;
    device const uint32_t*    d_num_defs;
    device const uint32_t*    d_work_cids;     // TU-sorted miss cids
    device PpCallCache*       d_ccache_all;    // per-worker macro call cache
    device char*              d_cc_text_all;   // per-worker 32KB call cache text pool
    PpHdrCacheDev             hc;
    device uint32_t*          d_stats;
    uint32_t                  num_work;
    uint32_t                  stage_cap_16;
    uint32_t                  max_defs;
    uint32_t                  _pad;
};

kernel void k_pp_expand_chunks(
    constant PpPass2Args& a [[buffer(0)]],
    uint wid [[threadgroup_position_in_grid]])
{
    threadgroup PpExpFrame s_stk[PP_HOT_STK_CAP];   // 32 * 92B = 2,944B (<< 16 KB!)
    threadgroup PpCcRec    s_cc_recs[PP_CC_REC_CAP]; // 8 * 80B = 640B

    device PpWorkerScratch& ws = a.d_ws[wid];
    device PpCallCache* my_cc = a.d_ccache_all ? (a.d_ccache_all + wid) : nullptr;
    device char* my_cc_text = a.d_cc_text_all ? (a.d_cc_text_all + (size_t)wid * PP_CCACHE_TEXT_CAP) : nullptr;
    uint32_t nd = *a.d_num_defs;
    if (nd > a.max_defs) nd = a.max_defs;
    PpSharedPool pool{a.d_defs, a.d_params, a.d_vmd_text, nd, 0u};

    while (true) {
        uint32_t mi = atomicAdd(a.d_next_chunk, 1u);
        if (mi >= a.num_work) break;

        uint32_t cid = a.d_work_cids ? a.d_work_cids[mi] : mi;
        PpChunk ch = a.d_flat_chunks[cid];
        if (ch.flags & (CHK_PASSTHROUGH | CHK_HCACHE)) continue;
        device const PpTuMem& tm = a.d_tumems[ch.tu_id];

        uint32_t slen = ch.gap_len;
        if (slen == 0u) {
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
            continue;
        }
        bool is_vfs   = (ch.flags & CHK_IN_VFS) != 0u;
        bool is_clean = (ch.flags & CHK_CLEAN) != 0u;
        bool is_verb  = (ch.flags & CHK_VERBATIM) != 0u;

        // Re-check header cache & optionally claim an empty slot to populate
        bool claim_fill = false;
        uint32_t fill_slot = UINT32_MAX;
        if (a.hc.state && is_vfs && !is_verb) {
            uint32_t b0 = hc_bucket_of(ch.gap_off, ch.gap_len, a.hc.bucket_mask);
            bool hit = false;
            bool saw_busy = false;
            int same_key_ready = 0;
            uint32_t first_empty = UINT32_MAX;
            for (uint32_t p = 0u; p < 4u && !hit; p++) {
                uint32_t bbase = ((b0 + p) & a.hc.bucket_mask) * 2u;
                for (uint32_t w = 0u; w < 2u; w++) {
                    uint32_t slot = bbase + w;
                    uint32_t stv = atomic_load_explicit((device atomic_uint*)(a.hc.state + slot), memory_order_relaxed);
                    if (stv == 2u) {
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        HdrCacheMeta m = a.hc.meta[slot];
                        if (m.gap_off == ch.gap_off && m.gap_len == ch.gap_len && m.base_line == ch.base_line) {
                            if (pp_validate_hdr_cache_dev(tm, pool, tm.bloom, ch, m, a.hc.deps)) {
                                a.d_flat_chunks[cid].out_off = m.out_off;
                                a.d_flat_chunks[cid].out_len = m.out_len;
                                a.d_flat_chunks[cid].flags = ch.flags | CHK_HCACHE;
                                if (a.d_stats) atomicAdd(a.d_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                            same_key_ready++;
                        }
                    } else if (stv == 1u) {
                        saw_busy = true;
                    } else if (stv == 0u) {
                        if (first_empty == UINT32_MAX) first_empty = slot;
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
            if (!saw_busy && same_key_ready < 4 && first_empty != UINT32_MAX && ws.dlog) {
                if (atomicCAS(a.hc.state + first_empty, 0u, 1u) == 0u) {
                    claim_fill = true;
                    fill_slot = first_empty;
                }
            }
        }

        device PpDepLog* dlog = claim_fill ? ws.dlog : nullptr;
        if (dlog) dlog->reset();

        device const char* src = nullptr;
        if (is_vfs) {
            if (is_clean) {
                src = a.vfs.d_data + ch.gap_off;
            } else {
                slen = pp_clean_gap_preserve_nl(a.vfs.d_data + ch.gap_off, ch.gap_len, ws.clean_buf, ws.clean_cap);
                src = ws.clean_buf;
            }
        } else {
            src = tm.gap_buf + ch.gap_off;
        }
        if (slen == 0u) {
            if (claim_fill) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomicExch(a.hc.state + fill_slot, 3u);
            }
            a.d_flat_chunks[cid].out_off = 0u;
            a.d_flat_chunks[cid].out_len = 0u;
            continue;
        }

        uint32_t elen = 0u;
        device const char* final_ptr = src;
        if (is_verb) {
            elen = slen;
            final_ptr = src;
        } else {
            bool might_expand = (is_vfs && is_clean);
            if (!might_expand) {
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
                        } else if (dlog && a.hc.global_bloom && pp_gbloom_test(a.hc.global_bloom, h)) {
                            dlog->record(h, UINT32_MAX);
                        }
                        continue;
                    }
                    i++;
                }
            }
            if (!might_expand) {
                elen = slen;
                final_ptr = src;
            } else {
                if (my_cc) {
                    uint32_t ns = my_cc->seq + 1u;
                    if (ns == 0u) {
                        for (uint32_t q = 0u; q < PP_CCACHE_SIZE; q++) my_cc->entries[q].tag = 0u;
                        ns = 1u;
                    }
                    my_cc->seq = ns;
                    my_cc->text_pos = 0u;
                }
                GpuVfs local_vfs = a.vfs;
                elen = pp_expand_iterative(
                    tm, pool, local_vfs, src, slen, ch.epoch, ch.base_line, ch.file_id,
                    false, ws, ws.out_buf, ws.out_cap, dlog, a.hc.global_bloom,
                    true, s_stk, my_cc, my_cc_text, s_cc_recs);
                final_ptr = ws.out_buf;
            }
        }

        // Populate header cache directly (skipping d_stage_buf copy when cached!)
        if (claim_fill) {
            bool ok = (!dlog->overflow && elen > 0u && elen <= 1048576u);
            if (ok) {
                uint32_t h_units = (elen + 15u) >> 4;
                if (h_units == 0u) h_units = 1u;
                uint32_t h_off16 = atomicAdd(a.hc.buf_bump_16, h_units);
                uint32_t d_off   = (dlog->cnt > 0u) ? atomicAdd(a.hc.deps_bump, dlog->cnt) : 0u;
                if (h_off16 + h_units <= a.hc.buf_cap_16 && d_off + dlog->cnt <= a.hc.deps_cap) {
                    uint32_t h_byte_off = h_off16 << 4;
                    device char* dst = a.hc.buf + h_byte_off;
                    if ((((uintptr_t)final_ptr) & 3u) == 0u) {
                        device const uint32_t* s32 = (device const uint32_t*)final_ptr;
                        device uint32_t* d32 = (device uint32_t*)dst;
                        uint32_t nw = elen >> 2;
                        for (uint32_t i = 0u; i < nw; i++) d32[i] = s32[i];
                        for (uint32_t i = nw << 2; i < elen; i++) dst[i] = final_ptr[i];
                    } else {
                        for (uint32_t i = 0u; i < elen; i++) dst[i] = final_ptr[i];
                    }
                    for (uint32_t k = 0u; k < dlog->cnt; k++) {
                        a.hc.deps[d_off + k] = HdrCacheDep{dlog->hash[k], dlog->def_id[k], 0u};
                    }
                    a.hc.meta[fill_slot] = HdrCacheMeta{
                        h_byte_off, elen, ch.gap_off, ch.gap_len, ch.base_line,
                        d_off, (uint16_t)dlog->cnt, 0u, 0u
                    };
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    atomicExch(a.hc.state + fill_slot, 2u);
                    if (a.d_stats) atomicAdd(a.d_stats + 2, 1u);
                    a.d_flat_chunks[cid].out_off = h_byte_off;
                    a.d_flat_chunks[cid].out_len = elen;
                    a.d_flat_chunks[cid].flags = ch.flags | CHK_HCACHE;
                    continue;
                }
                if (a.d_stats) atomicAdd(a.d_stats + 4, 1u);
            } else if (a.d_stats && dlog->overflow) {
                atomicAdd(a.d_stats + 3, 1u);
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomicExch(a.hc.state + fill_slot, 3u);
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
    device const char*     d_vfs_data;
    device const char*     d_hcache_buf;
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
    device const char* src = (ch.flags & CHK_HCACHE)
        ? (a.d_hcache_buf + ch.out_off)
        : ((ch.flags & CHK_PASSTHROUGH)
            ? (a.d_vfs_data + ch.out_off)
            : (a.d_stage_buf + ch.out_off));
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
