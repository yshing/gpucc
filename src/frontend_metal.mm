#include "compiler_api.hpp"
#include "metal_runtime.h"
#include "metal_primitives.h"
#include <algorithm>
#include <vector>
#include <cstring>
#include <cstdio>
#include <chrono>

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Host mirrors of Metal shader POD structs (sizes must match byte-for-byte!)
static constexpr uint32_t PP_BLOOM_WORDS    = 2048u;
static constexpr uint32_t PP_GBLOOM_WORDS   = 16384u;
static constexpr uint32_t PP_HASH_CAP       = 8192u;
static constexpr uint32_t PP_MAX_INC_DEPTH  = 32u;
static constexpr uint32_t PP_MAX_IF_DEPTH   = 128u;
static constexpr uint32_t PP_MAX_PARAMS     = 64u;
static constexpr uint32_t PP_MAX_HIDESET    = 16u;
static constexpr uint32_t PP_MAX_EXP_FRAMES = 32u;
static constexpr uint32_t VFS_DFA_CHUNK     = 256u;
static constexpr uint32_t PP_GIANT_MAX_SPLITS = 64u;
static constexpr uint32_t PP_MAX_GIANT_CHUNKS = 512u;
static constexpr uint32_t PP_MAX_LARGE_GAPS   = 1024u;
static constexpr uint32_t PP_MAX_PREDEFS      = 2048u;
static constexpr uint32_t PP_GIANT_TILE_BYTES = 32768u;
static constexpr uint32_t PP_MAX_TILE_CUTS    = 128u;
static constexpr uint32_t PP_CCACHE_SIZE      = 128u;
static constexpr uint32_t PP_CCACHE_TEXT_CAP  = 32768u;
static constexpr uint32_t LEX_CHUNK         = 32u;
static constexpr uint32_t LEX_BLOCK         = 128u;
static constexpr uint32_t IDX_THREADS       = 256u;
static constexpr uint32_t IDX_EPT           = 16u;
static constexpr uint32_t IDX_TILE          = IDX_THREADS * IDX_EPT;

struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t body_off;
    uint32_t body_len;
    uint32_t param_off;
    int16_t  num_params;
    uint8_t  flags;
    uint8_t  _pad;
    uint32_t _pad2;
    uint32_t _pad3;
};
static_assert(sizeof(VfsMacroDef) == 48, "VfsMacroDef size mismatch");

struct PpMacroVer {
    uint32_t def_id;
    uint32_t def_epoch;
    uint32_t undef_epoch;
    uint16_t next;
    uint16_t _pad;
};
static_assert(sizeof(PpMacroVer) == 16, "PpMacroVer size mismatch");

struct GiantSplitRec {
    uint32_t off;
    uint32_t line;
};
static_assert(sizeof(GiantSplitRec) == 8, "GiantSplitRec size mismatch");

struct PpParamSpan {
    uint32_t off;
    uint32_t len;
    uint64_t hash;
};

struct PpChunk {
    uint32_t tu_id;
    uint32_t gap_off;
    uint32_t gap_len;
    uint32_t epoch;
    uint32_t base_line;
    uint32_t file_id;
    uint32_t out_off;
    uint32_t out_len;
    uint32_t flags;
    uint32_t dir_id;
};
static_assert(sizeof(PpChunk) == 40, "PpChunk size mismatch");

struct VfsSubChunk {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t flags;
};
static_assert(sizeof(VfsSubChunk) == 16, "VfsSubChunk size mismatch");

struct GiantTileDesc {
    uint32_t gi;
    uint32_t gid;
    uint32_t tidx;
    uint32_t ts;
    uint32_t te;
};
static_assert(sizeof(GiantTileDesc) == 20, "GiantTileDesc size mismatch");

struct GiantTileScan {
    int32_t  uc;
    int32_t  uo;
    uint32_t flags;
};
static_assert(sizeof(GiantTileScan) == 12, "GiantTileScan size mismatch");

struct GiantGapMeta {
    uint32_t gs;
    uint32_t ge;
    uint32_t line0;
    uint32_t fbase;
    uint32_t target;
    uint32_t flags;
};
static_assert(sizeof(GiantGapMeta) == 24, "GiantGapMeta size mismatch");

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4];
    uint32_t def_id;
    uint32_t arg_len;
    uint32_t out_off;
    uint32_t out_len;
    uint32_t tag;
    uint32_t _pad;
};
static_assert(sizeof(PpCallCacheEntry) == 72, "PpCallCacheEntry size mismatch");

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};
static_assert(sizeof(PpCallCache) == 9224, "PpCallCache size mismatch");

struct VfsDirEntry {
    uint64_t arg_hash;
    uint32_t global_start;
    uint32_t global_hash;
    uint32_t global_end;
    uint32_t global_nl;
    uint32_t end_global_nl;
    uint32_t skip_next;
    uint32_t skip_endif;
    uint32_t arg_off;
    uint32_t arg_len;
    uint32_t macro_def_id;
    int32_t  resolved_fid;
    uint8_t  kind;
    uint8_t  gap_flags;
    int16_t  paren_delta;
    uint8_t  expr_clean;
    uint8_t  _pad3[7];
};
static_assert(sizeof(VfsDirEntry) == 64, "VfsDirEntry size mismatch");

struct VfsFileIndex {
    uint32_t dir_start;
    uint32_t dir_count;
    uint32_t base_nl;
    uint32_t _pad;
};
static_assert(sizeof(VfsFileIndex) == 16, "VfsFileIndex size mismatch");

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
static_assert(sizeof(PpIncFrame) == 32, "PpIncFrame size mismatch");

struct PpIfFrame {
    uint8_t parent_active;
    uint8_t cur_active;
    uint8_t taken;
    uint8_t saw_else;
};

struct PpTuMem {
    PpMacroVer*  vers;
    uint32_t     max_vers;
    uint16_t*    hash_head;
    uint32_t*    bloom;
    uint32_t*    once_bits;
    uint32_t     once_words;
    char*        gap_buf;
    uint32_t     gap_cap;
    PpChunk*     chunks;
    uint32_t     max_chunks;
    PpIncFrame*  inc_stk;
    PpIfFrame*   if_stk;
    char*        line_buf;
    uint32_t     line_cap;
    char*        tmp_buf;
    uint32_t     tmp_cap;
    uint32_t     num_vers;
    uint32_t     gap_pos;
    uint32_t     num_chunks;
    uint32_t     epoch;
    uint32_t     counter;
    int32_t      err_code;
    uint32_t     _pad;
};

struct PpExpFrame {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t pos;
    uint32_t hides[PP_MAX_HIDESET];
    uint8_t  num_hides;
    uint8_t  mode;
    uint8_t  _pad[2];
    uint32_t arg_out_start;
    uint32_t arg_out_pos;
    int32_t  call_idx;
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
    uint32_t arg_offs[PP_MAX_PARAMS * 2];
    uint32_t arg_exp_offs[PP_MAX_PARAMS * 2];
    uint8_t  arg_need_exp[PP_MAX_PARAMS];
};

static constexpr uint32_t PP_MAX_CACHE_DEPS = 256u;
static constexpr uint32_t HC_BUCKETS        = 65536u;
static constexpr uint32_t HC_SLOTS          = HC_BUCKETS * 2u;
static constexpr uint32_t HC_DEPS_CAP       = 2u * 1024u * 1024u;
static constexpr uint32_t HC_BUF_CAP_16     = (128u * 1024u * 1024u) >> 4;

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
static_assert(sizeof(HdrCacheMeta) == 32, "HdrCacheMeta size mismatch");

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;
    uint32_t _pad;
};
static_assert(sizeof(HdrCacheDep) == 16, "HdrCacheDep size mismatch");

struct PpHdrCacheDev {
    uint32_t*       state;
    HdrCacheMeta*   meta;
    HdrCacheDep*    deps;
    uint32_t*       deps_bump;
    uint32_t        deps_cap;
    uint32_t        _pad0;
    char*           buf;
    uint32_t*       buf_bump_16;
    uint32_t        buf_cap_16;
    uint32_t        bucket_mask;
    const uint32_t* global_bloom;
};
static_assert(sizeof(PpHdrCacheDev) == 72, "PpHdrCacheDev size mismatch");

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    uint16_t htab[512];
    uint32_t cnt;
    uint32_t overflow;
};
static_assert(sizeof(PpDepLog) == 4104, "PpDepLog size mismatch");

struct PpWorkerScratch {
    char*          work_buf;
    uint32_t       work_cap;
    char*          out_buf;
    uint32_t       out_cap;
    char*          clean_buf;
    uint32_t       clean_cap;
    PpExpFrame*    frames;
    PpPendingCall* calls;
    PpDepLog*      dlog;
    uint32_t       counter;
    uint32_t       _pad_ws;
};

// ============================================================
// Kernel Arg Structs (must match .metal files identically!)
// ============================================================
struct VfsDfaReduceArgs {
    const char* data;
    uint64_t*   chunk_trans;
    uint32_t*   chunk_nl;
    uint32_t    n;
    uint32_t    num_chunks;
};

struct VfsDirCountArgs {
    const char*     data;
    const uint64_t* chunk_dfa_pre;
    uint32_t*       chunk_dcnt;
    uint8_t*        chunk_st_out;
    uint32_t        n;
    uint32_t        num_chunks;
};

struct VfsDirEmitArgs {
    const char*     data;
    const uint32_t* chunk_nl_pre;
    const uint8_t*  chunk_st;
    const uint32_t* chunk_dcnt;
    const uint32_t* chunk_doff;
    VfsDirEntry*    out_dirs;
    uint32_t        n;
    uint32_t        num_chunks;
};

struct VfsBuildFileIndexArgs {
    const char*         data;
    const VfsFileEntry* files;
    const uint32_t*     chunk_nl_pre;
    const VfsDirEntry*  raw_dirs;
    uint32_t*           file_raw_lo;
    uint32_t*           file_dir_cnt;
    uint32_t*           file_base_nl;
    uint32_t            num_files;
    uint32_t            total_raw_dirs;
};

struct VfsFinalizeFileDirsArgs {
    const VfsFileEntry* files;
    const VfsDirEntry*  raw_dirs;
    const uint32_t*     file_raw_lo;
    const uint32_t*     file_dir_cnt;
    const uint32_t*     file_dir_off;
    const uint32_t*     file_base_nl;
    VfsDirEntry*        dirs;
    uint32_t*           dir_gap_start;
    int32_t*            dir_fid;
    VfsFileIndex*       file_index;
    uint32_t            num_files;
    uint32_t            _pad;
};

struct VfsPredecodeArgs {
    GpuVfs         vfs;
    VfsDirEntry*   d_dirs;
    const int32_t* d_dir_fid;
    VfsMacroDef*   d_defs;
    uint32_t*      d_num_defs;
    PpParamSpan*   d_params;
    uint32_t*      d_num_params;
    char*          d_text;
    uint32_t*      d_text_used;
    uint32_t*      d_gbloom;
    uint32_t       total_dirs;
    uint32_t       max_defs;
    uint32_t       max_params;
    uint32_t       max_text;
};

struct VfsParsePredefsArgs {
    const char*  d_predefs;
    VfsMacroDef* d_defs;
    uint32_t*    d_num_defs;
    PpParamSpan* d_params;
    uint32_t*    d_num_params;
    char*        d_text;
    uint32_t*    d_text_used;
    uint32_t*    d_gbloom;
    uint32_t*    d_predef_ids;
    uint32_t*    d_num_predefs;
    uint32_t     predefs_len;
    uint32_t     max_defs;
    uint32_t     max_params;
    uint32_t     max_text;
    uint32_t     max_predefs;
    uint32_t     _pad;
};

struct VfsClassifyMacrosArgs {
    VfsMacroDef*    d_defs;
    const uint32_t* d_num_defs;
    const char*     d_text;
    const uint32_t* d_gbloom;
    uint32_t        max_defs;
    uint32_t        _pad;
};

struct VfsClassifyGapsArgs {
    const char*     data;
    const uint32_t* dir_gap_start;
    const uint8_t*  chunk_st;
    VfsDirEntry*    dirs;
    uint32_t*       large_gaps;
    uint32_t*       num_large;
    uint32_t        total_dirs;
    uint32_t        max_large;
};

struct PpSplitArgs {
    const char*     data;
    const uint8_t*  chunk_st;
    const PpChunk*  raw_chunks;
    uint32_t*       split_cnt;
    const uint32_t* split_off;
    PpChunk*        out_chunks;
    uint32_t*       giant_rids;
    uint32_t*       raw_giant_idx;
    uint32_t*       num_giants;
    GiantSplitRec*  giant_splits;
    uint32_t        num_raw;
    uint32_t        max_giants;
};

struct VfsPresplitArgs {
    const char*         data;
    const VfsDirEntry*  d_dirs;
    const uint32_t*     d_dir_gap_start;
    const int32_t*      d_dir_fid;
    const VfsFileIndex* d_file_index;
    const uint8_t*      d_chunk_st;
    const uint32_t*     d_chunk_nl_pre;
    const uint32_t*     d_gbloom;
    const uint32_t*     d_num_defs;
    uint32_t*           d_gap_sub_cnt;
    const uint32_t*     d_gap_sub_off;
    uint32_t*           d_giant_gids;
    uint32_t*           d_num_giants;
    VfsSubChunk*        d_subchunks;
    uint32_t            num_gaps;
    uint32_t            max_defs;
};

struct VfsGiantArgs {
    const char*         data;
    const VfsDirEntry*  d_dirs;
    const uint32_t*     d_dir_gap_start;
    const int32_t*      d_dir_fid;
    const VfsFileIndex* d_file_index;
    const uint8_t*      d_chunk_st;
    const uint32_t*     d_chunk_nl_pre;
    const uint32_t*     d_gbloom;
    const uint32_t*     d_num_defs;
    const uint32_t*     d_giant_gids;
    uint32_t*           d_gtile_cnt;
    const uint32_t*     d_gtile_off;
    GiantGapMeta*       d_ggap_meta;
    GiantTileDesc*      d_tiles;
    GiantTileScan*      d_scans;
    int32_t*            d_tile_pbal;
    uint32_t*           d_tile_cut_cnt;
    const uint32_t*     d_tile_cut_off;
    uint32_t*           d_tile_cuts;
    uint32_t*           d_flat_cuts;
    uint32_t*           d_gap_sub_cnt;
    const uint32_t*     d_gap_sub_off;
    VfsSubChunk*        d_subchunks;
    uint32_t            num_giants;
    uint32_t            num_tiles;
    uint32_t            max_defs;
    uint32_t            _pad;
};

struct PpPresplitLookupArgs {
    const PpChunk*     d_raw_chunks;
    const uint32_t*    d_gap_sub_cnt;
    const uint32_t*    d_gap_sub_off;
    const VfsSubChunk* d_vfs_subchunks;
    uint32_t*          d_split_cnt;
    const uint32_t*    d_split_off;
    PpChunk*           d_out_chunks;
    uint32_t           num_raw;
    uint32_t           num_gaps;
};

struct PpPass1Args {
    GpuVfs              vfs;
    TuDesc*             d_tus;
    PpTuMem*            d_tumems;
    PpWorkerScratch*    d_ws;
    const VfsDirEntry*  d_dirs;
    const VfsFileIndex* d_file_index;
    const VfsMacroDef*  d_defs;
    const PpParamSpan*  d_params;
    const char*         d_vmd_text;
    const uint32_t*     d_num_defs;
    const uint32_t*     d_predef_ids;
    const uint32_t*     d_num_predefs;
    const PpTuMem*      d_pch_tumems;
    const int8_t*       d_tu_pch_id;
    uint32_t            num_tus;
    uint32_t            max_defs;
};

struct PpSavePchArgs {
    const PpTuMem* d_src_tumems;
    PpTuMem*       d_pch_tumems;
    uint32_t       num_pchs;
    uint32_t       _pad;
};

struct MetalPpCache {
    bool          pass0_valid    = false;
    const char*   vfs_data_ptr   = nullptr;
    uint32_t      vfs_data_size  = 0u;
    uint32_t      vfs_num_files  = 0u;
    uint32_t      total_raw_dirs = 0u;
    uint32_t      total_dirs     = 0u;
    uint32_t      max_defs       = 0u;
    VfsDirEntry*  d_dirs         = nullptr;
    VfsFileIndex* d_file_index   = nullptr;
    VfsMacroDef*  d_defs         = nullptr;
    PpParamSpan*  d_vparams      = nullptr;
    char*         d_vmd_text     = nullptr;
    uint32_t*     d_predef_ids   = nullptr;
    uint32_t*     d_pool_cnt     = nullptr;
    uint8_t*      d_v_st         = nullptr;
    uint32_t*     d_gbloom       = nullptr;

    uint32_t      num_vfs_gaps    = 0u;
    uint32_t*     d_gap_sub_cnt   = nullptr;
    uint32_t*     d_gap_sub_off   = nullptr;
    VfsSubChunk*  d_vfs_subchunks = nullptr;

    uint32_t*     d_hc_state     = nullptr;
    HdrCacheMeta* d_hc_meta      = nullptr;
    HdrCacheDep*  d_hc_deps      = nullptr;
    char*         d_hc_buf       = nullptr;
    uint32_t*     d_hc_bumps     = nullptr; // [0]=buf_bump_16 [1]=deps_bump

    uint32_t      num_pch_states = 0u;
    uint32_t      pch_once_words = 0u;
    uint32_t      pch_max_vers   = 0u;
    PpMacroVer*   d_pch_vers     = nullptr;
    uint16_t*     d_pch_hash     = nullptr;
    uint32_t*     d_pch_bloom    = nullptr;
    uint32_t*     d_pch_once     = nullptr;
    PpTuMem*      d_pch_tumems   = nullptr;

    PpHdrCacheDev hc_dev() const {
        return PpHdrCacheDev{
            d_hc_state, d_hc_meta, d_hc_deps,
            d_hc_bumps ? (d_hc_bumps + 1) : nullptr, HC_DEPS_CAP, 0u,
            d_hc_buf,
            d_hc_bumps ? (d_hc_bumps + 0) : nullptr, HC_BUF_CAP_16,
            HC_BUCKETS - 1u,
            d_gbloom
        };
    }

    void clear_pchs() {
        if (d_pch_vers)   { metal_free(d_pch_vers);   d_pch_vers   = nullptr; }
        if (d_pch_hash)   { metal_free(d_pch_hash);   d_pch_hash   = nullptr; }
        if (d_pch_bloom)  { metal_free(d_pch_bloom);  d_pch_bloom  = nullptr; }
        if (d_pch_once)   { metal_free(d_pch_once);   d_pch_once   = nullptr; }
        if (d_pch_tumems) { metal_free(d_pch_tumems); d_pch_tumems = nullptr; }
        num_pch_states = 0u;
        pch_once_words = 0u;
        pch_max_vers   = 0u;
    }

    void invalidate() {
        clear_pchs();
        if (d_dirs)       { metal_free(d_dirs);       d_dirs       = nullptr; }
        if (d_file_index) { metal_free(d_file_index); d_file_index = nullptr; }
        if (d_defs)       { metal_free(d_defs);       d_defs       = nullptr; }
        if (d_vparams)    { metal_free(d_vparams);    d_vparams    = nullptr; }
        if (d_vmd_text)   { metal_free(d_vmd_text);   d_vmd_text   = nullptr; }
        if (d_predef_ids) { metal_free(d_predef_ids); d_predef_ids = nullptr; }
        if (d_pool_cnt)   { metal_free(d_pool_cnt);   d_pool_cnt   = nullptr; }
        if (d_v_st)       { metal_free(d_v_st);       d_v_st       = nullptr; }
        if (d_gbloom)     { metal_free(d_gbloom);     d_gbloom     = nullptr; }
        if (d_gap_sub_cnt)   { metal_free(d_gap_sub_cnt);   d_gap_sub_cnt   = nullptr; }
        if (d_gap_sub_off)   { metal_free(d_gap_sub_off);   d_gap_sub_off   = nullptr; }
        if (d_vfs_subchunks) { metal_free(d_vfs_subchunks); d_vfs_subchunks = nullptr; }
        num_vfs_gaps = 0u;
        if (d_hc_state)   { metal_free(d_hc_state);   d_hc_state   = nullptr; }
        if (d_hc_meta)    { metal_free(d_hc_meta);    d_hc_meta    = nullptr; }
        if (d_hc_deps)    { metal_free(d_hc_deps);    d_hc_deps    = nullptr; }
        if (d_hc_buf)     { metal_free(d_hc_buf);     d_hc_buf     = nullptr; }
        if (d_hc_bumps)   { metal_free(d_hc_bumps);   d_hc_bumps   = nullptr; }
        pass0_valid    = false;
        vfs_data_ptr   = nullptr;
        vfs_data_size  = 0u;
        vfs_num_files  = 0u;
        total_raw_dirs = 0u;
        total_dirs     = 0u;
        max_defs       = 0u;
    }
};

static MetalPpCache g_pp_cache;

static void ensure_metal_pp_pass0(const GpuVfs& vfs, double& p0_ms) {
    if (g_pp_cache.pass0_valid &&
        g_pp_cache.vfs_data_ptr  == vfs.d_data &&
        g_pp_cache.vfs_data_size == vfs.data_size &&
        g_pp_cache.vfs_num_files == vfs.num_files) {
        p0_ms = 0.0;
        return;
    }
    g_pp_cache.invalidate();

    const uint32_t vfs_n = vfs.data_size;
    const uint32_t vfs_chunks = std::max(1u, (vfs_n + VFS_DFA_CHUNK - 1u) / VFS_DFA_CHUNK);
    const uint32_t vfs_bgrid = (vfs_chunks + 63u) / 64u;

    uint64_t* d_v_trans   = nullptr;
    uint64_t* d_v_dfapre  = nullptr;
    uint32_t* d_v_nl      = nullptr;
    uint32_t* d_v_nlpre   = nullptr;
    uint32_t* d_v_dcnt    = nullptr;
    uint32_t* d_v_doff    = nullptr;
    uint8_t*  d_v_st      = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_v_trans,  (size_t)vfs_chunks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_dfapre, (size_t)vfs_chunks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_nl,     (size_t)(vfs_chunks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_nlpre,  (size_t)(vfs_chunks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_dcnt,   (size_t)(vfs_chunks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_doff,   (size_t)(vfs_chunks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_v_st,     (size_t)vfs_chunks));
    METAL_CHECK(metal_memset(d_v_nl + vfs_chunks, 0, sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_v_dcnt + vfs_chunks, 0, sizeof(uint32_t)));

    double tp0 = now_ms();
    VfsDfaReduceArgs vda{vfs.d_data, d_v_trans, d_v_nl, vfs_n, vfs_chunks};
    METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_dfa_reduce", vfs_bgrid, 64u, vda));
    metal_exclusive_scan_dfa(d_v_trans, d_v_dfapre, vfs_chunks);
    metal_exclusive_sum_u32(d_v_nl, d_v_nlpre, vfs_chunks + 1u);

    VfsDirCountArgs vca{vfs.d_data, d_v_dfapre, d_v_dcnt, d_v_st, vfs_n, vfs_chunks};
    METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_dir_count", vfs_bgrid, 64u, vca));
    metal_exclusive_sum_u32(d_v_dcnt, d_v_doff, vfs_chunks + 1u);

    uint32_t total_raw_dirs = 0u;
    METAL_CHECK(metal_memcpy(&total_raw_dirs, d_v_doff + vfs_chunks, sizeof(uint32_t), metalMemcpyDeviceToHost));

    VfsDirEntry* d_raw_dirs = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_raw_dirs, (size_t)std::max(1u, total_raw_dirs) * sizeof(VfsDirEntry)));
    if (total_raw_dirs > 0u) {
        uint32_t egrid = (vfs_chunks + 127u) / 128u;
        VfsDirEmitArgs vea{vfs.d_data, d_v_nlpre, d_v_st, d_v_dcnt, d_v_doff, d_raw_dirs, vfs_n, vfs_chunks};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_dir_emit", egrid, 128u, vea));
    }

    const uint32_t nfiles = std::max(1u, vfs.num_files);
    uint32_t* d_f_raw_lo  = nullptr;
    uint32_t* d_f_dir_cnt = nullptr;
    uint32_t* d_f_dir_off = nullptr;
    uint32_t* d_f_base_nl = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_f_raw_lo,  (size_t)nfiles * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_f_dir_cnt, (size_t)(nfiles + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_f_dir_off, (size_t)(nfiles + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_f_base_nl, (size_t)nfiles * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_f_dir_cnt + vfs.num_files, 0, sizeof(uint32_t)));

    if (vfs.num_files > 0u) {
        uint32_t fgrid = (vfs.num_files + 63u) / 64u;
        VfsBuildFileIndexArgs bia{vfs.d_data, vfs.d_files, d_v_nlpre, d_raw_dirs, d_f_raw_lo, d_f_dir_cnt, d_f_base_nl, vfs.num_files, total_raw_dirs};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_build_file_index", fgrid, 64u, bia));
    }
    metal_exclusive_sum_u32(d_f_dir_cnt, d_f_dir_off, vfs.num_files + 1u);

    uint32_t total_dirs = 0u;
    METAL_CHECK(metal_memcpy(&total_dirs, d_f_dir_off + vfs.num_files, sizeof(uint32_t), metalMemcpyDeviceToHost));

    VfsDirEntry*  d_dirs          = nullptr;
    uint32_t*     d_dir_gap_start = nullptr;
    int32_t*      d_dir_fid       = nullptr;
    VfsFileIndex* d_file_index    = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_dirs,          (size_t)std::max(1u, total_dirs) * sizeof(VfsDirEntry)));
    METAL_CHECK(metal_malloc_typed(&d_dir_gap_start, (size_t)std::max(1u, total_dirs) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_dir_fid,       (size_t)std::max(1u, total_dirs) * sizeof(int32_t)));
    METAL_CHECK(metal_malloc_typed(&d_file_index,    (size_t)nfiles * sizeof(VfsFileIndex)));

    const uint32_t MAX_DEFS     = std::max(65536u, total_dirs + 4096u);
    const uint32_t MAX_VPARAMS  = 65536u;
    const uint32_t MAX_VMD_TEXT = std::max(8u * 1024u * 1024u, vfs.data_size + 2u * 1024u * 1024u);
    VfsMacroDef* d_defs       = nullptr;
    PpParamSpan* d_vparams    = nullptr;
    char*        d_vmd_text   = nullptr;
    uint32_t*    d_gbloom     = nullptr;
    uint32_t*    d_predef_ids = nullptr;
    uint32_t*    d_pool_cnt   = nullptr; // [0]=num_defs [1]=num_params [2]=text_used [3]=num_predefs [4]=num_large_gaps [5]=num_giants
    uint32_t*    d_large_gaps = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_defs,       (size_t)MAX_DEFS * sizeof(VfsMacroDef)));
    METAL_CHECK(metal_malloc_typed(&d_vparams,    (size_t)MAX_VPARAMS * sizeof(PpParamSpan)));
    METAL_CHECK(metal_malloc_typed(&d_vmd_text,   (size_t)MAX_VMD_TEXT));
    METAL_CHECK(metal_malloc_typed(&d_gbloom,     (size_t)PP_GBLOOM_WORDS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_predef_ids, (size_t)PP_MAX_PREDEFS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_pool_cnt,   8u * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_large_gaps, (size_t)PP_MAX_LARGE_GAPS * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_gbloom,   0, (size_t)PP_GBLOOM_WORDS * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_pool_cnt, 0, 8u * sizeof(uint32_t)));

    if (vfs.num_files > 0u) {
        uint32_t fgrid = (vfs.num_files + 63u) / 64u;
        VfsFinalizeFileDirsArgs ffa{vfs.d_files, d_raw_dirs, d_f_raw_lo, d_f_dir_cnt, d_f_dir_off, d_f_base_nl, d_dirs, d_dir_gap_start, d_dir_fid, d_file_index, vfs.num_files, 0u};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_finalize_file_dirs", fgrid, 64u, ffa));
    }
    if (total_dirs > 0u) {
        uint32_t dgrid = (total_dirs + 127u) / 128u;
        VfsPredecodeArgs pda{vfs, d_dirs, d_dir_fid, d_defs, d_pool_cnt + 0, d_vparams, d_pool_cnt + 1, d_vmd_text, d_pool_cnt + 2, d_gbloom, total_dirs, MAX_DEFS, MAX_VPARAMS, MAX_VMD_TEXT};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_predecode_dirs", dgrid, 128u, pda));
    }
    if (vfs.d_predefs && vfs.predefs_len > 0u) {
        VfsParsePredefsArgs ppa{vfs.d_predefs, d_defs, d_pool_cnt + 0, d_vparams, d_pool_cnt + 1, d_vmd_text, d_pool_cnt + 2, d_gbloom, d_predef_ids, d_pool_cnt + 3, vfs.predefs_len, MAX_DEFS, MAX_VPARAMS, MAX_VMD_TEXT, PP_MAX_PREDEFS, 0u};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_parse_predefs", 1u, 1u, ppa));
    }
    if (total_dirs > 0u) {
        uint32_t ggrid = (total_dirs + 127u) / 128u;
        VfsClassifyGapsArgs gca{vfs.d_data, d_dir_gap_start, d_v_st, d_dirs, d_large_gaps, d_pool_cnt + 4, total_dirs, PP_MAX_LARGE_GAPS};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_classify_gaps", ggrid, 128u, gca));
        METAL_CHECK(metal_sync());
        uint32_t h_cnt[6] = {};
        METAL_CHECK(metal_memcpy(h_cnt, d_pool_cnt, sizeof(h_cnt), metalMemcpyDeviceToHost));
        uint32_t num_defs = std::min(h_cnt[0], MAX_DEFS);
        uint32_t num_large = std::min(h_cnt[4], PP_MAX_LARGE_GAPS);
        if (num_defs > 0u) {
            uint32_t cgrid = (num_defs + 127u) / 128u;
            VfsClassifyMacrosArgs cma{d_defs, d_pool_cnt + 0, d_vmd_text, d_gbloom, MAX_DEFS, 0u};
            METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_classify_macros", cgrid, 128u, cma));
        }
        if (num_large > 0u) {
            VfsClassifyGapsArgs gca_lg{vfs.d_data, d_dir_gap_start, d_v_st, d_dirs, d_large_gaps, d_pool_cnt + 4, total_dirs, PP_MAX_LARGE_GAPS};
            METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_classify_gaps_large", num_large, 64u, gca_lg));
        }
        METAL_CHECK(metal_sync());
    } else {
        METAL_CHECK(metal_sync());
    }

    // Pass-0 static VFS gap pre-splitting (cached once per VFS -> O(1) zero-scan Pass 1.5!)
    uint32_t*    d_gap_sub_cnt   = nullptr;
    uint32_t*    d_gap_sub_off   = nullptr;
    VfsSubChunk* d_vfs_subchunks = nullptr;
    if (total_dirs > 0u) {
        METAL_CHECK(metal_malloc_typed(&d_gap_sub_cnt, (size_t)(total_dirs + 1u) * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc_typed(&d_gap_sub_off, (size_t)(total_dirs + 1u) * sizeof(uint32_t)));
        METAL_CHECK(metal_memset(d_gap_sub_cnt + total_dirs, 0, sizeof(uint32_t)));
        METAL_CHECK(metal_memset(d_pool_cnt + 5, 0, sizeof(uint32_t)));

        uint32_t* d_giant_gids = nullptr;
        METAL_CHECK(metal_malloc_typed(&d_giant_gids, (size_t)(total_dirs + 1u) * sizeof(uint32_t)));

        uint32_t pgrid = (total_dirs + 127u) / 128u;
        VfsPresplitArgs psa{
            vfs.d_data, d_dirs, d_dir_gap_start, d_dir_fid, d_file_index,
            d_v_st, d_v_nlpre, d_gbloom, d_pool_cnt + 0,
            d_gap_sub_cnt, d_gap_sub_off, d_giant_gids, d_pool_cnt + 5, nullptr,
            total_dirs, MAX_DEFS
        };
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_presplit_small_count", pgrid, 128u, psa));
        METAL_CHECK(metal_sync());

        uint32_t num_vfs_giants = 0u;
        METAL_CHECK(metal_memcpy(&num_vfs_giants, d_pool_cnt + 5, sizeof(uint32_t), metalMemcpyDeviceToHost));

        uint32_t total_gtiles = 0u;
        uint32_t*      d_gt_cnt  = nullptr;
        uint32_t*      d_gt_off  = nullptr;
        GiantGapMeta*  d_gg_meta = nullptr;
        GiantTileDesc* d_gt_desc = nullptr;
        GiantTileScan* d_gt_scan = nullptr;
        int32_t*       d_gt_pbal = nullptr;
        uint32_t*      d_gt_ccnt = nullptr;
        uint32_t*      d_gt_coff = nullptr;
        uint32_t*      d_gt_cuts = nullptr;
        uint32_t*      d_gflat   = nullptr;

        if (num_vfs_giants > 0u) {
            METAL_CHECK(metal_malloc_typed(&d_gt_cnt,  (size_t)(num_vfs_giants + 1u) * sizeof(uint32_t)));
            METAL_CHECK(metal_malloc_typed(&d_gt_off,  (size_t)(num_vfs_giants + 1u) * sizeof(uint32_t)));
            METAL_CHECK(metal_malloc_typed(&d_gg_meta, (size_t)num_vfs_giants * sizeof(GiantGapMeta)));
            METAL_CHECK(metal_memset(d_gt_cnt + num_vfs_giants, 0, sizeof(uint32_t)));

            uint32_t gng = (num_vfs_giants + 63u) / 64u;
            VfsGiantArgs ga{};
            ga.data = vfs.d_data; ga.d_dirs = d_dirs; ga.d_dir_gap_start = d_dir_gap_start;
            ga.d_dir_fid = d_dir_fid; ga.d_file_index = d_file_index;
            ga.d_chunk_st = d_v_st; ga.d_chunk_nl_pre = d_v_nlpre;
            ga.d_gbloom = d_gbloom; ga.d_num_defs = d_pool_cnt + 0;
            ga.d_giant_gids = d_giant_gids; ga.d_gtile_cnt = d_gt_cnt;
            ga.d_gtile_off = d_gt_off; ga.d_ggap_meta = d_gg_meta;
            ga.num_giants = num_vfs_giants; ga.max_defs = MAX_DEFS;

            METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_count_tiles", gng, 64u, ga));
            metal_exclusive_sum_u32(d_gt_cnt, d_gt_off, num_vfs_giants + 1u);
            METAL_CHECK(metal_memcpy(&total_gtiles, d_gt_off + num_vfs_giants, sizeof(uint32_t), metalMemcpyDeviceToHost));

            if (total_gtiles > 0u) {
                METAL_CHECK(metal_malloc_typed(&d_gt_desc, (size_t)total_gtiles * sizeof(GiantTileDesc)));
                METAL_CHECK(metal_malloc_typed(&d_gt_scan, (size_t)total_gtiles * sizeof(GiantTileScan)));
                METAL_CHECK(metal_malloc_typed(&d_gt_pbal, (size_t)total_gtiles * sizeof(int32_t)));
                METAL_CHECK(metal_malloc_typed(&d_gt_ccnt, (size_t)(total_gtiles + 1u) * sizeof(uint32_t)));
                METAL_CHECK(metal_malloc_typed(&d_gt_coff, (size_t)(total_gtiles + 1u) * sizeof(uint32_t)));
                METAL_CHECK(metal_malloc_typed(&d_gt_cuts, (size_t)total_gtiles * PP_MAX_TILE_CUTS * sizeof(uint32_t)));
                METAL_CHECK(metal_memset(d_gt_ccnt + total_gtiles, 0, sizeof(uint32_t)));

                ga.d_tiles = d_gt_desc; ga.d_scans = d_gt_scan; ga.d_tile_pbal = d_gt_pbal;
                ga.d_tile_cut_cnt = d_gt_ccnt; ga.d_tile_cut_off = d_gt_coff; ga.d_tile_cuts = d_gt_cuts;
                ga.num_tiles = total_gtiles;

                METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_build_tiles", gng, 64u, ga));
                METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_tile_scan", total_gtiles, 128u, ga));
                METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_reduce", gng, 64u, ga));
                METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_tile_split", total_gtiles, 64u, ga));

                metal_exclusive_sum_u32(d_gt_ccnt, d_gt_coff, total_gtiles + 1u);
                uint32_t total_gcuts = 0u;
                METAL_CHECK(metal_memcpy(&total_gcuts, d_gt_coff + total_gtiles, sizeof(uint32_t), metalMemcpyDeviceToHost));
                METAL_CHECK(metal_malloc_typed(&d_gflat, (size_t)std::max(1u, total_gcuts) * sizeof(uint32_t)));
                ga.d_flat_cuts = d_gflat;
                ga.d_gap_sub_cnt = d_gap_sub_cnt;
                if (total_gcuts > 0u) {
                    METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_compact_cuts", total_gtiles, 64u, ga));
                }
                METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_fill_gap_cnt", gng, 64u, ga));
            }
        }

        metal_exclusive_sum_u32(d_gap_sub_cnt, d_gap_sub_off, total_dirs + 1u);
        uint32_t total_vfs_sub = 0u;
        METAL_CHECK(metal_memcpy(&total_vfs_sub, d_gap_sub_off + total_dirs, sizeof(uint32_t), metalMemcpyDeviceToHost));
        METAL_CHECK(metal_malloc_typed(&d_vfs_subchunks, (size_t)std::max(1u, total_vfs_sub) * sizeof(VfsSubChunk)));

        psa.d_subchunks = d_vfs_subchunks;
        METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_presplit_small_emit", pgrid, 128u, psa));

        if (total_gtiles > 0u) {
            VfsGiantArgs ga{};
            ga.data = vfs.d_data; ga.d_dirs = d_dirs; ga.d_dir_gap_start = d_dir_gap_start;
            ga.d_dir_fid = d_dir_fid; ga.d_file_index = d_file_index;
            ga.d_chunk_st = d_v_st; ga.d_chunk_nl_pre = d_v_nlpre;
            ga.d_gbloom = d_gbloom; ga.d_num_defs = d_pool_cnt + 0;
            ga.d_giant_gids = d_giant_gids; ga.d_gtile_cnt = d_gt_cnt;
            ga.d_gtile_off = d_gt_off; ga.d_ggap_meta = d_gg_meta;
            ga.d_tiles = d_gt_desc; ga.d_tile_cut_cnt = d_gt_ccnt;
            ga.d_tile_cut_off = d_gt_coff; ga.d_flat_cuts = d_gflat;
            ga.d_gap_sub_off = d_gap_sub_off; ga.d_subchunks = d_vfs_subchunks;
            ga.num_giants = num_vfs_giants; ga.num_tiles = total_gtiles; ga.max_defs = MAX_DEFS;
            METAL_CHECK(metal_launch("gpu_preprocess", "k_vfs_giant_tile_emit", total_gtiles, 64u, ga));
        }
        METAL_CHECK(metal_sync());

        if (d_gflat)   METAL_CHECK(metal_free(d_gflat));
        if (d_gt_cuts) METAL_CHECK(metal_free(d_gt_cuts));
        if (d_gt_coff) METAL_CHECK(metal_free(d_gt_coff));
        if (d_gt_ccnt) METAL_CHECK(metal_free(d_gt_ccnt));
        if (d_gt_pbal) METAL_CHECK(metal_free(d_gt_pbal));
        if (d_gt_scan) METAL_CHECK(metal_free(d_gt_scan));
        if (d_gt_desc) METAL_CHECK(metal_free(d_gt_desc));
        if (d_gg_meta) METAL_CHECK(metal_free(d_gg_meta));
        if (d_gt_off)  METAL_CHECK(metal_free(d_gt_off));
        if (d_gt_cnt)  METAL_CHECK(metal_free(d_gt_cnt));
        METAL_CHECK(metal_free(d_giant_gids));
    }
    p0_ms = now_ms() - tp0;

    METAL_CHECK(metal_free(d_v_trans));
    METAL_CHECK(metal_free(d_v_dfapre));
    METAL_CHECK(metal_free(d_v_nl));
    METAL_CHECK(metal_free(d_v_nlpre));
    METAL_CHECK(metal_free(d_v_dcnt));
    METAL_CHECK(metal_free(d_v_doff));
    METAL_CHECK(metal_free(d_raw_dirs));
    METAL_CHECK(metal_free(d_f_raw_lo));
    METAL_CHECK(metal_free(d_f_dir_cnt));
    METAL_CHECK(metal_free(d_f_dir_off));
    METAL_CHECK(metal_free(d_f_base_nl));
    METAL_CHECK(metal_free(d_dir_gap_start));
    METAL_CHECK(metal_free(d_dir_fid));
    METAL_CHECK(metal_free(d_large_gaps));

    // Allocate persistent cross-TU dependency-validated header chunk cache
    uint32_t*     d_hc_state = nullptr;
    HdrCacheMeta* d_hc_meta  = nullptr;
    HdrCacheDep*  d_hc_deps  = nullptr;
    char*         d_hc_buf   = nullptr;
    uint32_t*     d_hc_bumps = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_hc_state, (size_t)HC_SLOTS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_hc_meta,  (size_t)HC_SLOTS * sizeof(HdrCacheMeta)));
    METAL_CHECK(metal_malloc_typed(&d_hc_deps,  (size_t)HC_DEPS_CAP * sizeof(HdrCacheDep)));
    METAL_CHECK(metal_malloc_typed(&d_hc_buf,   (size_t)HC_BUF_CAP_16 << 4));
    METAL_CHECK(metal_malloc_typed(&d_hc_bumps, 4u * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_hc_state, 0, (size_t)HC_SLOTS * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_hc_bumps, 0, 4u * sizeof(uint32_t)));

    g_pp_cache.pass0_valid    = true;
    g_pp_cache.vfs_data_ptr   = vfs.d_data;
    g_pp_cache.vfs_data_size  = vfs.data_size;
    g_pp_cache.vfs_num_files  = vfs.num_files;
    g_pp_cache.total_raw_dirs = total_raw_dirs;
    g_pp_cache.total_dirs     = total_dirs;
    g_pp_cache.max_defs       = MAX_DEFS;
    g_pp_cache.d_dirs         = d_dirs;
    g_pp_cache.d_file_index   = d_file_index;
    g_pp_cache.d_defs         = d_defs;
    g_pp_cache.d_vparams      = d_vparams;
    g_pp_cache.d_vmd_text     = d_vmd_text;
    g_pp_cache.d_predef_ids   = d_predef_ids;
    g_pp_cache.d_pool_cnt     = d_pool_cnt;
    g_pp_cache.d_v_st         = d_v_st;
    g_pp_cache.d_gbloom       = d_gbloom;
    g_pp_cache.num_vfs_gaps    = total_dirs;
    g_pp_cache.d_gap_sub_cnt   = d_gap_sub_cnt;
    g_pp_cache.d_gap_sub_off   = d_gap_sub_off;
    g_pp_cache.d_vfs_subchunks = d_vfs_subchunks;
    g_pp_cache.d_hc_state     = d_hc_state;
    g_pp_cache.d_hc_meta      = d_hc_meta;
    g_pp_cache.d_hc_deps      = d_hc_deps;
    g_pp_cache.d_hc_buf       = d_hc_buf;
    g_pp_cache.d_hc_bumps     = d_hc_bumps;
}

static void save_metal_pch_tumems(
    const PpTuMem* d_src_tumems, uint32_t num_pchs, uint32_t once_words, uint32_t max_vers)
{
    g_pp_cache.clear_pchs();
    if (num_pchs == 0u) return;
    METAL_CHECK(metal_malloc_typed(&g_pp_cache.d_pch_vers,   (size_t)num_pchs * max_vers * sizeof(PpMacroVer)));
    METAL_CHECK(metal_malloc_typed(&g_pp_cache.d_pch_hash,   (size_t)num_pchs * PP_HASH_CAP * sizeof(uint16_t)));
    METAL_CHECK(metal_malloc_typed(&g_pp_cache.d_pch_bloom,  (size_t)num_pchs * PP_BLOOM_WORDS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&g_pp_cache.d_pch_once,   (size_t)num_pchs * once_words * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&g_pp_cache.d_pch_tumems, (size_t)num_pchs * sizeof(PpTuMem)));

    std::vector<PpTuMem> hp(num_pchs);
    for (uint32_t k = 0; k < num_pchs; k++) {
        PpTuMem& m = hp[k];
        memset(&m, 0, sizeof(m));
        m.vers       = g_pp_cache.d_pch_vers  + (size_t)k * max_vers;
        m.max_vers   = max_vers;
        m.hash_head  = g_pp_cache.d_pch_hash  + (size_t)k * PP_HASH_CAP;
        m.bloom      = g_pp_cache.d_pch_bloom + (size_t)k * PP_BLOOM_WORDS;
        m.once_bits  = g_pp_cache.d_pch_once  + (size_t)k * once_words;
        m.once_words = once_words;
    }
    METAL_CHECK(metal_memcpy(g_pp_cache.d_pch_tumems, hp.data(), (size_t)num_pchs * sizeof(PpTuMem), metalMemcpyHostToDevice));
    PpSavePchArgs sa{d_src_tumems, g_pp_cache.d_pch_tumems, num_pchs, 0u};
    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_save_pch_tumems", num_pchs, 128u, sa));
    METAL_CHECK(metal_sync());
    g_pp_cache.num_pch_states = num_pchs;
    g_pp_cache.pch_once_words = once_words;
    g_pp_cache.pch_max_vers   = max_vers;
}

struct PpFastResolveArgs {
    const char*        d_vfs_data;
    const PpTuMem*     d_tumems;
    const uint32_t*    d_tu_coff;
    PpChunk*           d_flat_chunks;
    const VfsMacroDef* d_defs;
    const PpParamSpan* d_params;
    const char*        d_vmd_text;
    const uint32_t*    d_num_defs;
    PpHdrCacheDev      hc;
    uint32_t*          d_miss_cids;
    uint32_t*          d_num_misses;
    uint32_t*          d_stats;
    uint32_t           num_tus;
    uint32_t           max_defs;
};

struct PpDedupArgs {
    const PpChunk*  d_flat_chunks;
    const uint32_t* d_miss_cids;
    uint32_t*       d_dedup_ht;
    uint32_t*       d_uniq_cids;
    uint32_t*       d_uniq_cnt;
    uint32_t*       d_dup_cids;
    uint32_t*       d_dup_cnt;
    uint32_t        num_misses;
    uint32_t        _pad;
};

struct PpRecheckDupsArgs {
    const PpTuMem*     d_tumems;
    PpChunk*           d_flat_chunks;
    const VfsMacroDef* d_defs;
    const PpParamSpan* d_params;
    const char*        d_vmd_text;
    const uint32_t*    d_num_defs;
    PpHdrCacheDev      hc;
    const uint32_t*    d_dup_cids;
    uint32_t*          d_rem_cids;
    uint32_t*          d_rem_cnt;
    uint32_t*          d_stats;
    uint32_t           num_dups;
    uint32_t           max_defs;
};

struct PpTuSortArgs {
    const PpChunk*  d_flat_chunks;
    const uint32_t* d_cids;
    uint32_t*       d_tu_cnt;
    const uint32_t* d_tu_off;
    uint32_t*       d_tu_pos;
    uint32_t*       d_sorted_cids;
    uint32_t        num_cids;
    uint32_t        _pad;
};

struct PpPass2Args {
    GpuVfs             vfs;
    const PpTuMem*     d_tumems;
    PpChunk*           d_flat_chunks;
    PpWorkerScratch*   d_ws;
    char*              d_stage_buf;
    uint32_t*          d_stage_bump_16;
    uint32_t*          d_next_chunk;
    const VfsMacroDef* d_defs;
    const PpParamSpan* d_params;
    const char*        d_vmd_text;
    const uint32_t*    d_num_defs;
    const uint32_t*    d_work_cids;
    PpCallCache*       d_ccache_all;
    char*              d_cc_text_all;
    PpHdrCacheDev      hc;
    uint32_t*          d_stats;
    uint32_t           num_work;
    uint32_t           stage_cap_16;
    uint32_t           max_defs;
    uint32_t           _pad;
};

struct PpCompactChunksArgs {
    const PpTuMem*  d_tumems;
    const uint32_t* d_tu_coff;
    PpChunk*        d_flat_chunks;
    uint32_t        num_tus;
    uint32_t        _pad;
};

struct PpGatherArgs {
    const PpChunk*  d_flat_chunks;
    const uint32_t* d_chunk_dst_off;
    const char*     d_stage_buf;
    const char*     d_vfs_data;
    const char*     d_hcache_buf;
    char*           d_out_src;
    const uint32_t* d_tu_coff;
    TuDesc*         d_tus;
    uint32_t        total_chunks;
    uint32_t        num_tus;
};

struct PpPoolBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) METAL_CHECK(metal_free(ptr));
            size_t alloc = (bytes + 65535u) & ~((size_t)65535u);
            METAL_CHECK(metal_malloc(&ptr, alloc));
            cap = alloc;
        }
        return (T*)ptr;
    }
    void release() {
        if (ptr) { METAL_CHECK(metal_free(ptr)); ptr = nullptr; cap = 0; }
    }
};

struct MetalPpPool {
    PpPoolBuf vers, hash, bloom, once, gap, chunks, inc, ifs, line, tmp, tumems;
    PpPoolBuf w_work, w_out, w_clean, w_fr, w_calls, w_dlog, w_cc, w_cc_text, ws;
    PpPoolBuf raw_tu_coff, raw_chunks, split_cnt, split_off, giant_rids, raw_giant_ix, giant_splits;
    PpPoolBuf tu_coff, flat_chunks, stage, bumps, dst_off;
    PpPoolBuf miss_cids, dedup_ht, uniq_cids, dup_cids, rem_cids, sorted_cids, tu_mcnt, tu_moff, tu_mpos, hc_stats;

    void release_all() {
        vers.release(); hash.release(); bloom.release(); once.release();
        gap.release(); chunks.release(); inc.release(); ifs.release();
        line.release(); tmp.release(); tumems.release();
        w_work.release(); w_out.release(); w_clean.release();
        w_fr.release(); w_calls.release(); w_dlog.release(); w_cc.release(); w_cc_text.release(); ws.release();
        raw_tu_coff.release(); raw_chunks.release(); split_cnt.release();
        split_off.release(); giant_rids.release(); raw_giant_ix.release();
        giant_splits.release(); tu_coff.release(); flat_chunks.release();
        stage.release(); bumps.release(); dst_off.release();
        miss_cids.release(); dedup_ht.release(); uniq_cids.release();
        dup_cids.release(); rem_cids.release(); sorted_cids.release();
        tu_mcnt.release(); tu_moff.release(); tu_mpos.release(); hc_stats.release();
    }
};

static MetalPpPool g_pp_pool;

struct LexDfaArgs {
    const char* d_src;
    uint64_t*   d_chunk_trans;
    uint32_t    n;
    uint32_t    num_chunks;
};

struct LexFindStartsArgs {
    const char*     d_src;
    const uint64_t* d_chunk_prefix;
    uint32_t*       d_chunk_starts;
    uint32_t        n;
    uint32_t        num_chunks;
};

struct LexCountArgs {
    const char*     d_src;
    const uint32_t* d_chunk_starts;
    uint32_t*       d_chunk_counts;
    uint32_t        n;
    uint32_t        num_chunks;
};

struct LexEmitArgs {
    const char*     d_src;
    const uint32_t* d_chunk_starts;
    const uint32_t* d_chunk_offsets;
    uint8_t*        d_kind;
    uint32_t*       d_off;
    uint32_t*       d_len;
    uint16_t*       d_flags;
    uint32_t        n;
    uint32_t        num_chunks;
};

struct LexClassifyArgs {
    const char*     d_src;
    uint8_t*        d_kind;
    const uint32_t* d_off;
    const uint32_t* d_len;
    uint64_t*       d_val;
    uint16_t*       d_flags;
    uint32_t        total_tokens;
    uint32_t        _pad;
};

struct IdxBlockReduceArgs {
    const uint8_t* d_kind;
    int32_t*       d_blk_delta;
    uint32_t*      d_blk_bcnt;
    uint32_t*      d_eof_idx;
    uint32_t*      d_num_eofs;
    uint32_t       total_tokens;
    uint32_t       eof_cap;
};

struct IdxFillTuArgs {
    const uint32_t* d_eof_idx;
    const uint8_t*  d_kind;
    const int32_t*  d_blk_delta_pre;
    TuDesc*         d_tus;
    int32_t*        d_tu_base_depth;
    uint32_t        num_tus;
    uint32_t        total_tokens;
};

struct IdxFusedEmitArgs {
    const uint8_t*  d_kind;
    const uint32_t* d_eof_idx;
    const int32_t*  d_blk_delta_pre;
    const uint32_t* d_blk_bcnt_pre;
    const int32_t*  d_tu_base_depth;
    int32_t*        d_depth;
    uint32_t*       d_match;
    uint32_t*       d_keys_u32;
    uint64_t*       d_keys_u64;
    uint32_t*       d_vals_in;
    uint32_t        total_tokens;
    uint32_t        total_eofs;
    uint32_t        num_tus;
    uint32_t        use_u32_keys;
};

struct IdxLinkArgs {
    const uint32_t* d_keys_u32;
    const uint64_t* d_keys_u64;
    const uint32_t* d_sorted_vals;
    const uint8_t*  d_kind;
    uint32_t*       d_match;
    uint32_t        num_braces;
    uint32_t        use_u32_keys;
};

// ============================================================
// Pass 1..3: Metal GPU Preprocessor Launcher
// ============================================================
static void run_metal_preprocessor(
    const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts, double& out_ms,
    bool save_as_pchs = false, const int8_t* d_tu_pch_id = nullptr)
{
    MetalEvent e0, e1;
    METAL_CHECK(metal_event_record(&e0));

    const bool tr = (getenv("GPUCC_TRACE") != nullptr);
    const bool single_heavy = (num_tus <= 16u && vfs.data_size > 1000000u);
    const uint32_t MAX_VERS   = 65534u;
    const uint32_t GAP_CAP    = single_heavy ? (4u * 1024u * 1024u) : (1024u * 1024u);
    const uint32_t MAX_CHUNKS = single_heavy ? 32768u : 16384u;
    const uint32_t ONCE_WORDS = (vfs.num_files + 31u) / 32u + 16u;
    const uint32_t LINE_CAP   = 262144u;
    const uint32_t TMP_CAP    = 262144u;

    PpMacroVer*  d_vers   = g_pp_pool.vers.ensure<PpMacroVer>((size_t)num_tus * MAX_VERS);
    uint16_t*    d_hash   = g_pp_pool.hash.ensure<uint16_t>((size_t)num_tus * PP_HASH_CAP);
    uint32_t*    d_bloom  = g_pp_pool.bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
    uint32_t*    d_once   = g_pp_pool.once.ensure<uint32_t>((size_t)num_tus * ONCE_WORDS);
    char*        d_gap    = g_pp_pool.gap.ensure<char>((size_t)num_tus * GAP_CAP);
    PpChunk*     d_chunks = g_pp_pool.chunks.ensure<PpChunk>((size_t)num_tus * MAX_CHUNKS);
    PpIncFrame*  d_inc    = g_pp_pool.inc.ensure<PpIncFrame>((size_t)num_tus * PP_MAX_INC_DEPTH);
    PpIfFrame*   d_if     = g_pp_pool.ifs.ensure<PpIfFrame>((size_t)num_tus * PP_MAX_IF_DEPTH);
    char*        d_line   = g_pp_pool.line.ensure<char>((size_t)num_tus * LINE_CAP);
    char*        d_tmp    = g_pp_pool.tmp.ensure<char>((size_t)num_tus * TMP_CAP);
    PpTuMem*     d_tumems = g_pp_pool.tumems.ensure<PpTuMem>((size_t)num_tus);

    std::vector<PpTuMem> h_tm(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        PpTuMem& m = h_tm[t];
        memset(&m, 0, sizeof(m));
        m.vers       = d_vers   + (size_t)t * MAX_VERS;
        m.max_vers   = MAX_VERS;
        m.hash_head  = d_hash   + (size_t)t * PP_HASH_CAP;
        m.bloom      = d_bloom  + (size_t)t * PP_BLOOM_WORDS;
        m.once_bits  = d_once   + (size_t)t * ONCE_WORDS;
        m.once_words = ONCE_WORDS;
        m.gap_buf    = d_gap    + (size_t)t * GAP_CAP;
        m.gap_cap    = GAP_CAP;
        m.chunks     = d_chunks + (size_t)t * MAX_CHUNKS;
        m.max_chunks = MAX_CHUNKS;
        m.inc_stk    = d_inc    + (size_t)t * PP_MAX_INC_DEPTH;
        m.if_stk     = d_if     + (size_t)t * PP_MAX_IF_DEPTH;
        m.line_buf   = d_line   + (size_t)t * LINE_CAP;
        m.line_cap   = LINE_CAP;
        m.tmp_buf    = d_tmp    + (size_t)t * TMP_CAP;
        m.tmp_cap    = TMP_CAP;
    }
    METAL_CHECK(metal_memcpy(d_tumems, h_tm.data(), (size_t)num_tus * sizeof(PpTuMem), metalMemcpyHostToDevice));

    // Pass 0 (cached across PCH build and all waves for the active VFS!)
    double p0_ms = 0.0;
    ensure_metal_pp_pass0(vfs, p0_ms);
    const uint32_t     total_raw_dirs = g_pp_cache.total_raw_dirs;
    const uint32_t     total_dirs     = g_pp_cache.total_dirs;
    const uint32_t     MAX_DEFS       = g_pp_cache.max_defs;
    const VfsDirEntry* d_dirs         = g_pp_cache.d_dirs;
    const VfsFileIndex* d_file_index  = g_pp_cache.d_file_index;
    const VfsMacroDef* d_defs         = g_pp_cache.d_defs;
    const PpParamSpan* d_vparams      = g_pp_cache.d_vparams;
    const char*        d_vmd_text     = g_pp_cache.d_vmd_text;
    const uint32_t*    d_predef_ids   = g_pp_cache.d_predef_ids;
    uint32_t*          d_pool_cnt     = g_pp_cache.d_pool_cnt;
    const uint8_t*     d_v_st         = g_pp_cache.d_v_st;

    // Allocate grow-only worker scratches for Pass 1 & Pass 2B (1 thr/TG, uniform wid, staticTG=0!)
    uint32_t pp_cap_w = std::min(320u, (uint32_t)gpu_dev_info().sm_count * 8u);
    if (const char* ew = getenv("GPUCC_PP_WORKERS")) {
        int v = atoi(ew);
        if (v >= 1 && v <= 1024) pp_cap_w = (uint32_t)v;
    }
    const uint32_t num_workers = std::max(num_tus, pp_cap_w);
    const uint32_t WORK_CAP  = 512u * 1024u;
    const uint32_t OUT_CAP   = 512u * 1024u;
    const uint32_t CLEAN_CAP = 128u * 1024u;
    char*            d_w_work  = g_pp_pool.w_work.ensure<char>((size_t)num_workers * WORK_CAP);
    char*            d_w_out   = g_pp_pool.w_out.ensure<char>((size_t)num_workers * OUT_CAP);
    char*            d_w_clean = g_pp_pool.w_clean.ensure<char>((size_t)num_workers * CLEAN_CAP);
    PpExpFrame*      d_w_fr    = g_pp_pool.w_fr.ensure<PpExpFrame>((size_t)num_workers * PP_MAX_EXP_FRAMES);
    PpPendingCall*   d_w_calls = g_pp_pool.w_calls.ensure<PpPendingCall>((size_t)num_workers * 16u);
    PpDepLog*        d_w_dlog  = g_pp_pool.w_dlog.ensure<PpDepLog>((size_t)num_workers);
    size_t prev_cc_cap = g_pp_pool.w_cc.cap;
    PpCallCache*     d_w_cc    = g_pp_pool.w_cc.ensure<PpCallCache>((size_t)num_workers);
    if (g_pp_pool.w_cc.cap > prev_cc_cap) {
        METAL_CHECK(metal_memset(d_w_cc, 0, g_pp_pool.w_cc.cap));
    }
    char*            d_w_cct   = g_pp_pool.w_cc_text.ensure<char>((size_t)num_workers * PP_CCACHE_TEXT_CAP);
    PpWorkerScratch* d_ws      = g_pp_pool.ws.ensure<PpWorkerScratch>((size_t)num_workers);

    std::vector<PpWorkerScratch> h_ws(num_workers);
    for (uint32_t w = 0; w < num_workers; w++) {
        h_ws[w].work_buf  = d_w_work  + (size_t)w * WORK_CAP;
        h_ws[w].work_cap  = WORK_CAP;
        h_ws[w].out_buf   = d_w_out   + (size_t)w * OUT_CAP;
        h_ws[w].out_cap   = OUT_CAP;
        h_ws[w].clean_buf = d_w_clean + (size_t)w * CLEAN_CAP;
        h_ws[w].clean_cap = CLEAN_CAP;
        h_ws[w].frames    = d_w_fr    + (size_t)w * PP_MAX_EXP_FRAMES;
        h_ws[w].calls     = d_w_calls + (size_t)w * 16u;
        h_ws[w].dlog      = d_w_dlog  + (size_t)w;
        h_ws[w].counter   = w * 100000u;
        h_ws[w]._pad_ws   = 0u;
    }
    METAL_CHECK(metal_memcpy(d_ws, h_ws.data(), (size_t)num_workers * sizeof(PpWorkerScratch), metalMemcpyHostToDevice));

    // Pass 1: Zero-scan O(1) directive-jumping per-TU skeleton (clones Multi-PCH state when available!)
    double tp1 = now_ms();
    const PpTuMem* active_pch_tm = (!save_as_pchs && g_pp_cache.num_pch_states > 0u && d_tu_pch_id != nullptr)
                                   ? g_pp_cache.d_pch_tumems : nullptr;
    PpPass1Args p1a{vfs, d_tus, d_tumems, d_ws, d_dirs, d_file_index,
                    d_defs, d_vparams, d_vmd_text, d_pool_cnt + 0, d_predef_ids, d_pool_cnt + 3,
                    active_pch_tm, active_pch_tm ? d_tu_pch_id : nullptr,
                    num_tus, MAX_DEFS};
    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_tu_skeleton", num_tus, 128u, p1a));
    METAL_CHECK(metal_sync());
    if (save_as_pchs && num_tus > 0u) {
        save_metal_pch_tumems(d_tumems, num_tus, ONCE_WORDS, MAX_VERS);
    }
    double p1_ms = now_ms() - tp1;

    // Read per-TU raw chunk counts & macro/error diagnostics
    METAL_CHECK(metal_memcpy(h_tm.data(), d_tumems, (size_t)num_tus * sizeof(PpTuMem), metalMemcpyDeviceToHost));
    std::vector<uint32_t> h_raw_tu_coff(num_tus + 1u, 0u);
    for (uint32_t t = 0; t < num_tus; t++) {
        if (tr) {
            fprintf(stderr, "[TRACE-PP] tu=%u vers=%u gap=%.1fKB raw_chunks=%u err=%d\n",
                    t, h_tm[t].num_vers, h_tm[t].gap_pos / 1024.0,
                    h_tm[t].num_chunks, h_tm[t].err_code);
        }
        if (h_tm[t].err_code != 0) {
            fprintf(stderr, "[METAL PP ERROR] tu=%u err_code=%d (vers=%u gap=%u chunks=%u)\n",
                    t, h_tm[t].err_code, h_tm[t].num_vers, h_tm[t].gap_pos, h_tm[t].num_chunks);
        }
        h_raw_tu_coff[t + 1u] = h_raw_tu_coff[t] + h_tm[t].num_chunks;
    }
    uint32_t num_raw_chunks = h_raw_tu_coff[num_tus];

    uint32_t* d_raw_tu_coff = g_pp_pool.raw_tu_coff.ensure<uint32_t>((size_t)(num_tus + 1u));
    METAL_CHECK(metal_memcpy(d_raw_tu_coff, h_raw_tu_coff.data(), (size_t)(num_tus + 1u) * sizeof(uint32_t), metalMemcpyHostToDevice));
    PpChunk*  d_raw_chunks  = g_pp_pool.raw_chunks.ensure<PpChunk>((size_t)std::max(1u, num_raw_chunks));

    uint32_t total_chunks = 0u;
    std::vector<uint32_t> h_tu_coff(num_tus + 1u, 0u);
    uint32_t* d_tu_coff = nullptr;
    PpChunk*  d_flat_chunks = nullptr;
    double p15_ms = 0.0, p2_ms = 0.0, p3_ms = 0.0;

    if (num_raw_chunks > 0u) {
        double tp15 = now_ms();
        PpCompactChunksArgs ca{d_tumems, d_raw_tu_coff, d_raw_chunks, num_tus, 0u};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_compact_chunks", num_tus, 128u, ca));

        // O(1) Zero-scan Pass 1.5: look up Pass-0 pre-split VfsSubChunk table!
        uint32_t* d_split_cnt = g_pp_pool.split_cnt.ensure<uint32_t>((size_t)(num_raw_chunks + 1u));
        uint32_t* d_split_off = g_pp_pool.split_off.ensure<uint32_t>((size_t)(num_raw_chunks + 1u));
        METAL_CHECK(metal_memset(d_split_cnt + num_raw_chunks, 0, sizeof(uint32_t)));

        uint32_t sgrid = (num_raw_chunks + 127u) / 128u;
        PpPresplitLookupArgs pla{
            d_raw_chunks, g_pp_cache.d_gap_sub_cnt, g_pp_cache.d_gap_sub_off,
            g_pp_cache.d_vfs_subchunks, d_split_cnt, d_split_off, nullptr,
            num_raw_chunks, g_pp_cache.num_vfs_gaps
        };
        METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_presplit_count", sgrid, 128u, pla));
        metal_exclusive_sum_u32(d_split_cnt, d_split_off, num_raw_chunks + 1u);

        METAL_CHECK(metal_memcpy(&total_chunks, d_split_off + num_raw_chunks, sizeof(uint32_t), metalMemcpyDeviceToHost));
        d_flat_chunks = g_pp_pool.flat_chunks.ensure<PpChunk>((size_t)std::max(1u, total_chunks));

        pla.d_out_chunks = d_flat_chunks;
        METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_presplit_emit", sgrid, 128u, pla));

        // Remap per-TU chunk offsets through split_off
        std::vector<uint32_t> h_split_off(num_raw_chunks + 1u);
        METAL_CHECK(metal_memcpy(h_split_off.data(), d_split_off, (size_t)(num_raw_chunks + 1u) * sizeof(uint32_t), metalMemcpyDeviceToHost));
        for (uint32_t t = 0; t <= num_tus; t++) h_tu_coff[t] = h_split_off[h_raw_tu_coff[t]];
        d_tu_coff = g_pp_pool.tu_coff.ensure<uint32_t>((size_t)(num_tus + 1u));
        METAL_CHECK(metal_memcpy(d_tu_coff, h_tu_coff.data(), (size_t)(num_tus + 1u) * sizeof(uint32_t), metalMemcpyHostToDevice));
        METAL_CHECK(metal_sync());
        p15_ms = now_ms() - tp15;
    } else {
        d_flat_chunks = g_pp_pool.flat_chunks.ensure<PpChunk>(1u);
        d_tu_coff = g_pp_pool.tu_coff.ensure<uint32_t>((size_t)(num_tus + 1u));
        METAL_CHECK(metal_memset(d_tu_coff, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));
    }

    uint32_t tr_misses = 0u, tr_uniq = 0u, tr_dup = 0u, tr_rem = 0u;
    uint32_t tr_hcs[8] = {};
    if (total_chunks > 0u) {
        // Pass 2: Cross-TU Header Cache fast-resolve + miss dedup + TU-sorted expansion!
        double tp2 = now_ms();
        uint64_t stage_bytes = std::max<uint64_t>(64ULL * 1024ULL * 1024ULL, (uint64_t)vfs.data_size * 4ULL + (uint64_t)num_tus * 4ULL * 1024ULL * 1024ULL);
        if (stage_bytes > (2ULL << 30)) stage_bytes = (2ULL << 30);
        uint32_t stage_cap_16 = (uint32_t)(stage_bytes >> 4);
        char*     d_stage     = g_pp_pool.stage.ensure<char>((size_t)stage_cap_16 << 4);
        uint32_t* d_bumps     = g_pp_pool.bumps.ensure<uint32_t>(8u);
        uint32_t* d_hc_stats  = g_pp_pool.hc_stats.ensure<uint32_t>(8u);
        uint32_t* d_miss_cids = g_pp_pool.miss_cids.ensure<uint32_t>((size_t)total_chunks);
        METAL_CHECK(metal_memset(d_bumps, 0, 8u * sizeof(uint32_t)));
        METAL_CHECK(metal_memset(d_hc_stats, 0, 8u * sizeof(uint32_t)));

        PpHdrCacheDev hc = g_pp_cache.hc_dev();
        PpFastResolveArgs fra{
            vfs.d_data, d_tumems, d_tu_coff, d_flat_chunks,
            d_defs, d_vparams, d_vmd_text, d_pool_cnt + 0,
            hc, d_miss_cids, d_bumps + 2, tr ? d_hc_stats : nullptr,
            num_tus, MAX_DEFS
        };
        METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_fast_resolve", num_tus, 128u, fra));
        METAL_CHECK(metal_sync());

        uint32_t num_misses = 0u;
        METAL_CHECK(metal_memcpy(&num_misses, d_bumps + 2, sizeof(uint32_t), metalMemcpyDeviceToHost));
        if (num_misses > total_chunks) num_misses = total_chunks;
        tr_misses = num_misses;

        if (num_misses > 0u) {
            auto tu_sort_and_expand = [&](const uint32_t* d_cids, uint32_t n_cids, uint32_t* d_next_ctr) {
                if (n_cids == 0u) return;
                const uint32_t* d_feed = d_cids;
                if (num_tus > 1u && n_cids > 128u) {
                    uint32_t* d_tu_mcnt = g_pp_pool.tu_mcnt.ensure<uint32_t>((size_t)(num_tus + 1u));
                    uint32_t* d_tu_moff = g_pp_pool.tu_moff.ensure<uint32_t>((size_t)(num_tus + 1u));
                    uint32_t* d_tu_mpos = g_pp_pool.tu_mpos.ensure<uint32_t>((size_t)(num_tus + 1u));
                    uint32_t* d_scids   = g_pp_pool.sorted_cids.ensure<uint32_t>((size_t)n_cids);
                    METAL_CHECK(metal_memset(d_tu_mcnt, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));
                    METAL_CHECK(metal_memset(d_tu_mpos, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));
                    uint32_t mgrid = (n_cids + 127u) / 128u;
                    PpTuSortArgs tsa{d_flat_chunks, d_cids, d_tu_mcnt, d_tu_moff, d_tu_mpos, d_scids, n_cids, 0u};
                    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_count_tu_misses", mgrid, 128u, tsa));
                    metal_exclusive_sum_u32(d_tu_mcnt, d_tu_moff, num_tus + 1u);
                    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_scatter_tu_misses", mgrid, 128u, tsa));
                    d_feed = d_scids;
                }
                uint32_t p2_w = std::min(num_workers, n_cids);
                PpPass2Args p2a{
                    vfs, d_tumems, d_flat_chunks, d_ws, d_stage, d_bumps, d_next_ctr,
                    d_defs, d_vparams, d_vmd_text, d_pool_cnt + 0,
                    d_feed, d_w_cc, d_w_cct, hc, tr ? d_hc_stats : nullptr,
                    n_cids, stage_cap_16, MAX_DEFS, 0u
                };
                METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_expand_chunks", p2_w, 1u, p2a));
                METAL_CHECK(metal_sync());
            };

            if (num_misses > 256u) {
                uint32_t* d_dedup_ht  = g_pp_pool.dedup_ht.ensure<uint32_t>(65536u);
                uint32_t* d_uniq_cids = g_pp_pool.uniq_cids.ensure<uint32_t>((size_t)num_misses);
                uint32_t* d_dup_cids  = g_pp_pool.dup_cids.ensure<uint32_t>((size_t)num_misses);
                uint32_t* d_rem_cids  = g_pp_pool.rem_cids.ensure<uint32_t>((size_t)num_misses);
                METAL_CHECK(metal_memset(d_dedup_ht, 0, 65536u * sizeof(uint32_t)));
                PpDedupArgs dda{d_flat_chunks, d_miss_cids, d_dedup_ht, d_uniq_cids, d_bumps + 3, d_dup_cids, d_bumps + 4, num_misses, 0u};
                METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_dedup_misses", (num_misses + 127u) / 128u, 128u, dda));
                METAL_CHECK(metal_sync());
                uint32_t h_ud[2] = {};
                METAL_CHECK(metal_memcpy(h_ud, d_bumps + 3, sizeof(h_ud), metalMemcpyDeviceToHost));
                uint32_t n_uniq = std::min(h_ud[0], num_misses);
                uint32_t n_dup  = std::min(h_ud[1], num_misses);
                tr_uniq = n_uniq; tr_dup = n_dup;

                if (n_dup >= 256u) {
                    tu_sort_and_expand(d_uniq_cids, n_uniq, d_bumps + 1);
                    PpRecheckDupsArgs rda{
                        d_tumems, d_flat_chunks, d_defs, d_vparams, d_vmd_text, d_pool_cnt + 0,
                        hc, d_dup_cids, d_rem_cids, d_bumps + 5, tr ? d_hc_stats : nullptr,
                        n_dup, MAX_DEFS
                    };
                    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_recheck_dups", (n_dup + 127u) / 128u, 128u, rda));
                    METAL_CHECK(metal_sync());
                    uint32_t n_rem = 0u;
                    METAL_CHECK(metal_memcpy(&n_rem, d_bumps + 5, sizeof(uint32_t), metalMemcpyDeviceToHost));
                    if (n_rem > n_dup) n_rem = n_dup;
                    tr_rem = n_rem;
                    if (n_rem > 0u) tu_sort_and_expand(d_rem_cids, n_rem, d_bumps + 6);
                } else {
                    tu_sort_and_expand(d_miss_cids, num_misses, d_bumps + 1);
                }
            } else {
                tu_sort_and_expand(d_miss_cids, num_misses, d_bumps + 1);
            }

            uint32_t h_stage_used = 0u;
            METAL_CHECK(metal_memcpy(&h_stage_used, d_bumps, sizeof(uint32_t), metalMemcpyDeviceToHost));
            if (h_stage_used >= stage_cap_16) {
                fprintf(stderr, "[GPUCC ERROR] PP stage buffer overflow (%u >= %u units of 16B); reduce --batch-size\n",
                        h_stage_used, stage_cap_16);
                exit(1);
            }
        }
        if (tr) {
            METAL_CHECK(metal_memcpy(tr_hcs, d_hc_stats, sizeof(tr_hcs), metalMemcpyDeviceToHost));
        }
        p2_ms = now_ms() - tp2;

        // Pass 3: Compute output offsets & gather into TokenStreamSoA.d_src
        double tp3 = now_ms();
        std::vector<PpChunk> h_fc(total_chunks);
        METAL_CHECK(metal_memcpy(h_fc.data(), d_flat_chunks, (size_t)total_chunks * sizeof(PpChunk), metalMemcpyDeviceToHost));
        std::vector<uint32_t> h_dst_off(total_chunks + 1u, 0u);
        std::vector<TuDesc> h_tus(num_tus);
        METAL_CHECK(metal_memcpy(h_tus.data(), d_tus, (size_t)num_tus * sizeof(TuDesc), metalMemcpyDeviceToHost));

        uint32_t cursor = 0u;
        for (uint32_t t = 0; t < num_tus; t++) {
            uint32_t cs = h_tu_coff[t], ce = h_tu_coff[t + 1u];
            h_tus[t].pp_off = cursor;
            for (uint32_t c = cs; c < ce; c++) {
                h_dst_off[c] = cursor;
                cursor += h_fc[c].out_len;
                if (c + 1u == ce) cursor += 1u;
            }
            if (cs == ce) cursor += 1u;
            h_tus[t].pp_len = cursor - h_tus[t].pp_off;
        }
        h_dst_off[total_chunks] = cursor;
        uint32_t total_pp_bytes = cursor;

        if (total_pp_bytes + 64u > ts.src_cap) {
            if (ts.d_src) METAL_CHECK(metal_free(ts.d_src));
            ts.src_cap = total_pp_bytes + (total_pp_bytes >> 2) + 65536u;
            METAL_CHECK(metal_malloc_typed(&ts.d_src, ts.src_cap));
        }
        ts.src_size = total_pp_bytes;
        METAL_CHECK(metal_memset(ts.d_src, 0, total_pp_bytes + 16u));

        uint32_t* d_dst_off = g_pp_pool.dst_off.ensure<uint32_t>((size_t)(total_chunks + 1u));
        METAL_CHECK(metal_memcpy(d_dst_off, h_dst_off.data(), (size_t)(total_chunks + 1u) * sizeof(uint32_t), metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(d_tus, h_tus.data(), (size_t)num_tus * sizeof(TuDesc), metalMemcpyHostToDevice));

        PpGatherArgs ga{d_flat_chunks, d_dst_off, d_stage, vfs.d_data, g_pp_cache.d_hc_buf, ts.d_src, d_tu_coff, d_tus, total_chunks, num_tus};
        METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_gather_chunks", total_chunks, 128u, ga));
        METAL_CHECK(metal_sync());
        p3_ms = now_ms() - tp3;
    } else {
        uint32_t total_pp_bytes = num_tus;
        if (total_pp_bytes + 64u > ts.src_cap) {
            if (ts.d_src) METAL_CHECK(metal_free(ts.d_src));
            ts.src_cap = total_pp_bytes + 65536u;
            METAL_CHECK(metal_malloc_typed(&ts.d_src, ts.src_cap));
        }
        ts.src_size = total_pp_bytes;
        METAL_CHECK(metal_memset(ts.d_src, 0, total_pp_bytes + 16u));
    }

    if (tr) {
        fprintf(stderr, "[TRACE-PP-SPLIT] raw_dirs=%u total_dirs=%u raw_chunks=%u split_chunks=%u hc_hits=%u raw=%u misses=%u (uniq=%u dup=%u rem=%u fills=%u ovf=%u full=%u) | P0=%.2fms P1=%.2fms P1.5=%.2fms P2=%.2fms P3=%.2fms%s\n",
                total_raw_dirs, total_dirs, num_raw_chunks, total_chunks,
                tr_hcs[0], tr_hcs[1], tr_misses, tr_uniq, tr_dup, tr_rem, tr_hcs[2], tr_hcs[3], tr_hcs[4],
                p0_ms, p1_ms, p15_ms, p2_ms, p3_ms,
                save_as_pchs ? " [SAVE-PCH]" : (active_pch_tm ? " [USE-PCH]" : ""));
    }

    METAL_CHECK(metal_event_record(&e1));
    float ms = 0.0f;
    METAL_CHECK(metal_event_elapsed_ms(&ms, &e0, &e1));
    out_ms = ms;
}

// ============================================================
// Stage 2: Metal GPU 9-State DFA Monoid Lexer Launcher
// ============================================================
static void run_metal_lexer(
    TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus,
    double& out_dfa_ms, double& out_tok_ms)
{
    (void)d_tus; (void)num_tus;
    uint32_t n = ts.src_size;
    uint32_t num_chunks = (n + LEX_CHUNK - 1u) / LEX_CHUNK;
    if (num_chunks == 0u) num_chunks = 1u;

    uint64_t* d_trans   = nullptr;
    uint64_t* d_prefix  = nullptr;
    uint32_t* d_starts  = nullptr;
    uint32_t* d_counts  = nullptr;
    uint32_t* d_offsets = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_trans,   (size_t)num_chunks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_prefix,  (size_t)num_chunks * sizeof(uint64_t)));
    METAL_CHECK(metal_malloc_typed(&d_starts,  (size_t)num_chunks * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_counts,  (size_t)(num_chunks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_offsets, (size_t)(num_chunks + 1u) * sizeof(uint32_t)));

    MetalEvent e0, e1, e2;
    uint32_t bgrid = (num_chunks + LEX_BLOCK - 1u) / LEX_BLOCK;
    uint32_t grid  = (num_chunks + 255u) / 256u;

    METAL_CHECK(metal_event_record(&e0));
    LexDfaArgs da{ts.d_src, d_trans, n, num_chunks};
    METAL_CHECK(metal_launch("gpu_lexer", "k_dfa_chunk_reduce", bgrid, LEX_BLOCK, da));
    metal_exclusive_scan_dfa(d_trans, d_prefix, num_chunks);
    LexFindStartsArgs fa{ts.d_src, d_prefix, d_starts, n, num_chunks};
    METAL_CHECK(metal_launch("gpu_lexer", "k_lex_find_starts", grid, 256u, fa));
    METAL_CHECK(metal_event_record(&e1));

    LexCountArgs ca{ts.d_src, d_starts, d_counts, n, num_chunks};
    METAL_CHECK(metal_launch("gpu_lexer", "k_lex_count_chunks", grid, 256u, ca));
    METAL_CHECK(metal_memset(d_counts + num_chunks, 0, sizeof(uint32_t)));
    metal_exclusive_sum_u32(d_counts, d_offsets, num_chunks + 1u);

    uint32_t total_tokens = 0u;
    METAL_CHECK(metal_memcpy(&total_tokens, d_offsets + num_chunks, sizeof(uint32_t), metalMemcpyDeviceToHost));
    ts.total_tokens = total_tokens;

    if (total_tokens > ts.cap_tokens) {
        if (ts.d_kind)  METAL_CHECK(metal_free(ts.d_kind));
        if (ts.d_off)   METAL_CHECK(metal_free(ts.d_off));
        if (ts.d_len)   METAL_CHECK(metal_free(ts.d_len));
        if (ts.d_val)   METAL_CHECK(metal_free(ts.d_val));
        if (ts.d_flags) METAL_CHECK(metal_free(ts.d_flags));
        if (ts.d_match) METAL_CHECK(metal_free(ts.d_match));
        if (ts.d_depth) METAL_CHECK(metal_free(ts.d_depth));
        if (ts.d_line)  METAL_CHECK(metal_free(ts.d_line));
        ts.cap_tokens = total_tokens + (total_tokens >> 3) + 65536u;
        METAL_CHECK(metal_malloc_typed(&ts.d_kind,  (size_t)ts.cap_tokens * sizeof(uint8_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_off,   (size_t)ts.cap_tokens * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_len,   (size_t)ts.cap_tokens * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_val,   (size_t)ts.cap_tokens * sizeof(uint64_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_flags, (size_t)ts.cap_tokens * sizeof(uint16_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_match, (size_t)ts.cap_tokens * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc_typed(&ts.d_depth, (size_t)ts.cap_tokens * sizeof(int32_t)));
        ts.d_line = nullptr;
    }

    if (total_tokens > 0u) {
        LexEmitArgs ea{ts.d_src, d_starts, d_offsets, ts.d_kind, ts.d_off, ts.d_len, ts.d_flags, n, num_chunks};
        METAL_CHECK(metal_launch("gpu_lexer", "k_lex_emit_chunks", bgrid, LEX_BLOCK, ea));
        uint32_t tgrid = (total_tokens + 255u) / 256u;
        LexClassifyArgs cla{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags, total_tokens, 0u};
        METAL_CHECK(metal_launch("gpu_lexer", "k_lex_classify_tokens", tgrid, 256u, cla));
    }
    METAL_CHECK(metal_event_record(&e2));

    float ms1 = 0.0f, ms2 = 0.0f;
    METAL_CHECK(metal_event_elapsed_ms(&ms1, &e0, &e1));
    METAL_CHECK(metal_event_elapsed_ms(&ms2, &e1, &e2));
    out_dfa_ms = ms1;
    out_tok_ms = ms2;

    METAL_CHECK(metal_free(d_trans));
    METAL_CHECK(metal_free(d_prefix));
    METAL_CHECK(metal_free(d_starts));
    METAL_CHECK(metal_free(d_counts));
    METAL_CHECK(metal_free(d_offsets));
}

// ============================================================
// Stage 3: Metal GPU Structural Brace Indexer Launcher
// ============================================================
static void run_metal_structural_indexer(
    TokenStreamSoA& ts, TuDesc* d_tus, uint32_t num_tus, double& out_ms)
{
    uint32_t N = ts.total_tokens;
    if (N == 0u) { out_ms = 0.0; return; }

    MetalEvent e0, e1;
    METAL_CHECK(metal_event_record(&e0));

    uint32_t num_blocks = (N + IDX_TILE - 1u) / IDX_TILE;
    uint32_t eof_cap = num_tus + 4096u;

    int32_t*  d_blk_delta     = nullptr;
    int32_t*  d_blk_delta_pre = nullptr;
    uint32_t* d_blk_bcnt      = nullptr;
    uint32_t* d_blk_bcnt_pre  = nullptr;
    uint32_t* d_eof_raw       = nullptr;
    uint32_t* d_eof_sorted    = nullptr;
    uint32_t* d_num_eofs      = nullptr;
    int32_t*  d_tu_base_depth = nullptr;

    METAL_CHECK(metal_malloc_typed(&d_blk_delta,     (size_t)(num_blocks + 1u) * sizeof(int32_t)));
    METAL_CHECK(metal_malloc_typed(&d_blk_delta_pre, (size_t)(num_blocks + 1u) * sizeof(int32_t)));
    METAL_CHECK(metal_malloc_typed(&d_blk_bcnt,      (size_t)(num_blocks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_blk_bcnt_pre,  (size_t)(num_blocks + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_eof_raw,       (size_t)eof_cap * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_eof_sorted,    (size_t)eof_cap * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_num_eofs,      2u * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_tu_base_depth, (size_t)(num_tus + 1u) * sizeof(int32_t)));

    METAL_CHECK(metal_memset(d_num_eofs, 0, sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_blk_delta + num_blocks, 0, sizeof(int32_t)));
    METAL_CHECK(metal_memset(d_blk_bcnt  + num_blocks, 0, sizeof(uint32_t)));

    IdxBlockReduceArgs bra{ts.d_kind, d_blk_delta, d_blk_bcnt, d_eof_raw, d_num_eofs, N, eof_cap};
    METAL_CHECK(metal_launch("gpu_struct_index", "k_idx_block_reduce", num_blocks, IDX_THREADS, bra));

    metal_exclusive_sum_u32((const uint32_t*)d_blk_delta, (uint32_t*)d_blk_delta_pre, num_blocks + 1u);
    metal_exclusive_sum_u32(d_blk_bcnt, d_blk_bcnt_pre, num_blocks + 1u);

    uint32_t total_eofs = 0u, num_braces = 0u;
    METAL_CHECK(metal_memcpy(&total_eofs, d_num_eofs, sizeof(uint32_t), metalMemcpyDeviceToHost));
    METAL_CHECK(metal_memcpy(&num_braces, d_blk_bcnt_pre + num_blocks, sizeof(uint32_t), metalMemcpyDeviceToHost));
    if (total_eofs > eof_cap) total_eofs = eof_cap;

    uint32_t* d_eofs_final = d_eof_sorted;
    if (total_eofs > 1u) {
        metal_radix_sort_keys_u32(d_eof_raw, d_eof_sorted, total_eofs);
    } else if (total_eofs == 1u) {
        d_eofs_final = d_eof_raw;
    } else {
        METAL_CHECK(metal_memset(d_eof_sorted, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));
    }

    IdxFillTuArgs fta{d_eofs_final, ts.d_kind, d_blk_delta_pre, d_tus, d_tu_base_depth, num_tus, N};
    METAL_CHECK(metal_launch("gpu_struct_index", "k_idx_fill_tu_and_base_depth", (num_tus + 63u) / 64u, 64u, fta));

    bool use_u32_keys = (num_tus < 65536u && total_eofs < 65536u);
    uint32_t* d_vals_in  = nullptr;
    uint32_t* d_vals_out = nullptr;
    uint32_t b_alloc = num_braces ? num_braces : 1u;
    METAL_CHECK(metal_malloc_typed(&d_vals_in,  (size_t)b_alloc * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_vals_out, (size_t)b_alloc * sizeof(uint32_t)));

    if (use_u32_keys) {
        uint32_t* d_keys_in  = nullptr;
        uint32_t* d_keys_out = nullptr;
        METAL_CHECK(metal_malloc_typed(&d_keys_in,  (size_t)b_alloc * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc_typed(&d_keys_out, (size_t)b_alloc * sizeof(uint32_t)));
        IdxFusedEmitArgs fea{ts.d_kind, d_eofs_final, d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
                             ts.d_depth, ts.d_match, d_keys_in, nullptr, d_vals_in,
                             N, total_eofs, num_tus, 1u};
        METAL_CHECK(metal_launch("gpu_struct_index", "k_idx_fused_emit", num_blocks, IDX_THREADS, fea));
        if (num_braces >= 2u) {
            int tu_bits = 1;
            uint32_t max_tu = std::max(total_eofs, num_tus);
            while ((1u << tu_bits) <= max_tu && tu_bits < 16) tu_bits++;
            int end_bit = 16 + tu_bits;
            metal_radix_sort_pairs_u32(d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, false, 0, end_bit);
            IdxLinkArgs la{d_keys_out, nullptr, d_vals_out, ts.d_kind, ts.d_match, num_braces, 1u};
            METAL_CHECK(metal_launch("gpu_struct_index", "k_link_matched_braces", (num_braces + 255u) / 256u, 256u, la));
        }
        METAL_CHECK(metal_free(d_keys_in));
        METAL_CHECK(metal_free(d_keys_out));
    } else {
        uint64_t* d_keys_in  = nullptr;
        uint64_t* d_keys_out = nullptr;
        METAL_CHECK(metal_malloc_typed(&d_keys_in,  (size_t)b_alloc * sizeof(uint64_t)));
        METAL_CHECK(metal_malloc_typed(&d_keys_out, (size_t)b_alloc * sizeof(uint64_t)));
        IdxFusedEmitArgs fea{ts.d_kind, d_eofs_final, d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
                             ts.d_depth, ts.d_match, nullptr, d_keys_in, d_vals_in,
                             N, total_eofs, num_tus, 0u};
        METAL_CHECK(metal_launch("gpu_struct_index", "k_idx_fused_emit", num_blocks, IDX_THREADS, fea));
        if (num_braces >= 2u) {
            metal_radix_sort_pairs_u64(d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, false, 0, 64);
            IdxLinkArgs la{nullptr, d_keys_out, d_vals_out, ts.d_kind, ts.d_match, num_braces, 0u};
            METAL_CHECK(metal_launch("gpu_struct_index", "k_link_matched_braces", (num_braces + 255u) / 256u, 256u, la));
        }
        METAL_CHECK(metal_free(d_keys_in));
        METAL_CHECK(metal_free(d_keys_out));
    }

    METAL_CHECK(metal_event_record(&e1));
    float ms = 0.0f;
    METAL_CHECK(metal_event_elapsed_ms(&ms, &e0, &e1));
    out_ms = ms;

    METAL_CHECK(metal_free(d_vals_in));
    METAL_CHECK(metal_free(d_vals_out));
    METAL_CHECK(metal_free(d_blk_delta));
    METAL_CHECK(metal_free(d_blk_delta_pre));
    METAL_CHECK(metal_free(d_blk_bcnt));
    METAL_CHECK(metal_free(d_blk_bcnt_pre));
    METAL_CHECK(metal_free(d_eof_raw));
    METAL_CHECK(metal_free(d_eof_sorted));
    METAL_CHECK(metal_free(d_num_eofs));
    METAL_CHECK(metal_free(d_tu_base_depth));
}

// ============================================================
// Public compiler_api.hpp Frontend Entry Points
// ============================================================
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u pch=%d)\n", num_tus, d_tu_pch_id ? 1 : 0); fflush(stderr); }
    run_metal_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    prof.total_pp_bytes = ts.src_size;
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    run_metal_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    run_metal_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms)
{
    CompileProfile p{};
    run_metal_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, p.gpu_preprocess_ms, true, nullptr);
    run_metal_lexer(pch_ts, d_pch_tus, num_pchs, p.gpu_lex_dfa_ms, p.gpu_lex_tok_ms);
    run_metal_structural_indexer(pch_ts, d_pch_tus, num_pchs, p.gpu_struct_idx_ms);
    pch_ts.total_tokens = pch_ts.total_tokens;
    out_ms = p.gpu_preprocess_ms + p.gpu_lex_dfa_ms + p.gpu_lex_tok_ms + p.gpu_struct_idx_ms;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs, const std::vector<int32_t>& synth_pch_fids, double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0u) return;
    double t0 = now_ms();
    double p0_ms = 0.0;
    ensure_metal_pp_pass0(vfs, p0_ms);

    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_ptus, (size_t)K * sizeof(TuDesc)));
    METAL_CHECK(metal_memcpy(d_ptus, h_ptus.data(), (size_t)K * sizeof(TuDesc), metalMemcpyHostToDevice));

    const uint32_t MAX_VERS   = 65534u;
    const uint32_t GAP_CAP    = 1024u * 1024u;
    const uint32_t MAX_CHUNKS = 16384u;
    const uint32_t ONCE_WORDS = (vfs.num_files + 31u) / 32u + 16u;
    const uint32_t LINE_CAP   = 262144u;
    const uint32_t TMP_CAP    = 262144u;

    PpMacroVer* d_vers = nullptr; uint16_t* d_hash = nullptr; uint32_t* d_bloom = nullptr; uint32_t* d_once = nullptr;
    char* d_gap = nullptr; PpChunk* d_chunks = nullptr; PpIncFrame* d_inc = nullptr; PpIfFrame* d_if = nullptr;
    char* d_line = nullptr; char* d_tmp = nullptr; PpTuMem* d_tumems = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_vers,   (size_t)K * MAX_VERS * sizeof(PpMacroVer)));
    METAL_CHECK(metal_malloc_typed(&d_hash,   (size_t)K * PP_HASH_CAP * sizeof(uint16_t)));
    METAL_CHECK(metal_malloc_typed(&d_bloom,  (size_t)K * PP_BLOOM_WORDS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_once,   (size_t)K * ONCE_WORDS * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc_typed(&d_gap,    (size_t)K * GAP_CAP));
    METAL_CHECK(metal_malloc_typed(&d_chunks, (size_t)K * MAX_CHUNKS * sizeof(PpChunk)));
    METAL_CHECK(metal_malloc_typed(&d_inc,    (size_t)K * PP_MAX_INC_DEPTH * sizeof(PpIncFrame)));
    METAL_CHECK(metal_malloc_typed(&d_if,     (size_t)K * PP_MAX_IF_DEPTH * sizeof(PpIfFrame)));
    METAL_CHECK(metal_malloc_typed(&d_line,   (size_t)K * LINE_CAP));
    METAL_CHECK(metal_malloc_typed(&d_tmp,    (size_t)K * TMP_CAP));
    METAL_CHECK(metal_malloc_typed(&d_tumems, (size_t)K * sizeof(PpTuMem)));

    std::vector<PpTuMem> h_tm(K);
    for (uint32_t k = 0; k < K; k++) {
        PpTuMem& m = h_tm[k];
        memset(&m, 0, sizeof(m));
        m.vers = d_vers + (size_t)k * MAX_VERS; m.max_vers = MAX_VERS;
        m.hash_head = d_hash + (size_t)k * PP_HASH_CAP;
        m.bloom = d_bloom + (size_t)k * PP_BLOOM_WORDS;
        m.once_bits = d_once + (size_t)k * ONCE_WORDS; m.once_words = ONCE_WORDS;
        m.gap_buf = d_gap + (size_t)k * GAP_CAP; m.gap_cap = GAP_CAP;
        m.chunks = d_chunks + (size_t)k * MAX_CHUNKS; m.max_chunks = MAX_CHUNKS;
        m.inc_stk = d_inc + (size_t)k * PP_MAX_INC_DEPTH;
        m.if_stk = d_if + (size_t)k * PP_MAX_IF_DEPTH;
        m.line_buf = d_line + (size_t)k * LINE_CAP; m.line_cap = LINE_CAP;
        m.tmp_buf = d_tmp + (size_t)k * TMP_CAP; m.tmp_cap = TMP_CAP;
    }
    METAL_CHECK(metal_memcpy(d_tumems, h_tm.data(), (size_t)K * sizeof(PpTuMem), metalMemcpyHostToDevice));

    char* d_w_work = nullptr; char* d_w_out = nullptr; char* d_w_clean = nullptr;
    PpExpFrame* d_w_fr = nullptr; PpPendingCall* d_w_calls = nullptr; PpWorkerScratch* d_ws = nullptr;
    METAL_CHECK(metal_malloc_typed(&d_w_work,  (size_t)K * 512u * 1024u));
    METAL_CHECK(metal_malloc_typed(&d_w_out,   (size_t)K * 512u * 1024u));
    METAL_CHECK(metal_malloc_typed(&d_w_clean, (size_t)K * 128u * 1024u));
    METAL_CHECK(metal_malloc_typed(&d_w_fr,    (size_t)K * PP_MAX_EXP_FRAMES * sizeof(PpExpFrame)));
    METAL_CHECK(metal_malloc_typed(&d_w_calls, (size_t)K * 16u * sizeof(PpPendingCall)));
    METAL_CHECK(metal_malloc_typed(&d_ws,      (size_t)K * sizeof(PpWorkerScratch)));
    std::vector<PpWorkerScratch> h_ws(K);
    for (uint32_t k = 0; k < K; k++) {
        h_ws[k].work_buf  = d_w_work  + (size_t)k * 512u * 1024u; h_ws[k].work_cap  = 512u * 1024u;
        h_ws[k].out_buf   = d_w_out   + (size_t)k * 512u * 1024u; h_ws[k].out_cap   = 512u * 1024u;
        h_ws[k].clean_buf = d_w_clean + (size_t)k * 128u * 1024u; h_ws[k].clean_cap = 128u * 1024u;
        h_ws[k].frames    = d_w_fr    + (size_t)k * PP_MAX_EXP_FRAMES;
        h_ws[k].calls     = d_w_calls + (size_t)k * 16u;
        h_ws[k].counter   = k * 100000u;
    }
    METAL_CHECK(metal_memcpy(d_ws, h_ws.data(), (size_t)K * sizeof(PpWorkerScratch), metalMemcpyHostToDevice));

    PpPass1Args p1a{vfs, d_ptus, d_tumems, d_ws, g_pp_cache.d_dirs, g_pp_cache.d_file_index,
                    g_pp_cache.d_defs, g_pp_cache.d_vparams, g_pp_cache.d_vmd_text,
                    g_pp_cache.d_pool_cnt + 0, g_pp_cache.d_predef_ids, g_pp_cache.d_pool_cnt + 3,
                    nullptr, nullptr, K, g_pp_cache.max_defs};
    METAL_CHECK(metal_launch("gpu_preprocess", "k_pp_tu_skeleton", K, 128u, p1a));
    METAL_CHECK(metal_sync());
    save_metal_pch_tumems(d_tumems, K, ONCE_WORDS, MAX_VERS);

    metal_free(d_ws); metal_free(d_w_calls); metal_free(d_w_fr); metal_free(d_w_clean); metal_free(d_w_out); metal_free(d_w_work);
    metal_free(d_tumems); metal_free(d_tmp); metal_free(d_line); metal_free(d_if); metal_free(d_inc);
    metal_free(d_chunks); metal_free(d_gap); metal_free(d_once); metal_free(d_bloom); metal_free(d_hash); metal_free(d_vers);
    metal_free(d_ptus);
    out_ms = now_ms() - t0;
}

void gpu_frontend_invalidate_pp_cache() { g_pp_cache.invalidate(); }
void gpu_frontend_release_cache()       { g_pp_cache.invalidate(); g_pp_pool.release_all(); }
