#include "compiler_api.hpp"
#include "metal_runtime.h"
#include "metal_primitives.h"
#include "host_asm_emit.hpp"
#include "host_elf_merge.hpp"
#include <chrono>
#include <vector>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <unordered_set>

// ============================================================
// Exact Host Mirrors of src/metal/arch_d.metal & gpu_ir.metal.h POD Structs
// (verified by static_asserts below!)
// ============================================================
namespace mtl_d {

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;
    uint8_t  is_complete;
    uint8_t  is_packed;
    uint8_t  flags_vla_as;
    uint16_t align;
    uint32_t size;
    uint32_t base;
    uint32_t array_len;
    uint32_t members_start;
    uint32_t members_count;
    uint32_t ptr_tid;
};

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;
    uint8_t  bit_offset;
    uint8_t  bit_width;
    uint8_t  is_anon;
    uint8_t  pad;
};

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
};

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint8_t  is_exec;
    uint8_t  is_write;
    uint8_t  is_nobits;
    uint8_t  pad;
    uint32_t align;
    uint32_t size;
    uint32_t reloc_cnt;
};

struct CustomDataItem {
    uint32_t sym_id;
    uint32_t data_off;
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;
    uint8_t  sec_idx;
    uint8_t  pad[3];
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

struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;
    uint8_t  linkage;
    uint8_t  section;
    uint8_t  is_defined;
    uint8_t  is_referenced;
    uint8_t  is_weak;
    uint8_t  is_alias;
    uint8_t  is_inline_asm;
    int64_t  val;
    int32_t  next_hash;
    uint32_t asm_name_off;
    uint32_t asm_name_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t body_start;
    uint32_t body_end;
};

static constexpr uint32_t TU_SYM_HASH_CAP = 16384u;

struct TuEnv {
    uint64_t types;
    uint32_t num_types;
    uint32_t max_types;

    uint64_t fields;
    uint32_t num_fields;
    uint32_t max_fields;

    uint64_t params;
    uint32_t num_params;
    uint32_t max_params;

    uint64_t syms;
    uint32_t num_syms;
    uint32_t max_syms;
    uint64_t sym_hash;
    uint64_t tag_hash;

    uint64_t rodata;
    uint32_t rodata_size;
    uint32_t rodata_cap;

    uint64_t data;
    uint32_t data_size;
    uint32_t data_cap;

    uint32_t bss_size;
    uint32_t _pad_bss;

    uint64_t data_relocs;
    uint32_t num_data_relocs;
    uint32_t max_data_relocs;

    uint64_t synth_names;
    uint32_t synth_used;
    uint32_t synth_cap;

    uint32_t single_threaded;
    uint32_t sym_hash_ro;
    uint32_t compile_flags;
    uint32_t _pad_cf;

    uint64_t custom_secs;
    uint32_t num_custom_secs;
    uint32_t max_custom_secs;
    uint64_t cdata_items;
    uint32_t num_cdata_items;
    uint32_t max_cdata_items;

    uint64_t asm_text;
    uint32_t asm_text_used;
    uint32_t asm_text_cap;
    uint32_t top_asm_offs[64];
    uint32_t top_asm_lens[64];
    uint32_t num_top_asms;
    uint32_t has_real_asm;
    uint64_t hot_cache;
    uint64_t wave_src;
    uint64_t pch_src;
    uint8_t  pack_align;
    uint8_t  pack_sp;
    uint8_t  pack_stk[8];
    uint8_t  _pad_end[6];
};

struct DeclScratch {
    FuncParamRec param_stack[512];
    uint32_t     param_sp;
    uint32_t     _pad;
};

struct LocalVar {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    int32_t  rbp_off;
    uint8_t  kind;
    uint8_t  known_kind;
    int16_t  prev_local;
    int32_t  known_sym_id;
    int64_t  enum_val;
};

struct LocalTypedefEntry {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t type_id;
};

struct SwitchCaseRec {
    int64_t  val;
    int64_t  hi_val;
    uint32_t target_pos;
    uint8_t  is_default;
    uint8_t  is_range;
    uint16_t pad;
};

struct SwitchFrame {
    uint32_t dispatch_jmp;
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    uint32_t local_base;
    uint8_t  is_switch;
    uint8_t  pad[3];
};

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

struct ExprVal {
    uint32_t type_id;
    uint8_t  is_lval;
    uint8_t  bit_off;
    uint8_t  bit_width;
    uint8_t  addr_space;
};

struct ArgSlot {
    uint32_t tid;
    int32_t  rbp_off;
    uint8_t  cls_lo;
    uint8_t  cls_hi;
    uint8_t  n_eb;
    uint8_t  is_agg_mem;
};

struct CallState {
    uint32_t fn_tid;
    uint32_t rtid;
    int32_t  direct_sym;
    int32_t  ret_slot;
    int32_t  f_before_args;
    uint32_t nparams;
    uint32_t nargs;
    uint8_t  ret_mem;
    uint8_t  is_var;
    uint8_t  pad[2];
    ArgSlot  args[32];
};

struct FuncVmFrame {
    uint8_t  kind;
    uint8_t  phase;
    uint8_t  op;
    uint8_t  flag;
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    int32_t  i0;
    int32_t  i1;
    ExprVal  ev;
};

struct AsmOp {
    uint64_t name_hash;
    uint32_t name_off, name_len;
    uint32_t expr_s, expr_e;
    uint32_t expr_tid;
    uint32_t sym_id;
    int64_t  imm_val;
    int32_t  addr_slot;
    int32_t  val_slot;
    uint32_t lbl_off, lbl_len;
    uint8_t  kind;
    uint8_t  reg;
    uint8_t  size_bytes;
    uint8_t  is_output;
    uint8_t  addr_space;
    uint8_t  is_rw;
    uint8_t  is_early;
    uint8_t  cc_code;
    uint8_t  allow_reg;
    uint8_t  allow_mem;
    uint8_t  allow_imm;
    uint8_t  want_qreg;
    uint8_t  is_reg_var;
    int8_t   fixed_reg;
    int8_t   tied_to;
    uint8_t  pad0;
};

struct AsmScratch {
    AsmOp    ops[24];
    char     tpl[4096];
    char     inst[8192];
    uint32_t tpl_tok_s;
    uint32_t tpl_tok_e;
    uint32_t saved_end;
    uint32_t after_semi;
    uint32_t clobber_mask;
    uint32_t used_regs;
    int32_t  n_ops;
    int32_t  n_outputs;
    int32_t  cur_op;
    int32_t  csave_slot[5];
    uint8_t  is_goto;
    uint8_t  pad[3];
};

struct InlineCallFrame {
    uint32_t saved_pos;
    uint32_t saved_end;
    uint32_t saved_ret_tid;
    uint32_t saved_ret_base;
    uint32_t saved_fn_lbase;
    uint32_t saved_inline_id;
    int32_t  saved_sret;
    uint32_t callee_tid;
    uint32_t callee_rtid;
    uint32_t callee_bs;
    uint32_t callee_be;
    uint32_t nparams;
    uint32_t nargs;
    uint32_t cur_arg;
    uint32_t pstart;
    uint32_t pad0;
    uint32_t arg_s[16];
    uint32_t arg_e[16];
    int32_t  pslot[16];
    uint32_t ptids[16];
    int64_t  pcval[16];
    int32_t  pksym[16];
    uint8_t  pknown[16];
};

struct FuncScratch {
    int16_t           local_hash[256];
    uint32_t          scope_base[64];
    uint32_t          ltypedef_base[64];
    int32_t           scope_frame_base[64];
    uint32_t          scope_label_base[64];
    LocalVar          locals[2048];
    LocalTypedefEntry ltypedefs[128];
    uint32_t          break_patches[1024];
    uint32_t          cont_patches[512];
    SwitchCaseRec     cases[1024];
    SwitchFrame       switches[32];
    LoopFrame         loops[64];
    LabelRec          labels[1024];
    GotoPatch         gotos[2048];
    uint32_t          ret_patches[512];
    FuncVmFrame       vm_stack[512];
    ExprVal           val_stack[256];
    CallState         call_stack[16];
    DeclScratch       dscr;
    AsmScratch        asm_st[2];
    InlineCallFrame   inline_stack[6];
};

struct IrOp {
    uint8_t  op;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  flags;
    uint32_t aux;
    uint64_t imm;
};

struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint16_t used_callee_mask;
    uint16_t pad;
    int32_t  callee_save_base;
};

static constexpr uint32_t PAR_MAX_FUNCS           = 64u;
static constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32u;
static constexpr uint32_t PAR_MAX_CHUNKS          = 1024u;
static constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 1024u;

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  default_pos;
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t _pad;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  pad0;
    uint8_t  pad1;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_scope_depth;
    uint32_t _pad2;

    LocalVar          snap_locals[2048];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[128];
    uint32_t          snap_scope_base[64];
    uint32_t          snap_ltypedef_base[64];
    int32_t           snap_scope_frame_base[64];
    uint32_t          snap_scope_label_base[64];
    LabelRec          skel_labels[1024];
    GotoPatch         skel_gotos[2048];
};

struct ParPlanArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_par_funcs;
    uint64_t d_par_chunks;
    uint64_t d_job_par_id;
    uint64_t d_par_ctrl;
    uint32_t cand_n;
    uint32_t par_min_toks;
    uint32_t par_min_region;
    uint32_t max_par_chunks;
};

struct ParStitchArgs {
    uint64_t d_src;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint64_t d_par_funcs;
    uint64_t d_par_chunks;
    uint64_t d_fallback_jids;
    uint64_t d_fallback_cnt;
    uint32_t n_par_funcs;
    uint32_t ir_arena_cap;
};

struct ArchDParseSkelArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_scratches;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint64_t d_par_funcs;
    uint32_t n_par_funcs;
    uint32_t ir_arena_cap;
};

struct ArchDParseChunksRestArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_job_par_id;
    uint64_t d_next_chunk;
    uint64_t d_next_job;
    uint64_t d_scratches;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint64_t d_par_funcs;
    uint64_t d_par_chunks;
    uint32_t n_par_chunks;
    uint32_t num_jobs;
    uint32_t ir_arena_cap;
    uint32_t _pad;
};

struct ReachSeedArgs {
    uint64_t d_ts;
    uint64_t d_flat_raw;
    uint64_t d_tu_offsets;
    uint64_t d_tu_counts;
    uint64_t d_envs;
    uint64_t d_sym_to_job;
    uint64_t d_job_alive;
    uint64_t d_bfs_queue;
    uint64_t d_q_tail;
    uint32_t num_tus;
    uint32_t max_syms_tu;
};

struct ReachExpandArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_flat_raw;
    uint64_t d_envs;
    uint64_t d_sym_to_job;
    uint64_t d_front_curr;
    uint64_t d_job_alive;
    uint64_t d_bfs_queue;
    uint64_t d_q_tail;
    uint32_t front_cnt;
    uint32_t max_syms_tu;
};

struct ReachPruneCountArgs {
    uint64_t d_flat_raw;
    uint64_t d_tu_offsets;
    uint64_t d_tu_counts;
    uint64_t d_envs;
    uint64_t d_job_alive;
    uint64_t d_live_tu_cnt;
    uint32_t num_tus;
    uint32_t pad;
};

struct ReachCompactArgs {
    uint64_t d_flat_raw;
    uint64_t d_tu_offsets;
    uint64_t d_tu_counts;
    uint64_t d_live_tu_off;
    uint64_t d_live_tu_cnt;
    uint64_t d_job_alive;
    uint64_t d_tus;
    uint64_t d_live_jobs;
    uint64_t d_sort_keys;
    uint64_t d_sort_vals;
    uint32_t num_tus;
    uint32_t pad;
};

struct PostIrPruneArgs {
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_ir_meta;
    uint64_t d_ir_arena;
    uint64_t d_src;
    uint64_t d_sym_to_job;
    uint64_t d_post_alive;
    uint32_t num_tus;
    uint32_t max_syms_tu;
};

struct ClassifyInlinesArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_bfs_queue;
    uint64_t d_job_alive;
    uint32_t num_jobs;
    uint32_t pad;
};

struct ArchDParseFallbackArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_fallback_jids;
    uint64_t d_scratches;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint32_t n_fb;
    uint32_t ir_arena_cap;
};

struct TagPchEnvOffsetsArgs {
    uint64_t d_pch_envs;
    uint64_t d_pch_raw_jobs;
    uint64_t d_pch_fcnt;
    uint32_t num_pchs;
    uint32_t pch_max_jobs;
};

struct ClonePchEnvsArgs {
    uint64_t d_pch_envs;
    uint64_t d_pch_raw_jobs;
    uint64_t d_pch_fcnt;
    uint64_t d_tu_pch_id;
    uint64_t d_envs;
    uint64_t d_raw_jobs;
    uint64_t d_tu_func_counts;
    uint32_t pch_max_jobs;
    uint32_t max_jobs_per_tu;
    uint32_t num_tus;
    uint32_t _pad;
};

// Kernel argument structs (MUST match src/metal/arch_d.metal & gpu_decl_kernels.metal.h & gpu_elf.metal.h)
static constexpr uint32_t DHC_SYM_CAP = 512u;
static constexpr uint32_t DHC_TAG_CAP = 256u;

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP];
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];
    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];
    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

struct DeferredFuncDecl {
    uint32_t tu_id;
    uint32_t start_pos;
    uint32_t end_pos;
    uint32_t body_e;
    uint32_t sym_id;
    uint32_t job_slot;
    uint8_t  is_def;
    uint8_t  skip;
    uint16_t quick_flags;
    uint32_t _pad;
};

struct DeferredStructDef {
    uint32_t tu_id;
    uint32_t tid;
    uint32_t lbrace;
    uint32_t rbrace;
    uint16_t sflags;
    uint16_t salign;
    uint8_t  is_union;
    uint8_t  done;
    uint8_t  parsed;
    uint8_t  pack_align;
};

struct DeferredGlobalInit {
    uint32_t tu_id;
    uint32_t sid;
    uint32_t decl_tid;
    uint32_t doff;
    uint32_t sz;
    uint32_t al;
    uint32_t lbrace;
    uint32_t rbrace;
    uint8_t  vsec;
    uint8_t  pad[3];
};

static constexpr uint32_t GIANT_W           = 16u;
static constexpr uint32_t MAX_GIANT_TUS     = 192u;
static constexpr uint32_t MAX_PRE_PER_CHUNK = 3072u;

struct PreDeclItem {
    uint32_t start_pos;
    uint32_t end_pos;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t meta;
    uint32_t extra;
};

static_assert(sizeof(DeclHotCache) == 16000, "DeclHotCache size mismatch");
static_assert(sizeof(DeferredFuncDecl) == 32, "DeferredFuncDecl size mismatch");
static_assert(sizeof(DeferredStructDef) == 24, "DeferredStructDef size mismatch");
static_assert(sizeof(DeferredGlobalInit) == 36, "DeferredGlobalInit size mismatch");
static_assert(sizeof(PreDeclItem) == 24, "PreDeclItem size mismatch");

struct DeclGiantPrescanArgs {
    uint64_t d_ts;
    uint64_t d_tus;
    uint64_t d_giant_tus;
    uint64_t d_pre_items;
    uint64_t d_pre_cnts;
    uint32_t n_giant;
    uint32_t _pad;
};

struct DeclPassArgs {
    uint64_t d_ts;
    uint64_t d_tus;
    uint64_t d_tu_order;
    uint64_t d_envs;
    uint64_t d_raw_jobs;
    uint64_t d_tu_func_counts;
    uint64_t d_decl_scratches;
    uint64_t d_def_funcs;
    uint64_t d_def_func_cnt;
    uint64_t d_def_structs;
    uint64_t d_def_struct_cnt;
    uint64_t d_def_inits;
    uint64_t d_def_init_cnt;
    uint64_t d_tu_giant_idx;
    uint64_t d_pre_items;
    uint64_t d_pre_cnts;
    uint32_t num_tus;
    uint32_t max_jobs_per_tu;
    uint32_t max_def_funcs;
    uint32_t max_def_structs;
    uint32_t max_def_inits;
    uint32_t _pad;
};

struct DeclDeferredStructsFastArgs {
    uint64_t d_ts;
    uint64_t d_def_structs;
    uint64_t d_def_struct_cnt;
    uint64_t d_envs;
    uint64_t d_slow_structs;
    uint64_t d_slow_cnt;
    uint32_t max_def_structs;
    uint32_t _pad;
};

struct DeclDeferredStructsSlowArgs {
    uint64_t d_ts;
    uint64_t d_def_structs;
    uint64_t d_slow_structs;
    uint64_t d_def_struct_cnt;
    uint64_t d_next_struct;
    uint64_t d_unparsed_cnt;
    uint64_t d_envs;
    uint64_t d_decl_scratches;
    uint64_t d_fbufs;
    uint32_t n_work;
    uint32_t max_def_structs;
    uint32_t scan_all;
    uint32_t fbuf_cap;
};

struct DeclDeferredStructsLayoutArgs {
    uint64_t d_def_structs;
    uint64_t d_def_struct_cnt;
    uint64_t d_pending_cnt;
    uint64_t d_envs;
    uint32_t max_def_structs;
    uint32_t force_complete;
};

struct DeclDeferredFuncsFastArgs {
    uint64_t d_ts;
    uint64_t d_def_funcs;
    uint64_t d_def_func_cnt;
    uint64_t d_envs;
    uint64_t d_raw_jobs;
    uint64_t d_slow_funcs;
    uint64_t d_slow_cnt;
    uint32_t max_def_funcs;
    uint32_t max_jobs_per_tu;
};

struct DeclDeferredFuncsSlowArgs {
    uint64_t d_ts;
    uint64_t d_def_funcs;
    uint64_t d_slow_funcs;
    uint64_t d_next_func;
    uint64_t d_envs;
    uint64_t d_raw_jobs;
    uint64_t d_decl_scratches;
    uint32_t n_slow;
    uint32_t max_def_funcs;
    uint32_t max_jobs_per_tu;
    uint32_t _pad;
};

struct DeclDeferredInitsArgs {
    uint64_t d_ts;
    uint64_t d_def_inits;
    uint64_t d_def_init_cnt;
    uint64_t d_envs;
    uint32_t max_def_inits;
    uint32_t _pad;
};

struct CompactFuncJobsArgs {
    uint64_t d_raw_jobs;
    uint64_t d_tu_counts;
    uint64_t d_tu_offsets;
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_flat_jobs;
    uint64_t d_sort_keys;
    uint64_t d_sort_vals;
    uint32_t num_tus;
    uint32_t max_jobs_per_tu;
};

struct ArchDParseToIrArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_next_job;
    uint64_t d_scratches;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint32_t num_jobs;
    uint32_t ir_arena_cap;
};

struct ArchDOptRegallocArgs {
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_envs;
    uint64_t d_next_job;
    uint64_t d_ir_arena;
    uint64_t d_meta;
    uint32_t num_jobs;
    uint32_t pad;
};

struct ArchDLowerX86Args {
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_next_job;
    uint64_t d_ir_arena;
    uint64_t d_meta;
    uint64_t d_ir_to_byte;
    uint64_t d_code_arena;
    uint64_t d_code_bump;
    uint64_t d_reloc_arena;
    uint64_t d_reloc_bump;
    uint32_t num_jobs;
    uint32_t code_arena_cap;
    uint32_t reloc_arena_cap;
    uint32_t pad;
};

struct ArchDLowerArm64Args {
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_envs;
    uint64_t d_next_job;
    uint64_t d_ir_arena;
    uint64_t d_meta;
    uint64_t d_ir_to_byte;
    uint64_t d_code_arena;
    uint64_t d_code_bump;
    uint64_t d_reloc_arena;
    uint64_t d_reloc_bump;
    uint32_t num_jobs;
    uint32_t code_arena_cap;
    uint32_t reloc_arena_cap;
    uint32_t pad;
};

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
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_reloc_arena;
    uint64_t d_src;
    uint64_t d_out;
    uint64_t d_tu_sizes;
    uint64_t d_func_rel_off;
    uint32_t num_tus;
    uint32_t total_jobs;
};

struct MachoEmitTusArgs {
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_code_arena;
    uint64_t d_reloc_arena;
    uint64_t d_src;
    uint64_t d_out;
    uint64_t d_tu_offsets;
    uint64_t d_buf;
    uint64_t d_sym_to_idx;
    uint32_t num_tus;
    uint32_t max_syms_per_tu;
};

struct MachoEmitFuncsArgs {
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_code_arena;
    uint64_t d_reloc_arena;
    uint64_t d_out;
    uint64_t d_buf;
    uint64_t d_sym_to_idx;
    uint64_t d_func_rel_off;
    uint32_t num_jobs;
    uint32_t max_syms_per_tu;
};

struct ElfLayoutArgs {
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_src;
    uint64_t d_out;
    uint64_t d_tu_elf_sizes;
    uint32_t num_tus;
    uint32_t total_jobs;
};

struct ElfEmitTusArgs {
    uint64_t d_tus;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_code_arena;
    uint64_t d_reloc_arena;
    uint64_t d_src;
    uint64_t d_out;
    uint64_t d_tu_elf_offsets;
    uint64_t d_elf_buf;
    uint64_t d_sym_to_elf_all;
    uint32_t num_tus;
    uint32_t max_syms_per_tu;
    uint32_t emit_text_inline;
    uint32_t pad;
};

struct ElfEmitFuncsArgs {
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_code_arena;
    uint64_t d_reloc_arena;
    uint64_t d_out;
    uint64_t d_elf_buf;
    uint64_t d_sym_to_elf_all;
    uint32_t num_jobs;
    uint32_t max_syms_per_tu;
};

static_assert(sizeof(TypeRec) == 32, "TypeRec size mismatch");
static_assert(sizeof(FieldRec) == 32, "FieldRec size mismatch");
static_assert(sizeof(FuncParamRec) == 24, "FuncParamRec size mismatch");
static_assert(sizeof(CustomSecRec) == 32, "CustomSecRec size mismatch");
static_assert(sizeof(CustomDataItem) == 24, "CustomDataItem size mismatch");
static_assert(sizeof(RelocRec) == 16, "RelocRec size mismatch");
static_assert(sizeof(ElfOutputDesc) == 48, "ElfOutputDesc size mismatch");
static_assert(sizeof(SymRec) == 72, "SymRec size mismatch");
static_assert(sizeof(FuncJob) == 52, "FuncJob size mismatch");
static_assert(sizeof(IrOp) == 16, "IrOp size mismatch");
static_assert(sizeof(IrFuncMeta) == 16, "IrFuncMeta size mismatch");

static constexpr uint32_t LEAN_MAX_IR_OPS  = 3072u;
static constexpr uint32_t LEAN_MAX_SCOPES  = 24u;
static constexpr uint32_t LEAN_MAX_PATCHES = 64u;
static constexpr uint32_t LEAN_MAX_LOOPS   = 12u;
static constexpr uint32_t LEAN_MAX_LABELS  = 24u;
static constexpr uint32_t LEAN_MAX_GOTOS   = 48u;
static constexpr uint32_t LEAN_MAX_TOKS    = 2048u;
static constexpr uint32_t LEAN_MAX_CASES   = 96u;

struct LeanLoop {
    uint32_t brk_s;
    uint32_t cnt_s;
    uint8_t  is_sw;
    uint8_t  pad[3];
};

struct LeanCase {
    int64_t  val;
    uint32_t pos;
    uint32_t pad;
};

struct LeanWarpBuf {
    IrOp     ops[LEAN_MAX_IR_OPS];
    uint32_t sbase[LEAN_MAX_SCOPES];
    uint32_t ret_p[LEAN_MAX_PATCHES];
    uint32_t brk_p[LEAN_MAX_PATCHES];
    uint32_t cnt_p[LEAN_MAX_PATCHES];
    LeanLoop loops[LEAN_MAX_LOOPS];
    uint64_t lbl_nh[LEAN_MAX_LABELS];
    uint32_t lbl_pos[LEAN_MAX_LABELS];
    uint64_t goto_nh[LEAN_MAX_GOTOS];
    uint32_t goto_ir[LEAN_MAX_GOTOS];
    LeanCase sw_cases[LEAN_MAX_CASES];
};

struct ArchDParseLeanArgs {
    uint64_t d_ts;
    uint64_t d_pch_ts;
    uint64_t d_envs;
    uint64_t d_jobs;
    uint64_t d_sorted_job_idx;
    uint64_t d_next_lean;
    uint64_t d_job_par_id;
    uint64_t d_lean_bufs;
    uint64_t d_ir_arena;
    uint64_t d_ir_bump;
    uint64_t d_meta;
    uint64_t d_lean_stats;
    uint32_t num_jobs;
    uint32_t ir_arena_cap;
    uint32_t max_toks;
    uint32_t _pad;
};

static_assert(sizeof(LeanWarpBuf) == 52560, "LeanWarpBuf size mismatch");
static_assert(sizeof(ArchDParseLeanArgs) == 112, "ArchDParseLeanArgs size mismatch");

} // namespace mtl_d

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

struct MetalPoolBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
    void* ensure(size_t bytes) {
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) METAL_CHECK(metal_free(ptr));
            size_t alloc = (bytes + 65535u) & ~((size_t)65535u);
            METAL_CHECK(metal_malloc(&ptr, alloc));
            cap = alloc;
        }
        return ptr;
    }
    void release() {
        if (ptr) { METAL_CHECK(metal_free(ptr)); ptr = nullptr; cap = 0; }
    }
};

struct ArchDPool {
    MetalPoolBuf decl_scratches, def_funcs, def_structs, def_inits, slow_idx, struct_fbufs, decl_ctrl, tu_order;
    MetalPoolBuf giant_tus, tu_giant_idx, pre_items, pre_cnts;
    MetalPoolBuf all_types, all_fields, all_params, all_syms, all_shash, all_thash;
    MetalPoolBuf all_rodata, all_data, all_drelocs, all_synth, all_csecs, all_cdata, all_asm_txt;
    MetalPoolBuf envs, ts, pch_ts, raw_jobs, fcnt, foff;
    MetalPoolBuf jobs, live_jobs, keys_in, keys_out, vals_in, vals_out;
    MetalPoolBuf sym_to_job, job_alive, bfs_queue, q_tail, live_tu_cnt, live_tu_off;
    MetalPoolBuf ir_arena, ir_meta, ir_to_byte, code_arena, reloc_arena, bumps, scratches;
    MetalPoolBuf par_funcs, par_chunks, job_par_id, par_ctrl, fallback_jids, post_alive;
    MetalPoolBuf lean_bufs, lean_stats;
    MetalPoolBuf mo_out, mo_szs, mo_offs, mo_buf, func_rel_off;
    MetalPoolBuf elf_out, elf_szs, elf_offs, elf_buf, sym_map;

    void release_all() {
        decl_scratches.release(); def_funcs.release(); def_structs.release(); def_inits.release();
        slow_idx.release(); struct_fbufs.release(); decl_ctrl.release(); tu_order.release();
        giant_tus.release(); tu_giant_idx.release(); pre_items.release(); pre_cnts.release();
        all_types.release(); all_fields.release(); all_params.release(); all_syms.release();
        all_shash.release(); all_thash.release();
        all_rodata.release(); all_data.release(); all_drelocs.release(); all_synth.release();
        all_csecs.release(); all_cdata.release(); all_asm_txt.release();
        envs.release(); ts.release(); pch_ts.release(); raw_jobs.release(); fcnt.release(); foff.release();
        jobs.release(); live_jobs.release(); keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release();
        sym_to_job.release(); job_alive.release(); bfs_queue.release(); q_tail.release();
        live_tu_cnt.release(); live_tu_off.release();
        ir_arena.release(); ir_meta.release(); ir_to_byte.release();
        code_arena.release(); reloc_arena.release(); bumps.release(); scratches.release();
        par_funcs.release(); par_chunks.release(); job_par_id.release(); par_ctrl.release();
        fallback_jids.release(); post_alive.release();
        lean_bufs.release(); lean_stats.release();
        mo_out.release(); mo_szs.release(); mo_offs.release(); mo_buf.release(); func_rel_off.release();
        elf_out.release(); elf_szs.release(); elf_offs.release(); elf_buf.release(); sym_map.release();
    }
};

static ArchDPool g_arch_d_pool;

void gpu_arch_d_release_pool() {
    g_arch_d_pool.release_all();
}

static void run_decl_pipeline_metal(
    const char* lib_name,
    const TokenStreamSoA& ts,
    void* d_ts,
    TuDesc* d_tus,
    void* d_envs,
    void* d_raw_jobs,
    void* d_fcnt,
    uint32_t num_tus,
    uint32_t max_jobs_per_tu,
    uint32_t sm_count,
    bool decl_prof,
    double& out_3a_ms, double& out_3bs_ms, double& out_3bf_ms, double& out_3bi_ms,
    uint32_t& out_ndf, uint32_t& out_nds, uint32_t& out_ndi,
    void*& out_decl_scratches)
{
    uint32_t max_def_funcs   = std::min(2097152u, std::max(65536u, std::max(ts.total_tokens / 8u, num_tus * 12288u)));
    uint32_t max_def_structs = std::min(524288u,  std::max(32768u, num_tus * 2048u));
    uint32_t max_def_inits   = std::min(131072u,  std::max(16384u, num_tus * 512u));
    uint32_t slow_cap        = std::max(max_def_funcs, max_def_structs);
    uint32_t p3b_w           = std::min(256u, std::max(64u, sm_count * 6u));
    uint32_t decl_workers    = std::max(num_tus, p3b_w);
    constexpr uint32_t STRUCT_FBUF_CAP = 512u;

    void* d_decl_scratches = g_arch_d_pool.decl_scratches.ensure((size_t)decl_workers * sizeof(mtl_d::DeclScratch));
    void* d_def_funcs      = g_arch_d_pool.def_funcs.ensure((size_t)max_def_funcs * sizeof(mtl_d::DeferredFuncDecl));
    void* d_def_structs    = g_arch_d_pool.def_structs.ensure((size_t)max_def_structs * sizeof(mtl_d::DeferredStructDef));
    void* d_def_inits      = g_arch_d_pool.def_inits.ensure((size_t)max_def_inits * sizeof(mtl_d::DeferredGlobalInit));
    void* d_slow_idx       = g_arch_d_pool.slow_idx.ensure((size_t)slow_cap * sizeof(uint32_t));
    void* d_struct_fbufs   = g_arch_d_pool.struct_fbufs.ensure((size_t)p3b_w * STRUCT_FBUF_CAP * sizeof(mtl_d::FieldRec));
    void* d_decl_ctrl      = g_arch_d_pool.decl_ctrl.ensure(16u * sizeof(uint32_t));
    METAL_CHECK(metal_memset(d_decl_ctrl, 0,    16u * sizeof(uint32_t)));

    // LPT TU scheduling by tok_count descending + select Giant TUs for Multi-Warp Pre-Scan!
    void* d_tu_order     = nullptr;
    void* d_giant_tus    = nullptr;
    void* d_tu_giant_idx = nullptr;
    void* d_pre_items    = nullptr;
    void* d_pre_cnts     = nullptr;
    uint32_t n_giant     = 0u;
    const uint32_t giant_thresh = (num_tus <= 8u) ? 32000u : 180000u;
    std::vector<TuDesc> h_tus_ord;
    std::vector<uint32_t> h_tu_order;
    std::vector<uint32_t> h_giant_tus;
    if (num_tus > 1u || decl_prof) {
        h_tus_ord.resize(num_tus);
        METAL_CHECK(metal_memcpy(h_tus_ord.data(), d_tus, (size_t)num_tus * sizeof(TuDesc), metalMemcpyDeviceToHost));
        h_tu_order.resize(num_tus);
        for (uint32_t i = 0; i < num_tus; i++) h_tu_order[i] = i;
        std::sort(h_tu_order.begin(), h_tu_order.end(), [&](uint32_t x, uint32_t y) {
            return h_tus_ord[x].tok_count > h_tus_ord[y].tok_count;
        });
        if (num_tus > 1u) {
            d_tu_order = g_arch_d_pool.tu_order.ensure((size_t)num_tus * sizeof(uint32_t));
            METAL_CHECK(metal_memcpy(d_tu_order, h_tu_order.data(), (size_t)num_tus * sizeof(uint32_t), metalMemcpyHostToDevice));
        }
        uint32_t top_n = std::min(num_tus, mtl_d::MAX_GIANT_TUS);
        for (uint32_t i = 0; i < top_n; i++) {
            uint32_t tu = h_tu_order[i];
            if (h_tus_ord[tu].tok_count >= giant_thresh) h_giant_tus.push_back(tu);
            else break;
        }
    } else if (num_tus == 1u && ts.total_tokens >= giant_thresh) {
        h_giant_tus.push_back(0u);
    }

    n_giant = (uint32_t)h_giant_tus.size();
    if (n_giant > 0u) {
        std::vector<int32_t> h_gmap(num_tus, -1);
        for (uint32_t g = 0; g < n_giant; g++) h_gmap[h_giant_tus[g]] = (int32_t)g;
        d_giant_tus    = g_arch_d_pool.giant_tus.ensure((size_t)n_giant * sizeof(uint32_t));
        d_tu_giant_idx = g_arch_d_pool.tu_giant_idx.ensure((size_t)num_tus * sizeof(int32_t));
        d_pre_items    = g_arch_d_pool.pre_items.ensure((size_t)n_giant * mtl_d::GIANT_W * mtl_d::MAX_PRE_PER_CHUNK * sizeof(mtl_d::PreDeclItem));
        d_pre_cnts     = g_arch_d_pool.pre_cnts.ensure((size_t)n_giant * mtl_d::GIANT_W * sizeof(uint32_t));
        METAL_CHECK(metal_memcpy(d_giant_tus, h_giant_tus.data(), (size_t)n_giant * sizeof(uint32_t), metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(d_tu_giant_idx, h_gmap.data(), (size_t)num_tus * sizeof(int32_t), metalMemcpyHostToDevice));
    }

    double tpre_ms = 0.0;
    double t3a_0 = now_ms();
    if (n_giant > 0u) {
        mtl_d::DeclGiantPrescanArgs gpa{};
        gpa.d_ts        = (uint64_t)d_ts;
        gpa.d_tus       = (uint64_t)d_tus;
        gpa.d_giant_tus = (uint64_t)d_giant_tus;
        gpa.d_pre_items = (uint64_t)d_pre_items;
        gpa.d_pre_cnts  = (uint64_t)d_pre_cnts;
        gpa.n_giant     = n_giant;
        gpa._pad        = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_decl_giant_prescan", n_giant * mtl_d::GIANT_W, 32, gpa));
        if (decl_prof) {
            METAL_CHECK(metal_sync());
            tpre_ms = now_ms() - t3a_0;
        }
    }
    {
        mtl_d::DeclPassArgs da{};
        da.d_ts = (uint64_t)d_ts;
        da.d_tus = (uint64_t)d_tus;
        da.d_tu_order = (uint64_t)d_tu_order;
        da.d_envs = (uint64_t)d_envs;
        da.d_raw_jobs = (uint64_t)d_raw_jobs;
        da.d_tu_func_counts = (uint64_t)d_fcnt;
        da.d_decl_scratches = (uint64_t)d_decl_scratches;
        da.d_def_funcs = (uint64_t)d_def_funcs;
        da.d_def_func_cnt = (uint64_t)d_decl_ctrl + 0ull;
        da.d_def_structs = (uint64_t)d_def_structs;
        da.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
        da.d_def_inits = (uint64_t)d_def_inits;
        da.d_def_init_cnt = (uint64_t)d_decl_ctrl + 8ull;
        da.d_tu_giant_idx = (uint64_t)d_tu_giant_idx;
        da.d_pre_items = (uint64_t)d_pre_items;
        da.d_pre_cnts = (uint64_t)d_pre_cnts;
        da.num_tus = num_tus;
        da.max_jobs_per_tu = max_jobs_per_tu;
        da.max_def_funcs = max_def_funcs;
        da.max_def_structs = max_def_structs;
        da.max_def_inits = max_def_inits;
        da._pad = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_decl_pass", num_tus, 1, da));
    }
    METAL_CHECK(metal_sync());
    out_3a_ms = now_ms() - t3a_0;

    uint32_t h_dctrl[16] = {};
    METAL_CHECK(metal_memcpy(h_dctrl, d_decl_ctrl, sizeof(h_dctrl), metalMemcpyDeviceToHost));
    if (h_dctrl[0] > max_def_funcs || h_dctrl[1] > max_def_structs || h_dctrl[2] > max_def_inits) {
        fprintf(stderr, "[GPUCC WARN] Deferred decl overflow: funcs=%u/%u structs=%u/%u inits=%u/%u\n",
                h_dctrl[0], max_def_funcs, h_dctrl[1], max_def_structs, h_dctrl[2], max_def_inits);
    }
    uint32_t n_def_funcs   = std::min(h_dctrl[0], max_def_funcs);
    uint32_t n_def_structs = std::min(h_dctrl[1], max_def_structs);
    uint32_t n_def_inits   = std::min(h_dctrl[2], max_def_inits);

    double tbs0 = now_ms();
    if (n_def_structs > 0u) {
        uint32_t s_chunks = std::max(1u, (n_def_structs + 31u) >> 5);
        uint32_t s_grid = std::min(s_chunks, 256u);
        mtl_d::DeclDeferredStructsFastArgs sfa{};
        sfa.d_ts = (uint64_t)d_ts;
        sfa.d_def_structs = (uint64_t)d_def_structs;
        sfa.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
        sfa.d_envs = (uint64_t)d_envs;
        sfa.d_slow_structs = (uint64_t)d_slow_idx;
        sfa.d_slow_cnt = (uint64_t)d_decl_ctrl + 12ull;
        sfa.max_def_structs = max_def_structs;
        METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_structs_fast", s_grid, 32, sfa));
        METAL_CHECK(metal_sync());

        uint32_t n_slow_s = 0u;
        METAL_CHECK(metal_memcpy(&n_slow_s, (uint8_t*)d_decl_ctrl + 12u, sizeof(uint32_t), metalMemcpyDeviceToHost));
        n_slow_s = std::min(n_slow_s, max_def_structs);

        uint32_t zero_u = 0u;
        if (n_slow_s > 0u) {
            METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 16u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
            METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 20u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
            mtl_d::DeclDeferredStructsSlowArgs ssa{};
            ssa.d_ts = (uint64_t)d_ts;
            ssa.d_def_structs = (uint64_t)d_def_structs;
            ssa.d_slow_structs = (uint64_t)d_slow_idx;
            ssa.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
            ssa.d_next_struct = (uint64_t)d_decl_ctrl + 16ull;
            ssa.d_unparsed_cnt = (uint64_t)d_decl_ctrl + 20ull;
            ssa.d_envs = (uint64_t)d_envs;
            ssa.d_decl_scratches = (uint64_t)d_decl_scratches;
            ssa.d_fbufs = (uint64_t)d_struct_fbufs;
            ssa.n_work = n_slow_s;
            ssa.max_def_structs = max_def_structs;
            ssa.scan_all = 0u;
            ssa.fbuf_cap = STRUCT_FBUF_CAP;
            METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_structs_slow", std::min(p3b_w, n_slow_s), 1, ssa));
            METAL_CHECK(metal_sync());
        }

        for (int outer = 0; outer < 4; outer++) {
            uint32_t pending = 0u;
            for (int pass = 0; pass < 16; pass++) {
                METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 24u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
                mtl_d::DeclDeferredStructsLayoutArgs la{};
                la.d_def_structs = (uint64_t)d_def_structs;
                la.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
                la.d_pending_cnt = (uint64_t)d_decl_ctrl + 24ull;
                la.d_envs = (uint64_t)d_envs;
                la.max_def_structs = max_def_structs;
                la.force_complete = (outer == 3 && pass == 15) ? 1u : 0u;
                uint32_t lg = std::max(1u, (n_def_structs + 63u) / 64u);
                METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_structs_layout", std::min(lg, 256u), 64, la));
                METAL_CHECK(metal_sync());
                METAL_CHECK(metal_memcpy(&pending, (uint8_t*)d_decl_ctrl + 24u, sizeof(uint32_t), metalMemcpyDeviceToHost));
                if (pending == 0u) break;
            }
            uint32_t unparsed = 0u;
            METAL_CHECK(metal_memcpy(&unparsed, (uint8_t*)d_decl_ctrl + 20u, sizeof(uint32_t), metalMemcpyDeviceToHost));
            if (unparsed == 0u) break;

            METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 16u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
            METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 20u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
            mtl_d::DeclDeferredStructsSlowArgs ssa{};
            ssa.d_ts = (uint64_t)d_ts;
            ssa.d_def_structs = (uint64_t)d_def_structs;
            ssa.d_slow_structs = (uint64_t)d_slow_idx;
            ssa.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
            ssa.d_next_struct = (uint64_t)d_decl_ctrl + 16ull;
            ssa.d_unparsed_cnt = (uint64_t)d_decl_ctrl + 20ull;
            ssa.d_envs = (uint64_t)d_envs;
            ssa.d_decl_scratches = (uint64_t)d_decl_scratches;
            ssa.d_fbufs = (uint64_t)d_struct_fbufs;
            ssa.n_work = n_def_structs;
            ssa.max_def_structs = max_def_structs;
            ssa.scan_all = 1u;
            ssa.fbuf_cap = STRUCT_FBUF_CAP;
            METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_structs_slow", std::min(p3b_w, n_def_structs), 1, ssa));
            METAL_CHECK(metal_sync());
        }
    }
    out_3bs_ms = now_ms() - tbs0;

    double tbf0 = now_ms();
    if (n_def_funcs > 0u) {
        uint32_t f_chunks = std::max(1u, (n_def_funcs + 31u) >> 5);
        uint32_t f_grid = std::min(f_chunks, 256u);
        mtl_d::DeclDeferredFuncsFastArgs ffa{};
        ffa.d_ts = (uint64_t)d_ts;
        ffa.d_def_funcs = (uint64_t)d_def_funcs;
        ffa.d_def_func_cnt = (uint64_t)d_decl_ctrl + 0ull;
        ffa.d_envs = (uint64_t)d_envs;
        ffa.d_raw_jobs = (uint64_t)d_raw_jobs;
        ffa.d_slow_funcs = (uint64_t)d_slow_idx;
        ffa.d_slow_cnt = (uint64_t)d_decl_ctrl + 28ull;
        ffa.max_def_funcs = max_def_funcs;
        ffa.max_jobs_per_tu = max_jobs_per_tu;
        METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_funcs_fast", f_grid, 32, ffa));
        METAL_CHECK(metal_sync());

        uint32_t n_slow_f = 0u;
        METAL_CHECK(metal_memcpy(&n_slow_f, (uint8_t*)d_decl_ctrl + 28u, sizeof(uint32_t), metalMemcpyDeviceToHost));
        n_slow_f = std::min(n_slow_f, max_def_funcs);
        if (n_slow_f > 0u) {
            uint32_t zero_u = 0u;
            METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 32u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
            mtl_d::DeclDeferredFuncsSlowArgs fsa{};
            fsa.d_ts = (uint64_t)d_ts;
            fsa.d_def_funcs = (uint64_t)d_def_funcs;
            fsa.d_slow_funcs = (uint64_t)d_slow_idx;
            fsa.d_next_func = (uint64_t)d_decl_ctrl + 32ull;
            fsa.d_envs = (uint64_t)d_envs;
            fsa.d_raw_jobs = (uint64_t)d_raw_jobs;
            fsa.d_decl_scratches = (uint64_t)d_decl_scratches;
            fsa.n_slow = n_slow_f;
            fsa.max_def_funcs = max_def_funcs;
            fsa.max_jobs_per_tu = max_jobs_per_tu;
            METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_funcs_slow", std::min(p3b_w, n_slow_f), 1, fsa));
            METAL_CHECK(metal_sync());
        }
    }
    out_3bf_ms = now_ms() - tbf0;

    double tbi0 = now_ms();
    if (n_def_inits > 0u) {
        mtl_d::DeclDeferredInitsArgs ia{};
        ia.d_ts = (uint64_t)d_ts;
        ia.d_def_inits = (uint64_t)d_def_inits;
        ia.d_def_init_cnt = (uint64_t)d_decl_ctrl + 8ull;
        ia.d_envs = (uint64_t)d_envs;
        ia.max_def_inits = max_def_inits;
        METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_inits", n_def_inits, 32, ia));
        METAL_CHECK(metal_sync());
    }
    out_3bi_ms = now_ms() - tbi0;
    out_ndf = n_def_funcs; out_nds = n_def_structs; out_ndi = n_def_inits;

    if (decl_prof) {
        uint32_t t0 = (h_tu_order.size() > 0) ? h_tus_ord[h_tu_order[0]].tok_count : 0u;
        uint32_t t1 = (h_tu_order.size() > 1) ? h_tus_ord[h_tu_order[1]].tok_count : 0u;
        uint32_t t2 = (h_tu_order.size() > 2) ? h_tus_ord[h_tu_order[2]].tok_count : 0u;
        fprintf(stderr, "[DECL-PROF] pre=%.2fms(g=%u) 3A=%.2fms 3B-S=%.2fms(%u) 3B-F=%.2fms(%u) 3B-I=%.2fms(%u) top3_toks=[%u,%u,%u]\n",
                tpre_ms, n_giant, out_3a_ms, out_3bs_ms, n_def_structs, out_3bf_ms, n_def_funcs, out_3bi_ms, n_def_inits, t0, t1, t2);
    }

    out_decl_scratches = d_decl_scratches;
}

void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0u) return;
    auto t0 = now_ms();

    bool is_arm64 = (compile_flags & CF_TARGET_ARM64_DARWIN) != 0u;
    const char* lib_name = is_arm64 ? "arch_d_arm64" : "arch_d";
    METAL_CHECK(metal_preload_library(lib_name));

    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        std::memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    METAL_CHECK(metal_malloc((void**)&d_ptus, sizeof(TuDesc) * K));
    METAL_CHECK(metal_memcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, metalMemcpyHostToDevice));

    double fe_ms = 0.0;
    gpu_run_frontend_pchs(vfs, d_ptus, K, out_pch.pch_ts, fe_ms);

    uint32_t avg_pch_toks = out_pch.pch_ts.total_tokens / (K ? K : 1u);
    bool small_pch = (avg_pch_toks < 60000u);
    bool wide_pch  = (!small_pch && K >= 8u);
    const uint32_t P_TYPES  = small_pch ? 8192u  : (wide_pch ? 32768u : 49152u);
    const uint32_t P_FIELDS = small_pch ? 16384u : (wide_pch ? 65536u : 98304u);
    const uint32_t P_PARAMS = small_pch ? 16384u : (wide_pch ? 65536u : 98304u);
    const uint32_t P_SYMS   = small_pch ? 8192u  : (wide_pch ? 36864u : 49152u);
    const uint32_t P_RODATA = small_pch ? (64u * 1024u) : (256u * 1024u);
    const uint32_t P_DATA   = small_pch ? (64u * 1024u) : (256u * 1024u);
    const uint32_t P_DRELOC = small_pch ? 2048u  : 8192u;
    const uint32_t P_SYNTH  = small_pch ? (16u * 1024u) : (64u * 1024u);
    const uint32_t P_ASMTXT = small_pch ? (16u * 1024u) : (64u * 1024u);
    const uint32_t P_JOBS   = small_pch ? 4096u  : (wide_pch ? 20480u : 24576u);
    const uint32_t P_CSECS  = 64u;
    const uint32_t P_CDATA  = 4096u;

    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off_types   = 0;
    size_t off_fields  = align256(off_types   + sizeof(mtl_d::TypeRec) * K * P_TYPES);
    size_t off_params  = align256(off_fields  + sizeof(mtl_d::FieldRec) * K * P_FIELDS);
    size_t off_rodata  = align256(off_params  + sizeof(mtl_d::FuncParamRec) * K * P_PARAMS);
    size_t off_drelocs = align256(off_rodata  + (size_t)K * P_RODATA);
    size_t off_synth   = align256(off_drelocs + sizeof(mtl_d::RelocRec) * K * P_DRELOC);
    size_t off_csecs   = align256(off_synth   + (size_t)K * P_SYNTH);
    size_t off_cdata   = align256(off_csecs   + sizeof(mtl_d::CustomSecRec) * K * P_CSECS);
    size_t off_asmtxt  = align256(off_cdata   + sizeof(mtl_d::CustomDataItem) * K * P_CDATA);
    size_t off_envs    = align256(off_asmtxt  + (size_t)K * P_ASMTXT);
    size_t off_jobs    = align256(off_envs    + sizeof(mtl_d::TuEnv) * K);
    size_t off_shash   = align256(off_jobs    + sizeof(FuncJob) * K * P_JOBS);
    size_t off_thash   = align256(off_shash   + sizeof(int32_t) * K * mtl_d::TU_SYM_HASH_CAP);
    size_t end_ff      = align256(off_thash   + sizeof(int32_t) * K * mtl_d::TU_SYM_HASH_CAP);
    size_t off_data    = end_ff;
    size_t off_syms    = align256(off_data    + (size_t)K * P_DATA);
    size_t off_fcnt    = align256(off_syms    + sizeof(mtl_d::SymRec) * K * P_SYMS);
    size_t total_slab  = align256(off_fcnt    + sizeof(uint32_t) * K);

    uint8_t* d_slab = nullptr;
    METAL_CHECK(metal_malloc((void**)&d_slab, total_slab));
    out_pch.d_slab_types   = d_slab + off_types;
    out_pch.d_slab_fields  = d_slab + off_fields;
    out_pch.d_slab_params  = d_slab + off_params;
    out_pch.d_slab_rodata  = d_slab + off_rodata;
    out_pch.d_slab_drelocs = d_slab + off_drelocs;
    out_pch.d_slab_synth   = d_slab + off_synth;
    out_pch.d_slab_csecs   = d_slab + off_csecs;
    out_pch.d_slab_cdata   = d_slab + off_cdata;
    out_pch.d_slab_asmtxt  = d_slab + off_asmtxt;
    out_pch.d_pch_envs     = d_slab + off_envs;
    out_pch.d_pch_raw_jobs = d_slab + off_jobs;
    out_pch.d_slab_shash   = d_slab + off_shash;
    out_pch.d_slab_thash   = d_slab + off_thash;
    out_pch.d_slab_data    = d_slab + off_data;
    out_pch.d_slab_syms    = d_slab + off_syms;
    out_pch.d_pch_fcnt     = (uint32_t*)(d_slab + off_fcnt);

    METAL_CHECK(metal_memset(d_slab + off_shash, 0xFF, end_ff - off_shash));
    METAL_CHECK(metal_memset(d_slab + off_data,  0x00, total_slab - off_data));
    METAL_CHECK(metal_memset(out_pch.d_slab_csecs, 0x00, sizeof(mtl_d::CustomSecRec) * K * P_CSECS));
    METAL_CHECK(metal_memset(out_pch.d_slab_cdata, 0x00, sizeof(mtl_d::CustomDataItem) * K * P_CDATA));

    void* d_pch_ts = nullptr;
    METAL_CHECK(metal_malloc(&d_pch_ts, sizeof(TokenStreamSoA)));
    METAL_CHECK(metal_memcpy(d_pch_ts, &out_pch.pch_ts, sizeof(TokenStreamSoA), metalMemcpyHostToDevice));

    std::vector<mtl_d::TuEnv> hp(K);
    for (uint32_t k = 0; k < K; k++) {
        mtl_d::TuEnv& e = hp[k];
        std::memset(&e, 0, sizeof(e));
        e.types           = (uint64_t)out_pch.d_slab_types   + (uint64_t)k * P_TYPES * sizeof(mtl_d::TypeRec);
        e.max_types       = P_TYPES;
        e.fields          = (uint64_t)out_pch.d_slab_fields  + (uint64_t)k * P_FIELDS * sizeof(mtl_d::FieldRec);
        e.max_fields      = P_FIELDS;
        e.params          = (uint64_t)out_pch.d_slab_params  + (uint64_t)k * P_PARAMS * sizeof(mtl_d::FuncParamRec);
        e.max_params      = P_PARAMS;
        e.syms            = (uint64_t)out_pch.d_slab_syms    + (uint64_t)k * P_SYMS * sizeof(mtl_d::SymRec);
        e.max_syms        = P_SYMS;
        e.sym_hash        = (uint64_t)out_pch.d_slab_shash   + (uint64_t)k * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t);
        e.tag_hash        = (uint64_t)out_pch.d_slab_thash   + (uint64_t)k * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t);
        e.rodata          = (uint64_t)out_pch.d_slab_rodata  + (uint64_t)k * P_RODATA;
        e.rodata_cap      = P_RODATA;
        e.data            = (uint64_t)out_pch.d_slab_data    + (uint64_t)k * P_DATA;
        e.data_cap        = P_DATA;
        e.data_relocs     = (uint64_t)out_pch.d_slab_drelocs + (uint64_t)k * P_DRELOC * sizeof(mtl_d::RelocRec);
        e.max_data_relocs = P_DRELOC;
        e.synth_names     = (uint64_t)out_pch.d_slab_synth   + (uint64_t)k * P_SYNTH;
        e.synth_cap       = P_SYNTH;
        e.custom_secs     = (uint64_t)out_pch.d_slab_csecs   + (uint64_t)k * P_CSECS * sizeof(mtl_d::CustomSecRec);
        e.max_custom_secs = P_CSECS;
        e.cdata_items     = (uint64_t)out_pch.d_slab_cdata   + (uint64_t)k * P_CDATA * sizeof(mtl_d::CustomDataItem);
        e.max_cdata_items = P_CDATA;
        e.asm_text        = (uint64_t)out_pch.d_slab_asmtxt  + (uint64_t)k * P_ASMTXT;
        e.asm_text_cap    = P_ASMTXT;
        e.hot_cache       = 0ull; // k_decl_pass uses on-chip threadgroup DeclHotCacheTG!
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.wave_src        = (uint64_t)out_pch.pch_ts.d_src;
        e.pch_src         = (uint64_t)out_pch.pch_ts.d_src;
    }
    METAL_CHECK(metal_memcpy(out_pch.d_pch_envs, hp.data(), sizeof(mtl_d::TuEnv) * K, metalMemcpyHostToDevice));

    uint32_t sm_count = (uint32_t)metal_dev_info_get().sm_count;
    double m3a = 0.0, m3bs = 0.0, m3bf = 0.0, m3bi = 0.0;
    uint32_t ndf = 0, nds = 0, ndi = 0;
    void* d_dscr = nullptr;
    run_decl_pipeline_metal(lib_name, out_pch.pch_ts, d_pch_ts, d_ptus, out_pch.d_pch_envs,
                            out_pch.d_pch_raw_jobs, out_pch.d_pch_fcnt, K, P_JOBS,
                            sm_count, (getenv("GPUCC_DECL_PROFILE") != nullptr),
                            m3a, m3bs, m3bf, m3bi, ndf, nds, ndi, d_dscr);
    (void)d_dscr;
    metal_free(d_pch_ts);

    mtl_d::TagPchEnvOffsetsArgs ta{};
    ta.d_pch_envs     = (uint64_t)out_pch.d_pch_envs;
    ta.d_pch_raw_jobs = (uint64_t)out_pch.d_pch_raw_jobs;
    ta.d_pch_fcnt     = (uint64_t)out_pch.d_pch_fcnt;
    ta.num_pchs       = K;
    ta.pch_max_jobs   = P_JOBS;
    METAL_CHECK(metal_launch(lib_name, "k_tag_pch_env_offsets", K, 256, ta));
    METAL_CHECK(metal_sync());

    std::vector<mtl_d::TuEnv> hp_post(K);
    METAL_CHECK(metal_memcpy(hp_post.data(), out_pch.d_pch_envs, sizeof(mtl_d::TuEnv) * K, metalMemcpyDeviceToHost));
    uint32_t max_syms = 0u;
    for (uint32_t k = 0; k < K; k++) {
        if (hp_post[k].num_syms > max_syms) max_syms = hp_post[k].num_syms;
    }
    out_pch.h_pch_src.clear();
    metal_free(d_ptus);

    out_pch.num_pchs     = K;
    out_pch.pch_max_jobs = P_JOBS;
    out_pch.max_pch_syms = max_syms;
    out_ms = now_ms() - t0;
    if (getenv("GPUCC_TRACE")) {
        fprintf(stderr, "[TRACE-PCH] Built %u PCHs in %.2fms (fe=%.2fms, decl=%.2fms, pch_toks=%u, pch_src=%.2fMB, max_syms=%u)\n",
                K, out_ms, fe_ms, out_ms - fe_ms, out_pch.pch_ts.total_tokens, out_pch.pch_ts.src_size / 1048576.0, max_syms);
        fflush(stderr);
    }
}

void gpu_release_multi_pch(GpuPchContext& p) {
    if (p.pch_ts.d_src) metal_free(p.pch_ts.d_src);
    if (p.pch_ts.d_kind) {
        metal_free(p.pch_ts.d_kind); metal_free(p.pch_ts.d_off); metal_free(p.pch_ts.d_len); metal_free(p.pch_ts.d_val);
        metal_free(p.pch_ts.d_flags); metal_free(p.pch_ts.d_match); metal_free(p.pch_ts.d_depth); metal_free(p.pch_ts.d_line);
    }
    if (p.d_slab_types) metal_free(p.d_slab_types);
    p.d_pch_envs = nullptr; p.d_pch_raw_jobs = nullptr; p.d_pch_fcnt = nullptr;
    p.d_slab_types = nullptr; p.d_slab_fields = nullptr; p.d_slab_params = nullptr; p.d_slab_syms = nullptr;
    p.d_slab_shash = nullptr; p.d_slab_thash = nullptr; p.d_slab_rodata = nullptr; p.d_slab_data = nullptr;
    p.d_slab_drelocs = nullptr; p.d_slab_synth = nullptr; p.d_slab_csecs = nullptr; p.d_slab_cdata = nullptr;
    p.d_slab_asmtxt = nullptr;
    p.h_pch_src.clear();
    p.pch_ts = {};
    p.num_pchs = 0u;
    p.pch_max_jobs = 0u;
    p.max_pch_syms = 0u;
}

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id)
{
    bool is_arm64 = (compile_flags & CF_TARGET_ARM64_DARWIN) != 0u;
    const char* lib_name = is_arm64 ? "arch_d_arm64" : "arch_d";
    METAL_CHECK(metal_preload_library(lib_name));

    bool use_pch = (pch != nullptr && pch->num_pchs > 0u && d_tu_pch_id != nullptr);
    TokenStreamSoA pch_ts{};
    void* d_pch_ts = nullptr;
    if (use_pch) {
        pch_ts = pch->pch_ts;
        d_pch_ts = g_arch_d_pool.pch_ts.ensure(sizeof(TokenStreamSoA));
        METAL_CHECK(metal_memcpy(d_pch_ts, &pch_ts, sizeof(TokenStreamSoA), metalMemcpyHostToDevice));
    }

    uint32_t avg_tok = ts.total_tokens / (num_tus ? num_tus : 1u);
    bool heavy_tu = (avg_tok > 120000u) || (use_pch && pch->max_pch_syms > 6000u) || (num_tus <= 8u && ts.total_tokens > 200000u) || ((compile_flags & CF_KERNEL_MODEL) != 0u);
    bool single_giant = (num_tus <= 8u && ts.total_tokens > 200000u);
    bool tight_multi  = (num_tus >= 32u && !single_giant);
    const uint32_t MAX_TYPES_TU  = heavy_tu ? 65536u  : 16384u;
    const uint32_t MAX_FIELDS_TU = heavy_tu ? 131072u : 32768u;
    const uint32_t MAX_PARAMS_TU = heavy_tu ? 131072u : 32768u;
    const uint32_t MAX_SYMS_TU   = heavy_tu ? 65536u  : 16384u;
    const uint32_t MAX_RODATA_TU = single_giant ? (8u * 1024u * 1024u) : (tight_multi ? (512u * 1024u) : (2u * 1024u * 1024u));
    const uint32_t MAX_DATA_TU   = single_giant ? (8u * 1024u * 1024u) : (tight_multi ? (768u * 1024u) : (2u * 1024u * 1024u));
    const uint32_t MAX_DRELOC_TU = heavy_tu ? (tight_multi ? 16384u : 65536u) : 32768u;
    const uint32_t MAX_SYNTH_TU  = single_giant ? (1024u * 1024u) : (tight_multi ? (128u * 1024u) : (256u * 1024u));
    const uint32_t MAX_CSECS_TU   = 64u;
    const uint32_t MAX_CDATA_TU   = 4096u;
    const uint32_t MAX_ASM_TXT_TU = (heavy_tu || (compile_flags & CF_KERNEL_MODEL)) ? (512u * 1024u) : (128u * 1024u);
    const uint32_t MAX_JOBS_TU    = heavy_tu ? 24576u : 8192u;

    void* d_all_types      = g_arch_d_pool.all_types.ensure((size_t)num_tus * MAX_TYPES_TU  * sizeof(mtl_d::TypeRec));
    void* d_all_fields     = g_arch_d_pool.all_fields.ensure((size_t)num_tus * MAX_FIELDS_TU * sizeof(mtl_d::FieldRec));
    void* d_all_params     = g_arch_d_pool.all_params.ensure((size_t)num_tus * MAX_PARAMS_TU * sizeof(mtl_d::FuncParamRec));
    void* d_all_syms       = g_arch_d_pool.all_syms.ensure((size_t)num_tus * MAX_SYMS_TU   * sizeof(mtl_d::SymRec));
    void* d_all_shash      = g_arch_d_pool.all_shash.ensure((size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t));
    void* d_all_thash      = g_arch_d_pool.all_thash.ensure((size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t));
    void* d_all_rodata     = g_arch_d_pool.all_rodata.ensure((size_t)num_tus * MAX_RODATA_TU);
    void* d_all_data       = g_arch_d_pool.all_data.ensure((size_t)num_tus * MAX_DATA_TU);
    void* d_all_drelocs    = g_arch_d_pool.all_drelocs.ensure((size_t)num_tus * MAX_DRELOC_TU * sizeof(mtl_d::RelocRec));
    void* d_all_synth      = g_arch_d_pool.all_synth.ensure((size_t)num_tus * MAX_SYNTH_TU);
    void* d_all_csecs      = g_arch_d_pool.all_csecs.ensure((size_t)num_tus * MAX_CSECS_TU  * sizeof(mtl_d::CustomSecRec));
    void* d_all_cdata      = g_arch_d_pool.all_cdata.ensure((size_t)num_tus * MAX_CDATA_TU  * sizeof(mtl_d::CustomDataItem));
    void* d_all_asm_txt    = g_arch_d_pool.all_asm_txt.ensure((size_t)num_tus * MAX_ASM_TXT_TU);
    void* d_envs           = g_arch_d_pool.envs.ensure((size_t)num_tus * sizeof(mtl_d::TuEnv));
    void* d_ts             = g_arch_d_pool.ts.ensure(sizeof(TokenStreamSoA));

    if (!use_pch) {
        METAL_CHECK(metal_memset(d_all_shash,  0xFF, (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
        METAL_CHECK(metal_memset(d_all_thash,  0xFF, (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
        METAL_CHECK(metal_memset(d_all_data,   0x00, (size_t)num_tus * MAX_DATA_TU));
    }
    METAL_CHECK(metal_memset(d_all_csecs,      0x00, (size_t)num_tus * MAX_CSECS_TU * sizeof(mtl_d::CustomSecRec)));
    METAL_CHECK(metal_memset(d_all_cdata,      0x00, (size_t)num_tus * MAX_CDATA_TU * sizeof(mtl_d::CustomDataItem)));
    METAL_CHECK(metal_memcpy(d_ts, &ts, sizeof(TokenStreamSoA), metalMemcpyHostToDevice));

    std::vector<mtl_d::TuEnv> h_envs(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        mtl_d::TuEnv& e = h_envs[t];
        std::memset(&e, 0, sizeof(e));
        e.types           = (uint64_t)d_all_types   + (uint64_t)t * MAX_TYPES_TU  * sizeof(mtl_d::TypeRec);
        e.max_types       = MAX_TYPES_TU;
        e.fields          = (uint64_t)d_all_fields  + (uint64_t)t * MAX_FIELDS_TU * sizeof(mtl_d::FieldRec);
        e.max_fields      = MAX_FIELDS_TU;
        e.params          = (uint64_t)d_all_params  + (uint64_t)t * MAX_PARAMS_TU * sizeof(mtl_d::FuncParamRec);
        e.max_params      = MAX_PARAMS_TU;
        e.syms            = (uint64_t)d_all_syms    + (uint64_t)t * MAX_SYMS_TU   * sizeof(mtl_d::SymRec);
        e.max_syms        = MAX_SYMS_TU;
        e.sym_hash        = (uint64_t)d_all_shash   + (uint64_t)t * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t);
        e.tag_hash        = (uint64_t)d_all_thash   + (uint64_t)t * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t);
        e.rodata          = (uint64_t)d_all_rodata  + (uint64_t)t * MAX_RODATA_TU;
        e.rodata_cap      = MAX_RODATA_TU;
        e.data            = (uint64_t)d_all_data    + (uint64_t)t * MAX_DATA_TU;
        e.data_cap        = MAX_DATA_TU;
        e.data_relocs     = (uint64_t)d_all_drelocs + (uint64_t)t * MAX_DRELOC_TU * sizeof(mtl_d::RelocRec);
        e.max_data_relocs = MAX_DRELOC_TU;
        e.synth_names     = (uint64_t)d_all_synth   + (uint64_t)t * MAX_SYNTH_TU;
        e.synth_cap       = MAX_SYNTH_TU;
        e.custom_secs     = (uint64_t)d_all_csecs   + (uint64_t)t * MAX_CSECS_TU * sizeof(mtl_d::CustomSecRec);
        e.max_custom_secs = MAX_CSECS_TU;
        e.cdata_items     = (uint64_t)d_all_cdata   + (uint64_t)t * MAX_CDATA_TU * sizeof(mtl_d::CustomDataItem);
        e.max_cdata_items = MAX_CDATA_TU;
        e.asm_text        = (uint64_t)d_all_asm_txt + (uint64_t)t * MAX_ASM_TXT_TU;
        e.asm_text_cap    = MAX_ASM_TXT_TU;
        e.hot_cache       = 0ull; // k_decl_pass uses on-chip threadgroup DeclHotCacheTG!
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.wave_src        = (uint64_t)ts.d_src;
        e.pch_src         = use_pch ? (uint64_t)pch_ts.d_src : 0ull;
    }
    METAL_CHECK(metal_memcpy(d_envs, h_envs.data(), sizeof(mtl_d::TuEnv) * num_tus, metalMemcpyHostToDevice));

    void* d_raw_jobs = g_arch_d_pool.raw_jobs.ensure((size_t)num_tus * MAX_JOBS_TU * sizeof(FuncJob));
    void* d_fcnt     = g_arch_d_pool.fcnt.ensure((num_tus + 1u) * sizeof(uint32_t));
    void* d_foff     = g_arch_d_pool.foff.ensure((num_tus + 1u) * sizeof(uint32_t));
    METAL_CHECK(metal_memset(d_fcnt, 0,   (num_tus + 1u) * sizeof(uint32_t)));

    double t0 = now_ms();
    if (use_pch) {
        mtl_d::ClonePchEnvsArgs cpa{};
        cpa.d_pch_envs       = (uint64_t)pch->d_pch_envs;
        cpa.d_pch_raw_jobs   = (uint64_t)pch->d_pch_raw_jobs;
        cpa.d_pch_fcnt       = (uint64_t)pch->d_pch_fcnt;
        cpa.d_tu_pch_id      = (uint64_t)d_tu_pch_id;
        cpa.d_envs           = (uint64_t)d_envs;
        cpa.d_raw_jobs       = (uint64_t)d_raw_jobs;
        cpa.d_tu_func_counts = (uint64_t)d_fcnt;
        cpa.pch_max_jobs     = pch->pch_max_jobs;
        cpa.max_jobs_per_tu  = MAX_JOBS_TU;
        cpa.num_tus          = num_tus;
        cpa._pad             = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_clone_pch_envs", num_tus, 256, cpa));
        METAL_CHECK(metal_sync());
    }

    uint32_t sm_count = (uint32_t)metal_dev_info_get().sm_count;
    const bool decl_prof = (getenv("GPUCC_DECL_PROFILE") != nullptr);
    double t3a_ms = 0.0, t3bs_ms = 0.0, t3bf_ms = 0.0, t3bi_ms = 0.0;
    uint32_t n_def_funcs = 0, n_def_structs = 0, n_def_inits = 0;
    void* d_decl_scratches = nullptr;
    run_decl_pipeline_metal(lib_name, ts, d_ts, d_tus, d_envs, d_raw_jobs, d_fcnt, num_tus, MAX_JOBS_TU,
                            sm_count, decl_prof,
                            t3a_ms, t3bs_ms, t3bf_ms, t3bi_ms, n_def_funcs, n_def_structs, n_def_inits,
                            d_decl_scratches);

    metal_exclusive_sum_u32((const uint32_t*)d_fcnt, (uint32_t*)d_foff, num_tus + 1u);
    uint32_t total_funcs = 0;
    METAL_CHECK(metal_memcpy(&total_funcs, (uint8_t*)d_foff + num_tus * sizeof(uint32_t), sizeof(uint32_t), metalMemcpyDeviceToHost));
    prof.gpu_decl_pass_ms = now_ms() - t0;
    prof.total_funcs = total_funcs;

    uint32_t job_alloc = total_funcs ? total_funcs : 1u;
    void* d_jobs     = g_arch_d_pool.jobs.ensure(sizeof(FuncJob)  * job_alloc);
    void* d_keys_in  = g_arch_d_pool.keys_in.ensure(sizeof(uint32_t) * job_alloc);
    void* d_keys_out = g_arch_d_pool.keys_out.ensure(sizeof(uint32_t) * job_alloc);
    void* d_vals_in  = g_arch_d_pool.vals_in.ensure(sizeof(uint32_t) * job_alloc);
    void* d_vals_out = g_arch_d_pool.vals_out.ensure(sizeof(uint32_t) * job_alloc);

    t0 = now_ms();
    if (total_funcs > 0u) {
        mtl_d::CompactFuncJobsArgs ca{};
        ca.d_raw_jobs = (uint64_t)d_raw_jobs;
        ca.d_tu_counts = (uint64_t)d_fcnt;
        ca.d_tu_offsets = (uint64_t)d_foff;
        ca.d_tus = (uint64_t)d_tus;
        ca.d_envs = (uint64_t)d_envs;
        ca.d_flat_jobs = (uint64_t)d_jobs;
        ca.d_sort_keys = (uint64_t)d_keys_in;
        ca.d_sort_vals = (uint64_t)d_vals_in;
        ca.num_tus = num_tus;
        ca.max_jobs_per_tu = MAX_JOBS_TU;
        METAL_CHECK(metal_launch(lib_name, "k_compact_func_jobs_d", num_tus, 128, ca));
        METAL_CHECK(metal_sync());
    }

    // GPU-Parallel Dead `static inline` Elimination (BFS Reachability) for kernel builds
    void* d_sym_to_job = nullptr;
    if (!is_arm64 && (compile_flags & CF_KERNEL_MODEL) != 0u && total_funcs > 0u) {
        d_sym_to_job        = g_arch_d_pool.sym_to_job.ensure((size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t));
        void* d_job_alive   = g_arch_d_pool.job_alive.ensure((size_t)total_funcs * sizeof(uint32_t));
        void* d_bfs_queue   = g_arch_d_pool.bfs_queue.ensure((size_t)total_funcs * sizeof(uint32_t));
        void* d_q_tail      = g_arch_d_pool.q_tail.ensure(sizeof(uint32_t));
        void* d_live_tu_cnt = g_arch_d_pool.live_tu_cnt.ensure((size_t)num_tus * sizeof(uint32_t));
        void* d_live_tu_off = g_arch_d_pool.live_tu_off.ensure((size_t)num_tus * sizeof(uint32_t));
        METAL_CHECK(metal_memset(d_q_tail, 0, sizeof(uint32_t)));

        mtl_d::ReachSeedArgs rsa{};
        rsa.d_ts = (uint64_t)d_ts;
        rsa.d_flat_raw = (uint64_t)d_jobs;
        rsa.d_tu_offsets = (uint64_t)d_foff;
        rsa.d_tu_counts = (uint64_t)d_fcnt;
        rsa.d_envs = (uint64_t)d_envs;
        rsa.d_sym_to_job = (uint64_t)d_sym_to_job;
        rsa.d_job_alive = (uint64_t)d_job_alive;
        rsa.d_bfs_queue = (uint64_t)d_bfs_queue;
        rsa.d_q_tail = (uint64_t)d_q_tail;
        rsa.num_tus = num_tus;
        rsa.max_syms_tu = MAX_SYMS_TU;
        METAL_CHECK(metal_launch(lib_name, "k_arch_d_reach_seed", num_tus, 256, rsa));
        METAL_CHECK(metal_sync());

        uint32_t q_head = 0u, q_tail = 0u;
        METAL_CHECK(metal_memcpy(&q_tail, d_q_tail, sizeof(uint32_t), metalMemcpyDeviceToHost));
        for (int iter = 0; iter < 32 && q_head < q_tail; iter++) {
            uint32_t fcnt = q_tail - q_head;
            mtl_d::ReachExpandArgs rea{};
            rea.d_ts = (uint64_t)d_ts;
            rea.d_pch_ts = (uint64_t)d_pch_ts;
            rea.d_flat_raw = (uint64_t)d_jobs;
            rea.d_envs = (uint64_t)d_envs;
            rea.d_sym_to_job = (uint64_t)d_sym_to_job;
            rea.d_front_curr = (uint64_t)d_bfs_queue + (uint64_t)q_head * sizeof(uint32_t);
            rea.d_job_alive = (uint64_t)d_job_alive;
            rea.d_bfs_queue = (uint64_t)d_bfs_queue;
            rea.d_q_tail = (uint64_t)d_q_tail;
            rea.front_cnt = fcnt;
            rea.max_syms_tu = MAX_SYMS_TU;
            METAL_CHECK(metal_launch(lib_name, "k_arch_d_reach_expand", fcnt, 128, rea));
            METAL_CHECK(metal_sync());
            q_head = q_tail;
            METAL_CHECK(metal_memcpy(&q_tail, d_q_tail, sizeof(uint32_t), metalMemcpyDeviceToHost));
        }

        if (q_tail > 0u) {
            mtl_d::ClassifyInlinesArgs cia{};
            cia.d_ts = (uint64_t)d_ts;
            cia.d_pch_ts = (uint64_t)d_pch_ts;
            cia.d_envs = (uint64_t)d_envs;
            cia.d_jobs = (uint64_t)d_jobs;
            cia.d_bfs_queue = (uint64_t)d_bfs_queue;
            cia.d_job_alive = (uint64_t)d_job_alive;
            cia.num_jobs = q_tail;
            cia.pad = 0u;
            METAL_CHECK(metal_launch(lib_name, "k_arch_d_classify_inlines", (q_tail + 127u) / 128u, 128, cia));
            METAL_CHECK(metal_sync());
            // Pass 2: propagate 2-level constant-return wrappers (e.g. folio_is_zone_device, is_ia32_frame)
            METAL_CHECK(metal_launch(lib_name, "k_arch_d_classify_inlines", (q_tail + 127u) / 128u, 128, cia));
            METAL_CHECK(metal_sync());
        }

        mtl_d::ReachPruneCountArgs rpa{};
        rpa.d_flat_raw = (uint64_t)d_jobs;
        rpa.d_tu_offsets = (uint64_t)d_foff;
        rpa.d_tu_counts = (uint64_t)d_fcnt;
        rpa.d_envs = (uint64_t)d_envs;
        rpa.d_job_alive = (uint64_t)d_job_alive;
        rpa.d_live_tu_cnt = (uint64_t)d_live_tu_cnt;
        rpa.num_tus = num_tus;
        rpa.pad = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_arch_d_reach_prune_count", num_tus, 256, rpa));
        METAL_CHECK(metal_sync());

        std::vector<uint32_t> h_lcnt(num_tus), h_loff(num_tus);
        METAL_CHECK(metal_memcpy(h_lcnt.data(), d_live_tu_cnt, sizeof(uint32_t) * num_tus, metalMemcpyDeviceToHost));
        uint32_t live_total = 0u;
        for (uint32_t t = 0; t < num_tus; t++) { h_loff[t] = live_total; live_total += h_lcnt[t]; }
        METAL_CHECK(metal_memcpy(d_live_tu_off, h_loff.data(), sizeof(uint32_t) * num_tus, metalMemcpyHostToDevice));

        uint32_t live_alloc = live_total ? live_total : 1u;
        void* d_live_jobs = g_arch_d_pool.live_jobs.ensure(sizeof(FuncJob) * live_alloc);
        mtl_d::ReachCompactArgs rca{};
        rca.d_flat_raw = (uint64_t)d_jobs;
        rca.d_tu_offsets = (uint64_t)d_foff;
        rca.d_tu_counts = (uint64_t)d_fcnt;
        rca.d_live_tu_off = (uint64_t)d_live_tu_off;
        rca.d_live_tu_cnt = (uint64_t)d_live_tu_cnt;
        rca.d_job_alive = (uint64_t)d_job_alive;
        rca.d_tus = (uint64_t)d_tus;
        rca.d_live_jobs = (uint64_t)d_live_jobs;
        rca.d_sort_keys = (uint64_t)d_keys_in;
        rca.d_sort_vals = (uint64_t)d_vals_in;
        rca.num_tus = num_tus;
        rca.pad = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_arch_d_reach_compact", num_tus, 32, rca));
        METAL_CHECK(metal_sync());

        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-BFS] raw_funcs=%u -> bfs_alive=%u -> live_funcs=%u\n",
                    total_funcs, q_tail, live_total);
        }

        d_jobs = d_live_jobs;
        job_alloc = live_alloc;
        total_funcs = live_total;
        prof.total_funcs = live_total;
    }

    if (total_funcs > 1u) {
        metal_radix_sort_pairs_u32((const uint32_t*)d_keys_in, (uint32_t*)d_keys_out,
                                   (const uint32_t*)d_vals_in, (uint32_t*)d_vals_out,
                                   total_funcs, /*descending=*/true);
    } else if (total_funcs == 1u) {
        METAL_CHECK(metal_memcpy(d_vals_out, d_vals_in, sizeof(uint32_t), metalMemcpyDeviceToDevice));
    }
    METAL_CHECK(metal_sync());
    prof.gpu_func_sort_ms = now_ms() - t0;

    // Arena sizing for D1/D2/D3
    const uint32_t IR_ARENA_CAP    = heavy_tu ? (32u * 1024u * 1024u) : (16u * 1024u * 1024u);
    const uint32_t CODE_ARENA_CAP  = heavy_tu ? (256u * 1024u * 1024u) : (192u * 1024u * 1024u);
    const uint32_t RELOC_ARENA_CAP = 4u * 1024u * 1024u;

    void* d_ir_arena    = g_arch_d_pool.ir_arena.ensure((size_t)IR_ARENA_CAP * sizeof(mtl_d::IrOp));
    void* d_ir_meta     = g_arch_d_pool.ir_meta.ensure((size_t)job_alloc * sizeof(mtl_d::IrFuncMeta));
    void* d_ir_to_byte  = g_arch_d_pool.ir_to_byte.ensure((size_t)IR_ARENA_CAP * sizeof(uint32_t));
    void* d_code_arena  = g_arch_d_pool.code_arena.ensure(CODE_ARENA_CAP);
    void* d_reloc_arena = g_arch_d_pool.reloc_arena.ensure((size_t)RELOC_ARENA_CAP * sizeof(mtl_d::RelocRec));
    void* d_bumps       = g_arch_d_pool.bumps.ensure(sizeof(uint32_t) * 8u);
    METAL_CHECK(metal_memset(d_bumps, 0,     sizeof(uint32_t) * 8u));

    uint32_t max_w = std::min(320u, sm_count * 8u);
    if (const char* ew = getenv("GPUCC_IR_WORKERS")) {
        int v = atoi(ew);
        if (v >= 1 && v <= 1024) max_w = (uint32_t)v;
    }
    uint32_t num_workers = (total_funcs < max_w) ? total_funcs : max_w;
    if (num_workers < 1u) num_workers = 1u;

    void* d_scratches = g_arch_d_pool.scratches.ensure((size_t)num_workers * sizeof(mtl_d::FuncScratch));

    // D1: Parse to Compact Micro-Op IR (Lean Fast-Path + Intra-Function Parallel Splitting!)
    t0 = now_ms();
    const bool tr_par = (getenv("GPUCC_TRACE") != nullptr);
    const bool show_lean_stats = tr_par || (getenv("GPUCC_LEAN_STATS") != nullptr);
    const bool enable_par_split = (getenv("GPUCC_NO_PAR_SPLIT") == nullptr) && (total_funcs > 0u);
    const bool enable_lean = (getenv("GPUCC_NO_LEAN") == nullptr) && (total_funcs > 0u);
    bool ran_par = false;
    void* d_job_par_id = nullptr;
    void* d_lean_stats = nullptr;
    uint32_t lean_ok = 0u;

    if (total_funcs > 0u && (enable_par_split || enable_lean)) {
        d_job_par_id = g_arch_d_pool.job_par_id.ensure((size_t)job_alloc * sizeof(uint32_t));
        METAL_CHECK(metal_memset(d_job_par_id, 0xFF, (size_t)job_alloc * sizeof(uint32_t)));
    }
    void* d_par_funcs = nullptr;
    void* d_par_chunks = nullptr;
    void* d_par_ctrl = nullptr;
    void* d_fallback_jids = nullptr;
    uint32_t cand_n = 0u;
    if (enable_par_split) {
        cand_n          = std::min(mtl_d::PAR_MAX_FUNCS, total_funcs);
        d_par_funcs     = g_arch_d_pool.par_funcs.ensure((size_t)mtl_d::PAR_MAX_FUNCS * sizeof(mtl_d::ParFuncDesc));
        d_par_chunks    = g_arch_d_pool.par_chunks.ensure((size_t)mtl_d::PAR_MAX_CHUNKS * sizeof(mtl_d::ParChunkResult));
        d_par_ctrl      = g_arch_d_pool.par_ctrl.ensure(8u * sizeof(uint32_t));
        d_fallback_jids = g_arch_d_pool.fallback_jids.ensure((size_t)mtl_d::PAR_MAX_FUNCS * sizeof(uint32_t));
        METAL_CHECK(metal_memset(d_par_ctrl, 0x00, 8u * sizeof(uint32_t)));
    }
    void* d_lean_bufs = nullptr;
    uint32_t lean_workers = 0u;
    uint32_t lean_max_toks = mtl_d::LEAN_MAX_TOKS;
    if (enable_lean) {
        if (const char* emt = getenv("GPUCC_LEAN_MAX_TOKS")) {
            int v = atoi(emt);
            if (v >= 32 && v <= 4096) lean_max_toks = (uint32_t)v;
        }
        lean_workers = num_workers;
        d_lean_bufs  = g_arch_d_pool.lean_bufs.ensure((size_t)lean_workers * sizeof(mtl_d::LeanWarpBuf));
        d_lean_stats = g_arch_d_pool.lean_stats.ensure(20u * sizeof(uint32_t));
        METAL_CHECK(metal_memset(d_lean_stats, 0x00, 20u * sizeof(uint32_t)));
    }

    double d1_plan_ms = 0.0, d1_skel_lean_ms = 0.0, d1_chunks_ms = 0.0, d1_stitch_ms = 0.0, d1_fb_ms = 0.0;
    bool launched_lean = false;
    auto launch_lean = [&]() {
        if (!enable_lean || launched_lean) return;
        launched_lean = true;
        mtl_d::ArchDParseLeanArgs la{};
        la.d_ts = (uint64_t)d_ts;
        la.d_pch_ts = (uint64_t)d_pch_ts;
        la.d_envs = (uint64_t)d_envs;
        la.d_jobs = (uint64_t)d_jobs;
        la.d_sorted_job_idx = (uint64_t)d_vals_out;
        la.d_next_lean = (uint64_t)d_lean_stats + 18ull * sizeof(uint32_t);
        la.d_job_par_id = (uint64_t)d_job_par_id;
        la.d_lean_bufs = (uint64_t)d_lean_bufs;
        la.d_ir_arena = (uint64_t)d_ir_arena;
        la.d_ir_bump = (uint64_t)d_bumps + 4ull;
        la.d_meta = (uint64_t)d_ir_meta;
        la.d_lean_stats = (uint64_t)d_lean_stats;
        la.num_jobs = total_funcs;
        la.ir_arena_cap = IR_ARENA_CAP;
        la.max_toks = lean_max_toks;
        la._pad = 0u;
        METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_lean" : "k_arch_d_parse_lean", lean_workers, 1, la));
    };

    if (enable_par_split) {
        double tp0 = now_ms();
        mtl_d::ParPlanArgs pla{};
        pla.d_ts = (uint64_t)d_ts;
        pla.d_pch_ts = (uint64_t)d_pch_ts;
        pla.d_jobs = (uint64_t)d_jobs;
        pla.d_sorted_job_idx = (uint64_t)d_vals_out;
        pla.d_par_funcs = (uint64_t)d_par_funcs;
        pla.d_par_chunks = (uint64_t)d_par_chunks;
        pla.d_job_par_id = (uint64_t)d_job_par_id;
        pla.d_par_ctrl = (uint64_t)d_par_ctrl;
        pla.cand_n = cand_n;
        pla.par_min_toks = 2000u;
        pla.par_min_region = 1200u;
        pla.max_par_chunks = mtl_d::PAR_MAX_CHUNKS;
        METAL_CHECK(metal_launch(lib_name, "k_par_plan_splits", cand_n, 1, pla));

        uint32_t h_ctrl[8] = {};
        METAL_CHECK(metal_memcpy(h_ctrl, d_par_ctrl, sizeof(h_ctrl), metalMemcpyDeviceToHost));
        if (tr_par) d1_plan_ms = now_ms() - tp0;
        uint32_t n_par_funcs  = std::min(h_ctrl[0], mtl_d::PAR_MAX_FUNCS);
        uint32_t n_par_chunks = std::min(h_ctrl[1], mtl_d::PAR_MAX_CHUNKS);

        if (n_par_funcs > 0u && n_par_chunks > 0u) {
            ran_par = true;
            // Overlap D1b (skeletons, n_par_funcs TGs) + D1-lean (disjoint non-split jobs) in ONE concurrent encoder!
            double ts0 = now_ms();
            mtl_d::ArchDParseSkelArgs sa{};
            sa.d_ts = (uint64_t)d_ts;
            sa.d_pch_ts = (uint64_t)d_pch_ts;
            sa.d_envs = (uint64_t)d_envs;
            sa.d_jobs = (uint64_t)d_jobs;
            sa.d_scratches = (uint64_t)d_scratches;
            sa.d_ir_arena = (uint64_t)d_ir_arena;
            sa.d_ir_bump = (uint64_t)d_bumps + 4ull;
            sa.d_meta = (uint64_t)d_ir_meta;
            sa.d_par_funcs = (uint64_t)d_par_funcs;
            sa.n_par_funcs = n_par_funcs;
            sa.ir_arena_cap = IR_ARENA_CAP;
            if (enable_lean) {
                METAL_CHECK(metal_begin_concurrent());
                METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_skeletons" : "k_arch_d_parse_skeletons", n_par_funcs, 1, sa));
                launch_lean();
                METAL_CHECK(metal_end_concurrent());
            } else {
                METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_skeletons" : "k_arch_d_parse_skeletons", n_par_funcs, 1, sa));
            }
            if (tr_par) {
                METAL_CHECK(metal_sync());
                d1_skel_lean_ms = now_ms() - ts0;
            }

            // Fresh serial encoder barrier guarantees skeletons + lean complete before chunks_and_rest (ZERO CPU sync!)
            double tc0 = now_ms();
            mtl_d::ArchDParseChunksRestArgs cra{};
            cra.d_ts = (uint64_t)d_ts;
            cra.d_pch_ts = (uint64_t)d_pch_ts;
            cra.d_envs = (uint64_t)d_envs;
            cra.d_jobs = (uint64_t)d_jobs;
            cra.d_sorted_job_idx = (uint64_t)d_vals_out;
            cra.d_job_par_id = (uint64_t)d_job_par_id;
            cra.d_next_chunk = (uint64_t)d_bumps + 24ull;
            cra.d_next_job = (uint64_t)d_bumps + 0ull;
            cra.d_scratches = (uint64_t)d_scratches;
            cra.d_ir_arena = (uint64_t)d_ir_arena;
            cra.d_ir_bump = (uint64_t)d_bumps + 4ull;
            cra.d_meta = (uint64_t)d_ir_meta;
            cra.d_par_funcs = (uint64_t)d_par_funcs;
            cra.d_par_chunks = (uint64_t)d_par_chunks;
            cra.n_par_chunks = n_par_chunks;
            cra.num_jobs = total_funcs;
            cra.ir_arena_cap = IR_ARENA_CAP;
            cra._pad = 0u;
            METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_chunks_and_rest" : "k_arch_d_parse_chunks_and_rest", num_workers, 1, cra));
            if (tr_par) {
                METAL_CHECK(metal_sync());
                d1_chunks_ms = now_ms() - tc0;
            }

            double tst0 = now_ms();
            mtl_d::ParStitchArgs sta{};
            sta.d_src = (uint64_t)ts.d_src;
            sta.d_envs = (uint64_t)d_envs;
            sta.d_jobs = (uint64_t)d_jobs;
            sta.d_ir_arena = (uint64_t)d_ir_arena;
            sta.d_ir_bump = (uint64_t)d_bumps + 4ull;
            sta.d_meta = (uint64_t)d_ir_meta;
            sta.d_par_funcs = (uint64_t)d_par_funcs;
            sta.d_par_chunks = (uint64_t)d_par_chunks;
            sta.d_fallback_jids = (uint64_t)d_fallback_jids;
            sta.d_fallback_cnt = (uint64_t)d_par_ctrl + 20ull; // [5]
            sta.n_par_funcs = n_par_funcs;
            sta.ir_arena_cap = IR_ARENA_CAP;
            METAL_CHECK(metal_launch(lib_name, "k_par_stitch", n_par_funcs, 128, sta));

            // D1e: Fallback compile any aborted split functions unsplit (metal_memcpy syncs D1b-D1d!)
            uint32_t n_fb = 0u;
            METAL_CHECK(metal_memcpy(&n_fb, (uint8_t*)d_par_ctrl + 20u, sizeof(uint32_t), metalMemcpyDeviceToHost));
            if (tr_par) d1_stitch_ms = now_ms() - tst0;
            if (n_fb > mtl_d::PAR_MAX_FUNCS) n_fb = mtl_d::PAR_MAX_FUNCS;
            if (n_fb > 0u) {
                double tfb0 = now_ms();
                mtl_d::ArchDParseFallbackArgs fba{};
                fba.d_ts = (uint64_t)d_ts;
                fba.d_pch_ts = (uint64_t)d_pch_ts;
                fba.d_envs = (uint64_t)d_envs;
                fba.d_jobs = (uint64_t)d_jobs;
                fba.d_fallback_jids = (uint64_t)d_fallback_jids;
                fba.d_scratches = (uint64_t)d_scratches;
                fba.d_ir_arena = (uint64_t)d_ir_arena;
                fba.d_ir_bump = (uint64_t)d_bumps + 4ull;
                fba.d_meta = (uint64_t)d_ir_meta;
                fba.n_fb = n_fb;
                fba.ir_arena_cap = IR_ARENA_CAP;
                METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_fallback" : "k_arch_d_parse_fallback", n_fb, 1, fba));
                METAL_CHECK(metal_sync());
                if (tr_par) d1_fb_ms = now_ms() - tfb0;
            }

            if (tr_par) {
                fprintf(stderr, "[TRACE-PAR] funcs=%u chunks=%u (sw=%u if=%u seq=%u) fb=%u | plan=%.2fms skel+lean=%.2fms chunks=%.2fms stitch=%.2fms fb=%.2fms\n",
                        n_par_funcs, n_par_chunks, h_ctrl[2], h_ctrl[3], h_ctrl[4], n_fb,
                        d1_plan_ms, d1_skel_lean_ms, d1_chunks_ms, d1_stitch_ms, d1_fb_ms);
            }
        } else if (tr_par) {
            fprintf(stderr, "[TRACE-PAR] funcs=0 chunks=0\n");
        }
    }

    if (!ran_par && total_funcs > 0u) {
        if (enable_lean) {
            launch_lean();
            METAL_CHECK(metal_memcpy(&lean_ok, d_lean_stats, sizeof(uint32_t), metalMemcpyDeviceToHost));
            if (lean_ok < total_funcs) {
                uint32_t rem = total_funcs - lean_ok;
                uint32_t rem_w = std::min(rem, num_workers);
                mtl_d::ArchDParseChunksRestArgs cra{};
                cra.d_ts = (uint64_t)d_ts;
                cra.d_pch_ts = (uint64_t)d_pch_ts;
                cra.d_envs = (uint64_t)d_envs;
                cra.d_jobs = (uint64_t)d_jobs;
                cra.d_sorted_job_idx = (uint64_t)d_vals_out;
                cra.d_job_par_id = (uint64_t)d_job_par_id;
                cra.d_next_chunk = (uint64_t)d_bumps + 24ull;
                cra.d_next_job = (uint64_t)d_bumps + 0ull;
                cra.d_scratches = (uint64_t)d_scratches;
                cra.d_ir_arena = (uint64_t)d_ir_arena;
                cra.d_ir_bump = (uint64_t)d_bumps + 4ull;
                cra.d_meta = (uint64_t)d_ir_meta;
                cra.d_par_funcs = 0ull;
                cra.d_par_chunks = 0ull;
                cra.n_par_chunks = 0u;
                cra.num_jobs = total_funcs;
                cra.ir_arena_cap = IR_ARENA_CAP;
                cra._pad = 0u;
                METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_chunks_and_rest" : "k_arch_d_parse_chunks_and_rest", rem_w, 1, cra));
                METAL_CHECK(metal_sync());
            }
        } else {
            mtl_d::ArchDParseToIrArgs pa{};
            pa.d_ts = (uint64_t)d_ts;
            pa.d_pch_ts = (uint64_t)d_pch_ts;
            pa.d_envs = (uint64_t)d_envs;
            pa.d_jobs = (uint64_t)d_jobs;
            pa.d_sorted_job_idx = (uint64_t)d_vals_out;
            pa.d_next_job = (uint64_t)d_bumps + 0ull;
            pa.d_scratches = (uint64_t)d_scratches;
            pa.d_ir_arena = (uint64_t)d_ir_arena;
            pa.d_ir_bump = (uint64_t)d_bumps + 4ull;
            pa.d_meta = (uint64_t)d_ir_meta;
            pa.num_jobs = total_funcs;
            pa.ir_arena_cap = IR_ARENA_CAP;
            METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_to_ir" : "k_arch_d_parse_to_ir", num_workers, 1, pa));
            METAL_CHECK(metal_sync());
        }
    }
    prof.gpu_func_parse_ir_ms = now_ms() - t0;

    if (enable_lean && show_lean_stats) {
        uint32_t h_ls[20] = {};
        METAL_CHECK(metal_memcpy(h_ls, d_lean_stats, sizeof(h_ls), metalMemcpyDeviceToHost));
        double pct = total_funcs ? (100.0 * double(h_ls[0]) / double(total_funcs)) : 0.0;
        fprintf(stderr, "[TRACE-LEAN] compiled=%u/%u (%.1f%%) attempted=%u pre_skip=%u bails={sig:%u exp:%u norm:%u esz:%u ld:%u decl:%u lval:%u ovf:%u prim:%u sym:%u call:%u post:%u un:%u bin:%u ct:%u}\n",
                h_ls[0], total_funcs, pct, h_ls[1], h_ls[19],
                h_ls[3], h_ls[4], h_ls[5], h_ls[6], h_ls[7], h_ls[8], h_ls[9], h_ls[10],
                h_ls[11], h_ls[12], h_ls[13], h_ls[14], h_ls[15], h_ls[16], h_ls[17]);
    }

    {
        uint32_t ir_bump_chk = 0u;
        METAL_CHECK(metal_memcpy(&ir_bump_chk, (uint8_t*)d_bumps + 4u, sizeof(uint32_t), metalMemcpyDeviceToHost));
        if (ir_bump_chk >= IR_ARENA_CAP) {
            fprintf(stderr, "gpucc: IR arena overflow (%u >= %u); reduce --batch-size\n", ir_bump_chk, IR_ARENA_CAP);
            exit(1);
        }
    }

    // Post-IR dead static function pruning (eliminates undefs referenced only from dead static helpers)
    if (!is_arm64 && (compile_flags & CF_KERNEL_MODEL) != 0u && total_funcs > 0u && d_sym_to_job != nullptr) {
        void* d_post_alive = g_arch_d_pool.post_alive.ensure((size_t)job_alloc * sizeof(uint32_t));
        mtl_d::PostIrPruneArgs ppa{};
        ppa.d_tus = (uint64_t)d_tus;
        ppa.d_envs = (uint64_t)d_envs;
        ppa.d_jobs = (uint64_t)d_jobs;
        ppa.d_ir_meta = (uint64_t)d_ir_meta;
        ppa.d_ir_arena = (uint64_t)d_ir_arena;
        ppa.d_src = (uint64_t)ts.d_src;
        ppa.d_sym_to_job = (uint64_t)d_sym_to_job;
        ppa.d_post_alive = (uint64_t)d_post_alive;
        ppa.num_tus = num_tus;
        ppa.max_syms_tu = MAX_SYMS_TU;
        METAL_CHECK(metal_launch(lib_name, "k_arch_d_post_ir_prune", num_tus, 256, ppa));
        METAL_CHECK(metal_sync());
    }

    // D2: Warp-Cooperative Peephole Optimizer + Branch Fusion + Callee-Saved RegAlloc
    t0 = now_ms();
    if (total_funcs > 0u) {
        uint32_t max_opt_tgs = sm_count * 2u;
        if (max_opt_tgs > 80u) max_opt_tgs = 80u;
        uint32_t opt_tgs = (total_funcs + 3u) / 4u;
        if (opt_tgs > max_opt_tgs) opt_tgs = max_opt_tgs;
        if (opt_tgs < 1u) opt_tgs = 1u;

        mtl_d::ArchDOptRegallocArgs oa{};
        oa.d_jobs = (uint64_t)d_jobs;
        oa.d_sorted_job_idx = (uint64_t)d_vals_out;
        oa.d_envs = (uint64_t)d_envs;
        oa.d_next_job = (uint64_t)d_bumps + 8ull;
        oa.d_ir_arena = (uint64_t)d_ir_arena;
        oa.d_meta = (uint64_t)d_ir_meta;
        oa.num_jobs = total_funcs;
        oa.pad = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_arch_d_opt_regalloc", opt_tgs, 128, oa));
        METAL_CHECK(metal_sync());
    }
    prof.gpu_ir_opt_regalloc_ms = now_ms() - t0;

    // D3: Warp-Cooperative 2-Pass Parallel x86-64 Lowering
    t0 = now_ms();
    if (total_funcs > 0u) {
        uint32_t max_low_tgs = sm_count * 2u;
        if (max_low_tgs > 80u) max_low_tgs = 80u;
        uint32_t low_tgs = (total_funcs + 3u) / 4u;
        if (low_tgs > max_low_tgs) low_tgs = max_low_tgs;
        if (low_tgs < 1u) low_tgs = 1u;

        if (is_arm64) {
            mtl_d::ArchDLowerArm64Args la{};
            la.d_jobs = (uint64_t)d_jobs;
            la.d_sorted_job_idx = (uint64_t)d_vals_out;
            la.d_envs = (uint64_t)d_envs;
            la.d_next_job = (uint64_t)d_bumps + 12ull;
            la.d_ir_arena = (uint64_t)d_ir_arena;
            la.d_meta = (uint64_t)d_ir_meta;
            la.d_ir_to_byte = (uint64_t)d_ir_to_byte;
            la.d_code_arena = (uint64_t)d_code_arena;
            la.d_code_bump = (uint64_t)d_bumps + 16ull;
            la.d_reloc_arena = (uint64_t)d_reloc_arena;
            la.d_reloc_bump = (uint64_t)d_bumps + 20ull;
            la.num_jobs = total_funcs;
            la.code_arena_cap = CODE_ARENA_CAP;
            la.reloc_arena_cap = RELOC_ARENA_CAP;
            la.pad = 0u;
            METAL_CHECK(metal_launch(lib_name, "k_arch_d_lower_arm64", low_tgs, 128, la));
        } else {
            mtl_d::ArchDLowerX86Args la{};
            la.d_jobs = (uint64_t)d_jobs;
            la.d_sorted_job_idx = (uint64_t)d_vals_out;
            la.d_next_job = (uint64_t)d_bumps + 12ull;
            la.d_ir_arena = (uint64_t)d_ir_arena;
            la.d_meta = (uint64_t)d_ir_meta;
            la.d_ir_to_byte = (uint64_t)d_ir_to_byte;
            la.d_code_arena = (uint64_t)d_code_arena;
            la.d_code_bump = (uint64_t)d_bumps + 16ull;
            la.d_reloc_arena = (uint64_t)d_reloc_arena;
            la.d_reloc_bump = (uint64_t)d_bumps + 20ull;
            la.num_jobs = total_funcs;
            la.code_arena_cap = CODE_ARENA_CAP;
            la.reloc_arena_cap = RELOC_ARENA_CAP;
            la.pad = 0u;
            METAL_CHECK(metal_launch(lib_name, "k_arch_d_lower_x86", low_tgs, 128, la));
        }
        METAL_CHECK(metal_sync());
    }
    prof.gpu_x86_lower_ms = now_ms() - t0;

    // Report any codegen errors before ELF build
    if (total_funcs > 0u) {
        std::vector<FuncJob> h_jobs(total_funcs);
        METAL_CHECK(metal_memcpy(h_jobs.data(), d_jobs, sizeof(FuncJob) * total_funcs, metalMemcpyDeviceToHost));
        uint32_t nerr = 0;
        for (uint32_t i = 0; i < total_funcs; i++) {
            if (h_jobs[i].error_code != 0) {
                if (nerr < 10) {
                    fprintf(stderr, "[gpucc arch=D] func job %u (tu=%u sym=%u tok_len=%u) error=%d\n",
                            i, h_jobs[i].tu_id, h_jobs[i].sym_id, h_jobs[i].tok_len, h_jobs[i].error_code);
                }
                nerr++;
            }
        }
        if (nerr > 0) {
            fprintf(stderr, "[gpucc arch=D] total func errors: %u / %u\n", nerr, total_funcs);
        }
    }

    // D4: Parallel Object Emitter (Mach-O 64-bit ARM64 or ELF64 x86-64)
    if (is_arm64) {
        void* d_mo_out       = g_arch_d_pool.mo_out.ensure(sizeof(mtl_d::MachoLayoutDesc) * num_tus);
        void* d_mo_szs       = g_arch_d_pool.mo_szs.ensure(sizeof(uint32_t) * (num_tus + 1u));
        void* d_mo_offs      = g_arch_d_pool.mo_offs.ensure(sizeof(uint32_t) * (num_tus + 1u));
        void* d_sym_map      = g_arch_d_pool.sym_map.ensure((size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t));
        void* d_func_rel_off = g_arch_d_pool.func_rel_off.ensure((size_t)job_alloc * sizeof(uint32_t));
        METAL_CHECK(metal_memset(d_mo_szs, 0, sizeof(uint32_t) * (num_tus + 1u)));

        t0 = now_ms();
        {
            mtl_d::MachoLayoutArgs ma{};
            ma.d_tus = (uint64_t)d_tus;
            ma.d_envs = (uint64_t)d_envs;
            ma.d_jobs = (uint64_t)d_jobs;
            ma.d_reloc_arena = (uint64_t)d_reloc_arena;
            ma.d_src = (uint64_t)ts.d_src;
            ma.d_out = (uint64_t)d_mo_out;
            ma.d_tu_sizes = (uint64_t)d_mo_szs;
            ma.d_func_rel_off = (uint64_t)d_func_rel_off;
            ma.num_tus = num_tus;
            ma.total_jobs = total_funcs;
            METAL_CHECK(metal_launch(lib_name, "k_macho_layout_tus", num_tus, 256, ma));
        }
        metal_exclusive_sum_u32((const uint32_t*)d_mo_szs, (uint32_t*)d_mo_offs, num_tus + 1u);
        uint32_t total_mo_bytes = 0;
        METAL_CHECK(metal_memcpy(&total_mo_bytes, (uint8_t*)d_mo_offs + num_tus * sizeof(uint32_t), sizeof(uint32_t), metalMemcpyDeviceToHost));

        void* d_mo_buf = g_arch_d_pool.mo_buf.ensure(total_mo_bytes + 64u);
        if (total_mo_bytes > 0u) METAL_CHECK(metal_memset(d_mo_buf, 0, total_mo_bytes));
        {
            mtl_d::MachoEmitTusArgs ma{};
            ma.d_tus = (uint64_t)d_tus;
            ma.d_envs = (uint64_t)d_envs;
            ma.d_jobs = (uint64_t)d_jobs;
            ma.d_code_arena = (uint64_t)d_code_arena;
            ma.d_reloc_arena = (uint64_t)d_reloc_arena;
            ma.d_src = (uint64_t)ts.d_src;
            ma.d_out = (uint64_t)d_mo_out;
            ma.d_tu_offsets = (uint64_t)d_mo_offs;
            ma.d_buf = (uint64_t)d_mo_buf;
            ma.d_sym_to_idx = (uint64_t)d_sym_map;
            ma.num_tus = num_tus;
            ma.max_syms_per_tu = MAX_SYMS_TU;
            METAL_CHECK(metal_launch(lib_name, "k_macho_emit_tus", num_tus, 256, ma));
        }
        if (total_funcs > 0u) {
            uint32_t fg = (total_funcs + 3u) / 4u;
            if (fg > 65535u) fg = 65535u;
            mtl_d::MachoEmitFuncsArgs mfa{};
            mfa.d_envs = (uint64_t)d_envs;
            mfa.d_jobs = (uint64_t)d_jobs;
            mfa.d_code_arena = (uint64_t)d_code_arena;
            mfa.d_reloc_arena = (uint64_t)d_reloc_arena;
            mfa.d_out = (uint64_t)d_mo_out;
            mfa.d_buf = (uint64_t)d_mo_buf;
            mfa.d_sym_to_idx = (uint64_t)d_sym_map;
            mfa.d_func_rel_off = (uint64_t)d_func_rel_off;
            mfa.num_jobs = total_funcs;
            mfa.max_syms_per_tu = MAX_SYMS_TU;
            METAL_CHECK(metal_launch(lib_name, "k_macho_emit_funcs", fg, 128, mfa));
        }
        METAL_CHECK(metal_sync());
        prof.gpu_elf_build_ms = now_ms() - t0;

        double td0 = now_ms();
        std::vector<mtl_d::MachoLayoutDesc> h_mo_out(num_tus);
        out.elf_buf.resize(total_mo_bytes);
        out.tu_off.resize(num_tus);
        out.tu_size.resize(num_tus);
        out.tu_text_size.resize(num_tus);
        METAL_CHECK(metal_memcpy(h_mo_out.data(), d_mo_out, sizeof(mtl_d::MachoLayoutDesc) * num_tus, metalMemcpyDeviceToHost));
        if (total_mo_bytes > 0u) {
            METAL_CHECK(metal_memcpy(out.elf_buf.data(), d_mo_buf, total_mo_bytes, metalMemcpyDeviceToHost));
        }
        prof.d2h_ms = now_ms() - td0;

        uint64_t code_sum = 0;
        for (uint32_t i = 0; i < num_tus; i++) {
            out.tu_off[i]       = h_mo_out[i].out_off;
            out.tu_size[i]      = h_mo_out[i].out_size;
            out.tu_text_size[i] = h_mo_out[i].text_size;
            code_sum += h_mo_out[i].text_size;
        }
        prof.total_code_bytes = code_sum;
    } else {
    void* d_elf_out  = g_arch_d_pool.elf_out.ensure(sizeof(mtl_d::ElfOutputDesc) * num_tus);
    void* d_elf_szs  = g_arch_d_pool.elf_szs.ensure(sizeof(uint32_t) * (num_tus + 1u));
    void* d_elf_offs = g_arch_d_pool.elf_offs.ensure(sizeof(uint32_t) * (num_tus + 1u));
    void* d_sym_map  = g_arch_d_pool.sym_map.ensure((size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t));
    METAL_CHECK(metal_memset(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1u)));

    t0 = now_ms();
    {
        mtl_d::ElfLayoutArgs ea{};
        ea.d_tus = (uint64_t)d_tus;
        ea.d_envs = (uint64_t)d_envs;
        ea.d_jobs = (uint64_t)d_jobs;
        ea.d_src = (uint64_t)ts.d_src;
        ea.d_out = (uint64_t)d_elf_out;
        ea.d_tu_elf_sizes = (uint64_t)d_elf_szs;
        ea.num_tus = num_tus;
        ea.total_jobs = total_funcs;
        METAL_CHECK(metal_launch("arch_d", "k_elf_layout_tus", num_tus, 256, ea));
    }
    metal_exclusive_sum_u32((const uint32_t*)d_elf_szs, (uint32_t*)d_elf_offs, num_tus + 1u);
    uint32_t total_elf_bytes = 0;
    METAL_CHECK(metal_memcpy(&total_elf_bytes, (uint8_t*)d_elf_offs + num_tus * sizeof(uint32_t), sizeof(uint32_t), metalMemcpyDeviceToHost));

    void* d_elf_buf = g_arch_d_pool.elf_buf.ensure(total_elf_bytes + 64u);
    if (total_elf_bytes > 0u) METAL_CHECK(metal_memset(d_elf_buf, 0, total_elf_bytes));
    {
        mtl_d::ElfEmitTusArgs ea{};
        ea.d_tus = (uint64_t)d_tus;
        ea.d_envs = (uint64_t)d_envs;
        ea.d_jobs = (uint64_t)d_jobs;
        ea.d_code_arena = (uint64_t)d_code_arena;
        ea.d_reloc_arena = (uint64_t)d_reloc_arena;
        ea.d_src = (uint64_t)ts.d_src;
        ea.d_out = (uint64_t)d_elf_out;
        ea.d_tu_elf_offsets = (uint64_t)d_elf_offs;
        ea.d_elf_buf = (uint64_t)d_elf_buf;
        ea.d_sym_to_elf_all = (uint64_t)d_sym_map;
        ea.num_tus = num_tus;
        ea.max_syms_per_tu = MAX_SYMS_TU;
        ea.emit_text_inline = 0u;
        ea.pad = 0u;
        METAL_CHECK(metal_launch("arch_d", "k_elf_emit_tus", num_tus, 256, ea));
    }
    if (total_funcs > 0u) {
        uint32_t fg = (total_funcs + 3u) / 4u;
        if (fg > 65535u) fg = 65535u;
        mtl_d::ElfEmitFuncsArgs efa{};
        efa.d_envs = (uint64_t)d_envs;
        efa.d_jobs = (uint64_t)d_jobs;
        efa.d_code_arena = (uint64_t)d_code_arena;
        efa.d_reloc_arena = (uint64_t)d_reloc_arena;
        efa.d_out = (uint64_t)d_elf_out;
        efa.d_elf_buf = (uint64_t)d_elf_buf;
        efa.d_sym_to_elf_all = (uint64_t)d_sym_map;
        efa.num_jobs = total_funcs;
        efa.max_syms_per_tu = MAX_SYMS_TU;
        METAL_CHECK(metal_launch("arch_d", "k_elf_emit_funcs", fg, 128, efa));
    }
    METAL_CHECK(metal_sync());
    prof.gpu_elf_build_ms = now_ms() - t0;

    // D2H copy
    double td0 = now_ms();
    std::vector<mtl_d::ElfOutputDesc> h_elf_out(num_tus);
    out.elf_buf.resize(total_elf_bytes);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    METAL_CHECK(metal_memcpy(h_elf_out.data(), d_elf_out, sizeof(mtl_d::ElfOutputDesc) * num_tus, metalMemcpyDeviceToHost));
    if (total_elf_bytes > 0u) {
        METAL_CHECK(metal_memcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, metalMemcpyDeviceToHost));
    }
    prof.d2h_ms = now_ms() - td0;

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i]       = h_elf_out[i].out_off;
        out.tu_size[i]      = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }
    prof.total_code_bytes = code_sum;

    // Hybrid Host Mini-GAS + ELF64 Merge (ONLY when at least one TU has real inline or file-scope asm!)
    if (!is_arm64) {
        std::vector<mtl_d::TuEnv> h_envs_post(num_tus);
        METAL_CHECK(metal_memcpy(h_envs_post.data(), d_envs, sizeof(mtl_d::TuEnv) * num_tus, metalMemcpyDeviceToHost));
        bool any_asm = false;
        for (uint32_t t = 0; t < num_tus; t++) {
            if (h_envs_post[t].has_real_asm != 0u || h_envs_post[t].num_top_asms > 0u) { any_asm = true; break; }
        }
        if (any_asm) {
            std::vector<TuDesc> h_tus(num_tus);
            METAL_CHECK(metal_memcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, metalMemcpyDeviceToHost));
            std::vector<FuncJob> h_jobs_post(total_funcs);
            std::vector<mtl_d::IrFuncMeta> h_meta_post(total_funcs);
            if (total_funcs > 0u) {
                METAL_CHECK(metal_memcpy(h_jobs_post.data(), d_jobs, sizeof(FuncJob) * total_funcs, metalMemcpyDeviceToHost));
                METAL_CHECK(metal_memcpy(h_meta_post.data(), d_ir_meta, sizeof(mtl_d::IrFuncMeta) * total_funcs, metalMemcpyDeviceToHost));
            }
            std::vector<char> h_src(ts.src_size);
            if (ts.src_size > 0u) {
                METAL_CHECK(metal_memcpy(h_src.data(), ts.d_src, ts.src_size, metalMemcpyDeviceToHost));
            }
            std::vector<char> h_pch_src_local;
            const std::vector<char>* h_pch_src_ptr = nullptr;
            if (use_pch && pch_ts.src_size > 0u) {
                if (!pch->h_pch_src.empty()) {
                    h_pch_src_ptr = &pch->h_pch_src;
                } else {
                    h_pch_src_local.resize(pch_ts.src_size);
                    METAL_CHECK(metal_memcpy(h_pch_src_local.data(), pch_ts.d_src, pch_ts.src_size, metalMemcpyDeviceToHost));
                    h_pch_src_ptr = &h_pch_src_local;
                }
            }

            host_asm::MiniGasWavePack pack;
            auto push_str = [&](const char* p, uint32_t l) -> uint32_t {
                uint32_t o = (uint32_t)pack.strs.size();
                pack.strs.insert(pack.strs.end(), p, p + l);
                return o;
            };
            auto get_sym_str = [&](const std::vector<mtl_d::SymRec>& syms, const std::vector<char>& synth, uint32_t sid, const char*& out_p, uint32_t& out_l) {
                if (sid >= syms.size()) { out_p = "__gpucc_unk"; out_l = 11u; return; }
                const mtl_d::SymRec& s = syms[sid];
                uint32_t off = (s.asm_name_len > 0u) ? s.asm_name_off : s.name_off;
                uint32_t len = (s.asm_name_len > 0u) ? s.asm_name_len : s.name_len;
                if (off & 0x80000000u) {
                    uint32_t so = off & 0x3FFFFFFFu;
                    if (so + len <= synth.size()) { out_p = synth.data() + so; out_l = len; return; }
                } else if (off & 0x40000000u) {
                    uint32_t so = off & 0x3FFFFFFFu;
                    if (h_pch_src_ptr && so + len <= h_pch_src_ptr->size()) { out_p = h_pch_src_ptr->data() + so; out_l = len; return; }
                } else {
                    if (off + len <= h_src.size()) { out_p = h_src.data() + off; out_l = len; return; }
                }
                out_p = "__gpucc_unk"; out_l = 11u;
            };
            auto get_tu_ptr = [&](const std::vector<char>& synth, uint32_t off, uint32_t len, const char*& out_p) -> bool {
                if (off & 0x80000000u) {
                    uint32_t so = off & 0x3FFFFFFFu;
                    if (so + len <= synth.size()) { out_p = synth.data() + so; return true; }
                } else if (off & 0x40000000u) {
                    uint32_t so = off & 0x3FFFFFFFu;
                    if (h_pch_src_ptr && so + len <= h_pch_src_ptr->size()) { out_p = h_pch_src_ptr->data() + so; return true; }
                } else {
                    if (off + len <= h_src.size()) { out_p = h_src.data() + off; return true; }
                }
                return false;
            };

            std::vector<uint8_t> tu_replaced(num_tus, 0u);
            std::vector<std::vector<uint8_t>> merged_objs(num_tus);

            for (uint32_t t = 0; t < num_tus; t++) {
                const mtl_d::TuEnv& e = h_envs_post[t];
                if (e.has_real_asm == 0u && e.num_top_asms == 0u) continue;
                uint32_t nsyms = std::min(e.num_syms, e.max_syms);
                uint32_t ncs = std::min(e.num_custom_secs, e.max_custom_secs);
                uint32_t synth_sz = std::min(e.synth_used, e.synth_cap);
                uint32_t asm_sz = std::min(e.asm_text_used, e.asm_text_cap);

                std::vector<mtl_d::SymRec> syms(nsyms);
                std::vector<mtl_d::CustomSecRec> csecs(ncs);
                std::vector<char> synth(synth_sz);
                std::vector<char> asm_txt(asm_sz);
                if (nsyms > 0u) METAL_CHECK(metal_memcpy(syms.data(), (void*)e.syms, sizeof(mtl_d::SymRec) * nsyms, metalMemcpyDeviceToHost));
                if (ncs > 0u) METAL_CHECK(metal_memcpy(csecs.data(), (void*)e.custom_secs, sizeof(mtl_d::CustomSecRec) * ncs, metalMemcpyDeviceToHost));
                if (synth_sz > 0u) METAL_CHECK(metal_memcpy(synth.data(), (void*)e.synth_names, synth_sz, metalMemcpyDeviceToHost));
                if (asm_sz > 0u) METAL_CHECK(metal_memcpy(asm_txt.data(), (void*)e.asm_text, asm_sz, metalMemcpyDeviceToHost));

                host_asm::MiniTuSlice sl{};
                sl.tu_id = t;
                sl.compile_flags = e.compile_flags;
                sl.func_off = (uint32_t)pack.funcs.size();
                sl.alias_off = (uint32_t)pack.aliases.size();
                sl.top_asm_off = (uint32_t)pack.asms.size();
                for (uint32_t k = 0; k < e.num_top_asms && k < 64u; k++) {
                    uint32_t ao = e.top_asm_offs[k], al = e.top_asm_lens[k];
                    if (ao + al <= asm_txt.size()) {
                        pack.asms.insert(pack.asms.end(), asm_txt.data() + ao, asm_txt.data() + ao + al);
                    }
                }
                sl.top_asm_len = (uint32_t)pack.asms.size() - sl.top_asm_off;

                const TuDesc& td = h_tus[t];
                for (uint32_t j = 0; j < td.func_count; j++) {
                    uint32_t gidx = td.func_start + j;
                    if (gidx >= total_funcs) break;
                    const FuncJob& fj = h_jobs_post[gidx];
                    if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;
                    const mtl_d::IrFuncMeta& fm = h_meta_post[gidx];
                    std::vector<IrOp> fn_ops(fm.ir_len);
                    if (fm.ir_len > 0u) {
                        METAL_CHECK(metal_memcpy(fn_ops.data(), (mtl_d::IrOp*)d_ir_arena + fm.ir_off, sizeof(IrOp) * fm.ir_len, metalMemcpyDeviceToHost));
                    }
                    const char* fn_p = nullptr; uint32_t fn_l = 0u;
                    get_sym_str(syms, synth, fj.sym_id, fn_p, fn_l);
                    uint32_t nm_off = push_str(fn_p, fn_l);
                    uint32_t sc_off = 0u, sc_len = 0u;
                    uint8_t link = LINK_STATIC, weak = 0u;
                    if (fj.sym_id < syms.size()) {
                        link = syms[fj.sym_id].linkage;
                        weak = syms[fj.sym_id].is_weak;
                        uint8_t sec = syms[fj.sym_id].section;
                        if (sec >= 5u && (uint32_t)(sec - 5u) < csecs.size()) {
                            const mtl_d::CustomSecRec& cs = csecs[sec - 5u];
                            const char* scp = nullptr;
                            if (get_tu_ptr(synth, cs.name_off, cs.name_len, scp)) {
                                sc_off = push_str(scp, cs.name_len);
                                sc_len = cs.name_len;
                            }
                        }
                    }
                    uint32_t op_start = (uint32_t)pack.ops.size();
                    for (uint32_t k = 0; k < fm.ir_len; k++) {
                        IrOp o = fn_ops[k];
                        if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                            (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                            const char* sp = nullptr; uint32_t sln = 0u;
                            get_sym_str(syms, synth, (uint32_t)o.imm, sp, sln);
                            uint32_t so = push_str(sp, sln);
                            o.imm = ((uint64_t)sln << 32) | (uint64_t)so;
                        } else if (o.op == IR_CLABEL) {
                            uint32_t lo = (uint32_t)(o.imm & 0xFFFFFFFFull);
                            uint32_t ll = (uint32_t)(o.imm >> 32);
                            const char* lp = nullptr;
                            uint32_t so = get_tu_ptr(synth, lo, ll, lp) ? push_str(lp, ll) : 0u;
                            o.imm = ((uint64_t)ll << 32) | (uint64_t)so;
                        } else if (o.op == IR_INLINE_ASM) {
                            uint32_t ao = (uint32_t)(o.imm & 0xFFFFFFFFull);
                            uint32_t al = (uint32_t)(o.imm >> 32);
                            uint32_t mo = (uint32_t)pack.asms.size();
                            if (ao + al <= asm_txt.size()) {
                                pack.asms.insert(pack.asms.end(), asm_txt.data() + ao, asm_txt.data() + ao + al);
                            }
                            o.imm = ((uint64_t)al << 32) | (uint64_t)mo;
                        }
                        pack.ops.push_back(o);
                    }
                    host_asm::MiniFuncDesc fd{};
                    fd.sym_id = fj.sym_id;
                    fd.name_off = nm_off;
                    fd.name_len = fn_l;
                    fd.sec_off = sc_off;
                    fd.sec_len = sc_len;
                    fd.op_off = op_start;
                    fd.op_len = fm.ir_len;
                    fd.linkage = link;
                    fd.is_weak = weak;
                    fd.used_callee_mask = (uint8_t)fm.used_callee_mask;
                    fd.callee_save_base = fm.callee_save_base;
                    pack.funcs.push_back(fd);
                }
                sl.func_cnt = (uint32_t)pack.funcs.size() - sl.func_off;

                for (uint32_t s = 0; s < nsyms; s++) {
                    if (!syms[s].is_alias || syms[s].alias_len == 0u) continue;
                    const char* anm = nullptr;
                    if (!get_tu_ptr(synth, syms[s].alias_off, syms[s].alias_len, anm)) continue;
                    bool tgt_is_asm = false;
                    for (uint32_t k = 0; k < nsyms; k++) {
                        if (!(syms[k].is_referenced & 8u)) continue;
                        const char* kp = nullptr; uint32_t kl = 0u;
                        get_sym_str(syms, synth, k, kp, kl);
                        if (kl == syms[s].alias_len && std::memcmp(kp, anm, kl) == 0) { tgt_is_asm = true; break; }
                    }
                    if (!tgt_is_asm) continue;
                    const char* np = nullptr; uint32_t nl = 0u;
                    get_sym_str(syms, synth, s, np, nl);
                    host_asm::MiniAliasDesc ad{};
                    ad.name_off = push_str(np, nl);
                    ad.name_len = nl;
                    ad.tgt_off = push_str(anm, syms[s].alias_len);
                    ad.tgt_len = syms[s].alias_len;
                    ad.linkage = syms[s].linkage;
                    ad.is_weak = syms[s].is_weak;
                    pack.aliases.push_back(ad);
                }
                sl.alias_cnt = (uint32_t)pack.aliases.size() - sl.alias_off;

                if (sl.func_cnt > 0u || sl.top_asm_len > 0u) {
                    pack.tus.push_back(sl);
                }
            }

            if (!pack.tus.empty()) {
                bool allow_inproc = (getenv("GPUCC_NO_INPROC_ASM") == nullptr);
                std::vector<uint8_t> inproc_obj, gas_obj, tmp_obj;
                std::vector<uint32_t> all_fns, inproc_fns, gas_fns, inproc_aliases, gas_aliases;
                const char* sp = pack.strs.data();
                const size_t ssz = pack.strs.size();
                for (const auto& sl : pack.tus) {
                    bool need_inproc = false;
                    bool need_gas = (sl.top_asm_len > 0u);
                    inproc_fns.clear(); gas_fns.clear();
                    inproc_aliases.clear(); gas_aliases.clear();
                    if (allow_inproc && sl.func_cnt > 0u) {
                        all_fns.resize(sl.func_cnt);
                        for (uint32_t fi = 0u; fi < sl.func_cnt; fi++) all_fns[fi] = fi;
                        for (uint32_t ai = 0u; ai < sl.alias_cnt; ai++) inproc_aliases.push_back(ai);
                        inproc_obj.clear();
                        if (host_asm::assemble_mini_funcs_inproc(pack, sl, all_fns, inproc_aliases, inproc_obj)) {
                            need_inproc = true;
                        } else {
                            inproc_aliases.clear();
                            for (uint32_t fi = 0u; fi < sl.func_cnt; fi++) {
                                const auto& fd = pack.funcs[sl.func_off + fi];
                                if (host_asm::can_assemble_mini_func_inproc(pack, fd)) inproc_fns.push_back(fi);
                                else gas_fns.push_back(fi);
                            }
                            need_inproc = !inproc_fns.empty();
                            need_gas = (!gas_fns.empty() || sl.top_asm_len > 0u);
                            if (sl.alias_cnt > 0u) {
                                if (!need_inproc) {
                                    for (uint32_t ai = 0u; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                } else {
                                    std::unordered_set<std::string_view> inp_names;
                                    for (uint32_t fi : inproc_fns) {
                                        const auto& fd = pack.funcs[sl.func_off + fi];
                                        if ((size_t)fd.name_off + fd.name_len <= ssz)
                                            inp_names.emplace(sp + fd.name_off, fd.name_len);
                                    }
                                    for (uint32_t ai = 0u; ai < sl.alias_cnt; ai++) {
                                        const auto& ad = pack.aliases[sl.alias_off + ai];
                                        std::string_view tgt = ((size_t)ad.tgt_off + ad.tgt_len <= ssz)
                                                               ? std::string_view(sp + ad.tgt_off, ad.tgt_len)
                                                               : std::string_view();
                                        if (inp_names.count(tgt)) inproc_aliases.push_back(ai);
                                        else gas_aliases.push_back(ai);
                                    }
                                }
                            }
                            if (need_inproc) {
                                inproc_obj.clear();
                                if (!host_asm::assemble_mini_funcs_inproc(pack, sl, inproc_fns, inproc_aliases, inproc_obj)) {
                                    need_inproc = false;
                                    need_gas = true;
                                    gas_fns.clear();
                                    for (uint32_t fi = 0u; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                                    gas_aliases.clear();
                                    for (uint32_t ai = 0u; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                                }
                            }
                        }
                    } else {
                        for (uint32_t fi = 0u; fi < sl.func_cnt; fi++) gas_fns.push_back(fi);
                        for (uint32_t ai = 0u; ai < sl.alias_cnt; ai++) gas_aliases.push_back(ai);
                        need_gas = (!gas_fns.empty() || sl.top_asm_len > 0u);
                    }
                    if (need_gas) {
                        std::string gas = host_asm::serialize_mini_subset_to_gas(pack, sl, gas_fns, gas_aliases, sl.top_asm_len > 0u);
                        gas_obj.clear();
                        if (!host_asm::assemble_gas_to_obj(gas, sl.tu_id, gas_obj)) {
                            fprintf(stderr, "gpucc: x86-64 asm assembly failed on tu=%u\n", sl.tu_id);
                            std::exit(1);
                        }
                    }
                    const uint8_t* cur_a = out.elf_buf.data() + out.tu_off[sl.tu_id];
                    size_t cur_a_sz = out.tu_size[sl.tu_id];
                    bool ok_merge = false;
                    if (need_inproc && need_gas) {
                        tmp_obj.clear();
                        ok_merge = host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), tmp_obj) &&
                                   host_elf::merge_elf64_objs(tmp_obj.data(), tmp_obj.size(), gas_obj.data(), gas_obj.size(), merged_objs[sl.tu_id]);
                    } else if (need_inproc) {
                        ok_merge = host_elf::merge_elf64_objs(cur_a, cur_a_sz, inproc_obj.data(), inproc_obj.size(), merged_objs[sl.tu_id]);
                    } else if (need_gas) {
                        ok_merge = host_elf::merge_elf64_objs(cur_a, cur_a_sz, gas_obj.data(), gas_obj.size(), merged_objs[sl.tu_id]);
                    }
                    if (!ok_merge) {
                        fprintf(stderr, "gpucc: ELF64 inline-asm merge failed on tu=%u\n", sl.tu_id);
                        std::exit(1);
                    }
                    tu_replaced[sl.tu_id] = 1u;
                }

                // Rebuild out.elf_buf with merged objects
                std::vector<uint8_t> new_buf;
                std::vector<uint32_t> new_off(num_tus), new_sz(num_tus);
                for (uint32_t t = 0; t < num_tus; t++) {
                    new_off[t] = (uint32_t)new_buf.size();
                    if (tu_replaced[t]) {
                        new_buf.insert(new_buf.end(), merged_objs[t].begin(), merged_objs[t].end());
                        new_sz[t] = (uint32_t)merged_objs[t].size();
                    } else {
                        const uint8_t* p = out.elf_buf.data() + out.tu_off[t];
                        new_buf.insert(new_buf.end(), p, p + out.tu_size[t]);
                        new_sz[t] = out.tu_size[t];
                    }
                }
                out.elf_buf.swap(new_buf);
                out.tu_off.swap(new_off);
                out.tu_size.swap(new_sz);
            }
        }
    }

    }
}
