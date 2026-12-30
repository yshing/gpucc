#include "compiler_api.hpp"
#include "metal_runtime.h"
#include "metal_primitives.h"
#include <chrono>
#include <vector>
#include <cstring>
#include <cstdio>
#include <algorithm>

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
    uint8_t  used_callee_mask;
    uint8_t  pad[3];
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

struct ArchDParseFallbackArgs {
    uint64_t d_ts;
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

static_assert(sizeof(DeclHotCache) == 16000, "DeclHotCache size mismatch");
static_assert(sizeof(DeferredFuncDecl) == 32, "DeferredFuncDecl size mismatch");
static_assert(sizeof(DeferredStructDef) == 24, "DeferredStructDef size mismatch");
static_assert(sizeof(DeferredGlobalInit) == 36, "DeferredGlobalInit size mismatch");

struct DeclPassArgs {
    uint64_t d_ts;
    uint64_t d_tus;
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

} // namespace mtl_d

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

void gpu_arch_d_release_pool() {}

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* /*pch*/,
    const int8_t* /*d_tu_pch_id*/)
{
    bool is_arm64 = (compile_flags & CF_TARGET_ARM64_DARWIN) != 0u;
    const char* lib_name = is_arm64 ? "arch_d_arm64" : "arch_d";
    METAL_CHECK(metal_preload_library(lib_name));

    uint32_t avg_tok = ts.total_tokens / (num_tus ? num_tus : 1u);
    bool heavy_tu = (avg_tok > 120000u) || (num_tus <= 8u && ts.total_tokens > 200000u);
    bool single_giant = (num_tus <= 8u && ts.total_tokens > 200000u);
    const uint32_t MAX_TYPES_TU  = heavy_tu ? 65536u  : 16384u;
    const uint32_t MAX_FIELDS_TU = heavy_tu ? 131072u : 32768u;
    const uint32_t MAX_PARAMS_TU = heavy_tu ? 131072u : 32768u;
    const uint32_t MAX_SYMS_TU   = heavy_tu ? 65536u  : 16384u;
    const uint32_t MAX_RODATA_TU = single_giant ? (8u * 1024u * 1024u) : (2u * 1024u * 1024u);
    const uint32_t MAX_DATA_TU   = single_giant ? (8u * 1024u * 1024u) : (2u * 1024u * 1024u);
    const uint32_t MAX_DRELOC_TU = heavy_tu ? 65536u : 32768u;
    const uint32_t MAX_SYNTH_TU  = single_giant ? (1024u * 1024u) : (256u * 1024u);
    const uint32_t MAX_CSECS_TU  = 64u;
    const uint32_t MAX_CDATA_TU  = 4096u;
    const uint32_t MAX_JOBS_TU   = heavy_tu ? 16384u : 8192u;

    void* d_all_types   = nullptr;
    void* d_all_fields  = nullptr;
    void* d_all_params  = nullptr;
    void* d_all_syms    = nullptr;
    void* d_all_shash   = nullptr;
    void* d_all_thash   = nullptr;
    void* d_all_rodata  = nullptr;
    void* d_all_data    = nullptr;
    void* d_all_drelocs = nullptr;
    void* d_all_synth   = nullptr;
    void* d_all_csecs      = nullptr;
    void* d_all_cdata      = nullptr;
    void* d_all_hot_caches = nullptr;
    void* d_envs           = nullptr;
    void* d_ts             = nullptr;

    METAL_CHECK(metal_malloc(&d_all_types,      (size_t)num_tus * MAX_TYPES_TU  * sizeof(mtl_d::TypeRec)));
    METAL_CHECK(metal_malloc(&d_all_fields,     (size_t)num_tus * MAX_FIELDS_TU * sizeof(mtl_d::FieldRec)));
    METAL_CHECK(metal_malloc(&d_all_params,     (size_t)num_tus * MAX_PARAMS_TU * sizeof(mtl_d::FuncParamRec)));
    METAL_CHECK(metal_malloc(&d_all_syms,       (size_t)num_tus * MAX_SYMS_TU   * sizeof(mtl_d::SymRec)));
    METAL_CHECK(metal_malloc(&d_all_shash,      (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
    METAL_CHECK(metal_malloc(&d_all_thash,      (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
    METAL_CHECK(metal_malloc(&d_all_rodata,     (size_t)num_tus * MAX_RODATA_TU));
    METAL_CHECK(metal_malloc(&d_all_data,       (size_t)num_tus * MAX_DATA_TU));
    METAL_CHECK(metal_malloc(&d_all_drelocs,    (size_t)num_tus * MAX_DRELOC_TU * sizeof(mtl_d::RelocRec)));
    METAL_CHECK(metal_malloc(&d_all_synth,      (size_t)num_tus * MAX_SYNTH_TU));
    METAL_CHECK(metal_malloc(&d_all_csecs,      (size_t)num_tus * MAX_CSECS_TU  * sizeof(mtl_d::CustomSecRec)));
    METAL_CHECK(metal_malloc(&d_all_cdata,      (size_t)num_tus * MAX_CDATA_TU  * sizeof(mtl_d::CustomDataItem)));
    METAL_CHECK(metal_malloc(&d_all_hot_caches, (size_t)num_tus * sizeof(mtl_d::DeclHotCache)));
    METAL_CHECK(metal_malloc(&d_envs,           (size_t)num_tus * sizeof(mtl_d::TuEnv)));
    METAL_CHECK(metal_malloc(&d_ts,             sizeof(TokenStreamSoA)));

    METAL_CHECK(metal_memset(d_all_shash,      0xFF, (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
    METAL_CHECK(metal_memset(d_all_thash,      0xFF, (size_t)num_tus * mtl_d::TU_SYM_HASH_CAP * sizeof(int32_t)));
    METAL_CHECK(metal_memset(d_all_data,       0x00, (size_t)num_tus * MAX_DATA_TU));
    METAL_CHECK(metal_memset(d_all_csecs,      0x00, (size_t)num_tus * MAX_CSECS_TU * sizeof(mtl_d::CustomSecRec)));
    METAL_CHECK(metal_memset(d_all_cdata,      0x00, (size_t)num_tus * MAX_CDATA_TU * sizeof(mtl_d::CustomDataItem)));
    METAL_CHECK(metal_memset(d_all_hot_caches, 0x00, (size_t)num_tus * sizeof(mtl_d::DeclHotCache)));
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
        e.hot_cache       = (uint64_t)d_all_hot_caches + (uint64_t)t * sizeof(mtl_d::DeclHotCache);
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
    }
    METAL_CHECK(metal_memcpy(d_envs, h_envs.data(), sizeof(mtl_d::TuEnv) * num_tus, metalMemcpyHostToDevice));

    uint32_t max_def_funcs   = std::min(262144u, std::max(65536u, ts.total_tokens / 8u));
    uint32_t max_def_structs = 32768u;
    uint32_t max_def_inits   = 16384u;
    uint32_t slow_cap        = std::max(max_def_funcs, max_def_structs);
    uint32_t decl_workers    = std::max(num_tus, 128u);
    constexpr uint32_t STRUCT_FBUF_CAP = 512u;

    void* d_raw_jobs       = nullptr;
    void* d_fcnt           = nullptr;
    void* d_foff           = nullptr;
    void* d_decl_scratches = nullptr;
    void* d_def_funcs      = nullptr;
    void* d_def_structs    = nullptr;
    void* d_def_inits      = nullptr;
    void* d_slow_idx       = nullptr;
    void* d_struct_fbufs   = nullptr;
    void* d_decl_ctrl      = nullptr;
    METAL_CHECK(metal_malloc(&d_raw_jobs,       (size_t)num_tus * MAX_JOBS_TU * sizeof(FuncJob)));
    METAL_CHECK(metal_malloc(&d_fcnt,           (num_tus + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc(&d_foff,           (num_tus + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc(&d_decl_scratches, (size_t)decl_workers * sizeof(mtl_d::DeclScratch)));
    METAL_CHECK(metal_malloc(&d_def_funcs,      (size_t)max_def_funcs * sizeof(mtl_d::DeferredFuncDecl)));
    METAL_CHECK(metal_malloc(&d_def_structs,    (size_t)max_def_structs * sizeof(mtl_d::DeferredStructDef)));
    METAL_CHECK(metal_malloc(&d_def_inits,      (size_t)max_def_inits * sizeof(mtl_d::DeferredGlobalInit)));
    METAL_CHECK(metal_malloc(&d_slow_idx,       (size_t)slow_cap * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc(&d_struct_fbufs,   (size_t)128u * STRUCT_FBUF_CAP * sizeof(mtl_d::FieldRec)));
    METAL_CHECK(metal_malloc(&d_decl_ctrl,      16u * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_fcnt,      0,    (num_tus + 1u) * sizeof(uint32_t)));
    METAL_CHECK(metal_memset(d_decl_ctrl, 0,    16u * sizeof(uint32_t)));

    // D0: TU Declaration Pass (Phase 3A + Parallel Phase 3B!)
    double t0 = now_ms();
    const bool decl_prof = (getenv("GPUCC_DECL_PROFILE") != nullptr);
    double t3a_0 = t0, t3a_ms = 0.0, t3bs_ms = 0.0, t3bf_ms = 0.0, t3bi_ms = 0.0;
    {
        mtl_d::DeclPassArgs da{};
        da.d_ts = (uint64_t)d_ts;
        da.d_tus = (uint64_t)d_tus;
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
        da.num_tus = num_tus;
        da.max_jobs_per_tu = MAX_JOBS_TU;
        da.max_def_funcs = max_def_funcs;
        da.max_def_structs = max_def_structs;
        da.max_def_inits = max_def_inits;
        da._pad = 0u;
        METAL_CHECK(metal_launch(lib_name, "k_decl_pass", num_tus, 1, da));
    }
    METAL_CHECK(metal_sync());
    t3a_ms = now_ms() - t3a_0;

    uint32_t h_dctrl[16] = {};
    METAL_CHECK(metal_memcpy(h_dctrl, d_decl_ctrl, sizeof(h_dctrl), metalMemcpyDeviceToHost));
    uint32_t n_def_funcs   = std::min(h_dctrl[0], max_def_funcs);
    uint32_t n_def_structs = std::min(h_dctrl[1], max_def_structs);
    uint32_t n_def_inits   = std::min(h_dctrl[2], max_def_inits);

    uint32_t sm_count = (uint32_t)metal_dev_info_get().sm_count;
    uint32_t p3b_w = std::min(128u, std::max(32u, sm_count * 4u));

    // Phase 3B-Struct: Parallel struct parsing + convergence layout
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
        sfa.d_slow_cnt = (uint64_t)d_decl_ctrl + 12ull; // [3]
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
            ssa.d_next_struct = (uint64_t)d_decl_ctrl + 16ull; // [4]
            ssa.d_unparsed_cnt = (uint64_t)d_decl_ctrl + 20ull; // [5]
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

        // Layout convergence loop (up to 4 outer rounds if unparsed structs wait on sizeof(other))
        for (int outer = 0; outer < 4; outer++) {
            uint32_t pending = 0u;
            for (int pass = 0; pass < 8; pass++) {
                METAL_CHECK(metal_memcpy((uint8_t*)d_decl_ctrl + 24u, &zero_u, sizeof(uint32_t), metalMemcpyHostToDevice));
                mtl_d::DeclDeferredStructsLayoutArgs la{};
                la.d_def_structs = (uint64_t)d_def_structs;
                la.d_def_struct_cnt = (uint64_t)d_decl_ctrl + 4ull;
                la.d_pending_cnt = (uint64_t)d_decl_ctrl + 24ull; // [6]
                la.d_envs = (uint64_t)d_envs;
                la.max_def_structs = max_def_structs;
                la.force_complete = (outer == 3 && pass == 7) ? 1u : 0u;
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
    t3bs_ms = now_ms() - tbs0;

    // Phase 3B-Func: Parallel function signature parsing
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
        ffa.d_slow_cnt = (uint64_t)d_decl_ctrl + 28ull; // [7]
        ffa.max_def_funcs = max_def_funcs;
        ffa.max_jobs_per_tu = MAX_JOBS_TU;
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
            fsa.d_next_func = (uint64_t)d_decl_ctrl + 32ull; // [8]
            fsa.d_envs = (uint64_t)d_envs;
            fsa.d_raw_jobs = (uint64_t)d_raw_jobs;
            fsa.d_decl_scratches = (uint64_t)d_decl_scratches;
            fsa.n_slow = n_slow_f;
            fsa.max_def_funcs = max_def_funcs;
            fsa.max_jobs_per_tu = MAX_JOBS_TU;
            METAL_CHECK(metal_launch(lib_name, "k_decl_deferred_funcs_slow", std::min(p3b_w, n_slow_f), 1, fsa));
            METAL_CHECK(metal_sync());
        }
    }
    t3bf_ms = now_ms() - tbf0;

    // Phase 3B-Init: Parallel SIMDgroup global initializer pass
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
    t3bi_ms = now_ms() - tbi0;

    if (decl_prof) {
        fprintf(stderr, "[DECL-PROF] 3A=%.2fms 3B-S=%.2fms(%u) 3B-F=%.2fms(%u) 3B-I=%.2fms(%u)\n",
                t3a_ms, t3bs_ms, n_def_structs, t3bf_ms, n_def_funcs, t3bi_ms, n_def_inits);
    }

    metal_exclusive_sum_u32((const uint32_t*)d_fcnt, (uint32_t*)d_foff, num_tus + 1u);
    uint32_t total_funcs = 0;
    METAL_CHECK(metal_memcpy(&total_funcs, (uint8_t*)d_foff + num_tus * sizeof(uint32_t), sizeof(uint32_t), metalMemcpyDeviceToHost));
    prof.gpu_decl_pass_ms = now_ms() - t0;
    prof.total_funcs = total_funcs;

    metal_free(d_all_hot_caches);
    metal_free(d_def_funcs);
    metal_free(d_def_structs);
    metal_free(d_def_inits);
    metal_free(d_slow_idx);
    metal_free(d_struct_fbufs);
    metal_free(d_decl_ctrl);

    void* d_jobs = nullptr;
    void* d_keys_in = nullptr;
    void* d_keys_out = nullptr;
    void* d_vals_in = nullptr;
    void* d_vals_out = nullptr;
    uint32_t job_alloc = total_funcs ? total_funcs : 1u;
    METAL_CHECK(metal_malloc(&d_jobs,     sizeof(FuncJob)  * job_alloc));
    METAL_CHECK(metal_malloc(&d_keys_in,  sizeof(uint32_t) * job_alloc));
    METAL_CHECK(metal_malloc(&d_keys_out, sizeof(uint32_t) * job_alloc));
    METAL_CHECK(metal_malloc(&d_vals_in,  sizeof(uint32_t) * job_alloc));
    METAL_CHECK(metal_malloc(&d_vals_out, sizeof(uint32_t) * job_alloc));

    t0 = now_ms();
    {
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

    metal_free(d_raw_jobs); metal_free(d_fcnt); metal_free(d_foff); metal_free(d_decl_scratches);
    metal_free(d_keys_in); metal_free(d_keys_out); metal_free(d_vals_in);

    // Arena sizing for D1/D2/D3
    const uint32_t IR_ARENA_CAP    = 16u * 1024u * 1024u; // 16M IrOps = 256 MB
    const uint32_t CODE_ARENA_CAP  = 192u * 1024u * 1024u;
    const uint32_t RELOC_ARENA_CAP = 4u * 1024u * 1024u;

    void* d_ir_arena    = nullptr;
    void* d_ir_meta     = nullptr;
    void* d_ir_to_byte  = nullptr;
    void* d_code_arena  = nullptr;
    void* d_reloc_arena = nullptr;
    void* d_bumps       = nullptr;
    METAL_CHECK(metal_malloc(&d_ir_arena,    (size_t)IR_ARENA_CAP * sizeof(mtl_d::IrOp)));
    METAL_CHECK(metal_malloc(&d_ir_meta,     (size_t)job_alloc * sizeof(mtl_d::IrFuncMeta)));
    METAL_CHECK(metal_malloc(&d_ir_to_byte,  (size_t)IR_ARENA_CAP * sizeof(uint32_t)));
    METAL_CHECK(metal_malloc(&d_code_arena,  CODE_ARENA_CAP));
    METAL_CHECK(metal_malloc(&d_reloc_arena, (size_t)RELOC_ARENA_CAP * sizeof(mtl_d::RelocRec)));
    METAL_CHECK(metal_malloc(&d_bumps,       sizeof(uint32_t) * 8u));
    METAL_CHECK(metal_memset(d_bumps, 0,     sizeof(uint32_t) * 8u));

    // Remove duplicate sm_count declaration further down
    uint32_t max_w = sm_count * 4u;
    if (max_w > 128u) max_w = 128u;
    uint32_t num_workers = (total_funcs < max_w) ? total_funcs : max_w;
    if (num_workers < 1u) num_workers = 1u;

    void* d_scratches = nullptr;
    METAL_CHECK(metal_malloc(&d_scratches, (size_t)num_workers * sizeof(mtl_d::FuncScratch)));

    // D1: Parse to Compact Micro-Op IR (with Intra-Function Parallel Splitting!)
    t0 = now_ms();
    const bool tr_par = (getenv("GPUCC_TRACE") != nullptr);
    const bool enable_par_split = (getenv("GPUCC_NO_PAR_SPLIT") == nullptr) && (total_funcs > 0u);
    bool ran_par = false;
    if (enable_par_split) {
        uint32_t cand_n = std::min(mtl_d::PAR_MAX_FUNCS, total_funcs);
        void* d_par_funcs     = nullptr;
        void* d_par_chunks    = nullptr;
        void* d_job_par_id    = nullptr;
        void* d_par_ctrl      = nullptr;
        void* d_fallback_jids = nullptr;
        METAL_CHECK(metal_malloc(&d_par_funcs,     (size_t)mtl_d::PAR_MAX_FUNCS * sizeof(mtl_d::ParFuncDesc)));
        METAL_CHECK(metal_malloc(&d_par_chunks,    (size_t)mtl_d::PAR_MAX_CHUNKS * sizeof(mtl_d::ParChunkResult)));
        METAL_CHECK(metal_malloc(&d_job_par_id,    (size_t)job_alloc * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc(&d_par_ctrl,      8u * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc(&d_fallback_jids, (size_t)mtl_d::PAR_MAX_FUNCS * sizeof(uint32_t)));
        METAL_CHECK(metal_memset(d_job_par_id, 0xFF, (size_t)job_alloc * sizeof(uint32_t)));
        METAL_CHECK(metal_memset(d_par_ctrl,   0x00, 8u * sizeof(uint32_t)));

        // D1a: Plan splits over largest functions
        mtl_d::ParPlanArgs pla{};
        pla.d_ts = (uint64_t)d_ts;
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
        METAL_CHECK(metal_sync());

        uint32_t h_ctrl[8] = {};
        METAL_CHECK(metal_memcpy(h_ctrl, d_par_ctrl, sizeof(h_ctrl), metalMemcpyDeviceToHost));
        uint32_t n_par_funcs  = std::min(h_ctrl[0], mtl_d::PAR_MAX_FUNCS);
        uint32_t n_par_chunks = std::min(h_ctrl[1], mtl_d::PAR_MAX_CHUNKS);

        if (n_par_funcs > 0u && n_par_chunks > 0u) {
            ran_par = true;
            // D1b: Compile skeletons in parallel
            mtl_d::ArchDParseSkelArgs sa{};
            sa.d_ts = (uint64_t)d_ts;
            sa.d_envs = (uint64_t)d_envs;
            sa.d_jobs = (uint64_t)d_jobs;
            sa.d_scratches = (uint64_t)d_scratches;
            sa.d_ir_arena = (uint64_t)d_ir_arena;
            sa.d_ir_bump = (uint64_t)d_bumps + 4ull;
            sa.d_meta = (uint64_t)d_ir_meta;
            sa.d_par_funcs = (uint64_t)d_par_funcs;
            sa.n_par_funcs = n_par_funcs;
            sa.ir_arena_cap = IR_ARENA_CAP;
            METAL_CHECK(metal_launch(lib_name, is_arm64 ? "k_arch_d_arm64_parse_skeletons" : "k_arch_d_parse_skeletons", n_par_funcs, 1, sa));
            METAL_CHECK(metal_sync());

            // D1c: Steal parallel chunks first, then all remaining unsplit functions
            mtl_d::ArchDParseChunksRestArgs cra{};
            cra.d_ts = (uint64_t)d_ts;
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
            METAL_CHECK(metal_sync());

            // D1d: Parallel stitch skeleton + chunks into contiguous IR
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
            METAL_CHECK(metal_sync());

            // D1e: Fallback compile any aborted split functions unsplit
            uint32_t n_fb = 0u;
            METAL_CHECK(metal_memcpy(&n_fb, (uint8_t*)d_par_ctrl + 20u, sizeof(uint32_t), metalMemcpyDeviceToHost));
            if (n_fb > mtl_d::PAR_MAX_FUNCS) n_fb = mtl_d::PAR_MAX_FUNCS;
            if (n_fb > 0u) {
                mtl_d::ArchDParseFallbackArgs fba{};
                fba.d_ts = (uint64_t)d_ts;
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
            }

            if (tr_par) {
                fprintf(stderr, "[TRACE-PAR] funcs=%u chunks=%u (sw=%u if=%u seq=%u) fb=%u\n",
                        n_par_funcs, n_par_chunks, h_ctrl[2], h_ctrl[3], h_ctrl[4], n_fb);
            }
        } else if (tr_par) {
            fprintf(stderr, "[TRACE-PAR] funcs=0 chunks=0\n");
        }

        metal_free(d_par_funcs);
        metal_free(d_par_chunks);
        metal_free(d_job_par_id);
        metal_free(d_par_ctrl);
        metal_free(d_fallback_jids);
    }

    if (!ran_par && total_funcs > 0u) {
        mtl_d::ArchDParseToIrArgs pa{};
        pa.d_ts = (uint64_t)d_ts;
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
    prof.gpu_func_parse_ir_ms = now_ms() - t0;
    metal_free(d_scratches);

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

    metal_free(d_ir_arena);
    metal_free(d_ir_meta);
    metal_free(d_ir_to_byte);
    metal_free(d_vals_out);

    // D4: Parallel Object Emitter (Mach-O 64-bit ARM64 or ELF64 x86-64)
    if (is_arm64) {
        void* d_mo_out  = nullptr;
        void* d_mo_szs  = nullptr;
        void* d_mo_offs = nullptr;
        void* d_sym_map = nullptr;
        void* d_func_rel_off = nullptr;
        METAL_CHECK(metal_malloc(&d_mo_out,  sizeof(mtl_d::MachoLayoutDesc) * num_tus));
        METAL_CHECK(metal_malloc(&d_mo_szs,  sizeof(uint32_t) * (num_tus + 1u)));
        METAL_CHECK(metal_malloc(&d_mo_offs, sizeof(uint32_t) * (num_tus + 1u)));
        METAL_CHECK(metal_malloc(&d_sym_map, (size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t)));
        METAL_CHECK(metal_malloc(&d_func_rel_off, (size_t)job_alloc * sizeof(uint32_t)));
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
            METAL_CHECK(metal_launch(lib_name, "k_macho_layout_tus", num_tus, 1, ma));
        }
        metal_exclusive_sum_u32((const uint32_t*)d_mo_szs, (uint32_t*)d_mo_offs, num_tus + 1u);
        uint32_t total_mo_bytes = 0;
        METAL_CHECK(metal_memcpy(&total_mo_bytes, (uint8_t*)d_mo_offs + num_tus * sizeof(uint32_t), sizeof(uint32_t), metalMemcpyDeviceToHost));

        void* d_mo_buf = nullptr;
        METAL_CHECK(metal_malloc(&d_mo_buf, total_mo_bytes + 64u));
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
            uint32_t fg = (total_funcs + 127u) / 128u;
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

        metal_free(d_mo_out); metal_free(d_mo_szs); metal_free(d_mo_offs);
        metal_free(d_sym_map); metal_free(d_func_rel_off); metal_free(d_mo_buf);
    } else {
    void* d_elf_out = nullptr;
    void* d_elf_szs = nullptr;
    void* d_elf_offs = nullptr;
    void* d_sym_map = nullptr;
    METAL_CHECK(metal_malloc(&d_elf_out,  sizeof(mtl_d::ElfOutputDesc) * num_tus));
    METAL_CHECK(metal_malloc(&d_elf_szs,  sizeof(uint32_t) * (num_tus + 1u)));
    METAL_CHECK(metal_malloc(&d_elf_offs, sizeof(uint32_t) * (num_tus + 1u)));
    METAL_CHECK(metal_malloc(&d_sym_map,  (size_t)num_tus * MAX_SYMS_TU * sizeof(uint32_t)));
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

    void* d_elf_buf = nullptr;
    METAL_CHECK(metal_malloc(&d_elf_buf, total_elf_bytes + 64u));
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

    metal_free(d_elf_out); metal_free(d_elf_szs); metal_free(d_elf_offs);
    metal_free(d_sym_map); metal_free(d_elf_buf);
    }

    metal_free(d_all_types); metal_free(d_all_fields); metal_free(d_all_params);
    metal_free(d_all_syms); metal_free(d_all_shash); metal_free(d_all_thash);
    metal_free(d_all_rodata); metal_free(d_all_data); metal_free(d_all_drelocs); metal_free(d_all_synth);
    metal_free(d_all_csecs); metal_free(d_all_cdata);
    metal_free(d_envs); metal_free(d_ts); metal_free(d_jobs);
    metal_free(d_code_arena); metal_free(d_reloc_arena); metal_free(d_bumps);
}
