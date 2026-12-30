#pragma once
#include "metal_compat.metal.h"

// Must match host src/common.cuh EXACTLY (same field types, order, and sizes)!

enum CompileFlags : uint32_t {
    CF_NONE                = 0,
    CF_KERNEL_MODEL        = 1u << 0,
    CF_NO_SSE              = 1u << 1,
    CF_UNSIGNED_CHAR       = 1u << 2,
    CF_TARGET_ARM64_DARWIN = 1u << 3,
};

enum TokKind : uint8_t {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    TK_AUTO,
    TK_BOOL,
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,
    TK_CONST,
    TK_CONTINUE,
    TK_DEFAULT,
    TK_DO,
    TK_DOUBLE,
    TK_ELSE,
    TK_ENUM,
    TK_EXTERN,
    TK_FLOAT_KW,
    TK_FOR,
    TK_GOTO,
    TK_IF,
    TK_INLINE,
    TK_INT_KW,
    TK_LONG,
    TK_REGISTER,
    TK_RESTRICT,
    TK_RETURN,
    TK_SHORT,
    TK_SIGNED,
    TK_SIZEOF,
    TK_STATIC,
    TK_STRUCT,
    TK_SWITCH,
    TK_TYPEDEF,
    TK_UNION,
    TK_UNSIGNED,
    TK_VOID,
    TK_VOLATILE,
    TK_WHILE,

    TK_ATTRIBUTE,
    TK_EXTENSION,
    TK_ASM,
    TK_TYPEOF,
    TK_ALIGNOF,
    TK_ALIGNAS,
    TK_STATIC_ASSERT,
    TK_NORETURN,
    TK_THREAD,
    TK_BUILTIN_VA_LIST,
    TK_BUILTIN_VA_START,
    TK_BUILTIN_VA_ARG,
    TK_BUILTIN_VA_END,
    TK_BUILTIN_VA_COPY,
    TK_BUILTIN_OFFSETOF,
    TK_BUILTIN_EXPECT,
    TK_BUILTIN_CONSTANT_P,
    TK_BUILTIN_UNREACHABLE,
    TK_BUILTIN_BSWAP16,
    TK_BUILTIN_BSWAP32,
    TK_BUILTIN_BSWAP64,
    TK_BUILTIN_CLZ,
    TK_BUILTIN_CLZLL,
    TK_BUILTIN_CTZ,
    TK_BUILTIN_CTZLL,
    TK_BUILTIN_POPCOUNT,
    TK_BUILTIN_POPCOUNTLL,
    TK_BUILTIN_INF,
    TK_BUILTIN_NAN,
    TK_GENERIC,
    TK_AUTO_TYPE,
    TK_BUILTIN_CHOOSE_EXPR,
    TK_BUILTIN_TYPES_COMPAT,
    TK_BUILTIN_TRAP,
    TK_BUILTIN_PREFETCH,
    TK_BUILTIN_EXTRACT_RET,
    TK_BUILTIN_FFS,
    TK_BUILTIN_FFSLL,
    TK_BUILTIN_OBJ_SIZE,
    TK_BUILTIN_RET_ADDR,
    TK_BUILTIN_FRAME_ADDR,
    TK_BUILTIN_MEMCPY,
    TK_BUILTIN_MEMSET,
    TK_BUILTIN_MEMMOVE,
    TK_BUILTIN_MEMCMP,
    TK_BUILTIN_STRLEN,
    TK_BUILTIN_ADD_OVF,
    TK_BUILTIN_SUB_OVF,
    TK_BUILTIN_MUL_OVF,
    TK_BUILTIN_ALLOCA,
    TK_INT128,
    TK_FLOAT32,
    TK_FLOAT64,
    TK_FLOAT32X,
    TK_FLOAT64X,

    TK_LPAREN,
    TK_RPAREN,
    TK_LBRACK,
    TK_RBRACK,
    TK_LBRACE,
    TK_RBRACE,
    TK_DOT,
    TK_ARROW,
    TK_INC,
    TK_DEC,
    TK_AMP,
    TK_STAR,
    TK_PLUS,
    TK_MINUS,
    TK_TILDE,
    TK_BANG,
    TK_SLASH,
    TK_PERCENT,
    TK_SHL,
    TK_SHR,
    TK_LT,
    TK_GT,
    TK_LE,
    TK_GE,
    TK_EQ,
    TK_NE,
    TK_CARET,
    TK_PIPE,
    TK_LAND,
    TK_LOR,
    TK_QUEST,
    TK_COLON,
    TK_SEMI,
    TK_ELLIPSIS,
    TK_ASSIGN,
    TK_MUL_ASSIGN,
    TK_DIV_ASSIGN,
    TK_MOD_ASSIGN,
    TK_ADD_ASSIGN,
    TK_SUB_ASSIGN,
    TK_SHL_ASSIGN,
    TK_SHR_ASSIGN,
    TK_AND_ASSIGN,
    TK_XOR_ASSIGN,
    TK_OR_ASSIGN,
    TK_COMMA,
    TK_HASH,
    TK_HASHHASH,

    TK_COUNT
};

enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6,
};

struct VfsFileEntry {
    uint32_t path_off;
    uint32_t path_len;
    uint32_t dir_off;
    uint32_t dir_len;
    uint32_t data_off;
    uint32_t data_len;
    uint64_t path_hash;
    int32_t  include_dir_id;
    uint64_t guard_hash;
    uint32_t guard_off;
    uint32_t guard_len;
};

struct VfsLookupSlot {
    uint64_t key_hash;
    uint32_t key_off;
    uint32_t key_len;
    int32_t  file_id;
};

struct GpuVfs {
    device char*          d_data;
    uint32_t              data_size;
    device char*          d_paths;
    uint32_t              paths_size;
    device VfsFileEntry*  d_files;
    uint32_t              num_files;

    device VfsLookupSlot* d_hash;
    device char*          d_keys;
    uint32_t              hash_cap;

    device uint32_t*      d_inc_off;
    device uint32_t*      d_inc_len;
    uint32_t              num_inc_dirs;

    device char*          d_predefs;
    uint32_t              predefs_len;

    int32_t               force_inc_fids[8];
    uint32_t              num_force_inc;
};

struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;
    uint32_t pp_len;
    uint32_t tok_start;
    uint32_t tok_count;
    uint32_t func_start;
    uint32_t func_count;
    int32_t  error_code;
    uint32_t error_line;
    char     error_msg[128];
};

struct TokenStreamSoA {
    device char*     d_src;
    uint32_t         src_size;
    uint32_t         src_cap;
    device uint8_t*  d_kind;
    device uint32_t* d_off;
    device uint32_t* d_len;
    device uint64_t* d_val;
    device uint16_t* d_flags;
    device uint32_t* d_match;
    device int32_t*  d_depth;
    device uint32_t* d_line;
    uint32_t         total_tokens;
    uint32_t         cap_tokens;
};

struct FuncJob {
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t type_id;
    uint32_t body_start;
    uint32_t body_end;
    uint32_t tok_len;
    uint32_t code_off;
    uint32_t code_len;
    uint32_t reloc_off;
    uint32_t reloc_count;
    uint32_t text_sec_off;
    int32_t  error_code;
    uint32_t func_flags;
};

// ============================================================
// Shared 9-State Lexical DFA Monoid
// ============================================================
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

constant constexpr uint64_t DFA_IDENTITY = 0x0876543210ull;

inline uint64_t dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1<<4) | (s2<<8) | (s3<<12) | (s4<<16) | (s5<<20) | (s6<<24) | (s7<<28) | (s8<<32);
}

inline uint64_t dfa_char_trans(uchar c) {
    switch (c) {
        case '/':  return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

inline uint64_t dfa_compose(uint64_t f, uint64_t g) {
    uint64_t r = 0;
    for (int s = 0; s < 9; s++) {
        uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFull);
        uint64_t dst = (g >> (mid * 4)) & 0xFull;
        r |= (dst << (s * 4));
    }
    return r;
}

inline uint8_t dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFull);
}
