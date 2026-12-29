#include <metal_stdlib>
#include "common_types.metal.h"
using namespace metal;

constant constexpr uint32_t LEX_CHUNK     = 32u;
constant constexpr uint32_t LEX_BLOCK     = 128u;
constant constexpr uint32_t LEX_SMEM_TOKS = 1536u;
constant constexpr uint32_t LEX_PAD_W     = (LEX_CHUNK / 4u) + 1u; // 9 words/chunk
constant constexpr uint32_t LEX_PAD_B     = LEX_PAD_W * 4u;        // 36 bytes/chunk

inline bool lex_is_space(uchar c)  { return (c == ' ') | ((uint32_t)(c - 9u) <= 4u); }
inline bool lex_is_id_s(uchar c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | (c == '_') | (c == '$'); }
inline bool lex_is_id_c(uchar c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | ((uint32_t)(c - '0') <= 9u) | (c == '_') | (c == '$'); }
inline bool lex_is_digit(uchar c)  { return (uint32_t)(c - '0') <= 9u; }

struct LexDfaArgs {
    device const char* d_src;
    device uint64_t*   d_chunk_trans;
    uint32_t           n;
    uint32_t           num_chunks;
};

kernel void k_dfa_chunk_reduce(
    constant LexDfaArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_src4[LEX_BLOCK * LEX_PAD_W];

    uint32_t block_base = bid * (LEX_CHUNK * LEX_BLOCK);
    uint32_t block_end  = block_base + (LEX_CHUNK * LEX_BLOCK);
    if (block_end > a.n) block_end = a.n;
    uint32_t block_len  = (block_end > block_base) ? (block_end - block_base) : 0u;

    uint32_t n4 = block_len >> 2;
    device const uint32_t* g4 = (device const uint32_t*)(a.d_src + block_base);
    for (uint32_t k = tid; k < n4; k += LEX_BLOCK) {
        s_src4[(k >> 3) * LEX_PAD_W + (k & 7u)] = g4[k];
    }
    uint32_t tail_s = n4 << 2;
    if (tail_s < block_len) {
        threadgroup char* s_src = (threadgroup char*)s_src4;
        for (uint32_t k = tail_s + tid; k < block_len; k += LEX_BLOCK) {
            s_src[(k >> 5) * LEX_PAD_B + (k & 31u)] = a.d_src[block_base + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t cid = bid * LEX_BLOCK + tid;
    if (cid >= a.num_chunks) return;
    uint32_t c_start = tid * LEX_CHUNK;
    uint32_t c_end   = c_start + LEX_CHUNK;
    if (c_end > block_len) c_end = block_len;
    uint32_t clen = (c_end > c_start) ? (c_end - c_start) : 0u;

    uint64_t acc = DFA_IDENTITY;
    uint32_t wbase = tid * LEX_PAD_W;
    uint32_t full_w = clen >> 2;
    for (uint32_t w = 0u; w < full_w; w++) {
        uint32_t v = s_src4[wbase + w];
        acc = dfa_compose(acc, dfa_char_trans((uchar)(v & 0xFFu)));
        acc = dfa_compose(acc, dfa_char_trans((uchar)((v >> 8) & 0xFFu)));
        acc = dfa_compose(acc, dfa_char_trans((uchar)((v >> 16) & 0xFFu)));
        acc = dfa_compose(acc, dfa_char_trans((uchar)(v >> 24)));
    }
    if (clen & 3u) {
        threadgroup const char* s_src = (threadgroup const char*)s_src4;
        uint32_t bbase = tid * LEX_PAD_B;
        for (uint32_t i = full_w << 2; i < clen; i++) {
            acc = dfa_compose(acc, dfa_char_trans((uchar)s_src[bbase + i]));
        }
    }
    a.d_chunk_trans[cid] = acc;
}

constexpr uint64_t lex_kw_hash(constant const char* s) {
    uint64_t h = 14695981039346656037ull;
    while (*s) { h ^= (uchar)*s++; h *= 1099511628211ull; }
    return h;
}

constexpr uint64_t lex_kw_hash_lit(const thread char* s) {
    uint64_t h = 14695981039346656037ull;
    while (*s) { h ^= (uchar)*s++; h *= 1099511628211ull; }
    return h;
}

#define LEX_KW_H(str) \
    ([&]() constexpr -> uint64_t { \
        constexpr char _s[] = str; \
        uint64_t _h = 14695981039346656037ull; \
        for (uint32_t _i = 0; _i + 1 < sizeof(_s); _i++) { _h ^= (uchar)_s[_i]; _h *= 1099511628211ull; } \
        return _h; \
    }())

inline TokKind classify_underscore_kw(uint64_t h, uint32_t len) {
    if (len < 5u || len > 30u) return TK_IDENT;
    switch (h) {
        case 0xD9DAA9CCD28A3322ull:                 return (len == 5u)  ? TK_BOOL : TK_IDENT;
        case 0x65ED1C7C3F2ABECFull:              return (len == 8u)  ? TK_GENERIC : TK_IDENT;
        case 0x665F94EA6319E2EDull:           return (len == 11u) ? TK_AUTO_TYPE : TK_IDENT;
        case 0xDF0DB049EB3CF7BEull:              return (len == 8u)  ? TK_COMPLEX : TK_IDENT;
        case 0x594D329ABC5F6292ull:              return (len == 8u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x597D4F9ABC88B79Bull:              return (len == 8u)  ? TK_ALIGNAS : TK_IDENT;
        case 0x3CEA097745E3F8E7ull:             return (len == 9u)  ? TK_NORETURN : TK_IDENT;
        case 0xCD47CCF774D8A325ull:              return (len == 8u)  ? TK_FLOAT32 : TK_IDENT;
        case 0xCD36C8F774CA2926ull:              return (len == 8u)  ? TK_FLOAT64 : TK_IDENT;
        case 0xA9A4A57B8C1D9707ull:             return (len == 9u)  ? TK_FLOAT32X : TK_IDENT;
        case 0x7E40DA7B73844ABAull:             return (len == 9u)  ? TK_FLOAT64X : TK_IDENT;
        case 0x35BE516825DF7E8Full:        return (len == 14u) ? TK_STATIC_ASSERT : TK_IDENT;
        case 0xD4CAA3900A493BDEull:         return (len == 13u) ? TK_THREAD : TK_IDENT;
        case 0x85F245B159D8AD47ull:         return (len == 13u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xA13258963E92A5E9ull:           return (len == 11u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xEE2158933B69B23Aull:         return (len == 13u) ? TK_EXTENSION : TK_IDENT;
        case 0x2E54DE0BE012CB93ull:            return (len == 10u) ? TK_RESTRICT : TK_IDENT;
        case 0x492B76BD25511B81ull:          return (len == 12u) ? TK_RESTRICT : TK_IDENT;
        case 0x82459FB519AE536Aull:              return (len == 8u)  ? TK_INLINE : TK_IDENT;
        case 0x47F4BC23571DC0F0ull:            return (len == 10u) ? TK_INLINE : TK_IDENT;
        case 0xCA0A010FBFE28EEEull:               return (len == 7u)  ? TK_CONST : TK_IDENT;
        case 0x2D980170BD318B14ull:             return (len == 9u)  ? TK_CONST : TK_IDENT;
        case 0x596670491D98ED2Bull:            return (len == 10u) ? TK_VOLATILE : TK_IDENT;
        case 0xBE836B2632F425D9ull:          return (len == 12u) ? TK_VOLATILE : TK_IDENT;
        case 0x2FFA249AD4D3258Full:              return (len == 8u)  ? TK_SIGNED : TK_IDENT;
        case 0x593B70299BF80FDDull:            return (len == 10u) ? TK_SIGNED : TK_IDENT;
        case 0xB2C7F0F658EB0F26ull:                 return (len == 5u)  ? TK_ASM : TK_IDENT;
        case 0xA5321922CB500B0Cull:               return (len == 7u)  ? TK_ASM : TK_IDENT;
        case 0xE499D936BD1683CEull:              return (len == 8u)  ? TK_TYPEOF : TK_IDENT;
        case 0x3DCB6C9C466662F4ull:            return (len == 10u) ? TK_TYPEOF : TK_IDENT;
        case 0x97BD425DEB4D8439ull:             return (len == 9u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x13D71E4B749C3117ull:           return (len == 11u) ? TK_ALIGNOF : TK_IDENT;
        case 0x43CFC8B676310BCBull:              return (len == 8u)  ? TK_THREAD : TK_IDENT;
        case 0xF1BEE3EE654D5095ull:              return (len == 8u)  ? TK_INT128 : TK_IDENT;
        case 0x841A379C699922BEull:            return (len == 10u) ? TK_INT128 : TK_IDENT;
        case 0xD5AAA2EA7DDF943Bull:     return (len == 17u) ? TK_BUILTIN_VA_LIST : TK_IDENT;
        case 0xEE0115FF7911B981ull:    return (len == 18u) ? TK_BUILTIN_VA_START : TK_IDENT;
        case 0x59C934271F589011ull:      return (len == 16u) ? TK_BUILTIN_VA_ARG : TK_IDENT;
        case 0x7DA7C52734022860ull:      return (len == 16u) ? TK_BUILTIN_VA_END : TK_IDENT;
        case 0x46AD6F6DE7299B3Aull:     return (len == 17u) ? TK_BUILTIN_VA_COPY : TK_IDENT;
        case 0x9783492EF58D8F35ull:    return (len == 18u) ? TK_BUILTIN_OFFSETOF : TK_IDENT;
        case 0xD7E3AA29C8C7691Eull:      return (len == 16u) ? TK_BUILTIN_EXPECT : TK_IDENT;
        case 0xB7EE479837C34984ull:  return (len == 20u) ? TK_BUILTIN_CONSTANT_P : TK_IDENT;
        case 0x96BC66ABD5053587ull: return (len == 21u) ? TK_BUILTIN_UNREACHABLE : TK_IDENT;
        case 0xCEF163ACD25B140Full:     return (len == 17u) ? TK_BUILTIN_BSWAP16 : TK_IDENT;
        case 0xCEF7EFACD2606DA1ull:     return (len == 17u) ? TK_BUILTIN_BSWAP32 : TK_IDENT;
        case 0xCF0263ACD2698742ull:     return (len == 17u) ? TK_BUILTIN_BSWAP64 : TK_IDENT;
        case 0xC7DBA1C8502EFA76ull:         return (len == 13u) ? TK_BUILTIN_CLZ : TK_IDENT;
        case 0xC92E01603FD2FA2Eull:        return (len == 14u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xAC26988C737F3E26ull:       return (len == 15u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xC78AA1C84FEAA34Eull:         return (len == 13u) ? TK_BUILTIN_CTZ : TK_IDENT;
        case 0xFB34095FCBB332C6ull:        return (len == 14u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0x8C9E97C7217F16DEull:       return (len == 15u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0xDEBE7069AB286579ull:    return (len == 18u) ? TK_BUILTIN_POPCOUNT : TK_IDENT;
        case 0xA5FE188DD5A3C2AFull:   return (len == 19u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0xB2867C020543F159ull:  return (len == 20u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0x94D097C833890B46ull:         return (len == 13u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x677D092F91DDE760ull:        return (len == 14u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0xA4345A3289778364ull:    return (len == 18u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x695BD2C81AE155F8ull:         return (len == 13u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0xE85CC805ACE47B7Aull:        return (len == 14u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0x0C62CBD138F1470Cull: return (len == 21u) ? TK_BUILTIN_CHOOSE_EXPR : TK_IDENT;
        case 0x1DB42E6E1D2E3300ull: return (len == 28u) ? TK_BUILTIN_TYPES_COMPAT : TK_IDENT;
        case 0x0D6F18D5DC8AEEE8ull:        return (len == 14u) ? TK_BUILTIN_TRAP : TK_IDENT;
        case 0x110623D4A3C7C150ull:    return (len == 18u) ? TK_BUILTIN_PREFETCH : TK_IDENT;
        case 0x4C4624E213D9ED87ull: return (len == 29u) ? TK_BUILTIN_EXTRACT_RET : TK_IDENT;
        case 0xAEB227C8422A743Cull:         return (len == 13u) ? TK_BUILTIN_FFS : TK_IDENT;
        case 0x032DE9486E23A3F0ull:        return (len == 14u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x8AA70213268F0214ull:       return (len == 15u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x78E53609D9BEDCE8ull: return (len == 21u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x9843EDCF6C311F82ull: return (len == 29u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x20AA2328055008EEull: return (len == 24u) ? TK_BUILTIN_RET_ADDR : TK_IDENT;
        case 0x2168DC1F0209F77Full: return (len == 23u) ? TK_BUILTIN_FRAME_ADDR : TK_IDENT;
        case 0xFA816C06EA7E6BAAull:      return (len == 16u) ? TK_BUILTIN_MEMCPY : TK_IDENT;
        case 0x838BFB0737AD5904ull:      return (len == 16u) ? TK_BUILTIN_MEMSET : TK_IDENT;
        case 0xEE051B49C5E16139ull:     return (len == 17u) ? TK_BUILTIN_MEMMOVE : TK_IDENT;
        case 0xFA8B5706EA869C80ull:      return (len == 16u) ? TK_BUILTIN_MEMCMP : TK_IDENT;
        case 0x4A87A4D355173F9Dull:      return (len == 16u) ? TK_BUILTIN_STRLEN : TK_IDENT;
        case 0xA36CC88298CB6835ull: return (len == 22u) ? TK_BUILTIN_ADD_OVF : TK_IDENT;
        case 0x7C19A2058E475E82ull: return (len == 22u) ? TK_BUILTIN_SUB_OVF : TK_IDENT;
        case 0xBC7B5E5DFEB5C176ull: return (len == 22u) ? TK_BUILTIN_MUL_OVF : TK_IDENT;
        case 0xCB1DD26C7AD60F0Full:       return (len == 16u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x45DB88DA912FD5D7ull: return (len == 30u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x594B8891F890A73Full:           return (len == 11u) ? TK_INT128 : TK_IDENT;
        case 0x7414BD2D6BAA2A11ull:     return (len == 17u) ? TK_TYPEOF : TK_IDENT;
        default:                                 return TK_IDENT;
    }
}

inline TokKind classify_keyword_hash_fast(uchar c0, uint64_t h, uint32_t len) {
    if (c0 == '_') return classify_underscore_kw(h, len);
    if (len < 2u || len > 13u || c0 < 'a' || c0 > 'w' || !((0x007E097Fu >> (c0 - 'a')) & 1u)) return TK_IDENT;
    switch (h) {
        case 0x6188E0AFCC81A8C9ull: return (len == 13u) ? TK_TYPEOF : TK_IDENT;
        case 0x5DC77784260A7236ull:          return (len == 4u)  ? TK_AUTO : TK_IDENT;
        case 0xE7599C190572C560ull:           return (len == 3u)  ? TK_ASM : TK_IDENT;
        case 0x93B7591DEBC7CE38ull:         return (len == 5u)  ? TK_BREAK : TK_IDENT;
        case 0xB55E6190E8792FD1ull:          return (len == 4u)  ? TK_CASE : TK_IDENT;
        case 0xF2A393910B5B3EBDull:          return (len == 4u)  ? TK_CHAR_KW : TK_IDENT;
        case 0x65C9718E19E3DF34ull:         return (len == 5u)  ? TK_CONST : TK_IDENT;
        case 0xD2BFD5ACCD1966A4ull:      return (len == 8u)  ? TK_CONTINUE : TK_IDENT;
        case 0x08915907B53BB494ull:            return (len == 2u)  ? TK_DO : TK_IDENT;
        case 0xA0880A9CE131DEA8ull:        return (len == 6u)  ? TK_DOUBLE : TK_IDENT;
        case 0xEBADA5168620C5FEull:       return (len == 7u)  ? TK_DEFAULT : TK_IDENT;
        case 0x7F2B6C605332DD30ull:          return (len == 4u)  ? TK_ELSE : TK_IDENT;
        case 0x915EA6605DC15D80ull:          return (len == 4u)  ? TK_ENUM : TK_IDENT;
        case 0x05CC53B62EA063F7ull:        return (len == 6u)  ? TK_EXTERN : TK_IDENT;
        case 0xDCB27818FED9DA90ull:           return (len == 3u)  ? TK_FOR : TK_IDENT;
        case 0xA00A62A942B20165ull:         return (len == 5u)  ? TK_FLOAT_KW : TK_IDENT;
        case 0x9D40D1720EEAE746ull:          return (len == 4u)  ? TK_GOTO : TK_IDENT;
        case 0x08B73007B55C3E26ull:            return (len == 2u)  ? TK_IF : TK_IDENT;
        case 0x2B9FFF192BD4C83Eull:           return (len == 3u)  ? TK_INT_KW : TK_IDENT;
        case 0x0E43C3B14F8FD3D4ull:        return (len == 6u)  ? TK_INLINE : TK_IDENT;
        case 0xCDE8C9AD70D16733ull:          return (len == 4u)  ? TK_LONG : TK_IDENT;
        case 0xC5C7B983377CAD5Full:        return (len == 6u)  ? TK_RETURN : TK_IDENT;
        case 0x134DCF77C0B3EEA0ull:      return (len == 8u)  ? TK_REGISTER : TK_IDENT;
        case 0x10B91A2BC6CB7785ull:      return (len == 8u)  ? TK_RESTRICT : TK_IDENT;
        case 0xF6915548F781CD55ull:         return (len == 5u)  ? TK_SHORT : TK_IDENT;
        case 0x5055C58F7A753B55ull:        return (len == 6u)  ? TK_SIGNED : TK_IDENT;
        case 0x8A4A6236192E319Dull:        return (len == 6u)  ? TK_SIZEOF : TK_IDENT;
        case 0xC534816D6D11E97Bull:        return (len == 6u)  ? TK_STATIC : TK_IDENT;
        case 0xC318A9D898991720ull:        return (len == 6u)  ? TK_STRUCT : TK_IDENT;
        case 0xA5A87AC5B0B379B1ull:        return (len == 6u)  ? TK_SWITCH : TK_IDENT;
        case 0xE51F408EA2730BE4ull:       return (len == 7u)  ? TK_TYPEDEF : TK_IDENT;
        case 0x6904003F4C35B8C0ull:        return (len == 6u)  ? TK_TYPEOF : TK_IDENT;
        case 0x4B2A584E9A909034ull:         return (len == 5u)  ? TK_UNION : TK_IDENT;
        case 0xB7B1A6ED402882E6ull:      return (len == 8u)  ? TK_UNSIGNED : TK_IDENT;
        case 0x3173C900E37AE1DFull:          return (len == 4u)  ? TK_VOID : TK_IDENT;
        case 0x9575F08FB5A48F0Dull:      return (len == 8u)  ? TK_VOLATILE : TK_IDENT;
        case 0xCE87A3885811296Eull:         return (len == 5u)  ? TK_WHILE : TK_IDENT;
        default:                        return TK_IDENT;
    }
}

// Float literal parser using exact IEEE-754 soft_f64 (no `double` in Metal!)
inline void parse_float_token(
    device const char* s, uint32_t len, bool is_hex,
    thread uint64_t& out_val, thread uint16_t& out_flags)
{
    uint16_t fl = 0u;
    uint32_t end = len;
    if (end > 0u && (s[end - 1u] == 'f' || s[end - 1u] == 'F')) { fl |= TF_FLOAT32; end--; }
    else if (end > 0u && (s[end - 1u] == 'l' || s[end - 1u] == 'L')) { fl |= TF_LDOUBLE; end--; }

    soft_f64 dv = f64_zero();
    soft_f64 f16 = f64_from_u64(16ull);
    soft_f64 f10 = f64_from_u64(10ull);
    soft_f64 f1  = f64_from_u64(1ull);

    if (is_hex) {
        uint32_t i = 2u;
        soft_f64 mant = f64_zero();
        while (i < end && is_xdigit_ch((uchar)s[i])) {
            char c = s[i++];
            int d = (c >= '0' && c <= '9') ? (c - '0') :
                    (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            mant = f64_add(f64_mul(mant, f16), f64_from_i64(d));
        }
        if (i < end && s[i] == '.') {
            i++;
            soft_f64 frac = f64_div(f1, f16);
            while (i < end && is_xdigit_ch((uchar)s[i])) {
                char c = s[i++];
                int d = (c >= '0' && c <= '9') ? (c - '0') :
                        (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                mant = f64_add(mant, f64_mul(f64_from_i64(d), frac));
                frac = f64_div(frac, f16);
            }
        }
        int exp2 = 0;
        if (i < end && (s[i] == 'p' || s[i] == 'P')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            while (i < end && is_digit_ch((uchar)s[i])) exp2 = exp2 * 10 + (s[i++] - '0');
            exp2 *= sign;
        }
        dv = f64_ldexp(mant, exp2);
    } else {
        uint32_t i = 0u;
        soft_f64 mant = f64_zero();
        int exp10 = 0;
        int sig_digits = 0;
        while (i < end && is_digit_ch((uchar)s[i])) {
            if (sig_digits < 19) {
                mant = f64_add(f64_mul(mant, f10), f64_from_i64(s[i] - '0'));
                if (!f64_is_zero(mant)) sig_digits++;
            } else {
                exp10++;
            }
            i++;
        }
        if (i < end && s[i] == '.') {
            i++;
            while (i < end && is_digit_ch((uchar)s[i])) {
                if (sig_digits < 19) {
                    mant = f64_add(f64_mul(mant, f10), f64_from_i64(s[i] - '0'));
                    if (!f64_is_zero(mant)) sig_digits++;
                    exp10--;
                }
                i++;
            }
        }
        if (i < end && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            int e = 0;
            while (i < end && is_digit_ch((uchar)s[i])) {
                if (e < 10000) e = e * 10 + (s[i] - '0');
                i++;
            }
            exp10 += sign * e;
        }
        if (exp10 != 0 && !f64_is_zero(mant)) {
            dv = f64_mul_pow10(mant, exp10);
        } else {
            dv = mant;
        }
    }
    out_val = f64_to_bits(dv);
    out_flags = fl;
}

inline void parse_number_token(
    device const char* s, uint32_t len,
    thread uint8_t& out_kind, thread uint64_t& out_val, thread uint16_t& out_flags)
{
    bool is_float = false;
    bool is_hex = (len >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
    for (uint32_t i = 0u; i < len; i++) {
        char c = s[i];
        if (c == '.') { is_float = true; break; }
        if (!is_hex && (c == 'e' || c == 'E')) { is_float = true; break; }
        if (is_hex && (c == 'p' || c == 'P')) { is_float = true; break; }
    }
    if (!is_float) {
        out_kind = TK_INT;
        uint16_t fl = is_hex ? TF_HEX : 0u;
        uint64_t v = 0ull;
        uint32_t i = 0u;
        if (is_hex) {
            i = 2u;
            while (i < len && is_xdigit_ch((uchar)s[i])) {
                char c = s[i++];
                uint64_t d = (c >= '0' && c <= '9') ? (uint64_t)(c - '0') :
                             (c >= 'a' && c <= 'f') ? (uint64_t)(c - 'a' + 10) : (uint64_t)(c - 'A' + 10);
                v = (v << 4) | d;
            }
        } else if (len >= 2u && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
            i = 2u;
            while (i < len && (s[i] == '0' || s[i] == '1')) {
                v = (v << 1) | (uint64_t)(s[i++] - '0');
            }
        } else if (s[0] == '0' && len > 1u) {
            i = 1u;
            while (i < len && s[i] >= '0' && s[i] <= '7') {
                v = (v << 3) | (uint64_t)(s[i++] - '0');
            }
        } else {
            while (i < len && is_digit_ch((uchar)s[i])) {
                v = v * 10ull + (uint64_t)(s[i++] - '0');
            }
        }
        int lcnt = 0;
        while (i < len) {
            char c = s[i++];
            if (c == 'u' || c == 'U') fl |= TF_UNSIGNED;
            else if (c == 'l' || c == 'L') lcnt++;
        }
        if (lcnt >= 2) fl |= TF_LLONG;
        else if (lcnt == 1) fl |= TF_LONG;
        out_val = v;
        out_flags = fl;
    } else {
        out_kind = TK_FLOAT;
        parse_float_token(s, len, is_hex, out_val, out_flags);
    }
}

inline uint32_t find_chunk_safe_start(device const char* src, uint32_t n, uint32_t pos, uint8_t st) {
    if (pos == 0u) return 0u;
    while (pos < n) {
        uchar c = (uchar)src[pos];
        uint8_t next_st = dfa_apply(dfa_char_trans(c), st);
        if (st == S_CODE && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_SLASH && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_LCOM && c == '\n') return pos;
        if (st == S_BSTAR && c == '/') return pos + 1u;
        st = next_st;
        pos++;
    }
    return n;
}

template <bool SMEM_OUT>
inline uint32_t tokenize_range_emit(
    device const char* src, uint32_t n,
    uint32_t p_start, uint32_t p_end,
    uint32_t out_base,
    device uint8_t*  d_kind,
    device uint32_t* d_off,
    device uint32_t* d_len,
    device uint16_t* d_flags,
    uint32_t b_src_base,
    threadgroup uint32_t* s_ol,
    threadgroup uint16_t* s_kf)
{
    uint32_t count = 0u;
    uint32_t i = p_start;
    while (i < p_end) {
        uchar c = (uchar)src[i];
        if (lex_is_space(c)) { i++; continue; }
        if (c == '\0') {
            uint32_t idx = out_base + count;
            if (SMEM_OUT) {
                s_ol[idx] = ((i - b_src_base) << 16) | 1u;
                s_kf[idx] = (uint16_t)TK_EOF;
            } else {
                d_kind[idx]  = TK_EOF;
                d_off[idx]   = i;
                d_len[idx]   = 1u;
                d_flags[idx] = 0u;
            }
            count++;
            i++;
            continue;
        }
        if (c == '/' && i + 1u < n) {
            uchar c1 = (uchar)src[i + 1u];
            if (c1 == '/') {
                i += 2u;
                while (i < n) { uchar cc = (uchar)src[i]; if (cc == '\n' || cc == '\0') break; i++; }
                continue;
            }
            if (c1 == '*') {
                i += 2u;
                while (i + 1u < n) {
                    uchar cc = (uchar)src[i];
                    if (cc == '\0') break;
                    if (cc == '*' && src[i + 1u] == '/') { i += 2u; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            uchar prev = (i > 0u) ? (uchar)src[i - 1u] : (uchar)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1u;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6u <= n &&
                    src[j] == 'p' && src[j+1u] == 'r' && src[j+2u] == 'a' &&
                    src[j+3u] == 'g' && src[j+4u] == 'm' && src[j+5u] == 'a' &&
                    (j + 6u == n || !lex_is_id_c((uchar)src[j + 6u])));
                if (!is_pragma) {
                    while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                    continue;
                }
            }
        }

        uint32_t tstart = i;
        uint8_t kind = TK_EOF;
        uint16_t flags = 0u;

        if (c == 'L' && i + 1u < n) {
            uchar c1 = (uchar)src[i + 1u];
            if (c1 == '"' || c1 == '\'') {
                flags = TF_WIDE;
                i++;
                c = c1;
            }
        }

        if (c == '"') {
            kind = TK_STR;
            i++;
            while (i < n) {
                uchar cc = (uchar)src[i];
                if (cc == '"' || cc == '\n' || cc == '\0') { if (cc == '"') i++; break; }
                if (cc == '\\' && i + 1u < n) i += 2u;
                else i++;
            }
        } else if (c == '\'') {
            kind = TK_CHAR;
            i++;
            while (i < n) {
                uchar cc = (uchar)src[i];
                if (cc == '\'' || cc == '\n' || cc == '\0') { if (cc == '\'') i++; break; }
                if (cc == '\\' && i + 1u < n) i += 2u;
                else i++;
            }
        } else if (lex_is_id_s(c)) {
            kind = TK_IDENT;
            i++;
            while (i < n && lex_is_id_c((uchar)src[i])) i++;
        } else if (lex_is_digit(c) || (c == '.' && i + 1u < n && lex_is_digit((uchar)src[i + 1u]))) {
            kind = TK_INT;
            uchar c1 = (i + 1u < n) ? (uchar)src[i + 1u] : 0u;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                uchar nc = (uchar)src[i];
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) {
                            uchar sc = (uchar)src[i];
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
        } else {
            i++;
            switch (c) {
                case '(': kind = TK_LPAREN; break;
                case ')': kind = TK_RPAREN; break;
                case '[': kind = TK_LBRACK; break;
                case ']': kind = TK_RBRACK; break;
                case '{': kind = TK_LBRACE; break;
                case '}': kind = TK_RBRACE; break;
                case ';': kind = TK_SEMI; break;
                case ',': kind = TK_COMMA; break;
                case '?': kind = TK_QUEST; break;
                case ':': kind = TK_COLON; break;
                case '~': kind = TK_TILDE; break;
                default: {
                    uchar c2 = (i < n) ? (uchar)src[i] : 0u;
                    switch (c) {
                        case '.':
                            if (c2 == '.' && i + 1u < n && src[i + 1u] == '.') { kind = TK_ELLIPSIS; i += 2u; }
                            else kind = TK_DOT;
                            break;
                        case '-':
                            if (c2 == '>') { kind = TK_ARROW; i++; }
                            else if (c2 == '-') { kind = TK_DEC; i++; }
                            else if (c2 == '=') { kind = TK_SUB_ASSIGN; i++; }
                            else kind = TK_MINUS;
                            break;
                        case '+':
                            if (c2 == '+') { kind = TK_INC; i++; }
                            else if (c2 == '=') { kind = TK_ADD_ASSIGN; i++; }
                            else kind = TK_PLUS;
                            break;
                        case '*': kind = (c2 == '=') ? (i++, TK_MUL_ASSIGN) : TK_STAR; break;
                        case '/': kind = (c2 == '=') ? (i++, TK_DIV_ASSIGN) : TK_SLASH; break;
                        case '%': kind = (c2 == '=') ? (i++, TK_MOD_ASSIGN) : TK_PERCENT; break;
                        case '&':
                            if (c2 == '&') { kind = TK_LAND; i++; }
                            else if (c2 == '=') { kind = TK_AND_ASSIGN; i++; }
                            else kind = TK_AMP;
                            break;
                        case '|':
                            if (c2 == '|') { kind = TK_LOR; i++; }
                            else if (c2 == '=') { kind = TK_OR_ASSIGN; i++; }
                            else kind = TK_PIPE;
                            break;
                        case '^': kind = (c2 == '=') ? (i++, TK_XOR_ASSIGN) : TK_CARET; break;
                        case '!': kind = (c2 == '=') ? (i++, TK_NE) : TK_BANG; break;
                        case '=': kind = (c2 == '=') ? (i++, TK_EQ) : TK_ASSIGN; break;
                        case '<':
                            if (c2 == '<') {
                                if (i + 1u < n && src[i + 1u] == '=') { kind = TK_SHL_ASSIGN; i += 2u; }
                                else { kind = TK_SHL; i++; }
                            } else if (c2 == '=') { kind = TK_LE; i++; }
                            else kind = TK_LT;
                            break;
                        case '>':
                            if (c2 == '>') {
                                if (i + 1u < n && src[i + 1u] == '=') { kind = TK_SHR_ASSIGN; i += 2u; }
                                else { kind = TK_SHR; i++; }
                            } else if (c2 == '=') { kind = TK_GE; i++; }
                            else kind = TK_GT;
                            break;
                        case '#': kind = (c2 == '#') ? (i++, TK_HASHHASH) : TK_HASH; break;
                        default: continue;
                    }
                    break;
                }
            }
        }

        uint32_t idx = out_base + count;
        if (SMEM_OUT) {
            s_ol[idx] = ((tstart - b_src_base) << 16) | ((i - tstart) & 0xFFFFu);
            s_kf[idx] = (uint16_t)kind | (uint16_t)(flags << 8);
        } else {
            d_kind[idx]  = kind;
            d_off[idx]   = tstart;
            d_len[idx]   = i - tstart;
            d_flags[idx] = flags;
        }
        count++;
    }
    return count;
}

struct LexFindStartsArgs {
    device const char*     d_src;
    device const uint64_t* d_chunk_prefix;
    device uint32_t*       d_chunk_starts;
    uint32_t               n;
    uint32_t               num_chunks;
};

kernel void k_lex_find_starts(
    constant LexFindStartsArgs& a [[buffer(0)]],
    uint cid [[thread_position_in_grid]])
{
    if (cid >= a.num_chunks) return;
    if (cid == 0u) { a.d_chunk_starts[0] = 0u; return; }
    uint8_t entry_st = dfa_apply(a.d_chunk_prefix[cid], S_CODE);
    a.d_chunk_starts[cid] = find_chunk_safe_start(a.d_src, a.n, cid * LEX_CHUNK, entry_st);
}

struct LexCountArgs {
    device const char*     d_src;
    device const uint32_t* d_chunk_starts;
    device uint32_t*       d_chunk_counts;
    uint32_t               n;
    uint32_t               num_chunks;
};

kernel void k_lex_count_chunks(
    constant LexCountArgs& a [[buffer(0)]],
    uint cid [[thread_position_in_grid]])
{
    if (cid >= a.num_chunks) return;
    uint32_t s = a.d_chunk_starts[cid];
    uint32_t e = (cid + 1u < a.num_chunks) ? a.d_chunk_starts[cid + 1u] : a.n;
    if (s >= e) { a.d_chunk_counts[cid] = 0u; return; }

    uint32_t count = 0u;
    uint32_t i = s;
    device const char* src = a.d_src;
    uint32_t n = a.n;
    while (i < e) {
        uchar c = (uchar)src[i];
        if (lex_is_space(c)) { i++; continue; }
        if (lex_is_id_s(c)) {
            if (c == 'L' && i + 1u < n) {
                uchar c1 = (uchar)src[i + 1u];
                if (c1 == '"' || c1 == '\'') {
                    i += 2u;
                    while (i < n) {
                        uchar cc = (uchar)src[i];
                        if (cc == c1 || cc == '\n' || cc == '\0') { if (cc == c1) i++; break; }
                        i += (cc == '\\' && i + 1u < n) ? 2u : 1u;
                    }
                    count++; continue;
                }
            }
            i++;
            while (i < n && lex_is_id_c((uchar)src[i])) i++;
            count++; continue;
        }
        if (c == '(' || c == ')' || c == ',' || c == ';' || c == '{' || c == '}' ||
            c == '[' || c == ']' || c == ':' || c == '?' || c == '~' || c == '\0') {
            i++; count++; continue;
        }
        if (lex_is_digit(c) || (c == '.' && i + 1u < n && lex_is_digit((uchar)src[i + 1u]))) {
            uchar c1 = (i + 1u < n) ? (uchar)src[i + 1u] : 0u;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                uchar nc = (uchar)src[i];
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) { uchar sc = (uchar)src[i]; if (sc == '+' || sc == '-') i++; }
                        continue;
                    }
                    i++;
                } else break;
            }
            count++; continue;
        }
        if (c == '"' || c == '\'') {
            i++;
            while (i < n) {
                uchar cc = (uchar)src[i];
                if (cc == c || cc == '\n' || cc == '\0') { if (cc == c) i++; break; }
                i += (cc == '\\' && i + 1u < n) ? 2u : 1u;
            }
            count++; continue;
        }
        if (c == '/' && i + 1u < n) {
            uchar c1 = (uchar)src[i + 1u];
            if (c1 == '/') {
                i += 2u;
                while (i < n) { uchar cc = (uchar)src[i]; if (cc == '\n' || cc == '\0') break; i++; }
                continue;
            }
            if (c1 == '*') {
                i += 2u;
                while (i + 1u < n) {
                    uchar cc = (uchar)src[i];
                    if (cc == '\0') break;
                    if (cc == '*' && src[i + 1u] == '/') { i += 2u; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            uchar prev = (i > 0u) ? (uchar)src[i - 1u] : (uchar)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1u;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6u <= n &&
                    src[j] == 'p' && src[j+1u] == 'r' && src[j+2u] == 'a' &&
                    src[j+3u] == 'g' && src[j+4u] == 'm' && src[j+5u] == 'a' &&
                    (j + 6u == n || !lex_is_id_c((uchar)src[j + 6u])));
                if (!is_pragma) {
                    while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                    continue;
                }
            }
        }
        i++;
        uchar c2 = (i < n) ? (uchar)src[i] : 0u;
        if (c == '.') { if (c2 == '.' && i + 1u < n && src[i + 1u] == '.') i += 2u; count++; }
        else if (c == '-') { if (c2 == '>' || c2 == '-' || c2 == '=') i++; count++; }
        else if (c == '+') { if (c2 == '+' || c2 == '=') i++; count++; }
        else if (c == '*' || c == '/' || c == '%' || c == '^' || c == '!' || c == '=') { if (c2 == '=') i++; count++; }
        else if (c == '&' || c == '|') { if (c2 == c || c2 == '=') i++; count++; }
        else if (c == '<' || c == '>') {
            if (c2 == c) { i += (i + 1u < n && src[i + 1u] == '=') ? 2u : 1u; }
            else if (c2 == '=') i++;
            count++;
        } else if (c == '#') { if (c2 == '#') i++; count++; }
    }
    a.d_chunk_counts[cid] = count;
}

struct LexEmitArgs {
    device const char*     d_src;
    device const uint32_t* d_chunk_starts;
    device const uint32_t* d_chunk_offsets;
    device uint8_t*        d_kind;
    device uint32_t*       d_off;
    device uint32_t*       d_len;
    device uint16_t*       d_flags;
    uint32_t               n;
    uint32_t               num_chunks;
};

kernel void k_lex_emit_chunks(
    constant LexEmitArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint32_t s_ol[LEX_SMEM_TOKS];
    threadgroup uint16_t s_kf[LEX_SMEM_TOKS];

    uint32_t cid0    = bid * LEX_BLOCK;
    uint32_t cid_end = cid0 + LEX_BLOCK;
    if (cid_end > a.num_chunks) cid_end = a.num_chunks;
    if (cid0 >= a.num_chunks) return;

    uint32_t b_base_src = a.d_chunk_starts[cid0];
    uint32_t b_end_src  = (cid_end < a.num_chunks) ? a.d_chunk_starts[cid_end] : a.n;
    uint32_t b_base_tok = a.d_chunk_offsets[cid0];
    uint32_t b_toks     = a.d_chunk_offsets[cid_end] - b_base_tok;
    if (b_toks == 0u) return;

    uint32_t cid = cid0 + tid;
    bool use_smem_out = (b_toks <= LEX_SMEM_TOKS && b_end_src >= b_base_src && (b_end_src - b_base_src) < 65000u);

    if (use_smem_out) {
        if (cid < cid_end) {
            uint32_t s = a.d_chunk_starts[cid];
            uint32_t e = (cid + 1u < a.num_chunks) ? a.d_chunk_starts[cid + 1u] : a.n;
            if (s < e) {
                uint32_t lbase = a.d_chunk_offsets[cid] - b_base_tok;
                tokenize_range_emit<true>(
                    a.d_src, a.n, s, e, lbase,
                    a.d_kind, a.d_off, a.d_len, a.d_flags,
                    b_base_src, s_ol, s_kf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t t = tid; t < b_toks; t += LEX_BLOCK) {
            uint32_t gidx = b_base_tok + t;
            uint32_t ol   = s_ol[t];
            uint16_t kf   = s_kf[t];
            a.d_kind[gidx]  = (uint8_t)(kf & 0xFFu);
            a.d_flags[gidx] = (kf >> 8);
            a.d_off[gidx]   = b_base_src + (ol >> 16);
            a.d_len[gidx]   = ol & 0xFFFFu;
        }
    } else {
        if (cid < cid_end) {
            uint32_t s = a.d_chunk_starts[cid];
            uint32_t e = (cid + 1u < a.num_chunks) ? a.d_chunk_starts[cid + 1u] : a.n;
            if (s < e) {
                tokenize_range_emit<false>(
                    a.d_src, a.n, s, e, a.d_chunk_offsets[cid],
                    a.d_kind, a.d_off, a.d_len, a.d_flags,
                    0u, s_ol, s_kf);
            }
        }
    }
}

struct LexClassifyArgs {
    device const char*     d_src;
    device uint8_t*        d_kind;
    device const uint32_t* d_off;
    device const uint32_t* d_len;
    device uint64_t*       d_val;
    device uint16_t*       d_flags;
    uint32_t               total_tokens;
    uint32_t               _pad;
};

kernel void k_lex_classify_tokens(
    constant LexClassifyArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= a.total_tokens) return;
    uint8_t k = a.d_kind[tid];
    if (k != TK_IDENT && k != TK_INT && k != TK_CHAR) return;

    uint32_t off = a.d_off[tid];
    uint32_t len = a.d_len[tid];
    device const char* s = a.d_src + off;

    if (k == TK_IDENT) {
        uchar c0 = (uchar)s[0];
        uint64_t h = 14695981039346656037ull;
        h ^= c0; h *= 1099511628211ull;
        for (uint32_t q = 1u; q < len; q++) {
            h ^= (uchar)s[q]; h *= 1099511628211ull;
        }
        if (h == 0ull) h = 1ull;
        TokKind kw = classify_keyword_hash_fast(c0, h, len);
        if (kw != TK_IDENT) {
            a.d_kind[tid] = (uint8_t)kw;
        } else {
            a.d_val[tid] = h;
        }
    } else if (k == TK_INT) {
        if (len == 1u) {
            a.d_val[tid] = (uint64_t)((uchar)s[0] - (uchar)'0');
            return;
        }
        uint8_t nk = TK_INT;
        uint64_t nv = 0ull;
        uint16_t nf = 0u;
        parse_number_token(s, len, nk, nv, nf);
        if (nk != TK_INT) a.d_kind[tid] = nk;
        a.d_val[tid] = nv;
        if (nf != 0u) a.d_flags[tid] = nf;
    } else {
        uint32_t i = (a.d_flags[tid] & TF_WIDE) ? 2u : 1u;
        uint32_t end = (len > 0u) ? (len - 1u) : 0u;
        uint64_t ch = 0ull;
        while (i < end) {
            int cv;
            if (s[i] == '\\') { i++; cv = decode_escape_char(s, i, end); }
            else { cv = (uchar)s[i++]; }
            ch = (ch << 8) | (uint64_t)(cv & 0xFF);
        }
        a.d_val[tid] = ch;
    }
}
