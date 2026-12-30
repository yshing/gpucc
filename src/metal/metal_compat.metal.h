#pragma once
#define GPUCC_NOINLINE __attribute__((noinline))
#include <metal_stdlib>
using namespace metal;

#ifndef UINT32_MAX
#define UINT32_MAX 0xFFFFFFFFu
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 0xFFFFFFFFFFFFFFFFull
#endif
#ifndef INT32_MAX
#define INT32_MAX 0x7FFFFFFF
#endif
#ifndef INT32_MIN
#define INT32_MIN (-2147483647 - 1)
#endif
#ifndef INT64_MAX
#define INT64_MAX 0x7FFFFFFFFFFFFFFFll
#endif
#ifndef INT64_MIN
#define INT64_MIN (-9223372036854775807ll - 1ll)
#endif

// ============================================================
// Address-space-agnostic string & memory helpers
// ============================================================
template <typename P>
inline uint64_t fnv1a_hash(P s, uint32_t len) {
    uint64_t h = 14695981039346656037ull;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

template <typename P1, typename P2>
inline bool dev_streq(P1 a, uint32_t alen, P2 b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

template <typename P1, typename P2>
inline bool dev_streq_cstr(P1 a, uint32_t alen, P2 cstr) {
    uint32_t i = 0;
    for (; i < alen; i++) {
        if (cstr[i] == '\0' || a[i] != cstr[i]) return false;
    }
    return cstr[i] == '\0';
}

template <typename P>
inline uint32_t dev_strlen(P s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return n;
}

template <typename DstP, typename SrcP>
inline void dev_memcpy_bytes(DstP dst, SrcP src, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}

template <typename DstP>
inline void dev_memset_bytes(DstP dst, uint8_t v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        dst[i] = v;
    }
}

template <typename P1, typename P2>
inline int dev_memcmp_bytes(P1 a, P2 b, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        uint8_t ca = (uint8_t)a[i];
        uint8_t cb = (uint8_t)b[i];
        if (ca != cb) return (int)ca - (int)cb;
    }
    return 0;
}

// ============================================================
// Character classification helpers
// ============================================================
inline bool is_ident_start_ch(uchar c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
inline bool is_ident_cont_ch(uchar c) {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}
inline bool is_digit_ch(uchar c) {
    return (c >= '0' && c <= '9');
}
inline bool is_xdigit_ch(uchar c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool is_space_ch(uchar c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

template <typename P>
inline int decode_escape_char(P s, thread uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'x': {
            int val = 0;
            while (i < end && is_xdigit_ch((uchar)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (uchar)c;
    }
}

// ============================================================
// CUDA-compatible bit / load / barrier / SIMDgroup helpers
// ============================================================
inline int __popc(uint32_t x) { return (int)popcount(x); }
inline int __popcll(uint64_t x) { return (int)popcount(x); }
inline int __clz(uint32_t x) { return (int)clz(x); }
inline int __clzll(uint64_t x) { return (int)clz(x); }
// Exact CUDA __ffs semantics: 1-indexed position of least significant set bit, 0 if x == 0
inline int __ffs(uint32_t x) { return x ? ((int)ctz(x) + 1) : 0; }
inline int __ffsll(uint64_t x) { return x ? ((int)ctz(x) + 1) : 0; }

template <typename T>
inline T __ldg(device const T* p) { return *p; }
template <typename T>
inline T __ldg(constant const T* p) { return *p; }

inline void __syncthreads() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void __syncthreads_dev() {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

inline void __threadfence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

inline void __threadfence_block() {
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
}

inline uint32_t ld_acquire_u32(device const uint32_t* p) {
    uint32_t v = atomic_load_explicit((device const atomic_uint*)p, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return v;
}

inline void st_release_u32(device uint32_t* p, uint32_t v) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}

// SIMDgroup (warp = 32) intrinsics
inline uint32_t warp_ballot(bool pred) {
    simd_vote v = simd_ballot(pred);
    return uint32_t(simd_vote::vote_t(v));
}

inline bool warp_any(bool pred) { return simd_any(pred); }
inline bool warp_all(bool pred) { return simd_all(pred); }

inline uint32_t warp_shfl(uint32_t v, uint32_t src_lane) { return simd_shuffle(v, ushort(src_lane)); }
inline int32_t  warp_shfl(int32_t v,  uint32_t src_lane) { return simd_shuffle(v, ushort(src_lane)); }
inline uint64_t warp_shfl(uint64_t v, uint32_t src_lane) {
    uint32_t lo = simd_shuffle(uint32_t(v), ushort(src_lane));
    uint32_t hi = simd_shuffle(uint32_t(v >> 32), ushort(src_lane));
    return (uint64_t(hi) << 32) | uint64_t(lo);
}
inline int64_t  warp_shfl(int64_t v,  uint32_t src_lane) {
    uint64_t u = uint64_t(v);
    uint32_t lo = simd_shuffle(uint32_t(u), ushort(src_lane));
    uint32_t hi = simd_shuffle(uint32_t(u >> 32), ushort(src_lane));
    return int64_t((uint64_t(hi) << 32) | uint64_t(lo));
}

// Compatibility aliases matching CUDA names (ignoring active mask on Apple SIMDgroups)
inline uint32_t __ballot_sync(uint32_t /*mask*/, bool pred) { return warp_ballot(pred); }
inline bool __any_sync(uint32_t /*mask*/, bool pred) { return warp_any(pred); }
inline bool __all_sync(uint32_t /*mask*/, bool pred) { return warp_all(pred); }
inline uint32_t __shfl_sync(uint32_t /*mask*/, uint32_t v, int src_lane) { return warp_shfl(v, uint32_t(src_lane)); }
inline int32_t  __shfl_sync(uint32_t /*mask*/, int32_t v,  int src_lane) { return warp_shfl(v, uint32_t(src_lane)); }
inline uint64_t __shfl_sync(uint32_t /*mask*/, uint64_t v, int src_lane) { return warp_shfl(v, uint32_t(src_lane)); }
inline int64_t  __shfl_sync(uint32_t /*mask*/, int64_t v,  int src_lane) { return warp_shfl(v, uint32_t(src_lane)); }
inline uint32_t __shfl_xor_sync(uint32_t /*mask*/, uint32_t v, int lane_mask) { return simd_shuffle_xor(v, ushort(lane_mask)); }
inline int32_t  __shfl_xor_sync(uint32_t /*mask*/, int32_t v,  int lane_mask) { return simd_shuffle_xor(v, ushort(lane_mask)); }
inline uint32_t __shfl_up_sync(uint32_t /*mask*/, uint32_t v, unsigned int delta) { return simd_shuffle_up(v, ushort(delta)); }
inline int32_t  __shfl_up_sync(uint32_t /*mask*/, int32_t v,  unsigned int delta) { return simd_shuffle_up(v, ushort(delta)); }
inline void __syncwarp() { simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); }

// ============================================================
// 32-bit Atomic helpers (device and threadgroup)
// ============================================================
inline uint32_t atomicAdd(device uint32_t* p, uint32_t v) {
    return atomic_fetch_add_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline int32_t atomicAdd(device int32_t* p, int32_t v) {
    return atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline uint32_t atomicAdd(threadgroup uint32_t* p, uint32_t v) {
    return atomic_fetch_add_explicit((threadgroup atomic_uint*)p, v, memory_order_relaxed);
}
inline int32_t atomicAdd(threadgroup int32_t* p, int32_t v) {
    return atomic_fetch_add_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}

inline uint32_t atomicSub(device uint32_t* p, uint32_t v) {
    return atomic_fetch_sub_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicOr(device uint32_t* p, uint32_t v) {
    return atomic_fetch_or_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicOr(threadgroup uint32_t* p, uint32_t v) {
    return atomic_fetch_or_explicit((threadgroup atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicAnd(device uint32_t* p, uint32_t v) {
    return atomic_fetch_and_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicExch(device uint32_t* p, uint32_t v) {
    return atomic_exchange_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline int32_t atomicExch(device int32_t* p, int32_t v) {
    return atomic_exchange_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline uint32_t atomicMax(device uint32_t* p, uint32_t v) {
    return atomic_fetch_max_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicMax(threadgroup uint32_t* p, uint32_t v) {
    return atomic_fetch_max_explicit((threadgroup atomic_uint*)p, v, memory_order_relaxed);
}
inline int32_t atomicMax(threadgroup int32_t* p, int32_t v) {
    return atomic_fetch_max_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed);
}
inline int32_t atomicMax(device int32_t* p, int32_t v) {
    return atomic_fetch_max_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
inline uint32_t atomicMin(device uint32_t* p, uint32_t v) {
    return atomic_fetch_min_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
inline uint32_t atomicCAS(device uint32_t* p, uint32_t compare, uint32_t val) {
    uint32_t expected = compare;
    atomic_compare_exchange_weak_explicit(
        (device atomic_uint*)p, &expected, val, memory_order_relaxed, memory_order_relaxed);
    return expected;
}
inline int32_t atomicCAS(device int32_t* p, int32_t compare, int32_t val) {
    int32_t expected = compare;
    atomic_compare_exchange_weak_explicit(
        (device atomic_int*)p, &expected, val, memory_order_relaxed, memory_order_relaxed);
    return expected;
}
inline uint32_t atomicCAS(threadgroup uint32_t* p, uint32_t compare, uint32_t val) {
    uint32_t expected = compare;
    while (!atomic_compare_exchange_weak_explicit(
               (threadgroup atomic_uint*)p, &expected, val, memory_order_relaxed, memory_order_relaxed)
           && expected == compare) {}
    return expected;
}
inline int32_t atomicCAS(threadgroup int32_t* p, int32_t compare, int32_t val) {
    int32_t expected = compare;
    while (!atomic_compare_exchange_weak_explicit(
               (threadgroup atomic_int*)p, &expected, val, memory_order_relaxed, memory_order_relaxed)
           && expected == compare) {}
    return expected;
}
inline uint32_t atomicCAS_strong(device uint32_t* p, uint32_t compare, uint32_t val) {
    uint32_t expected = compare;
    while (!atomic_compare_exchange_weak_explicit(
               (device atomic_uint*)p, &expected, val, memory_order_relaxed, memory_order_relaxed)
           && expected == compare) {}
    return expected;
}

// ============================================================
// Exact IEEE-754 Binary64 Software Floating Point (soft_f64)
// Required because Metal Shading Language does not support `double`.
// ============================================================
struct soft_f64 {
    uint64_t bits;
};

inline soft_f64 f64_from_bits(uint64_t b) { return soft_f64{b}; }
inline uint64_t f64_to_bits(soft_f64 x) { return x.bits; }
inline soft_f64 f64_zero(uint64_t sign = 0) { return soft_f64{sign << 63}; }
inline soft_f64 f64_inf(uint64_t sign = 0) { return soft_f64{(sign << 63) | 0x7FF0000000000000ull}; }
inline soft_f64 f64_qnan() { return soft_f64{0x7FF8000000000000ull}; }
inline soft_f64 f64_neg(soft_f64 x) { return soft_f64{x.bits ^ 0x8000000000000000ull}; }
inline soft_f64 f64_abs(soft_f64 x) { return soft_f64{x.bits & 0x7FFFFFFFFFFFFFFFull}; }

inline bool f64_is_nan(soft_f64 x) {
    uint64_t e = (x.bits >> 52) & 0x7FFull;
    uint64_t m = x.bits & 0xFFFFFFFFFFFFFull;
    return (e == 0x7FFull) && (m != 0);
}
inline bool f64_is_inf(soft_f64 x) {
    return (x.bits & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull;
}
inline bool f64_is_zero(soft_f64 x) {
    return (x.bits & 0x7FFFFFFFFFFFFFFFull) == 0;
}

// 64x64 -> 128 unsigned multiplication
inline void mul64x64(uint64_t a, uint64_t b, thread uint64_t& hi, thread uint64_t& lo) {
    uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFull, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    lo = (p00 & 0xFFFFFFFFull) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Shift right with sticky bit preservation into LSB
inline uint64_t shift_right_jam(uint64_t a, int dist) {
    if (dist <= 0) return a;
    if (dist < 64) {
        return (a >> dist) | ((a << (64 - dist)) != 0 ? 1ull : 0ull);
    }
    return (a != 0) ? 1ull : 0ull;
}

// Normalize & pack IEEE-754 binary64 with round-to-nearest-even.
// `sig` has the implicit leading 1 at bit 62 (shifted left 10 from bit 52) or smaller;
// `exp` is the biased exponent corresponding to leading 1 at bit 62.
inline soft_f64 f64_round_pack(uint64_t sign, int exp, uint64_t sig) {
    if (sig == 0) return f64_zero(sign);
    // Normalize so MSB is at bit 62
    int lz = (int)clz(sig);
    if (lz < 1) {
        // bit 63 set -> shift right 1 with sticky
        sig = (sig >> 1) | (sig & 1ull);
        exp += 1;
    } else if (lz > 1) {
        int sh = lz - 1;
        sig <<= sh;
        exp -= sh;
    }
    // Overflow to infinity
    if (exp >= 0x7FF) return f64_inf(sign);
    // Subnormal or underflow
    if (exp <= 0) {
        int sh = 1 - exp;
        sig = shift_right_jam(sig, sh);
        exp = 0;
    }
    // Round bits are bits [9:0] (10 bits); bit 9 is halfway (0x200)
    uint64_t round_bits = sig & 0x3FFull;
    uint64_t mant = sig >> 10;
    if (round_bits > 0x200ull || (round_bits == 0x200ull && (mant & 1ull))) {
        mant += 1ull;
        if (exp == 0 && mant == (1ull << 52)) {
            exp = 1; // promoted from max subnormal to min normal
        } else if (mant == (1ull << 53)) {
            mant >>= 1;
            exp += 1;
            if (exp >= 0x7FF) return f64_inf(sign);
        }
    }
    if (mant == 0) return f64_zero(sign);
    if (exp == 0) {
        return f64_from_bits((sign << 63) | mant);
    }
    return f64_from_bits((sign << 63) | (uint64_t(exp) << 52) | (mant & 0xFFFFFFFFFFFFFull));
}

inline soft_f64 f64_from_u64(uint64_t v) {
    if (v == 0) return f64_zero(0);
    int lz = (int)clz(v);
    int exp = 1023 + (63 - lz);
    // Place MSB at bit 62 with rounding if bits lost
    uint64_t sig;
    if (lz >= 1) {
        sig = v << (lz - 1);
    } else {
        sig = (v >> 1) | (v & 1ull);
    }
    return f64_round_pack(0, exp, sig);
}

GPUCC_NOINLINE soft_f64 f64_from_i64(int64_t v) {
    if (v == 0) return f64_zero(0);
    uint64_t sign = (v < 0) ? 1ull : 0ull;
    uint64_t mag = (v < 0) ? (uint64_t(0) - uint64_t(v)) : uint64_t(v);
    soft_f64 r = f64_from_u64(mag);
    return f64_from_bits(r.bits | (sign << 63));
}

inline int64_t f64_to_i64(soft_f64 x) {
    uint64_t sign = x.bits >> 63;
    int exp = (int)((x.bits >> 52) & 0x7FFull);
    uint64_t frac = x.bits & 0xFFFFFFFFFFFFFull;
    if (exp == 0) return 0;
    if (exp == 0x7FF) return sign ? INT64_MIN : INT64_MAX;
    int uexp = exp - 1023;
    if (uexp < 0) return 0;
    if (uexp >= 63) return sign ? INT64_MIN : INT64_MAX;
    uint64_t sig = (1ull << 52) | frac;
    uint64_t val = (uexp >= 52) ? (sig << (uexp - 52)) : (sig >> (52 - uexp));
    return sign ? -int64_t(val) : int64_t(val);
}

inline uint64_t f64_to_u64(soft_f64 x) {
    uint64_t sign = x.bits >> 63;
    int exp = (int)((x.bits >> 52) & 0x7FFull);
    uint64_t frac = x.bits & 0xFFFFFFFFFFFFFull;
    if (sign || exp == 0) return 0;
    if (exp == 0x7FF) return UINT64_MAX;
    int uexp = exp - 1023;
    if (uexp < 0) return 0;
    if (uexp >= 64) return UINT64_MAX;
    uint64_t sig = (1ull << 52) | frac;
    return (uexp >= 52) ? (sig << (uexp - 52)) : (sig >> (52 - uexp));
}

inline soft_f64 f64_from_f32(float f) {
    uint32_t b = as_type<uint32_t>(f);
    uint64_t sign = (uint64_t)(b >> 31);
    int exp = (int)((b >> 23) & 0xFFu);
    uint64_t frac = (uint64_t)(b & 0x7FFFFFu);
    if (exp == 0xFF) {
        if (frac == 0) return f64_inf(sign);
        return f64_from_bits((sign << 63) | 0x7FF8000000000000ull | (frac << 29));
    }
    if (exp == 0) {
        if (frac == 0) return f64_zero(sign);
        // Subnormal float32 becomes normal float64!
        int lz = (int)clz(frac);
        int shift = lz - 11; // place leading 1 at bit 52
        int dexp = 1023 - 126 - (lz - 40);
        return f64_from_bits((sign << 63) | (uint64_t(dexp) << 52) | ((frac << shift) & 0xFFFFFFFFFFFFFull));
    }
    int dexp = exp - 127 + 1023;
    return f64_from_bits((sign << 63) | (uint64_t(dexp) << 52) | (frac << 29));
}

GPUCC_NOINLINE float f64_to_f32(soft_f64 x) {
    uint32_t sign = (uint32_t)(x.bits >> 63);
    int exp = (int)((x.bits >> 52) & 0x7FFull);
    uint64_t frac = x.bits & 0xFFFFFFFFFFFFFull;
    if (exp == 0x7FF) {
        uint32_t fb = (sign << 31) | 0x7F800000u | (frac ? 0x00400000u : 0u);
        return as_type<float>(fb);
    }
    if (exp == 0) return as_type<float>(sign << 31);
    int fexp = exp - 1023 + 127;
    if (fexp >= 0xFF) return as_type<float>((sign << 31) | 0x7F800000u);
    uint64_t sig = (1ull << 52) | frac;
    if (fexp <= 0) {
        int sh = 29 + (1 - fexp);
        if (sh >= 64) return as_type<float>(sign << 31);
        uint64_t shifted = shift_right_jam(sig, sh - 1);
        uint32_t rb = (uint32_t)(shifted & 1ull);
        uint32_t mant = (uint32_t)(shifted >> 1);
        if (rb && (mant & 1u)) mant++;
        return as_type<float>((sign << 31) | mant);
    }
    // Round bit is bit 28; sticky is bits [27:0]
    uint64_t round_bits = sig & 0x1FFFFFFFull;
    uint32_t mant = (uint32_t)(sig >> 29);
    if (round_bits > 0x10000000ull || (round_bits == 0x10000000ull && (mant & 1u))) {
        mant++;
        if (mant == (1u << 24)) {
            mant >>= 1;
            fexp++;
            if (fexp >= 0xFF) return as_type<float>((sign << 31) | 0x7F800000u);
        }
    }
    return as_type<float>((sign << 31) | (uint32_t(fexp) << 23) | (mant & 0x7FFFFFu));
}

inline soft_f64 f64_add_mag(uint64_t sign, soft_f64 a, soft_f64 b) {
    int ea = (int)((a.bits >> 52) & 0x7FFull);
    int eb = (int)((b.bits >> 52) & 0x7FFull);
    uint64_t fa = a.bits & 0xFFFFFFFFFFFFFull;
    uint64_t fb = b.bits & 0xFFFFFFFFFFFFFull;
    if (ea == 0x7FF) return f64_is_nan(a) ? f64_qnan() : f64_inf(sign);
    if (eb == 0x7FF) return f64_is_nan(b) ? f64_qnan() : f64_inf(sign);
    uint64_t sa = (ea ? ((1ull << 52) | fa) : fa) << 10;
    uint64_t sb = (eb ? ((1ull << 52) | fb) : fb) << 10;
    if (ea == 0) ea = 1;
    if (eb == 0) eb = 1;
    if (ea < eb) {
        int te = ea; ea = eb; eb = te;
        uint64_t ts = sa; sa = sb; sb = ts;
    }
    int diff = ea - eb;
    sb = shift_right_jam(sb, diff);
    uint64_t sum = sa + sb;
    return f64_round_pack(sign, ea, sum);
}

inline soft_f64 f64_sub_mag(uint64_t sign, soft_f64 a, soft_f64 b) {
    int ea = (int)((a.bits >> 52) & 0x7FFull);
    int eb = (int)((b.bits >> 52) & 0x7FFull);
    uint64_t fa = a.bits & 0xFFFFFFFFFFFFFull;
    uint64_t fb = b.bits & 0xFFFFFFFFFFFFFull;
    if (ea == 0x7FF || eb == 0x7FF) {
        if (f64_is_nan(a) || f64_is_nan(b)) return f64_qnan();
        if (ea == 0x7FF && eb == 0x7FF) return f64_qnan();
        return ea == 0x7FF ? f64_inf(sign) : f64_inf(sign ^ 1ull);
    }
    uint64_t mag_a = a.bits & 0x7FFFFFFFFFFFFFFFull;
    uint64_t mag_b = b.bits & 0x7FFFFFFFFFFFFFFFull;
    if (mag_a == mag_b) return f64_zero(0);
    if (mag_a < mag_b) {
        sign ^= 1ull;
        int te = ea; ea = eb; eb = te;
        uint64_t tf = fa; fa = fb; fb = tf;
    }
    uint64_t sa = (ea ? ((1ull << 52) | fa) : fa) << 10;
    uint64_t sb = (eb ? ((1ull << 52) | fb) : fb) << 10;
    if (ea == 0) ea = 1;
    if (eb == 0) eb = 1;
    int diff = ea - eb;
    sb = shift_right_jam(sb, diff);
    uint64_t d = sa - sb;
    return f64_round_pack(sign, ea, d);
}

GPUCC_NOINLINE soft_f64 f64_add(soft_f64 a, soft_f64 b) {
    uint64_t sa = a.bits >> 63;
    uint64_t sb = b.bits >> 63;
    if (sa == sb) {
        if (f64_is_zero(a) && f64_is_zero(b)) return f64_zero(sa);
        return f64_add_mag(sa, a, b);
    }
    if (f64_is_zero(a) && f64_is_zero(b)) return f64_zero(0);
    return f64_sub_mag(sa, a, b);
}

inline soft_f64 f64_sub(soft_f64 a, soft_f64 b) {
    return f64_add(a, f64_neg(b));
}

GPUCC_NOINLINE soft_f64 f64_mul(soft_f64 a, soft_f64 b) {
    uint64_t sign = (a.bits ^ b.bits) >> 63;
    int ea = (int)((a.bits >> 52) & 0x7FFull);
    int eb = (int)((b.bits >> 52) & 0x7FFull);
    uint64_t fa = a.bits & 0xFFFFFFFFFFFFFull;
    uint64_t fb = b.bits & 0xFFFFFFFFFFFFFull;
    if (ea == 0x7FF || eb == 0x7FF) {
        if (f64_is_nan(a) || f64_is_nan(b)) return f64_qnan();
        if (f64_is_zero(a) || f64_is_zero(b)) return f64_qnan();
        return f64_inf(sign);
    }
    if (f64_is_zero(a) || f64_is_zero(b)) return f64_zero(sign);
    uint64_t sa = ea ? ((1ull << 52) | fa) : fa;
    uint64_t sb = eb ? ((1ull << 52) | fb) : fb;
    if (ea == 0) { int lz = (int)clz(sa) - 11; sa <<= lz; ea = 1 - lz; }
    if (eb == 0) { int lz = (int)clz(sb) - 11; sb <<= lz; eb = 1 - lz; }
    // Align sa, sb so MSB is at bit 52 -> product MSB is at bit 104 or 105
    // Shift sa left 10 -> product MSB at bit 114 or 115 -> take top 64 bits (>> 52)
    uint64_t hi, lo;
    mul64x64(sa << 10, sb, hi, lo);
    // Product is 128-bit with leading bit at 114 or 115; shift right by 52
    uint64_t sig = (hi << 12) | (lo >> 52) | ((lo & 0xFFFFFFFFFFFFFull) != 0 ? 1ull : 0ull);
    int exp = ea + eb - 1023;
    return f64_round_pack(sign, exp, sig);
}

GPUCC_NOINLINE soft_f64 f64_div(soft_f64 a, soft_f64 b) {
    uint64_t sign = (a.bits ^ b.bits) >> 63;
    int ea = (int)((a.bits >> 52) & 0x7FFull);
    int eb = (int)((b.bits >> 52) & 0x7FFull);
    uint64_t fa = a.bits & 0xFFFFFFFFFFFFFull;
    uint64_t fb = b.bits & 0xFFFFFFFFFFFFFull;
    if (ea == 0x7FF) {
        if (f64_is_nan(a) || f64_is_nan(b) || eb == 0x7FF) return f64_qnan();
        return f64_inf(sign);
    }
    if (eb == 0x7FF) {
        if (f64_is_nan(b)) return f64_qnan();
        return f64_zero(sign);
    }
    if (f64_is_zero(b)) return f64_is_zero(a) ? f64_qnan() : f64_inf(sign);
    if (f64_is_zero(a)) return f64_zero(sign);
    uint64_t sa = ea ? ((1ull << 52) | fa) : fa;
    uint64_t sb = eb ? ((1ull << 52) | fb) : fb;
    if (ea == 0) { int lz = (int)clz(sa) - 11; sa <<= lz; ea = 1 - lz; }
    if (eb == 0) { int lz = (int)clz(sb) - 11; sb <<= lz; eb = 1 - lz; }
    int exp = ea - eb + 1023;
    // Shift dividend left if needed so sa >= sb
    if (sa < sb) { sa <<= 1; exp--; }
    // Compute 63 quotient bits using shift-subtract (exact, zero precision loss!)
    uint64_t q = 0;
    uint64_t rem = sa;
    for (int i = 0; i < 63; i++) {
        q <<= 1;
        if (rem >= sb) {
            rem -= sb;
            q |= 1ull;
        }
        rem <<= 1;
    }
    if (rem != 0) q |= 1ull; // sticky bit
    return f64_round_pack(sign, exp, q);
}

inline soft_f64 f64_ldexp(soft_f64 x, int exp2) {
    if (f64_is_zero(x) || f64_is_nan(x) || f64_is_inf(x)) return x;
    uint64_t sign = x.bits >> 63;
    int e = (int)((x.bits >> 52) & 0x7FFull);
    uint64_t f = x.bits & 0xFFFFFFFFFFFFFull;
    uint64_t sig;
    if (e == 0) {
        int lz = (int)clz(f) - 11;
        sig = (f << lz) << 10;
        e = 1 - lz;
    } else {
        sig = ((1ull << 52) | f) << 10;
    }
    int new_exp = e + exp2;
    if (new_exp >= 0x7FF) return f64_inf(sign);
    if (new_exp < -60) return f64_zero(sign);
    return f64_round_pack(sign, new_exp, sig);
}

// IEEE-754 binary64 powers of 10: 10^(2^k) for k=0..8
constant const uint64_t F64_POW10_POS[9] = {
    0x4024000000000000ull, // 1e1
    0x4059000000000000ull, // 1e2
    0x40C3880000000000ull, // 1e4
    0x4197D78400000000ull, // 1e8
    0x4341C37937E08000ull, // 1e16
    0x4693B8B5B5056E17ull, // 1e32
    0x4D384F03E93FF9F5ull, // 1e64
    0x5A827748F9301D32ull, // 1e128
    0x75154FDD7F73BF3Cull, // 1e256
};

GPUCC_NOINLINE soft_f64 f64_pow10_pos_le308(int e) {
    soft_f64 res = f64_from_bits(0x3FF0000000000000ull);
    for (int k = 0; k < 9 && e > 0; k++) {
        if (e & 1) res = f64_mul(res, f64_from_bits(F64_POW10_POS[k]));
        e >>= 1;
    }
    return res;
}

inline soft_f64 f64_pow10(int exp10) {
    if (exp10 == 0) return f64_from_bits(0x3FF0000000000000ull); // 1.0
    if (exp10 > 308) return f64_inf(0);
    if (exp10 < -324) return f64_zero(0);
    bool neg = exp10 < 0;
    int e = neg ? -exp10 : exp10;
    if (e > 308) {
        soft_f64 p1 = f64_pow10_pos_le308(308);
        soft_f64 p2 = f64_pow10_pos_le308(e - 308);
        return f64_div(f64_div(f64_from_bits(0x3FF0000000000000ull), p1), p2);
    }
    soft_f64 res = f64_pow10_pos_le308(e);
    return neg ? f64_div(f64_from_bits(0x3FF0000000000000ull), res) : res;
}

inline soft_f64 f64_mul_pow10(soft_f64 mant, int exp10) {
    if (f64_is_zero(mant) || exp10 == 0) return mant;
    if (exp10 > 308) return f64_mul(f64_mul(mant, f64_pow10(308)), f64_pow10(exp10 - 308));
    if (exp10 < -308) {
        // Divide step by step to avoid intermediate subnormal double rounding
        soft_f64 r = mant;
        int e = -exp10;
        while (e > 308) {
            r = f64_div(r, f64_pow10(308));
            e -= 308;
        }
        return f64_div(r, f64_pow10(e));
    }
    if (exp10 < 0) return f64_div(mant, f64_pow10(-exp10));
    return f64_mul(mant, f64_pow10(exp10));
}

inline int f64_cmp(soft_f64 a, soft_f64 b) {
    if (f64_is_nan(a) || f64_is_nan(b)) return 2; // unordered
    if (f64_is_zero(a) && f64_is_zero(b)) return 0;
    if (a.bits == b.bits) return 0;
    uint64_t sa = a.bits >> 63;
    uint64_t sb = b.bits >> 63;
    if (sa != sb) return sa ? -1 : 1;
    bool less_mag = (a.bits & 0x7FFFFFFFFFFFFFFFull) < (b.bits & 0x7FFFFFFFFFFFFFFFull);
    if (sa) return less_mag ? 1 : -1;
    return less_mag ? -1 : 1;
}
inline bool f64_eq(soft_f64 a, soft_f64 b) { return f64_cmp(a, b) == 0; }
inline bool f64_lt(soft_f64 a, soft_f64 b) { return f64_cmp(a, b) == -1; }
inline bool f64_le(soft_f64 a, soft_f64 b) { int c = f64_cmp(a, b); return c == -1 || c == 0; }
inline bool f64_gt(soft_f64 a, soft_f64 b) { return f64_cmp(a, b) == 1; }
inline bool f64_ge(soft_f64 a, soft_f64 b) { int c = f64_cmp(a, b); return c == 1 || c == 0; }
inline bool f64_nonzero(soft_f64 a) { return !f64_is_zero(a); }
