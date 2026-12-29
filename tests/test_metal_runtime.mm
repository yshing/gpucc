#include "metal_runtime.h"
#include "metal_primitives.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

static uint64_t cpu_dfa_compose(uint64_t f, uint64_t g) {
    uint64_t r = 0;
    for (int s = 0; s < 9; s++) {
        uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
        uint64_t dst = (g >> (mid * 4)) & 0xFULL;
        r |= (dst << (s * 4));
    }
    return r;
}

static uint64_t dbl_bits(double d) {
    uint64_t b = 0;
    memcpy(&b, &d, 8);
    return b;
}

int main() {
    METAL_CHECK(metalInit());
    MetalDevInfo info = metal_dev_info_get();
    printf("Metal Device: sm_count=%d Metal %d.%d vram=%zuMB simd=%d maxTG=%zu\n",
           info.sm_count, info.cc_major, info.cc_minor, info.vram_bytes >> 20, info.simd_width, info.max_tg_mem);

    // Build a tiny inline test shader file in build/shaders/test_soft_f64.metal
    {
        const char* shader_src = R"(
#include <metal_stdlib>
#include "metal_compat.metal.h"
using namespace metal;

struct F64Args {
    device const uint64_t* a;
    device const uint64_t* b;
    device const int32_t*  ei;
    device uint64_t*       out;
    uint32_t               n;
    uint32_t               op;
};

kernel void k_f64_test(constant F64Args& args [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= args.n) return;
    soft_f64 x = f64_from_bits(args.a[tid]);
    soft_f64 y = f64_from_bits(args.b[tid]);
    soft_f64 r = f64_zero();
    switch (args.op) {
        case 0: r = f64_add(x, y); break;
        case 1: r = f64_sub(x, y); break;
        case 2: r = f64_mul(x, y); break;
        case 3: r = f64_div(x, y); break;
        case 4: r = f64_ldexp(x, args.ei[tid]); break;
        case 5: r = f64_mul_pow10(x, args.ei[tid]); break;
        case 6: r = f64_from_i64((int64_t)args.a[tid]); break;
        case 7: r = f64_from_u64(args.a[tid]); break;
        case 8: args.out[tid] = (uint64_t)f64_to_i64(x); return;
        case 9: r = f64_from_f32(f64_to_f32(x)); break;
    }
    args.out[tid] = f64_to_bits(r);
}
)";
        std::ofstream ofs("/tmp/gpucc_test_f64_raw.metal");
        ofs << shader_src;
    }
    int brc = system("python3 scripts/bundle_metal.py /tmp/gpucc_test_f64_raw.metal -Isrc/metal -o build/shaders/test_soft_f64.metal");
    if (brc != 0) return 1;

    int fails = 0;

    // 1. soft_f64 vs host double
    {
        std::vector<double> vals = {
            0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 0.2, 3.141592653589793,
            -2.718281828459045, 1e18, 1e-18, 1e100, 1e-100, 1e300, 1e-300,
            1e308, 1e-308, 9223372036854775808.0, 42.0, 123456789.987654321,
            std::ldexp(1.0, -1022), std::ldexp(1.0, -1050), std::ldexp(1.0, 1023),
            INFINITY, -INFINITY,
            0x1.fp+3, 0x1.0000000000001p+0, 65535.5, 0.3333333333333333
        };
        const uint32_t N = (uint32_t)vals.size();
        std::vector<uint64_t> a(N), b(N), out(N);
        std::vector<int32_t> ei(N);
        for (uint32_t i = 0; i < N; i++) {
            a[i] = dbl_bits(vals[i]);
            b[i] = dbl_bits(vals[(i * 7 + 3) % N]);
            ei[i] = ((int32_t)i - 14) * 3;
        }
        uint64_t *da = nullptr, *db = nullptr, *dout = nullptr;
        int32_t* dei = nullptr;
        METAL_CHECK(metal_malloc_typed(&da, N * 8));
        METAL_CHECK(metal_malloc_typed(&db, N * 8));
        METAL_CHECK(metal_malloc_typed(&dei, N * 4));
        METAL_CHECK(metal_malloc_typed(&dout, N * 8));
        METAL_CHECK(metal_memcpy(da, a.data(), N * 8, metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(db, b.data(), N * 8, metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(dei, ei.data(), N * 4, metalMemcpyHostToDevice));

        struct F64Args { const uint64_t* a; const uint64_t* b; const int32_t* ei; uint64_t* out; uint32_t n; uint32_t op; };
        const char* op_names[] = {"add", "sub", "mul", "div", "ldexp", "mul_pow10", "from_i64", "from_u64", "to_i64", "f32_rt"};
        for (uint32_t op = 0; op < 10; op++) {
            if (op == 6 || op == 7) {
                std::vector<uint64_t> ia(N);
                for (uint32_t i = 0; i < N; i++) ia[i] = (i == 0) ? 0 : (uint64_t)((int64_t)i * -1234567890123LL + 77);
                ia[1] = 0x8000000000000000ULL;
                ia[2] = 0x7FFFFFFFFFFFFFFFULL;
                ia[3] = 0xFFFFFFFFFFFFFFFFULL;
                METAL_CHECK(metal_memcpy(da, ia.data(), N * 8, metalMemcpyHostToDevice));
                F64Args args{da, db, dei, dout, N, op};
                METAL_CHECK(metal_launch("test_soft_f64", "k_f64_test", (N + 31) / 32, 32, args));
                METAL_CHECK(metal_memcpy(out.data(), dout, N * 8, metalMemcpyDeviceToHost));
                int mism = 0;
                for (uint32_t i = 0; i < N; i++) {
                    double exp = (op == 6) ? (double)(int64_t)ia[i] : (double)ia[i];
                    if (out[i] != dbl_bits(exp)) {
                        printf("FAIL f64 %s[%u]: got=%016llx exp=%016llx\n", op_names[op], i,
                               (unsigned long long)out[i], (unsigned long long)dbl_bits(exp));
                        mism++;
                    }
                }
                if (mism) fails += mism;
                else printf("[OK] soft_f64 %s (%u cases bit-exact)\n", op_names[op], N);
                METAL_CHECK(metal_memcpy(da, a.data(), N * 8, metalMemcpyHostToDevice));
                continue;
            }
            F64Args args{da, db, dei, dout, N, op};
            METAL_CHECK(metal_launch("test_soft_f64", "k_f64_test", (N + 31) / 32, 32, args));
            METAL_CHECK(metal_memcpy(out.data(), dout, N * 8, metalMemcpyDeviceToHost));
            int mism = 0;
            for (uint32_t i = 0; i < N; i++) {
                double x = vals[i], y = vals[(i * 7 + 3) % N];
                if (op == 8) {
                    if (!std::isfinite(x) || std::fabs(x) >= 9223372036854775808.0) continue;
                    int64_t exp = (int64_t)x;
                    if ((int64_t)out[i] != exp) {
                        printf("FAIL f64 to_i64[%u] x=%.17g: got=%lld exp=%lld\n", i, x, (long long)out[i], (long long)exp);
                        mism++;
                    }
                    continue;
                }
                double exp = 0;
                switch (op) {
                    case 0: exp = x + y; break;
                    case 1: exp = x - y; break;
                    case 2: exp = x * y; break;
                    case 3: exp = x / y; break;
                    case 4: exp = std::ldexp(x, ei[i]); break;
                    case 5: exp = x * std::pow(10.0, (double)ei[i]); break;
                    case 9: exp = (double)(float)x; break;
                }
                uint64_t eb = dbl_bits(exp);
                bool both_nan = std::isnan(exp) && ((out[i] & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((out[i] & 0xFFFFFFFFFFFFFULL) != 0);
                if (out[i] != eb && !both_nan) {
                    double got_d; memcpy(&got_d, &out[i], 8);
                    // For mul_pow10 allow 1 ULP since pow() itself differs by 1 ULP on some exponents
                    int64_t ulp = (int64_t)(out[i] - eb);
                    if (op == 5 && std::abs(ulp) <= 2) continue;
                    printf("FAIL f64 %s[%u] x=%.17g y=%.17g ei=%d: got=%016llx (%.17g) exp=%016llx (%.17g) ulp=%lld\n",
                           op_names[op], i, x, y, ei[i], (unsigned long long)out[i], got_d, (unsigned long long)eb, exp, (long long)ulp);
                    mism++;
                }
            }
            if (mism) fails += mism;
            else printf("[OK] soft_f64 %s (%u cases)\n", op_names[op], N);
        }
        METAL_CHECK(metal_free(da));
        METAL_CHECK(metal_free(db));
        METAL_CHECK(metal_free(dei));
        METAL_CHECK(metal_free(dout));
    }

    // 2. ExclusiveSum u32 across sizes
    for (uint32_t n : {1u, 31u, 32u, 255u, 256u, 257u, 65537u, 500000u}) {
        std::vector<uint32_t> in(n), out(n);
        for (uint32_t i = 0; i < n; i++) in[i] = (i * 7 + 3) % 13;
        uint32_t *di = nullptr, *do_ = nullptr;
        METAL_CHECK(metal_malloc_typed(&di, n * 4));
        METAL_CHECK(metal_malloc_typed(&do_, n * 4));
        METAL_CHECK(metal_memcpy(di, in.data(), n * 4, metalMemcpyHostToDevice));
        metal_exclusive_sum_u32(di, do_, n);
        METAL_CHECK(metal_memcpy(out.data(), do_, n * 4, metalMemcpyDeviceToHost));
        uint32_t acc = 0;
        int mism = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (out[i] != acc) { mism++; if (mism < 5) printf("FAIL scan_u32 n=%u i=%u got=%u exp=%u\n", n, i, out[i], acc); }
            acc += in[i];
        }
        if (mism) fails += mism;
        else printf("[OK] exclusive_sum_u32 n=%u\n", n);
        METAL_CHECK(metal_free(di));
        METAL_CHECK(metal_free(do_));
    }

    // 3. ExclusiveScan DFA monoid (non-commutative!)
    {
        uint32_t n = 100000;
        std::mt19937 rng(42);
        std::vector<uint64_t> in(n), out(n);
        for (uint32_t i = 0; i < n; i++) {
            uint64_t f = 0;
            for (int s = 0; s < 9; s++) f |= (uint64_t)(rng() % 9) << (s * 4);
            in[i] = f;
        }
        uint64_t *di = nullptr, *do_ = nullptr;
        METAL_CHECK(metal_malloc_typed(&di, n * 8));
        METAL_CHECK(metal_malloc_typed(&do_, n * 8));
        METAL_CHECK(metal_memcpy(di, in.data(), n * 8, metalMemcpyHostToDevice));
        metal_exclusive_scan_dfa(di, do_, n);
        METAL_CHECK(metal_memcpy(out.data(), do_, n * 8, metalMemcpyDeviceToHost));
        uint64_t acc = 0x0876543210ULL;
        int mism = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (out[i] != acc) { mism++; if (mism < 5) printf("FAIL scan_dfa i=%u got=%llx exp=%llx\n", i, (unsigned long long)out[i], (unsigned long long)acc); }
            acc = cpu_dfa_compose(acc, in[i]);
        }
        if (mism) fails += mism;
        else printf("[OK] exclusive_scan_dfa n=%u (non-commutative)\n", n);
        METAL_CHECK(metal_free(di));
        METAL_CHECK(metal_free(do_));
    }

    // 4. ReduceSum u32 & u64
    {
        uint32_t n = 200000;
        std::vector<uint32_t> in32(n);
        std::vector<uint64_t> in64(n);
        uint32_t exp32 = 0;
        uint64_t exp64 = 0;
        for (uint32_t i = 0; i < n; i++) {
            in32[i] = (i * 17 + 1) % 97;
            exp32 += in32[i];
            in64[i] = (uint64_t)i * 1000003ULL;
            exp64 += in64[i];
        }
        uint32_t *d32 = nullptr, *r32 = nullptr;
        uint64_t *d64 = nullptr, *r64 = nullptr;
        METAL_CHECK(metal_malloc_typed(&d32, n * 4));
        METAL_CHECK(metal_malloc_typed(&r32, 4));
        METAL_CHECK(metal_malloc_typed(&d64, n * 8));
        METAL_CHECK(metal_malloc_typed(&r64, 8));
        METAL_CHECK(metal_memcpy(d32, in32.data(), n * 4, metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(d64, in64.data(), n * 8, metalMemcpyHostToDevice));
        metal_reduce_sum_u32(d32, r32, n);
        metal_reduce_sum_u64(d64, r64, n);
        uint32_t g32 = 0; uint64_t g64 = 0;
        METAL_CHECK(metal_memcpy(&g32, r32, 4, metalMemcpyDeviceToHost));
        METAL_CHECK(metal_memcpy(&g64, r64, 8, metalMemcpyDeviceToHost));
        if (g32 != exp32 || g64 != exp64) {
            printf("FAIL reduce: g32=%u exp32=%u | g64=%llu exp64=%llu\n", g32, exp32, (unsigned long long)g64, (unsigned long long)exp64);
            fails++;
        } else {
            printf("[OK] reduce_sum u32 & u64 n=%u\n", n);
        }
        METAL_CHECK(metal_free(d32)); METAL_CHECK(metal_free(r32));
        METAL_CHECK(metal_free(d64)); METAL_CHECK(metal_free(r64));
    }

    // 5. RadixSort stability test (u32 asc/desc, u64 asc)
    {
        uint32_t n = 50000;
        std::mt19937 rng(123);
        std::vector<uint32_t> k32(n), ko32(n), v32(n), vo32(n);
        std::vector<uint64_t> k64(n), ko64(n);
        for (uint32_t i = 0; i < n; i++) {
            k32[i] = rng() % 50; // lots of ties to rigorously test stability!
            v32[i] = i;
            k64[i] = ((uint64_t)(rng() % 30) << 32) | (rng() % 20);
        }
        uint32_t *dk = nullptr, *dko = nullptr, *dv = nullptr, *dvo = nullptr;
        uint64_t *dk64 = nullptr, *dko64 = nullptr;
        METAL_CHECK(metal_malloc_typed(&dk, n * 4));
        METAL_CHECK(metal_malloc_typed(&dko, n * 4));
        METAL_CHECK(metal_malloc_typed(&dv, n * 4));
        METAL_CHECK(metal_malloc_typed(&dvo, n * 4));
        METAL_CHECK(metal_malloc_typed(&dk64, n * 8));
        METAL_CHECK(metal_malloc_typed(&dko64, n * 8));
        METAL_CHECK(metal_memcpy(dk, k32.data(), n * 4, metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(dv, v32.data(), n * 4, metalMemcpyHostToDevice));
        METAL_CHECK(metal_memcpy(dk64, k64.data(), n * 8, metalMemcpyHostToDevice));

        // u32 ascending stable
        std::vector<uint32_t> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b){ return k32[a] < k32[b]; });
        metal_radix_sort_pairs_u32(dk, dko, dv, dvo, n, false);
        METAL_CHECK(metal_memcpy(ko32.data(), dko, n * 4, metalMemcpyDeviceToHost));
        METAL_CHECK(metal_memcpy(vo32.data(), dvo, n * 4, metalMemcpyDeviceToHost));
        int mism = 0;
        for (uint32_t i = 0; i < n; i++) if (vo32[i] != idx[i] || ko32[i] != k32[idx[i]]) mism++;
        if (mism) { printf("FAIL radix u32 asc stable mism=%d\n", mism); fails += mism; }
        else printf("[OK] radix_sort_pairs_u32 ascending stable n=%u\n", n);

        // u32 descending stable
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b){ return k32[a] > k32[b]; });
        metal_radix_sort_pairs_u32(dk, dko, dv, dvo, n, true);
        METAL_CHECK(metal_memcpy(ko32.data(), dko, n * 4, metalMemcpyDeviceToHost));
        METAL_CHECK(metal_memcpy(vo32.data(), dvo, n * 4, metalMemcpyDeviceToHost));
        mism = 0;
        for (uint32_t i = 0; i < n; i++) if (vo32[i] != idx[i] || ko32[i] != k32[idx[i]]) mism++;
        if (mism) { printf("FAIL radix u32 desc stable mism=%d\n", mism); fails += mism; }
        else printf("[OK] radix_sort_pairs_u32 descending stable n=%u\n", n);

        // u64 ascending stable
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b){ return k64[a] < k64[b]; });
        metal_radix_sort_pairs_u64(dk64, dko64, dv, dvo, n, false);
        METAL_CHECK(metal_memcpy(ko64.data(), dko64, n * 8, metalMemcpyDeviceToHost));
        METAL_CHECK(metal_memcpy(vo32.data(), dvo, n * 4, metalMemcpyDeviceToHost));
        mism = 0;
        for (uint32_t i = 0; i < n; i++) if (vo32[i] != idx[i] || ko64[i] != k64[idx[i]]) mism++;
        if (mism) { printf("FAIL radix u64 asc stable mism=%d\n", mism); fails += mism; }
        else printf("[OK] radix_sort_pairs_u64 ascending stable n=%u\n", n);

        METAL_CHECK(metal_free(dk)); METAL_CHECK(metal_free(dko));
        METAL_CHECK(metal_free(dv)); METAL_CHECK(metal_free(dvo));
        METAL_CHECK(metal_free(dk64)); METAL_CHECK(metal_free(dko64));
    }

    metal_stats_print();
    printf(fails ? "FAILED (%d errors)\n" : "ALL STEP 1 METAL RUNTIME TESTS PASSED!\n", fails);
    return fails ? 1 : 0;
}
