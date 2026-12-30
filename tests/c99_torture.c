#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("FAIL: %s (line %d)\n", msg, __LINE__); } \
} while (0)

// 1. Structs, unions, bitfields, designated initializers, anonymous structs
struct BitS {
    unsigned int a : 3;
    int b : 5;
    unsigned int c : 10;
    int : 0;
    short d;
};

struct SmallPair { int x; int y; };
struct FloatPair { double a; double b; };
struct BigStruct { long a; long b; long c; long d; };

static struct SmallPair make_pair(int x, int y) {
    struct SmallPair p = { .y = y, .x = x };
    return p;
}

static struct FloatPair add_fp(struct FloatPair p, struct FloatPair q) {
    struct FloatPair r = { p.a + q.a, p.b + q.b };
    return r;
}

static struct BigStruct make_big(long base) {
    struct BigStruct b = { base, base + 10, base + 20, base + 30 };
    return b;
}

static long sum_big(struct BigStruct b, int scale) {
    return (b.a + b.b + b.c + b.d) * scale;
}

// 2. Recursion & function pointers
static int fib(int n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}

typedef int (*binop_fn)(int, int);
static int op_add(int a, int b) { return a + b; }
static int op_mul(int a, int b) { return a * b; }
static int apply_op(binop_fn fn, int a, int b) { return fn(a, b); }

// 3. Variadic functions (SysV AMD64 ABI + glibc vsnprintf interop!)
static int sum_va(int count, ...) {
    va_list ap;
    va_start(ap, count);
    int total = 0;
    for (int i = 0; i < count; i++) total += va_arg(ap, int);
    va_end(ap);
    return total;
}

static double sum_va_double(int count, ...) {
    va_list ap;
    va_start(ap, count);
    double total = 0.0;
    for (int i = 0; i < count; i++) total += va_arg(ap, double);
    va_end(ap);
    return total;
}

static int fmt_wrapper(char *buf, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf(buf, n, fmt, ap);
    va_end(ap);
    return r;
}

// 4. Static local variables, switch/fallthrough, goto
static int counter_fn(void) {
    static int c = 10;
    c += 5;
    return c;
}

static int test_switch(int x) {
    int r = 0;
    switch (x) {
        case 1: r += 10;
        case 2: r += 20; break;
        case 3: r = 99; break;
        default: r = -1; break;
    }
    return r;
}

// 5. Global initialized data with relocations
static int g_arr[] = { [2] = 30, [0] = 10, [1] = 20, [3] = 40 };
static const char *g_str = "hello_gpucc";
static int *g_ptr = &g_arr[2];
static binop_fn g_ops[2] = { op_add, op_mul };

// 6. Many arguments (>6 int regs + >8 float regs -> stack args!)
static long sum_10_ints(int a, int b, int c, int d, int e, int f, int g, int h, int i, int j) {
    return (long)a + b + c + d + e + f + g + h + i + j;
}

static double sum_10_doubles(double a, double b, double c, double d, double e,
                             double f, double g, double h, double i, double j) {
    return a + b + c + d + e + f + g + h + i + j;
}

// 7. C99 VLA
static int sum_vla(int n) {
    int arr[n];
    for (int i = 0; i < n; i++) arr[i] = i + 1;
    int s = 0;
    for (int i = 0; i < n; i++) s += arr[i];
    return s;
}

// 8. Macros: stringification, token pasting, variadic macros
#define STR1(x) #x
#define STR(x) STR1(x)
#define CAT1(a, b) a ## b
#define CAT(a, b) CAT1(a, b)
#define MY_VAL 42

int main(void) {
    // Arithmetic, shifts, signed/unsigned, 64-bit
    int a = -15, b = 4;
    CHECK(a + b == -11, "int add");
    CHECK(a * b == -60, "int mul");
    CHECK(a / b == -3 && a % b == -3, "signed div/mod");
    unsigned int ua = 0xFFFFFFF0U;
    CHECK((ua >> 4) == 0x0FFFFFFFU, "unsigned shr");
    CHECK((a >> 1) == -8, "signed sar");
    uint64_t big = 0x123456789ABCDEF0ULL;
    CHECK((big >> 32) == 0x12345678ULL, "uint64 shr");
    CHECK((big & 0xFFFFULL) == 0xDEF0ULL, "uint64 and");

    // Floating point & conversions (including uint64 <-> double)
    double d1 = 3.5, d2 = 2.25;
    CHECK(d1 + d2 == 5.75, "double add");
    CHECK(d1 * d2 == 7.875, "double mul");
    CHECK(-d1 == -3.5, "double neg");
    float f1 = 1.5f, f2 = 2.5f;
    CHECK((double)(f1 + f2) == 4.0, "float add + widen");
    uint64_t uhi = (1ULL << 63) + 1024ULL;
    double du = (double)uhi;
    CHECK(du > 9.0e18, "u64 >= 2^63 to double");
    uint64_t back = (uint64_t)du;
    CHECK(back >= (1ULL << 63), "double >= 2^63 to u64");

    // Structs, bitfields, SysV struct passing/return
    struct BitS bs = {0};
    bs.a = 5;
    bs.b = -7;
    bs.c = 777;
    bs.d = -123;
    CHECK(bs.a == 5 && bs.b == -7 && bs.c == 777 && bs.d == -123, "bitfields signed+unsigned");

    struct SmallPair sp = make_pair(11, 22);
    CHECK(sp.x == 11 && sp.y == 22, "sysv small struct return");
    struct FloatPair fp = add_fp((struct FloatPair){1.5, 2.5}, (struct FloatPair){3.0, 4.0});
    CHECK(fp.a == 4.5 && fp.b == 6.5, "sysv sse struct pass+return + compound literal");
    struct BigStruct bgs = make_big(100);
    CHECK(bgs.a == 100 && bgs.d == 130, "sysv >16B sret struct return");
    CHECK(sum_big(bgs, 2) == 920, "sysv >16B struct pass by value");

    // Recursion & function pointers & globals
    CHECK(fib(12) == 144, "recursion fib(12)");
    CHECK(apply_op(op_add, 7, 8) == 15 && apply_op(op_mul, 7, 8) == 56, "fn ptr");
    CHECK(g_ops[0](3, 4) == 7 && g_ops[1](3, 4) == 12, "global fn ptr table");
    CHECK(g_arr[0] == 10 && g_arr[2] == 30 && *g_ptr == 30, "global designated init + ptr reloc");
    CHECK(strcmp(g_str, "hello_gpucc") == 0, "global string reloc + glibc strcmp");

    // Variadics + glibc vsnprintf interop
    CHECK(sum_va(8, 1, 2, 3, 4, 5, 6, 7, 8) == 36, "va_arg ints across reg+stack");
    CHECK(sum_va_double(5, 1.0, 2.0, 3.0, 4.0, 5.0) == 15.0, "va_arg doubles");
    char fbuf[64];
    fmt_wrapper(fbuf, sizeof(fbuf), "%s=%d,%.1f", "ok", 42, 3.5);
    CHECK(strcmp(fbuf, "ok=42,3.5") == 0, "va_list glibc vsnprintf interop");

    // Static locals, switch, goto, loops
    CHECK(counter_fn() == 15 && counter_fn() == 20, "static local var");
    CHECK(test_switch(1) == 30 && test_switch(2) == 20 && test_switch(3) == 99 && test_switch(9) == -1, "switch + fallthrough");
    int gv = 0;
    goto skip_mid;
    gv = 999;
skip_mid:
    gv += 7;
    CHECK(gv == 7, "goto label");

    // Stack arguments (>6 ints, >8 doubles)
    CHECK(sum_10_ints(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) == 55, "10 int args (reg+stack)");
    CHECK(sum_10_doubles(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) == 55.0, "10 double args (xmm+stack)");

    // C99 VLA + pointer arithmetic
    CHECK(sum_vla(20) == 210, "C99 VLA");
    int *p1 = &g_arr[0], *p2 = &g_arr[3];
    CHECK((p2 - p1) == 3 && *(p1 + 2) == 30, "pointer diff + add");

    // Preprocessor macros + __func__
    int CAT(var_, MY_VAL) = 123;
    CHECK(var_42 == 123, "macro token paste");
    CHECK(strcmp(STR(MY_VAL), "42") == 0, "macro stringification");
    CHECK(strcmp(__func__, "main") == 0, "C99 __func__");

    // Short-circuit & ternary
    int sc_cnt = 0;
    int r_and = (0 && ++sc_cnt);
    int r_or  = (1 || ++sc_cnt);
    CHECK(r_and == 0 && r_or == 1 && sc_cnt == 0, "short-circuit && ||");
    CHECK((a < 0 ? 100 : 200) == 100, "ternary");

    // Bit builtins
    CHECK(__builtin_bswap32(0x12345678U) == 0x78563412U, "bswap32");

    // Non-local sub-64-bit pre-inc/dec wraparound
    unsigned char u8b[2] = {0, 255};
    if (++u8b[1] == 0) u8b[0]++;
    CHECK(u8b[0] == 1 && u8b[1] == 0, "u8 array pre-inc wrap");
    unsigned char u8d[1] = {0};
    CHECK(--u8d[0] == 255 && u8d[0] == 255, "u8 array pre-dec wrap");
    signed char i8b[1] = {127};
    CHECK(++i8b[0] == -128 && i8b[0] == -128, "i8 array pre-inc wrap");
    unsigned short u16b[1] = {65535};
    CHECK(++u16b[0] == 0 && u16b[0] == 0, "u16 array pre-inc wrap");
    unsigned int u32b[1] = {0xFFFFFFFFu};
    CHECK(++u32b[0] == 0u && u32b[0] == 0u, "u32 array pre-inc wrap");
    _Bool bb[2] = {1, 0};
    CHECK(++bb[0] == 1 && --bb[1] == 1 && --bb[0] == 0, "bool array pre-inc/dec");

    printf("C99 TORTURE SUITE: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
