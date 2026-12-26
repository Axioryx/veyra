#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A two-level combiner tree: knit_1 combines two generators,
   then knit_2 combines knit_1's return with a third generator. Withholding knit_1
   taints both combiner cells and the return while all three generators stay
   answerable; withholding knit_2 taints only the second combiner cell and the
   return, leaving the first combiner answerable - a deeper DAG than the single
   combiner in merge. */

static __attribute__((noipa)) int32_t gen_a(int32_t x) {
    return (x & 0xff) - 128;
}

static __attribute__((noipa)) int32_t gen_b(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 8) & 0xff) - 128;
}

static __attribute__((noipa)) int32_t gen_c(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 16) & 0xff) - 128;
}

static __attribute__((noipa)) int32_t knit_1(int32_t a, int32_t b) {
    return a + b;
}

static __attribute__((noipa)) int32_t knit_2(int32_t m, int32_t c) {
    return m - c * 2;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = gen_a(x);
    int32_t b = gen_b(x);
    int32_t c = gen_c(x);
    int32_t m1 = knit_1(a, b);
    int32_t m2 = knit_2(m1, c);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = m1;
    out[4] = m2;
    return x & 1 ? m2 + 1 : m2 - 4;
}

#define BRIDGE_WIDTH 5
#include "driver.h"
