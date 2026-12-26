#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Fan-in: two independent producers feed a dedicated combine
   helper whose return the entry postprocesses. The combined cell is itself a
   helper return that depends on two other helper returns, so withholding combine
   taints the combined cell and the entry return while both producers stay
   answerable - an intermediate-combiner topology the other families lack. */

static __attribute__((noipa)) int32_t prod_a(int32_t x) {
    return (x & 0x1ff) - 200;
}

static __attribute__((noipa)) int32_t prod_b(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 9) & 0x1ff) - 200;
}

static __attribute__((noipa)) int32_t combine(int32_t a, int32_t b) {
    return a + b * 3;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = prod_a(x);
    int32_t b = prod_b(x);
    int32_t m = combine(a, b);
    out[0] = a;
    out[1] = b;
    out[2] = m;
    return x & 1 ? m - 1 : m + 5;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
