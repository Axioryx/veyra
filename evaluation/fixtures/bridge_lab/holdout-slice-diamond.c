#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Reconvergent (diamond) shape: one root helper feeds two arm
   helpers, and the entry reconverges them into its return. Withholding one arm
   leaves the root and the other arm answerable while the return abstains, a
   dependency topology distinct from the linear chain and the independent limbs. */

static __attribute__((noipa)) int32_t root_seed(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 3) & 0x3ff) - 300;
}

static __attribute__((noipa)) int32_t left_arm(int32_t r) {
    return r < 0 ? r * 2 + 5 : r - 17;
}

static __attribute__((noipa)) int32_t right_arm(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x2a) - 11;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t r = root_seed(x);
    int32_t l = left_arm(r);
    int32_t h = right_arm(r);
    out[0] = r;
    out[1] = l;
    out[2] = h;
    return x & 1 ? l - h : l + h * 3;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
