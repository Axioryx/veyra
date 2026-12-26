#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Second program of the shared-root partial-consumption shape
   (cf. prong): an anchor feeds two arms, but the return uses the anchor and the
   spur only; the dormant arm is recorded yet never reaches the return. Distinct
   arithmetic from prong. Withholding the dormant arm taints only its own cell;
   withholding the spur taints the spur and the return. */

static __attribute__((noipa)) int32_t anchor(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 6) & 0x3ff) - 400;
}

static __attribute__((noipa)) int32_t spur(int32_t r) {
    return r < 0 ? r + 18 : r * 3;
}

static __attribute__((noipa)) int32_t dormant(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x29) + 6;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = anchor(x);
    int32_t sp = spur(a);
    int32_t dm = dormant(a);
    out[0] = a;
    out[1] = sp;
    out[2] = dm;
    return x & 1 ? sp - a : sp + a * 2;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
