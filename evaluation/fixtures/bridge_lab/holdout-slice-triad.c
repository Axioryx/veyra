#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Three independent limbs whose returns the entry all consumes.
   Withholding any one limb taints that limb and the entry return while the other
   two stay answerable: a three-way parallel-all shape, distinct from the two-limb
   branch and from the subset-dependent sector. */

static __attribute__((noipa)) int32_t limb_q0(int32_t x) {
    return (x & 0x3f) - 32;
}

static __attribute__((noipa)) int32_t limb_q1(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 6) & 0x3f) - 32;
}

static __attribute__((noipa)) int32_t limb_q2(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 12) & 0x3f) - 32;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t q0 = limb_q0(x);
    int32_t q1 = limb_q1(x);
    int32_t q2 = limb_q2(x);
    out[0] = q0;
    out[1] = q1;
    out[2] = q2;
    return x & 1 ? q0 + q1 - q2 : q0 - q1 + q2;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
