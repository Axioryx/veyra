#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A shared root feeds two arms that reconverge in a dedicated
   fuse helper (not inline in the entry as the diamond does, and the arms share a
   root the merge producers do not). Withholding fuse taints the fused cell and
   the return while root and both arms stay answerable; withholding one arm taints
   that arm, the fused cell and the return while root and the other arm hold. */

static __attribute__((noipa)) int32_t seed(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 4) & 0x1ff) - 128;
}

static __attribute__((noipa)) int32_t arm_l(int32_t r) {
    return r < 0 ? r + 60 : r * 2 - 9;
}

static __attribute__((noipa)) int32_t arm_r(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x3d) - 7;
}

static __attribute__((noipa)) int32_t fuse(int32_t l, int32_t h) {
    return l - h * 2;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t r = seed(x);
    int32_t l = arm_l(r);
    int32_t h = arm_r(r);
    int32_t f = fuse(l, h);
    out[0] = r;
    out[1] = l;
    out[2] = h;
    out[3] = f;
    return x & 1 ? f + 3 : f - 6;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
