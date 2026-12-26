#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Second program of the three-input fan-in shape (cf. merge2):
   three independent lanes meet in a single fold_in helper that takes all three.
   Distinct arithmetic from merge2. Withholding fold_in taints the fold cell and
   the return while the three lanes stay answerable; withholding a lane taints
   that lane, the fold and the return. */

static __attribute__((noipa)) int32_t lane_x(int32_t x) {
    return (x & 0xff) - 128;
}

static __attribute__((noipa)) int32_t lane_y(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 8) & 0xff) - 128;
}

static __attribute__((noipa)) int32_t lane_z(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 16) & 0xff) - 128;
}

static __attribute__((noipa)) int32_t fold_in(int32_t a, int32_t b, int32_t c) {
    return a - b + c * 2;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t lx = lane_x(x);
    int32_t ly = lane_y(x);
    int32_t lz = lane_z(x);
    int32_t f = fold_in(lx, ly, lz);
    out[0] = lx;
    out[1] = ly;
    out[2] = lz;
    out[3] = f;
    return x & 1 ? f * 2 : f - 5;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
