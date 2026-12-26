#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Four independent panels, but the entry return depends on
   panel_0 and panel_3 only. Withholding panel_1 or panel_2 leaves the return
   answerable, preserving four of five slots: a wider, more selective version of
   the subset-dependent sector shape. */

static __attribute__((noipa)) int32_t panel_0(int32_t x) {
    return (x & 0x1f) - 16;
}

static __attribute__((noipa)) int32_t panel_1(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 5) & 0x1f) - 16;
}

static __attribute__((noipa)) int32_t panel_2(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 10) & 0x1f) - 16;
}

static __attribute__((noipa)) int32_t panel_3(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 15) & 0x1f) - 16;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t p0 = panel_0(x);
    int32_t p1 = panel_1(x);
    int32_t p2 = panel_2(x);
    int32_t p3 = panel_3(x);
    out[0] = p0;
    out[1] = p1;
    out[2] = p2;
    out[3] = p3;
    return x & 1 ? p0 * 2 + p3 : p0 - p3;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
