#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Two independent limb helpers feed separate output cells, so
   withholding one limb leaves the other cell answerable: a per-slot dependency
   shape the cumulative stage pipeline cannot express. */

static __attribute__((noipa)) int32_t limb_low(int32_t x) {
    return (x & 0xff) - 64;
}

static __attribute__((noipa)) int32_t limb_high(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 8) & 0x7f) - 40;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t lo = limb_low(x);
    int32_t hi = limb_high(x);
    out[0] = lo;
    out[1] = hi;
    return x & 1 ? hi - lo * 2 : lo * 3 + hi;
}

#define BRIDGE_WIDTH 2
#include "driver.h"
