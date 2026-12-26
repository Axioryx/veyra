#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Three independent sector helpers each own one output cell,
   but the entry's return depends on sector_a and sector_b only, not sector_c.
   Withholding sector_c must leave the return answerable: the sharpest test that
   a correct verifier abstains selectively rather than on any withholding. */

static __attribute__((noipa)) int32_t sector_a(int32_t x) {
    return (x & 0x7f) - 50;
}

static __attribute__((noipa)) int32_t sector_b(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 7) & 0x3f) * 2 - 40;
}

static __attribute__((noipa)) int32_t sector_c(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 13) & 0x1f) ^ 0x1c;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = sector_a(x);
    int32_t b = sector_b(x);
    int32_t c = sector_c(x);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    return x & 1 ? a + b * 2 : a - b;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
