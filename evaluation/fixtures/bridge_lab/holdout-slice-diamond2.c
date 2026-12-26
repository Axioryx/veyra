#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A second reconvergent diamond with arithmetic distinct from
   the first (near-duplicate guarded): one core feeds two wings that the entry
   reconverges. Withholding one wing taints that wing and the return while the core
   and the other wing stay answerable. */

static __attribute__((noipa)) int32_t core(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 6) & 0x7ff) - 1000;
}

static __attribute__((noipa)) int32_t wing_a(int32_t r) {
    return r < 0 ? r - 13 : r * 2;
}

static __attribute__((noipa)) int32_t wing_b(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x55) + 4;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t c = core(x);
    int32_t a = wing_a(c);
    int32_t b = wing_b(c);
    out[0] = c;
    out[1] = a;
    out[2] = b;
    return x & 1 ? a + b : a - b * 2;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
