#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Fan-in through a three-input combiner: three independent feeds
   enter one blend helper whose return the entry postprocesses. Distinct from the
   two-input merge combiner and from triad, where the limbs combine inline in the
   entry with no combiner helper. Withholding blend taints the blended cell and the
   return while all three feeds stay answerable; withholding one feed taints that
   feed, the blended cell and the return. */

static __attribute__((noipa)) int32_t feed_x(int32_t x) {
    return (x & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t feed_y(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 7) & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t feed_z(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 14) & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t blend(int32_t a, int32_t b, int32_t c) {
    return a + b - c;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = feed_x(x);
    int32_t b = feed_y(x);
    int32_t c = feed_z(x);
    int32_t m = blend(a, b, c);
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = m;
    return x & 1 ? m * 2 : m + 7;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
