#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A depth-four linear chain (deeper than the three-stage fold
   and sieve): each stage consumes the previous return. Withholding the deepest
   stage taints only it and the entry return; an inversion view recovers both
   from a recorded-result card, as the three-stage families do. */

static __attribute__((noipa)) int32_t lift(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 2) & 0x7ff) - 500;
}

static __attribute__((noipa)) int32_t bend(int32_t a) {
    uint32_t u = (uint32_t)a;
    return a < 0 ? a + 40 : (int32_t)(u ^ 0x55);
}

static __attribute__((noipa)) int32_t settle(int32_t b) {
    return b % 13;
}

static __attribute__((noipa)) int32_t cap(int32_t c) {
    return c >= 0 ? c * 2 - 3 : 7 - c;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t s1 = lift(x);
    int32_t s2 = bend(s1);
    int32_t s3 = settle(s2);
    int32_t s4 = cap(s3);
    out[0] = s1;
    out[1] = s2;
    out[2] = s3;
    out[3] = s4;
    return x & 1 ? s4 + 9 : s4 - 9;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
