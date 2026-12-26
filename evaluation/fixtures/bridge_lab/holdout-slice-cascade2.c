#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A second depth-four linear chain with arithmetic distinct from
   the first cascade (near-duplicate guarded). Each stage consumes the previous
   return; withholding the deepest stage taints only it and the return, and an
   inversion view recovers both from a recorded-result card. */

static __attribute__((noipa)) int32_t prime(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 1) & 0xfff) - 2048;
}

static __attribute__((noipa)) int32_t twist(int32_t a) {
    return a % 29;
}

static __attribute__((noipa)) int32_t grind(int32_t b) {
    return b >= 0 ? b * 3 + 1 : b - 8;
}

static __attribute__((noipa)) int32_t seal(int32_t c) {
    uint32_t u = (uint32_t)c;
    return (int32_t)(u ^ 0x7e) - 20;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t t1 = prime(x);
    int32_t t2 = twist(t1);
    int32_t t3 = grind(t2);
    int32_t t4 = seal(t3);
    out[0] = t1;
    out[1] = t2;
    out[2] = t3;
    out[3] = t4;
    return x & 1 ? t4 - 2 : t4 + 6;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
