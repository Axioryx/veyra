#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A depth-five linear chain, deeper than the depth-four
   cascades: each stage consumes the previous return. Withholding the deepest
   stage taints only it and the return, and an inversion view recovers both from
   a recorded-result card. */

static __attribute__((noipa)) int32_t rise(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 2) & 0x1fff) - 4096;
}

static __attribute__((noipa)) int32_t veer(int32_t a) {
    return a % 23;
}

static __attribute__((noipa)) int32_t thin(int32_t b) {
    return b < 0 ? b + 50 : b - 12;
}

static __attribute__((noipa)) int32_t press(int32_t c) {
    uint32_t u = (uint32_t)c;
    return (int32_t)(u ^ 0x33) - 5;
}

static __attribute__((noipa)) int32_t crown(int32_t d) {
    return d >= 0 ? d * 2 : d - 4;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t u1 = rise(x);
    int32_t u2 = veer(u1);
    int32_t u3 = thin(u2);
    int32_t u4 = press(u3);
    int32_t u5 = crown(u4);
    out[0] = u1;
    out[1] = u2;
    out[2] = u3;
    out[3] = u4;
    out[4] = u5;
    return x & 1 ? u5 + 1 : u5 - 7;
}

#define BRIDGE_WIDTH 5
#include "driver.h"
