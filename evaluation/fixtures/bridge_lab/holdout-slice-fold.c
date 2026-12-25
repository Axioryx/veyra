#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Distinct from the shipped bridge_lab stage fixtures. */

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    int32_t t = x % 50;
    return t * 3 + 4;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
    if (x < 0) return -x - 7;
    return (int32_t)((uint32_t)x ^ 0x11u);
}

static __attribute__((noipa)) int32_t stage_final(int32_t x) {
    return x > 20 ? x / 2 : x + 100;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t first = stage_first(x);
    int32_t middle = stage_middle(first);
    int32_t final = stage_final(middle);
    out[0] = first;
    out[1] = middle;
    out[2] = final;
    return x & 1 ? final + 11 : 11 - final;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
