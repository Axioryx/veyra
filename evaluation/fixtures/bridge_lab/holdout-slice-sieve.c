#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Distinct from the shipped bridge_lab stage fixtures. */

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    uint32_t b = (uint32_t)x;
    return (int32_t)((b >> 5) & 0x1ffu) - 128;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
    return x >= 0 ? (x + 3) / 2 : x * 2;
}

static __attribute__((noipa)) int32_t stage_final(int32_t x) {
    int32_t sign = x < 0 ? -1 : 1;
    return sign * ((x * x) % 37);
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t first = stage_first(x);
    int32_t middle = stage_middle(first);
    int32_t final = stage_final(middle);
    out[0] = first;
    out[1] = middle;
    out[2] = final;
    return x % 3 == 0 ? final - 5 : final + 5;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
