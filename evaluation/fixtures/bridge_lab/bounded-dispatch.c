#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    uint32_t bits = (uint32_t)x;
    return (int32_t)(bits >> 29) * 9 - (int32_t)(bits & 63u);
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
    return x < 0 ? x + 13 : (x * x) % 97;
}

static __attribute__((noipa)) int32_t stage_final(int32_t x) {
    return x >= 8 ? x - 31 : 3 * x + 4;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t first = stage_first(x);
    int32_t middle = stage_middle(first);
    int32_t final = stage_final(middle);
    out[0] = first;
    out[1] = middle;
    out[2] = final;
    return x & 1 ? 18 - final : final - 18;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
