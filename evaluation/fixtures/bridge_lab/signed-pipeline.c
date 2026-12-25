#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    return x >> 2;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
    return x & 1 ? x ^ 5 : x - 3;
}

static __attribute__((noipa)) int32_t run_middle(int32_t x, int32_t *out) {
    int32_t first = stage_first(x);
    out[0] = first;
    return stage_middle(first);
}

static __attribute__((noipa)) int32_t stage_final(int32_t x) {
    return x < 0 ? -2 * x : x + 7;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t middle = run_middle(x, out);
    out[1] = middle;
    int32_t final = stage_final(middle);
    out[2] = final;
    return final ^ (x & 15);
}

#define BRIDGE_WIDTH 3
#include "driver.h"
