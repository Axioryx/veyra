#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    return x >> 1;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
    return x + 13;
}

static __attribute__((noipa)) int32_t stage_final(int32_t x) {
#ifdef OPAQUE_RETURN
    (void)x;
    return OPAQUE_RETURN;
#else
    return x ^ 11;
#endif
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    (void)out;
    int32_t middle = stage_middle(stage_first(x));
    int32_t hidden = stage_final(middle);
    int32_t mask = -(x & 1);
    return middle ^ (hidden & mask);
}

#define BRIDGE_WIDTH 2
#include "driver.h"
