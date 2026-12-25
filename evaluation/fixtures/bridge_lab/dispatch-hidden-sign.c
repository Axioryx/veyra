#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    return (x & 15) - 6;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
#ifdef OPAQUE_RETURN
    (void)x;
    return OPAQUE_RETURN;
#else
    return x * 3 - 7;
#endif
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    (void)out;
    int32_t prior = stage_first(x);
    if (prior == -6) return -29;
    return stage_middle(prior) < 0 ? prior - 29 : prior + 11;
}

#define BRIDGE_WIDTH 1
#include "driver.h"
