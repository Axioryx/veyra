#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
    return (x >> 2) + 5;
}

static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
#ifdef OPAQUE_RETURN
    (void)x;
    return OPAQUE_RETURN;
#else
    return x ^ 23;
#endif
}

static __attribute__((noipa, optimize("no-if-conversion,no-if-conversion2")))
int32_t fixture_entry(int32_t x, int32_t *out) {
    (void)out;
    int32_t prior = stage_first(x);
    int32_t hidden = stage_middle(prior);
    if (prior < 0) return prior ^ 11;
    return hidden ^ 17;
}

#define BRIDGE_WIDTH 1
#include "driver.h"
