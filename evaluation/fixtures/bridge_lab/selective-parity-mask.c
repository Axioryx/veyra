#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
#if OPAQUE_STAGE == 1
    (void)x; return OPAQUE_RETURN;
#else
    return (x & 63) - 17;
#endif
}
static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
#if OPAQUE_STAGE == 2
    (void)x; return OPAQUE_RETURN;
#else
    return (x >> 3) ^ 12;
#endif
}
static __attribute__((noipa)) int32_t stage_final(int32_t x) {
#if OPAQUE_STAGE == 3
    (void)x; return OPAQUE_RETURN;
#else
    return 3 * (x & 15) - 20;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = stage_first(x), b = stage_middle(x), c = stage_final(x);
    out[0] = a; out[1] = b; out[2] = c;
    return (b - c) + (a & -(x & 1));
}
#define BRIDGE_WIDTH 3
#include "driver.h"
