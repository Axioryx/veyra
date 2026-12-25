#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
#if OPAQUE_STAGE == 1
    (void)x; return OPAQUE_RETURN;
#else
    return 7 * (x & 15) - 35;
#endif
}
static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
#if OPAQUE_STAGE == 2
    (void)x; return OPAQUE_RETURN;
#else
    return (x >> 4) ^ 19;
#endif
}
static __attribute__((noipa)) int32_t stage_final(int32_t x) {
#if OPAQUE_STAGE == 3
    (void)x; return OPAQUE_RETURN;
#else
    return (x & 127) >> 2;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = stage_first(x), b = stage_middle(x), c = stage_final(x);
    out[0] = a; out[1] = b; out[2] = c;
    return a + b - ((x & 16) ? (c & 4) : 0);
}
#define BRIDGE_WIDTH 3
#include "driver.h"
