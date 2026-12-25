#include <stdint.h>

static __attribute__((noipa)) int32_t stage_first(int32_t x) {
#if OPAQUE_STAGE == 1
    (void)x; return OPAQUE_RETURN;
#else
    return (x >> 2) + 17;
#endif
}
static __attribute__((noipa)) int32_t stage_middle(int32_t x) {
#if OPAQUE_STAGE == 2
    (void)x; return OPAQUE_RETURN;
#else
    return (x & 127) - 54;
#endif
}
static __attribute__((noipa)) int32_t stage_final(int32_t b) {
#if OPAQUE_STAGE == 3
    (void)b; return OPAQUE_RETURN;
#else
    return 3 * b - 29;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t a = stage_first(x), b = stage_middle(x), c = stage_final(b);
    out[0] = a; out[1] = b; out[2] = c;
    return (x & 2) ? c + 6 : a ^ 42;
}
#define BRIDGE_WIDTH 3
#include "driver.h"
