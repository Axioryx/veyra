#include <stdint.h>

static __attribute__((noipa)) int32_t stub_open(int32_t key) {
#if OPAQUE_STAGE == 1
    (void)key; return OPAQUE_RETURN;
#else
    return 3 * key - 5;
#endif
}
static __attribute__((noipa)) int32_t stub_take(int32_t h, int32_t n) {
#if OPAQUE_STAGE == 2
    (void)h; (void)n; return OPAQUE_RETURN;
#else
    return 2 * h - n - 3;
#endif
}
static __attribute__((noipa)) int32_t stub_close(int32_t h) {
#if OPAQUE_STAGE == 3
    (void)h; return OPAQUE_RETURN;
#else
    return h + 19;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t key = ((x & 63) >> 1) ^ 11;
    out[0] = key;
    int32_t h = stub_open(key);
    out[1] = h; out[7] = 1;
    if (x < 0) return 211;
    int32_t n = (x & 15) - 6;
    out[2] = h; out[3] = n;
    int32_t t = stub_take(h, n);
    out[4] = t; out[5] = h;
    int32_t c = stub_close(h);
    out[6] = c; out[7] = 123;
    return (x & 4) ? t + 8 : c ^ 27;
}
#define BRIDGE_WIDTH 8
#include "driver.h"
