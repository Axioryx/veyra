#include <stdint.h>

static __attribute__((noipa)) int32_t stub_open(int32_t key) {
#if OPAQUE_STAGE == 1
    (void)key; return OPAQUE_RETURN;
#else
    return key - 12;
#endif
}
static __attribute__((noipa)) int32_t stub_take(int32_t h, int32_t n) {
#if OPAQUE_STAGE == 2
    (void)h; (void)n; return OPAQUE_RETURN;
#else
    return 5 * h - n;
#endif
}
static __attribute__((noipa)) int32_t stub_close(int32_t h) {
#if OPAQUE_STAGE == 3
    (void)h; return OPAQUE_RETURN;
#else
    return 11 - 3 * h;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t key = (x ^ 5) & 31;
    out[0] = key;
    int32_t h = stub_open(key);
    out[1] = h; out[7] = 1;
    if (x & 8) return 103;
    out[5] = h;
    int32_t c = stub_close(h);
    out[6] = c;
    int32_t n = (x & 7) + 1;
    out[2] = h; out[3] = n;
    int32_t t = stub_take(h, n);
    out[4] = t; out[7] = 132;
    return (x & 2) ? c + 17 : t - c;
}
#define BRIDGE_WIDTH 8
#include "driver.h"
