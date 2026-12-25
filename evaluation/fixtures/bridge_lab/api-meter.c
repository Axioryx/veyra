#include <stdint.h>

/* Pure local stand-ins; no OS calls, I/O, or external handles. */
static __attribute__((noipa)) int32_t stub_open(int32_t key) {
#if OPAQUE_STAGE == 1
    (void)key; return OPAQUE_RETURN;
#else
    return key < 0 ? -7 : 2 * key + 3;
#endif
}
static __attribute__((noipa)) int32_t stub_take(int32_t h, int32_t n) {
#if OPAQUE_STAGE == 2
    (void)h; (void)n; return OPAQUE_RETURN;
#else
    return h + 3 * n - 4;
#endif
}
static __attribute__((noipa)) int32_t stub_close(int32_t h) {
#if OPAQUE_STAGE == 3
    (void)h; return OPAQUE_RETURN;
#else
    return 2 * h + 5;
#endif
}
static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t key = (x >> 2) - 1;
    out[0] = key;
    int32_t h = stub_open(key);
    out[1] = h; out[7] = 1;
    if (h < 0) return -101;
    int32_t n = (x & 3) - 2;
    out[2] = h; out[3] = n;
    int32_t t = stub_take(h, n);
    out[4] = t; out[5] = h;
    int32_t c = stub_close(h);
    out[6] = c; out[7] = 123;
    return (x & 4) ? t - 2 * c : t + 9;
}
#define BRIDGE_WIDTH 8
#include "driver.h"
