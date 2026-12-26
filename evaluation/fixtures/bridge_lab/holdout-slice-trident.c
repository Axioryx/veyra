#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A shared stem feeds three arms the entry reconverges in full
   (distinct from the two-armed diamond and from triad, whose limbs share no
   root). Withholding one arm taints that arm and the return while the stem and
   the other two arms stay answerable. */

static __attribute__((noipa)) int32_t stem(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 5) & 0x3ff) - 500;
}

static __attribute__((noipa)) int32_t fork_a(int32_t r) {
    return r < 0 ? r + 25 : r - 11;
}

static __attribute__((noipa)) int32_t fork_b(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x1f) - 3;
}

static __attribute__((noipa)) int32_t fork_c(int32_t r) {
    return r * 2 - 7;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t s = stem(x);
    int32_t a = fork_a(s);
    int32_t b = fork_b(s);
    int32_t c = fork_c(s);
    out[0] = s;
    out[1] = a;
    out[2] = b;
    out[3] = c;
    return x & 1 ? a + b - c : a - b + c;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
