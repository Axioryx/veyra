#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A mixed shape: one arm is a two-stage chain (intake then
   refine), the other is an independent flat producer (offshoot, computed from x),
   and a weld helper joins the chain's end with the producer. Withholding refine
   taints the refine cell, the weld and the return while intake and offshoot stay
   answerable; withholding offshoot taints the offshoot cell, the weld and the
   return while the chain stays answerable. */

static __attribute__((noipa)) int32_t intake(int32_t x) {
    return (x & 0x1ff) - 256;
}

static __attribute__((noipa)) int32_t refine(int32_t a) {
    return a < 0 ? a + 15 : a * 2 - 3;
}

static __attribute__((noipa)) int32_t offshoot(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 9) & 0x1ff) - 256;
}

static __attribute__((noipa)) int32_t weld(int32_t r, int32_t o) {
    return r - o * 2;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t i = intake(x);
    int32_t r = refine(i);
    int32_t o = offshoot(x);
    int32_t w = weld(r, o);
    out[0] = i;
    out[1] = r;
    out[2] = o;
    out[3] = w;
    return x & 1 ? w + 5 : w - 8;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
