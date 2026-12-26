#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. A shared base feeds two arms, but the entry return uses the
   base and the live arm only; the idle arm is computed and recorded yet never
   reaches the return. Withholding the idle arm taints only its own cell - base,
   live arm and return stay answerable (anti-over-abstention within a shared-root
   shape). Withholding the live arm taints the live arm and the return. */

static __attribute__((noipa)) int32_t base(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 3) & 0x1ff) - 200;
}

static __attribute__((noipa)) int32_t live_arm(int32_t r) {
    return r < 0 ? r * 2 : r + 30;
}

static __attribute__((noipa)) int32_t idle_arm(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x44) - 9;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t b = base(x);
    int32_t lv = live_arm(b);
    int32_t id = idle_arm(b);
    out[0] = b;
    out[1] = lv;
    out[2] = id;
    return x & 1 ? lv + b : lv - b * 2;
}

#define BRIDGE_WIDTH 3
#include "driver.h"
