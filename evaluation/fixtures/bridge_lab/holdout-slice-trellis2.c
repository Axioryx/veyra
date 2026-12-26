#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Second program of the two-level combiner-tree shape (cf.
   trellis): three sources, then mesh_1(src_a, src_b) and mesh_2(mesh_1, src_c).
   Distinct arithmetic from trellis. Withholding mesh_1 taints both combiner
   cells and the return while the three sources stay answerable; withholding
   mesh_2 taints the second combiner and the return, leaving the first combiner
   answerable. */

static __attribute__((noipa)) int32_t src_a(int32_t x) {
    return (x & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t src_b(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 7) & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t src_c(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 14) & 0x7f) - 64;
}

static __attribute__((noipa)) int32_t mesh_1(int32_t a, int32_t b) {
    return a * 2 - b;
}

static __attribute__((noipa)) int32_t mesh_2(int32_t m, int32_t c) {
    return m + c * 3;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t sa = src_a(x);
    int32_t sb = src_b(x);
    int32_t sc = src_c(x);
    int32_t m1 = mesh_1(sa, sb);
    int32_t m2 = mesh_2(m1, sc);
    out[0] = sa;
    out[1] = sb;
    out[2] = sc;
    out[3] = m1;
    out[4] = m2;
    return x & 1 ? m2 - 3 : m2 + 6;
}

#define BRIDGE_WIDTH 5
#include "driver.h"
