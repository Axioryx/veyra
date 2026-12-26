#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Second program of the helper-reconvergence shape (cf.
   confluence): a wellspring feeds two branches that reconverge in a dedicated
   merge_pt helper. Distinct arithmetic from confluence. Withholding merge_pt
   taints the merge cell and the return while the wellspring and both branches
   stay answerable; withholding a branch taints that branch, the merge and the
   return. */

static __attribute__((noipa)) int32_t wellspring(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 3) & 0x1ff) - 256;
}

static __attribute__((noipa)) int32_t branch_p(int32_t r) {
    return r < 0 ? r * 2 - 4 : r + 11;
}

static __attribute__((noipa)) int32_t branch_q(int32_t r) {
    uint32_t u = (uint32_t)r;
    return (int32_t)(u ^ 0x52) - 8;
}

static __attribute__((noipa)) int32_t merge_pt(int32_t p, int32_t q) {
    return p - q * 3;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t w = wellspring(x);
    int32_t p = branch_p(w);
    int32_t q = branch_q(w);
    int32_t mp = merge_pt(p, q);
    out[0] = w;
    out[1] = p;
    out[2] = q;
    out[3] = mp;
    return x & 1 ? mp + 5 : mp - 2;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
