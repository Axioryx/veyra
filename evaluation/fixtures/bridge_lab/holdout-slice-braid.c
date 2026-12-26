#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Two independent two-stage chains (warp_in->warp_out and
   weft_in->weft_out) converge in a single clasp helper. Distinct from trellis,
   whose combiners each take a flat generator; here each arm is itself a chain.
   Withholding a chain's second stage taints that stage, the clasp and the return
   while the other chain stays answerable; withholding the clasp taints only the
   clasp and the return, leaving both chains answerable. */

static __attribute__((noipa)) int32_t warp_in(int32_t x) {
    return (x & 0xff) - 128;
}

static __attribute__((noipa)) int32_t warp_out(int32_t a) {
    return a < 0 ? a - 5 : a + 7;
}

static __attribute__((noipa)) int32_t weft_in(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 8) & 0xff) - 128;
}

static __attribute__((noipa)) int32_t weft_out(int32_t b) {
    return b * 2 - 3;
}

static __attribute__((noipa)) int32_t clasp(int32_t p, int32_t q) {
    return p + q;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t wi = warp_in(x);
    int32_t wo = warp_out(wi);
    int32_t fi = weft_in(x);
    int32_t fo = weft_out(fi);
    int32_t cl = clasp(wo, fo);
    out[0] = wi;
    out[1] = wo;
    out[2] = fi;
    out[3] = fo;
    out[4] = cl;
    return x & 1 ? cl + 2 : cl - 9;
}

#define BRIDGE_WIDTH 5
#include "driver.h"
