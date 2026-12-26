#include <stdint.h>

/* Phase 4 blind-holdout slice fixture, self-written for Veyra. Benign integer
   arithmetic only. Second program of the mixed chain+fan-in shape (cf. joist):
   a two-stage chain (feeder then hone) welded to an independent flat producer
   (sidecar) in a rivet helper. Distinct arithmetic from joist. Withholding hone
   taints the hone cell, the rivet and the return while feeder and sidecar stay
   answerable; withholding sidecar taints the sidecar cell, the rivet and the
   return while the chain stays answerable. */

static __attribute__((noipa)) int32_t feeder(int32_t x) {
    return (x & 0x3ff) - 512;
}

static __attribute__((noipa)) int32_t hone(int32_t a) {
    return a < 0 ? a - 7 : a * 2 + 1;
}

static __attribute__((noipa)) int32_t sidecar(int32_t x) {
    uint32_t u = (uint32_t)x;
    return (int32_t)((u >> 10) & 0x3ff) - 512;
}

static __attribute__((noipa)) int32_t rivet(int32_t r, int32_t s) {
    return r + s * 3;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t fd = feeder(x);
    int32_t hn = hone(fd);
    int32_t sc = sidecar(x);
    int32_t rv = rivet(hn, sc);
    out[0] = fd;
    out[1] = hn;
    out[2] = sc;
    out[3] = rv;
    return x & 1 ? rv - 4 : rv + 9;
}

#define BRIDGE_WIDTH 4
#include "driver.h"
