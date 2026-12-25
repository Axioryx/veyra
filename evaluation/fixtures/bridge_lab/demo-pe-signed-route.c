#include <stdint.h>

static __attribute__((noipa)) int32_t prepare_route(int32_t x) {
    return (x >> 2) + 4;
}

static __attribute__((noipa)) int32_t opaque_route(int32_t value) {
    (void)value;
    return OPAQUE_RETURN;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t prior = prepare_route(x);
    int32_t hidden = opaque_route(prior);
    out[0] = prior;
    out[1] = hidden;
    return prior < 0 ? -19 : prior ^ hidden;
}

#define BRIDGE_WIDTH 2
#include "driver.h"
