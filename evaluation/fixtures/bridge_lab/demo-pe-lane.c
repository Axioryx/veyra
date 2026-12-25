#include <stdint.h>

static __attribute__((noipa)) int32_t opaque_lane(int32_t value) {
    (void)value;
    return OPAQUE_RETURN;
}

static __attribute__((noipa)) int32_t side_lane(int32_t x) {
    return (x & 6) - 5;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t hidden = opaque_lane(x);
    int32_t independent = side_lane(x);
    out[0] = independent;
    return hidden ^ independent;
}

#define BRIDGE_WIDTH 1
#include "driver.h"
