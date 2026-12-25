#include <stdint.h>

/* The test replaces only this implementation. Its calling contract is unchanged. */
static __attribute__((noipa)) int32_t opaque_quantize(int32_t value) {
    (void)value;
    return OPAQUE_RETURN;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t argument = x >> 3;
    out[0] = argument;
    return opaque_quantize(argument);
}

#define BRIDGE_WIDTH 1
#include "driver.h"
