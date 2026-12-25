#include <stdint.h>

/* These are pure local stubs, not bindings to any external API. */
static __attribute__((noipa)) int32_t stub_open(int32_t key) {
    return key >= 0 && key <= 15 ? 2 * key + 5 : -9;
}

static __attribute__((noipa)) int32_t stub_take(int32_t handle, int32_t count) {
    return count >= 1 && count <= 4 ? (handle & 7) * count - 3 : -5;
}

static __attribute__((noipa)) int32_t stub_close(int32_t handle) {
    return (handle & 2) ? 4 : -2;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t key = x >> 1;
    out[0] = key;
    int32_t handle = stub_open(key);
    out[1] = handle;
    out[5] = 1;
    if (handle < 0) return -50;

    int32_t count = (x & 7) - 1;
    out[2] = count;
    int32_t taken = stub_take(handle, count);
    out[3] = taken;
    int32_t closed = stub_close(handle);
    out[4] = closed;
    out[5] = 3;
    return taken < 0 ? -60 : taken + closed;
}

#define BRIDGE_WIDTH 6
#include "driver.h"
