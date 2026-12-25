#include <stdint.h>

static __attribute__((noipa)) void init_cells(volatile int32_t *cells) {
    for (int i = 0; i < 6; ++i) cells[i] = 3 * i - 8;
}

static __attribute__((noipa)) int32_t weave(int32_t x, int32_t *cells) {
    if (x < -3 || x > 3) return -34;
    int32_t *cell = x < 0 ? cells + 5 : cells;
    int stride = x < 0 ? -2 : 2;
    for (int i = 0; i < 3; ++i) {
        *cell += (x + i) * (i + 1);
        if (i != 2) cell += stride;
    }
    return x < 0 ? -1 : 1;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    int32_t cells[6];
    init_cells(cells);
    int32_t route = weave(x, cells);
    for (int i = 0; i < 6; ++i) out[i] = cells[i];
    out[6] = route;
    return route == -34 ? -1 : cells[1] - cells[4];
}

#define BRIDGE_WIDTH 7
#include "driver.h"
