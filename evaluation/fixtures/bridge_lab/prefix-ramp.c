#include <stdint.h>

struct ramp {
    int32_t cells[4];
    int32_t sum;
};

static __attribute__((noipa)) void fill_ramp(int32_t x, struct ramp *ramp) {
    int32_t running = x;
    int32_t step = x < 0 ? -1 : 1;
    ramp->sum = 0;
    for (int i = 0; i < 4; ++i) {
        running += (i + 1) * step;
        ramp->cells[i] = running;
        ramp->sum += running;
    }
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    if (x < -100 || x > 100) return -34;
    struct ramp ramp;
    fill_ramp(x, &ramp);
    for (int i = 0; i < 4; ++i) out[i] = ramp.cells[i];
    out[4] = ramp.sum;
    return ramp.cells[3] - ramp.cells[0];
}

#define BRIDGE_WIDTH 5
#include "driver.h"
