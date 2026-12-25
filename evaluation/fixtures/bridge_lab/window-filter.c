#include <stdint.h>

struct window {
    int32_t used;
    int32_t items[5];
};

static __attribute__((noipa)) void init_window(volatile struct window *window) {
    window->used = 0;
    window->items[0] = -7;
    window->items[1] = 3;
    window->items[2] = -1;
    window->items[3] = 6;
    window->items[4] = 0;
}

static __attribute__((noipa)) int32_t compact_window(struct window *window, int32_t count) {
    if (count < 0 || count > 5) return -22;
    for (int i = 0; i < count; ++i) {
        int32_t value = window->items[i];
        if (value > 0) window->items[window->used++] = value + count;
    }
    return window->used;
}

static __attribute__((noipa)) int32_t fixture_entry(int32_t x, int32_t *out) {
    struct window window;
    init_window(&window);
    int32_t status = compact_window(&window, x);
    for (int i = 0; i < 5; ++i) out[i] = window.items[i];
    out[5] = window.used;
    out[6] = status;
    return status < 0 ? -1 : 0;
}

#define BRIDGE_WIDTH 7
#include "driver.h"
