/* Fixed local reference driver for the bundled bridge fixtures. */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (int i = 1; i < argc; ++i) {
        char *end;
        errno = 0;
        intmax_t input = strtoimax(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || input < INT32_MIN || input > INT32_MAX)
            return 2;

        int32_t fields[BRIDGE_WIDTH] = {0};
        int32_t result = fixture_entry((int32_t)input, fields);
        printf("[%" PRIdMAX, input);
        for (int j = 0; j < BRIDGE_WIDTH; ++j) printf(",%" PRId32, fields[j]);
        printf(",%" PRId32 "]\n", result);
    }
    return ferror(stdout) ? 3 : 0;
}
