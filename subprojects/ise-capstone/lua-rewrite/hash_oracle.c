#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lobject.h"
#include "lstring.h"

static uint32_t reference(const unsigned char *data, size_t len, uint32_t seed) {
    uint32_t h = seed ^ (uint32_t)len;
    while (len) {
        const uint32_t byte = data[--len];
        h = h ^ (h * 32u + h / 4u + byte);
    }
    return h;
}

int main(void) {
    const size_t sizes[] = {41, 42, 43, 44, 45, 46, 47, 48, 49, 63, 65, 257, 4099};
    uint32_t seed = 0x7641b13du;
    unsigned checked = 0;
    for (unsigned s = 0; s < sizeof sizes / sizeof sizes[0]; ++s) {
        const size_t len = sizes[s], bytes = offsetof(TString, contents) + len + 1;
        TString *ts = malloc(bytes), *expected = malloc(bytes);
        if (!ts || !expected) return 2;
        for (unsigned trial = 0; trial < 64; ++trial) {
            memset(ts, 0, bytes);
            ts->tt = LUA_VLNGSTR;
            ts->u.lnglen = len;
            ts->hash = seed;
            for (size_t i = 0; i < len; ++i) {
                seed = seed * 1664525u + 1013904223u;
                ((unsigned char *)ts->contents)[i] = seed >> 24;
            }
            memcpy(expected, ts, bytes);
            expected->hash = reference((unsigned char *)ts->contents, len, ts->hash);
            expected->extra = 1;
            for (unsigned check = 0; check < 2; ++check) {
                if (luaS_hashlongstr(ts) != expected->hash || memcmp(ts, expected, bytes)) {
                    fprintf(stderr, "Hash/state differs at len=%zu trial=%u cache=%u\n", len, trial, check);
                    return 1;
                }
                ++checked;
            }
        }
        free(ts);
        free(expected);
    }
    printf("%u oracle checks\n", checked);
    return 0;
}
