/* SPDX-License-Identifier: AGPL-3.0-only */
/* SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) */

/* S-random interleavers: a column walk stirred by random exchanges, each kept
 * only if the values it moves land at least S away from all their new neighbors.
 *
 *     s_random SEED LIMIT N S EXCHANGES [N S EXCHANGES ...]
 *
 * The tables of one session share a random stream, so each depends on those
 * before it. The last is printed, one value a line, with a JSON record of every
 * table on stderr. LIMIT bounds the proposals for each; 0 leaves them unbounded. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* L'Ecuyer's combined congruential generator (1988) behind a Bays-Durham shuffle (1976). */
enum { M1 = 2147483563, M2 = 2147483399, A1 = 40014, A2 = 40692, SLOTS = 32, WARM_UP = 8 };

static uint64_t first, second;
static int64_t slot[SLOTS], output;

static int draw(int n)
{
    int64_t *s = &slot[output / (1 + (M1 - 1) / SLOTS)];
    first = first * A1 % M1;
    second = second * A2 % M2;
    output = *s - (int64_t)second;
    *s = (int64_t)first;
    if (output < 1)
        output += M1 - 1;
    double u = 1.0 / M1 * (double)output;
    return (int)(n * (u < 1 - 1.2e-7 ? u : 1 - 1.2e-7));
}

static void start(uint64_t seed)
{
    first = second = seed ? seed : 1;
    for (int k = SLOTS + WARM_UP; k-- > 0;) {
        first = first * A1 % M1;
        if (k < SLOTS)
            slot[k] = (int64_t)first;
    }
    output = slot[0];
    draw(1);
}

static void walk(uint16_t *table, int n)
{
    int stride = 1;
    while ((stride + 1) * (stride + 1) <= n)
        stride++;
    for (int column = 0; column < stride; column++)
        for (int v = column; v < n; v += stride)
            *table++ = (uint16_t)v;
}

/* Whether value sits within s of any entry in the 2s positions around p. Reading
 * the whole window, in 16-bit lanes that wrap, lets the compiler vectorize it;
 * n + s <= 65536 keeps a wrapped difference from looking small. */
static bool fits(const uint16_t *table, int n, int s, int p, int value)
{
    int end = p + s < n ? p + s : n;
    uint16_t base = (uint16_t)(value - s + 1), width = (uint16_t)(2 * s - 1), close = 0;
    for (int q = p > s ? p - s : 0; q < end; q++)
        close |= (uint16_t)(table[q] - base) < width;
    return !close;
}

int main(int argc, char **argv)
{
    static uint16_t table[65536];
    int n = 0;
    if (argc < 6 || argc % 3) {
        fprintf(stderr, "usage: s_random SEED LIMIT N S EXCHANGES [N S EXCHANGES ...]\n");
        return 2;
    }
    start(strtoull(argv[1], NULL, 10));
    uint64_t limit = strtoull(argv[2], NULL, 10);
    for (char **call = argv + 3; *call; call += 3) {
        int s = atoi(call[1]), wanted = atoi(call[2]), swaps = 0;
        uint64_t pairs = 0;
        n = atoi(call[0]);
        if (s < 1 || s > n || n + s > 65536 || wanted < 0) {
            fprintf(stderr, "need 1 <= S <= N, N + S <= 65536 and EXCHANGES >= 0\n");
            return 2;
        }
        walk(table, n);
        while (swaps < wanted && (!limit || pairs < limit)) {
            int i = draw(n), j = draw(n);
            uint16_t a = table[i], b = table[j];
            pairs++;
            if (i != j && fits(table, n, s, i, b) && fits(table, n, s, j, a)) {
                table[i] = b;
                table[j] = a;
                swaps++;
            }
        }
        bool complete = swaps == wanted;
        fprintf(stderr, "{\"status\": \"%s\", \"n\": %d, \"s\": %d, \"swaps\": %d, \"pairs\": %" PRIu64 "}\n",
                complete ? "complete" : "incomplete_cap", n, s, swaps, pairs);
        if (!complete)
            return 3;
    }
    for (int i = 0; i < n; i++)
        printf("%d\n", table[i]);
    return 0;
}
