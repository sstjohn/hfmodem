// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Binary64 information transfer for the Ion HF protograph search.
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static double j[8001];

EXPORT double information(double s) {
    double mu = s*s/2, h = 24*s/2000, start = mu - 12*s;
    double normal = s * sqrt(2 * 0x1.921fb54442d18p+1);
    double sum = 0;
    for (int i = 0; i <= 2000; ++i) {
        double x = start + i*h, d = x - mu;
        double density = exp(-d*d/(2*s*s)) / normal;
        double g = (log1p(exp(-fabs(x))) + (x > 0 ? 0 : -x)) / log(2.);
        int w = i == 0 || i == 2000 ? 1 : i % 2 ? 4 : 2;
        sum += w * density * g;
    }
    return 1 - (h/3)*sum;
}

// Inverse indices at the knots of 1-J give a starting interval for
// interpolation. The search below checks both ends against J itself.
static double inverse[8001];

EXPORT void prepare(void) {
    for (int i = 1; i <= 8000; ++i) {
        double v = information(i*.005);
        j[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    int k = 1;
    for (int i = 8000; i >= 0; --i) {
        double p = 1-j[i];
        while (j[k] < p) ++k;
        inverse[i] = (k-1) + (p-j[k-1])/(j[k]-j[k-1]);
    }
}

static inline double interpolate(const double *table, int i, double f) {
    return (1-f)*table[i] + f*table[i+1];
}

static inline double message_term(double variance) {
    if (variance <= 0) return 1600;
    double x = sqrt(variance)/.005;
    int i = (int)x;
    if (i >= 8000) return 0;
    double f = x-i, p = 1-interpolate(j, i, f);
    if (p >= 1) return 1600;
    int k = 1 + (int)interpolate(inverse, i, f);
    while (k > 1 && j[k-1] >= p) --k;
    while (j[k] < p) ++k;
    double s = .005*((k-1) + (p-j[k-1])/(j[k]-j[k-1]));
    return s*s;
}

// Each message is stored as its contribution to the next variance sum.
// The column totals at the end of a round also start the next round.
// gaps keeps the caller's closest success and stall decisions.
EXPORT int decide(int rows, int edges, const uint8_t *row, const uint8_t *col, double variance,
                  double *gaps) {
    double message[73 + 46*6] = {0}, channel[66] = {0}, total[66];
    for (int c = 2; c < 16 + rows; ++c) channel[c] = variance;
    memcpy(total, channel, sizeof total);
    double previous = -1;
    int stalls = 0;
    for (int step = 0; step < 400; ++step) {
        double check[50] = {0};
        for (int e = 0; e < edges; ++e) {
            double v = total[col[e]] - message[e];
            message[e] = message_term(v);
            check[row[e]] += message[e];
        }
        memcpy(total, channel, sizeof total);
        for (int e = 0; e < edges; ++e) {
            double v = check[row[e]] - message[e];
            message[e] = message_term(v);
            total[col[e]] += message[e];
        }
        double least = 1;
        for (int c = 0; c < 16 + rows; ++c) {
            double x = sqrt(total[c])/.005;
            int i = (int)x;
            double p = i >= 8000 ? 1 : interpolate(j, i, x-i);
            if (p < least) least = p;
        }
        double gap = fabs(least - (1-1e-6));
        if (gap < gaps[0]) gaps[0] = gap;
        if (least > 1-1e-6) return 1;
        double change = least - previous;
        gap = fabs(change - 1e-9);
        if (gap < gaps[1]) gaps[1] = gap;
        stalls = change < 1e-9 ? stalls+1 : 0;
        if (stalls > 20) return 0;
        previous = least;
    }
    return 0;
}
