// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// An audio port with no drivers: the adapter moves samples itself. Upstream's example port needs C11 <threads.h>,
// which macOS lacks.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>

#include "opennmsmodem_port_audio.h"

void opennmsmodem_port_audio_init(const opennmsmodem_audio_host *host) {
    (void) host;
}

size_t opennmsmodem_port_audio_drivers(const opennmsmodem_audio_driver *const **list) {
    *list = NULL;
    return 0;
}

uint64_t opennmsmodem_port_audio_clock_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t) t.tv_sec * 1000000000u + (uint64_t) t.tv_nsec;
}

void opennmsmodem_port_audio_sleep_until_ns(uint64_t t) {
    uint64_t now = opennmsmodem_port_audio_clock_ns();
    if (t > now) {
        struct timespec d = {(time_t) ((t - now) / 1000000000u), (long) ((t - now) % 1000000000u)};
        nanosleep(&d, NULL);
    }
}

opennmsmodem_recorder *opennmsmodem_recorder_open(const char *path, char *err) {
    (void) path;
    snprintf(err, OPENNMSMODEM_AUDIO_ERR, "the offline adapter does not record");
    return NULL;
}

void opennmsmodem_recorder_push(opennmsmodem_recorder *r, const double *rx, const double *tx, size_t n, uint8_t flags) {
    (void) r, (void) rx, (void) tx, (void) n, (void) flags;
}

void opennmsmodem_recorder_close(opennmsmodem_recorder *r) {
    (void) r;
}
