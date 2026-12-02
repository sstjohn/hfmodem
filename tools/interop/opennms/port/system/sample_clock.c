// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
#include <stdatomic.h>

#include "sample_clock.h"

static _Atomic int64_t samples;

void kestrel_sample_clock_advance(int64_t n) {
    samples += n;
}

int64_t opennmsmodem_system_mono_ns(void) {
    return samples * 1000000000LL / 48000;
}
