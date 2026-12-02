// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// POSIX barriers for macOS, which omits them; force-included into the upstream build there only.
#ifndef KESTREL_OPENNMS_BARRIER_H
#define KESTREL_OPENNMS_BARRIER_H

#include <pthread.h>

#define PTHREAD_BARRIER_SERIAL_THREAD (-1)

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    unsigned count, waiting, generation;
} pthread_barrier_t;

static inline int pthread_barrier_init(pthread_barrier_t *b, const void *attr, unsigned count) {
    (void) attr;
    b->count = count;
    b->waiting = b->generation = 0;
    pthread_mutex_init(&b->mutex, NULL);
    return pthread_cond_init(&b->cond, NULL);
}

static inline int pthread_barrier_wait(pthread_barrier_t *b) {
    pthread_mutex_lock(&b->mutex);
    unsigned generation = b->generation;
    if (++b->waiting == b->count) {
        b->waiting = 0;
        b->generation++;
        pthread_cond_broadcast(&b->cond);
        pthread_mutex_unlock(&b->mutex);
        return PTHREAD_BARRIER_SERIAL_THREAD;
    }
    while (generation == b->generation)
        pthread_cond_wait(&b->cond, &b->mutex);
    pthread_mutex_unlock(&b->mutex);
    return 0;
}

static inline int pthread_barrier_destroy(pthread_barrier_t *b) {
    pthread_cond_destroy(&b->cond);
    return pthread_mutex_destroy(&b->mutex);
}

#endif
