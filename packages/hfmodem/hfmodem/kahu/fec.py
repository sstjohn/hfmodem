# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF's binary and GF(32) codes."""
from collections import deque
from functools import lru_cache

import numpy as np

from . import draft
from .tables import PARITY, load as tables

_NORM = .8


class BinaryCode:
    def __init__(self, lift=90):
        self.lift = lift
        source = tables()
        shifts = source[f'SHIFT_{lift}']
        self.rows = [list(zip(columns, offsets, strict=True)) + list(parity)
                     for columns, offsets, parity in zip(source['BASE'], shifts, PARITY, strict=True)]
        turn = np.arange(lift)
        self.checks = [np.array([column * lift + (turn + shift) % lift for column, shift in row])
                       for row in self.rows]

    def _sum(self, word, row, excluded=()):
        out = np.zeros(self.lift, np.uint8)
        for column, shift in self.rows[row]:
            if column not in excluded:
                out ^= np.roll(word[column], -shift)
        return out

    def encode_word(self, information):
        information = np.asarray(information, np.uint8)
        if information.size != 16 * self.lift:
            raise ValueError(f'need {16 * self.lift} information bits')
        word = np.zeros((66, self.lift), np.uint8)
        word[:16] = information.reshape(16, self.lift)
        lam = [self._sum(word, row, range(16, 66)) for row in range(4)]
        word[16] = lam[0] ^ lam[1] ^ lam[2] ^ lam[3]
        word[17] = lam[0] ^ np.roll(word[16], -1)
        word[18] = lam[1] ^ word[16] ^ word[17]
        word[19] = lam[2] ^ word[18]
        for row in range(4, 50):
            word[16 + row] = self._sum(word, row, (16 + row,))
        return word.ravel()

    def encode(self, information, rate='1/4'):
        sent = draft.CODED_BITS[rate] if self.lift == 90 else 1024
        return self.encode_word(information).reshape(66, self.lift)[2:].ravel()[:sent]

    def decode(self, llr, iterations=50):
        llr = np.asarray(llr, float)
        belief = np.zeros(66 * self.lift)
        belief[:2 * self.lift] = 0
        belief[2 * self.lift:2 * self.lift + len(llr)] = llr
        active = min(50, max(4, ((len(llr) + self.lift - 1) // self.lift) - 14))
        messages = [np.zeros(check.shape) for check in self.checks[:active]]
        columns = np.arange(self.lift)
        for _ in range(iterations):
            for number, check in enumerate(self.checks[:active]):
                extrinsic = belief[check] - messages[number]
                size = np.abs(extrinsic)
                least = size.argmin(0)
                first = size[least, columns]
                size[least, columns] = np.inf
                sign = np.where(extrinsic < 0, -1., 1.)
                update = np.broadcast_to(first, size.shape).copy()
                update[least, columns] = size.min(0)
                update *= _NORM * sign * sign.prod(0)
                messages[number] = update
                belief[check] = extrinsic + update
            hard = belief < 0
            if not any(np.logical_xor.reduce(hard[check], axis=0).any()
                       for check in self.checks[:active]):
                return hard[:16 * self.lift].astype(np.uint8)
        return None


@lru_cache(maxsize=None)
def binary_code(lift=90):
    return BinaryCode(lift)


def harq_span(sent, rate):
    length = draft.CODED_BITS[rate]
    if sent >= 5760:
        return sent % 5760, length
    boundary = next(end for end in (1728, 1920, 2160, 2880, 4320, 5760) if end > sent)
    return sent, boundary - sent


def gf_mul(a, b):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & 32:
            a ^= 0x25
    return out


_GF_INV = np.array([0] + [next(b for b in range(1, 32) if gf_mul(a, b) == 1) for a in range(1, 32)])
_GF_MUL = np.array([[gf_mul(a, b) for b in range(32)] for a in range(32)], np.uint8)
_GF_XOR = np.arange(32)[:, None] ^ np.arange(32)[None, :]
_WALSH = np.array([
    [1 if (row & column).bit_count() % 2 == 0 else -1 for column in range(32)]
    for row in range(32)
], float)


def _check_distances(variable, edges, checks):
    distances = [-1] * len(checks)
    discovered = []
    queue = deque([(True, variable, 0)])
    seen_variables = {variable}
    while queue:
        is_variable, node, distance = queue.popleft()
        if is_variable:
            for check in edges[node]:
                if distances[check] < 0:
                    distances[check] = distance + 1
                    discovered.append(check)
                    queue.append((False, check, distance + 1))
        else:
            for other in checks[node]:
                if other not in seen_variables:
                    seen_variables.add(other)
                    queue.append((True, other, distance + 1))
    return distances, discovered


@lru_cache(maxsize=None)
def gf_graph(rate):
    sizes = {'1/4': (205, 153, 20, 6), '1/3': (156, 104, 16, 5),
             '1/2': (104, 52, 12, 4), '2/3': (78, 26, 12, 3)}
    count, check_count, heavy, heavy_degree = sizes[rate]
    degrees = [heavy_degree if variable < heavy else 2 for variable in range(count)]
    order = sorted(range(count), key=lambda variable: (degrees[variable], variable))
    edges = [[] for _ in range(count)]
    checks = [[] for _ in range(check_count)]
    rng = draft.SplitMix(0x4E424C445043)
    for variable in order:
        for number in range(degrees[variable]):
            if number == 0:
                candidates = [check for check in range(check_count) if check not in edges[variable]]
            else:
                distances, discovered = _check_distances(variable, edges, checks)
                candidates = [check for check, distance in enumerate(distances) if distance < 0]
                if not candidates:
                    newest = max(distances)
                    candidates = [check for check in discovered
                                  if distances[check] == newest and check not in edges[variable]]
                    if not candidates:
                        candidates = [check for check in range(check_count)
                                      if check not in edges[variable]]
            minimum = min(len(checks[check]) for check in candidates)
            candidates = [check for check in candidates if len(checks[check]) == minimum]
            check = candidates[rng.next() % len(candidates)]
            edges[variable].append(check)
            checks[check].append(variable)
    coefficients = [[] for _ in range(check_count)]
    for check, variables in enumerate(checks):
        coefficients[check] = [1 + rng.next() % 31 for _ in variables]
    return checks, coefficients


def _rref(rate):
    checks, coefficients = gf_graph(rate)
    count = max(max(row) for row in checks) + 1
    matrix = np.zeros((len(checks), count), np.uint8)
    for row, (variables, values) in enumerate(zip(checks, coefficients)):
        matrix[row, variables] = values
    pivots = []
    row = 0
    for column in range(count - 1, -1, -1):
        pivot = next((at for at in range(row, len(matrix)) if matrix[at, column]), None)
        if pivot is None:
            continue
        matrix[[row, pivot]] = matrix[[pivot, row]]
        inverse = _GF_INV[matrix[row, column]]
        matrix[row] = np.fromiter((gf_mul(int(value), int(inverse)) for value in matrix[row]), np.uint8)
        for other in range(len(matrix)):
            factor = matrix[other, column]
            if other != row and factor:
                matrix[other] ^= np.fromiter((gf_mul(int(value), int(factor)) for value in matrix[row]), np.uint8)
        pivots.append(column)
        row += 1
        if row == len(matrix):
            break
    return matrix, tuple(pivots)


@lru_cache(maxsize=None)
def _gf_code(rate):
    return _rref(rate)


def gf_encode(information, rate):
    information = np.asarray(information, np.uint8)
    if information.size != 52:
        raise ValueError('need 52 GF(32) information symbols')
    matrix, pivots = _gf_code(rate)
    word = np.zeros(matrix.shape[1], np.uint8)
    free = [column for column in range(matrix.shape[1]) if column not in pivots]
    word[free[:52]] = information
    for row, pivot in enumerate(pivots):
        value = 0
        for column in free:
            value ^= gf_mul(int(matrix[row, column]), int(word[column]))
        word[pivot] = value
    return word


def gf_decode_hard(word, rate, iterations=30):
    word = np.asarray(word, np.uint8).copy()
    checks, coefficients = gf_graph(rate)
    attached = [[] for _ in range(len(word))]
    for check, (variables, values) in enumerate(zip(checks, coefficients)):
        for variable, coefficient in zip(variables, values):
            attached[variable].append((check, coefficient))
    for _ in range(iterations):
        proposals = [[] for _ in range(len(word))]
        clean = True
        for check, (variables, values) in enumerate(zip(checks, coefficients)):
            syndrome = 0
            for variable, coefficient in zip(variables, values):
                syndrome ^= gf_mul(int(word[variable]), coefficient)
            if syndrome:
                clean = False
                for variable, coefficient in zip(variables, values):
                    correction = gf_mul(syndrome, int(_GF_INV[coefficient]))
                    proposals[variable].append(int(word[variable]) ^ correction)
        if clean:
            break
        changes = []
        for variable, choices in enumerate(proposals):
            if not choices:
                continue
            values, counts = np.unique(choices, return_counts=True)
            best = int(counts.argmax())
            if counts[best] * 2 > len(attached[variable]):
                changes.append((variable, int(values[best])))
        if not changes:
            return None
        for variable, value in changes:
            word[variable] = value
    else:
        return None
    matrix, pivots = _gf_code(rate)
    free = [column for column in range(len(word)) if column not in pivots]
    return word[free[:52]]


def _min_sum(left, right):
    return np.min(left[:, None] + right[_GF_XOR], axis=0)


def _sum_product(left, right):
    out = _WALSH @ ((_WALSH @ left) * (_WALSH @ right)) / 32
    out = np.maximum(out, 0)
    return out / max(out.sum(), 1e-300)


def gf_decode_soft(log_likelihood, rate, iterations=30):
    """Decode symbol log-likelihoods with non-binary sum-product belief propagation."""
    likelihood = np.asarray(log_likelihood, float)
    if likelihood.shape != (draft.GF_SYMBOLS[rate], 32):
        raise ValueError(f'need {draft.GF_SYMBOLS[rate]} by 32 symbol likelihoods')
    channel = np.exp(np.clip(likelihood - likelihood.max(1, keepdims=True), -60, 0))
    channel /= channel.sum(1, keepdims=True)
    checks, coefficients = gf_graph(rate)
    attached = [[] for _ in range(len(channel))]
    messages = []
    for check, (variables, values) in enumerate(zip(checks, coefficients)):
        messages.append(np.full((len(variables), 32), 1 / 32))
        for edge, variable in enumerate(variables):
            attached[variable].append((check, edge))
    for _ in range(iterations):
        beliefs = channel.copy()
        for variable, edges in enumerate(attached):
            for check, edge in edges:
                beliefs[variable] *= messages[check][edge]
            beliefs[variable] /= max(beliefs[variable].sum(), 1e-300)
        hard = beliefs.argmax(1).astype(np.uint8)
        if all(np.bitwise_xor.reduce(_GF_MUL[np.asarray(values), hard[variables]]) == 0
               for variables, values in zip(checks, coefficients)):
            matrix, pivots = _gf_code(rate)
            free = [column for column in range(len(hard)) if column not in pivots]
            return hard[free[:52]]
        for check, (variables, values) in enumerate(zip(checks, coefficients)):
            incoming = []
            for edge, (variable, coefficient) in enumerate(zip(variables, values)):
                own = beliefs[variable] / np.maximum(messages[check][edge], 1e-300)
                own /= max(own.sum(), 1e-300)
                inverse = int(_GF_INV[coefficient])
                incoming.append(own[_GF_MUL[inverse]])
            prefix = [np.r_[1., np.zeros(31)]]
            for one in incoming:
                prefix.append(_sum_product(prefix[-1], one))
            suffix = [None] * (len(incoming) + 1)
            suffix[-1] = prefix[0]
            for edge in range(len(incoming) - 1, -1, -1):
                suffix[edge] = _sum_product(incoming[edge], suffix[edge + 1])
            for edge, coefficient in enumerate(values):
                out = _sum_product(prefix[edge], suffix[edge + 1])
                out = out[_GF_MUL[coefficient]]
                messages[check][edge] = out / max(out.sum(), 1e-300)
    return None


def gf_decode_min_sum(log_likelihood, rate, iterations=30):
    likelihood = np.asarray(log_likelihood, float)
    channel = likelihood.max(1, keepdims=True) - likelihood
    checks, coefficients = gf_graph(rate)
    attached = [[] for _ in range(len(channel))]
    messages = []
    for check, variables in enumerate(checks):
        messages.append(np.zeros((len(variables), 32)))
        for edge, variable in enumerate(variables):
            attached[variable].append((check, edge))
    for _ in range(iterations):
        beliefs = channel.copy()
        for variable, edges in enumerate(attached):
            for check, edge in edges:
                beliefs[variable] += messages[check][edge]
        hard = beliefs.argmin(1).astype(np.uint8)
        if all(np.bitwise_xor.reduce(_GF_MUL[np.asarray(values), hard[variables]]) == 0
               for variables, values in zip(checks, coefficients)):
            matrix, pivots = _gf_code(rate)
            free = [column for column in range(len(hard)) if column not in pivots]
            return hard[free[:52]]
        for check, (variables, values) in enumerate(zip(checks, coefficients)):
            incoming = []
            for edge, (variable, coefficient) in enumerate(zip(variables, values)):
                own = beliefs[variable] - messages[check][edge]
                incoming.append(own[_GF_MUL[int(_GF_INV[coefficient])]])
            prefix = [np.r_[0., np.full(31, np.inf)]]
            for one in incoming:
                prefix.append(_min_sum(prefix[-1], one))
            suffix = [None] * (len(incoming) + 1)
            suffix[-1] = prefix[0]
            for edge in range(len(incoming) - 1, -1, -1):
                suffix[edge] = _min_sum(incoming[edge], suffix[edge + 1])
            for edge, coefficient in enumerate(values):
                out = _min_sum(prefix[edge], suffix[edge + 1])[_GF_MUL[coefficient]]
                messages[check][edge] = _NORM * (out - out.min())
    return None


def frame_symbols(frame):
    bits = np.unpackbits(np.frombuffer(frame, np.uint8))
    if len(bits) != 256:
        raise ValueError('MFSK frames are 32 bytes')
    placed = np.zeros(260, np.uint8)
    placed[(53 * np.arange(256)) % 260] = bits
    return (placed.reshape(-1, 5) @ (1 << np.arange(5)[::-1])).astype(np.uint8)


def symbols_frame(symbols):
    placed = ((np.asarray(symbols, np.uint8)[:, None] >> np.arange(5)[::-1]) & 1).ravel()
    bits = placed[(53 * np.arange(256)) % 260]
    return np.packbits(bits).tobytes()
