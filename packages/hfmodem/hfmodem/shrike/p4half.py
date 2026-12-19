# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline 308-input BPSK rate-1/2 normal-LONG codec."""
import numpy as np

from . import p4c2generated, p4coding, p4decode, p4frame, p4longrates, p4longtx, placement, spec

# WHY: This is not a published speed level; it is kept deliberately.
INPUT_BYTES, DATA_BYTES, NET_BYTES, SYSTEMATIC = 308, 307, 310, 2484


def component_permutation():
    return p4c2generated.permutation(SYSTEMATIC)


def header(override=False):
    return p4longtx.transition_header(10 if override else 13)


def coded_bits(field):
    return p4longtx.encode_field_bits(field, NET_BYTES, 1, component_permutation(), '1/2')


def modulate(coded):
    return p4longtx.modulate(coded)


def demap(symbols, noise):
    return p4longrates.demap(symbols, noise, 6)


def decode_fields(fields, iterations=8):
    fields = p4longrates._real_array(fields, 4968)
    iterations = p4longrates._iterations(iterations)
    order = component_permutation()
    systematic = fields[:SYSTEMATIC]
    c1, c2, prior = np.zeros((3, SYSTEMATIC))
    c1[::2], c2[1::2] = fields[SYSTEMATIC:SYSTEMATIC*3//2], fields[SYSTEMATIC*3//2:]
    for _ in range(iterations):
        first = p4decode.component_decode(systematic, c1, prior, initial_state=0, end_state=0)
        second = p4decode.component_decode(systematic[order], c2,
                                          first.extrinsic[order], initial_state=0)
        prior[order] = second.extrinsic
        bits = np.empty(SYSTEMATIC, dtype=np.uint8)
        bits[order] = second.posterior < -1e-9
        wire = np.packbits(bits[:8*NET_BYTES], bitorder='little').tobytes()
        frame = p4frame.decode_field(wire, data_bytes=DATA_BYTES)
        if (frame is not None and not bits[8*NET_BYTES] and
                p4coding.rsc_encode(bits, initial_state=(0, 0, 0)).final_state == (0, 0, 0)):
            return frame
    return None


def decode_equalized(symbols, noise, iterations=8):
    return decode_fields(demap(symbols, noise), iterations)


def decode_body(baseband, *, first_training_start, frequency_offset=0., iterations=8):
    observed = p4longrates.observe_body(baseband, first_training_start=first_training_start,
                                       frequency_offset=frequency_offset)
    if observed is None:
        return None
    return decode_equalized(observed.symbols, max(observed.noise(6), 1e-12), iterations)


def long_packet(payload, status, fs=spec.SAMPLE_RATE, *, override=False):
    info = placement.field_info(payload, DATA_BYTES, status)
    wire = p4frame.encode_field(info[:-1], p4frame.Status.from_byte(info[-1]))
    symbols = np.r_[header(override), p4longtx.trained_body(modulate(coded_bits(wire)))]
    return p4longtx.render_symbols(symbols, fs)
