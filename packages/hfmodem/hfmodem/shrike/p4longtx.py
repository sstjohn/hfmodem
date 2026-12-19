# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-4 normal-mode LONG SL5--10 transmitter, on the 3.75 s cycle.

SL6--10 use the December 15 higher-profile specification: rate 5/6,
profile-specific padding, generated direct-gather permutations, constructive
PSK/QAM labels and transition roots 14/15/16/11/7. Every profile transmits
4968 data symbols; a repeat/override selects transition root 10.
The following recorded derivation concerns SL5 specifically.

The long counterpart of `p4shorttx`, and the same chain end to end. Section 5
orders the field -- 203 payload bytes, status, CRC-16 -- and `p4frame` whitens
it. Section 7's two K=4 components are `p4coding`; section 8.1's 1/3 keeps both
parity fields whole, so `p4coding.puncture` never runs here either. Section 6.4
lays twenty-four 207-symbol data blocks behind twenty-four trainings and closes
with a twenty-fifth, which `p4normal` constructs. Section 10 shapes every chip
with the 129-tap pulse on the 1500 Hz centre, and `p4long` reads it back.

What the two CRC-valid Dragon long frames in
`tests/shrike/fixtures/sigidwiki/p4-long` say about the parts the document
leaves open:

THE TAIL. Section 3 charges 1656 systematic bits for a 206-byte field's 1648,
and the eight are spent exactly as the short packet's eight are: five zero
bits, then the three `rsc_terminate` returns for the state those 1653 leave the
first component in. Both frames' turbo decoders return those eight bits
unconstrained and both return what this packing predicts. Both components start
from zero -- unique over all 64 pairs of initial states, 276 and 283 parity
disagreements against 1034 and 1056 for the runners-up -- and the second, which
reads the permuted 1656, is not terminated; it ends in (1,1,1) and (0,0,0).

THE PERMUTATION. C2 reads the 1656-entry table `p4long.component_permutation`
returns, and the body rides the 4968-entry symbol interleaver `tablegen` builds
from the published 11.6 recurrence.

WHAT SAYS THE CHAIN RUNS FORWARD. Re-encoding each recorded frame from its own
decoded bytes puts the parity fields 129 and 147 bits (the second frame: 144
and 139) from that recording's raw decisions -- the rate its systematic field
already carries, 104 and 147, so the distance is the channel and not the model.
Every wrong reading of the same chain lands at chance, 1656/2: C2 without its
input permutation 804 and 845, the two components swapped 800 and 862, initial
state (1,0,0) 918 and 896, the symbol interleaver omitted 790 to 857, and the
eight extra bits taken as plain zeros instead of five-plus-termination 659 and
639 -- that last one costs C1 nothing, which is why C2 is what settles it.

THE HEADER. A 160-chip header contains twenty eight-chip blocks under a
cubic phase walk, with one root for a new packet and another for a repeat.
The first training remains at baseband sample 2548. Header impulses begin
twelve samples before the packet reference; shaping trims those twelve
leading samples. Stock acceptance remains untested on air.

The fill behind a short payload is `spec.field_fill`'s, PACTOR-3's measured
convention carried over as it is for the chirp; no P4 source framing
underwrites it.

Body coding provenance: `tests/shrike/sigidwiki-p4-long.md`.
"""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from . import p4coding, p4frame, p4long, p4longrates, p4normal, p4rx, p4short, placement, spec, tablegen

LAYOUT = p4long.LAYOUT
"""6.4's normal long: twenty-four 207-symbol data blocks, each behind its own
32-symbol training, and a twenty-fifth training to close. 5768 symbols."""

NET_BYTES = p4long.NET_BYTES

SYSTEMATIC_BITS = p4long.SYSTEMATIC_BITS

PAD_BITS = SYSTEMATIC_BITS - 8 * NET_BYTES - 3

INITIAL_STATE = (0, 0, 0)

HEADER_CHIPS = 160
HEADER_SAMPLES = p4short.GEOM

PULSE_S = (p4rx.RRC_TAPS.size - 1) / p4rx.SAMPLE_RATE

EMISSION_S = HEADER_SAMPLES / p4rx.SAMPLE_RATE + (LAYOUT.total_symbols - 1) / p4rx.CHIP_RATE + PULSE_S


def header(repeat: bool, speedlevel: int = 5) -> np.ndarray:
    """Twenty eight-chip blocks, rotated by the accumulated cubic phase walk.

    Summing transition steps pi*q*j*(j+1)/19 gives
    2*pi*q*(n**3-n)/(6*19). Thus step roots q=6 and q=10 are
    cubic roots r=1 and r=8 modulo 19 (6*8 == 10 mod 19).
    """
    root = 6 if speedlevel == 5 else (14, 15, 16, 11, 7)[p4longrates.geometry(speedlevel).speedlevel - 6]
    return transition_header(10 if repeat else root)


def transition_header(root: int) -> np.ndarray:
    """160-chip normal header from its transition root (not cubic coefficient)."""
    k = np.arange(8)
    low, middle, high = k & 1, (k >> 1) & 1, (k >> 2) & 1
    quarters = (2*(low+high) + 3*low*middle + 2*low*high) % 4
    spread = np.array([1, 1j, -1, -1j])[quarters]
    j = np.arange(19)
    phase = np.r_[0, np.cumsum(root*j*(j+1))] % 38
    return (np.exp(1j*np.pi*phase/19)[:, None] * spread).ravel()


HEADER = header(False)
HEADER_REPEAT = header(True)

_SYMBOL_ORDER = tablegen.INTERLEAVERS["0xb81c0_4968"]()


def coded_bits(field: bytes, speedlevel: int = 5) -> np.ndarray:
    """Whitened complete net field to serialized systematic, C1, C2 bits."""
    if speedlevel == 5:
        return encode_field_bits(field, NET_BYTES, PAD_BITS, p4long.component_permutation(), '1/3')
    g = p4longrates.geometry(speedlevel)
    return encode_field_bits(field, g.net_bytes, g.padding,
                             p4longrates.component_permutation(speedlevel), '5/6')


def encode_field_bits(field, net_bytes, padding, order, rate):
    if len(field) != net_bytes:
        raise ValueError('wrong complete net field length')
    bits = np.unpackbits(np.frombuffer(field, np.uint8), bitorder="little")
    padded = np.concatenate([bits, np.zeros(padding, np.uint8)])
    tail = p4coding.rsc_terminate(
        p4coding.rsc_encode(padded, initial_state=INITIAL_STATE).final_state)
    systematic = np.concatenate([padded, np.array(tail.systematic, np.uint8)])
    fields = p4coding.puncture(systematic,
        p4coding.rsc_encode(systematic, initial_state=INITIAL_STATE).parity,
        p4coding.rsc_encode(systematic[order], initial_state=INITIAL_STATE).parity, rate=rate)
    return np.asarray(fields.serialized, dtype=np.uint8)


def modulate(coded: np.ndarray, speedlevel: int = 5) -> np.ndarray:
    """MSB-first labels mapped and interleaved into 4968 on-air data symbols."""
    width = 1 if speedlevel == 5 else p4longrates.geometry(speedlevel).width
    bits = np.asarray(coded)
    if bits.shape != (4968 * width,) or np.any((bits != 0) & (bits != 1)):
        raise ValueError('wrong coded bit shape or nonbinary input')
    points = np.array([1., -1.]) if speedlevel == 5 else p4longrates.constellation(speedlevel)
    labels = bits.reshape(-1, width) @ (1 << np.arange(width-1, -1, -1))
    data = np.empty(4968, complex)
    data[_SYMBOL_ORDER] = points[labels.astype(np.intp)]
    return data


def body_symbols(coded: np.ndarray, speedlevel: int = 5) -> np.ndarray:
    """Twenty-four data blocks with the twenty-five shared training sequences."""
    return trained_body(modulate(coded, speedlevel))


def trained_body(data):
    out = np.empty(LAYOUT.total_symbols, complex)
    for block, offset in enumerate(LAYOUT.training_offsets):
        out[offset:offset + 32] = p4normal.training_sequence(block + 1)
    for block, offset in enumerate(LAYOUT.data_offsets):
        out[offset:offset + LAYOUT.block_symbols] = (
            data[block * LAYOUT.block_symbols:(block + 1) * LAYOUT.block_symbols])
    return out


def long_packet(payload: bytes, status: int,
                fs: int = spec.SAMPLE_RATE, *, repeat: bool = False,
                speedlevel: int = 5) -> np.ndarray:
    """One normal-long packet as audio, using the new or repeat header word."""
    capacity = NET_BYTES - 3 if speedlevel == 5 else p4longrates.geometry(speedlevel).data_bytes
    info = placement.field_info(payload, capacity, status)
    field = p4frame.encode_field(info[:-1], p4frame.Status.from_byte(info[-1]))
    symbols = np.concatenate([header(repeat, speedlevel),
                              body_symbols(coded_bits(field, speedlevel), speedlevel)])
    return render_symbols(symbols, fs)


def render_symbols(symbols, fs):
    impulses = np.zeros(p4rx.SAMPLES_PER_CHIP * (symbols.size - 1) + 1, complex)
    impulses[::p4rx.SAMPLES_PER_CHIP] = symbols
    up, down = int(fs), p4rx.SAMPLE_RATE
    g = gcd(up, down)
    shaped = np.convolve(impulses, p4rx.RRC_TAPS)
    shaped = shaped[HEADER_CHIPS * p4rx.SAMPLES_PER_CHIP - HEADER_SAMPLES:]
    bb = resample_poly(shaped, up // g, down // g)
    out = (bb * np.exp(2j * np.pi * p4rx.CENTRE_HZ * np.arange(bb.size) / fs)).real
    return out / np.max(np.abs(out))
