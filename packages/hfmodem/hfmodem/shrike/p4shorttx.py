# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-4 normal-mode short packet transmitter.

Everything above the waveform is [SCS-P4] and already in this package. Section 5
orders the field -- payload, status, CRC-16 -- and `p4frame` whitens it. Section
7's two recursive systematic K=4 components are `p4coding`. Section 8.1's rate
for this variant is 1/3, which retains both parity fields whole, so there is
nothing to puncture and `p4coding.puncture` never runs. Section 6.4 lays six
176-symbol data blocks behind six 32-symbol CAZAC trainings and closes with a
seventh, which `p4normal` constructs. Section 10 shapes every chip with the
129-tap pulse `p4rx` prints, 16 samples to the chip, on the 1500 Hz centre.
`p4short` reads the result back.

Three things the document leaves open, and what the two CRC-valid Dragon frames
in `tests/shrike/fixtures/sigidwiki/p4-short/audio.npz` say about them:

THE TAIL. Section 3's dimensions leave 352 systematic bits over a 43-byte
field's 344 and name no layout for the difference. Both recorded frames spend it
the same way: five zero bits, then the three `rsc_terminate` returns for the
state those 349 leave the first component in. Both components start from zero --
unique over all 64 pairs of initial states -- and the second, which reads the
permuted 352, is not terminated.

THE LABEL. Bit 0 keys +1 on the trainings' own phase. Both frames pass CRC on
that polarity and fail on the other.

WHAT SAYS THE CHAIN RUNS FORWARD. Re-encoding each recorded frame from its own
decoded bytes puts the parity fields 43 and 39 bits (the second frame: 41 and
38) from that recording's raw decisions -- the rate its systematic field already
carries, 33 and 50, so the distance is the channel and not the model. Every
wrong reading of the same chain lands at chance, 352/2: the second component
without its input permutation 176, the two components swapped 176, initial state
(1,0,0) 205, the symbol interleaver omitted 170.

THE SL5 HEADER -- MEASURED, NOT PUBLISHED. Twenty symbols, each spread over the
eight chips of `HEADER_SPREAD`: 160 chips that end where the first training
begins. The symbols carry the robust short's own header, `p4robusttx.HEADER_STEPS`
A on a packet's first copy and B on every repeat, and the last of them stands
on the body's phase. 158 recorded normal shorts from five gateways agree chip
for chip: the code holds 0.99 of the header's energy, the nineteen steps sit
within 6 degrees (A) and 11 (B) of the robust short's, and the twenty chips
ahead of the header are empty. Their status counters differ where the header
does not, so the header does not carry the counter. What it asserts beyond
first copy or repeat is unknown. The two Dragon frames carry A over the 140
chips that recording holds of it.

THE FILL is IDLE, 0x1E, behind a short payload and through an empty one, not
PACTOR-3's walking template: N9VC's empty 0x40 normal in k0003 (seg-0003 at
1488.06 s) is forty of them, as is every empty normal, body, chirp and long the
gateways have keyed to us.

One more open item. `p4short.decode_body`'s window guard
erases the last fifteen body symbols although the seventh training now stands
behind them, so fifteen of the 1056 coded bits are read as erasures on the
return trip rather than as the observations they are.

Source recording and provenance: `tests/shrike/sigidwiki-p4-short.md`.
"""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from . import p4coding, p4frame, p4normal, p4robusttx, p4rx, p4short, spec, tablegen

LAYOUT = p4normal.layout("short", terminal_training=True)
"""6.4's ordinary short: six blocks of 176 data symbols, each behind its own
32-symbol training, and figure 6.2's seventh training to close. 1280 symbols.
Both recorded frames send that seventh and then stop: it scores 0.66 and 0.56
where its six predecessors score 0.53 to 0.67, and the slot after it is
silence at a twentieth of the body's amplitude."""

NET_BYTES = 43
"""The base BPSK short: 40 user bytes, the status byte, the CRC."""

SYSTEMATIC_BITS = 352
"""D, the systematic field the same table charges -- eight more than the field's
344. Five are zero and three terminate the first component."""

PAD_BITS = SYSTEMATIC_BITS - 8 * NET_BYTES - 3

INITIAL_STATE = (0, 0, 0)

HEADER_SPREAD = np.array([1, -1, 1, 1j, -1, -1, -1, 1j])
"""Measured, not published: the eight chips of one header symbol."""

HEADER_CHIPS = 20 * HEADER_SPREAD.size

HEADER_SAMPLES = p4short.GEOM
"""Packet start to the first training, at 28800 Hz: the stock packet reference,
twelve samples inside the first header pulse, as `p4longtx` keeps it."""

PULSE_S = (p4rx.RRC_TAPS.size - 1) / p4rx.SAMPLE_RATE

EMISSION_S = (HEADER_SAMPLES / p4rx.SAMPLE_RATE
              + (LAYOUT.total_symbols - 1) / p4rx.CHIP_RATE + PULSE_S)
"""803.5 ms. The packet sits on the published 1.25 s short raster."""


def header_chips(header: str, speedlevel: int = 5) -> np.ndarray:
    """The 160 header chips of a first copy ("A") or a repeat ("B")."""
    if speedlevel == 6:
        from . import p4longtx
        # Row 1: S1 88.680's SL6 first copy uses root 4. Row 2:
        # WS8EOC 09-29 18:59, 29.746/30.996, repeats the same field on root 9.
        return p4longtx.transition_header({'A': 4, 'B': 9}[header])
    if speedlevel != 5:
        raise ValueError('normal-short transmit level must be 5 or 6')
    phase = np.cumsum((0,) + p4robusttx.HEADER_STEPS[header])
    return (np.exp(1j * np.radians(phase - phase[-1]))[:, None] * HEADER_SPREAD).ravel()


HEADER, HEADER_B = header_chips("A"), header_chips("B")
HEADER_SL6, HEADER_SL6_B = header_chips("A", 6), header_chips("B", 6)


def read_header(z, first_training_start, cfo_hz):
    """Which header a received normal short carries: 'A' (a first copy), 'B'
    (a repeat) or '?' when neither template leads by 0.1, with both scores."""
    positions = first_training_start + 128 + 16 * (np.arange(HEADER_CHIPS) - HEADER_CHIPS)
    lo = positions[0] - p4rx.RRC_TAPS.size
    if lo < 0 or positions[-1] >= len(z):
        return None
    n = np.arange(lo, positions[-1] + 1)
    chips = p4rx.matched_filter(z[lo:positions[-1] + 1] * np.exp(-2j * np.pi * cfo_hz * n / p4rx.SAMPLE_RATE))[positions - lo]
    energy = np.sqrt(np.vdot(chips, chips).real * HEADER_CHIPS)
    if energy == 0:
        return None
    # Rows 1/2: SL6 A/B are roots 4/9 (S1 88.680; WS8EOC 09-29
    # 18:59, 30.996); SL5 retains its existing first/repeat templates.
    a, b = (max(float(abs(np.vdot(t, chips)) / energy) for t in templates)
            for templates in ((HEADER, HEADER_SL6), (HEADER_B, HEADER_SL6_B)))
    return ('A' if a > b else 'B') if abs(a - b) >= .1 else '?', a, b

_SYMBOL_ORDER = tablegen.INTERLEAVERS["0xbaf20_1056"]()


def coded_bits(field: bytes) -> np.ndarray:
    """A whitened 43-byte field as 1056 coded bits, V0 then C1 then C2 (7.2)."""
    bits = np.unpackbits(np.frombuffer(field, np.uint8), bitorder="little")
    padded = np.concatenate([bits, np.zeros(PAD_BITS, np.uint8)])
    tail = p4coding.rsc_terminate(
        p4coding.rsc_encode(padded, initial_state=INITIAL_STATE).final_state)
    systematic = np.concatenate([padded, np.array(tail.systematic, np.uint8)])
    order = p4short.component_permutation()
    return np.concatenate([
        systematic,
        p4coding.rsc_encode(systematic, initial_state=INITIAL_STATE).parity,
        p4coding.rsc_encode(systematic[order], initial_state=INITIAL_STATE).parity,
    ]).astype(np.uint8)


def body_symbols(coded: np.ndarray, width: int = 1) -> np.ndarray:
    """1056 data symbols interleaved onto the six training-and-data blocks."""
    data = np.empty(1056, complex)
    if width == 1:
        data[_SYMBOL_ORDER] = 1 - 2.0 * coded
    else:
        # S1 88.680 is an 84-byte QPSK short: MSB-first Gray labels
        # use the same 1056-symbol permutation as the SL5 short.
        gray = coded.reshape(-1, width) @ (1 << np.arange(width - 1, -1, -1))
        phase = gray ^ (gray >> 1)
        data[_SYMBOL_ORDER] = np.exp(2j * np.pi * phase / (1 << width))
    out = np.empty(LAYOUT.total_symbols, complex)
    for block, offset in enumerate(LAYOUT.training_offsets):
        out[offset:offset + 32] = p4normal.training_sequence(block + 1)
    for block, offset in enumerate(LAYOUT.data_offsets):
        out[offset:offset + LAYOUT.block_symbols] = (
            data[block * LAYOUT.block_symbols:(block + 1) * LAYOUT.block_symbols])
    return out


def short_packet(payload: bytes, status: int,
                 fs: int = spec.SAMPLE_RATE, *, header: str = "A", speedlevel: int = 5) -> np.ndarray:
    """One normal-short packet as audio.

    `header` "B" selects the repeat word for the same packet."""
    if speedlevel not in (5, 6):
        raise ValueError('normal-short transmit level must be 5 or 6')
    width = speedlevel - 4
    capacity = 44 * width - 4
    data = payload[:capacity].ljust(capacity, bytes([spec.IDLE]))
    frame = p4frame.Frame(data, p4frame.Status.from_byte(status), 0)
    field = p4frame.encode_field(data, frame.status)
    if width == 1:
        coded = coded_bits(field)
    else:
        from . import p4shortlevels
        coded = p4shortlevels.codeword(frame, width)
    head = ({"A": HEADER, "B": HEADER_B}[header] if speedlevel == 5
            else header_chips(header, speedlevel))
    symbols = np.concatenate([head, body_symbols(coded, width)])
    impulses = np.zeros(p4rx.SAMPLES_PER_CHIP * (symbols.size - 1) + 1, complex)
    impulses[::p4rx.SAMPLES_PER_CHIP] = symbols
    up, down = int(fs), p4rx.SAMPLE_RATE
    g = gcd(up, down)
    shaped = np.convolve(impulses, p4rx.RRC_TAPS)
    shaped = shaped[HEADER_CHIPS * p4rx.SAMPLES_PER_CHIP - HEADER_SAMPLES:]
    bb = resample_poly(shaped, up // g, down // g)
    out = (bb * np.exp(2j * np.pi * p4rx.CENTRE_HZ * np.arange(bb.size) / fs)).real
    return out / np.max(np.abs(out))
