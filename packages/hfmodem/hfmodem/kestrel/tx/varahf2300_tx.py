# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""BW2300 wideband DATA transmitter — the index levels.

Exact forward (inverse) of ``kestrel/rx/varahf2300.py``; built from the same spec
sections (spec/01 §2300, spec/03 §3.5.3-3.5.4, spec/06 §6.1c-6.1d). Mirrors the
BW500 TX (``kestrel/tx/varahf500_tx.py``): it reuses the RX's fixed tables, ladder
and turbo codec and adds only the forward synthesis.

Chain (section refs in the RX module):

    payload (+marker for base) + CRC-16/GENIBUS   =  frame bytes
      -> serialize MSB-first, zero-pad to N info bits
      -> XOR PN whitener (BW2300 PN table; spec/03 §3.5.3)
      -> turbo (13,15) encode: rate-1/2 or 1/3 (il2 col)
      -> channel interleave (BW2300 il1 col):  onair[k] = coded[pi[k]]
      -> bpc on-air bits -> Gray -> one lit bin (−1j) in the record's FFT, one
         symbol per column, no CP
      -> real 48 kHz audio.

Every index-law over is prefixed by the training preamble (spec/01 §2300 "gDC
REFERENCE PREAMBLE"): 2 silent PTT lead-in blocks, then one-hot ``−1j`` tones whose
bins come from the VB6 ``Rnd`` stream, then data column 1. It carries no payload;
emitting it reproduces the recorded time-domain burst. Its length is the
record's own symbol count — 12 / 6 / 4 / 2 at records 3 / 2 / 1 / 0 — which is a
fixed 6144 samples only at the two records where 6144 happens to divide evenly;
below them it is 4096. It has no table of its own: symbol ``s``, counted from 1,
takes the record's own column-allocation table at index ``s`` and offsets it by a
draw exactly as a data column offsets it by a Gray value.

No twiddle on the DATA path (spec/01 §2300 2026-07-20). The OFDM levels are
:mod:`hfmodem.kestrel.tx.varaofdm_tx`.
"""
from __future__ import annotations

import numpy as np

from ..coding import turbo as _turbo
from ..coding.crc import crc16_genibus
from ..rx import varahf2300 as _rx

FS = _rx.FS
RECORDS = _rx.RECORDS
LEVELS = _rx.LEVELS
BASE_LEVEL = _rx.BASE_LEVEL
payload_bytes = _rx.payload_bytes

OUT_SCALE = 1.0            # RX is scale-invariant

# Training preamble (spec/01 §2300): its fixed length in samples, and the VB6 Rnd
# state the recorded stations reach by the first DATA over of an ARQ session.
PREAMBLE_SAMPLES = 6144
PREAMBLE_SEED = 4107106


# --------------------------------------------------------------------------- #
class VB6Rnd:
    """VB6 ``Rnd``: 24-bit LCG, advance-then-read (spec/01 §2300).

    The preamble stream is the same on every link observed; the seed is a
    session state, not a per-payload one."""

    def __init__(self, state: int = PREAMBLE_SEED):
        self.state = state

    def draw(self, bits: int = 4) -> int:
        """``Int(Rnd()*2**bits)`` from the advanced 24-bit state."""
        self.state = (self.state * 0x43FD43FD + 0xC39EC3) % (1 << 24)
        return self.state >> (24 - bits)

    def draw16(self) -> int:
        return self.draw(4)


def preamble_alloc(level: int = BASE_LEVEL) -> np.ndarray:
    """The record's own column allocations, one per training symbol.

    The preamble has no allocation table of its own: it walks the record's column
    table from index 1, the way VB6 walks a zero-based array from its first
    element. Record 3's 12 entries are the base level's published preamble table,
    and record 2's 6 fall out of the same slice of its own column table.
    """
    r = RECORDS[level]
    return _rx._BASE_TABLES[level][0][1:1 + r.lead - _rx._BASE_LEADIN]


def preamble_bins(rnd: VB6Rnd, level: int = BASE_LEVEL) -> list:
    """The preamble bins for one over, consuming one draw of ``rnd`` per symbol:
    ``bin = ((alloc + stride·Int(Rnd()*16) − first_bin) % span) + first_bin`` — a
    data column's own law with the draw standing in for the Gray value."""
    r = RECORDS[level]
    # Native BW2750 L2 training uses Int(Rnd()*8); L3/L4 use *16.
    bits = 3 if level in (100, 101) else 4
    return [((int(a) + r.stride * rnd.draw(bits) - r.first_bin) % r.span) + r.first_bin
            for a in preamble_alloc(level)]


#: Draws the stream has taken before a session's first over, by the base record
#: it is keyed at. Five at BW2750 and none at BW2300, off the 2026-07-21
#: recordings: the same modem keyed a BW2750 link-setup at offset 5 and, in a
#: second session 50 s later, a BW2300 one at offset 0, so the lead follows the
#: bandwidth and not the process's history.
STREAM_LEAD = {100: 5, 101: 5, 102: 5, _rx.BASE_LEVELS["2750"]: 5}


def over_preamble_bins(over: int, seed: int = PREAMBLE_SEED,
                       level: int = BASE_LEVEL) -> list:
    """Preamble bins for DATA over ``over``, drawn from one continuous Rnd stream:
    one draw per symbol, overs back to back, plus one extra draw between overs 0
    and 1, behind the bandwidth's own lead  [see STREAM_LEAD]."""
    rnd = VB6Rnd(seed)
    for _ in range(STREAM_LEAD.get(level, 0)):
        rnd.draw16()
    for o in range(over + 1):
        if o == 1:
            rnd.draw16()
        # Fixed lower-level DATA follows a base-record link setup. Consume
        # its twelve training draws before the selected DATA stream begins.
        prior_level = 103 if o == 0 and over > 0 and level in (100, 101, 102) else level
        bins = preamble_bins(rnd, prior_level)
    return bins


def synth_preamble(bins, level: int = BASE_LEVEL) -> np.ndarray:
    """Silent lead-in + the one-hot ``−1j`` training symbols -> audio."""
    r = RECORDS[level]
    out = np.zeros((_rx._BASE_LEADIN + len(bins)) * r.dw50)
    for i, binpos in enumerate(bins):
        sym = np.zeros(r.dw50, complex)
        sym[binpos] = -1j
        blk = _rx._BASE_LEADIN + i
        out[blk * r.dw50:(blk + 1) * r.dw50] = np.fft.ifft(sym).real * r.dw50
    return out * OUT_SCALE


# --------------------------------------------------------------------------- #
def build_frame(payload: bytes, level: int = BASE_LEVEL) -> bytes:
    """payload + CRC-16/GENIBUS -> frame bytes (exactly frame_bytes long)."""
    r = RECORDS[level]
    plen = payload_bytes(level)
    if len(payload) != plen:
        raise ValueError(f"payload must be {plen} bytes at level {level}")
    c = crc16_genibus(payload)
    frame = bytes(payload) + bytes([(c >> 8) & 0xFF, c & 0xFF])
    assert len(frame) == r.frame_bytes
    return frame


def frame_to_onair(frame_bytes: bytes, level: int) -> np.ndarray:
    """frame bytes -> on-air coded-bit stream (post whiten/turbo/channel-interleave)."""
    r = RECORDS[level]
    if len(frame_bytes) != r.frame_bytes:
        raise ValueError(f"frame must be {r.frame_bytes} bytes at level {level}")
    bits = np.unpackbits(np.frombuffer(frame_bytes, np.uint8)).astype(int)
    info = np.zeros(r.n_info, int)
    info[:len(bits)] = bits[:r.n_info]          # MSB-first, zero-pad tail
    info = info ^ _rx._PN[:r.n_info]
    perm = _rx.turbo_perm(level)
    if r.coded == 2 * r.n_info + 12:
        coded = _turbo.encode(info, perm=perm)
    else:
        coded = _turbo.encode_r13(info, perm)
    pi = _rx.chan_perm(level)
    return coded[pi]


# --------------------------------------------------------------------------- #
def column_bins(onair: np.ndarray, level: int) -> np.ndarray:
    """The lit bin of each emission column (spec/01 §2300 promoted law). Data
    columns (map1==0) place `bin = ((alloc + stride·gray − first_bin) % span) + first_bin`
    from bpc on-air bits; reference columns (map1!=0) place their class (map2) bin and
    consume no bits."""
    r = RECORDS[level]
    row = _rx._GRAY[r.bpc]
    alloc, map1, map2 = _rx._BASE_TABLES[level]
    out = np.empty(r.ncols, int)
    bi = 0
    for col in range(r.ncols):
        if map1[col] != 0:                     # reference column
            gray = int(map2[col])
        else:
            v = 0
            for b in onair[bi:bi + r.bpc]:
                v = (v << 1) | int(b)
            bi += r.bpc
            gray = row[v]
        out[col] = ((int(alloc[col]) + r.stride * gray - r.first_bin) % r.span) + r.first_bin
    return out


def _synth_index(onair: np.ndarray, level: int) -> np.ndarray:
    """One-hot index modulation: each emission column is one lit bin (−1j) in a
    dw50-FFT, at :func:`column_bins`. Byte-matches the recorded on-air layout
    (interop-validated)."""
    r = RECORDS[level]
    out = np.empty(r.ncols * r.dw50)
    for col, binpos in enumerate(column_bins(onair, level)):
        sym = np.zeros(r.dw50, complex)
        sym[binpos] = -1j
        out[col * r.dw50:(col + 1) * r.dw50] = np.fft.ifft(sym).real * r.dw50
    return out * OUT_SCALE


def synth_frame(frame_bytes: bytes, level: int = BASE_LEVEL,
                over: int | VB6Rnd | None = 0) -> np.ndarray:
    """Render an already-built frame (payload+marker+CRC) to audio.

    ``over`` is the frame's position in the session's preamble stream, or the
    session's own lead stream, which the preamble draws from and advances;
    ``None`` emits the data columns alone (the preamble is training only), which
    is what a record carrying no preamble (``lead`` 0) emits either way."""
    return synth_frames([frame_bytes], level, over)


def synth_frames(frames, level: int, over: int | VB6Rnd | None) -> np.ndarray:
    """One over of one or two built frames: a preamble, then the frames without a gap.

    Each frame takes a preamble from the session's stream and the last one taken
    is keyed (VARA HF, BW2300 levels 2 to 4, 2026-10-31). ``over`` as for
    :func:`synth_frame`."""
    data = [_synth_index(frame_to_onair(f, level), level) for f in frames]
    if over is not None and RECORDS[level].lead:
        if isinstance(over, VB6Rnd):
            for _ in frames:
                bins = preamble_bins(over, level)
        else:
            bins = over_preamble_bins(over + len(frames) - 1, level=level)
        data.insert(0, synth_preamble(bins, level))
    return np.concatenate(data)


def synth_burst(payload: bytes, level: int = BASE_LEVEL,
                over: int | None = 0) -> np.ndarray:
    """Render one BW2300 data frame at ``level`` to real 48 kHz transmit audio."""
    return synth_frame(build_frame(payload, level), level, over)
