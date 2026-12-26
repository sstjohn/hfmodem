# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np

from hfmodem.kestrel import banks
from hfmodem.kestrel.rx import cq, cq_stream, varahf500, varahf2300, varatone, varaofdm
from hfmodem.kestrel.tx import cq as txcq, varahf500_tx, varahf2300_tx, varatone_tx, varaofdm_tx

#: Every host level each bandwidth renders, and the CQ record as BW500 "level 15".
LEVELS = ([(500, level) for level in range(1, 14)]
          + [(2300, level) for level in range(1, 17)]
          + [(2750, level) for level in range(1, 18)])
IMPLEMENTED = [(bw, level - 1) for bw, level in LEVELS] + [(500, 14)]


def separate_loads(bank, path):
    """Two independent loads of ``bank`` written to ``path``: one per end."""
    banks.write(bank, path, partial=True)
    tx, rx = banks.load(path), banks.load(path)
    assert tx is not rx and tx == rx
    for bw, rows in tx.records.items():
        for r, row in enumerate(rows):
            if row is not None:
                assert not any(np.shares_memory(a, b) for a, b in zip(row, rx.record(bw, r)))
    assert not np.shares_memory(tx.psk_phase, rx.psk_phase)
    return tx, rx


def render(bw, level, *, seed=0):
    rng = np.random.default_rng(bw + level + seed)
    if level == 15 and bw == 500:
        frame = cq.build_frame('W9SSJ', 500)
        return frame, np.r_[np.zeros(4000), txcq.synth_frame(frame), np.zeros(48000)]
    if bw == 500 and level < 4:
        frame = varahf500_tx.build_l3_frame(rng.bytes(varahf500.INDEX_RECORDS[level].frame - 3), 0x82, level)
        return frame, varahf500_tx.synth_l3_burst(frame, onset=3000, level=level)
    if bw == 500 and level == 4:
        frame = varahf500_tx.build_frame(rng.bytes(43), 0x82)
        return frame, varahf500_tx.synth_burst(frame, onset=3000)
    if level <= 4:
        rec = level - 1 + (100 if bw == 2750 else 0)
        frame = varahf2300_tx.build_frame(rng.bytes(varahf2300.payload_bytes(rec)), rec)
        return frame, varahf2300_tx.synth_frame(frame, rec)
    rnd = varahf2300_tx.VB6Rnd(123)
    if (bw, level) in varatone.ROWS:
        row = varatone.ROWS[bw, level]
        frame = varatone_tx.build_frame(rng.bytes(row.payload_bytes), 0x82, row, caller='N0CALL')
        wave = varatone_tx.synth_frames([frame], bw, level, rnd)
    else:
        row = varaofdm.ROWS[bw, level]
        frame = varaofdm_tx.build_frame(rng.bytes(row.frame_bytes - 3), 0x82, bw, level, caller='N0CALL')
        wave = varaofdm_tx.render(frame, bw, level, rnd)
    return frame, np.r_[np.zeros(2000), wave, np.zeros(3000)]


def receive(audio, bw, level):
    if bw == 500 and level == 15:
        return tuple(r.frame for r in cq_stream.CQDetector().feed(audio))
    if bw == 500:
        if level < 4:
            r = varahf500.decode_l3_burst(audio, 3000, level=level)
            return (r.frame_bytes,) if r.crc_ok else ()
        if level == 4:
            r = varahf500.decode_burst(audio, start=2700)
            return (r.frame_bytes,) if r.crc_ok else ()
    if level <= 4:
        r = varahf2300.decode_burst(audio, level - 1 + (100 if bw == 2750 else 0))
        return (r.frame_bytes,) if r.crc_ok else ()
    if (bw, level) in varatone.ROWS:
        r = varatone.decode_burst(audio, bw, level)
        return r.frames if r.ok else ()
    r = varaofdm.decode_burst(audio, bw, level)
    return r.frames if r.ok else ()
