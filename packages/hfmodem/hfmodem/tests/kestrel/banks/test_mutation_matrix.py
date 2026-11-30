# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One part of the built-in tables replaced at a time: the bank links with
itself and does not link with the built-in tables, so no part is ignored."""
import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks.bank import layouts
from hfmodem.kestrel.rx.bw500_locator import Receiver
from hfmodem.kestrel.tx import varahf500_tx
from .bank_link import receive, render, separate_loads
from .helpers import copy, loopback

PARTS = ('chan', 'turbo', 'other')


def mutation(part, alternate, bw=None, r=None):
    if part in ('ofdm', 'psk'):
        return copy(**{f'{part}_phase': getattr(alternate, f'{part}_phase')})
    if part == 'whitener':
        return copy(whitener=alternate.whitener_state)
    if part == 'D':
        return copy(control_offset=alternate.control_offset)
    records = {b: list(rows) for b, rows in banks.BUILTIN.records.items()}
    record = list(records[bw][r])
    record[PARTS.index(part)] = alternate.record(bw, r)[PARTS.index(part)]
    records[bw][r] = tuple(record)
    return copy(records=records)


def changed(bank):
    out = []
    for bw, rows in banks.BUILTIN.records.items():
        for r, row in enumerate(rows):
            if row is not None:
                out += [(name, bw, r) for name, a, b in zip(PARTS, bank.record(bw, r), row)
                        if not np.array_equal(a, b)]
    out += [(name, None, None) for name in ('ofdm', 'psk')
            if not np.array_equal(getattr(bank, f'{name}_phase'), getattr(banks.BUILTIN, f'{name}_phase'))]
    out += [(name, None, None) for name, field in (('D', 'control_offset'), ('whitener', 'whitener_state'))
            if getattr(bank, field) != getattr(banks.BUILTIN, field)]
    return out


REPRESENTATIVES = [(500, r) for r in (0, 1, 2, 3, 4, 6, 11)] + [
    (bw, r) for bw, ofdm in ((2300, 9), (2750, 10)) for r in (0, 1, 2, 3, 4, ofdm, ofdm + 5)]
MATRIX = [(part, bw, r) for bw, r in REPRESENTATIVES for part in PARTS]
MATRIX += [(part, bw, r) for part in ('ofdm', 'psk', 'whitener') for bw, r in REPRESENTATIVES
           if part == 'whitener' or layouts()[bw][r].kind in (('ofdm', 'qam') if part == 'ofdm' else ('psk',))]


def wide_qam(bw, r):
    return bw != 500 and layouts()[bw][r].kind == 'qam'


@pytest.mark.parametrize('part,bw,r', [pytest.param(*row, marks=pytest.mark.slow) if wide_qam(*row[1:]) else row
                                       for row in MATRIX], ids=[f'{p}-bw{bw}-r{r:02}' for p, bw, r in MATRIX])
def test_record_and_phase_parts(tmp_path, alternate, part, bw, r):
    whole = part in PARTS
    bank = mutation(part, alternate, bw, r)
    assert changed(bank) == [(part, bw if whole else None, r if whole else None)]
    tx, rx = separate_loads(bank, tmp_path / 'bank')
    with banks.using(tx):
        frame, audio = render(bw, r + 1)
    with banks.using(rx):
        assert receive(audio, bw, r + 1) == (frame,)
    assert not receive(audio, bw, r + 1), f'{part} ignored at BW{bw}/r{r:02}'


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_control_offset(tmp_path, alternate, bw):
    tx, rx = separate_loads(mutation('D', alternate), tmp_path / 'bank')
    assert changed(tx) == [('D', None, None)]
    a, b = loopback(tx, rx, bw=bw)
    assert a.state == b.state == 'CONNECTED'
    a, b = loopback(tx, banks.BUILTIN, bw=bw)
    assert a.state != 'CONNECTED' and b.state != 'CONNECTED'


def test_cq_record_reaches_the_cq_accessors(alternate):
    from hfmodem.kestrel.rx import cq
    from hfmodem.kestrel.tx import cq as txcq
    bank = copy(cq=[alternate.cq])
    frame = cq.build_frame('W9SSJ', 500)
    with banks.using(bank):
        assert cq.tables()[0] is bank.cq[0] and cq.tables()[1] is bank.cq[1]
        bins = txcq.column_bins(frame)
        power = np.zeros((92, 21))
        power[np.arange(92), bins - 54] = 1
        assert cq.decode_power(power) == frame
    assert not np.array_equal(bins, txcq.column_bins(frame))
    assert cq.decode_power(power) != frame


def test_streaming_psk_grid(tmp_path, alternate):
    tx, rx = separate_loads(mutation('psk', alternate), tmp_path / 'bank')
    with banks.using(tx):
        frame = varahf500_tx.build_frame(bytes(range(43)), 0x82)
        audio = np.r_[varahf500_tx.synth_burst(frame, onset=12000), np.zeros(48000)]
    for bank in (rx, banks.BUILTIN):
        with banks.using(bank):
            receiver = Receiver()
        overs = []
        for at in range(0, len(audio), 1024):
            overs.extend(receiver.feed(audio[at:at + 1024]))
        overs.extend(receiver.feed(np.empty(0), eof=True))
        frames = [f.frame_bytes for over in overs for f in over.frames if f.crc_ok]
        assert frames == ([frame] if bank is rx else [])
