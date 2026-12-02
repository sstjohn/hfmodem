# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.rx import bw500_locator, tablegen as tg
from hfmodem.kestrel.tx import varahf500_tx
from .bank_link import LEVELS, receive, render, separate_loads
from .helpers import loopback
from .strict import LegacyRead, strict_sources


@pytest.fixture(scope='module')
def ends(tmp_path_factory, alternate):
    return separate_loads(alternate, tmp_path_factory.mktemp('strict') / 'bank')


@pytest.mark.parametrize('bw,level', LEVELS, ids=[f'bw{bw}-L{lv}' for bw, lv in LEVELS])
def test_link_at_every_level(ends, bw, level):
    tx, rx = ends
    with banks.using(tx), strict_sources():
        frame, audio = render(bw, level)
    with banks.using(rx), strict_sources():
        assert receive(audio, bw, level) == (frame,)
    assert not receive(audio, bw, level)


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_keyed_handshake(ends, bw):
    tx, rx = ends
    assert tx.control_offset != 0
    with strict_sources():
        caller, responder = loopback(tx, rx, bw=bw)
    assert caller.state == responder.state == 'CONNECTED', (caller.io.logs, responder.io.logs)


def test_streaming_bw500_keeps_its_bank(ends):
    tx, rx = ends
    with banks.using(tx), strict_sources():
        frame = varahf500_tx.build_frame(bytes(range(43)), 0x82)
        audio = np.r_[varahf500_tx.synth_burst(frame, onset=12000), np.zeros(48000)]
    with banks.using(rx):
        receiver = bw500_locator.Receiver()
    assert receiver.bank is rx and receiver.front.bank is rx
    overs = []
    with strict_sources():
        for offset in range(0, len(audio), 1024):
            overs.extend(receiver.feed(audio[offset:offset + 1024]))
        overs.extend(receiver.feed(np.empty(0), eof=True))
    assert [f.frame_bytes for over in overs for f in over.frames if f.crc_ok] == [frame]


@pytest.mark.parametrize('source', ('rows', 'grid', 'measured', 'chain'))
def test_sentinels_trip_after_warmup(ends, source):
    attempts = dict(rows=lambda: vars(tg)['_GRID_LAW'][2], grid=lambda: vars(tg)['_GRID480_CELLS'][0],
                    measured=lambda: vars(tg)['_GRID480_TAIL'][0], chain=lambda: tg.permutation(8, 12600710))
    attempts[source]()
    with strict_sources(), banks.using(ends[0]), pytest.raises(LegacyRead):
        attempts[source]()


@pytest.fixture(scope='module')
def flavors(tmp_path_factory):
    """One set of constants told twice: as a ``vb6-rnd`` description at one
    end and as its expansion to tables at the other."""
    root = tmp_path_factory.mktemp('flavors')
    generator = dict(heads={'500': 1234567, '2300': 7654321, '2750': 222}, construction='reject',
                     mapping='int129-b32', phase=dict(ofdm=31337, psk=4711, order='row-major'),
                     record_order='turbo,chan,other', segments=[dict(part='cq', state=99)])
    bank = banks.Bank.from_generator('described', 'vb6-rnd', generator, whitener=4242, control_offset=777)
    banks.write(bank, root / 'rnd')
    banks.write(banks.load(root / 'rnd'), root / 'tables', tables=True)
    return banks.load(root / 'rnd'), banks.load(root / 'tables')


@pytest.mark.parametrize('bw,level', LEVELS, ids=[f'bw{bw}-L{lv}' for bw, lv in LEVELS])
def test_two_flavors_of_one_description_link(flavors, bw, level):
    rnd, tables = flavors
    assert (rnd.flavor, tables.flavor) == ('vb6-rnd', 'tables') and rnd.digest == tables.digest
    with banks.using(rnd), strict_sources():
        frame, audio = render(bw, level)
    with banks.using(tables), strict_sources():
        assert receive(audio, bw, level) == (frame,)


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_two_flavors_of_one_description_connect(flavors, bw):
    with strict_sources():
        caller, responder = loopback(*flavors, bw=bw)
    assert caller.state == responder.state == 'CONNECTED', (caller.io.logs, responder.io.logs)
