# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Connected AX.25 over Robust Packet on the station, the far end's frames rendered."""
import socket
import time

import numpy as np
import pytest

from hfmodem.ax25.frame import Frame, address, parse
from hfmodem.brubru import rx, tx
from hfmodem.brubru.host.agwpe import Decoder, Packet
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.tests.splice import Leg, SplicedReplay, SplicedStation

pytestmark = [pytest.mark.slow, pytest.mark.realtime]
UA, DISC, SABM = 0x73, 0x53, 0x3f
GREETING, LINE = b'welcome to a tape\r', b'a line for N0CALL\r'


def leg(*frames):
    raw = [Frame((address('W9SSJ', flag=not response), address('N0CALL', last=True, flag=response)),
                 control, 0xf0 if payload else None, payload).encode()
           for control, payload, response in frames]
    return Leg(np.concatenate([b.card_audio() for b in tx.transmit(raw)]))


def test_a_connection_from_sabm_to_its_ua(tmp_path):
    tape = SplicedReplay([leg((UA, b'', True), (0x00, GREETING, False)),
                          leg((0x31, b'', True)), leg((UA, b'', True))])
    station = SplicedStation(tape, 'rpr', mycall='W9SSJ', host='agwpe', port=0,
                             options={'persistence': 255, 'slot_ms': 10})
    heard, decoder = [], Decoder()
    try:
        station.own()
        with socket.create_connection(('127.0.0.1', *station.hosts['rpr'].ports), 5) as app:
            app.settimeout(.2)

            def wait(kind, timeout=30):
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    try:
                        heard.extend(decoder.feed(app.recv(4096)))
                    except TimeoutError:
                        pass
                    for i, p in enumerate(heard):
                        if p.kind == kind:
                            return heard.pop(i)
                raise AssertionError(f'no {kind}; heard {heard}')

            app.sendall(Packet(0, 'X', source='W9SSJ').encode())
            assert wait('X').data == b'\x01'
            app.sendall(Packet(0, 'C', source='W9SSJ', destination='N0CALL').encode())
            assert b'CONNECTED' in wait('C').data
            assert wait('D').data == GREETING
            app.sendall(Packet(0, 'D', 0xf0, 'W9SSJ', 'N0CALL', LINE).encode())
            end = time.monotonic() + 20
            while tape.played < 2 and time.monotonic() < end:
                time.sleep(.1)
            app.sendall(Packet(0, 'd', source='W9SSJ', destination='N0CALL').encode())
            assert b'DISCONNECTED' in wait('d').data
    finally:
        station.shutdown()
    frames = [parse(raw) for _, burst in tape.transmitted
              for got in rx.receive(burst, CARD_RATE_HZ) for raw in got.frames]
    assert [(f.control, f.info) for f in frames] == [(SABM, b''), (0x30, LINE), (DISC, b'')]
    assert not tape.legs
