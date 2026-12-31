# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import mark
from hfmodem.modem73 import Modem
from hfmodem.modem73.session import RATE
from hfmodem.station.modem73 import Runtime
from hfmodem.station.openings import look
from hfmodem.station.process import Station

from .test_ion import Arbiter, Program
from .test_ohf2800 import run


class Lane:
    def __init__(self, call, identity):
        arbiter = Arbiter()
        arbiter.identity.mycall = identity
        arbiter.last_contact_protocol = None
        cfg = SimpleNamespace(rig=SimpleNamespace(ptt=SimpleNamespace(settle_s=.1, backend='rts'), max_key_s=25),
                              station=SimpleNamespace(grid='EN52aa'))
        self.station = SimpleNamespace(cfg=cfg, audio=self, arbiter=arbiter)
        self.now, self.air, self.named = 0, np.zeros(0), []
        self.payloads = []
        self.runtime = Runtime(self)
        self.host = Program(self.runtime)
        self.modem = self.host.modem
        self.modem.set_mycall([call])
        self.modem.set_bandwidth(2400)
        self.modem.set_listen(True)

    def sample_now(self):
        return self.now

    def emit(self, samples, width, *, on_ptt, identifies, **kw):
        assert self.station.arbiter.held and width == '2400'
        on_ptt(True)
        self.named.append(identifies)
        if payload := kw['about'].get('payload'):
            self.payloads.append(payload)
        self.air = np.pad(samples, (RATE // 10, -len(samples) % (RATE // 20)))
        on_ptt(False)
        return self.now + RATE // 10 + len(samples)


def test_cq_and_direct_contact():
    a, b = Lane('A1AA-2', 'A1AA'), Lane('B2BB', 'B2OTHER')
    with pytest.raises(ValueError, match='direct'):
        a.modem.connect('A1AA-2', 'B2BB', vias=['C3CC'])
    a.modem.send_cq('A1AA-2', '2400')
    run(a, b, lambda: b.host.told('cqframe'))
    assert b.host.told('cqframe')[0][:2] == ('A1AA-2', '2400')
    a.modem.connect('A1AA-2', 'B2BB')
    run(a, b, lambda: a.modem.connected)
    for src, dst in ((a, b), (b, a)):
        data = bytes(range(256)) + b'\0\r'
        src.modem.transmit(data)
        run(a, b, lambda: src.modem.confirmed == len(data))
        assert dst.host.data == data
        assert b''.join(src.payloads) == data
    a.modem.disconnect()
    run(a, b, lambda: not a.runtime.active and not b.runtime.active)
    assert a.named and all(a.named) and b.named and not any(b.named)
    assert a.station.arbiter.closings[-1] is False
    assert b.station.arbiter.closings[-1] is True


def test_closing_id_follows_source_call():
    identified = []
    identity = SimpleNamespace(unnamed=False)
    arbiter = SimpleNamespace(identity=identity, closing_hold=lambda: None)
    station = SimpleNamespace(closing_lane='modem73', arbiter=arbiter, closing_cwid=True,
                              cfg=SimpleNamespace(rig=SimpleNamespace(max_key_s=25)),
                              identify=lambda: identified.append(True))
    Station._closing_id(station)
    assert not identified
    identity.unnamed = True
    Station._closing_id(station)
    assert identified == [True]


@pytest.mark.parametrize('key', ['R6', 'R7', 'R11'])
def test_opening_marks(key, tools):
    mark_openings = pytest.importorskip('mark_openings', reason='the mark bench ships from the repo, not the package')
    for answer in (False, True):
        burst = mark_openings.opening('modem73', key, answer, 'A1AA', 'B2BB')
        for marked, samples in enumerate(mark_openings.pair('modem73', burst)):
            sound = np.pad(samples, RATE // 2)
            decoded, = Modem('NOCALL').feed(sound)
            score = look(sound, 'modem73', 'A1AA', 'B2BB', answer, decoded)
            assert (score >= mark.FOUND) == bool(marked)
