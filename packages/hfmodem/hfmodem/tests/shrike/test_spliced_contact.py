# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR contacts through the station's PTC with the gateway's side cut from recordings."""
import contextlib
import io
import json
import sys
import time

import numpy as np
import pytest

from hfhost.ptc import PtcClient
from hfmodem.contact.pchat import PtcLink
from hfmodem.core.ptystream import PtyStream
from hfmodem.shrike import onair, p4probe, session
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import FIXTURE as NC3Z, STOCK_KEYS as NC3Z_KEYED
from hfmodem.tests.shrike.test_robust_answer_0923 import CALL_N, SLOT_N, _k4mck
from hfmodem.tests.splice import Leg, SplicedReplay, SplicedStation, between

pytestmark = pytest.mark.posix_only('the PTC serial endpoint is a pty')
SITE = evidence.TREE / 'site/examples'


def keyings(example):
    events = json.loads(evidence.require_input(SITE / example / 'events.json').read_text())
    return [(e['t0'], e['t1']) for e in events
            if e['direction'] == 'tx' and e['t1'] - e['t0'] > .1]


def call(legs, peer, *, level, until, timeout, variant='normal', mycall='W9SSJ'):
    station = SplicedStation(SplicedReplay(legs), 'pactor', mycall=mycall, host='ptc')
    events = []
    try:
        station.own()
        endpoint, = station.hosts['pactor'].endpoints
        with contextlib.closing(PtyStream(endpoint)) as stream:
            link = PtcLink(PtcClient(stream, channel=31), mycall)
            link.open(idle=True)
            link.call(peer, level=level, variant=variant)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and not until(events):
                events += link.poll()
                time.sleep(.1)
            link.hang_up(abort=True)
    finally:
        station.shutdown()
    return events, station.tape


def data(events):
    return b''.join(what for kind, what in events if kind == 'data')


@pytest.mark.slow
@pytest.mark.realtime
def test_ws8eoc_answers_in_pactor1_takes_pactor3_and_greets_us():
    legs = between(SITE / 'pactor3-receive/audio/receiver.flac', keyings('pactor3-receive')[:22])
    del legs[4]         # The recording has one extra keying before the greeting.
    events, tape = call(legs, 'WS8EOC', level=3, timeout=35, until=lambda e: len(data(e)) >= 13)
    assert ('connected', 'WS8EOC') in events
    assert data(events).startswith(b'RMS Trimode 1'), events
    assert tape.played >= 10


@pytest.mark.slow
@pytest.mark.realtime
def test_ai4y_answers_a_robust_call_and_takes_pactor2_to_pactor3():
    recorded = _k4mck().astype(np.float32)
    legs = [Leg(recorded[k * SLOT_N + keyed:(k + 1) * SLOT_N], 0.)
            for k, keyed in enumerate((CALL_N, *3 * [round(.843 * onair.FS)]))]
    events, tape = call(legs, 'AI4Y', level=3, variant='robust', mycall='K4MCK', timeout=20,
                          until=lambda e: ('connected', 'AI4Y') in e)
    assert ('connected', 'AI4Y') in events
    assert tape.played >= 3


def test_nc3z_answers_a_robust_call_and_sends_in_pactor4(tmp_path, monkeypatch):
    """Replay the robust opening and the four NC3Z packets through the PACTOR-4 caller."""
    recorded = session.load_wav(str(NC3Z), onair.FS)
    peer = np.random.default_rng(1).normal(0, 1e-4, 15 * SLOT_N)
    slots = round(.43 * onair.FS)
    for n, (start, stop) in enumerate(NC3Z_KEYED):
        early = .04 if n > 2 else 0.
        leg = recorded[round((start - .03) * onair.FS):round((stop + .02) * onair.FS)]
        at = round((start - .03 - early) * onair.FS) - slots
        peer[at:at + len(leg)] += leg
    session.write_wav(str(tmp_path / 'peer.wav'), peer)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(p4probe, 'code_revision', lambda *_: None)
    monkeypatch.setattr(sys, 'argv', [
        'onair', '--replay', str(tmp_path / 'peer.wav'), '--mycall', 'KJ5XF', '--dxcall', 'NC3Z',
        '--dial', '14120000', '--hold', '0', '--connect', 'robust', '--after-robust', 'p4-robust',
        '--p4-link', '--rig', 'ftdx10', '--serial', '/dev/null', '--ptt-port', '/dev/null',
        '--max-cycles', '16', '--outdir', str(tmp_path / 'out')])
    with contextlib.redirect_stdout(io.StringIO()) as log:
        onair.main()
    result = json.loads((tmp_path / 'out/p4-probe.json').read_text())
    packets = [(p['kind'], p['status']) for p in result['heard'] if p.get('data')]
    assert packets == [('body', 0x10), ('normal', 0x11), ('normal', 0x92), ('normal', 0x13)], log.getvalue()
    kinds = [e.get('kind') for e in result['emissions']]
    assert kinds[3:8] == ['short', *4 * ['word']], kinds
