# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""W6IDS 2026-12-16: capture time, peer turns and the first empty-turn IDLE.

No devices, radio objects or host servers. Recorded integer PCM is input, not a
float output reference. Sample positions and release delays use tolerances.
"""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.arq.session import BREAK, IDLE, _dataack_for
from hfmodem.besra.host.modem_core import ModemObserver
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.phy.demodulator import DecodedFrame, Demodulator, frame_span
from hfmodem.besra.phy.modulator import render_frame
from hfmodem.besra.radio import RadioLink, RollingDecoder
from hfmodem.core.wav import read_pcm
from .test_arq_session import Pair


FIXTURES = Path(__file__).with_name('fixtures')
if not Path(__file__).with_name('fixtures').joinpath('offair_w6ids_1216.json').exists():
    pytest.skip('offair_w6ids_1216.json is not in this tree', allow_module_level=True)
FACTS = json.loads((FIXTURES / 'offair_w6ids_1216.json').read_text())


def recording(name):
    params, pcm = read_pcm(FIXTURES / f'offair_w6ids_1216_{name}.flac')
    assert params.framerate == 48000 and params.sampwidth == 2 and params.nchannels == 1
    return np.frombuffer(pcm, '<i2').astype(np.float32) / 32768


@pytest.mark.parametrize('block_ms', [50, 100])
@pytest.mark.parametrize('poll_phase_ms', [0, 25])
@pytest.mark.parametrize('deadline', [86.4, FACTS['flown_idle_s']])
def test_recorded_break_wins_over_idle(block_ms, poll_phase_ms, deadline):
    audio = recording('break')
    assert len(audio) == 18 * 48000
    modem = BesraModem(bandwidth=2000, burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent, received = [], []

    def send(ft, payload, sid):
        sent.append((now, ft, payload, sid))
        link._rx.key_down()
        return 0.47

    link = RadioLink(modem)
    modem.send = send
    now = 72.0
    modem.connect('W6IDS')
    session = modem._session
    sid = session._session
    assert sid == FACTS['session']
    session.on_receive(0x3c, b'\x18' * 3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    session._state = ArdopState.IDLE
    sent.clear()
    heard = link._rx._on_frame

    def observe(pos, frame):
        received.append((now, 72 + pos / 12000, frame))
        heard(pos, frame)

    link._rx._on_frame = observe
    # Reproduce the logged local TX/mute history through the third IDLE. After
    # its unkey, live tick decides what to transmit; the bad fourth IDLE is NOT
    # imposed. Both 86.776 (flown) and 86.4 (inside the acquired BREAK's guard)
    # must yield to the same peer turn.
    mutes = FACTS['muted_intervals'][:4]
    block = block_ms * 48
    captures = {end: max(0, end-block) for end in range(block, len(audio)+1, block)}
    polls = range(poll_phase_ms * 48, len(audio)+1, 2400)
    for position in sorted(set(captures) | set(polls)):
        now = 72 + position / 48000
        modem._clock = session._now = now
        if position in captures:
            start = captures[position]
            muted = any(72 + start/48000 < b and now > a for a, b in mutes)
            if muted and not link.muted:
                link._rx.key_down()
            link.muted = muted
            link._capture(audio[start:position])
        if position in polls:
            if now < 85.1:
                link._rx.pump()
                session._next_chirp = deadline
            else:
                # Timer caller comes first: it must drain queued capture itself.
                modem.tick(now)
                link._rx.pump()  # The independent receive thread may run second.
        if sent:
            break
    assert [row[1] for row in sent] == [0xff], sent
    assert modem.state == ArdopState.IRS
    breaks = [row for row in received if row[2].ok and row[2].type == BREAK]
    assert len(breaks) == 1
    dispatch, header, _ = breaks[0]
    assert header == pytest.approx(FACTS['break_header_s'], abs=0.01)
    assert header + 0.2 + 0.25 <= dispatch <= header + 0.2 + 0.45
    assert dispatch < FACTS['flown_idle_s']
    assert link._rx._n == position - (position % block)


@pytest.mark.parametrize('block_ms', [10, 50, 100])
def test_recorded_greeting_dispatch_is_prompt_and_safe(block_ms):
    audio = recording('greeting')
    got = []
    modem = BesraModem(bandwidth=2000, burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent = []
    modem.send = lambda ft, payload, sid: sent.append(ft) or 0.47
    modem.connect('W6IDS')
    session = modem._session
    session.on_receive(0x3c, b'\x18'*3, 13, True)
    session.on_receive(0xff, b'', 13, True)
    session.on_receive(BREAK, b'', 13, True)
    sent.clear()
    link = RadioLink(modem)
    link._rx._on_observed = lambda pos, f: got.append((now, pos, f))
    block = block_ms * 48
    for end in range(block, len(audio)+1, block):
        now = end / 48000
        link._capture(audio[end-block:end])
        if end % 2400 == 0:
            modem.tick(now)
            link._rx.pump()  # The independent receive thread can run second.
        if any(f.ok and f.type == 0x51 for _, _, f in got):
            break
    dispatch, pos, frame = next(row for row in got if row[2].ok and row[2].type == 0x51)
    assert len(frame.payload) == 128
    assert len(sent) == 1 and 0xe0 <= sent[0] <= 0xff
    body_end = (pos + frame_span(frame.type)) / 12000
    # Unknown trailer remains bounded at 210 ms; 40 ms settling gives the stock
    # 250 ms guard. One capture block and one acquisition step may round it up.
    assert 0.25 <= dispatch - body_end <= 0.45


def test_masked_local_audio_keeps_capture_positions_and_cannot_decode():
    got = []
    rx = RollingDecoder(Demodulator(expect_session=lambda: 13),
                        lambda pos, f: got.append((pos, f)), resample=False)
    own = render_frame(BREAK, session_id=13)
    rx.push(own, muted=True)
    rx.key_down()
    assert rx.keyed_at == len(own)
    rx.push(np.zeros(12000, dtype='<i2'))
    rx.pump()
    assert rx._n == len(own) + 12000
    assert not got
    assert not np.any(rx._buf)


@pytest.mark.parametrize('after_data', [False, True])
def test_first_idle_uses_response_dispatch_not_repeat_delay(after_data):
    pair = Pair(bandwidth=2000)
    pair.connect()
    if after_data:
        pair.caller.queue_data(b'proposal')
        pair.pump()
    pair.relay.log.clear()
    pair.tick(0.05)
    assert pair.relay.log == [('W9SSJ', IDLE)]
    first_due = pair.caller._next_chirp
    pair.tick(1.99)
    assert pair.relay.log == [('W9SSJ', IDLE)]
    pair.tick(0.02)
    assert pair.relay.log == [('W9SSJ', IDLE), ('W9SSJ', IDLE)]
    assert first_due == pytest.approx(2.05)


def test_receiving_break_queued_at_timer_poll_precedes_idle():
    modem = BesraModem(burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent = []
    modem.send = lambda ft, payload, sid: sent.append(ft) or 0.47
    modem.connect('W6IDS')
    session = modem._session
    sid = session._session
    session.on_receive(0x3a, b'\x18'*3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    sent.clear()
    link = RadioLink(modem)
    frame = DecodedFrame(type=BREAK, session_id=sid, ok=True, offset=12000)
    link._rx._demod.decode = lambda window, at=0: [frame]
    link._capture(np.zeros(48000*2, dtype=np.float32))
    modem.tick(2.0)
    assert sent == [_dataack_for(100)]
    assert modem.state == ArdopState.IRS


def test_capture_arriving_during_decode_is_inspected_before_timer():
    modem = BesraModem(burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent = []
    modem.send = lambda ft, payload, sid: sent.append(ft) or 0.47
    modem.connect('W6IDS')
    session = modem._session
    sid = session._session
    session.on_receive(0x3a, b'\x18'*3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    sent.clear()
    link = RadioLink(modem)

    def during_decode(window, at=0):
        link._capture(np.zeros(4800, dtype=np.float32))
        return []

    link._rx._demod.decode = during_decode
    link._capture(np.zeros(4800, dtype=np.float32))
    modem.tick(2.0)
    assert sent == [], 'new capture must be inspected before the IDLE timer'
    link._rx._demod.decode = lambda window, at=0: []
    modem.tick(2.1)
    assert sent == [IDLE], 'an inspected quiet queue must not starve timers'


def test_polled_ack_schedules_data_from_current_clock():
    modem = BesraModem(burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent = []
    modem.send = lambda ft, payload, sid: sent.append(ft) or 1.0
    modem.connect('W6IDS')
    session = modem._session
    sid = session._session
    session.on_receive(0x3a, b'\x18'*3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    modem.transmit(bytes(96))
    in_process = session._in_process
    sent.clear()
    link = RadioLink(modem)
    frame = DecodedFrame(type=0xff, session_id=sid, ok=True, offset=12000)
    link._rx._demod.decode = lambda window, at=0: [frame]
    link._capture(np.zeros(48000*2, dtype=np.float32))
    modem.tick(10.0)
    assert modem.queued == 96 - in_process
    assert len(sent) == 1, 'the new DATA must not immediately repeat on a stale clock'
    assert session._next_data_repeat == pytest.approx(10 + 1 + session._data_interval)


def test_live_timer_refreshes_clock_before_inspecting_due_idle(monkeypatch):
    modem = BesraModem(burst=False)
    modem.set_mycall('W9SSJ')
    modem.start(Mock(spec=ModemObserver))
    sent = []
    modem.send = lambda ft, payload, sid: sent.append(ft) or 0.47
    modem.connect('W6IDS')
    session = modem._session
    sid = session._session
    session.on_receive(0x3a, b'\x18'*3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    session._next_chirp = 2.5
    sent.clear()
    link = RadioLink(modem)
    # Ordinary acquisition last inspected capture at 2.0 s. A newly readable
    # BREAK is in the next block, short of another regular acquisition step.
    link._rx._n = link._rx._pushed = link._rx._decoded_to = 2 * 48000
    link._rx._buf = np.zeros(2 * 48000, dtype=np.float32)
    frame = DecodedFrame(type=BREAK, session_id=sid, ok=True, offset=18000)
    link._rx._demod.decode = lambda window, at=0: [frame]
    link._capture(np.zeros(4800, dtype=np.float32))
    # The caller sampled 2.0 before waiting for the receive lock; acquiring it
    # at 3.0 makes IDLE due. The fresh clock must govern forced RX inspection.
    modem._t0 = 0.0
    monkeypatch.setattr('hfmodem.besra.arq.modem.time.monotonic', lambda: 3.0)
    modem._running = True
    try:
        modem.tick(2.0)
    finally:
        modem._running = False
    assert sent == [_dataack_for(100)]
    assert modem.state == ArdopState.IRS
    assert session._now == 3.0
