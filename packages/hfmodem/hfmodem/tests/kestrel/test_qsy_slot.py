# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CHAT caller whose last invitation burst got no answer on the calling dial."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.contact import vchat as v
from hfmodem.contact.chat_session import received_retune_adapter
from hfmodem.contact.slots import shift_burst
from hfmodem.core.wav import source
from hfmodem.kestrel.host.audio_runtime import AudioHostRuntime
from hfmodem.kestrel.host.busy_gate import BandGate
from hfmodem.kestrel.host.vara_modem import VaraHostModem
from hfmodem.kestrel.tx import varahf2300_tx as TX
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M
from hfmodem.tests.contact.test_vchat import Desk
from hfmodem.tests.evidence import require_input
from .test_receive_context_runtime import Transport
from .test_vara_host_modem import Observer

CF, SLOT = 7_105_000, 7_104_250


@pytest.fixture(scope='module')
def slot():
    path = Path(__file__).with_name('fixtures') / 'qsy-slot-1230' / 'kq4qwh-slot1.flac'
    rate, x = wavfile.read(source(require_input(path)))
    assert rate == M.FS and x.dtype == np.int16
    return x.astype(float) / 2048


class Link(Transport):
    def __init__(self, desk, bw):
        super().__init__()
        self.sent = []
        self.gate = BandGate()
        self.busy = False
        self.desk = desk
        self.owner = AudioHostRuntime(self, clock=desk.host.client.clock)
        self.modem = self.owner.modem = VaraHostModem(
            self, bandwidth=bw, clock=self.owner.clock, station_options={'clock': self.owner.clock})
        observer = Observer()
        observer.modem_bitrate = lambda *args: None
        observer.modem_buffer = lambda depth: desk.host.lines(f'BUFFER {depth}')
        observer.modem_disconnected = lambda: desk.host.lines('DISCONNECTED')
        self.modem.start(observer)
        self.modem._connected = self.modem._intent_active = True
        h = self.hs = self.modem.station
        h.chat = True
        h.role, h.caller, h.called = 'initiator', 'W9SSJ', 'KQ4QWH'
        h.state, h.step, h.turn = A.VaraState.CONNECTED, A._I_CONNECTED, A._TURN_OURS
        h._link_high_speed = True
        if bw == '500':
            h._rec500 = 0
        h._start_compression('TEXT')
        h._lead = TX.VB6Rnd(F.lead_state(h.caller, False, bw))
        desk.flow.received_retune_steps = received_retune_adapter(
            self.owner, desk.host.client, desk.tunes.append, lambda: not desk.line,
            completed=desk.flow.received_tuned)
        desk.host.data.respond = self.write
        desk.session.command('/call KQ4QWH')
        desk.receive('<AWQ>')
        desk.drive(lambda: bool(desk.texts))
        assert desk.texts == ['25 <QSYF>000007104250</QSYF>']
        self.owner.step()

    def write(self, payload):
        if payload.startswith(b'25 <QSYF>'):
            self.modem.transmit(payload)
        else:
            assert self.desk.flow.dial == SLOT
            self.desk.host.lines('BUFFER 0')
            if payload == v.frame_message('<TL>'):
                self.desk.host.data.incoming.append(v.frame_message('<QSYR>'))

    def tx(self, samples):
        self.sent.append((self.desk.flow.dial, samples))

    def channel_active(self, bw):
        return self.busy or self.gate.active

    def final(self):
        for count in (9, 18):
            self.hs._continue_frame = (self.hs._tx_pending, 6 if count == 18 else 0)
            self.hs._took_over_continue()
            self.owner.step()
            assert self.modem.confirmed_total == count
        assert self.hs._final_short_over() and self.modem.unacknowledged == 10
        self.desk.tick()

    def play(self, x):
        for start in range(0, len(x), 4800):
            chunk = x[start:start+4800]
            self.gate.push(chunk)
            self.chunks.append((self.input_clock, chunk))
            self.desk.host.now += len(chunk) / M.FS
            self.owner.step()
            self.desk.tick()


@pytest.fixture
def link(tmp_path, request):
    bw = getattr(request, 'param', '500')
    desk = Desk(int(bw), mailbox=tmp_path, **{
        'CONNECT W9SSJ KQ4QWH': ['OK', f'CONNECTED W9SSJ KQ4QWH {bw}', 'SN +8']})
    desk.flow.band = 40
    desk.flow.dial = CF
    try:
        yield Link(desk, bw)
    finally:
        desk.session.quit()
        desk.session.parking.store.close()


def test_follow_from_calling_dial(link, slot):
    link.final()
    desk = link.desk
    link.play(slot[:2*M.FS])
    assert desk.tunes == [SLOT] and link.modem.unacknowledged == 10
    assert any('listening for KQ4QWH' in line for line in desk.said)
    link.play(shift_burst(slot[2*M.FS:], 750))
    desk.drive()
    assert desk.tunes == [SLOT] and desk.flow.state == v.State.CONNECTED
    assert link.modem.confirmed_total == 28 and link.modem.unacknowledged == 0
    assert desk.texts[1] == '4 <TL>' and desk.texts[2].startswith('15 de W9SSJ')
    assert [hz for hz, _ in link.sent if hz == SLOT] == [SLOT]


def idle_for(call, bw='500'):
    idle = M.synth_burst(call, F.for_bw(F.SESSION_TURN_IDLE_RESPONDER, bw))
    return np.r_[np.zeros(9600), idle, np.zeros(24000)]


def last_look(link):
    link.desk.host.now += link.hs.closes_in() - 7
    link.owner.step()
    link.desk.tick()
    assert link.desk.tunes == [SLOT] and link.hs.io.listen_only


def test_last_look_finds_the_station_outside_the_old_passband(link, slot):
    link.final()
    last_look(link)
    link.play(shift_burst(slot[:2*M.FS], 750))
    link.owner.step()
    link.desk.drive()
    assert link.desk.tunes == [SLOT] and link.desk.flow.state == v.State.CONNECTED
    assert link.modem.confirmed_total == 28 and link.desk.texts[1] == '4 <TL>'


@pytest.mark.parametrize('occupant', ['other', 'busy', 'carrier', 'silence'])
def test_last_look_never_keys_or_credits_without_a_clear_answer(link, slot, occupant):
    link.final()
    link.play(shift_burst(idle_for('N0BBS'), -750))
    assert not link.desk.tunes and link.modem.unacknowledged == 10
    last_look(link)
    count = len(link.sent)
    if occupant == 'other':
        link.play(idle_for('N0BBS'))
    elif occupant == 'busy':
        link.busy = True
        link.play(shift_burst(slot[:2*M.FS], 750))
        link.busy = False
        link.owner.step()
    elif occupant == 'carrier':
        samples = shift_burst(slot[:2*M.FS], 750)
        samples[-14400:] += .4 * np.sin(2 * np.pi * 1500 * np.arange(14400) / M.FS)
        link.play(samples)
        assert link.gate.active
    link.desk.host.now += 8
    link.owner.step()
    link.owner.step()
    link.desk.tick()
    assert len(link.sent) == count and link.modem.confirmed_total == 18
    assert not link.desk.host.client.connected and link.desk.flow.dial == CF
    assert len(link.desk.texts) == 1


def test_unfinished_invitation_never_follows_or_probes(link, slot):
    link.play(slot[:2*M.FS])
    link.desk.host.now += link.hs.closes_in() - 5
    link.owner.step()
    assert not link.desk.tunes and link.modem.unacknowledged == 28


def test_ordinary_ack_keeps_normal_move(link):
    link.final()
    link.hs._took_control_burst(idle=True)
    link.owner.step()
    link.desk.drive()
    assert link.desk.tunes == [SLOT] and link.desk.flow.state == v.State.CONNECTED
    assert link.hs.qsy_watch is None and not link.hs.io.listen_only


@pytest.mark.parametrize('link', ['2300', '2750'], indirect=True)
def test_wide_last_look(link):
    last_look(link)
    link.play(idle_for('W9SSJ', link.hs.bw))
    link.owner.step()
    link.desk.drive()
    assert link.desk.tunes == [SLOT] and link.desk.flow.state == v.State.CONNECTED
    assert link.modem.confirmed_total == 28


def test_correct_call_on_another_slot_does_not_move_us(link):
    link.final()
    link.play(shift_burst(idle_for('W9SSJ'), 750))
    assert not link.desk.tunes and link.modem.confirmed_total == 18


def test_last_look_waits_for_unkey_and_honours_cancellation(link):
    link.final()
    link.desk.line = True
    link.desk.host.now += link.hs.closes_in() - 8
    link.owner.step()
    assert not link.desk.tunes
    link.desk.line = False
    last_look(link)
    count = len(link.sent)
    link.desk.session.command('/stop')
    link.owner.step()
    assert len(link.sent) == count and link.hs.qsy_watch is None
