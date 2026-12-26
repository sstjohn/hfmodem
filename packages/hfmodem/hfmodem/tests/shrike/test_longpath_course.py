# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One longpath mail contact in audio, call to close, over growing paths.

The caller is the whole `onair` session on the bench clock. The gateway is the
staged called station with its own link, clock and mailbox. Each end hears only
what the other keyed, `path` milliseconds later there and back. The gateway
turns around in 65 ms; the rest of its 105 is path as well. 140 ms there and
back is about 13,000 miles, past the far side of the Earth; at 150 its word runs
into our next PTT. At -40 the gateway is next door.

Real stations keep this grid: KJ5XF's longpath call to VY2XU (14120 kHz,
2026-12-03 18:25Z, two receivers) went from PACTOR-1 into PACTOR-3 SL1 at 1.4 s.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, spec
from hfmodem.shrike.arq import IRS, State
from hfmodem.shrike.staged_runtime import StagedPactorRuntime
from hfmodem.tests.shrike.onair_support import _Bench, _Rig
from hfmodem.winlink.message import compose
from hfmodem.winlink.session import B2FSession

FS = onair.FS
MYCALL, GATEWAY = 'W9SSJ', 'K7ABC'
TURNAROUND_MS, OWN_MS = 105, 65
BODY = ' '.join(f'line {n} of the longpath message' for n in range(40))


class _Gateway:
    """The far station, its transmissions and its mailbox."""

    def __init__(self, delay, level=3):
        self.delay = delay
        self.station = StagedPactorRuntime(mycall=GATEWAY, level=level)
        self.mail = B2FSession(GATEWAY, role='answering', target=MYCALL)
        self.heard, self.sent = [], []
        self.pending, self.keyed = [], set()
        self.sequence, self.greeted, self.linked_as = 0, False, None
        self.protocols = []

    def _host(self, command, argument=None):
        ack = self.station.host(self.station.sample, self.sequence, command, argument)
        self.sequence += 1
        return ack

    def _say(self, data, air):
        self._note(self._host('data', data), air)
        if self.station.ptc.arq.role == IRS:
            self._note(self._host('breakin'), air)
        self._note(self._host('over'), air)

    def _note(self, ack, air):
        self.pending.extend(ack.transmissions)
        if ack.delivery:
            reply = self.mail.feed(ack.delivery)
            if reply:
                self.replies.append(reply)

    def _serve(self, s, air):
        if s.ptc.arq.state == State.CONNECTED and not self.greeted:
            self.greeted, self.linked_as = True, s.ptc.arq.connect_variant
            self._say(self.mail.start(), air)
        if s.ptc.arq.state == State.CONNECTED and s.ptc.protocol not in self.protocols[-1:]:
            self.protocols.append(s.ptc.protocol)
        while self.replies:
            self._say(self.replies.pop(0), air)

    def run(self, to, air):
        """Live up to sample `to`, hearing `heard` and keying into `air`."""
        s = self.station
        self.replies = []
        for _ in range(400_000):
            due = s.next_event_sample()
            if s.sample >= to and (due is None or due > s.sample):
                return
            stop = min(n for n in (s.sample + 480, max(to, s.sample), due) if n is not None)
            pcm = np.zeros(stop - s.sample, np.float32)
            for at, audio in self.heard:
                lo, hi = max(s.sample, at), min(stop, at + audio.size)
                if lo < hi:
                    pcm[lo - s.sample:hi - s.sample] += audio[lo - at:hi - at]
            self._note(s.complete(stop), air)
            if s._pending is not None:
                burst, keyed = s._pending[0], s._pending[3]
                if keyed is None:
                    self._note(s.complete_tx(burst.token, stop, 'refused'), air)
                else:
                    if keyed and burst.token.sequence not in self.keyed:
                        self.keyed.add(burst.token.sequence)
                        self.sent.append((burst.start_sample, burst.end_sample))
                        at = burst.start_sample + self.delay
                        air[at:at + burst.pcm.size] += .1 * burst.pcm[:max(0, air.size - at)]
                    if burst.end_sample == stop:
                        self._note(s.complete_tx(burst.token, stop), air)
            self._note(s.receive(stop, pcm), air)
            self._note(s.dispatch_host(stop), air)
            self._serve(s, air)
            self._note(s.timers(stop), air)
            self._note(s.barrier(stop), air)
        raise AssertionError('the gateway stopped advancing')


class _Air(_Bench):
    gateway = None
    _keying = False

    def _advance(self, to):
        super()._advance(to)
        if self.gateway is not None and not self._keying:
            self.gateway.run(self.now, self.audio)

    def transmit(self, audio, **kw):
        self._keying = True
        try:
            first, end = super().transmit(audio, **kw)
        finally:
            self._keying = False
        peak = np.abs(audio).max() or 1.
        self.ours.append((first, np.asarray(audio, np.float32)))
        self.gateway.heard.append((first + self.gateway.delay,
                                   np.asarray(audio, np.float32) * (.1 / peak)))
        self.gateway.run(self.now, self.audio)
        return first, end


def _contact(monkeypatch, tmp_path, path_ms):
    delay = round((TURNAROUND_MS - OWN_MS + path_ms) / 2 * FS / 1000)
    air = _Air(seconds=400., d=(TURNAROUND_MS + path_ms) / 1000)
    air.audio += np.random.default_rng(5).normal(0, .001, air.audio.size).astype(np.float32)
    air.ours, air.gateway = [], _Gateway(delay)
    hosts = []

    class Host(onair.PtcHost):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            hosts.append(self)

    note = tmp_path / 'note.b2f'
    note.write_bytes(compose(MYCALL, 'N0CALL@example.test', 'longpath', BODY).render())
    monkeypatch.setattr(onair, 'PtcHost', Host)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: air)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair.ota, 'Rig', _Rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(sys, 'argv', [
        'shrike.onair', '--transmit', '--mycall', MYCALL, '--dxcall', GATEWAY,
        '--dial', '14100000', '--serial', os.devnull, '--outdir', str(tmp_path / 'out'),
        '--connect', 'longpath', '--p3-mail', '--long-cycle', '--p1-grant-only',
        '--p1-status-bits45', '3', '--p3-entry', 'template',
        '--mail-send', str(note), '--mail-out', str(tmp_path / 'mail')])
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        onair.main()
    return air, hosts[0], log.getvalue()


@pytest.mark.parametrize('path_ms', [-40, -20, 30, 60, 120, 140])
def test_a_longpath_mail_contact_from_call_to_close(monkeypatch, tmp_path, path_ms):
    air, host, log = _contact(monkeypatch, tmp_path, path_ms)
    gateway = air.gateway
    peer = gateway.station.ptc
    tail = log[-6000:]

    _, call = air.ours[0]
    assert [found.variant for _, found in p1rx.search_calls(
        np.pad(call, (2400, 2400)), GATEWAY)] == ['Longpath']
    assert '** CONNECTED to' in log, tail
    assert host.arq.last_connect == (GATEWAY, 'longpath') and gateway.linked_as == 'longpath'
    assert gateway.protocols[-1] == spec.Protocol.PACTOR3, tail

    # The message crosses whole, and both ends used the 4.2 s cycle.
    assert [BODY in m.body.decode('latin-1') for m in gateway.mail.inbox] == [True], tail
    assert any(audio.size > 3 * FS for _, audio in air.ours), tail

    # Nothing of either station's stands on the other's: a collision would be
    # hidden by the repeat that mends it.
    for ours, audio in air.ours:
        for start, end in gateway.sent:
            assert (end + gateway.delay <= ours
                    or start + gateway.delay >= ours + audio.size), (ours, start, tail)

    assert 'the goodbye was QRT acknowledged' in log, tail
    assert peer.arq.state in (State.DISCONNECTED, State.LISTENING), tail


@pytest.mark.parametrize('variant, late_ms, read', [
    ('normal', 125, True), ('normal', 275, False), ('longpath', 125, True), ('longpath', 275, True)])
def test_the_grid_read_reaches_as_late_as_the_cycle_holds_a_word(variant, late_ms, read):
    from hfmodem.shrike import pactor1
    from hfmodem.tests.shrike.onair_support import _Session
    host = _Session().host
    host.arq.connect_variant = variant
    word = onair._trim_silence(np.asarray(pactor1.control_signal(pactor1.CS_ACK_A), np.float32))
    air = np.random.default_rng(2).normal(0, .001, round(.45 * FS)).astype(np.float32)
    at = round(late_ms * FS / 1000)
    air[at:at + word.size] += .2 * word
    got = onair._anchored_answer(air, 0, onair._longpath_n(host))
    assert (got is not None and got[0].index == pactor1.CS_ACK_A) is read
