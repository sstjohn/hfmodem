# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Leaving an ARDOP mail call: what is asked of the modem, and what the call says."""
import os
import signal
import threading

import numpy as np
import pytest

from hfmodem.besra.host import run_server
from hfmodem.besra.phy.demodulator import SAMPLE_RATE
from hfmodem.besra.sim.air import StepAir
from hfmodem.core import goodbye
from hfmodem.tests.besra.test_burst import pair, run_until
from hfmodem.tests.besra.test_mail import _WiredModem, _closing, _id_samples, _mail_args
from hfmodem.winlink import B2FSession


def leave():
    return goodbye.Goodbye(seconds=1., reserve=.2)


class Quiet(_WiredModem):
    """A gateway that takes the call and then sends nothing."""

    def __init__(self, *, answers=True):
        super().__init__(B2FSession('K7ABC', role='answering', target='W9SSJ'))
        self.asked, self.answers, self.ended = [], answers, None
        self.on_link = lambda: None

    def connect(self, target, repeats=5):
        self.asked.append('connect')
        self.connected = True
        self.obs.modem_connected(target, 500)
        self.on_link()

    def purge_buffer(self):
        self.asked.append('purge')

    def disconnect(self, **kw):
        self.asked.append('disconnect')
        if self.answers:
            self.ended = 'disconnect'
            super().disconnect()

    def abort(self):
        self.asked.append('abort')
        super().abort()


def fly(tmp_path, modem, leaving):
    return run_server._run_mail(_mail_args(tmp_path, leaving=leaving), modem)


def test_during_mail_it_drops_the_queue_and_disconnects(tmp_path, capsys):
    modem, leaving = Quiet(), leave()
    modem.on_link = lambda: threading.Timer(.1, leaving.request).start()
    assert fly(tmp_path, modem, leaving) == 1
    assert modem.asked == ['connect', 'purge', 'disconnect']
    assert leaving.outcome == goodbye.CLOSED
    out = capsys.readouterr().out
    assert 'session ended: the operator closed the link before the exchange finished' in out
    assert 'mail: exchange complete' not in out


def test_a_silent_peer_is_waited_for_only_within_the_time_allowed(tmp_path):
    modem, leaving = Quiet(answers=False), leave()
    modem.on_link = leaving.request
    assert fly(tmp_path, modem, leaving) == 1
    assert modem.asked == ['connect', 'purge', 'disconnect']
    assert leaving.overdue and leaving.outcome is None


def test_a_close_the_modem_gave_up_on_is_not_called_clean(tmp_path):
    modem, leaving = Quiet(), leave()
    modem.on_link = leaving.request
    disconnect = modem.disconnect

    def unanswered(**kw):
        disconnect(**kw)
        modem.ended = 'disc_timeout'
    modem.disconnect = unanswered
    fly(tmp_path, modem, leaving)
    assert leaving.outcome is None


def test_while_calling_it_stops_the_calls(tmp_path, capsys):
    modem, leaving = Quiet(), leave()

    def call(target, repeats=5):
        modem.asked.append('connect')
        threading.Timer(.1, leaving.request).start()
    modem.connect = call
    assert fly(tmp_path, modem, leaving) == 1
    assert modem.asked == ['connect', 'abort']
    assert leaving.outcome == goodbye.NOT_LINKED
    assert 'no link — the operator stopped the call' in capsys.readouterr().out


def test_asked_before_the_first_call_nothing_is_keyed(tmp_path):
    modem, leaving = Quiet(), leave()
    leaving.request()
    fly(tmp_path, modem, leaving)
    assert 'connect' not in modem.asked


@pytest.mark.posix_only('process signals')
def test_a_ctrl_c_closes_the_link_and_still_identifies(monkeypatch, tmp_path, capsys):
    """The whole of `main`: the link is closed, and the closing ID follows the modem's stop."""
    greet = _WiredModem.connect

    def connect(modem, target, repeats=5):
        monkeypatch.setattr(modem.rms, 'start', lambda: b'')
        greet(modem, target, repeats)
        os.kill(os.getpid(), signal.SIGINT)
    monkeypatch.setattr(_WiredModem, 'connect', connect)
    events = _closing(monkeypatch, tmp_path)
    assert events.index('disconnect') < events.index('stop')
    assert events[events.index('stop') + 1:] == [('play', _id_samples())]
    out = capsys.readouterr().out
    assert 'Ctrl-G or Ctrl-C: close the link cleanly (60 s max)' in out and 'closed cleanly' in out
    assert 'IDENTIFICATION NOT CONFIRMED' not in out


class Air(StepAir):
    """One on which a transmission takes its own time, so an acknowledgement comes after its frame."""

    def __init__(self, channel):
        super().__init__(lambda samples: self.passing(samples, channel))

    def passing(self, samples, channel):
        self._clock += len(samples) / SAMPLE_RATE
        for modem in self._modems:
            modem.tick(self._clock)
        return channel(samples) if channel else samples


def linked(channel=None):
    air, a, b, ao, bo = pair(500, air=Air(channel), burst=(False, False))
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 60)
    return air, a, b, ao, bo


def test_the_real_link_closes_behind_the_frame_on_the_air():
    air, a, b, _, bo = linked()
    a.transmit(bytes(3000))
    a.purge_buffer()
    a.disconnect()
    assert run_until(air, lambda: not a.connected and not b.connected, 60)
    assert a.ended == b.ended == 'disconnect'
    assert 0 < len(bo.rx) < 3000


def test_a_link_that_is_receiving_what_it_cannot_read_closes_too(caplog):
    caplog.set_level('INFO', logger='hfmodem')

    def faded(samples):
        """Data frames keep their first second, which names the frame, and lose the rest."""
        last = [line for line in caplog.messages if line.startswith('TX ')][-1]
        if last[3].isdigit():
            samples = np.array(samples)
            samples[12000:] = 0
        return samples
    air, a, b, ao, _ = linked(faded)
    b.transmit(b'~' * 500)
    assert run_until(air, lambda: any('TX DATANAK' in line for line in caplog.messages), 120)
    a.purge_buffer()
    a.disconnect()
    assert run_until(air, lambda: not a.connected and not b.connected, 30)
    assert a.ended == 'disconnect' and b'~' not in ao.rx
