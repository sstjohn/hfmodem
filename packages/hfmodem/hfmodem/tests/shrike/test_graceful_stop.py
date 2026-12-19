# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Real local signals on a synthetic connected flight; no hardware is opened."""
import os
import signal
import sys

import pytest

from hfmodem.core import cwid
from hfmodem.shrike import onair, pactor1
from hfmodem.tests.shrike.test_armdefaults import BASE
from hfmodem.tests.shrike.test_beacon import stop_handler  # noqa: F401
from hfmodem.tests.shrike.test_grid import _Rig
from hfmodem.tests.shrike.test_identify import Clock
from hfmodem.tests.kestrel.test_station_id import _decode

SIGUSR1 = getattr(signal, 'SIGUSR1', None)

pytestmark = [pytest.mark.posix_only('SIGUSR1 is a POSIX local stop'),
              pytest.mark.usefixtures('stop_handler')]


def flight(tmp_path, monkeypatch, *, first=SIGUSR1, second=None,
           failure=None, optional=False, second_stage='cw', unconfirmed=False):
    clock, rig, events = Clock(), _Rig(), []
    current = {}
    signalled = False
    emit = onair.RadioTx._tx
    guard = onair._id_guard_step

    def transmit(tx, audio, what, *args, **kwargs):
        current.update(tx=tx, what=what)
        if kwargs.get('identification'):
            assert kwargs.get('strict_guard')
            events.append(('id', what))
        result = emit(tx, audio, what, *args, **kwargs)
        events.append(('completed', what))
        return result

    def id_guard(*args, **kwargs):
        events.append(('guard', current['what']))
        if failure == 'guard':
            return 'synthetic guard refusal', args[2] + 1
        return guard(*args, **kwargs)

    def key(on):
        nonlocal signalled
        rig.edges.append(on)
        what, tx = current['what'], current['tx']
        events.append(('key' if on else 'unkey', what))
        if on and what.startswith('ID '):
            if second is not None and second_stage == 'cw':
                os.kill(os.getpid(), second)
            if failure == 'rig':
                raise onair.PttError('synthetic key failure')
        elif on and tx.host.arq.state == onair.State.CONNECTED and not signalled:
            signalled = True
            if unconfirmed:
                tx.host.arq.retain_unconfirmed('local stop')
            events.append(('signal', what))
            os.kill(os.getpid(), first)
            # A first SIGUSR1 returns while the burst is still keyed.
            events.append(('signal-returned', what))
            if second is not None and second_stage == 'burst':
                os.kill(os.getpid(), second)
        return True

    def peer(clock, end):
        cs = onair._trim_silence(pactor1.control_signal(pactor1.CS_SPEED))
        at = end + round(.095 * onair.FS)
        clock.audio[at:at + len(cs)] = cs

    clock.peer = peer
    monkeypatch.setattr(rig, 'ptt', key)
    monkeypatch.setattr(rig, 'stop', lambda: events.append(('stop', None)))
    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: clock)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(onair.RadioTx, '_tx', transmit)
    monkeypatch.setattr(onair, '_id_guard_step', id_guard)

    def no_disconnect(*args, **kwargs):
        pytest.fail('a local stop must not request a protocol disconnect')

    # Inspect the host at emission so this assertion also covers the real ARQ.
    original_init = onair.PtcHost.__init__

    def init(host, *args, **kwargs):
        original_init(host, *args, **kwargs)
        monkeypatch.setattr(host.arq, 'on_host_disconnect', no_disconnect)

    monkeypatch.setattr(onair.PtcHost, '__init__', init)
    monkeypatch.setattr(sys, 'argv', BASE + [
        '--transmit', '--serial', os.devnull, '--dial', '7100000',
        '--outdir', str(tmp_path / 'capture'), '--pactor1-only',
        '--hold', '30', '--max-cycles', '10', '--max-key', '20',
        *(['--cwid-optional'] if optional else [])])
    previous = signal.getsignal(SIGUSR1)
    status = onair.main_refusing()
    assert signal.getsignal(SIGUSR1) == previous
    assert signalled and clock.closed
    assert events[-1] == ('stop', None)
    return status, events, clock, current['tx']


@pytest.mark.parametrize('optional', [False, True])
def test_usr1_finishes_burst_then_keys_guarded_cw_and_exits_three(
        tmp_path, monkeypatch, capsys, optional):
    status, events, clock, tx = flight(tmp_path, monkeypatch, optional=optional)
    assert status == 3
    at = next(i for i, e in enumerate(events) if e[0] == 'signal')
    burst = events[at][1]
    assert events[at + 1:at + 4] == [
        ('signal-returned', burst), ('unkey', burst), ('completed', burst)]
    after = events[at + 4:]
    assert [e for e in after if e[0] == 'key'] == [('key', 'ID W9SSJ')]
    assert next(i for i, e in enumerate(after) if e[0] == 'guard') < after.index(('key', 'ID W9SSJ'))
    expected = onair._trim_silence(cwid.audio(
        'W9SSJ', tone_hz=sum(onair.occupied_hz('pactor')) / 2))
    assert len(clock.sent[-1]) == len(expected)
    assert _decode(clock.sent[-1], cwid.WPM) == 'W9SSJ'
    assert tx.keyed[-1][1] == pytest.approx(cwid.duration('W9SSJ'), abs=.01)
    assert tx.host.arq.state == onair.State.CONNECTED
    log = capsys.readouterr().out
    assert 'stopped locally, identified' in log and 'verdict:' in log
    assert 'IDENTIFICATION NOT CONFIRMED' not in log


@pytest.mark.parametrize('failure', ['guard', 'rig'])
def test_failed_closing_id_warns_and_does_not_report_identified(
        tmp_path, monkeypatch, capsys, failure):
    status, events, clock, tx = flight(tmp_path, monkeypatch, failure=failure)
    assert status == 1
    log = capsys.readouterr().out
    assert log.count('send W9SSJ by hand') == 1
    assert 'stopped locally, identified' not in log
    assert 'verdict:' in log
    if failure == 'guard':
        assert ('key', 'ID W9SSJ') not in events


def test_sigint_still_unkeys_without_sending_cw(tmp_path, monkeypatch, capsys):
    status, events, clock, tx = flight(tmp_path, monkeypatch, first=signal.SIGINT)
    assert status == 130
    assert not any(e[0] == 'id' for e in events)
    log = capsys.readouterr().out
    assert 'interrupted.' in log and log.count('send W9SSJ by hand') == 1
    assert 'verdict:' in log


@pytest.mark.parametrize('stage', ['burst', 'cw'])
def test_second_usr1_is_ignored_and_closing_id_completes(
        tmp_path, monkeypatch, capsys, stage):
    status, events, clock, tx = flight(
        tmp_path, monkeypatch, second=SIGUSR1, second_stage=stage)
    assert status == 3
    assert [e for e in events if e == ('key', 'ID W9SSJ')] == [('key', 'ID W9SSJ')]
    assert _decode(clock.sent[-1], cwid.WPM) == 'W9SSJ'
    log = capsys.readouterr().out
    assert 'SIGUSR1 ignored: graceful stop already in progress' in log
    assert 'stopped locally, identified' in log
    assert 'IDENTIFICATION NOT CONFIRMED' not in log


@pytest.mark.parametrize('stage', ['burst', 'cw'])
def test_sigint_during_stop_uses_interrupt_path(
        tmp_path, monkeypatch, capsys, stage):
    status, events, clock, tx = flight(
        tmp_path, monkeypatch, second=signal.SIGINT, second_stage=stage)
    assert status == 130
    log = capsys.readouterr().out
    assert log.count('send W9SSJ by hand') == 1
    assert 'stopped locally, identified' not in log


@pytest.mark.parametrize('committed', [False, True])
def test_stop_withdraws_queued_p3_reply_or_finishes_committed_burst(tmp_path, committed):
    from hfmodem.tests.shrike.p3_reply_support import arm_reply, receiving
    _, tx, live, grid = receiving(tmp_path)
    arm_reply(tx, live, grid, 2)
    if committed:
        live.now = live.pos = grid.boundary(2) - 1000  # PTT is already up.
    before = len(live.emissions)
    with onair._local_stop_signal(tx):
        os.kill(os.getpid(), SIGUSR1)
        with pytest.raises(onair._LocalStop):
            onair._check_local_stop(tx)
        tx.cancel_pending_cs()
        tx.settle_p3_reply()
        assert len(live.emissions) == before + int(committed)
        assert tx._p3_armed is None and live.armed_at is None
        with pytest.raises(onair._LocalStop):
            tx.arm_p3_reply()
        tx.identify('W9SSJ')
        assert len(live.emissions) == before + int(committed) + 1


def test_identified_stop_keeps_status_three_and_reports_unconfirmed_payload(
        tmp_path, monkeypatch, capsys):
    status, _, _, tx = flight(tmp_path, monkeypatch, unconfirmed=True)
    assert status == 3
    retained = tx.host.arq.transfer_unconfirmed
    assert retained is not None
    assert (tmp_path / 'capture' / 'p3-transfer-unconfirmed.bin').read_bytes() == (
        retained['field'] + retained['suffix'])
    log = capsys.readouterr().out
    assert 'stopped locally, identified; transfer unconfirmed' in log
    assert 'verdict: transfer unconfirmed' in log


def test_help_documents_local_stop_signal_and_status():
    help_text = onair.build_parser().format_help()
    assert 'SIGUSR1' in help_text and 'exit 3 if identified' in help_text
    assert 'no protocol disconnect' in help_text
