# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The standalone ID opens only fake devices, using the real guarded TX path."""
import os
import sys

import numpy as np
import pytest

from hfmodem.core import cwid
from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_grid import _Rig
from hfmodem.tests.shrike.test_identify import Clock
from hfmodem.tests.kestrel.test_station_id import _decode


@pytest.fixture
def station(tmp_path, monkeypatch):
    rig, clock, events = _Rig(), Clock(), []
    emit, guard = onair.RadioTx._tx, onair._id_guard_step

    def transmit(tx, audio, what, *args, **kwargs):
        assert kwargs['identification'] and kwargs['strict_guard']
        events.append(('burst', what))
        return emit(tx, audio, what, *args, **kwargs)

    def guarded(*args, **kwargs):
        events.append(('guard', None))
        return guard(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail('ID-only entered a call or listening phase')

    def stop():
        # Match Rig.stop's belt-and-braces unkey when a key attempt failed.
        if rig.edges and rig.edges[-1]:
            rig.ptt(False)
        events.append(('stop', None))

    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: clock)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(onair.RadioTx, '_tx', transmit)
    monkeypatch.setattr(onair, '_id_guard_step', guarded)
    monkeypatch.setattr(onair.RadioTx, 'connect_burst', forbidden)
    monkeypatch.setattr(onair.RadioTx, 'prepare_p1_setup', forbidden)
    monkeypatch.setattr(onair, '_await_call', forbidden)
    monkeypatch.setattr(rig, 'stop', stop)
    monkeypatch.setattr(sys, 'argv', [
        'onair', '--id-only', '--transmit', '--mycall', 'W9SSJ',
        '--serial', os.devnull, '--dial', '7100000',
        '--outdir', str(tmp_path / 'capture'), '--max-key', '20',
        '--tx-drive', '0.3', '--p1-drive', '1'])
    return rig, clock, events


@pytest.mark.parametrize('idcall', [None, 'K1ABC'])
@pytest.mark.parametrize('p1_drive', [1, .4])
def test_id_only_keys_one_guarded_cw_burst_and_exits_zero(station, capsys, idcall, p1_drive):
    rig, clock, events = station
    sys.argv += ['--p1-drive', str(p1_drive)]
    if idcall:
        sys.argv += ['--idcall', idcall, '--cwid-optional']
    call = idcall or 'W9SSJ'
    assert onair.main_refusing() == 0
    assert rig.edges == [True, False]
    assert len(clock.sent) == 1 and clock.closed
    assert _decode(clock.sent[0], cwid.WPM) == call
    expected = onair._trim_silence(cwid.audio(
        call, tone_hz=sum(onair.occupied_hz('pactor')) / 2))
    assert len(clock.sent[0]) == len(expected)
    assert np.max(np.abs(clock.sent[0])) == pytest.approx(.3 * p1_drive)
    assert events.index(('guard', None)) < events.index(('burst', f'ID {call}'))
    assert events[-1] == ('stop', None)
    log = capsys.readouterr().out
    assert 'verdict: CW identification confirmed' in log
    assert 'IDENTIFICATION NOT CONFIRMED' not in log
    assert 'connecting ' not in log and 'listening ' not in log


@pytest.mark.parametrize('failure', ['guard', 'audio', 'key_limit', 'qsy', 'rig', 'open'])
def test_id_only_failure_reports_unconfirmed_and_exits_nonzero(
        station, monkeypatch, capsys, failure):
    rig, clock, events = station
    if failure == 'guard':
        monkeypatch.setattr(onair, '_id_guard_step',
                            lambda *a, **kw: ('synthetic guard refusal', a[2] + 1))
    elif failure == 'audio':
        clock.failure = RuntimeError('synthetic audio failure')
    elif failure == 'key_limit':
        sys.argv += ['--max-key', '1']
    elif failure == 'qsy':
        monkeypatch.setattr(rig, 'get_freq', lambda: '7200000')
    elif failure == 'rig':
        def refuse_key(on):
            rig.edges.append(on)
            if on:
                raise onair.PttError('synthetic rig failure')
        monkeypatch.setattr(rig, 'ptt', refuse_key)
    else:
        def refuse_audio(*args, **kwargs):
            raise RuntimeError('synthetic audio open failure')
        monkeypatch.setattr(onair, '_LiveInput', refuse_audio)
    assert onair.main_refusing() != 0
    if failure == 'rig':
        assert rig.edges == [True, False]
    else:
        assert not rig.edges
    assert events[-1] == ('stop', None)
    assert capsys.readouterr().out.count('IDENTIFICATION NOT CONFIRMED') == 1


@pytest.mark.parametrize('extra', [[], ['--listen-only', '1'], ['--preflight'],
                                 ['--tune', '1'], ['--answer', '1'],
                                 ['--replay', 'unused.wav']])
def test_id_only_refuses_nontransmitting_or_conflicting_modes(station, capsys, extra):
    rig, clock, events = station
    if extra:
        sys.argv += extra
    else:
        sys.argv.remove('--transmit')
    assert onair.main_refusing() != 0
    assert not rig.edges and not clock.sent
    assert 'IDENTIFICATION NOT CONFIRMED' in capsys.readouterr().out
