# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A recording station traces its card callbacks, says what an overflow lost, and says what held its lanes.

The card's input_overflow flag says only that a callback ran late. The trace says
when each one entered, and a collection or a held station tick sits on the same
clock beside it, so the next live session can name what made the card late.
"""
from __future__ import annotations

from collections import deque
import gc
import re
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import audio, config
from hfmodem.core.cbtrace import CallbackTrace
from hfmodem.station import process

BLOCK = 128
FS = audio.CARD_RATE_HZ
INPUT_OVERFLOW = 2          # paInputOverflow, as sounddevice's CallbackFlags carries it
LATE_S = .02


class _Times:
    __slots__ = ('currentTime', 'inputBufferAdcTime', 'outputBufferDacTime')


class _Status:
    input_overflow = output_underflow = priming_output = False
    _flags = 0

    def __bool__(self):
        return bool(self._flags)


class _Overflow(_Status):
    input_overflow = True
    _flags = INPUT_OVERFLOW


class _Card:
    """sounddevice.InputStream at four times the card's rate, `blocks` long, flagging one block.

    The flagged block arrives LATE_S after the one before, with a full collection
    run on the card thread in that gap, as a late callback would see it."""

    latency = .0103
    active = True

    def __init__(self, *, flag, blocks, callback, device, **_):
        self.flag, self.blocks, self.callback, self.device = flag, blocks, callback, device
        self.thread = threading.Thread(target=self._run, name='card', daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.active = False

    def close(self):
        pass

    def _run(self):
        indata = np.zeros((BLOCK, 1), np.float32)
        start = t0 = returned = time.monotonic()
        for n in range(self.blocks):
            if n == self.flag and n:
                gc.collect()
                # From the callback before, not its due time: on a loaded machine that one is late.
                start = returned + LATE_S - n * BLOCK / FS / 4
            wait = start + n * BLOCK / FS / 4 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            t = _Times()
            t.currentTime = time.monotonic()
            t.inputBufferAdcTime = t.outputBufferDacTime = t0 + n * BLOCK / FS
            self.callback(indata, BLOCK, t, _Overflow() if n == self.flag else _Status())
            returned = time.monotonic()
        self.active = False


def _receiving_station():
    return process.Station(config.StationConfig(
        station=config.Station(mycall='K1ABC', transmit=False, control='local',
                               regulatory='unregulated', regulatory_settings={'because': 'fake card'}),
        rig=config.Rig(cat='none'), audio=config.Audio(input='fake-in'), protocols={}))


@pytest.fixture
def card(tmp_path, monkeypatch):
    import sounddevice
    from hfmodem.core import native_capabilities
    monkeypatch.setattr(native_capabilities, 'require_station', lambda: {})
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HFMODEM_RECORDING', 'everything')
    monkeypatch.setattr(sounddevice, 'query_devices', lambda *a, **kw: {'hostapi': 0})
    monkeypatch.setattr(sounddevice, 'query_hostapis', lambda *a: {'name': 'Core Audio'})
    monkeypatch.setattr(process.devices, 'find_device', lambda name, direction, **kw: name)
    made = {}

    def run(flag, blocks):
        monkeypatch.setattr(sounddevice, 'InputStream',
                            lambda **kw: made.setdefault('card', _Card(flag=flag, blocks=blocks, **kw)))
        station = _receiving_station()
        station.open_audio()
        trace, directory = station.audio.trace, station.capture.directory
        made['card'].thread.join(30)
        station._teardown(reason='done')
        return trace, directory / 'callback-trace.npz'

    yield run
    gc.unfreeze()


def test_an_overflow_mid_stream_is_traced_saved_and_said_on_one_timeline(card, capsys):
    trace, saved = card(flag=3000, blocks=3100)
    said = re.search(r'input overflow at sample (\d+): air lost; this callback and the one before it '
                     r'entered ([\d.]+) and ([\d.]+) ms after theirs', capsys.readouterr().out)
    assert said and int(said[1]) == 3000 * BLOCK
    assert trace.n == 3100 and not trace._gc_hooked
    row = np.nonzero(trace.status[:trace.n])[0]
    assert row.tolist() == [3000] and trace.n0[3000] == 3000 * BLOCK
    assert trace.status[3000] == INPUT_OVERFLOW
    entered = trace.t_in[3000] - trace.t_in[2999]
    assert entered >= LATE_S
    assert float(said[2]) == pytest.approx(entered * 1e3, abs=.006)
    before = trace.t_in[2999] - trace.t_in[2998]
    assert float(said[3]) == pytest.approx(before * 1e3, abs=.006)
    starts = trace.gc_t[:trace.gc_n][trace.gc_phase[:trace.gc_n] == 0]
    assert np.any((starts > trace.t_in[2999]) & (starts < trace.t_in[3000])), \
        'the collection that made the card late is beside it on the trace clock'
    with np.load(saved) as kept:
        assert kept['n0'][3000] == 3000 * BLOCK and kept['status'][3000] == INPUT_OVERFLOW
        assert kept['t_in'][3000] == trace.t_in[3000]
        assert np.array_equal(kept['gc_t'], trace.gc_t[:trace.gc_n])


def test_a_flag_on_the_first_callback_is_traced_and_no_loss(card, capsys):
    trace, saved = card(flag=0, blocks=200)
    assert trace.status[0] == INPUT_OVERFLOW and not trace.status[1:trace.n].any()
    assert 'input overflow' not in capsys.readouterr().out
    with np.load(saved) as kept:
        assert kept['status'][0] == INPUT_OVERFLOW


def test_a_slow_tick_says_what_held_the_lanes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(process, 'HELD_LANES_S', .1)
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    station = _receiving_station()
    station.audio = NS(trace=CallbackTrace(16), notices=deque())
    station.lanes = {'quick': NS(poll=lambda: None), 'slow': NS(poll=lambda: time.sleep(.15))}
    station._tick()
    said = re.search(r'station lanes held (\d+) ms: (.*)', capsys.readouterr().out)
    assert said and int(said[1]) >= 150 and 'slow lane 1' in said[2] and 'quick' not in said[2]
    (start, end, spent), = station.audio.trace.held
    assert end - start >= .15 and [what for what, _ in spent][-2:] == ['quick lane', 'slow lane']
    with np.load(station.audio.trace.save(tmp_path / 'trace.npz')) as kept:
        assert kept['held_t'].tolist() == [[start, end]]
        assert 'slow lane 1' in kept['held_what'][0]



def test_a_contact_hears_of_every_held_tick_at_most_once_a_second(capsys):
    station = _receiving_station()
    station.audio = NS(trace=None, notices=deque())
    busy = lambda: time.sleep(.03)
    station.lanes = {'pactor': NS(poll=busy, active=True)}
    station._tick()
    station._tick()
    said = re.findall(r'station lanes held (\d+) ms: (.*)', capsys.readouterr().out)
    assert len(said) == 1 and int(said[0][0]) >= 30 and 'pactor lane' in said[0][1]
    station.lanes['pactor'].active = False
    station._tick()
    assert 'station lanes held' not in capsys.readouterr().out


@pytest.mark.parametrize('opt_in', [False, True])
def test_the_stall_watch_runs_only_when_asked(card, monkeypatch, opt_in):
    if opt_in:
        monkeypatch.setenv('HFMODEM_STALL_WATCH', '1')
    else:
        monkeypatch.delenv('HFMODEM_STALL_WATCH', raising=False)
    started = []
    monkeypatch.setattr(CallbackTrace, 'watch_stalls', lambda self: started.append(self))
    trace, _ = card(flag=50, blocks=100)
    assert started == ([trace] if opt_in else [])


def test_the_window_opens_with_the_station_stream_before_any_host(card, monkeypatch):
    """`own` builds hosts after `open_audio`; the window is already up when they start."""
    from hfmodem.core import gil
    seen = []
    opened = process.Station.open_audio

    def open_audio(self):
        audio = opened(self)
        seen.append((gil._tool is not None, self.audio.trace.breathed))
        return audio
    monkeypatch.setattr(process.Station, 'open_audio', open_audio)
    trace, _ = card(flag=50, blocks=100)
    (claimed, breathed), = seen
    assert claimed and breathed > 0 and breathed <= trace.t_in[0]
    assert gil._tool is None, 'teardown gave the window back'
