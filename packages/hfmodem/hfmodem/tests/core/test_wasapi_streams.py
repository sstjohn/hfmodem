# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WASAPI contracts through scripted streams only; no native audio calls."""
import gc
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import audio


@pytest.fixture
def backend(monkeypatch):
    from hfmodem.core import wasapi
    from hfmodem.tests.core.test_wasapi_stream_format import library
    # Exercise the Windows reader on every host, through scripted C entry points.
    # Native never loads a DLL or initializes COM.
    native, native_calls = library(output_channels=1, host_frames=(128, 128))
    loaded = object()
    class Ffi:
        def addressof(self, dll, symbol):
            assert dll is loaded and symbol == 'Pa_GetDeviceInfo'
            return 999
        def cast(self, typename, address):
            assert typename == 'uintptr_t'
            return address
    class Native:
        def module_from_address(self, address):
            assert address == 999
            return native
    monkeypatch.setattr(wasapi, 'Native', Native)
    # A scripted stream delivers only when a test ticks it.
    monkeypatch.setattr(audio, 'CALLBACKS_STOPPED_S', 3600.)
    made, settings = [], []
    state = SimpleNamespace(rate=48000, fail=None, start_fail=None, negotiated={},
                            hosts=['Windows WASAPI', 'Windows WASAPI'])

    class Stream:
        def __init__(self, **options):
            if state.fail:
                made.append(options)
                raise state.fail
            self._ptr = 123
            self.options = options
            self.samplerate = options['samplerate']
            self.channels = options['channels']
            self.dtype = options['dtype']
            self.blocksize = options['blocksize']
            self.device = options['device']
            self.latency = (.010, .014) if isinstance(self.device, tuple) else .010
            self.active = False
            self.closed = False
            self.starts = 0
            self.__dict__.update(state.negotiated)
            made.append(self)

        def start(self):
            self.starts += 1
            if state.start_fail:
                raise state.start_fail
            self.active = True
            self.tick(100.)

        def tick(self, stamp, frames=128, status=None):
            t = SimpleNamespace(currentTime=stamp, inputBufferAdcTime=stamp-.010,
                                outputBufferDacTime=stamp+.014)
            data = np.zeros((frames, 1), np.float32)
            self.out = np.ones_like(data)
            status = status or SimpleNamespace()
            if isinstance(self.device, tuple):
                self.options['callback'](data, self.out, frames, t, status)
            else:
                self.options['callback'](data, frames, t, status)

        def stop(self):
            self.active = False

        def close(self):
            self.closed = True

    def wasapi(**options):
        settings.append(options)
        return options

    sd = SimpleNamespace(_ffi=Ffi(), _lib=loaded, Stream=Stream, InputStream=Stream, WasapiSettings=wasapi,
        query_devices=lambda index, *args: dict(hostapi=index, default_samplerate=state.rate),
        query_hostapis=lambda index: dict(name=state.hosts[index]))
    monkeypatch.setitem(sys.modules, 'sounddevice', sd)
    yield state, made, settings
    gc.unfreeze()


def card(**kw):
    return audio.StationAudio(input_device=0, output_device=1, **kw)


def test_default_policy_is_exclusive_without_rate_conversion(backend):
    _, made, settings = backend
    sa = card()
    sa.open()
    try:
        assert settings == [dict(exclusive=True, auto_convert=False)]
        assert made[0].options['extra_settings'] == settings[0]
        assert made[0].options['samplerate'] == 48000
    finally:
        sa.close()


@pytest.mark.parametrize('blocksize', [0, 128, 256, 512])
def test_explicit_shared_profile_and_latency(backend, blocksize):
    _, made, settings = backend
    sa = card(wasapi_mode='shared', wasapi_auto_convert=True,
              blocksize=blocksize, latency='high')
    sa.open()
    try:
        assert settings == [dict(exclusive=False, auto_convert=True)]
        assert made[0].options['latency'] == 'high'
        assert made[0].options['blocksize'] == blocksize
    finally:
        sa.close()


@pytest.mark.parametrize('kw', [dict(wasapi_mode='fallback'), dict(wasapi_auto_convert=True),
                                dict(wasapi_auto_convert='false')])
def test_invalid_policy_fails_at_construction(kw):
    with pytest.raises(ValueError):
        card(**kw)


@pytest.mark.parametrize('kw', [dict(blocksize=-1), dict(blocksize=True), dict(latency='fast')])
def test_invalid_buffering_fails_before_a_stream_is_made(backend, kw):
    _, made, _ = backend
    with pytest.raises(audio.AudioError):
        card(**kw).open()
    assert not made


@pytest.mark.parametrize('capture', [False, True])
def test_open_failure_is_explicit_and_never_retries(backend, capture):
    state, made, _ = backend
    state.fail = RuntimeError('AUDCLNT_E_DEVICE_IN_USE: endpoint busy')
    sa = audio.StationAudio(input_device=0, output_device=None if capture else 1)
    with pytest.raises(audio.AudioError, match='WASAPI exclusive.*endpoint busy'):
        sa.open()
    assert len(made) == 1
    assert not getattr(sa, '_frozen', False)


def test_shared_rate_mismatch_requires_explicit_conversion(backend):
    state, made, _ = backend
    state.rate = 44100
    sa = card(wasapi_mode='shared')
    with pytest.raises(audio.AudioError, match='44100.*48000.*conversion'):
        sa.open()
    assert not made
    sa = card(wasapi_mode='shared', wasapi_auto_convert=True)
    sa.open()
    sa.close()


@pytest.mark.parametrize('negotiated', [dict(samplerate=44100), dict(channels=(1, 2)),
                                      dict(dtype=('float32', 'int16')), dict(blocksize=256)])
def test_negotiated_mismatch_closes_without_starting(backend, negotiated):
    state, made, _ = backend
    state.negotiated = negotiated
    with pytest.raises(audio.AudioError, match='negotiated'):
        card().open()
    assert made[0].closed and made[0].starts == 0


@pytest.mark.parametrize('capture', [False, True])
@pytest.mark.parametrize('latency', [-.001, float('nan'), float('inf')])
def test_invalid_negotiated_latency_closes_without_starting(backend, capture, latency):
    state, made, _ = backend
    state.negotiated = dict(latency=latency if capture else (.010, latency))
    sa = audio.StationAudio(input_device=0, output_device=None if capture else 1)
    try:
        with pytest.raises(audio.AudioError, match='negotiated.*latency'):
            sa.open()
        assert made[0].closed and made[0].starts == 0
        assert not sa._frozen
    finally:
        sa.close()


def test_mixed_host_never_opens(backend):
    state, made, _ = backend
    state.hosts[1] = 'MME'
    with pytest.raises(audio.AudioError, match='WASAPI.*both'):
        card().open()
    assert not made


def test_start_failure_releases_stream_and_gc(backend):
    state, made, _ = backend
    state.start_fail = RuntimeError('device removed')
    with pytest.raises(audio.AudioError, match='device removed'):
        card().open()
    assert made[0].closed and gc.get_freeze_count() == 0


@pytest.mark.parametrize('rig', ['ft891', 'ftdx10'])
def test_config_policy_reaches_selected_chain(rig, monkeypatch):
    from hfmodem.core import config
    monkeypatch.setattr(config, 'sys', SimpleNamespace(platform='win32', stderr=sys.stderr))
    raw = dict(schema=1, station=dict(mycall='K1ABC', control='local', transmit=False,
        regulatory='unregulated', because='offline test'), rig=dict(model=rig),
        audio=dict(wasapi_mode='shared', wasapi_auto_convert=True, blocksize=0, latency='high'))
    cfg = config.parse(raw, environ={})
    assert cfg.audio.wasapi_mode == 'shared'
    assert cfg.audio.wasapi_auto_convert is True
    assert cfg.audio.blocksize == 0


@pytest.mark.parametrize('rig', ['ft891', 'ftdx10'])
@pytest.mark.parametrize('policy', [dict(wasapi_mode='fallback'), dict(wasapi_auto_convert='false'),
                                   dict(wasapi_mode='exclusive', wasapi_auto_convert=True)])
def test_config_invalid_policy_never_falls_back(rig, policy):
    from hfhost.config import ConfigError
    from hfmodem.core import config
    raw = dict(schema=1, station=dict(mycall='K1ABC', control='local', transmit=False,
        regulatory='unregulated', because='offline test'), rig=dict(model=rig), audio=policy)
    with pytest.raises(ConfigError, match='WASAPI|wasapi'):
        config.parse(raw, environ={})



def test_native_format_is_recorded_before_start(backend, monkeypatch):
    _, made, _ = backend
    native = dict(input=dict(rate=48000, channels=1, bits_per_sample=16),
                  output=dict(rate=48000, channels=1, bits_per_sample=16),
                  host_buffer_frames=[480, 480])
    monkeypatch.setattr(audio, 'native_stream_format', lambda *a, **kw: native, raising=False)
    sa = card()
    sa.open()
    try:
        assert sa.telemetry()['negotiated']['native_format'] == native
        assert made[0].starts == 1
    finally:
        sa.close()


@pytest.mark.parametrize('mode,convert,passes', [('exclusive', False, False),
    ('shared', False, False), ('shared', True, True)])
def test_native_rate_conversion_requires_explicit_shared_permission(backend, monkeypatch, mode, convert, passes):
    _, made, _ = backend
    native = dict(input=dict(rate=44100, channels=1), output=dict(rate=48000, channels=1),
                  host_buffer_frames=[480, 480])
    monkeypatch.setattr(audio, 'native_stream_format', lambda *a, **kw: native, raising=False)
    sa = card(wasapi_mode=mode, wasapi_auto_convert=convert)
    if passes:
        sa.open()
        sa.close()
    else:
        with pytest.raises(audio.AudioError, match='44100.*48000'):
            sa.open()
        assert made[0].closed and made[0].starts == 0


def test_host_selected_buffering_takes_the_negotiated_host_buffer_maximum(backend, monkeypatch):
    _, made, _ = backend
    native = dict(input=dict(rate=48000, channels=1), output=dict(rate=48000, channels=1),
                  host_buffer_frames=[480, 960])
    monkeypatch.setattr(audio, 'native_stream_format', lambda *a, **kw: native)
    sa = card(blocksize=0)
    sa.open()
    try:
        assert made[0].options['blocksize'] == 0 and sa.blocksize == 960
        assert sa.holdback == 960 + 480
        assert sa.arm_burst(np.ones(8), sa.samples) == sa.samples + sa.lat + 2 * 960
        sa.cancel_burst()
        assert sa.arm_stream(sa.samples, 2048).at == sa.samples + sa.loop_lat + 2 * 960
    finally:
        sa.close()


@pytest.mark.parametrize('mode,convert', [('exclusive', False), ('shared', False), ('shared', True)])
def test_saved_format_refusal_names_the_sound_step_without_retry(backend, mode, convert):
    state, made, settings = backend
    state.fail = RuntimeError('Error opening _StreamBase: Invalid sample rate', -9997)
    with pytest.raises(audio.AudioError, match=f'Windows refused.*{mode}.*48000.*hfmodem console setup'):
        card(wasapi_mode=mode, wasapi_auto_convert=convert).open()
    assert settings == [dict(exclusive=mode == 'exclusive', auto_convert=convert)]
    assert len(made) == 1


def test_busy_hresult_under_invalid_device_is_not_a_format_refusal(backend, monkeypatch):
    state, made, settings = backend
    state.fail = RuntimeError('Invalid device', -9996)
    library = SimpleNamespace(Pa_GetLastHostErrorInfo=lambda: SimpleNamespace(errorCode=-2004287478))
    monkeypatch.setattr(sys.modules['sounddevice'], '_lib', library)
    with pytest.raises(ValueError, match='busy.*Close other'):
        audio.choose_wasapi(0, 1)
    assert len(made) == len(settings) == 1


def test_setup_checks_both_native_formats_before_accepting_shared(backend, monkeypatch):
    _, made, settings = backend
    native = dict(input=dict(rate=48000, channels=1), output=dict(rate=44100, channels=2),
                  host_buffer_frames=[480, 480])
    monkeypatch.setattr(audio, 'native_stream_format', lambda *a, **kw: native)
    assert audio.choose_wasapi(0, 1) == audio.StreamPolicy('shared', True)
    assert len(made) == len(settings) == 3
    assert all(stream.closed and stream.starts == 0 for stream in made)
