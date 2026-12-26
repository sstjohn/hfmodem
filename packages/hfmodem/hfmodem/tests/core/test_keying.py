# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One keyer from the station file, and the radio's VOX behind it. No device is opened."""
import queue

import numpy as np
import pytest

from hfmodem.core import audio, audio_io, claim, config, keying, ptt, vox


@pytest.fixture(autouse=True)
def ungated(monkeypatch):
    monkeypatch.setattr(vox, '_key', None)


@pytest.fixture
def station_file(tmp_path, monkeypatch):
    monkeypatch.delenv('HFMODEM_RIG', raising=False)

    def write(backend, *lines, model='generic', mode='PKTUSB'):
        path = tmp_path / 'station.toml'
        path.write_text('\n'.join((
            'schema=1', '[station]', 'control="local"', 'regulatory="unregulated"', 'because="offline test"',
            'mycall="W1TEST"', 'transmit=true', '[rig]', f'model="{model}"', f'mode="{mode}"', '[rig.ptt]', f'backend="{backend}"',
            *lines, '[rig.profiles.generic]', 'model=3073', 'cat_port="/fixture/cat"', 'baud=19200', 'settle=0.05')))
        monkeypatch.setenv(config.STATION_ENV, str(path))
        return config.load(path)
    return write


def test_a_port_keys_by_the_stations_line(station_file, monkeypatch):
    seen = []
    monkeypatch.setattr(ptt, 'LineKeyer', lambda *args, **kwargs: seen.append((args[0], kwargs)))
    station_file('rts', 'line="dtr"', 'port="/fixture/line"')
    keying.keyer('/fixture/line', print, max_key_s=30.0)
    monkeypatch.delenv(config.STATION_ENV)
    keying.keyer('/fixture/line', print)
    assert seen == [('/fixture/line', {'line': 'dtr', 'max_key_s': 30.0}),
                    ('/fixture/line', {'line': 'rts', 'max_key_s': None})]


@pytest.mark.parametrize('technique,longest,limit', [('ardop', None, 25.), ('rtty', 120., 120.), ('rtty', 900., 180.)])
def test_cat_keys_with_the_stations_driver_and_limits(station_file, technique, longest, limit):
    station_file('cat')
    keyer = keying.keyer('cat', lambda line: None, claim_fd=41, max_key_s=longest, technique=technique)
    assert isinstance(keyer, keying.CatKeyer) and keyer.settled
    assert keyer.driver.claim_fd == 41 and keyer.settle_s == .05
    assert keyer.driver.model == 3073 and keyer.driver.cat_port == '/fixture/cat'
    assert keyer.driver.key_limit_s() == (limit if longest else 30.)
    assert keyer._emission.technique == technique


def test_the_drivers_daemon_is_where_the_launcher_looks(station_file, monkeypatch):
    cfg = station_file('cat')
    monkeypatch.delenv('RIGCTLD_PORT', raising=False)
    assert keying.generic_cat(cfg).port == cfg.rig.port
    monkeypatch.setenv('RIGCTLD_PORT', '45678')
    assert keying.generic_cat(cfg).port == 45678


def test_the_radios_own_data_mode_is_the_one_asked_for(station_file):
    from hfmodem.contact.radio import voice_mode
    cfg = station_file('cat', mode='USB')
    assert keying.profile('generic')['mode'] == keying.generic_cat(cfg).profile['mode'] == 'USB'
    assert [voice_mode(cfg, dial) for dial in (7_100_000, 14_100_000)] == ['LSB', 'USB']
    cfg = station_file('cat')
    assert [voice_mode(cfg, dial) for dial in (7_100_000, 14_100_000)] == ['PKTLSB', 'PKTUSB']


def test_cat_without_its_station_file_says_what_to_set(monkeypatch):
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    with pytest.raises(ptt.PttError, match='backend = "cat"'):
        keying.keyer('cat', print)


@pytest.mark.parametrize('name', ['ft891', 'ftdx10', 'g90', 'x6100', 'x6100_stock', 'x6100_relay'])
def test_a_named_rig_keeps_its_own_profile(station_file, name):
    from hfmodem.core.rigs import RIGS
    station_file('cat')
    assert keying.profile(name) is RIGS[name]


def test_keying_devices_are_not_serial_ports(monkeypatch):
    monkeypatch.setattr(ptt, 'drop_rts', lambda *args: pytest.fail('opened a port'))
    for device in ('cat', 'vox'):
        assert claim.serial_port(device) is None
        assert ptt.arming_refusal(device) is None
        assert ptt.drop_unheld_line(device, print)


def test_vox_says_once_what_unkeys_it(station_file):
    station_file('vox')
    said = []
    keyer = keying.keyer('vox', said.append)
    assert said == [vox.ONCE] and keyer.settled
    keyer.arm()
    assert keyer.key(True) and keyer.key(False)
    keyer.hand_back()
    assert said.count(vox.ONCE) == 1 and vox.silent()


def test_transmit_audio_passes_only_while_vox_is_keyed():
    key = vox.VoxPtt(level=.2, settle_s=.01)
    sounding = np.full((256, 2), .5, np.float32)
    out = sounding.copy()
    vox.shape(out)
    assert not out.any()
    key.assert_(True)
    out = np.zeros((256, 2), np.float32)
    out[100:] = .5
    vox.shape(out)
    assert np.abs(out[:100]).max() == pytest.approx(.2, abs=.01)
    np.testing.assert_array_equal(out[100:], sounding[100:])
    out = np.zeros((256, 2), np.float32)
    vox.shape(out)
    assert not out.any(), 'a gap inside a transmission is part of it'
    key.assert_(False)
    out = sounding.copy()
    vox.shape(out)
    assert not out.any()


def test_no_vox_leaves_the_stream_alone():
    out = np.full((16, 1), .5, np.float32)
    vox.shape(out)
    assert (out == .5).all() and not vox.silent() and vox.lead(48000) is None


def test_a_burst_played_whole_is_led_once_and_stops_at_unkey(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    class Abort(Exception):
        pass
    class Stop(Exception):
        pass
    monkeypatch.setitem(sys.modules, 'sounddevice', NS(CallbackAbort=Abort, CallbackStop=Stop))
    key = vox.VoxPtt(level=.1, settle_s=.01)
    burst = np.full(4800, .5, np.float32)
    play = audio.playback_callback(burst)
    out = np.zeros((1024, 1), np.float32)
    with pytest.raises(Abort):
        play(out, 1024, None, None)
    key.assert_(True)
    play = audio.playback_callback(burst)
    play(out, 1024, None, None)
    lead = round(.01 * 48000)
    assert np.abs(out[:lead]).max() == pytest.approx(.1, abs=.01) and (out[lead:] == .5).all()
    key.assert_(False)
    with pytest.raises(Abort):
        play(out, 1024, None, None)
    assert not out.any()
    # What the operator hears back from a recording is no transmission.
    audio.playback_callback(burst, transmit=False)(out, 1024, None, None)
    assert (out == .5).all()


def test_a_running_stream_is_shaped_in_python(monkeypatch):
    vox.shut()
    opened = []
    class Stream(type('_StreamBase', (), {})):
        def __init__(self, **options):
            opened.append(options)
    from types import SimpleNamespace as NS
    stream, native = audio_io.open_stream(NS(Stream=Stream), NS(callback=print), 'python', duplex=True)
    assert not native and opened == [{'callback': 'python'}]


def test_milliseconds_typed_as_seconds_are_refused_with_the_unit(station_file):
    with pytest.raises(config.ConfigError, match=r'seconds.*write settle_s = 0.035'):
        station_file('vox', 'settle_s=35')
    assert station_file('vox', 'settle_s=0.035').rig.ptt.settle_s == .035


@pytest.mark.parametrize('limit', [None, 5.])
def test_pactor_gives_vox_its_time_once(station_file, monkeypatch, limit):
    from types import SimpleNamespace
    from hfmodem.shrike import ota
    slept = []
    monkeypatch.setattr(ota, '_warm_output', lambda device: None)
    monkeypatch.setattr(ota, 'play_drained', lambda *args, **kwargs: None)
    monkeypatch.setattr(ota, 'time', SimpleNamespace(sleep=slept.append, monotonic=ota.time.monotonic))
    for settled in (True, False):
        rig = SimpleNamespace(settled=settled, ptt=lambda on: True, stop=lambda: None)
        ota._play(np.zeros(8, np.float32), 'fixture', 5, rig, settle=.07, attended_limit_s=limit)
    assert slept == [.07]


def test_the_vara_bridge_sends_no_sound_past_an_open_key(station_file):
    from hfmodem.tests.kestrel import corpora
    leg = object.__new__(corpora.harness('vara_rig_bridge')._Leg)
    leg.q, leg.gain, leg.dst_channels, leg.transmit = queue.Queue(), 1., 2, True
    station_file('vox')
    keyer = keying.keyer('vox', lambda line: None)
    keyer.arm()
    for keyed in (False, True):
        keyer.key(keyed)
        leg.q.put(np.full(64, .5, np.float32))
        out = np.ones((64, 2), np.float32)
        leg._on_out(out, 64, None, None)
        assert out.any() == keyed
