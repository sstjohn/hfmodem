# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem import cli
from hfmodem.core import config, rxwidth
from hfmodem.core.rigs import RIGS
from hfmodem.station.receiver import attach_width
from hfmodem.tests.core.test_cat import PTY, yaesu

DX = RIGS['ftdx10']


def test_choice(monkeypatch):
    raw = dict(schema=1, station=dict(mycall='W1TEST', control='local', regulatory='unregulated',
                                    because='fixture'), rig=dict(power_w=20))
    monkeypatch.delenv(rxwidth.ENV, raising=False)
    assert not rxwidth.enabled(config.parse(raw, environ={}))
    raw['rig']['rx_width'] = 'follow'
    cfg = config.parse(raw, environ={})
    assert rxwidth.enabled(cfg)
    monkeypatch.setenv(rxwidth.ENV, 'fixed')
    assert not rxwidth.enabled(cfg)
    args = cli.build_parser().parse_args(['station', '--rx-width', 'follow'])
    assert rxwidth.enabled(cfg, args.rx_width)
    raw['rig']['rx_width'] = 'variable'
    with pytest.raises(config.ConfigError, match='rx_width'):
        config.parse(raw, environ={})


@pytest.mark.parametrize('mode,bw,expected', [
    ('vara', 500, 1200), ('vara', 2300, 3000), ('vara', 2750, 3200),
    ('ardop', 200, 800), ('ardop', 500, 1200), ('ardop', 2000, 2400),
    ('rpr', 500, 1200), ('aether', 500, 1200), ('mercury', 500, 1400),
    ('data2g', 1200, 2000), ('pactor', '1', 1200), ('pactor', '', 3000)])
def test_narrowest(mode, bw, expected):
    assert rxwidth.select(DX, mode, bw).width == expected


def test_shift_and_widest_fallback():
    assert rxwidth.select(DX, 'unknown', 500) is None
    assert rxwidth.select(DX, 'vara', '500', centre=1750) == rxwidth.Filter(1200, 250, 3000)
    assert rxwidth.select(RIGS['ft891'], 'vara', 2750) == rxwidth.Filter(3000, 0, None)


def test_no_table_once():
    lines = []
    width = rxwidth.Follow(RIGS['generic'], pytest.fail, lines.append)
    for _ in range(2):
        width.call('vara', 2300)
        width.connected('vara', 500)
        width.restore()
    assert len(lines) == 1 and 'No filter table' in lines[0]


def station(cat, profile, *, multimode=False):
    rig = NS(cat=cat, filter_free=True, line_state='low')
    protocols = dict(vara=NS(enabled=True), data2g=NS(enabled=multimode))
    cfg = NS(resolved_profile=profile, protocols=protocols)
    return NS(rig=rig, arbiter=NS(idle=True), cfg=cfg, replay=None, tell=print, rx_width_choice='follow')


@PTY
@pytest.mark.parametrize('model', ['ft891', 'ftdx10'])
def test_contact(model):
    with yaesu(model, replies={'NA0;': 'NA01;'}) as (cat, radio):
        width = attach_width(station(cat, RIGS[model]))
        width.call('vara', 2750)
        assert cat.mode().passband_hz == (3200 if model == 'ftdx10' else 3000)
        before = len(radio.log)
        width.connected('vara', 500, .01)
        assert len(radio.log) == before
        width.connected('vara', 500, 2)
        assert cat.mode().passband_hz == 1200
        if model == 'ftdx10':
            assert radio.log.index('RF02;') < radio.log.index('SH0013;')
            assert radio.replies['RF0;'] == 'RF07;'
            assert radio.replies['IS0;'] == 'IS00+0000;'
        else:
            assert 'SH0112;' in radio.log and 'IS0+0000;' not in radio.log
            assert radio.replies['IS0;'] == 'IS0+0000;'
            assert not any(word.startswith('RF') for word in radio.log)
        before = len(radio.log)
        width.connected('vara', 500)
        assert len(radio.log) == before
        width.restore()
        assert cat.mode().passband_hz == (4000 if model == 'ftdx10' else 3000)
        if model == 'ftdx10':
            assert radio.replies['RF0;'] == 'RF06;'
            assert radio.replies['IS0;'] == 'IS00+0500;'


@PTY
def test_multimode_protection_and_unconfirmed_unkey():
    with yaesu('ftdx10') as (cat, radio):
        owner = station(cat, DX, multimode=True)
        width = attach_width(owner)
        before = len(radio.log)
        width.call('vara', 500)
        cat.keyed_probe = lambda: True
        width.connected('vara', 500)
        cat.keyed_probe = lambda: False
        token = cat.protect(cat.clock() + 4800, None)
        width.connected('vara', 500)
        cat.unprotect(token)
        owner.arbiter.idle = False
        width.connected('vara', 500)
        owner.arbiter.idle = True
        assert len(radio.log) == before
        width.connected('vara', 500)
        assert width.current.width == 1200
        before = len(radio.log)
        owner.rig.line_state = 'unconfirmed'
        width.restore()
        assert len(radio.log) == before
        assert width.pending
        owner.rig.line_state = 'low'
        from hfmodem.station.process import Station
        owner.rx_width, owner._receiver, owner.overheard = width, None, None
        owner._idle = lambda: True
        owner.rig.refresh_idle_dial = lambda: None
        ticks = iter([False, True])
        Station._refresh_idle_dial(owner, NS(wait=lambda _: next(ticks)))
        assert not width.pending
        assert radio.replies['SH0;'] == 'SH0021;'


@PTY
def test_ignored_setter_still_restores(capsys):
    with yaesu('ftdx10', replies={'SH0013;': ''}) as (cat, radio):
        width = attach_width(station(cat, DX))
        width.call('vara', 500)
        assert 'unverified' in capsys.readouterr().out
        width.restore()
        assert radio.replies['SH0;'] == 'SH0021;'
        assert radio.replies['RF0;'] == 'RF06;'


def test_pactor_call_only():
    seen = []
    width = rxwidth.Follow(DX, lambda setting, seconds: seen.append(setting.width) or True)
    width.call('pactor', '')
    width.connected('pactor', 500)
    width.restore()
    assert seen == [3000, 4000]


def test_noise_recording(tmp_path, capsys):
    rate = 12000
    samples = np.random.default_rng(3).normal(size=8 * rate)
    bins = np.fft.rfftfreq(len(samples), 1 / rate)
    band = np.fft.irfft(np.fft.rfft(samples) * ((bins >= 900) & (bins <= 2100)))
    path = tmp_path / 'noise.wav'
    wavfile.write(path, rate, (4000 * band).astype(np.int16))
    from hfmodem.core.passband import measure
    assert measure(path)[3] == pytest.approx((900, 2100), abs=30)
    assert cli.main(['rig', '--wav', str(path)]) == 0
    output = capsys.readouterr().out
    assert '-3 dB' in output and '-6 dB' in output and 'width' in output
    wavfile.write(path, rate, np.column_stack([band, np.zeros_like(band)]))
    assert measure(path)[6] == pytest.approx((900, 2100), abs=30)
    for samples in (np.zeros(rate * 2), np.ones(10)):
        wavfile.write(path, rate, samples)
        assert cli.main(['rig', '--wav', str(path)]) == 2
    assert cli.main(['rig', '--wav', str(path), '--arm']) == 2


def test_pactor_chat_refusal_and_end():
    from hfmodem.contact.pchat import PtcLink, PtcError
    seen = []
    link = PtcLink(None, 'N0CALL')
    link.rx_width = rxwidth.Follow(DX, lambda setting, seconds: seen.append(setting.width) or True)

    def refuse(command):
        raise PtcError('busy')

    link._ask = refuse
    with pytest.raises(PtcError):
        link.call('K1ABC')
    link._ask = lambda command: None
    link.call('K1ABC', level=1)
    link._ended()
    assert seen == [3000, 4000, 1200, 4000]


def test_pactor_owner_batch(monkeypatch):
    import threading
    from hfmodem.shrike import ota
    sent = []

    def run(words, timeout, **kwargs):
        sent.append(words)
        return NS(returncode=0, stdout='RF07; NA00; SH0013; IS00+0000;')

    monkeypatch.setattr(ota, 'cat_once', run)
    keyer = NS(transport=NS(sense=lambda: True), released_low=False)
    rig = NS(_down=threading.Event(), _keyer=keyer, _argv=lambda *words: words,
             _close=lambda: None, descriptor=None)
    change = ota.Rig.receive_filter
    narrow = rxwidth.select(DX, 'pactor', 1)
    assert not change(rig, DX, narrow, 4)
    keyer.transport.sense = lambda: False
    assert change(rig, DX, narrow, 4)
    assert sent == [('w', 'RF0;', 'w', 'NA0;', 'w', 'SH0;', 'w', 'IS0;')]
    rig._down.set()
    assert not change(rig, DX, narrow, 4)
    assert len(sent) == 1
    keyer.released_low = True
    with pytest.raises(RuntimeError, match='readback'):
        change(rig, DX, rxwidth.listening(DX), 4)
