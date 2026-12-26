# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CQs in Morse and RTTY against the replay card and its virtual rig."""
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.core import config
from hfmodem.core.rates import CARD_RATE_HZ as RATE
from hfmodem.core.rig import RigError
from hfmodem.harrier.turns import Turns
from hfmodem.lanner import rtty
from hfmodem.station import skimmed
from hfmodem.tests.harrier.test_station_runtime import Bench, Choosing, configuration

SAID = 'CQ CQ DE K1ABC K1ABC'


@pytest.fixture
def call(monkeypatch):
    made = []

    def run(form, bands, band=None, turns=None, say=None, **kw):
        b = Bench(band=band, **kw)
        made.append(b)
        b.stop_transmit = getattr(b, 'stop_transmit', lambda: None)

        def tune(station, dial, protocol):
            b.rig.dial = lambda: dial
            b.tuned.append(dial)
        b.tuned = []
        monkeypatch.setattr(skimmed, 'retune', tune)
        sent, ended, b.whole = {}, {}, set()
        skimmed.sounding(b, form, bands, 'K1ABC', watts=5, sent=sent, ended=ended, whole=b.whole,
                         turns=turns or Turns(), say=say or b.said.append, clock=b.clock)
        return b, sent, ended
    yield run
    for b in made:
        b.arbiter.close()


def hiss(seconds, level=1e-2):
    return np.random.default_rng(3).normal(0, level, round(seconds * RATE)).astype(np.float32)


def test_each_band_gets_two_calls_and_no_identification_is_owed(call):
    b, sent, ended = call(skimmed.CW, [40, 20], hiss(150))
    assert not ended and b.tuned == [7_034_000, 14_036_000]
    assert [len(at) for at in sent.values()] == [2, 2] and len(b.audio.transmitted) == 4
    assert not b.identity.unnamed
    first = b.audio.transmitted[0][1]
    assert len(first) == pytest.approx(len(skimmed.CW.render(SAID, 1200)), abs=RATE)


def test_the_rtty_call_reads_back(call):
    b, sent, _ = call(skimmed.RTTY, [20], hiss(40))
    hz = next(hz for hz in skimmed.TONES_HZ if f'{(14_083_000 + hz) / 1e3:.1f} kHz' in b.said[0])
    said = rtty.demodulate(b.audio.transmitted[0][1], mark_hz=hz + 85, space_hz=hz - 85)
    assert SAID in str(said) and len(sent[20]) == 2


def test_a_carrier_is_kept_away_from():
    t = np.arange(5 * RATE) / RATE
    band = hiss(5) + .05 * np.sin(2 * np.pi * 1200 * t).astype(np.float32)
    assert skimmed.clear_tone(hiss(5), 150) in skimmed.TONES_HZ
    assert skimmed.clear_tone(band, 150) not in (1200, None)


def test_a_band_with_no_room_is_left_unsent(call, monkeypatch):
    monkeypatch.setattr(skimmed, 'clear_tone', lambda audio, width: None)
    b, sent, ended = call(skimmed.CW, [40], hiss(70))
    assert sent == {40: []} and 'no clear space' in ended[40] and not b.audio.transmitted


def test_a_stop_ends_the_calls(call, monkeypatch):
    begun = []

    def stopping(audio, width):
        begun[0].set()
        return 1200
    init = Bench.__init__
    monkeypatch.setattr(Bench, '__init__', lambda self, **kw: init(self, **kw) or begun.append(self._stop))
    monkeypatch.setattr(skimmed, 'clear_tone', stopping)
    b, sent, _ = call(skimmed.CW, [40, 20], hiss(20))
    assert sent == {40: []} and not b.audio.transmitted


def test_a_refused_band_is_left_out_and_the_next_one_called(call):
    b, sent, ended = call(skimmed.CW, [40, 20], hiss(80), turns=Choosing(refused=[40]))
    assert list(sent) == [20] and len(sent[20]) == 2 and not ended and b.tuned == [14_036_000]


def test_a_band_skipped_while_it_is_called_on_goes_off_the_air_and_the_next_is_called(call, monkeypatch):
    turns, off, find = Choosing(), [], skimmed.clear_tone
    monkeypatch.setattr(Bench, 'stop_transmit', lambda self: off.append(1), raising=False)

    def skip(audio, width):
        if turns.asked == [40]:
            turns.leaving = 40
            turns.halt()
        return find(audio, width)
    monkeypatch.setattr(skimmed, 'clear_tone', skip)
    b, sent, ended = call(skimmed.CW, [40, 20], hiss(90), turns=turns)
    assert sent[40] == [] and 'skipped' in ended[40] and off == [1]
    assert len(sent[20]) == 2 and len(b.audio.transmitted) == 2


def test_a_first_call_cut_off_by_a_skip_is_kept_and_is_not_whole(call, monkeypatch):
    init, turns = Bench.__init__, Choosing()

    def cutting(self, **kw):
        init(self, **kw)
        key = self.rig.key

        def down(*args, **more):
            token = key(*args, **more)
            if turns.asked == [40]:
                turns.leaving = 40
                self.arbiter.revoke()
            return token
        self.rig.key = down
    monkeypatch.setattr(Bench, '__init__', cutting)
    b, sent, ended = call(skimmed.CW, [40, 20], hiss(120), turns=turns)
    assert len(sent[40]) == 1 and 'cut short' in ended[40] and len(sent[20]) == 2 and b.whole == {20}


def test_a_skip_that_arrives_as_a_call_is_handed_over_keeps_it_off_the_air(call):
    turns = Choosing()

    def say(line):
        if turns.asked == [40]:
            turns.leaving = 40
    b, sent, ended = call(skimmed.CW, [40, 20], hiss(90), turns=turns, say=say)
    assert sent[40] == [] and 'skipped' in ended[40] and len(b.audio.transmitted) == len(sent[20]) == 2


@pytest.mark.parametrize('form', [skimmed.CW, skimmed.RTTY])
def test_a_call_cut_short_by_a_stop_is_known(call, form):
    init = Bench.__init__

    def stopping(self, **kw):
        init(self, **kw)
        key = self.rig.key

        def down(*args, **more):
            token = key(*args, **more)
            self._stop.set()
            self.arbiter.revoke()
            return token
        self.rig.key = down
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Bench, '__init__', stopping)
        _, sent, ended = call(form, [40, 20], hiss(90))
    assert len(sent[40]) == 1 and list(sent) == [40] and ended == {40: skimmed.CUT}


def test_what_the_station_file_does_not_allow_is_said_first():
    cfg = configuration(max_key_s=30)
    skimmed.check(cfg, skimmed.CW, 'K1ABC')
    skimmed.check(cfg, skimmed.RTTY, 'K1ABC')
    with pytest.raises(RigError, match='max_key_s is 10'):
        skimmed.check(configuration(max_key_s=10), skimmed.CW, 'K1ABC')
    with pytest.raises(RigError, match='transmit'):
        skimmed.check(configuration(transmit=False), skimmed.CW, 'K1ABC')


@pytest.mark.parametrize('form', [skimmed.CW, skimmed.RTTY])
def test_every_dial_is_open_to_a_general_licence(form):
    cfg = replace(configuration(), station=config.Station(mycall='K1ABC', control='local', regulatory='part97',
                                                          regulatory_settings={'licence': 'general'}))
    assert {band: why for band in form.dials if (why := skimmed.refusal(cfg, form, band, 50))} == {}
    assert 'no RTTY frequency' in skimmed.refusal(cfg, skimmed.RTTY, 17, 50)


#: band: (dial in kHz, skimmers that reported a CQ between 0.6 and 2.2 kHz above it, the most any
#: dial on the band had, the CQ spots there). Counted from the network's own daily files of spots,
#: https://reversebeacon.net/raw_data/: CW on Tuesday 2026-12-15, and RTTY on Sunday 2026-01-04,
#: during a RTTY contest, because an ordinary day has too few RTTY calls to show who covers what.
COUNTED = {
    'CW': {160: (1819, 156, 161, 1139), 80: (3542, 176, 191, 1375), 40: (7034, 217, 233, 4731),
           30: (10121, 172, 183, 1117), 20: (14036, 205, 227, 1522), 17: (18069, 159, 175, 871),
           15: (21031, 163, 175, 475), 12: (24900, 102, 102, 273), 10: (28008, 83, 91, 170)},
    'RTTY': {80: (3595, 32, 35, 3637), 40: (7040, 34, 36, 4458), 30: (10145, 6, 6, 34), 20: (14083, 39, 39, 6683),
             15: (21099, 37, 37, 3333), 10: (28099, 35, 36, 1638)}}


@pytest.mark.parametrize('form', [skimmed.CW, skimmed.RTTY])
def test_each_dial_is_the_quietest_that_nine_in_ten_of_the_most_skimmers_cover(form):
    """Only dials open to a General licence were counted, and for RTTY only those clear of the usual
    FT8, FT4, JS8, WSPR, beacon and bulletin frequencies. RTTY had two skimmers on 12 m, too few to call for."""
    counted = COUNTED[form.name]
    assert form.dials == {band: khz * 1000 for band, (khz, *_) in counted.items()}
    assert all(skimmers >= .9 * most for _, skimmers, most, _ in counted.values())
