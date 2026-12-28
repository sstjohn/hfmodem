# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Whole contacts between two stations over a simulated channel, with stand-ins for the trained nets."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.contact.audio import RATE
from hfmodem.contact.exchange import Contact
from hfmodem.contact.frame import Over, literal_fields
from hfmodem.contact.freedv import Ear, FreedvWaveform
from hfmodem.core.occupied import keyed_hz
from hfmodem.macagua.phonetics import callsigns, locator

from .simulated import Literal, Words, logged, pair


@pytest.fixture
def stations(monkeypatch, tmp_path):
    opened = []

    def make(**channel):
        words = Words()
        waveform = FreedvWaveform()
        waveform.receiver = waveform.sender = words
        opened.append(pair(monkeypatch, tmp_path, (waveform, waveform), words, Literal(), **channel))
        return opened[-1]
    monkeypatch.setenv('HFMODEM_RECORDING', 'off')
    yield make
    for air in opened:
        air.close()


@pytest.mark.parametrize('peak_db,fading', [(16, False), (8, True)])
def test_two_stations_hold_a_whole_contact(stations, peak_db, fading):
    air = stations(peak_db=peak_db, fading=fading, seed=3)
    assert air.run(until=lambda: all(s.session.contacts for s in air.stations))
    assert logged(air) and air.overlap_s == 0
    contact = air.stations[0].session.contacts[0]
    assert (contact['mode'], contact['submode']) == ('DIGITALVOICE', 'FREEDV')
    for emission, _ in air.stations[0].session.rig.keys:
        assert (emission.audio_lo_hz, emission.audio_hi_hz) == keyed_hz('freedv') and emission.designator == '965HJ2E'


def calling(air):
    """The caller calls CQ and is answered; from here on the answerer's keys are the test's."""
    caller, answerer = air.stations
    assert air.run(1, until=lambda: len(answerer.spans) == 1 and answerer.spans[0][1])
    answerer.person.act = lambda: None
    return caller, answerer


def draft(air, station):
    station.terminal.draft('free', 'Fine business. Over.')
    assert air.run(.1, until=lambda: station.session.draft)


@pytest.mark.parametrize('end', ['whole', 'missing', 'late'])
def test_an_approved_over_waits_for_the_other_station_to_finish(stations, end):
    air = stations(peak_db=16)
    caller, answerer = calling(air)
    began = len(caller.spans)
    assert air.run(1, until=lambda: len(caller.spans) > began)
    if end == 'missing':
        air.meddle = lambda station, x: x * (station is not caller or air.clock.now < caller.spans[-1][0] + 8)
    air.run(5 / 60)
    draft(air, answerer)
    if end == 'late':
        # The signal goes for a second and comes back before the over is done.
        gone = air.clock.now
        air.meddle = lambda station, x: x * (station is not caller or not gone < air.clock.now < gone + 1.2)
    asked = air.clock.now
    while caller.spans[-1][1] is None:
        answerer.person.press('\n') if not answerer.session.waiting else None
        assert len(answerer.spans) == 1 or end == 'missing'
        air.step()
    done = caller.spans[-1][1]
    if end == 'missing':
        # The caller's signal is lost at 8 s, and its key let go later.
        assert answerer.spans[1:] == [] or answerer.spans[1][0] > caller.spans[-1][0] + 8 + 2.5
        return
    assert air.run(10 / 60, until=lambda: len(answerer.spans) == 2 or answerer.session.draft is None)
    assert asked < done
    if len(answerer.spans) == 2:
        assert .6 < answerer.spans[1][0] - done < 10
    assert air.overlap_s == 0


def test_approval_lapses_when_the_other_station_keeps_sending(stations):
    air = stations(peak_db=16)
    caller, answerer = calling(air)
    began = len(caller.spans)
    assert air.run(1, until=lambda: len(caller.spans) > began)
    air.run(2 / 60)
    draft(air, answerer)
    answerer.person.press('\n')
    assert answerer.session.waiting and 'as soon as' in answerer.terminal.notice
    air.run(10.5 / 60)
    assert not answerer.session.waiting and len(answerer.spans) == 1
    assert 'still sending' in answerer.terminal.notice


def test_noise_starts_no_over_and_holds_no_answer_back(stations):
    air = stations(peak_db=0)
    for station in air.stations:
        station.person.act = lambda: None
    air.run(2)
    assert all(s.session.rx_number == 0 and not s.session.receiving for s in air.stations)
    draft(air, air.stations[0])
    air.stations[0].person.press('\n')
    assert air.stations[0].session.rig.keys


def test_the_screen_shows_the_signal_beside_the_words(stations):
    air = stations(peak_db=16)
    caller, answerer = air.stations
    answerer.person.act = lambda: None
    assert air.run(1, until=lambda: caller.spans)
    air.run(6 / 60)
    assert 'RECEIVING | SNR +' in shown(answerer)
    assert air.run(1, until=lambda: answerer.session.latest)
    air.step()
    screen = shown(answerer)
    assert 'CQ' in screen and 'FreeDV: SNR +' in screen and 'Call: W9SSJ' in screen
    answerer.person.press('p')
    assert 'shown as words' in answerer.terminal.notice


def shown(station):
    lines = []
    station.terminal.draw(SimpleNamespace(erase=lambda: None, refresh=lambda: None, getmaxyx=lambda: (60, 200),
                                          addnstr=lambda y, x, text, n, attr=0: lines.append(text[:n])))
    return '\n'.join(lines)


def test_the_call_sign_in_the_text_outranks_the_one_heard():
    waveform = FreedvWaveform()
    said = dict(text='This is Kilo five Tango. Over.', probability=.9, signal=dict(text='K5TMH'))
    _, over = waveform.parse(Literal(), said, ['K5T'], 'W9SSJ')
    assert over.de == 'K5TMH' and not over.review
    _, over = waveform.parse(Literal(), dict(said, text=''), [], 'W9SSJ')
    assert over.de == 'K5TMH' and over.review
    _, over = waveform.parse(Literal(), dict(said, signal=dict(text='')), ['K5TMH'], 'W9SSJ')
    assert over.de == 'K5TMH'


def test_a_failed_language_model_costs_no_words():
    def extract(*_):
        raise RuntimeError('model reply did not match')
    said = dict(text='You are five seven. My name is Alex. This is K5TMH. Over.', probability=.9)
    _, over = FreedvWaveform().parse(SimpleNamespace(extract=extract), said, ['K5TMH'], 'W9SSJ')
    assert (over.de, over.report, over.name) == ('K5TMH', '57', 'Alex') and 'did not match' in over.review[-1]


def test_what_is_sent_begins_and_ends_whole():
    words = Words()
    waveform = FreedvWaveform()
    waveform.receiver = waveform.sender = words
    speech = np.asarray(words.request('synthesize', text='CQ from W9SSJ, over.')['audio'])
    signal = waveform.condition(speech, 24000, .5, callsign='W9SSJ')
    assert np.abs(signal).max() <= .5 and not signal[-round(.05 * RATE):].any()
    power = np.abs(np.fft.rfft(signal)) ** 2
    hz = np.fft.rfftfreq(len(signal), 1 / RATE)
    low, high = keyed_hz('freedv')
    assert power[(hz < low) | (hz > high)].sum() < .01 * power.sum()
    ear = Ear(words, 60)
    heard = ear.feed(np.concatenate([np.zeros(RATE), signal, np.zeros(RATE)]).astype(np.float32), False, 9.)
    assert [one.signal['ended'] for one in heard] == [True] and not len(heard[0].audio)
    with pytest.raises(ValueError, match='silence'):
        waveform.condition(np.zeros(24000), 24000, .5)


def test_words_run_together_still_spell_calls_and_locators():
    for said, call in (('Whiskey9 Sierra Sierra Juliet', 'W9SSJ'), ('K5Tango Mike Hotel', 'K5TMH'),
                       ('This is Kilo5TangoMic Hotel.', 'K5TMH')):
        assert callsigns(said) == [call]
    assert callsigns('My grid is Echo Mike 12 Kilo X-ray.') == [] and locator('My grid is EchoMic12KiloXray.') == 'EM12KX'


def test_a_call_with_a_misheard_letter_is_not_cut_short():
    assert callsigns('This is Kilo 5 Tango like Hotel. Over.') == []
    assert callsigns('This is Kilo 5 Tango Lake Hotel. Over.') == []
    assert callsigns('This is Whiskey 9 Sierra Sierra Julia, over.') == []
    assert callsigns('My grade is Echo Mike 1-2 Kilo X-ray.') == []
    assert callsigns('This is Kilo 5 Tango. Over.') == ['K5T']
    assert callsigns('My grid is echo Mike 1 to Kilo X-ray, my name is Al. This is Kilo 5 Tango Mike Hotel') == ['K5TMH']


def test_a_report_is_read_as_the_recognizer_writes_it():
    for said in ('five eight', '5-8', '5.8', "5'8\"", '58'):
        assert literal_fields(f'You are {said}. My name is Alex, this is K5TMH')['report'] == '58'


def test_a_miscopied_call_costs_nothing_already_copied():
    contact = Contact('W9SSJ')
    contact.receive(Over(de='K5T', name='Alex'))
    contact.confirm('K5T')
    contact.report_sent = '57'
    contact.receive(Over(de='K5TMH', report='59'))
    contact.confirm('K5TMH')
    assert (contact.report_sent, contact.copied.name, contact.copied.report) == ('57', 'Alex', '59')
    contact.receive(Over(de='K5T', qth='EM12'))
    assert contact.heard.de == 'K5TMH' and contact.copied.qth == 'EM12' and contact.missing() == ''
    contact.receive(Over(de='N5TH', name='Al'))
    assert contact.state == 'CONFIRM' and contact.copied.name == 'Alex'


def test_what_came_with_an_unread_call_is_kept_while_the_call_is_asked_for():
    contact = Contact('W9SSJ')
    contact.receive(Over(report='57', name='Alex'))
    contact.sent('fill')
    contact.receive(Over(de='K5TMH'))
    contact.confirm('K5TMH')
    assert (contact.copied.report, contact.copied.name) == ('57', 'Alex')


def test_a_request_to_say_it_again_brings_the_last_over_back(stations):
    air = stations(peak_db=16)
    caller, answerer = air.stations
    assert air.run(2, until=lambda: caller.session.contact.report_sent and len(caller.spans) == 2 and caller.spans[1][1])
    for station in air.stations:
        station.person.act = lambda: None
    air.run(4 / 60)
    said = caller.session.tx_scripts[-1]
    answerer.person.press('f')
    assert air.run(.2, until=lambda: answerer.session.draft)
    answerer.person.press('\n')
    assert air.run(1, until=lambda: caller.session.draft)
    assert caller.session.draft['text'] == said
