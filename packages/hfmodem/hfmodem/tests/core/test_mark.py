# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.core import mark
from hfmodem.core.config import Station
from hfmodem.station import openings
from hfmodem.station.link import marks_openings


def test_the_code_is_the_published_one():
    assert ''.join('0' if chip > 0 else '1' for chip in mark.code()[:32]) == '11111111100000111101111100010111'
    assert mark.code().sum() == -1


@pytest.mark.parametrize('mode', openings.BY_CALL)
def test_length_level_and_envelope_stay(mode):
    rate, bursts = openings.bursts(mode, 'W1ABC', 'K9XYZ', False)
    plain = np.asarray(bursts[0], float)
    marked = mark.put(plain, rate)
    assert len(marked) == len(plain)
    assert marked.std() == pytest.approx(plain.std(), rel=1e-3)
    assert 20 * np.log10(np.abs(marked).max() / np.abs(plain).max()) < .15
    inside = slice(rate // 100, -rate // 100)
    moved = np.abs(np.abs(hilbert(marked)) - np.abs(hilbert(plain)))
    assert moved[inside].max() < .03 * np.abs(plain).max()


@pytest.mark.parametrize('kind, state, differs', [
    (0x3A, 'IRS', True), (0x3A, 'ISS', False), (0x23, 'IRS', False)])
def test_the_answerers_conack_is_marked_and_the_callers_is_not(monkeypatch, kind, state, differs):
    monkeypatch.setattr(BesraModem, 'state', state)

    def sent(marked):
        modem, out = BesraModem(threaded=False), []
        modem.marked, modem._emit_samples = marked, lambda samples, label='', **_: out.append(samples) or 0
        modem.send(kind, bytes([24]) * 3 if kind == 0x3A else b'', 0x5E)
        return out[0]
    assert np.array_equal(sent(True), sent(False)) is not differs


def test_the_station_settings_name_the_modes():
    station = SimpleNamespace(cfg=SimpleNamespace(station=Station(recognize=True)))
    assert marks_openings(station, 'ardop') and not marks_openings(None, 'ardop')
    assert not marks_openings(station, 'vara') and not marks_openings(station, 'pactor')
    station.cfg.station = Station(recognize=True, mark=('vara',))
    assert marks_openings(station, 'vara') and not marks_openings(station, 'ardop')


@pytest.mark.parametrize('kind, marks, differs', [
    ('connect-request-500', ('vara',), True), ('connect-response', ('vara',), True),
    ('connect-request-500-retry', ('vara',), True), ('session-chat-setup-response', ('vara',), True),
    ('connect-request', (), False), ('data', ('vara',), False)])
def test_vara_marks_its_connect_bursts_alone(kind, marks, differs):
    from hfmodem.kestrel.host.station_runtime import StationTransport
    aired = []
    link = SimpleNamespace(
        station=SimpleNamespace(arbiter=SimpleNamespace(receive_boundary=(0, 0)), audio=SimpleNamespace(samples=0),
                                cfg=SimpleNamespace(station=Station(recognize=True, mark=marks))),
        emit=lambda samples, width, **how: aired.append(samples) or True)
    transport = StationTransport(link)
    burst = np.asarray(openings.bursts('vara', 'W1ABC', 'K9XYZ', False)[1][0])
    transport.tx_metadata(bandwidth_hz=500, packet_kind=kind)
    transport.tx(burst)
    assert np.array_equal(aired[0], burst) is not differs


@pytest.fixture
def unmarkable(monkeypatch):
    def put(*args):
        raise AssertionError('the mark was put on a burst')
    monkeypatch.setattr(mark, 'put', put)


@pytest.mark.parametrize('settings', [Station(), Station(upgrade=True), Station(mark=('vara', 'ardop'))])
@pytest.mark.parametrize('calling', [True, False])
def test_a_station_told_nothing_keys_every_vara_opening_plain(settings, calling, unmarkable):
    from hfmodem.kestrel.host.station_runtime import _OPENINGS, StationTransport
    aired = []
    link = SimpleNamespace(
        station=SimpleNamespace(arbiter=SimpleNamespace(receive_boundary=(0, 0)), audio=SimpleNamespace(samples=0),
                                cfg=SimpleNamespace(station=settings)),
        emit=lambda samples, width, **how: aired.append(samples) or True)
    transport = StationTransport(link)
    for burst in map(np.asarray, openings.bursts('vara', 'W1ABC', 'K9XYZ', calling)[1]):
        for kind in _OPENINGS:
            transport.tx_metadata(bandwidth_hz=500, packet_kind=kind)
            transport.tx(burst)
            assert np.array_equal(aired.pop(), burst)


@pytest.mark.parametrize('settings', [Station(), Station(upgrade=True), Station(mark=('vara', 'ardop'))])
def test_a_station_told_nothing_keys_every_ardop_opening_plain(settings, unmarkable, monkeypatch):
    from hfmodem.besra.frame.callsign import pack_callsign
    from hfmodem.besra.phy import modulator
    modem, aired = BesraModem(threaded=False), []
    call = pack_callsign('W1ABC') + pack_callsign('K9XYZ')
    modem.marked = marks_openings(SimpleNamespace(cfg=SimpleNamespace(station=settings)), 'ardop')
    modem._emit_samples = lambda samples, **_: aired.append(samples) or 0
    monkeypatch.setattr(BesraModem, 'state', 'IRS')
    for kind in range(0x31, 0x3D):
        payload = bytes([24]) * 3 if kind >= 0x39 else call
        modem.send(kind, payload, 0x5E)
        plain = modulator.render_frame(kind, payload=payload, session_id=0xFF if kind < 0x39 else 0x5E,
                                       leader_ms=modem._leader_ms, trailer_ms=modem._trailer_ms)
        assert np.array_equal(aired.pop(), plain)


@pytest.mark.parametrize('chat', [True, False])
@pytest.mark.parametrize('width', ['500', '2300', '2750'])
def test_every_opening_a_vara_station_keys_is_marked_and_looked_for(width, chat):
    from hfmodem.kestrel.host.station_runtime import _OPENINGS
    from hfmodem.kestrel.vara import vara_arq, vara_frames, vara_mfsk
    station = vara_arq.VaraStationHandshake(('K9XYZ',), vara_arq.VaraIO(), bw=width)
    station._chat_profile = chat
    answers = []
    for level in range(1, 5):
        station._offer_level = level
        answers.append(station._connect_answer())
    calls = [vara_frames.connect_request(width), vara_frames.connect_request_retry(width)]
    for kinds, calling in (answers, True), (calls, False):
        looked = [np.asarray(one).tobytes() for one in openings.bursts('vara', 'W1ABC', 'K9XYZ', calling)[1]]
        for kind in kinds:
            assert kind.name.startswith(_OPENINGS)
            assert np.asarray(vara_mfsk.synth_burst('K9XYZ', kind)).tobytes() in looked
