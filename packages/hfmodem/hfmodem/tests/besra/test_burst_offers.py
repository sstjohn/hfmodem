# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.besra.burst.formats import format_at
from hfmodem.besra.burst.known import Known
from hfmodem.besra.host.run_server import _mail_observer

from .test_burst import TimedAir, close, exchange, formats_keyed, on_burst, pair, run_until, vox_tone


class OfferAir(TimedAir):
    def __init__(self, lose='', count=0):
        super().__init__()
        self.lose, self.count = lose, count
        self.sent = []

    def join(self, modem):
        super().join(modem)
        emit = modem._emit_samples

        def send(samples, *, label='', **about):
            self.sent.append((modem, label, self.clock, len(samples) / 12000))
            if label == self.lose and self.count:
                self.count -= 1
                samples = samples * 0
            return emit(samples, label=label, **about)
        modem._emit_samples = send

    def times(self, label):
        return [(at, length) for _, name, at, length in self.sent if name == label]


def finish(air, first, a, b):
    close(air, first, a, b)
    assert run_until(air, lambda: all(any(m is end and name == 'IDFrame'
                                         for m, name, *_ in air.sent) for end in (a, b)), 30)
    assert all('END NOT RECEIVED' not in line for m in (a, b) for line in m._observer.status)


@pytest.mark.parametrize('seconds', [0., .5])
def test_a_direct_call_leaves_time_for_vox_before_repeating(seconds):
    air, a, b, ao, bo = pair(2000, air=OfferAir())
    send = b.audio_out

    def lose_answer(samples):
        b.audio_out = send
        if seconds:
            send(vox_tone(samples, seconds))

    b.audio_out = lose_answer
    a.burst_connect('K7ABC', 2)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 30)
    (first, length), (again, _) = air.times('BurstReq')
    wait = .2 + seconds + format_at(18, 2000).seconds(1) + 1.2
    assert wait <= again - first - length < wait + .1
    finish(air, a, a, b)


@pytest.mark.parametrize('width', [1000, 2000])
def test_an_offer_first_heard_28_seconds_after_the_first_try(width, monkeypatch):
    air, a, b, ao, bo = pair(width, air=OfferAir('BurstProbe', 1))
    caller = a._burst
    send = caller._send_offer

    def offer(now):
        send(now)
        if caller._attempt == 1:
            caller._next = now + 28.

    monkeypatch.setattr(caller, '_send_offer', offer)
    a.connect('K7ABC', try_burst_more=True)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    (first, _), (last, _) = air.times('BurstProbe')
    assert last - first == pytest.approx(28.)
    assert len(air.times('BurstAck')) == 1
    exchange(air, a, b, ao, bo, b'mail', b'greeting')
    finish(air, a, a, b)


@pytest.mark.parametrize('lost', ['BurstProbe', 'BurstAck'])
@pytest.mark.parametrize('count', range(1, 6))
def test_each_offer_and_answer_can_be_lost(tmp_path, lost, count):
    air, a, b, ao, bo = pair(2000, air=OfferAir(lost, count))
    a.burst_known = Known(tmp_path / 'burst.json')
    a.burst_known.keep('K7ABC')
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'outbound', b'inbound')
    assert not air.count and len(air.times('BurstProbe')) == min(5, count + 1)
    assert on_burst(ao) == on_burst(bo) == (count < 5)
    finish(air, a if count % 2 else b, a, b)


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_five_complete_exchanges_before_legacy_mail(tmp_path, monkeypatch, width, capsys):
    air, a, b, ao, bo = pair(width, burst=(True, False), air=OfferAir())
    a.burst_known = Known(tmp_path / 'burst.json')
    a.burst_known.keep('K7ABC-0')
    forms = formats_keyed(monkeypatch, a)
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'mail', b'greeting')
    short = 'spread' if width >= 2000 else 21
    assert forms == [[short], [21], [short], [21], [short]]
    offers = air.times('BurstProbe')
    data = next(at for m, name, at, _ in air.sent if m is a and name[0].isdigit())
    for (at, length), after in zip(offers, [t for t, _ in offers[1:]] + [data]):
        assert after - at >= 2 * length + 2 - 1e-6
    assert data - offers[0][0] < (17 if width >= 2000 else 22) + 40
    observer = _mail_observer()(None)
    for line in ao.status:
        observer.modem_status(line)
    said = capsys.readouterr().out
    assert said.count('asking again') == 4
    assert 'K7ABC has Burst; asking again (3 of 5)' in said
    finish(air, a, a, b)


def test_only_offers_go_out_even_after_several_intervals(tmp_path):
    air, a, b, ao, bo = pair(2000, burst=(True, False), air=OfferAir())
    a.burst_known = Known(tmp_path / 'burst.json')
    a.burst_known.keep('K7ABC')
    a.connect('K7ABC')
    assert run_until(air, lambda: len(air.times('BurstProbe')) == 2, 25)
    a.set_cwid(True)
    a._unidentified_since = air.clock - 1800
    assert run_until(air, lambda: len(air.times('BurstProbe')) == 3, 20)
    start = air.times('BurstProbe')[0][0]
    assert [label for modem, label, at, _ in air.sent if modem is a and at >= start] == ['BurstProbe'] * 3


@pytest.mark.parametrize('try_burst_more', [False, True])
@pytest.mark.parametrize('known,burst,lost', [
    (False, False, ''), (True, False, ''), (True, True, 'BurstProbe'), (True, True, 'BurstAck')])
def test_burst_only_disconnects_without_legacy_payload(tmp_path, known, burst, lost, try_burst_more):
    air, a, b, ao, bo = pair(2000, burst=(True, burst), air=OfferAir(lost, 5 if lost else 0))
    a.burst_known = Known(tmp_path / 'burst.json')
    if known:
        a.burst_known.keep('K7ABC')
    a.connect('K7ABC', burst_only=True, try_burst_more=try_burst_more)
    assert run_until(air, lambda: a.connected and b.connected, 20)
    a.transmit(b'outbound')
    b.transmit(b'greeting')
    assert run_until(air, lambda: ao.disconnected and bo.disconnected, 90)
    assert a.ended == b.ended == 'disconnect'
    assert len(air.times('BurstProbe')) == (5 if known or try_burst_more else 2)
    assert 'BURST-SELECTION REQUIRED' in ao.status
    assert a._session.last_unconfirmed == b'outbound'
    assert not any(name[0].isdigit() or name == 'IDLE' for _, name, *_ in air.sent)
    assert run_until(air, lambda: len(air.times('IDFrame')) == 2, 15)
    assert not a._session._burst_only


def test_burst_only_yields_no_mail_on_an_early_legacy_turn():
    from hfmodem.besra.arq.session import BREAK

    air, a, b, ao, bo = pair(2000, burst=(True, False))
    a.connect('K7ABC', burst_only=True)
    assert run_until(air, lambda: a.connected and b.connected, 20)
    a.transmit(b'outbound')
    a._session.on_receive(BREAK, b'', a._session._session, True)
    assert run_until(air, lambda: ao.disconnected and bo.disconnected, 30)
    assert a.ended == b.ended == 'disconnect'
    assert 'BURST-SELECTION REQUIRED' in ao.status and a.confirmed == 0


def test_burst_only_ends_a_200_hz_grant_but_the_next_call_can_use_it():
    air, a, b, ao, bo = pair(2000, answers=200, air=OfferAir())
    a.connect('K7ABC', burst_only=True)
    assert run_until(air, lambda: ao.disconnected and bo.disconnected, 30)
    assert not air.times('BurstProbe') and 'BURST-SELECTION REQUIRED' in ao.status
    assert run_until(air, lambda: len(air.times('IDFrame')) == 2, 15)
    air.run(air.clock + 4)
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'out', b'back')
    close(air, a, a, b)


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_known_stations_get_at_least_the_ordinary_reply_time(tmp_path, width):
    known = Known(tmp_path / 'burst.json')

    def windows(**options):
        air, a, _, ao, _ = pair(width, burst=(True, False), air=OfferAir())
        a.burst_known = known
        a.connect('K7ABC', **options)
        while 'BURST-SELECTION NOT ANSWERED' not in ao.status and air.clock < 80:
            air.step()
        assert 'BURST-SELECTION NOT ANSWERED' in ao.status
        offers = air.times('BurstProbe')
        ends = [at for at, _ in offers[1:]] + [air.clock]
        return [end - at - length for (at, length), end in zip(offers, ends)]

    ordinary = windows()
    requested = windows(try_burst_more=True)
    known.keep('K7ABC')
    listed = windows()
    assert requested == pytest.approx(listed)
    assert len(ordinary) == 3 and len(listed) == 5
    assert listed[0] == pytest.approx(ordinary[0])
    if width >= 2000:
        assert min(listed[1::2]) >= ordinary[1] - 1e-6
        if width == 2000:
            assert ordinary[1] == pytest.approx(8.9, abs=.15)
        assert all(5 <= wait < 5.1 for wait in [ordinary[0], *listed[::2]])
    else:
        assert min(listed[1:]) >= ordinary[1] - 1e-6


@pytest.mark.parametrize('listed', [False, True])
@pytest.mark.parametrize('late,offers', [(3, 1), (6, 2)])
def test_late_burst_answer(tmp_path, monkeypatch, listed, late, offers):
    air, a, b, ao, bo = pair(2000, air=OfferAir())
    a.burst_known = Known(tmp_path / 'burst.json')
    if listed:
        a.burst_known.keep('K7ABC')
    accept = b._burst._accept

    def answer(offer, form, delay, life):
        accept(offer, form, delay + late, life)

    monkeypatch.setattr(b._burst, '_accept', answer)
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'outbound', b'inbound')
    assert on_burst(ao) and on_burst(bo)
    assert len(air.times('BurstProbe')) == offers
    finish(air, b, a, b)


def test_try_burst_more_records_a_successful_link(tmp_path):
    air, a, b, ao, bo = pair(2000, air=OfferAir('BurstProbe', 2))
    a.burst_known = Known(tmp_path / 'burst.json')
    a.connect('K7ABC', try_burst_more=True)
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'mail', b'greeting')
    assert on_burst(ao) and len(air.times('BurstProbe')) == 3
    finish(air, a, a, b)
    assert 'K7ABC' in Known(a.burst_known.path)


def test_try_burst_more_expires_after_one_call(tmp_path, capsys):
    air, a, b, ao, bo = pair(2000, burst=(True, False), air=OfferAir())
    a.burst_known = Known(tmp_path / 'burst.json')
    a.connect('K7ABC', try_burst_more=True)
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'mail', b'greeting')
    assert len(air.times('BurstProbe')) == 5
    observer = _mail_observer()(None)
    for line in ao.status:
        observer.modem_status(line)
    said = capsys.readouterr().out
    assert 'Asking K7ABC for Burst again (2 of 5)' in said
    assert 'K7ABC has Burst' not in said
    finish(air, a, a, b)
    assert not a.burst_known.path.exists()
    air.run(air.clock + 4)
    air.sent.clear()
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 20)
    exchange(air, a, b, ao, bo, b'next', b'reply')
    assert len(air.times('BurstProbe')) == 2
    finish(air, a, a, b)


@pytest.mark.parametrize('known', [False, True])
def test_a_station_known_to_have_burst_is_not_asked_whether_it_has_it(capsys, known):
    _mail_observer(known=known)(None).modem_status('BURST-SELECTION PROBING 0')
    said = capsys.readouterr().out
    assert ('used Burst with us before' in said) is known
    assert ('Waiting to learn' in said) is not known


def _mail_call(width, *, burst=True, **options):
    """A caller with nothing to say first, and a gateway whose greeting waits for its turn."""
    air, a, b, ao, bo = pair(width, burst=(True, burst), air=OfferAir(**options))
    offers, emit = [], a._burst._send_offer

    def send(now):
        offers.append(a._burst._offer)
        emit(now)

    a._burst._send_offer = send
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 30)
    b.transmit(b'greeting')
    return air, a, b, ao, bo, offers


@pytest.mark.parametrize('lost', ['BurstProbe', 'BurstAck'])
@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_a_mail_call_repeats_one_offer_after_two_were_lost(width, lost):
    air, a, b, ao, bo, offers = _mail_call(width, lose=lost, count=2)
    assert run_until(air, lambda: bytes(ao.rx) == b'greeting', 90)
    assert on_burst(ao) and on_burst(bo)
    assert len(offers) == 3 and offers[0] == offers[1] == offers[2]
    a.transmit(b'mail')
    assert run_until(air, lambda: bytes(bo.rx) == b'mail' and not a.queued, 60)
    finish(air, a, a, b)


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_a_gateway_without_burst_waits_for_one_more_offer_at_most(width):
    air, a, b, ao, bo, offers = _mail_call(width, burst=False)
    assert run_until(air, lambda: bytes(ao.rx) == b'greeting', 120)
    probes = air.times('BurstProbe')
    assert len(offers) == len(probes) == 3 and not on_burst(ao)
    idle = air.times('IDLE')[0][0]
    ordinary = 22 if width < 2000 else 19.2
    last_at, length = probes[2]
    assert last_at - probes[0][0] == pytest.approx(ordinary, abs=.3)
    assert 2 * length + 2 <= idle - last_at < (12 if width < 2000 else 6.5)
    a.transmit(b'mail')
    assert run_until(air, lambda: bytes(bo.rx) == b'mail' and not a.queued, 60)
    finish(air, a, a, b)


@pytest.mark.parametrize('width', [1000, 2000])
def test_our_own_data_is_not_held_for_a_third_offer(width):
    air, a, b, ao, bo = pair(width, burst=(True, False), air=OfferAir())
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 30)
    exchange(air, a, b, ao, bo, b'mail', b'greeting')
    assert len(air.times('BurstProbe')) == 2
    finish(air, a, a, b)


@pytest.mark.parametrize('width,late', [(2000, 12.), (2000, 14.), (2400, 13.), (1000, 16.), (500, 14.)])
def test_an_answer_that_crosses_the_last_offer_is_not_keyed_over(monkeypatch, width, late):
    air, a, b, ao, bo, offers = _mail_call(width, lose='BurstProbe', count=1)
    accept = b._burst._accept
    monkeypatch.setattr(b._burst, '_accept', lambda offer, form, delay, life:
                        accept(offer, form, delay + late, life))
    keyed = []
    for modem, other in ((a, b), (b, a)):
        def key(samples, modem=modem, other=other, send=modem.audio_out):
            keyed.append(air._busy(other, air.at, air.at + 1))
            send(samples)
        modem.audio_out = key
    assert run_until(air, lambda: bytes(ao.rx) == b'greeting', 150)
    assert not any(keyed) and len(offers) <= 3
    finish(air, a, a, b)


def test_a_turn_the_gateway_takes_first_ends_the_offers():
    from hfmodem.besra.arq.session import BREAK

    air, a, b, ao, bo, offers = _mail_call(2000, burst=False)
    assert run_until(air, lambda: len(offers) == 2, 25)
    a._session.on_receive(BREAK, b'', a._session._session, True)
    air.run(air.clock + 25)
    assert len(offers) == 2 and 'BURST-SELECTION NOT ANSWERED' in ao.status
