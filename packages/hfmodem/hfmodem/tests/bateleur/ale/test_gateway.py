# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import pytest

from hfmodem.bateleur.ale import fsk, hflink, words as W
from hfmodem.bateleur.ale.controller import Controller, Event
from hfmodem.bateleur.ale.gateway import Gateway, slots
from hfmodem.bateleur.ale.history import History, WEEK
from .ether import Ether

CHANNELS = [7102000, 10145500, 14109000]
WORK = [14105000]
MODES = ['ION/2450', 'AETHER/500']


def test_age_hour_fading_and_two_radios(tmp_path):
    now = 3600 * 100
    first, second = [History(tmp_path / 'shared', lambda: now) for _ in range(2)]
    a, b, c = CHANNELS
    first.note('W9SSJ', b, dict(sinad=20, ber=2), worked=True)
    now += 12 * 3600
    second.note('W9SSJ', c, dict(sinad=15, ber=2))
    assert first.rank('W9SSJ', CHANNELS)[0] == c
    now += 12 * 3600
    assert second.rank('W9SSJ', CHANNELS)[0] == b
    first.note('W9SSJ', b, dict(sinad=-25, ber=20))
    first.note('W9SSJ', b, worked=False)
    assert second.rank('W9SSJ', CHANNELS) == [c, a, b]
    assert second.recent()[0].worked is False
    now += WEEK + 1
    assert second.recent() == []
    assert first.rank('W9SSJ', CHANNELS) == CHANNELS


def test_hints_are_not_observations(tmp_path):
    book = History(tmp_path / 'book')
    for bad in ['BAD/55/2 EXTRA', 'A/5/1 A/9/9', 'A/4/10081', 'A/5/2\n', 'A/5/2 ' * 1000,
                'A/5/2 GO 7102000', 'A/5/2 B/5/2 C/5/2 D/5/2', 'A/-1/5', '?/3/4']:
        book.hints('N0CALL', bad)
    assert not book.who_can_reach('A')
    book.hints('N0CALL', 'A/55/2')
    hint, = book.who_can_reach('A')
    assert (hint.via, hint.quality) == ('N0CALL', 55)
    assert 120 <= hint.age_s <= 121
    assert not book.recent() and book.report([], 90) == '-'


def test_modulated_link_and_order_wire(tmp_path):
    air = Ether(seed=3)
    nodes = []
    for call, modes in [('W9SSJ', MODES), ('N0ABC', MODES[1:])]:
        station = air.add(hflink.config(call, ['7102'], scanning=False))
        history = History(tmp_path / call, lambda: air.utc0 + air.now)
        nodes.append(Gateway(station.ctl, history, CHANNELS[:1], WORK, 'WL', lambda d, m=modes: m))
    a, b = nodes
    b.history.note('N1XYZ', CHANNELS[0], dict(sinad=15, ber=1))
    a.ctl._rng.seed(1)
    result = a.reach('N0ABC')

    def step():
        for node in nodes:
            events, node.ctl.events = node.ctl.events, []
            for event in events:
                node.event(event)
            node.tick(air.now)
        return a.move and b.move

    air.run(100, until=step)
    assert a.move and b.move and a.move.calling and not b.move.calling
    assert a.move.mode == b.move.mode == 'aether'
    assert a.move.width == b.move.width == 500 and a.move.dial == b.move.dial == WORK[0]
    assert a.who_can_reach('N1XYZ')[0].via == 'N0ABC'
    link = object()
    a.connected(link)
    assert result.result(0) is link
    b.returned('connect failed', air.now)
    assert b.move is None and b.ctl.state == b.ctl.AVAILABLE


def test_no_answer_busy_wrong_address_and_backoff(tmp_path):
    sent = []
    now = 0
    def send(words):
        sent.append((now, ctl.channel))
        return fsk.air_seconds(words)
    ctl = Controller(hflink.config('W9SSJ', ['a','b','c']), tune=lambda ch: True,
                     send=send, busy=lambda: ctl.channel == 1)
    book = History(tmp_path / 'history', lambda: now)
    node = Gateway(ctl, book, CHANNELS, WORK, 'WL', lambda d: MODES)
    for bad in ['W9SSJ', 'HFN', 'K?', 'A\n', '']:
        with pytest.raises(ConnectionError):
            node.reach(bad).result(0)
    book.note('N0ABC', CHANNELS[2], dict(sinad=10, ber=0))
    result = node.reach('N0ABC')
    for now in range(500):
        node.tick(now)
        ctl.tick(now)
        events, ctl.events = ctl.events, []
        for ev in events:
            node.event(ev)
    with pytest.raises(ConnectionError, match='no channel'):
        result.result(0)
    assert [ch for _, ch in sent] == [2, 0] * 3
    assert sent[4][0] - sent[3][0] > sent[2][0] - sent[1][0] >= 30
    assert book.recent()[0].age_s == now


def test_three_stations_unequal_windows_and_busy_pilot(tmp_path):
    # Frame simulation. A scanning receiver needs a complete trailing address.
    stations, bursts, found = {}, [], {}
    for name, minutes in [('W9SSJ', list(range(60))), ('W1ABC', list(range(5, 55))),
                          ('K1XYZ', list(range(60)))]:
        cfg = hflink.config(name, ['a', 'b', 'c'], base=True, listen_s=3)
        schedule = slots(name, minutes, CHANNELS)
        def send(words, name=name):
            duration = fsk.air_seconds(words)
            bursts.append((now + duration, name, stations[name].ctl.channel, W.parse(words)))
            return duration
        ctl = Controller(cfg, tune=lambda ch: True, send=send,
                         busy=lambda name=name: name == 'W9SSJ' and now < first + 10)
        ctl._sound_due = list(schedule.values())
        if name == 'W9SSJ':
            first = min(ctl._sound_due)
        stations[name] = SimpleNamespace(ctl=ctl, minutes=minutes)
    for i in range(7200):
        now = i / 2
        for name, station in stations.items():
            if int(now // 60) in station.minutes:
                station.ctl.tick(now)
                for end, sender, channel, frame in bursts:
                    if now < station.ctl._tx_end or sender == name or station.ctl.channel != channel or now > end:
                        continue
                    if end - now > 1.6:
                        station.ctl.signal(now)
                        station.ctl._pause_until = end + 0.5
                    elif end - now < .5 and station.ctl._pause_until > end:
                        station.ctl.heard(fsk.Received(frame, [], 0, 0, 1, 18, 0), now)
                        found.setdefault((name, sender), now)
    assert min(end for end, sender, *_ in bursts if sender == 'W9SSJ') >= first + 60
    assert max(found['W9SSJ', 'W1ABC'], found['W1ABC', 'W9SSJ']) == pytest.approx(872, abs=.5)
    assert len(found) == 6


def test_unlinked_misdirected_and_refused_offers(tmp_path):
    sent = []
    def send(words):
        sent.append(W.parse(words))
        return fsk.air_seconds(words)
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=send)
    gateway = Gateway(ctl, History(tmp_path / 'book'), CHANNELS, WORK, 'WL', lambda d: MODES)
    ctl.linked.add('N0ABC')
    ctl.state = ctl.LINKED
    text = 'MAIL WL ABC123 14105000 ION/2450 HEARD?'
    for remote, to in [('N0ABC', W.ALLCALL), ('N0XYZ', W.IN_LINK), ('N0ABC', 'W8ZZZ')]:
        frame = W.parse(W.call(to, remote, message=W.amd_words(text)))
        ctl.heard(fsk.Received(frame, [], 0, 0, 0, 20, 0), 0)
    for ev in ctl.events:
        gateway.event(ev)
    assert not gateway.pending
    for bad in [text + ' GO', text.replace('2450','-1'), 'GO ABC123 14105000 ION/2450']:
        gateway.event(Event('AMD', 'N0ABC', text=bad, in_link_end=W.TIS))
    assert not gateway.pending
    for bad in ['14105001 ION/2450', '14105000 ION/500', '14105000 RTTY/500']:
        ctl.linked.add('N0ABC')
        ctl.state = ctl.LINKED
        gateway.event(Event('AMD', 'N0ABC', text=f'MAIL WL ABC123 {bad}', t=ctl._tx_end, in_link_end=W.TIS))
        gateway.tick(ctl._tx_end + 2)
        assert sent[-1].amd == ['NO ABC123'] and sent[-1].terminator == W.TWAS
        assert gateway.move is None


def test_refusal_rotates_working_frequency_and_unknown_peer_times_out(tmp_path):
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=fsk.air_seconds)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], [*WORK, 7101000], 'WL', lambda d: MODES)
    ctl._rng.uniform = lambda low, high: 0
    result = node.reach('N0ABC')
    for now, dial in [(0, WORK[0]), (40, 7101000)]:
        node.tick(now)
        assert node.attempt == CHANNELS[0]
        ctl.state, ctl.linked = ctl.LINKED, {'N0ABC'}
        node.event(Event('LINKED', 'N0ABC', 0, t=now))
        node.tick(now + 1)
        token, offered, _, _ = node.offer
        assert offered == dial
        if now == 0:
            node.event(Event('AMD', 'N0ABC', text=f'NO {token}', t=9, in_link_end=W.TWAS))
            ctl._drop_links()
            node.event(Event('LINK_ENDED', 'N0ABC', text='by the far end'))
            node.tick(38)
            assert not node.attempt
    for peer, text in [('N0ABC', f'READY {token} 7101000 ION/2400'),
                       ('N0ABC', f'READY {token} 7102000 ION/2450'),
                       ('N0XYZ', f'READY {token} 7101000 ION/2450')]:
        node.event(Event('AMD', peer, text=text, t=57, in_link_end=W.TIS))
        assert not node.pending
    node.tick(110)
    assert not result.done() and node.work_index == 0
    node.tick(169)
    assert not node.attempt
    node.tick(170)
    assert node.attempt == CHANNELS[0]
    ctl.state, ctl.linked = ctl.LINKED, {'N0ABC'}
    node.event(Event('LINKED', 'N0ABC', 0, t=170))
    node.tick(171)
    assert node.offer[1] == WORK[0]
    node.tick(240)
    with pytest.raises(ConnectionError, match='no mail agreement'):
        result.result(0)
    assert not node.move and ctl.state == ctl.AVAILABLE


def test_limits_and_expiry(tmp_path, monkeypatch):
    from hfmodem.bateleur.ale import history
    monkeypatch.setattr(history, 'LIMIT', 3)
    now = 1000000
    book = History(tmp_path / 'db', lambda: now)
    for dial in range(10):
        book.note('N0ABC', dial, dict(sinad=20, ber=0))
        book.hints(f'N{dial}ABC', 'W9SSJ/50/0')
        now += 1
    assert len(book.recent()) == len(book.who_can_reach('W9SSJ')) == 3
    now += WEEK
    assert not book.who_can_reach('W9SSJ')


@pytest.mark.parametrize('service', ['WL', 'RP', 'RP/0', 'RP/15'])
def test_compact_mail_and_partial_vocabulary(service, tmp_path):
    from hfmodem.bateleur.ale.gateway import OFFER, expand, offer
    modes = ['AETHER/500', 'AETHER/2300', 'ION/2450', 'PACTOR/2500', 'PACTOR/500',
             'ARDOP/200', 'ARDOP/500', 'ARDOP/1000', 'ARDOP/2000', 'BURST/500',
             'BURST/1000', 'BURST/2000', 'BURST/2400', 'VARA/500', 'VARA/2300',
             'VARA/2750', 'MERCURY/500', 'MERCURY/2300', 'MERCURY/2750',
             'DATA2G/500', 'DATA2G/1200', 'DATA2G/2300', 'RPR/500', 'PACKET/500']
    text = offer(service, 'ABC123', WORK[0], modes)
    assert len(W.amd_words(text)) <= 30 and text.endswith(' HEARD?')
    assert list(expand(OFFER.fullmatch(text)[4])) == modes
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=fsk.air_seconds)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], WORK, ('RP', 'WL'),
                   lambda d: ['PACKET/500'], accepts=lambda s: s == service)
    with pytest.raises(ConnectionError, match='choose'):
        node.reach('N0ABC').result(0)
    ctl.state, ctl.linked = ctl.LINKED, {'N0ABC'}
    node.event(Event('AMD', 'N0ABC', text=text.replace('A1', 'Z9'), in_link_end=W.TIS))
    assert node.pending[1] == 'READY ABC123 14105000 PACKET/500 HEARD -'
    node.tick(2)
    node.event(Event('AMD', 'N0ABC', text='GO ABC123 14105000 PACKET/500', in_link_end=W.TWAS))
    node.event(Event('LINK_ENDED', 'N0ABC', text='by the far end'))
    assert node.move.service == service and node.move.mode == 'packet'


def test_skip_unknown_long_name(tmp_path):
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=fsk.air_seconds)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], WORK, ('RP', 'WL'), lambda d: MODES)
    node.event(Event('AMD', 'N0ABC', text='MAIL RP 012345 14105000 FUTURE/500 Z9 ION/2450',
                     in_link_end=W.TIS))
    assert node.pending[1] == 'READY 012345 14105000 ION/2450'


def test_scheduled_partner_one_pilot_and_deadline(tmp_path):
    from hfmodem.bateleur.ale.gateway import Window
    sent = []
    def send(words):
        sent.append(ctl.channel)
        return fsk.air_seconds(words)
    ctl = Controller(hflink.config('W9SSJ', ['a', 'b', 'c']), tune=lambda ch: True, send=send)
    book = History(tmp_path / 'heard', lambda: now)
    node = Gateway(ctl, book, CHANNELS, WORK, 'RP', lambda dial: MODES)
    with pytest.raises(ConnectionError, match='refused'):
        node.reach('N0ABC', window=Window(CHANNELS[1], MODES[0], 200, 0)).result(0)
    result = node.reach('N0ABC', window=Window(WORK[0], MODES[1], 200, 1))
    for now in range(300):
        node.tick(now)
        ctl.tick(now)
        events, ctl.events = ctl.events, []
        for event in events:
            node.event(event)
    assert result.exception(0) and sent == [1]
    result = node.reach('N0ABC', window=Window(WORK[0], MODES[0], 300, 0))
    node.tick(300)
    assert 'window closed' in str(result.exception(0)) and sent == [1]


def test_gateway_answers_only_individual_calls_and_bounds_idle_link(tmp_path):
    sent = []
    def send(words):
        sent.append(W.parse(words))
        return fsk.air_seconds(words)

    cfg = hflink.config('W9SSJ', ['a'])
    ctl = Controller(cfg, tune=lambda ch: True, send=send)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], WORK, 'WL', lambda d: MODES)

    def receive(to, now, text=''):
        frame = W.parse(W.call(to, 'N0ABC', message=W.amd_words(text) if text else []))
        ctl.heard(fsk.Received(frame, [], 0, 0, 0, 20, 0), now)
        events, ctl.events = ctl.events, []
        for event in events:
            node.event(event)

    for name in (*hflink.NETS, W.ANYCALL, W.ALLCALL):
        receive(name, 1)
        assert ctl.state == ctl.AVAILABLE and not sent
    receive('W9SSJ', 2)
    assert ctl.state == ctl.AWAIT_ACK and len(sent) == 1
    receive('W9SSJ', 5)
    assert ctl.state == ctl.LINKED
    for now in (15, 25, 35, 49):
        receive(W.IN_LINK, now, 'JUST TALKING')
        ctl.activity(now)
        node.tick(now)
        assert ctl.state == ctl.LINKED
    node.tick(50)
    assert not ctl.linked and ctl.state == ctl.AVAILABLE
    assert sent[-1].terminator == W.TWAS
    assert Controller(cfg, tune=lambda ch: True, send=send)._pertinent(['HFN']) == ('net', 'HFN')


def test_lost_agreement_and_jitter_on_every_pass(tmp_path):
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=fsk.air_seconds)
    jitter = iter([3, 7, 11])
    ctl._rng.uniform = lambda low, high: next(jitter)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], WORK, 'WL', lambda d: MODES)
    result = node.reach('N0ABC')
    for start, wait in [(0, 3), (43, 7), (120, 11)]:
        node.tick(start)
        node.tick(start + wait - 1)
        assert not node.attempt and not result.done()
        now = start + wait
        node.tick(now)
        assert node.attempt == CHANNELS[0]
        ctl.state, ctl.linked = ctl.LINKED, {'N0ABC'}
        node.event(Event('LINKED', 'N0ABC', 0, t=now))
        node.tick(now + 1)
        assert node.offer[1] == WORK[0]
        ctl._drop_links()
        node.event(Event('LINK_ENDED', 'N0ABC', t=now + 10, text='by the far end'))
    with pytest.raises(ConnectionError, match='before handover'):
        result.result(0)


def test_incoming_handover_completes_matching_search(tmp_path):
    ctl = Controller(hflink.config('W9SSJ', ['a']), tune=lambda ch: True, send=fsk.air_seconds)
    node = Gateway(ctl, History(tmp_path / 'heard'), CHANNELS[:1], WORK, 'WL', lambda d: MODES)
    result = node.reach('N0ABC')
    ctl.state, ctl.linked = ctl.LINKED, {'N0ABC'}
    node.event(Event('LINKED', 'N0ABC', 0))
    node.event(Event('AMD', 'N0ABC', text='MAIL WL 012345 14105000 ION/2450', t=1, in_link_end=W.TIS))
    node.tick(2)
    node.event(Event('AMD', 'N0ABC', text='GO 012345 14105000 ION/2450', t=18, in_link_end=W.TWAS))
    ctl._drop_links()
    node.event(Event('LINK_ENDED', 'N0ABC', text='by the far end', t=18))
    assert not node.move.calling
    link = object()
    node.connected(link)
    node.returned('link closed', 30)
    assert result.result(0) is link
    node.tick(300)
    assert not node.target and not node.attempt and ctl.state == ctl.AVAILABLE


def test_previewed_sound_survives_busy_and_late_scan(tmp_path):
    cfg = hflink.config('W9SSJ', ['a'], base=True, listen_s=3)
    ctl = Controller(cfg, tune=lambda ch: True, send=fsk.air_seconds, busy=lambda: now == due + 3)
    due, = slots('W9SSJ', list(range(60)), CHANNELS[:1]).values()
    ctl.schedule_sounds([due])
    for now in [due, due + 3, due + 63, due + 66]:
        ctl.tick(now)
    assert len([ev for ev in ctl.events if ev.kind == 'SOUNDED']) == 1
    for hour in range(1, 5):
        assert ctl._sound_due == [due + hour * 3600]
        now = due + hour * 3600 + 15
        ctl.tick(now)
        ctl.tick(now + 3)
