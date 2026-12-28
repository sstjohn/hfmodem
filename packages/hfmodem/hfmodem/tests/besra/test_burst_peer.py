# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A Burst peer that ends the link, slows down after its first data, or answers only a second call."""
import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.burst import wire
from hfmodem.besra.burst.formats import CONTROL_STEPS, format_at
from hfmodem.besra.host import run_server
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.station.mail import ArdopMail
from hfmodem.winlink import B2FSession, MailClient, compose

from .test_burst import (TimedAir, exchange, hear, key, labels, on_burst, pair, payload, run_until,
                         stream)
from .test_mail import _mail_args

FIRST_WORD = bytes([5, 0xff]) + bytes(16)
ENDED = '{} ended the link'


def abort_from(modem, session, step, body=FIRST_WORD):
    """The audio of an abort in the control format of ``step``."""
    fmt = format_at(CONTROL_STEPS[step], modem._burst.width)
    word = fmt, fmt.id & 31 if not fmt.synced else fmt.id, [wire.pack_control(body, session)]
    return modem._burst._render([word], session).audio


def quiet(air, *modems):
    """Runs until nobody has been keying for half a second."""
    def busy():
        return any(air._busy(m, air.at - 6000, air.at + 1) for m in modems)
    while busy():
        air.step()


def ended_once(rec, modem, peer):
    assert modem.state == ArdopState.DISC and modem.ended == 'peer_abort'
    assert not modem.close_acknowledged and not modem.queued
    assert rec.status.count(ENDED.format(peer)) == 1


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
@pytest.mark.parametrize('queued', [0, 900])
def test_an_abort_may_be_the_called_stations_first_word(width, queued):
    air, a, b, ao, bo = pair(width, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    a.transmit(payload(queued))
    keyed = labels(a)[a]
    assert run_until(air, lambda: on_burst(ao), 40)
    session = b._burst.stream.session if b._burst.stream else wire.session_value(b._burst.name)
    say = b.audio_out
    air.modems.remove(b)
    while not keyed:
        air.step()
    quiet(air, a)
    say(abort_from(b, session, 1))
    told = air.clock
    assert run_until(air, lambda: not a.connected, 8)
    assert air.clock < told + 5
    ended_once(ao, a, 'K7ABC')
    assert a._session.last_unconfirmed == payload(queued) and a.confirmed == 0
    before = len(keyed)
    run_until(air, lambda: False, 90)
    assert keyed[before:] == ['IDFrame']


@pytest.mark.parametrize('step', range(len(CONTROL_STEPS)))
@pytest.mark.parametrize('caller', [True, False])
def test_an_abort_sent_again_in_a_sturdier_format_ends_the_link(caller, step):
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    us, rec, peer, call = (a, ao, b, 'K7ABC') if caller else (b, bo, a, 'W9SSJ')
    session, say = peer._burst.stream.session, peer.audio_out
    audio = [abort_from(peer, session, s) for s in (step, min(step + 1, 5), min(step + 2, 5))]
    air.modems.remove(peer)
    us.transmit(payload(600))
    keyed = labels(us)[us]
    assert run_until(air, lambda: any(' poll' in label for label in keyed), 120)
    quiet(air, us)
    before = len(keyed)
    for samples in audio:
        say(samples)
        run_until(air, lambda: False, len(samples) / 12000 + 2)
        ended_once(rec, us, call)
    run_until(air, lambda: False, 30)
    assert keyed[before:] == ['IDFrame']
    assert us._session.last_unconfirmed == payload(600)
    # The station is ready for another contact.
    peer.abort(silent=True)
    peer.set_listen(True)
    air.modems.append(peer)
    us.set_listen(True)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)


def test_the_closing_identification_leaves_room_for_the_peers():
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    b.abort()
    assert run_until(air, lambda: not a.connected, 30)
    ended, keyed = air.clock, labels(a)[a]
    assert run_until(air, lambda: 'IDFrame' in keyed, 30)
    assert air.clock - ended > 4


def test_mail_says_who_ended_the_link_and_keeps_the_message(tmp_path, capsys):
    message = compose('W9SSJ', 'K7ABC', 'outbound', payload(12000))
    path = tmp_path / 'send.b2f'
    path.write_bytes(message.render())
    air = TimedAir()
    us, peer = BesraModem(bandwidth=1000), BesraModem(bandwidth=1000)
    for modem in (us, peer):
        air.join(modem)
    peer.set_mycall('K7ABC')
    peer.set_listen(True)
    rms = B2FSession('K7ABC', role='answering', target='W9SSJ')
    peer.start(ArdopMail(MailClient(rms, peer.transmit)))

    class Pump:
        def __getattr__(self, name):
            return getattr(us, name)

        @property
        def connected(self):
            air.run(air.clock + 4)
            if us.in_flight > 2000 and peer.connected:
                peer.abort()
            return us.connected

    args = _mail_args(tmp_path, burst_call=True, mail_send=[str(path)], mail_timeout=60)
    assert run_server._run_mail(args, Pump()) == 1
    out = capsys.readouterr().out
    assert '  K7ABC ended the link\n' in out
    assert 'session ended: K7ABC ended the link mid-exchange\n' in out
    assert 'stays in the outbox' in out and not rms.inbox


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('caller', [True, False], ids=['peer calls', 'peer is called'])
@pytest.mark.parametrize('arrived', ['nothing', 'heading', 'some', 'all'])
def test_first_data_sent_again_in_a_slower_format_is_delivered_once(monkeypatch, width, caller, arrived):
    """The sender takes its first data for lost, whether or not some of it was read."""
    data = payload(500)
    peer, us = stream(caller, width, 20., data), stream(not caller, width, 20.)
    forms = iter([8, 4, 1])
    monkeypatch.setattr(peer, '_choose', lambda size, room: format_at(next(forms, 1), width))
    now, sent = 0., []
    if not caller:
        frames, seconds = key(us, now)
        now += seconds
        hear(peer, frames, now)
    frames, seconds = key(peer, now)
    now += seconds
    if arrived != 'nothing':
        hear(us, frames, now, lambda f, w: arrived == 'heading' and not f.fmt.control
             or arrived == 'some' and w.index % 2 == 0 and not f.fmt.control)
        key(us, now)
    sent.append(frames[-1][0].fmt.id)
    peer._learn(0.)
    peer._deadline, peer.holder = None, True
    for _ in range(30):
        now += 1.
        if not (keyed := key(peer, now)):
            continue
        frames, seconds = keyed
        now += seconds
        if not frames[-1][0].fmt.control:
            sent.append(frames[-1][0].fmt.id)
        hear(us, frames, now)
        now += 1.
        frames, seconds = key(us, now)
        now += seconds
        hear(peer, frames, now)
        if not peer.out:
            break
    assert sent[:2] == [8, 4]
    assert bytes(us.got) == data and not peer.out
    assert us._rx_hash.digest() == peer._tx_hash.digest()


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('width', [500, 2000])
def test_a_peer_that_ends_the_old_link_on_the_first_call_is_called_again(verb, width):
    air, a, b, ao, bo = pair(width, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    a.abort(silent=True)
    ao.status.clear()
    keyed = labels(a)[a]
    getattr(a, verb)('K7ABC')
    quiet(air, a)
    b.abort()
    assert b._burst is not None and b.state == ArdopState.DISC
    assert run_until(air, lambda: a.connected and b.connected, 60)
    calls = [label for label in keyed if label.startswith(('BurstReq', 'ConReq'))]
    assert len(calls) >= 2
    assert not any('FAILED' in s or 'REJECTED' in s or 'ended the link' in s for s in ao.status)
    assert run_until(air, lambda: on_burst(ao), 40)
    exchange(air, a, b, ao, bo, payload(400), payload(300))


def test_a_mail_call_makes_more_than_one_burst_call():
    modem = BesraModem(bandwidth=1000)
    modem.set_mycall('W9SSJ')
    modem.start(run_server._mail_observer()(None))
    try:
        modem.audio_out = lambda samples: None
        modem.burst_connect('K7ABC')
        assert modem._burst._budget >= 2
    finally:
        modem.stop()
