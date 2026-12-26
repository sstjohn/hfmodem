# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One mode in contact rests the others, which hear again as it ends."""
import numpy as np
import pytest

from hfmodem.besra.station_runtime import StationArdopModem
from hfmodem.core.audio import Block
from hfmodem.core.resample import to_card
from hfmodem.station.link import REST_HOLD_S, BesraLink, KestrelLink
from hfmodem.tests.besra.test_station_runtime import Observer
from hfmodem.tests.kestrel.test_station_runtime import open_modem, station, wait_for

FS = 48000
TICK = FS // 10


def push(link, samples):
    """`samples` as the card's next capture, one station tick of it at a time."""
    audio = link.station.audio
    for at in range(0, len(samples), TICK):
        block = np.asarray(samples[at:at + TICK], np.float32)
        link.lane.push(Block(0., audio.samples, block))
        audio.samples += len(block)
        link.poll()


def quiet(seconds):
    return np.random.default_rng(5).normal(0, .001, round(seconds * FS)).astype(np.float32)


def ardop_call():
    sent = []
    caller = StationArdopModem(lambda samples: sent.append(np.array(samples)))
    caller.start(Observer())
    try:
        caller.set_mycall('K7ABC')
        caller.connect('W9SSJ')
    finally:
        caller.stop()
    samples = to_card(sent[0], 12000).astype(np.float32)
    return .1 * samples / np.abs(samples).max()


def vara_call():
    st, sent = station()
    link = KestrelLink(st)
    modem, _ = open_modem(link)
    try:
        modem.connect('K7ABC', 'W9SSJ')
        wait_for(lambda: sent)
    finally:
        link.stop()
    samples = np.asarray(sent[0][0].audio, np.float32)
    return .1 * samples / np.abs(samples).max()


CALLS = dict(ardop=ardop_call, vara=vara_call)


@pytest.fixture(params=['ardop', 'vara'])
def answering(request):
    st, sent = station()
    if request.param == 'ardop':
        link = BesraLink(st)
        link.modem.start(Observer())
        link.modem.set_mycall('W9SSJ')
        link.modem.set_listen(True)
        wait_for(lambda: link._decoder.ready)
    else:
        link = KestrelLink(st)
        modem, _ = open_modem(link)
        modem.set_listen(True)
        wait_for(lambda: link.runtime.transport.hs is modem.station)
    try:
        yield request.param, link, sent
    finally:
        link.stop()


def answered(link, sent, seconds=1.):
    """Whether the call was answered by `seconds` of capture past here."""
    end = link.station.audio.samples + round(seconds * FS)
    while link.station.audio.samples < end and not sent:
        push(link, quiet(.1))
        wait_for(lambda: settled(link))
    return bool(sent)


def settled(link):
    if isinstance(link, KestrelLink):
        return link.runtime.transport.frames.empty()
    link.poll()
    if link._decoder._pending or not (link.modem._audio.empty() and link.modem._frames.empty()):
        return False
    link.modem.set_listen(True)     # returns once the owner is done with what it took
    return True


@pytest.mark.parametrize('after', [-1., 0., .5])
def test_a_call_across_the_end_of_another_contact_is_answered(answering, after):
    """`after`: how long past the call's last sample the contact ends."""
    mode, link, sent = answering
    call = np.concatenate([CALLS[mode](), quiet(1)])
    end = len(call) - FS + round(after * FS)
    token = link.station.arbiter.claim_contact('pactor')
    push(link, quiet(5))
    push(link, call[:end])
    assert not sent
    link.station.arbiter.release_contact('pactor', token)
    push(link, call[end:])
    assert sent or answered(link, sent)
    assert sent[0][0].protocol == mode
    assert link.station.arbiter.contact_protocol == mode


def test_a_call_too_old_to_answer_waits_for_its_repeat(answering):
    mode, link, sent = answering
    call = CALLS[mode]()
    token = link.station.arbiter.claim_contact('pactor')
    push(link, np.concatenate([quiet(1), call, quiet(2)]))
    link.station.arbiter.release_contact('pactor', token)
    push(link, quiet(.3))
    assert not answered(link, sent, .3)
    push(link, call)
    assert answered(link, sent)


def test_a_resting_receiver_decodes_nothing_and_keeps_only_its_last_seconds(answering):
    mode, link, _ = answering
    decoded = []
    if mode == 'ardop':
        link._decoder.submit = lambda serial, gen, epoch, at, samples, *rest: decoded.append(
            (at, len(samples))) or True
    else:
        feed = link.runtime.transport.feed
        link.runtime.transport.feed = lambda at, samples: decoded.append(
            (at, len(samples))) if len(samples) else feed(at, samples)
    push(link, quiet(1))
    assert decoded
    token = link.station.arbiter.claim_contact('pactor')
    decoded.clear()
    push(link, quiet(20))
    assert not decoded
    link.station.arbiter.release_contact('pactor', token)
    push(link, quiet(.1))
    assert decoded[0][0] >= link.station.audio.samples - round((REST_HOLD_S + .2) * FS)
    assert sum(n for _, n in decoded) == link.station.audio.samples - decoded[0][0]


def test_our_own_transmission_is_never_replayed_into_a_resumed_receiver(answering):
    _, link, _ = answering
    token = link.station.arbiter.claim_contact('pactor')
    push(link, quiet(1))
    floor = link.station.audio.samples + FS
    link.lane.flush_to(floor)
    push(link, quiet(2))
    assert link._kept[0].at == floor
    link.station.arbiter.release_contact('pactor', token)


def test_a_mode_does_not_rest_for_its_own_contact(answering):
    mode, link, _ = answering
    token = link.station.arbiter.claim_contact(mode)
    assert not link.resting
    link.station.arbiter.release_contact(mode, token)
