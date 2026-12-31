# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The payload-cipher seam of ARDOP Burst. ``Shift`` adds one to every byte."""
import ast
import hashlib
import threading
import time
from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.besra import monitor
from hfmodem.besra.arq.session import CONREQ_MAX
from hfmodem.besra.burst import cipher as CIPHER, wire
from hfmodem.besra.burst.cipher import FIXED, OFF, RANDOM, LinkCipher, LinkContext
from hfmodem.besra.burst.receiver import Frame, Word
from hfmodem.besra.burst.stream import Stream
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.host.server import HostServer

from .test_burst import Path, close, exchange, key, hear, on_burst, pair, payload, run_until
from .test_burst import same_challenges  # noqa: F401

LOOKUP = CIPHER.provider
LINK = LinkContext('W9SSJ', 'K7ABC', True)
PREAMBLE = b'\0preamble\0'
SECRET = b'the quick brown fox jumps over the lazy dog. '


def shift(data, by=1):
    return bytes(b + by & 255 for b in data)


class Shift:
    def __init__(self, waits=False, preamble=PREAMBLE):
        self.head, self.waits, self.mine = b'', waits, preamble

    def preamble(self):
        return self.mine

    def encrypt(self, data):
        if self.waits and len(self.head) < len(PREAMBLE):
            raise BlockingIOError
        return shift(data)

    def decrypt(self, data):
        need = len(PREAMBLE) - len(self.head)
        self.head += data[:need]
        if not PREAMBLE.startswith(self.head):
            raise ValueError('no key fits')
        return shift(data[need:], -1) if need < len(data) else b''


def refuse(exc):
    raise exc


class Provider:
    def __init__(self, mode=FIXED, required=False, cipher=Shift):
        self.mode, self.must, self.cipher, self.asked = mode, required, cipher, []

    def offered_mode(self, link):
        self.asked.append(link)
        if isinstance(self.mode, Exception):
            raise self.mode
        return self.mode

    def required(self, link):
        return self.must

    def open(self, mode, link):
        self.asked.append((mode, link))
        if mode == RANDOM and self.cipher is Shift:
            return Shift(waits=True)
        return self.cipher()


@pytest.fixture(autouse=True)
def no_provider(monkeypatch):
    monkeypatch.setattr(CIPHER, 'provider', lambda: None)


@pytest.fixture
def install(monkeypatch):
    def put(*args, **kw):
        provider = Provider(*args, **kw)
        monkeypatch.setattr(CIPHER, 'provider', lambda: provider)
        return provider
    return put


def end(caller=True, mode=OFF, required=False, outbound=b'', width=1000, snr=10., answer='all'):
    got, out, told = bytearray(), bytearray(outbound), []
    link = replace(LINK, local_is_caller=caller)
    cipher = provider = CIPHER.provider()
    if provider is not None:
        provider = copy(provider)
        provider.mode, provider.must = mode, required
        cipher = LinkCipher(provider, link, answer)
    s = Stream(width, 0x1234, out, caller=caller, snr=snr, deliver=got.extend,
               confirm=lambda n: out.__delitem__(slice(n)), cipher=cipher, settled=told.append)
    s.got, s.out, s.told, s.keyings = got, out, told, []
    if cipher is not None:
        cipher.wait(5.)
        s.collect()
        told.clear()
    return s


def talk(a, b, *, lose=lambda count, frame: False, limit=2000.):
    """Two streams taking turns until nothing is left to send. ``lose`` picks lost frames."""
    now = count = quiet = 0
    while now < limit and quiet < 40 and not (a.refusal or b.refusal):
        quiet += 1
        for one, other in ((a, b), (b, a)):
            if (keyed := key(one, now)) is None:
                continue
            frames, seconds = keyed
            one.keyings.append(frames)
            now += seconds + .3
            kept = [f for f in frames if not lose(count, f[0])]
            count += 1
            if kept:
                hear(other, kept, now)
        if a.out or b.out:
            quiet = 0
        now += .5
    return now


def on_air(*streams):
    return b''.join(w.body for s in streams for frames in s.keyings
                    for f, words in frames if not f.fmt.control for w in words)


def modes(stream):
    return [wire.Control.unpack(words[0].body[:18]).encryption for frames in stream.keyings
            for f, words in frames if f.fmt.control]


@pytest.mark.parametrize('mode', [RANDOM, FIXED])
def test_data_goes_both_ways_encrypted_behind_each_preamble(install, mode):
    provider = install()
    a, b = end(True, mode, outbound=SECRET * 60), end(False, mode, outbound=SECRET * 30)
    talk(a, b)
    assert bytes(b.got) == SECRET * 60 and bytes(a.got) == SECRET * 30
    assert SECRET not in on_air(a, b) and shift(SECRET) in on_air(a) and shift(SECRET) in on_air(b)
    assert PREAMBLE in on_air(a) and PREAMBLE in on_air(b)
    assert a.told == b.told == [mode] and a.encrypted and b.encrypted
    assert set(modes(a) + modes(b)) == {mode}
    assert [asked[0] for asked in provider.asked if isinstance(asked, tuple)] == [mode, mode]
    sent = a.base, b.base
    assert sent == (len(PREAMBLE) + 60 * len(SECRET), len(PREAMBLE) + 30 * len(SECRET))
    assert (b.in_order, a.in_order) == sent
    assert a._tx_hash.digest() == b._rx_hash.digest() == hashlib.sha256(
        PREAMBLE + shift(SECRET * 60)).digest()


@pytest.mark.parametrize('ours,theirs', [(FIXED, OFF), (OFF, FIXED), (RANDOM, FIXED)])
def test_modes_that_differ_leave_the_link_in_the_clear(install, ours, theirs):
    install()
    a, b = end(True, ours, outbound=SECRET * 9), end(False, theirs, outbound=SECRET * 9)
    talk(a, b)
    assert a.got == b.got == SECRET * 9
    assert not a.encrypted and not b.encrypted and PREAMBLE not in on_air(a, b)
    # A station announces its mode until it hears another, and none from then on.
    for one, mode in ((a, ours), (b, theirs)):
        said = modes(one)
        assert said == sorted(said, reverse=True) and said[-1] == OFF
        assert set(said) <= {mode, OFF}


@pytest.mark.parametrize('lost', [(), (0,), (1,), (0, 1), (1, 2), (0, 2, 3, 5), (2, 4, 6)])
@pytest.mark.parametrize('mode', [RANDOM, FIXED])
def test_lost_transmissions_leak_and_lose_nothing(install, mode, lost):
    install()
    a = end(True, mode, True, SECRET * 80)
    b = end(False, mode, True, SECRET * 40)
    talk(a, b, lose=lambda count, frame: count in lost)
    assert bytes(b.got) == SECRET * 80 and bytes(a.got) == SECRET * 40
    assert SECRET[:12] not in on_air(a, b)


@pytest.mark.parametrize('lost', [(), (0,), (1,), (0, 1), (1, 2), (0, 2, 3)])
@pytest.mark.parametrize('ours,theirs', [(FIXED, OFF), (FIXED, RANDOM)])
@pytest.mark.parametrize('caller', [True, False])
def test_a_station_that_requires_encryption_ends_a_clear_link_unused(
        install, lost, ours, theirs, caller):
    install()
    strict = end(caller, ours, True, SECRET * 20)
    other = end(not caller, theirs, outbound=SECRET * 20)
    pair_ = (strict, other) if caller else (other, strict)
    talk(*pair_, lose=lambda count, frame: count in lost)
    assert 'encryption is required' in strict.refusal
    assert not strict.got and not other.got and not on_air(strict)
    assert strict.next(9999.) is None and len(strict.out) == 20 * len(SECRET)


def test_data_whose_control_word_was_lost_is_held_until_the_mode_is_known(install):
    install()
    a, b = end(True, FIXED), end(False, FIXED, outbound=SECRET * 4)
    frames, seconds = key(a, 0.)
    assert frames[0][0].fmt.control
    hear(b, frames, seconds)
    frames, more = key(b, seconds)
    assert len(frames) == 2
    hear(a, frames[1:], seconds + more)
    assert not a.got and a.told == []
    again, _ = key(a, 60.)
    assert wire.Control.unpack(again[0][1][0].body[:18]).kind == wire.POLL
    hear(b, again, 62.)
    talk(a, b)
    assert bytes(a.got) == SECRET * 4 and a.told == [FIXED]


def test_data_before_our_first_control_word_shows_a_station_without_encryption(install):
    install()
    a, b = end(True, OFF, outbound=SECRET), end(False, FIXED)
    frames, seconds = key(a, 0.)
    hear(b, frames[1:], seconds)
    assert b.told == [OFF] and bytes(b.got) == SECRET


@pytest.mark.parametrize('changed', [OFF, RANDOM, 3])
def test_a_mode_that_changes_in_mid_link_ends_it(install, changed):
    install()
    a, b = end(True, FIXED, outbound=SECRET * 4), end(False, FIXED)
    talk(a, b)
    got = bytes(b.got)
    a.out += SECRET
    a._mode = changed
    poll = a._poll()
    fmt, value, raw = poll[0]
    hear(b, [(Frame(fmt, value, 0., 0., 1, snr=15.), [Word(0, raw[0], np.zeros(fmt.n))])], 900.)
    assert 'announced' in b.refusal and b.next(999.) is None and bytes(b.got) == got


def test_a_clear_link_stays_clear_whatever_is_announced_later():
    a, b = end(True, OFF, outbound=SECRET), end(False, OFF)
    talk(a, b)
    b._hear_mode(FIXED)
    assert b.refusal is None and b.told == [FIXED] and b._mode == OFF


class Broken(Shift):
    def encrypt(self, data):
        raise RuntimeError('lost')


@pytest.mark.parametrize('cipher,why', [
    (lambda: Shift(preamble=b'another!!!'), 'no key fits'), (Broken, 'the payload cipher failed'),
    (lambda: None, 'does not serve FIXED')])
def test_a_cipher_that_fails_ends_the_link(install, cipher, why):
    install(cipher=cipher)
    a, b = end(True, FIXED, outbound=SECRET), end(False, FIXED, outbound=SECRET)
    talk(a, b)
    assert any(why in (s.refusal or '') for s in (a, b))
    assert not a.got and not b.got and SECRET not in on_air(a, b)


def test_purged_host_bytes_are_not_sent(install):
    install()
    a, b = end(True, FIXED, outbound=payload(60000)), end(False, FIXED)
    now = 0.
    while not b.got:
        for one, other in ((a, b), (b, a)):
            if (keyed := key(one, now)) is not None:
                now += keyed[1] + .3
                hear(other, keyed[0], now)
        now += .5
    del a.out[a.in_flight:]
    a.out += b'afterwards'
    talk(a, b)
    assert bytes(b.got).endswith(b'afterwards') and len(b.got) < 60000
    assert payload(60000).startswith(bytes(b.got)[:-10])


def test_the_host_is_not_closed_on_while_its_bytes_wait_for_the_cipher(install):
    install()
    a = end(True, RANDOM, outbound=SECRET)
    b = end(False, RANDOM)
    a.finished = True
    talk(a, b)
    assert bytes(b.got) == SECRET


#: What two stations key for this script with no provider.
BEFORE = '40bd177389ee22c62e126821c8480d5ed5b549ef94caaca7bd62bbdd1478b862'


def scripted():
    a, b = end(True, outbound=payload(3000, 1)), end(False, outbound=payload(2000, 2))
    now = talk(a, b, lose=lambda count, frame: count % 5 == 3)
    assert a.got == payload(2000, 2) and b.got == payload(3000, 1)
    a.finished = b.finished = True
    now = now + talk(a, b)
    digest = hashlib.sha256()
    for s in (a, b):
        for frames in s.keyings:
            for frame, words in frames:
                digest.update(repr((frame.fmt.id, frame.value)).encode())
                digest.update(b''.join(w.body for w in words))
    digest.update(repr(round(now, 3)).encode())
    return digest.hexdigest()


def test_without_a_provider_every_word_and_its_time_are_as_before():
    assert scripted() == BEFORE


def test_a_provider_that_offers_nothing_changes_nothing(install):
    install(OFF)
    assert scripted() == BEFORE


# -- whole stations -----------------------------------------------------------


def notices(rec):
    return [s[len(CIPHER.NOTICE):] for s in rec.status if s.startswith(CIPHER.NOTICE)]


def stations(bandwidth=1000, path=None, answer='all', **kw):
    air, a, b, ao, bo = pair(bandwidth, path or Path(noise=300), **kw)
    b._session.answer_cipher_modes = answer
    return air, a, b, ao, bo


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('mode', [RANDOM, FIXED])
def test_an_encrypted_contact(install, verb, mode):
    provider = install(mode, True)
    air, a, b, ao, bo = stations()
    b._session.regulatory = 'part97'
    told = []
    for rec in (ao, bo):
        rec.modem_encrypted = lambda rec=rec: told.append(rec)
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(900, 1), payload(400, 2))
    close(air, a, a, b)
    said = CIPHER.name(mode)
    assert sorted(told, key=id) == sorted((ao, bo), key=id)
    assert notices(ao) == [f'link with K7ABC is encrypted ({said})']
    assert notices(bo) == [f'link with W9SSJ is encrypted ({said})',
                           f'part97 profile selected: this link to W9SSJ is encrypted ({said})']
    assert not any('MISMATCH' in s for r in (ao, bo) for s in r.status)
    assert {link for link in provider.asked if isinstance(link, LinkContext)} == {
        LINK, replace(LINK, local_is_caller=False)}


@pytest.mark.parametrize('installed,why', [
    (True, 'answering encrypted links is not enabled'),
    (False, 'this version of hfmodem does not support encrypted transmission')])
def test_a_request_for_encryption_is_answered_in_the_clear(install, monkeypatch, installed, why):
    provider = install()
    air, a, b, ao, bo = stations(answer='none')
    a.connect('K7ABC')
    if not installed:
        monkeypatch.setattr(CIPHER, 'provider', lambda: None)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300, 1), payload(200, 2))
    assert notices(ao) == ['link with K7ABC is in the clear: we announced FIXED, '
                           'it announced no encryption']
    assert notices(bo) == ['link with W9SSJ is in the clear',
                           f'link with W9SSJ is in the clear: it announced FIXED, but {why}']
    assert not any(asked for asked in provider.asked
                   if isinstance(asked, LinkContext) and not asked.local_is_caller)


def ends_unused(air, a, b, ao, bo, limit=120):
    a.transmit(SECRET)
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC and ao.states, limit)
    assert not ao.rx.strip().startswith(SECRET) and SECRET not in bytes(ao.rx) + bytes(bo.rx)


@pytest.mark.parametrize('installed', [True, False])
def test_a_required_mode_that_the_peer_lacks_ends_the_contact(install, monkeypatch, installed):
    provider = install(FIXED)
    provider.required = lambda link: link.local_is_caller
    air, a, b, ao, bo = stations(answer='none')
    a.connect('K7ABC')
    if not installed:
        monkeypatch.setattr(CIPHER, 'provider', lambda: None)
    assert run_until(air, lambda: on_burst(ao), 40)
    b.transmit(SECRET)
    ends_unused(air, a, b, ao, bo)
    assert notices(ao) == ['ending the link with K7ABC: encryption is required: '
                           'we announced FIXED, the peer no encryption']


@pytest.mark.parametrize('strict_caller', [True, False])
def test_an_older_link_ends_where_encryption_is_required(install, strict_caller):
    provider = install(FIXED)
    burst = (True, False) if strict_caller else (False, True)
    provider.required = lambda link: link.local_is_caller == strict_caller
    air, a, b, ao, bo = stations(burst=burst, answer='none' if strict_caller else 'all')
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    b.transmit(SECRET)
    ends_unused(air, a, b, ao, bo)
    assert any('older ARDOP link' in text and 'ending' in text
               for text in notices(ao if strict_caller else bo))


def test_an_older_link_goes_on_in_the_clear_where_encryption_is_only_offered(install):
    install(FIXED)
    air, a, b, ao, bo = stations(burst=(True, False))
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, b'there', b'back')
    assert notices(ao) == ['link with K7ABC is in the clear: encryption needs ARDOP Burst, '
                           'and this is an older ARDOP link']


def test_a_call_that_cannot_be_encrypted_as_required_is_not_placed(install):
    install(FIXED, True)
    air, a, _, _, _ = stations(burst=(False, True))
    with pytest.raises(ValueError, match='not placed: encryption is required'):
        a.connect('K7ABC')
    assert a.state == ArdopState.DISC


def test_settings_that_cannot_be_read_stop_a_call(install):
    install(ValueError('key: 3 characters are too few'))
    _, a, _, _, _ = stations()
    said = []
    host = HostServer(a, quiet=True)
    host._mycall, host._send_cmd = 'W9SSJ', said.append
    host._dispatch('ARQCALL K7ABC 5')
    assert 'key: 3 characters are too few' in said[-1] and said[-1].startswith('FAULT')
    assert a.state == ArdopState.DISC


@pytest.mark.parametrize('burst', [True, False])
def test_settings_that_cannot_be_read_end_an_answered_link(install, burst):
    provider, why = install(OFF), ValueError('key: 3 characters are too few')
    provider.required = lambda link: False if link.local_is_caller else refuse(why)
    air, a, b, ao, bo = stations(burst=(burst, True), answer='none')
    a.connect('K7ABC')
    b.transmit(SECRET)
    assert run_until(air, lambda: b.connected or notices(bo), 40)
    ends_unused(air, a, b, ao, bo)
    assert notices(bo) == ['ending the link with W9SSJ: key: 3 characters are too few']


def test_bad_provider_settings_end_a_call_we_would_have_encrypted(install):
    provider, why = install(), ValueError('key: 3 characters are too few')
    provider.offered_mode = lambda link: OFF if link.local_is_caller else refuse(why)
    air, a, b, ao, bo = stations()
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(bo), 40)
    ends_unused(air, a, b, ao, bo)
    assert notices(bo) == ['ending the link with W9SSJ: key: 3 characters are too few']


def test_a_provider_that_fails_to_load_stops_calls_and_is_said_once(monkeypatch, caplog):
    class Entry:
        name = 'shift'

        def load(self):
            raise ImportError('key=hunter2')
    groups = []
    monkeypatch.setattr(CIPHER, 'entry_points', lambda group: groups.append(group) or [Entry()])
    LOOKUP.cache_clear()
    broken = LOOKUP()
    assert LOOKUP() is broken
    LOOKUP.cache_clear()
    assert groups == ['hfmodem.ardop.cipher'] and caplog.text.count('could not be loaded') == 1
    assert 'hunter2' not in caplog.text
    monkeypatch.setattr(CIPHER, 'provider', lambda: broken)
    why = "the payload cipher 'shift' could not be loaded (ImportError)"
    answered = replace(LINK, local_is_caller=False)
    for link, answer, refusal in (
            (LINK, 'none', why), (answered, 'all', why), (answered, 'none', why)):
        cipher = LinkCipher(broken, link, answer)
        cipher.wait(5.)
        assert cipher.terms.refusal == refusal
    _, a, _, _, _ = stations()
    with pytest.raises(ValueError, match='not placed: the payload cipher .* could not be loaded'):
        a.connect('K7ABC')


@pytest.mark.parametrize('error', [
    RuntimeError('hunter2'), UnicodeDecodeError('utf-8', b'hunter2', 0, 1, 'bad'), KeyError('hunter2')])
def test_only_a_plain_value_error_is_quoted(error):
    assert CIPHER.failed(error) == f'the payload cipher failed ({type(error).__name__})'
    assert CIPHER.failed(ValueError('no key fits')) == 'no key fits'


class Slow(Provider):
    """Takes ``delay`` over every call: seconds, or an event."""

    def __init__(self, delay, *args, **kw):
        super().__init__(*args, **kw)
        self.delay = delay

    def pause(self):
        self.delay.wait(60) if isinstance(self.delay, threading.Event) else time.sleep(self.delay)

    def offered_mode(self, link):
        self.pause()
        return super().offered_mode(link)

    def open(self, mode, link):
        self.pause()
        cipher = super().open(mode, link)
        for name in ('encrypt', 'decrypt'):
            work = getattr(cipher, name)
            setattr(cipher, name, lambda data, work=work: (self.pause(), work(data))[1])
        return cipher


@pytest.fixture
def slow(monkeypatch):
    never = threading.Event()

    def put(delay=None, *args, **kw):
        provider = Slow(never if delay is None else delay, *args, **kw)
        monkeypatch.setattr(CIPHER, 'provider', lambda: provider)
        return provider
    yield put
    never.set()


def paced(air, done, limit, pace=.1):
    """`run_until`, with ``pace`` seconds for the provider in every one of the air's."""
    until = air.clock + limit
    while not done() and air.clock < until:
        air.run(max_time=air.clock + .5, quiet_ticks=1000)
        time.sleep(pace / 2)
    return done()


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('mode', [RANDOM, FIXED])
def test_a_slow_cipher_holds_up_no_key(slow, monkeypatch, verb, mode):
    monkeypatch.setattr(CIPHER, 'PATIENCE_S', .01)
    slow(.3, mode, True)
    air, a, b, ao, bo = stations()
    getattr(a, verb)('K7ABC', 5)
    assert a.state == ArdopState.ISS and not a.connected
    assert paced(air, lambda: on_burst(ao) and on_burst(bo), 90)
    a.transmit(SECRET * 20)
    b.transmit(SECRET * 10)
    assert paced(air, lambda: len(bo.rx) >= 20 * len(SECRET) and len(ao.rx) >= 10 * len(SECRET), 400)
    assert bytes(bo.rx) == SECRET * 20 and bytes(ao.rx) == SECRET * 10
    a.disconnect()
    assert paced(air, lambda: a.state == b.state == ArdopState.DISC, 90)


def test_a_call_that_waits_for_its_cipher_goes_out_at_its_own_bandwidth(slow, monkeypatch):
    monkeypatch.setattr(CIPHER, 'PATIENCE_S', .01)
    slow(.3, RANDOM)
    air, a, b, ao, bo = stations()
    usual = a.bandwidth
    a.set_call_bandwidth(2000, False)
    assert usual == 1000
    a.connect('K7ABC')
    assert a._session._held_call is not None
    assert paced(air, lambda: a._session._held_call is None, 30)
    assert a._session._conreq_type == CONREQ_MAX[2000]
    a.abort()
    assert a.state == ArdopState.DISC and a.bandwidth == usual


def test_a_call_whose_cipher_never_answers_can_be_aborted(slow):
    slow()
    air, a, b, ao, bo = stations()
    start = time.monotonic()
    a.connect('K7ABC')
    run_until(air, lambda: False, 3)
    a.abort()
    assert time.monotonic() - start < 3 and a.state == ArdopState.DISC and not a._burst.caller


def test_a_call_is_given_up_when_its_cipher_never_answers(slow, monkeypatch):
    monkeypatch.setattr(CIPHER, 'LIMIT_S', .3)
    slow()
    air, a, b, ao, bo = stations()
    a.connect('K7ABC')
    assert paced(air, lambda: a.state == ArdopState.DISC, 30)
    assert notices(ao) == ['call to K7ABC not placed: the payload cipher took longer than 0 s']


@pytest.mark.parametrize('job', ['offered_mode', 'open', 'encrypt', 'decrypt'])
def test_a_link_whose_cipher_stops_answering_is_ended(slow, monkeypatch, job):
    monkeypatch.setattr(CIPHER, 'LIMIT_S', .3)
    provider = slow(0.)
    never = threading.Event()
    stuck = lambda *_: never.wait(60)  # noqa: E731
    if job == 'offered_mode':
        provider.offered_mode = lambda link: FIXED if link.local_is_caller else stuck()
    elif job == 'open':
        provider.open = lambda mode, link: Shift() if link.local_is_caller else stuck()
    else:
        class Stuck(Shift):
            pass
        setattr(Stuck, job, stuck)
        provider.open = lambda mode, link: Shift() if link.local_is_caller else Stuck()
    air, a, b, ao, bo = stations()
    a.burst_connect('K7ABC', 5)
    a.transmit(SECRET)
    b.transmit(SECRET)
    assert paced(air, lambda: bool(bo.states) and a.state == b.state == ArdopState.DISC, 200)
    never.set()
    assert notices(bo)[-1].endswith('the payload cipher took longer than 0 s')
    assert SECRET not in bytes(bo.rx)


def test_a_station_that_requires_encryption_but_answers_none_declines(install):
    provider = install(OFF)
    provider.required = lambda link: not link.local_is_caller
    air, a, b, ao, bo = stations(answer='none')
    a.burst_connect('K7ABC', 5)
    b.transmit(SECRET)
    assert run_until(air, lambda: on_burst(bo), 40)
    ends_unused(air, a, b, ao, bo)
    assert notices(bo) == ['ending the link with W9SSJ: encryption is required, '
                           'but answering encrypted links is not enabled']


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
def test_a_refused_call_leaves_the_next_answered_one_on_burst(install, verb):
    provider = install(ValueError('no key'))
    air, a, b, ao, bo = stations()
    with pytest.raises(ValueError, match='no key'):
        getattr(a, verb)('K7ABC', 5)
    with pytest.raises(ValueError):
        a.connect('K7ABC-99')
    provider.mode = OFF
    a.set_listen(True)
    b.connect('W9SSJ')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)


# -- listening only -----------------------------------------------------------


class Taped(Path):
    def __init__(self, unheard=(), **kw):
        super().__init__(**kw)
        self.tape, self.unheard = [], unheard

    def __call__(self, samples):
        heard = super().__call__(samples)
        self.tape.append(heard if self.count - 1 not in self.unheard
                         else np.zeros_like(heard))
        return heard


def overheard(mode, *, bandwidth=1000, verb='burst_connect', lose=(), unheard=()):
    path = Taped(noise=300, lose=lose, unheard=unheard)
    air, a, b, ao, bo = stations(bandwidth, path)
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, SECRET * 3, SECRET * 2)
    exchange(air, a, b, ao, bo, b'over to you', b'and back')
    close(air, a, a, b)
    return np.concatenate([*path.tape, np.zeros(12000, dtype='<i2')])


def told(audio, capsys):
    monitor._decode_capture(monitor.Demodulator(), monitor.BurstMonitor(), audio, 0.)
    return [line.split(maxsplit=1)[1] for line in capsys.readouterr().out.splitlines()
            if 'K7ABC' in line or 'W9SSJ' in line]


def text(lines, call):
    return ''.join(ast.literal_eval(line.split(': ', 1)[1]) for line in lines
                   if line.startswith(f"{call}: '")).encode()


@pytest.mark.parametrize('bandwidth,verb', [
    (1000, 'burst_connect'), (2000, 'connect'), (2400, 'burst_connect'), (500, 'connect')])
@pytest.mark.parametrize('mode', [OFF, FIXED])
def test_the_monitor_reads_both_directions(install, capsys, bandwidth, verb, mode):
    provider = install(mode)
    audio = overheard(mode, bandwidth=bandwidth, verb=verb, lose=(11,))
    provider.asked.clear()
    lines = told(audio, capsys)
    assert text(lines, 'W9SSJ') == SECRET * 3 + b'over to you'
    assert text(lines, 'K7ABC') == SECRET * 2 + b'and back'
    assert f'W9SSJ > K7ABC  Burst link, {bandwidth} Hz' in lines
    assert ('W9SSJ > K7ABC  link is ' + ('encrypted (FIXED)' if mode else 'in the clear')) in lines
    assert 'W9SSJ > K7ABC  Burst link closed' in lines
    assert provider.asked == ([(FIXED, LinkContext('W9SSJ', 'K7ABC', False, True))] * 2
                              if mode else [])


@pytest.mark.parametrize('why', ['no provider', 'random', 'no key', 'missed'])
def test_the_monitor_labels_what_it_cannot_read(install, monkeypatch, capsys, why):
    mode = RANDOM if why == 'random' else FIXED
    provider = install(mode)
    audio = overheard(mode, unheard=(3,) if why == 'missed' else ())
    if why == 'no provider':
        monkeypatch.setattr(CIPHER, 'provider', lambda: None)
    elif why == 'random':
        provider.open = lambda mode, link: None
    elif why == 'no key':
        monkeypatch.setattr(Shift, 'decrypt', lambda self, data: (_ for _ in ()).throw(
            ValueError('no key fits')))
    lines = told(audio, capsys)
    label = f'B encrypted ({CIPHER.name(mode)})'
    assert any('K7ABC: ' in line and line.endswith(label) for line in lines)
    if why == 'missed':
        assert any(line.endswith('B not heard') for line in lines)
    else:
        assert not any(": '" in line for line in lines)
    assert any('closed' in line for line in lines)


@pytest.mark.parametrize('mode', [OFF, FIXED])
def test_the_monitor_never_names_the_wrong_station(install, capsys, mode):
    install(mode)
    path = Taped(noise=300)
    air, a, b, ao, bo = stations(path=path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, SECRET * 3, SECRET.upper() * 2)
    exchange(air, a, b, ao, bo, b'over to you', b'AND BACK')
    close(air, a, a, b)
    named = unnamed = 0
    for unheard in range(2, 8):
        tape = [np.zeros_like(x) if i == unheard else x for i, x in enumerate(path.tape)]
        lines = told(np.concatenate([*tape, np.zeros(12000, dtype='<i2')]), capsys)
        ours, theirs = text(lines, 'W9SSJ'), text(lines, 'K7ABC')
        assert ours == ours.lower() and theirs == theirs.upper(), (unheard, lines)
        named += bool(ours and theirs)
        unnamed += any(line.startswith("W9SSJ or K7ABC: '") for line in lines)
    assert named and unnamed
