# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Whole sessions: the published ones byte for byte, then ours against ourselves."""
import random

import pytest

from hfmodem.radiopost import session as session_module, wire
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import DeviceKey, issue
from hfmodem.radiopost.message import Message
from hfmodem.radiopost.session import SILENCE_S, Answerer, Caller
from hfmodem.radiopost.store import Store
from hfmodem.radiopost.wire import Pdu

from .vectors import KEYS, MESSAGES, drawing, load, message, seed, station

NOW = 1794249600


@pytest.fixture
def reads_zstandard(monkeypatch):
    """The vectors' stations also list the optional compression in `caps`."""
    monkeypatch.setattr(session_module, 'COMPRESSIONS', (0, 1, 2))


def transmissions(name, index=None):
    data = load(name)
    return (data if index is None else data['sessions'][index])['transmissions']


def sent(row):
    return bytes.fromhex(row['bytes_hex'])


def mid(name):
    return bytes.fromhex(MESSAGES[name]['content_id_hex'])


def play(ours, rows, us):
    """Our side of a published session, given the other side's bytes."""
    out = ours.start()
    for row in rows:
        data = sent(row)
        if row['from'] == us:
            assert out == data
            out = b''
        else:
            assert out == b''
            broken = row.get('broken')
            out = ours.feed(data[:broken['received_bytes']] if broken else data)
    return out


def test_a_session_with_a_gateway(tmp_path, reads_zstandard):
    store = station(tmp_path, 'facundo', now=1794235200, outgoing=('facundo-reply', 'facundo-to-ana'))
    store.advance(418)
    store.gateway_holds('N1CALL-10', True)
    caller = Caller(store, 'N1CALL-10', direct=False, auto=1000, want=[mid('eoc-420')],
                    clock=lambda: 1794235200, random=drawing('f3e403391bfdb0fd'))
    assert play(caller, transmissions('session-01'), 'client') == b''
    assert caller.done and not caller.failure
    assert caller.received == [message('maria-419'), message('eoc-420')]
    assert not store.queued() and store.cursor == 420


def test_transfers_resume_through_another_gateway(tmp_path, reads_zstandard):
    sessions = load('session-02')['sessions']
    store = station(tmp_path, 'facundo', now=1794256800, outgoing=('facundo-report',))
    store.advance(420)
    photo = mid('maria-421')
    for index, gateway in enumerate(('N1CALL-10', 'N1CALL-10', 'N2CALL-5')):
        store.gateway_holds(gateway, index < 2)
        now = sessions[index]['client_clock']
        caller = Caller(store, gateway, direct=False, auto=1000, want=[photo], clock=lambda: now,
                        random=drawing(sessions[index]['nonce_hex']))
        assert play(caller, sessions[index]['transmissions'], 'client') == b''
        caller.link_lost()
        assert bool(caller.failure) == (index < 2)
        assert bool(store.queued()) == (index < 1)
        # Whole, it is claimed until a WELCOME no longer lists it.
        assert store.partials('downloads') == [[], [(photo, 4800)], [(photo, 6121)]][index]
    assert [row.message for row in store.inbox()] == [message('maria-421')]


@pytest.mark.parametrize('us', ['caller', 'called'])
def test_station_to_station(tmp_path, reads_zstandard, us):
    data = load('session-03')
    if us == 'caller':
        store = station(tmp_path, 'facundo', now=1794249600, outgoing=('facundo-direct', 'facundo-to-eoc'))
        # The published caller offers the newer message first, unlike RP-3 §6.1.
        oldest_first = store.queued
        store.queued = lambda *address: oldest_first(*address)[::-1]
        ours = Caller(store, 'N0CALL', auto=wire.decode(sent(data['transmissions'][0])[2:])[1].auto,
                      clock=lambda: 1794249600, random=drawing('0db0c3d9fd330023'))
    else:
        store = station(tmp_path, 'ana', now=1794249647, outgoing=('ana-to-facundo',))
        ours = Answerer(store, 'N0CALL', clock=lambda: 1794249647, random=drawing('60a035f8dcce37be'))
    assert play(ours, data['transmissions'], us) == b''
    received, delivered = (('ana-to-facundo', 'facundo-direct') if us == 'caller'
                           else ('facundo-direct', 'ana-to-facundo'))
    assert ours.received == [message(received)] and ours.sent == [message(delivered)]
    assert ours.done == (us == 'caller')
    ours.link_lost()
    assert not ours.failure
    row, = store.inbox()
    proof = store.proof(row.session)
    assert store.sender_account(row.session).address == message(received).sender
    direct = load('direct')['cases'][0]['session']
    mine, theirs = direct['mine'], direct['theirs']
    if us == 'called':
        mine, theirs = theirs, mine
    from base64 import urlsafe_b64decode
    for kept, given in ((store.proof(row.session, 'mine'), mine), (proof, theirs)):
        assert [urlsafe_b64decode(given[name] + '==') for name in kept._fields] == list(kept)
    assert [item.message.id for item in store.queued()] == (
        [message('facundo-direct').id, message('facundo-to-eoc').id] if us == 'caller' else [])


@pytest.mark.parametrize('limit', [None, 120])
def test_answer_upload_limit(tmp_path, limit):
    from hfmodem.core.config import ConfigError, HeldMail
    from .test_office import frames
    one = station(tmp_path, 'facundo', now=NOW)
    two = station(tmp_path, 'ana', now=NOW)
    for invalid in (63, 1025, 80.5):
        with pytest.raises(ConfigError):
            HeldMail(rp_max_message_kb=invalid)
    if limit:
        two.held_mail = HeldMail(rp_max_message_kb=limit)
    boundary = (limit or 64) * 1024

    def letter(n):
        return Message.compose(one.credential.address, [two.credential.address], 'Test', 'x' * n, date=NOW)

    sample = boundary - 512
    overhead = len(letter(sample).canonical) + 1 - sample
    for size in (boundary, boundary + 1):
        msg = letter(size - overhead)
        air = b'\0' + msg.canonical
        assert len(air) == size
        one.queue(msg, air=air)
    caller = Caller(one, 'N0CALL', clock=lambda: NOW)
    called = Answerer(two, 'N0CALL', clock=lambda: NOW)
    called.start()
    welcome, done = frames(called.feed(caller.start()))
    first, second = one.queued()
    assert welcome[1].accept == [[first.id, 0]]
    assert welcome[1].decline == [[second.id, Code.TOO_LARGE]]
    assert done[0] == Pdu.DONE and not two.inbox()
    caller.link_lost()
    called.link_lost()


def test_local_mail_from_a_cut_off_gateway(tmp_path, reads_zstandard):
    """A message with serial 0 is asked for by its ID; one handed to a gateway
    without Internet stays queued."""
    rows = transmissions('session-05', 1)
    hello = wire.decode(sent(rows[0])[2:])[1]
    store = station(tmp_path, 'facundo', now=hello.time)
    store.advance(hello.cursor)
    store.gateway_holds(hello.gateway, hello.credential is None)
    caller = Caller(store, hello.gateway, direct=False, auto=hello.auto, want=[mid('shelter3-to-facundo')],
                    clock=lambda: hello.time, random=drawing(hello.nonce.hex()))
    assert play(caller, rows, 'client') == b''
    assert caller.received == [message('shelter3-to-facundo')] and store.cursor == hello.cursor


# -- our two sides against each other

class Pair:
    """Two stations and a link that may break after any number of bytes."""

    def __init__(self, path, *, caller_mail=('facundo-direct',), called_mail=('ana-to-facundo',),
                 skew=0, **options):
        self.monotonic = 0.
        self.one = station(path, 'facundo', now=NOW, outgoing=caller_mail)
        self.two = station(path, 'ana', now=NOW, outgoing=called_mail)
        self.skew, self.options = skew, options

    def call(self, *, cut=None, chunk=None, change=lambda side, data: data):
        """One call; `cut` is how many bytes cross, both ways together, first."""
        self.caller = Caller(self.one, 'N0CALL', clock=lambda: NOW, monotonic=lambda: self.monotonic,
                             **self.options)
        self.called = Answerer(self.two, 'N0CALL', clock=lambda: NOW + self.skew,
                               monotonic=lambda: self.monotonic)
        assert self.called.start() == b''
        self.crossed = 0
        out, side = self.caller.start(), 0
        ends = self.called, self.caller
        while out:
            out = change(side, out)
            taken = out if cut is None else out[:max(0, cut - self.crossed)]
            self.crossed += len(taken)
            step = chunk or len(taken) or 1
            answer = b''.join(ends[side].feed(taken[i:i + step]) for i in range(0, len(taken), step))
            if len(taken) < len(out):
                break
            out, side = answer, 1 - side
        for end in ends:
            end.link_lost()
        return self.caller, self.called

    @property
    def settled(self):
        return not self.one.queued('ana@hampost.org') and not self.two.queued('facundo@radiopost.org')


@pytest.mark.parametrize('chunk', [1, 7, None])
def test_mail_crosses_both_ways_however_the_link_splits_it(tmp_path, chunk):
    pair = Pair(tmp_path)
    caller, called = pair.call(chunk=chunk)
    assert not caller.failure and not called.failure and pair.settled
    assert called.received == [message('facundo-direct')] and caller.received == [message('ana-to-facundo')]
    caller, called = pair.call()
    assert not caller.received + called.received + caller.sent + called.sent
    assert not pair.one.partials('downloads')


def test_automatic_call_to_a_personal_station(tmp_path):
    pair = Pair(tmp_path, direct=None, caller_mail=('facundo-direct', 'facundo-to-eoc'))
    pair.one.advance(432)
    caller, called = pair.call()
    assert called._hello.cursor == 0 and pair.one.cursor == 432
    assert caller.received == [message('ana-to-facundo')]
    assert called.received == [message('facundo-direct')]
    assert pair.one.proof(pair.one.inbox()[0].session)
    assert any(item.id == mid('facundo-to-eoc') for item in pair.one.queued())


def test_unlisted_station_cannot_take_or_decline_mail_unsigned(tmp_path):
    store = station(tmp_path, 'facundo', now=NOW, outgoing=('facundo-direct', 'facundo-to-eoc'))
    store.advance(42)
    store.gateway_holds('N0CALL', True)
    caller = Caller(store, 'N0CALL', direct=None, clock=lambda: NOW)
    _, hello = wire.decode(caller.start()[2:])
    assert hello.cursor == 0 and hello.credential is not None
    first, second = [offer[0] for offer in hello.offers]
    welcome = wire.encode(Pdu.WELCOME, version=1, session=bytes(8), status=wire.READY, time=NOW,
                          online=True, cached=False, accept=[[first, 0]], decline=[[second, Code.ALREADY_HAVE]],
                          waiting=[], more=0)
    kind, error = wire.decode(caller.feed(welcome + wire.encode(Pdu.DONE))[2:])
    assert kind == Pdu.ERROR and error.code == Code.CREDENTIAL_REQUIRED and error.fatal
    assert caller.done and any('--gateway' in line for line in caller.log_lines)
    assert not caller.feed(wire.encode(Pdu.RECEIPT, complete=[first]))
    assert not caller.sent and {item.id for item in store.queued()} == {first, second}
    assert store.gateway_holds('N0CALL') and store.cursor == 42


def long_mail(sender, to, size, date=NOW):
    noise = random.Random(size).randbytes(size)
    return Message.compose(sender, [to], 'Long', 'See the file.\n', date=date,
                           files=[('noise.bin', 'application/octet-stream', noise)])


def test_a_link_dropped_at_every_stage_loses_nothing(tmp_path):
    out = long_mail('facundo@radiopost.org', 'ana@hampost.org', 2500)
    back = long_mail('ana@hampost.org', 'facundo@radiopost.org', 3100)

    def fresh(name):
        path = tmp_path / name
        path.mkdir()
        pair = Pair(path, caller_mail=(), called_mail=())
        pair.one.queue(out)
        pair.two.queue(back)
        return pair

    whole = fresh('whole')
    whole.call()
    total = whole.crossed
    assert whole.settled
    for cut in [*range(0, total, 193), total - 1]:
        pair = fresh(str(cut))
        pair.call(cut=cut)
        first = pair.crossed
        caller, called = pair.call()
        assert not caller.failure and not called.failure and pair.settled
        assert [row.message for row in pair.two.inbox()] == [out]
        assert [row.message for row in pair.one.inbox()] == [back]
        # Beside the greeting, only the PDU in flight is sent again.
        assert first + pair.crossed <= total + 2 * wire.MIN_PDU + 1000
        for store in (pair.one, pair.two):
            store.close()


def test_a_link_that_keeps_dropping_still_gets_through(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    pair.one.queue(long_mail('facundo@radiopost.org', 'ana@hampost.org', 9000))
    pair.two.queue(long_mail('ana@hampost.org', 'facundo@radiopost.org', 9000))
    calls = 0
    while not pair.settled:
        pair.call(cut=3000)
        calls += 1
        assert calls < 20
    assert len(pair.one.inbox()) == len(pair.two.inbox()) == 1


@pytest.mark.parametrize('skew', [601, -601, 86400 * 30])
def test_a_wrong_clock_is_answered_with_a_challenge(tmp_path, skew):
    pair = Pair(tmp_path, skew=skew)
    caller, called = pair.call()
    assert not caller.failure and not called.failure and pair.settled
    assert any('challenge' in line for line in caller.log_lines)
    row, = pair.two.inbox()
    assert pair.two.proof(row.session).statement == pair.one.proof(pair.caller._session, 'mine').statement


def test_a_call_heard_before_must_sign_again(tmp_path):
    pair = Pair(tmp_path)
    recorded = []
    pair.call(change=lambda side, data: recorded.append(data) or data)
    # Another process, on the same file.
    replay = Answerer(Store(pair.two.path, clock=lambda: NOW), 'N0CALL', clock=lambda: NOW)
    replay.start()
    answer = replay.feed(recorded[0])
    assert wire.decode(answer[2:])[1].status == wire.SIGN
    answer = replay.feed(wire.encode(Pdu.AUTH, signature=bytes(64)))
    assert wire.decode(answer[2:])[1].code == Code.SIGNATURE_INVALID


def test_an_unsigned_hello_by_hash_is_asked_for_both(tmp_path):
    pair = Pair(tmp_path)
    caller = Caller(pair.one, 'N0CALL', clock=lambda: NOW)
    called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW)
    called.start()
    _, hello = wire.decode(caller.start()[2:])
    hello.credential, hello.credential_hash, hello.signature = None, caller.credential.hash, None
    out, side = called.feed(wire.encode(Pdu.HELLO, **vars(hello))), 0
    asked = []
    while out:
        asked.append(wire.decode(out[2:2 + int.from_bytes(out[:2], 'big')])[0])
        out, side = (caller, called)[side].feed(out), 1 - side
    assert asked[:4] == [Pdu.WELCOME, Pdu.CREDENTIAL, Pdu.WELCOME, Pdu.AUTH]
    assert caller.done and not caller.failure and pair.settled


def test_mail_for_someone_else_is_kept_back_and_refused(tmp_path):
    pair = Pair(tmp_path, caller_mail=('facundo-to-eoc',), called_mail=())
    first_call = Caller(pair.one, 'N0CALL', clock=lambda: NOW)
    caller, called = pair.call()
    assert not called.received and len(pair.one.queued()) == 1 and not caller.failure
    assert not Caller(pair.one, 'N0CALL', clock=lambda: NOW)._offers
    called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW)
    called.start()
    called.feed(first_call.start())
    item, = pair.one.queued()
    pushed = wire.encode(Pdu.MSG, id=item.id, offset=0, total=len(item.air), data=item.air)
    receipt = called.feed(pushed + wire.encode(Pdu.DONE))
    assert wire.decode(receipt[2:])[1].failed == [[item.id, Code.REFUSED_BY_POLICY]]
    assert not pair.two.inbox() and not pair.two.partials('facundo@radiopost.org')


def test_a_station_that_does_not_prove_itself_gets_nothing(tmp_path):
    pair = Pair(tmp_path)

    def unproved(side, data):
        if side == 0:
            return data
        size = int.from_bytes(data[:2], 'big')
        _, welcome = wire.decode(data[2:2 + size])
        if welcome.credential is None:
            return data
        welcome.credential = welcome.signature = None
        return wire.encode(Pdu.WELCOME, **vars(welcome)) + data[2 + size:]
    caller, called = pair.call(change=unproved)
    assert 'credential-required' in caller.failure and not caller.sent and not caller.received
    assert not called.received and called.failure


def test_strangers_and_expired_credentials_are_refused(tmp_path):
    pair = Pair(tmp_path)
    pair.two.distrust('radiopost.org')
    assert 'unknown-post-office' in pair.call()[0].failure
    pair = Pair(tmp_path / 'late')
    office = DeviceKey(seed('po:radiopost.org'))
    pair.one.keep_credential(issue(office, serial=9, address='facundo@radiopost.org', operator='KK4ODA',
                                   device=pair.one.device.public, issued=NOW - 100, expires=NOW))
    assert 'credential-expired' in pair.call()[0].failure


def test_more_mail_than_one_hello_or_welcome_holds(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    for n in range(80):
        pair.one.queue(Message.compose('facundo@radiopost.org', ['ana@hampost.org'], f'{n}', 'a', date=NOW + n))
        pair.two.queue(Message.compose('ana@hampost.org', ['facundo@radiopost.org'], 'x' * 60, f'{n}', date=NOW + n))
    calls = 0
    while not pair.settled:
        caller, called = pair.call()
        assert not caller.failure and not called.failure and calls < 8
        calls += 1
    assert [row.message.subject for row in pair.two.inbox()] == [str(n) for n in range(80)]
    assert len(pair.one.inbox()) == 80


def test_large_mail_waits_until_it_is_asked_for(tmp_path):
    pair = Pair(tmp_path, called_mail=(), auto=1000)
    big = long_mail('ana@hampost.org', 'facundo@radiopost.org', 5000)
    pair.two.queue(big)
    caller, _ = pair.call()
    assert not caller.received and not caller.failure and any(big.id in line for line in caller.log_lines)
    pair.options['want'] = [big.content_id]
    assert pair.call()[0].received == [big]


# -- silence, damage and hostile bytes

def test_silence_ends_a_session_but_our_own_sending_does_not(tmp_path):
    pair = Pair(tmp_path)
    called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW, monotonic=lambda: pair.monotonic)
    called.start()
    pair.monotonic = SILENCE_S - 1
    called.tick()
    assert not called.done
    pair.monotonic = 10 * SILENCE_S
    called.tick(sending=True)
    pair.monotonic += SILENCE_S - 1
    called.tick()
    assert not called.done
    pair.monotonic += 1
    called.tick()
    assert called.done and called.failure == 'timeout'


@pytest.mark.parametrize('first, code', [
    (b'CQ CQ DE K1ABC\r', Code.TOO_LARGE), (b'\0\0', Code.MALFORMED), (b'\0\x01\xa0', Code.MALFORMED),
    (wire.encode(Pdu.DONE), Code.MALFORMED), (wire.encode(Pdu.AUTH, signature=bytes(64)), Code.MALFORMED),
    (wire.encode(Pdu.NOTICE, text='hello'), Code.MALFORMED),
    (b'\x03\xe8' + b'\x81' * 1000, Code.MALFORMED), (b'\0\x09\xa1\0\x9b' + b'\xff' * 6, Code.MALFORMED),
    (b'\0\x0e\xa2\0\x04\x01\x5b' + b'\xff' * 8, None)])
def test_first_bytes_that_are_not_a_hello(tmp_path, first, code):
    called = Answerer(station(tmp_path, 'ana', now=NOW), 'N0CALL', clock=lambda: NOW)
    called.start()
    answer = called.feed(first)
    if code is None:
        assert answer == b''  # one byte short of its frame
        answer, code = called.feed(b'\0'), Code.MALFORMED
    kind, error = wire.decode(answer[2:])
    assert kind == Pdu.ERROR and error.code == code
    assert called.failure and called.feed(b'more') == b''


@pytest.mark.parametrize('side', [0, 1])
def test_damaged_sessions_never_raise_or_keep_a_wrong_message(tmp_path, side):
    pair = Pair(tmp_path)
    rng = random.Random(side)
    good = {message('facundo-direct').id, message('ana-to-facundo').id}
    for _ in range(300):
        def damage(sender, data):
            if sender != side:
                return data
            data = bytearray(data)
            for _ in range(rng.choice((1, 1, 3))):
                data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
            return bytes(data[:rng.randrange(1, len(data) + 1)] if rng.random() < .2 else data)
        pair.call(change=damage)
        for store in (pair.one, pair.two):
            assert {row.message.id for row in store.inbox()} <= good


def test_a_sender_cannot_overrun_or_reorder_a_message(tmp_path):
    pair = Pair(tmp_path, called_mail=())
    item, = pair.one.queued()
    size = len(item.air)
    for bad in (dict(offset=0, total=size + 1, data=item.air + b'x'), dict(offset=5, total=size, data=item.air[5:]),
                dict(offset=0, total=size, data=b''), dict(offset=0, total=size, data=item.air + b'x')):
        caller = Caller(pair.one, 'N0CALL', clock=lambda: NOW)
        called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW)
        called.start()
        called.feed(caller.start())
        assert called.stage == 'receiving'
        answer = called.feed(wire.encode(Pdu.MSG, id=item.id, **bad))
        assert wire.decode(answer[2:])[1].code == Code.MALFORMED
    assert not pair.two.inbox()


def test_the_opening_bytes_name_the_protocol(tmp_path):
    hello = Caller(station(tmp_path, 'facundo', now=NOW), 'N0CALL', clock=lambda: NOW).start()
    assert wire.opens_session(hello) and wire.opens_session(hello[:5])
    assert all(wire.opens_session(hello[:n]) is None for n in range(5))
    for other in (b'[RMS Express-1.7-B2FHM$]\r', b';FW: K1ABC\r', b'5 <AWQ>', b'hello\r', b'\0\0\xa0'):
        assert wire.opens_session(other) is False


def test_the_key_file_is_private(tmp_path):
    store = station(tmp_path, 'ana', now=NOW)
    assert store.path.stat().st_mode & 0o077 == 0
    assert store.device.public.hex() == KEYS['device:ana']['public_hex']
    with pytest.raises(ValueError, match='another device'):
        station(tmp_path, 'facundo', now=NOW).keep_credential(store.credential.raw)


@pytest.mark.parametrize('kind', [Pdu.HELLO, Pdu.WELCOME])
def test_a_false_signature_ends_the_call(tmp_path, kind):
    pair = Pair(tmp_path)

    def forge(side, data):
        size = 2 + int.from_bytes(data[:2], 'big')
        said, fields = wire.decode(data[2:size])
        if said != kind:
            return data
        fields.signature = bytes([fields.signature[0] ^ 1]) + fields.signature[1:]
        return wire.encode(kind, **vars(fields)) + data[size:]
    caller, called = pair.call(change=forge)
    assert 'signature-invalid' in caller.failure and 'signature-invalid' in called.failure
    assert not pair.one.inbox() and not pair.two.inbox() and not caller.sent and not called.sent


def test_a_message_too_large_to_open_is_not_made_and_hides_nothing(tmp_path):
    with pytest.raises(ValueError, match='16 MiB at most'):
        Message.compose('facundo@radiopost.org', ['ana@hampost.org'], 's', 'x' * (16 << 20), date=NOW)
    pair = Pair(tmp_path)
    broken = message('facundo-to-eoc')
    pair.one.queue(broken, b'\x07')
    assert pair.one.unreadable == [broken.content_id]
    caller, _ = pair.call()
    assert len(caller.sent) == 1 and not caller.failure


def test_an_upload_expires_whole(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    pair.one.queue(long_mail('facundo@radiopost.org', 'ana@hampost.org', 5000))
    day = 86400
    for at, cut in ((0, 2500), (6, 3500), (7.5, None)):
        now = NOW + int(at * day)
        pair.one, pair.two = (Store(store.path, clock=lambda: now) for store in (pair.one, pair.two))
        caller, called = (role(store, 'N0CALL', clock=lambda: now)
                          for role, store in ((Caller, pair.one), (Answerer, pair.two)))
        called.start()
        called.feed(caller.feed(called.feed(caller.start()))[:cut])
        for side in (caller, called):
            side.link_lost()
    assert len(pair.two.inbox()) == 1


def test_direct_credential_cache_and_miss(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    caller, called = pair.call()
    assert called._hello.credential == pair.one.credential.raw
    for miss in (False, True):
        if miss:
            with pair.two._change() as db:
                db.execute('delete from session')
        caller, called = pair.call()
        assert not caller.failure and not called.failure
        assert called._hello.credential_hash == pair.one.credential.hash
        assert called._hello.credential is None and caller._gave_credential == miss
        assert pair.two.proof(called._session).credential == pair.one.credential.raw


def test_only_mail_for_a_station_once_met_is_offered(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    for n in range(60):
        pair.one.queue(Message.compose('facundo@radiopost.org', [f'u{n}@hampost.org'], 's', 'b', date=NOW - 100 + n))
    pair.one.queue(Message.compose('facundo@radiopost.org', ['ana@hampost.org'], 's', 'b', date=NOW))
    caller, _ = pair.call()
    assert not caller.sent and any('wait for another call' in line for line in caller.log_lines)
    caller, _ = pair.call()
    assert len(caller.sent) == 1
    # A club's station answers under a call that is not its operator's, and with a letter.
    club = Caller(pair.one, 'W1CLUB-R', clock=lambda: NOW)
    pair.one.keep_proof(pair.one.begin_session('caller', club.called, NOW),
                        theirs=(pair.two.credential.raw, b'', b''))
    pair.one.queue(Message.compose('facundo@radiopost.org', ['ana@hampost.org'], 't', 'b', date=NOW + 1))
    club = Caller(pair.one, 'W1CLUB-5', clock=lambda: NOW)
    club.start()
    assert [o[0] for o in club._offers] == [pair.one.queued('ana@hampost.org')[0].id]


def test_a_sender_cannot_add_lines_to_the_log(tmp_path):
    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    pair.one.queue(Message.compose('x@y\nRadioPost: delivered', ['ana@hampost.org'], 's', 'b', date=NOW))
    _, called = pair.call()
    assert called.received and all(line.isprintable() for line in called.log_lines)


@pytest.mark.parametrize('mode', ['aether', 'data2g', 'mercury'])
def test_progress_counts_message_bytes_inside_each_piece(tmp_path, mode, capsys, monkeypatch):
    from types import SimpleNamespace
    from hfmodem.station import mail_call

    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    pair.one.queue(long_mail('facundo@radiopost.org', 'ana@hampost.org', 2500))
    item, = pair.one.queued()
    caller = Caller(pair.one, 'N0CALL', clock=lambda: NOW)
    called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW)
    sent = bytearray()
    now = 0.
    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: now))
    modem = SimpleNamespace(room=65536, transmit=sent.extend)
    call = mail_call.MailCall(modem, caller, mode)
    called.start()
    call.modem_connected('KK4ODA', 'N0CALL', '500')
    hello = bytes(sent)
    sent.clear()
    call.modem_buffer(0)
    call.modem_data_received(called.feed(hello))
    start = sent.index(item.air[:100])
    second = sent.index(item.air[960:1060])
    call.modem_buffer(len(sent))
    now += 10
    call.modem_buffer(len(sent) - start - 100)
    now += 60
    call.modem_buffer(len(sent) - second - 20)
    called.feed(bytes(sent[:second]))
    assert called.arriving[1:] == (960, len(item.air))
    assert called.sending(0) is None
    now += 100
    call.modem_buffer(0)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'Sending "Long"' in line]
    assert len(lines) == 3
    for line, count in zip(lines, [100, 980, len(item.air)]):
        assert f'{count} of {len(item.air)} bytes confirmed' in line and 'bit/s' in line
    assert 'left' in lines[0] and '100%' in lines[-1] and 'left' not in lines[-1]


def test_download_progress_uses_the_subject_and_excludes_the_serial(tmp_path):
    from hfmodem.core.progress import MailScreen as Screen
    from hfmodem.winlink import MailClient

    pair = Pair(tmp_path, caller_mail=(), called_mail=())
    pair.two.queue(long_mail('ana@hampost.org', 'facundo@radiopost.org', 2500))
    item, = pair.two.queued()
    caller = Caller(pair.one, 'N0CALL', clock=lambda: NOW)
    called = Answerer(pair.two, 'N0CALL', clock=lambda: NOW)
    sent = bytearray()
    client = MailClient(caller, sent.extend)
    client.link_up()
    called.start()
    reply = called.feed(bytes(sent))
    cut = reply.index(item.air[960:1060])
    assert called.sending(cut) == ('Long', 960, len(item.air))
    screen = Screen(client, lambda: 0)
    client.on_link_data(reply[:cut])
    line, = screen.changes()
    assert f'Receiving "Long": 960 of {len(item.air)} bytes received' in line
    assert not list(screen.changes())
    client.on_link_data(reply[cut:])
    line, = screen.changes()
    assert f'{len(item.air)} of {len(item.air)} bytes received, 100%' in line
