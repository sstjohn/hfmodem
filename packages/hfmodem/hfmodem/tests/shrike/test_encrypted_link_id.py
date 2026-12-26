# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An encrypted link ends with one readable CW ID.

Both ends are the live driver, on one simulated sample clock."""
import threading
import time
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import cwid
from hfmodem.core.identification import CallIdentity
from hfmodem.shrike import cipher as CIPHER, onair, p1rx, station_runtime
from hfmodem.shrike.arq import ISS, State
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, station
from hfmodem.tests.shrike.test_pactor_cipher import Provider

FS = onair.FS
CALLS = 'W9SSJ', 'N0CALL'
TEXT = bytes(range(33, 123))


class Paced(Duplex):
    """Simulated time waits for the provider's thread."""
    host = None

    def _advance(self, to):
        cipher = self.host.arq.cipher if self.host is not None else None
        while cipher is not None and cipher.working:
            time.sleep(.001)
        super()._advance(to)


def contact(tmp_path, monkeypatch, *, level, seconds, provider, sender=None, texts=None,
            lost=(None, None), cwid='0', stop=False):
    """A call, text from `sender` (0 the caller) for `seconds`, and a close. With
    `texts`, each station sends its own once, from the start, and the caller closes
    when both have arrived. `lost` numbers the burst of each station that is dropped.
    Returns each station's transmitter, host, channel, received text, log and the
    records of its packets that a chat gets, with their times."""
    monkeypatch.setattr(CIPHER, 'provider', lambda: provider)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    owned, turn = threading.local(), threading.Condition()
    benches = [Paced(turn, n, seconds=seconds + 120) for n in lost]
    benches[0].far, benches[1].far = benches[::-1]
    sides, ended = [], {}
    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        for i, call in enumerate(CALLS):
            (tmp_path / call).mkdir()
            tx, host = station(tmp_path / call, benches[i], call)
            host.use_cipher('all')
            host.enable_owner(defer_connect=True)
            host.settings.update(MYLEVEL=str(level), CWID=cwid)
            benches[i].host = host
            side = SimpleNamespace(tx=tx, host=host, bench=benches[i], heard=[], protocols=set(), records=[],
                                   log=[])
            tx.tx_listener = host.arq.rx_listener = (
                lambda record, side=side: side.records.append((side.bench.now, record)))
            host.log = lambda line, log=host.log, side=side: (side.log.append(line), log(line))[1]

            def deliver(data, take=host.deliver, side=side):
                side.heard.append(data)
                take(data)
                side.host.channel(side.host.ptchn).rx.clear()       # the attached host has read it
            host.deliver = deliver
            sides.append(side)

        def attend(side, i):
            read = side.bench.read
            state = SimpleNamespace(started=False, closed=False)

            def reading(count):
                arq = side.host.arq
                if texts is not None and arq.state == State.CONNECTED:
                    if not state.started:
                        state.started = arq.on_host_data(texts[i]) is not False
                    arrived = [texts[1 - n] in b''.join(s.heard) for n, s in enumerate(sides)]
                    if arrived == [i == 1, i == 0] and arq.role == ISS and not arq._over_pending:
                        arq.on_host_over()
                    if i == 0 and not state.closed and (all(arrived) or side.bench.now > seconds * FS):
                        state.closed = True
                        arq.on_host_disconnect()
                elif arq.state == State.CONNECTED and side.host._link_up:
                    side.protocols.add(side.host.protocol)
                    settled = side.host._cipher_clear or arq.cipher is not None and arq.cipher.settled
                    if i == sender and settled and len(arq._outbuf) < 100 * level and not state.closed:
                        arq.on_host_data(TEXT * 2 * level)
                        if arq.role != ISS and not state.started:
                            arq.on_host_breakin()
                        state.started = True
                    if i == sender and side.bench.now > seconds * FS and not state.closed:
                        state.closed = True
                        if stop:
                            side.tx._local_stop_requested = True
                        else:
                            arq.on_host_disconnect()
                return read(count)
            side.bench.read = reading

        def drive(side, **kwargs):
            tx, host = side.tx, side.host
            station_runtime._apply_level(host, tx)
            args = onair.build_parser().parse_args(['--transmit', '--mycall', host.mycall])
            args.answer = int('called' in kwargs)
            args.p1_status_bits45 = tx.p1_status_bits45
            args.p4_data, args.p4_hold_cycles, args.cwid_optional = 'long', 16, False
            if 'called' not in kwargs and args.p1_status_bits45 == 2:
                args.p4_link = args.p4_hosted = True
                onair.resolve_p4_call(args)
                onair.arm_p4_call(args, tx, host, host.mycall)
            attend(side, sides.index(side))
            return onair._drive_session(
                args, tx=tx, host=host, sessrx=tx.sessrx, live=side.bench, rig=None, reply=None,
                outdir=tx.outdir, host_controlled=True,
                identity=CallIdentity(host.mycall, host.mycall, 'station configuration'), **kwargs)

        def answering():
            side = sides[1]
            side.host.set_listen(True)
            start, call = onair._await_call(side.bench, CALLS[1], 30)
            side.bench._advance(start + p1rx.CALL_B_N)
            side.bench.pos = side.bench.now
            return drive(side, dx='', called=(start, call))

        def calling():
            host = sides[0].host
            host.set_listen(False)
            endpoint = SimpleNamespace(host=host, closed=False, pending_bytes=0)
            host._owner.request('connect', *CALLS)
            return drive(sides[0], dx=CALLS[1],
                         start_admitted=lambda: host._owner.start_connect(endpoint))

        def run(job, bench):
            owned.bench = bench
            try:
                ended[job.__name__] = job()
            except BaseException as exc:
                ended[job.__name__] = exc
            finally:
                bench.finish()
        threads = [threading.Thread(target=run, args=a) for a in ((calling, benches[0]), (answering, benches[1]))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    for outcome in ended.values():
        if isinstance(outcome, BaseException):
            raise outcome
    return sides


def read_cw(audio):
    """The callsign keyed in `audio`: tone on for one or three units a mark."""
    step = FS // 200
    level = np.sqrt(np.mean(audio[:len(audio) // step * step].reshape(-1, step) ** 2, axis=1))
    on = np.concatenate([[0], level > level.max() / 2, [0]]).astype(int)
    edges = np.flatnonzero(np.diff(on))
    marks, spaces = edges[1::2] - edges[::2], edges[2::2] - edges[1:-1:2]
    unit = marks.min()
    letters = ['']
    for mark, space in zip(marks, [*spaces, 0]):
        letters[-1] += '-' if mark > 2 * unit else '.'
        if space > 2 * unit:
            letters.append('')
    names = {code: letter for letter, code in cwid.MORSE.items()}
    return ''.join(names.get(letter, '?') for letter in letters)


def check(sides, level, sender, seconds):
    received = b''.join(sides[1 - sender].heard).split(b'\r')[-1]       # past the caller's line
    assert len(received) > 1000 and received in TEXT * (len(received) // len(TEXT) + 2)
    for side in sides:
        assert max(side.protocols, key=lambda p: p.value).value == f'PACTOR-{level}'
        keyed = [(what, at) for what, refused, at in side.tx.labels if not refused]
        ids = [at for what, at in keyed if what == f'ID {side.host.mycall}']
        assert ids == [keyed[-1][1]]
        assert keyed[-1][0] == f'ID {side.host.mycall}'
        assert side.tx.encrypted_contact
        length = round(cwid.duration(side.host.mycall, side.tx._host_cw_lpm / 5) * FS)
        for at in ids:
            assert read_cw(side.bench.far.audio[at:at + length]) == side.host.mycall
        assert ids[0] >= seconds * FS


@pytest.mark.slow
@pytest.mark.parametrize('level, sender, setting', [
    (1, 0, '4 2'), (1, 1, '0'), (3, 0, '4 2'), (3, 1, '0'), (4, 0, '4 2'), (4, 1, '0'), (4, 1, '4 2')])
def test_both_stations_identify_once_after_a_long_encrypted_link(tmp_path, monkeypatch, level, sender, setting):
    check(contact(tmp_path, monkeypatch, level=level, sender=sender, seconds=660,
                  provider=Provider(), cwid=setting), level, sender, 660)


def test_local_stop_and_the_peer_losing_the_link_each_close_with_one_id(tmp_path, monkeypatch):
    caller, peer = contact(tmp_path, monkeypatch, level=1, sender=0, seconds=35,
                           provider=Provider(), stop=True)
    assert caller.tx._local_stop_requested and not caller.host.arq.said_goodbye
    assert b''.join(peer.heard).startswith(b'1w9ssj\r')
    for end in (caller, peer):
        keyed = [(label, at) for label, refused, at in end.tx.labels if not refused]
        ids = [(label, at) for label, at in keyed if label.startswith('ID ')]
        assert end.tx.encrypted_contact and ids == [keyed[-1]]
        assert ids[0][0] == f'ID {end.host.mycall}' and ids[0][1] >= 35 * FS


def test_goodbye_precedes_peer_id(tmp_path, monkeypatch):
    receive = onair.PtcHost.on_rx_event
    received = []

    def heard(host, ev, **reading):
        if (host.mycall == CALLS[1] and ev.kind == 'packet' and ev.packet is not None
                and ev.packet[3] and ev.packet[1] & onair.spec.STATUS_QRT):
            received.append(ev.t * FS)
        return receive(host, ev, **reading)

    monkeypatch.setattr(onair.PtcHost, 'on_rx_event', heard)
    sender, peer = contact(tmp_path, monkeypatch, level=3, sender=0, seconds=43, provider=Provider())
    ids = [at for what, refused, at in peer.tx.labels if not refused and what.startswith('ID ')]
    assert len(ids) == 1 and peer.heard
    assert sender.host.arq.said_goodbye
    assert received and received[0] < ids[0]
    assert sender.host.arq.goodbye_acked


@pytest.mark.parametrize('sender', [0, 1])
def test_a_setup_that_ends_on_pactor_4_encrypts_the_text(tmp_path, monkeypatch, sender):
    provider = Provider(exchange=True)
    sides = contact(tmp_path, monkeypatch, level=4, sender=sender, seconds=30, provider=provider)
    assert all(any('is encrypted (shift)' in line for line in side.log) for side in sides)
    received = b''.join(sides[1 - sender].heard).split(b'\r')[-1]
    assert len(received) > 90 and received in TEXT * (len(received) // len(TEXT) + 2)
    assert not any(TEXT[:16] in field for field in provider.plain)


@pytest.mark.parametrize('level, padding, lost', [
    (3, 'x' * 40, (None, 11)), (4, '', (10, None)), (4, '', (11, None))])
def test_a_burst_lost_in_the_setup_shows_no_encrypted_byte(tmp_path, monkeypatch, level, padding, lost):
    """The station that answers the setup sends its block again, in the clear, to one
    that has read it."""
    provider = Provider(exchange=True, padding=padding)
    texts = b'from the caller: ' + TEXT[32:64], b'from the called: ' + TEXT[31:0:-1]
    sides = contact(tmp_path, monkeypatch, level=level, seconds=110, provider=provider, texts=texts, lost=lost)
    assert [b''.join(side.heard) for side in sides] == [texts[1], b'1w9ssj\r' + texts[0]]
    assert all(any('is encrypted (shift)' in line for line in side.log) for side in sides)
    assert not any(b'from the' in field for field in provider.plain)


def test_a_peer_that_keeps_the_turn_is_not_interrupted(tmp_path, monkeypatch):
    sides = contact(tmp_path, monkeypatch, level=4, sender=0, seconds=90, provider=Provider())
    check(sides, 4, 0, 90)
    assert not b''.join(sides[0].heard)


@pytest.mark.parametrize('owned', [True, False])
@pytest.mark.parametrize('may_encrypt', [True, False])
def test_contact_owners_leave_the_packet_driver_free_of_id_timers(owned, may_encrypt):
    host = SimpleNamespace(may_encrypt=may_encrypt, encrypted=True, settings={},
                           arq=SimpleNamespace(transfer_unconfirmed=None))
    if owned:
        host._owner = SimpleNamespace(driver=nullcontext)
    tx = SimpleNamespace(live=SimpleNamespace(samples=0), rig=None, settle=0)

    @onair._contact_driver
    def driver(args, *, host, tx, identity):
        assert not hasattr(host, '_cw_schedule') and not hasattr(tx, '_host_cw_schedule')
        return 0
    assert driver(SimpleNamespace(), host=host, tx=tx,
                  identity=CallIdentity('W9SSJ', 'W9SSJ', 'station configuration')) == 0
    assert not hasattr(host, '_cw_schedule') and not hasattr(tx, '_host_cw_schedule')
