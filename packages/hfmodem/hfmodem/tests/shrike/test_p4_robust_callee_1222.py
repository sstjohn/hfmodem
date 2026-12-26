# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The called side of a robust PACTOR-4 call: entry 7, then the P4 opening.

NC3Z answered KJ5XF's robust call this way (14120 kHz, 2026-12-11 15:51:49Z),
as a third station heard it: entry 7 to a callsign packet at counter 2, T27 to
the first robust short, and its first text in a Y27 body on the second. We
stand in NC3Z's place with its own bursts taken off the tape."""
from __future__ import annotations

from contextlib import ExitStack
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, p2rx, p4oracle, pactor2, ptc, robust, rxfront, spec
from hfmodem.shrike.arq import IRS, State
from hfmodem.shrike.p4breakintx import changeover_packet
from hfmodem.shrike.p4host import P4Outbox
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.shrike.p4receiver import Kind
from hfmodem.shrike.p4shorttx import short_packet
from hfmodem.shrike.p4turn import ANSWER_S, State as TurnState
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.onair_support import _Bench, _Rig
from hfmodem.tests.shrike.test_p4_ack_toggle_1110 import short
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4turn import machine

FS = onair.FS
FIXTURE = Path(__file__).parent / 'fixtures' / 'nc3z-1211-robust-p4.wav'
NEAR_N = round(.003 * FS)
STOCK_KEYS = ((1.42, 1.72), (2.65, 2.97), (3.90, 4.22), (5.155, 5.415),
              (6.405, 7.225), (7.655, 8.475), (8.905, 9.725), (10.155, 10.98))
"""NC3Z's bursts, seconds into the fixture."""


def station(tmp_path, bench, mycall):
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, drive=.3, settle=.04, tr_switch_s=.07)
    tx.live = bench
    tx.labels, key = [], tx._tx

    def labelled(audio, what, *args, **kwargs):
        key(audio, what, *args, **kwargs)
        tx.labels.append((what, bool(tx.refused), tx.tx_audio_start))

    tx._tx = labelled
    host = PtcHost(tx, mycall=mycall)
    for name, value in (('MYLEVEL', '4'), ('MAXERROR', '70')):
        host._store(name, value)
    host.robust_callee = host.p4_callee = True
    tx.sessrx = onair._SessionRx(host)
    host.arq.on_host_listen(True)
    return tx, host


def answered(tx, host, bench, mycall):
    """The call, our FSK answer, CS1 and grant; `(start, grid, slot)` after them."""
    start, call = onair._await_call(bench, mycall, 3)
    bench.now = bench.pos = start + p1rx.CALL_B_N       # the search reads in long hops
    tx.live = live = onair._Retuned(bench, call.offset_hz)
    raster = onair._called_grid(start, call, tx.settle, offset_n=0)
    raster.sessrx = tx.sessrx
    tx.aim(raster, 0)
    host.on_rx_event(rxfront.Event(0., 'connect', call.report(), connect=call))
    return live, start, raster, onair._answer_robust_call(live, raster, tx, host, start, 1)


def nc3z(tmp_path, queued=b'', *, until=None):
    """Our callee in NC3Z's place, its own bursts off the tape; `until` silences the caller."""
    bench = _Bench(seconds=60)
    tape = onair._load(str(FIXTURE))
    for first, last in STOCK_KEYS:
        tape[round(first * FS):round(last * FS)] = 0
    if until is not None:
        tape = tape[:round(until * FS)]
    bench.audio[:len(tape)] = tape
    tx, host = station(tmp_path, bench, 'NC3Z')
    live, start, raster, slot = answered(tx, host, bench, 'NC3Z')
    if queued:
        host.arq.on_host_data(queued)
    args = onair.build_parser().parse_args(['--mycall', 'NC3Z'])
    args.p4_link_timeout = 6.2
    slot, why = onair._run_p4_callee(args, live, raster, tx, host, start, slot)
    return SimpleNamespace(start=start, slot=slot, why=why, tx=tx, host=host,
                           keys=[(what, (at - start) / FS) for what, _, at in tx.labels],
                           refused=[what for what, refused, _ in tx.labels if refused])


def test_nc3z_opening_is_answered_where_nc3z_answered_it(tmp_path, monkeypatch, capsys):
    committed = []
    commit = P4Outbox.commit

    def counted(outbox):
        before = outbox.arq._buffer_raw
        commit(outbox)
        committed.append(before - outbox.arq._buffer_raw)

    monkeypatch.setattr(P4Outbox, 'commit', counted)
    got = nc3z(tmp_path, GREETING)
    assert not got.refused
    assert 'PACTOR-4 opening read after 1 P2 entry 7 -> link in PACTOR-4' in capsys.readouterr().out
    words = [what for what, _ in got.keys]
    assert words[2].startswith('P2 entry 7')
    p4 = got.keys[3:]
    # NC3Z's T27, Y27-headed body and first normal packet, on the capture clock.
    stock = [at - .5 for at in (5.1615, 6.4115, 7.660)]
    assert [round(at / 1.25) for _, at in p4] == [round(at / 1.25) for at in
                                                  (stock + [stock[-1] + 1.25, stock[-1] + 2.5])[:len(p4)]]
    for (_, ours), theirs in zip(p4, stock):
        assert abs(ours - theirs) <= .022
    body, first = p4[1][1], p4[2][1]
    assert abs(first - body - 1.25) <= .002
    assert committed[0] == 31       # on the caller's X27


def lost(burst):
    return np.zeros_like(burst)


def fades(burst):
    return np.concatenate([burst[:len(burst) // 2], np.zeros(len(burst) - len(burst) // 2)])


def noisy_tail(burst, clean=.5):
    keep = round(clean * len(burst))
    noise = np.random.default_rng(1).normal(0, .1, len(burst) - keep)
    return np.concatenate([burst[:keep], noise])


def late(burst):
    return np.concatenate([np.zeros(round(.015 * FS)), burst])


class Duplex(_Bench):
    """One end of a channel two station threads share on one sample clock.

    A station reads only as far as the other can no longer key into: its clock
    plus the output latency, or the instant it has audio armed for."""

    def __init__(self, turn, dropped=None, **kwargs):
        super().__init__(**kwargs)
        self.turn, self.far, self.done = turn, None, False
        # Exact zeros read as a chirp at coherence 0; no receiver delivers them.
        self.audio += np.random.default_rng(1222).normal(0, .003, len(self.audio)).astype(np.float32)
        # The bursts the channel damages, by number; a bare number drops one.
        self.damage = dropped if isinstance(dropped, dict) else {dropped: lost}
        self.drop = None
        self.bursts = []

    @property
    def horizon(self):
        if self.done:
            return self.limit
        return min(self.now + self.LAT, *(at for at in [self.armed_at] if at is not None),
                   self.limit)

    def _advance(self, to):
        with self.turn:
            while self.now < to:
                if not self.turn.wait_for(lambda: self.far.horizon > self.now, 60):
                    raise RuntimeError(f'the other station stopped at {self.far.now / FS:.3f} s')
                super()._advance(min(to, self.far.horizon))
                self.turn.notify_all()

    def transmit(self, audio, **kwargs):
        keyed = self._armed[1] if self._armed is not None else audio
        first, last = None, None
        with self.turn:
            advance, self._advance = self._advance, lambda to: None
            try:
                armed = self._armed
                first, last = super().transmit(audio, **kwargs)
            finally:
                self._advance = advance
            sent = keyed if armed is not None and self.missed else audio
            self.bursts.append(first)
            if self.drop is not None and self.drop():
                sent = lost(sent)
            elif len(self.bursts) in self.damage:
                sent = self.damage[len(self.bursts)](np.asarray(sent, np.float32))
            self.far.audio[first:first + len(sent)] += np.asarray(sent, np.float32)[:len(self.far.audio) - first]
            self.turn.notify_all()
        self._advance(last)
        return first, last

    def finish(self):
        with self.turn:
            self.done = True
            self.turn.notify_all()


GREETING = b'73 de W9SSJ, the operator is away. Leave a line and it will be read.\r'
REPLY = b'Hello from the calling side, over PACTOR-4 from the first packet.\r'


def paired(tmp_path, stack, *, lost=(None, None), leaving=False, caller_closes=False, drop=None,
           reply=REPLY, steps=None):
    # Decode budgets run on each station's own sample clock: a thread waiting
    # for the other station spends none of them.
    owned = threading.local()
    declared(stack, SimpleNamespace(
        sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
    turn = threading.Condition()
    near, far = (Duplex(turn, n, seconds=200) for n in lost)
    near.far, far.far = far, near
    call = onair._load(str(FIXTURE))[:round(4.2 * FS)]
    for first, last in STOCK_KEYS[:3]:
        call[round(first * FS):round(last * FS)] = 0
    near.audio[:len(call)] = call
    tx, host = station(tmp_path, near, 'NC3Z')
    ours, theirs, ended = [], [], {}
    host.deliver = lambda data, deliver=host.deliver: (ours.append(data), deliver(data))[1]
    caller, dx = station(tmp_path, far, 'KJ5XF')
    if drop is not None:
        near.drop = lambda: drop(1, tx.p4_sends)
        far.drop = lambda: drop(0, caller.p4_sends)
    dx._store('MYLEVEL', '4')
    dx.deliver = lambda data, deliver=dx.deliver: (theirs.append(data), deliver(data))[1]

    def called():
        start, call = onair._await_call(near, 'NC3Z', 3)
        near.now = near.pos = start + p1rx.CALL_B_N
        host.enable_owner(defer_connect=True)
        host.set_listen(True)
        key = tx._tx

        def disconnecting(audio, what, *args, **kwargs):
            key(audio, what, *args, **kwargs)
            if leaving and what.startswith('P2 entry 7'):
                host.arq.on_host_data(GREETING)
                host.arq.on_host_disconnect()

        tx._tx = disconnecting
        todo = iter([] if leaving else steps(host, ours, theirs) if steps else [
                      (lambda: host.arq.state == State.CONNECTED,
                       lambda: host.arq.on_host_data(GREETING)),
                      (lambda: not caller_closes and REPLY in b''.join(ours), host.arq.on_host_disconnect)])
        ready, act = next(todo, (lambda: False, None))
        read = near.read

        def attended(count):
            nonlocal ready, act
            if ready():
                act()
                ready, act = next(todo, (lambda: False, None))
            return read(count)

        near.read = attended
        args = onair.build_parser().parse_args(['--transmit', '--mycall', 'NC3Z'])
        ended['callee'] = onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=near, rig=None, dx='', reply=None,
            outdir=tmp_path, called=(start, call), host_controlled=True,
            identity=SimpleNamespace(cw_call='NC3Z', closing_required=lambda *a, **kw: False))

    def calling():
        far._advance(round(4.0 * FS))
        far.flush()
        dx.arq.dxcall, dx.arq.role = 'NC3Z', 'ISS'
        dx.arq.state = State.CONNECTED
        dx.protocol = Protocol.PACTOR4
        dx.arq.on_host_data(reply)
        args = onair.build_parser().parse_args(['--mycall', 'KJ5XF', '--p4-link', '--p4-data', 'long'])
        if caller_closes:
            args.p4_hosted = True
            read = far.read

            def attended(count):
                if dx.arq.tx_acked_bytes >= len(REPLY) and GREETING in b''.join(theirs):
                    dx.arq.on_host_disconnect()
                    far.read = read
                return read(count)

            far.read = attended
        caller.p4_link_options, caller.p4_link_host, caller.p4_link_mail = args, dx, None
        caller.p4_probe = EntryProbe(values=(6, 9, 8), trigger_word='P2 entry 7')
        caller.p4_probe.request(far.now, b'', 0)
        raster = onair._MasterGrid(round(.5 * FS), 60000, 0, packet_n=36000,
                                   cs_n=5760, d_max_n=round(.1 * FS))
        caller.aim(raster, 3)
        ended['caller'] = onair._run_p4_probe(caller, far, raster, in_slot=True)

    def run(side, bench):
        owned.bench = bench
        try:
            side()
        except BaseException as exc:
            ended[side.__name__] = exc
        finally:
            bench.finish()

    threads = [threading.Thread(target=run, args=a) for a in ((called, near), (calling, far))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return ended, b''.join(ours), b''.join(theirs), host, tx, (near.bursts, far.bursts)


def carried(tmp_path, lost=(None, None)):
    with ExitStack() as stack:
        ended, ours, theirs, host, tx, keyed = paired(tmp_path, stack, lost=lost)
    for reason in ended.values():
        if isinstance(reason, BaseException):
            raise reason
    assert ended == {'callee': 0, 'caller': 'peer closed'}
    assert ours.count(REPLY) == 1 and ours.endswith(REPLY)
    assert theirs == GREETING
    assert host.arq.state == State.LISTENING
    assert not [what for what, refused, _ in tx.labels if refused]
    return keyed


def test_a_robust_call_carries_text_both_ways_and_closes(tmp_path):
    carried(tmp_path)


def off_grid(own, peer):
    """Keys of `own` off every raster: whole cycles from its last key, an answer
    to a packet of the peer's, or a packet behind the peer's word."""
    off = []
    for last, at in zip(own, own[1:]):
        cycles = [(at - last) / FS]
        cycles += [(at - heard) / FS - turn for heard in peer if last < heard < at
                   for turn in (ANSWER_S, .325)]
        if not any(abs(c - 1.25 * round(c / 1.25)) < .012 for c in cycles):
            off.append(round(at / FS, 3))
    return off


@pytest.mark.parametrize('lost', [(n, None) for n in range(1, 13)] + [(None, n) for n in range(1, 13)],
                         ids=[f'{side}-{n}' for side in ('callee', 'caller') for n in range(1, 13)])
def test_any_one_burst_lost_still_carries_the_text(tmp_path, lost):
    ours, theirs = carried(tmp_path, lost)
    # Entry 7 leaves the FSK answer's slots for the caller's packet comb.
    assert not off_grid(ours[1:], theirs) and not off_grid(theirs, ours)


@pytest.mark.parametrize('damaged', [
    ({4: fades}, None), ({4: noisy_tail}, None),
    (None, {3: noisy_tail}), (None, {3: lambda burst: noisy_tail(burst, .75)}),
    ({10: late}, None), (None, {8: late}),
    (None, {4: lost, 5: lost}), ({5: lost}, {5: lost}),
    ({n: lost for n in range(4, 10)}, None),
], ids=['first-body-fades', 'first-body-noisy', 'its-answer-half-read', 'its-answer-three-quarters-read',
        'callee-word-15ms-late', 'caller-long-15ms-late', 'caller-4-and-5-lost', 'both-5-lost',
        'first-body-lost-six-times'])
def test_damaged_bursts_still_carry_the_text_once(tmp_path, damaged):
    carried(tmp_path, damaged)


def test_text_queued_ahead_of_a_disconnect_under_entry_7_is_delivered(tmp_path):
    with ExitStack() as stack:
        ended, _, theirs, host, _, _ = paired(tmp_path, stack, leaving=True)
    assert ended == {'callee': 0, 'caller': 'peer closed'}
    assert theirs == GREETING and host.arq.state == State.LISTENING


def test_a_message_withdrawn_before_the_offer_never_goes_out(tmp_path):
    message = np.random.default_rng(3).integers(33, 127, 4000, np.uint8).tobytes()
    error = b'FS Y\r' + b'*** Error check failed on receiving B2 message. ' * 20

    def steps(host, ours, theirs):
        return [(lambda: b'FS Y' in b''.join(ours), lambda: host.arq.on_host_data(message)),
                (lambda: b'*** Error' in b''.join(ours), lambda: host._command('WITHDRAW')),
                (lambda: b''.join(ours).endswith(error), host.arq.on_host_disconnect)]

    with ExitStack() as stack:
        ended, ours, theirs, host, tx, _ = paired(tmp_path, stack, reply=error, steps=steps)
    assert ended == {'callee': 0, 'caller': 'peer closed'}
    assert ours.count(b'FS Y') == 1 and ours.endswith(error) and not theirs
    assert host.arq.state == State.LISTENING


def test_a_withdrawn_message_is_not_asked_for_the_turn_again(tmp_path):
    """The caller counters our request with an error instead of granting the turn."""
    bench = _Bench(seconds=12)
    tx, host = station(tmp_path, bench, 'NC3Z')
    host.arq.role = IRS
    host.arq._enter_connected()
    tx.p4_link_host, tx.p4_link_mail = host, None
    tx.p4_probe = EntryProbe(values=(), trigger_word='P2 entry 7')
    tx.p4_link_options = onair._p4_callee_options(onair.build_parser().parse_args([]))
    tx.p4_link_options.p4_link_timeout = 8
    tx.sessrx.p4.expect_peer_packets(FS)
    message = b'message to withdraw ' * 5
    error, tail = b'*** Error check failed', b' on receiving B2 message.\r'
    for at, packet in [(1., changeover_packet(b'FS Y\r', 0)),
                       (2.25, short_packet(b'', 0x41)),
                       (4.1, changeover_packet(error, 0)),
                       (5.95, changeover_packet(tail, 1))]:
        start = round(at * FS)
        bench.audio[start:start + len(packet)] = packet

    received, loans = [], []
    service = host.service_cipher

    def deliver(data):
        received.append(data)
        if data == b'FS Y\r':
            host.arq.on_host_data(message)
        elif data == error:
            # The host reads the error at the next slot boundary.
            host.service_cipher = withdraw
        elif data == tail:
            loans.append((host.arq._p4_lent, tx.p4_machine.outbox.inflight, bytes(host.arq._outbuf)))

    def withdraw():
        host.service_cipher = service
        turn = tx.p4_machine
        assert turn.state == TurnState.IRS_BREAKIN and turn.last.purpose == 'counter-body'
        assert host.arq._p4_lent == turn.outbox.inflight == message[:31]
        host._command('WITHDRAW')
        assert host.arq.withdrawing

    host.deliver = deliver
    grid = onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=5760, d_max_n=4800)
    with ExitStack() as stack:
        declared(stack, bench)
        onair._run_p4_link(tx, bench, grid, role='irs')
    assert received == [b'FS Y\r', error, tail]
    assert loans == [(b'', b'', b'')]
    assert [e['word'] for e in tx.p4_probe.emissions[3:]] == ['X27']


def test_an_unread_opening_draws_entry_7_then_entry_6(tmp_path):
    got = nc3z(tmp_path, GREETING, until=3.95)
    grants = [what.split(' phase')[0] for what, _ in got.keys if what.startswith('P2 entry')]
    assert grants[:ptc.P4_GRANT_BUDGET] == ['P2 entry 7'] * ptc.P4_GRANT_BUDGET
    assert grants[ptc.P4_GRANT_BUDGET] == 'P2 entry 6'
    slots = [round(at / 1.25) for _, at in got.keys]
    assert slots == list(range(1, len(slots) + 1)) and not got.refused
    assert got.why is None and got.host.arq.state == State.CONNECTED


def test_a_disconnect_under_entry_7_says_goodbye_once_the_answer_slot_is_read(tmp_path):
    class Goodbye(Exception):
        pass

    bench = _Bench(seconds=60)
    tape = onair._load(str(FIXTURE))[:round(3.95 * FS)]
    for first, last in STOCK_KEYS[:3]:
        tape[round(first * FS):round(last * FS)] = 0
    bench.audio[:len(tape)] = tape
    start, call = onair._await_call(bench, 'NC3Z', 3)
    bench.now = bench.pos = start + p1rx.CALL_B_N
    tx, host = station(tmp_path, bench, 'NC3Z')
    host.enable_owner(defer_connect=True)
    host.set_listen(True)
    key, keys = tx._tx, []

    def disconnecting(audio, what, *args, **kwargs):
        key(audio, what, *args, **kwargs)
        keys.append((tx.slot, what.split(' phase')[0]))
        if [what for _, what in keys].count('P2 entry 7') == 3:
            if what.startswith('P2 entry 7'):
                host.arq.on_host_disconnect()
            else:
                raise Goodbye

    tx._tx = disconnecting
    args = onair.build_parser().parse_args(['--transmit', '--mycall', 'NC3Z'])
    with pytest.raises(Goodbye):
        onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, dx='', reply=None,
            outdir=tmp_path, called=(start, call), host_controlled=True,
            identity=SimpleNamespace(cw_call='NC3Z', closing_required=lambda *a, **kw: False))
    (granted, _), (parting, word) = keys[-2:]
    assert parting == granted + 2 and word.startswith('P2 BREAK-IN')
    assert not tx.refused


def opened(*values, queued=b'text'):
    """The callee's key for each of the caller's opening shorts, one a cycle."""
    turn, arq = machine(role='irs', breakin='stock', answer_offset=.925,
                        long_answer_offset=3.425, managed_application=True)
    turn.seed_callee_opening()
    if queued:
        arq.on_host_data(queued)
    keys = []
    for n, value in enumerate(values, 1):
        turn.observe(short(n * 60000, value), now=n * 60000 + round(.8 * FS))
        keys.append(turn._next)
        turn.keyed()
    return turn, keys


def test_the_changed_value_draws_our_first_body():
    turn, (word, body) = opened(6, 9)
    assert word.word == 'T27'
    assert body.kind == Kind.BODY and turn.state in (TurnState.ISS_DATA, TurnState.IRS_BREAKIN)


def test_a_repeated_value_draws_the_next_register_word_and_no_body():
    turn, keys = opened(6, 6, 9)
    assert [key.word for key in keys[:2]] == ['T27', 'X27']
    assert keys[2].kind == Kind.BODY


def test_with_nothing_to_say_the_callee_stays_the_receiver():
    turn, keys = opened(6, 9, queued=b'')
    assert [key.kind for key in keys] == [Kind.WORD] * 2
    assert turn.state is TurnState.IRS_ANSWER


def test_v38_draws_our_first_body_though_v7_went_unread():
    turn, (body,) = opened(38)
    assert body.kind == Kind.BODY and body.payload and turn.state is TurnState.ISS_DATA


def test_a_caller_waiting_on_v38_is_given_the_turn_when_we_have_nothing_to_say():
    turn, (word, grant) = opened(38, 38, queued=b'')
    assert word.word == 'T27'
    assert grant.kind == Kind.BODY and grant.status == 0x40 and not grant.payload


@pytest.mark.wall_clock
def test_the_link_waveforms_are_built_before_the_first_short_is_read():
    """They are built between our entry 7 and the 0.81 s into the next slot
    where the caller's first short is read; half of that is left to a slower host."""
    gap = 1.25 + .81 - (.922 + pactor2.control_signal(5).size / FS)
    costs = []
    for _ in range(3):
        began = time.perf_counter()
        onair._p4_link_waveforms(EntryProbe(values=(), trigger_word='P2 entry 7'))
        costs.append(time.perf_counter() - began)
    assert max(costs) < gap / 2, (costs, gap)


@pytest.mark.parametrize('counter', range(4))
def test_the_station_decides_what_a_two_idle_callsign_is_granted(tmp_path, counter):
    tx, host = station(tmp_path, _Bench(seconds=30), 'NC3Z')
    field = bytes.fromhex('0f8f87071565a88e05671e1e0f8f')
    host.take_robust_callsign(2, 0x10 | counter, field)
    assert host.p4_entry_due() and host.robust_entry_due()
    host._store('MYLEVEL', '3')
    host.take_robust_callsign(2, 0x10 | counter, field)
    assert not host.p4_entry_due() and host.robust_entry_due()
    host._store('MYLEVEL', '4')
    host._cipher_ceiling = 3
    host.take_robust_callsign(2, 0x10 | counter, field)
    assert host._grant_word == ptc.ROBUST_GRANT
    host._cipher_ceiling = 4
    host.p4_callee = False
    host.take_robust_callsign(2, 0x10 | counter, field)
    assert not host.p4_entry_due() and host.robust_entry_due()
    host._store('MYLEVEL', '2')
    host.take_robust_callsign(2, 0x10 | counter, field)
    assert not host.robust_entry_due()


def test_kj5xf_v9_reads_though_it_ranks_one_symbol_early():
    """Its key-up repeats a whole symbol ahead of the header (15:51:54Z), which
    ties with the packet's last symbol in the placement ranking."""
    tape = onair._load(str(FIXTURE))
    got = p4oracle.robust_at(tape, FS, 5.5031, 4.2)
    assert (got['p4_value'], got['p4_hdr']) == (9, 'A')


def test_our_callsign_packet_asks_for_pactor_4_as_kj5xfs_did():
    tape = onair._load(str(FIXTURE))[round(2.8 * FS):round(4.1 * FS)]
    marker = max(p2rx.find_markers(tape, FS, .9), key=lambda m: m[4])
    _, path, field, *_ = p2rx.decode_expected_burst(tape, FS, include_arrangement=True,
                                                    phase_reach=(0, len(tape)))
    ours = robust.Bridge('KJ5XF', 0, counter=2)
    assert (ours.path, ours.marker) == (path, marker[2])
    assert robust.leading_idles(ours.payload, ours.status) == robust.leading_idles(field, 0x12) == 2
    assert ours.status & spec.STATUS_SEQ == field[path.crc_bytes - 3] & spec.STATUS_SEQ == 2


@pytest.mark.parametrize('counter, grants', [(1, False), (2, True)])
def test_entry_7_grants_only_the_call_that_asked_for_pactor_4(counter, grants):
    bridge = robust.Bridge('KJ5XF', round(.944 * FS), counter=counter)
    word = pactor2.control_signal(7)
    got = []
    for slot in (1, 2):
        audio = np.zeros(round(1.21 * FS), np.float32)
        at = round(.90 * FS)
        audio[at:at + len(word)] = word[:len(audio) - at]
        got.append(bridge.read(audio, slot * 60000, slot * 60000, slot)[0])
    assert got == [False, grants]
