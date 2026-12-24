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

from hfmodem.shrike import onair, p1rx, p4oracle, pactor2, ptc, rxfront
from hfmodem.shrike.arq import State
from hfmodem.shrike.p4host import P4Outbox
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.shrike.p4receiver import Kind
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
    for name, value in (('MYLEVEL', '3'), ('MAXERROR', '70')):
        host._store(name, value)
    host.robust_callee = host.robust_p4_callee = True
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
    assert 'PACTOR-4 opening read after 1 entry 7 -> link in PACTOR-4' in capsys.readouterr().out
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
            if len(self.bursts) in self.damage:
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


def paired(tmp_path, stack, *, lost=(None, None), leaving=False):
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
        steps = iter([] if leaving else [
                      (lambda: host.arq.state == State.CONNECTED,
                       lambda: host.arq.on_host_data(GREETING)),
                      (lambda: REPLY in b''.join(ours), host.arq.on_host_disconnect)])
        ready, act = next(steps, (lambda: False, None))
        read = near.read

        def attended(count):
            nonlocal ready, act
            if ready():
                act()
                ready, act = next(steps, (lambda: False, None))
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
        dx.arq.on_host_data(REPLY)
        args = onair.build_parser().parse_args(['--mycall', 'KJ5XF', '--p4-link', '--p4-data', 'long'])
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
], ids=['first-body-fades', 'first-body-noisy', 'its-answer-half-read', 'its-answer-three-quarters-read',
        'callee-word-15ms-late', 'caller-long-15ms-late', 'caller-4-and-5-lost', 'both-5-lost'])
def test_damaged_bursts_still_carry_the_text_once(tmp_path, damaged):
    carried(tmp_path, damaged)


def test_text_queued_ahead_of_a_disconnect_under_entry_7_is_delivered(tmp_path):
    with ExitStack() as stack:
        ended, _, theirs, host, _, _ = paired(tmp_path, stack, leaving=True)
    assert ended == {'callee': 0, 'caller': 'peer closed'}
    assert theirs == GREETING and host.arq.state == State.LISTENING


def test_an_unread_opening_draws_entry_7_then_entry_6(tmp_path):
    got = nc3z(tmp_path, GREETING, until=3.95)
    grants = [what.split(' phase')[0] for what, _ in got.keys if what.startswith('P2 entry')]
    assert grants[:ptc.GRANT_BUDGET] == ['P2 entry 7'] * ptc.GRANT_BUDGET
    assert grants[ptc.GRANT_BUDGET] == 'P2 entry 6'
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


def test_the_station_decides_what_a_counter_2_callsign_is_granted(tmp_path):
    tx, host = station(tmp_path, _Bench(seconds=30), 'NC3Z')
    host.take_robust_callsign(2, 0x12, b'kj5xf\r')
    assert host.robust_p4_entry_due() and host.robust_entry_due()
    host.robust_p4_callee = False
    host.take_robust_callsign(2, 0x12, b'kj5xf\r')
    assert not host.robust_p4_entry_due() and host.robust_entry_due()
    host._store('MYLEVEL', '2')
    host.take_robust_callsign(2, 0x12, b'kj5xf\r')
    assert not host.robust_entry_due()


def test_kj5xf_v9_reads_though_it_ranks_one_symbol_early():
    """Its key-up repeats a whole symbol ahead of the header (15:51:54Z), which
    ties with the packet's last symbol in the placement ranking."""
    tape = onair._load(str(FIXTURE))
    got = p4oracle.robust_at(tape, FS, 5.5031, 4.2)
    assert (got['p4_value'], got['p4_hdr']) == (9, 'A')
