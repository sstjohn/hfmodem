# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ordinary PACTOR-4 openings over two sample-clock channels."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, pactor1, spec
from hfmodem.shrike.arq import State
from hfmodem.tests.shrike.onair_support import _Bench
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import (
    Duplex, FS, GREETING, REPLY, declared, station,
)
from hfmodem.tests.shrike.test_p4_self_pair_1215 import InteropP4Pair

CYCLE = round(1.25 * FS)
FADES = (1, 5, 20, 29)


@pytest.fixture(autouse=True)
def no_capture(monkeypatch):
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(onair, '_resolve_p4_queries', lambda probe: None)


def caller_setup(tx, host, args, host_limit=None):
    host.arq.cfg.host_error_limit = host_limit
    if args.link_retries:
        host.arq.cfg.max_retries = args.link_retries
    onair.resolve_p4_call(args)
    onair.arm_p4_call(args, tx, host, args.mycall)
    tx.p1_status_bits45 = 2
    host.arq.p4_admitted = True
    tx.sessrx = onair._SessionRx(host)


def live_pair(tmp_path, n=0, quiet=False, loss=None):
    turn, owned = threading.Condition(), threading.local()
    ends = [Duplex(turn, seconds=75) for _ in range(2)]
    ends[0].far, ends[1].far = ends[1], ends[0]
    greeting = GREETING if loss else b'Calling station, go ahead.\r'
    reply = b'Hello from the caller.\r'
    received = [bytearray(), bytearray()]

    grants = []
    dropped = []

    def run(i):
        owned.bench = ends[i]
        try:
            return drive(i, ends[i])
        finally:
            ends[i].finish()

    def drive(i, bench):
        call = ('N0CALL', 'N1CALL')[i]
        out = tmp_path / call
        out.mkdir()
        tx, host = station(out, bench, call)
        args = onair.build_parser().parse_args(['--mycall', call, '--transmit', '--p4-link',
                                                '--p4-data', 'long'])
        args.p4_link_timeout = 19
        args.p4_hosted = True
        called = None
        if i:
            called = onair._await_call(bench, call, 3)
            assert called
            host.enable_owner(defer_connect=True)
            host.set_listen(True)
        else:
            caller_setup(tx, host, args)
        key = tx._tx

        def transmit(audio, label, *args, **kwargs):
            def drop():
                if i and host.p4_entry_due():
                    grants.append(bench.bursts[-1])
                    return len(grants) <= n
                if not i and quiet and grants and label.startswith('P1 pkt'):
                    return True
                if not dropped and loss and loss[0] == i and label.startswith(loss[1]):
                    dropped.append(label)
                    return True
                return False

            bench.drop = drop
            return key(audio, label, *args, **kwargs)

        tx._tx = transmit
        deliver = host.deliver

        def collect(data):
            if host.protocol == spec.Protocol.PACTOR4:
                received[i].extend(data)
            deliver(data)

        host.deliver = collect
        read = bench.read
        queued = False

        def attend(count):
            nonlocal queued
            if not queued and (host.p4_entry_due() if i else tx.p4_probe.requested):
                host.arq.on_host_data(greeting if i else reply)
                queued = True
            if i and reply in received[i]:
                host.arq.on_host_disconnect()
                bench.read = read
            return read(count)

        bench.read = attend
        onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None,
            dx='' if i else 'N1CALL', reply=None, outdir=out, called=called,
            host_controlled=bool(i),
            identity=SimpleNamespace(cw_call=call, closing_required=lambda *a, **kw: False))
        return tx

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        with ThreadPoolExecutor(2) as pool:
            caller, callee = pool.map(run, (0, 1))
    assert received == [greeting, reply]
    assert caller.p4_machine and callee.p4_machine
    if loss:
        assert dropped
        if loss[1] == 'P4 PROBE':
            assert 'v=7 ' in dropped[0]
    return caller, grants


@pytest.mark.parametrize('loss', [(0, 'P4 PROBE'), (1, 'P4 LINK body'), (0, 'P4 LINK word X27')])
def test_live_opening(tmp_path, loss):
    live_pair(tmp_path, loss=loss)


@pytest.mark.parametrize('quiet', [False, True])
@pytest.mark.parametrize('n', FADES)
def test_live_fade(tmp_path, n, quiet):
    caller, grants = live_pair(tmp_path, n, quiet)
    opening = ('P1 pkt', 'P4 PROBE', 'P4 LINK short 7', 'P4 LINK short 38')
    times = [at for w, refused, at in caller.labels if not refused and w.startswith(opening)]
    assert len(grants) >= n + 1 and len(times) >= n + 3
    for keys in times, grants:
        assert all(b - a == CYCLE for a, b in zip(keys, keys[1:])), keys


class FadePair(InteropP4Pair):
    def __init__(self, side, losses, quiet):
        super().__init__()
        self.block = 4800
        self.side, self.losses, self.quiet = side, losses, quiet
        self.dropped = []

    def record(self, i, ack):
        super().record(i, ack)
        if not ack.transmissions:
            return
        # Each station's first burst is the connect or its answer.
        n = len(self.transmissions[i]) - 2
        if i == self.side and n in self.losses:
            self.dropped.append(n)
        elif not (self.quiet and i == 0 and 1 <= n <= len(self.losses)):
            return
        tx = self.transmissions[i][-1]
        self.transmissions[i][-1] = replace(tx, pcm=np.zeros_like(tx.pcm))


@pytest.mark.parametrize('side,losses,quiet', [
    (i, [n], False) for i in (0, 1) for n in range(1 - i, 8)
] + [(1, list(range(n)), False) for n in FADES[1:]] + [(1, list(range(29)), True)])
def test_staged_opening(side, losses, quiet):
    pair = FadePair(side, losses, quiet)
    pair.command(0, 'connect', 'N1CALL')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    for i, text in enumerate((REPLY, GREETING)):
        pair.command(i, 'data', text)
    pair.until(lambda: all(s.flow().confirmed_original == len(pair.sources[i])
                           for i, s in enumerate(pair.stations)), seconds=35 + len(losses) * 1.25)
    assert pair.received == [GREETING, REPLY]
    assert pair.dropped == losses
    if losses[0] == 0:
        for i, bursts in enumerate(pair.transmissions):
            # Include the first short on the caller's next grid point.
            stop = len(losses) + (3 if i == 0 else 2)
            keys = [tx.start_sample for tx in bursts[1:stop]]
            assert all(b - a == CYCLE for a, b in zip(keys, keys[1:]))


def test_p1_grant_budget_restarts_on_a_checked_repeat():
    from hfmodem.tests.shrike.test_answer_grant import _answering, _announce_cycle, _tick

    host, keys = _answering('4')
    host.p4_callee, keys.repeat_p1_shift = True, lambda: None
    for _ in range(2):
        _announce_cycle(host, keys, 0x21)
        assert keys.p1[-1] == pactor1.CS_ACK_A
        assert [_tick(host, keys) for _ in range(30)] == [pactor1.CS_ACK_A] * 30
        assert host.p4_entry_due()
    _tick(host, keys)
    assert not host.p4_entry_due()
    _announce_cycle(host, keys, 0x21)
    assert keys.p1[-1] == pactor1.CS_59A


@pytest.mark.parametrize('unread', [5, 20, 29])
@pytest.mark.parametrize('jump', [False, True], ids=['alternating', 'broken'])
def test_only_a_shift_jump_accepts_p4_after_silence(tmp_path, unread, jump):
    from hfmodem.tests.shrike.test_p1_setup_phase import answer, send, setup

    s = setup(tmp_path, p1_only=False, p4=True)
    s.host.p1_stall_shorts = True
    s.tx.p1_status_bits45 = 2
    answer(s, 14, pactor1.CS_ACK_A, opposite=False)
    for slot in range(15, 15 + unread + 1):
        send(s, slot)
    assert s.host.waiting_for_p4
    before = len(s.emitted)
    answer(s, 15 + unread, pactor1.CS_ACK_A, opposite=jump)
    assert s.host.p1_jump_accepted is jump
    assert bool(s.tx.p4_probe.requested) is jump
    if not jump:
        assert s.host.protocol == spec.Protocol.PACTOR1
        assert s.emitted[before][1].startswith('P1 pkt#1 ')


@pytest.mark.parametrize('options,host_limit,copies,qrts', [
    ([], None, 70, 5), (['--link-retries', '8'], None, 70, 5), ([], 30, 70, 1),
])
def test_live_caller_unanswered(tmp_path, options, host_limit, copies, qrts):
    bench = _Bench(seconds=110)
    tx, host = station(tmp_path, bench, 'N0CALL')
    args = onair.build_parser().parse_args(['--mycall', 'N0CALL', '--transmit', '--p4-link', *options])
    caller_setup(tx, host, args, host_limit)

    def answer(bench, end):
        if len(bench.emissions) <= 3:
            at = end + round(.080 * FS)
            word = onair._trim_silence(pactor1.control_signal(
                pactor1.CS_ACK_A, invert=len(bench.emissions) % 2 == 0))
            bench.audio[at:at + len(word)] = word

    bench.peer = answer
    with ExitStack() as stack:
        declared(stack, bench)
        onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None,
            dx='N1CALL', reply=None, outdir=tmp_path,
            identity=SimpleNamespace(cw_call='N0CALL', closing_required=lambda *a, **kw: False))
    keyed = [(w, at) for w, refused, at in tx.labels if not refused and not w.startswith('connect')]
    assert [w for w, _ in keyed[:copies]] == ['P1 pkt#1 200Bd 8B'] * copies
    assert len(keyed) == copies + qrts and all('QRT' in w for w, _ in keyed[copies:])
    assert all(b - a == CYCLE for (_, a), (_, b) in zip(keyed, keyed[1:copies]))
    assert host.arq.state == State.LISTENING
