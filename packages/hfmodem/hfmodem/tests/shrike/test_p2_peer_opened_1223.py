# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A PACTOR-2 contact between two stations, seen from the one that was called.

The caller opens PACTOR-2, so every answer to the called station stands in the
arrangement opposite its own packet. Both ends run the whole session driver on
one sample clock. Either end can send a long text. The called station takes
the turn twice and closes.
"""
from contextlib import ExitStack
import re
import threading
from types import SimpleNamespace

import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.arq import State
from hfmodem.shrike.station_runtime import _apply_level
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, lost, station

FS = onair.FS
ASK = b'K7ABC here, what have you got?\r'
LIST = b''.join(b'%2d  Message number %d of the evening, held for pickup.\r' % (n, n)
                for n in range(1, 13))
THANKS = b'Got the list, thank you.\r'
BYE = b'73 from W9SSJ.\r'


def attended(bench, steps):
    """Run each step's action from the station's own thread once it is ready."""
    steps, read = list(steps), bench.read

    def reading(count):
        if steps and steps[0][0]():
            steps.pop(0)[1]()
        return read(count)

    bench.read = reading


def end(tmp_path, bench, mycall):
    tx, host = station(tmp_path, bench, mycall)
    host._store('MYLEVEL', '2')
    _apply_level(host, tx)
    tx.p1_ack_msb, tx.p4_probe = False, None
    tx.tr_switch_s = .055       # the two share a channel with no path: 63 ms to an answer
    host.heard = []
    host.deliver = lambda data, deliver=host.deliver: (host.heard.append(data), deliver(data))[1]
    return tx, host


def drive(tmp_path, tx, host, bench, **how):
    outdir = tmp_path / host.mycall
    outdir.mkdir()
    args = onair.build_parser().parse_args(['--transmit', '--mycall', host.mycall])
    args.p1_status_bits45 = tx.p1_status_bits45
    args.answer = 1 if 'called' in how else 0
    return onair._drive_session(
        args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, reply=None,
        dx=host.arq.dxcall or '', outdir=outdir, host_controlled=True,
        identity=SimpleNamespace(cw_call=host.mycall, digital_call=host.mycall,
                                 closing_required=lambda *a, **kw: False), **how)


def lose_answer(tx, bench, target):
    send, dropped = tx._tx, []
    word = 'P2 BREAK-IN' if target == 'turn' else 'P2 CS6'

    def drop(burst):
        dropped.append(len(bench.bursts) - 1)
        return lost(burst)

    def control(audio, what, *args, **kwargs):
        if not dropped and what.startswith(word) and tx.raster.cycle_long == (target != 'long'):
            bench.damage[len(bench.bursts) + 1] = drop
        return send(audio, what, *args, **kwargs)

    tx._tx = control
    return dropped


@pytest.mark.parametrize('ask, reply, lose', [
    pytest.param(ASK, LIST, None, id='called'),
    pytest.param(LIST, ASK, None, id='caller'),
    pytest.param(LIST, LIST, None, id='both'),
    pytest.param(ASK, LIST, 'long', id='lost-long'),
    # The last 109 bytes fit the first SL3 long field. The caller takes
    # the turn on its repeat, while the sender is still on the long cycle.
    pytest.param(ASK, LIST[:450], 'short', id='lost-short'),
    pytest.param(ASK, LIST[:450], 'turn', id='lost-turn'),
])
def test_the_called_station_takes_two_turns_and_the_long_cycle(tmp_path, capsys, ask, reply, lose):
    turn, owned, ended = threading.Condition(), threading.local(), {}
    near, far = Duplex(turn, seconds=240), Duplex(turn, seconds=240)
    near.far, far.far = far, near
    tx, host = end(tmp_path, near, 'W9SSJ')
    dx_tx, dx = end(tmp_path, far, 'K7ABC')
    host.grant_pactor2 = True

    dropped = lose_answer(dx_tx, far, lose) if lose else []

    def say(who, text, *actions):
        def send():
            who.arq.on_host_data(text)
            for action in actions:
                action()
        return send

    offer = () if lose == 'short' else (host.arq.on_host_over,)
    take = (dx.arq.on_host_breakin,) if lose == 'short' else ()
    attended(near, [(lambda: ask in b''.join(host.heard), say(host, reply, *offer)),
                    (lambda: THANKS in b''.join(host.heard),
                     say(host, BYE, host.arq.on_host_disconnect))])
    attended(far, [(lambda: dx.arq.state == State.CONNECTED, say(dx, ask, dx.arq.on_host_over)),
                   (lambda: reply in b''.join(dx.heard), say(dx, THANKS, *take, dx.arq.on_host_over))])

    def called():
        host.enable_owner()
        host.set_listen(True)
        return drive(tmp_path, tx, host, near, called=onair._await_call(near, 'W9SSJ', 8))

    def calling():
        dx.enable_owner()
        dx.set_listen(True)
        far._advance(FS)
        far.flush()
        dx.arq.on_host_connect('K7ABC', 'W9SSJ')
        return drive(tmp_path, dx_tx, dx, far, started=True)

    def run(side, bench):
        owned.bench = bench
        try:
            ended[side.__name__] = side()
        except BaseException as exc:
            ended[side.__name__] = exc
        finally:
            bench.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        threads = [threading.Thread(target=run, args=a) for a in ((called, near), (calling, far))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    for reason in ended.values():
        if isinstance(reason, BaseException):
            raise reason

    assert ended == {'called': 0, 'calling': 0}
    assert b''.join(host.heard) == b'1k7abc\r' + ask + THANKS
    assert b''.join(dx.heard) == reply + BYE
    keys = [what for what, refused, _ in tx.labels if not refused]
    turns = [n for n, what in enumerate(keys) if what.startswith('P2 BREAK-IN')]
    assert len(turns) == 2
    for n in turns:
        assert (near.bursts[n + 1] - near.bursts[n]) / FS == pytest.approx(1.25, abs=.005)
    theirs = [what for what, refused, _ in dx_tx.labels if not refused]
    assert sum(what.startswith('P2 BREAK-IN') for what in theirs) == (2 if lose == 'turn' else 1)
    if reply != ASK:
        first = next(i for i, what in enumerate(keys) if '-long' in what)
        assert (near.bursts[first] - near.bursts[first - 1]) / FS == pytest.approx(1.25, abs=.005)
    if ask == LIST:
        assert any('-long' in what for what in theirs)
    if lose == 'turn':
        n, = dropped
        assert all(theirs[k].startswith('P2 BREAK-IN') for k in (n, n + 1))
        assert (far.bursts[n + 1] - far.bursts[n]) / FS == pytest.approx(3.75, abs=.005)
    elif lose:
        n, = dropped
        assert theirs[n].startswith('P2 CS6')
        if lose == 'long':
            assert theirs[n + 1].startswith('P2 CS6')
        else:
            assert theirs[n + 1].startswith('P2 BREAK-IN')
            assert '-long' in theirs[n + 2]
            n += 1
        assert (far.bursts[n + 1] - far.bursts[n]) / FS == pytest.approx(1.25, abs=.005)
    assert not re.search(r'SLOT \d+ IS GONE', capsys.readouterr().out)
    for who in (host, dx):
        assert not [line for line in who.log_lines if 'falls back to PACTOR-1' in line]
    for sender in (tx, dx_tx):
        assert not [what for what, refused, _ in sender.labels if refused]
