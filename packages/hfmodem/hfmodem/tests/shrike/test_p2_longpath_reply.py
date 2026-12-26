# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-2 reply windows and two live stations on a shared sample clock."""
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.identification import CallIdentity
from hfmodem.shrike import onair, p1rx, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.tests.shrike.onair_support import _Bench
from hfmodem.tests.shrike.test_p2_cs_read_1122 import _answer_at, _iss, _read
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import LIST, end
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, lost

FS = onair.FS
CALLS = 'W9SSJ', 'N0CALL'
SHORT = b'Please send the next message on file.\r'
REPLIES = b'W9SSJ here and ready for the report now.\r', b'N0CALL here and ready for your reply now.\r'


@pytest.mark.parametrize('cycle, nominal, early', [(60000, 42816, 576), (180000, 162816, 1536)])
def test_ordinary_searches_in_samples(cycle, nominal, early, monkeypatch):
    phase = 1234
    keyed = onair._P2KeyedReply(1, phase, phase + cycle - 20000, cycle, False)
    assert keyed.nominal == phase + nominal
    assert keyed.cold_reach == (early, 2400)
    assert keyed.late_reach == (early, 3360)
    rx = _iss()
    assert rx._p2_read_end(keyed) == phase + nominal + 13260
    searches = []

    def miss(audio, origin, at, *, reach, p2_entry_tail, **kwargs):
        searches.append((at - phase, reach, p2_entry_tail))

    monkeypatch.setattr(rx, 'control_signal', miss)
    rx._p2_answer_excess = (cycle, 960)
    rx._read_p2_reply(np.zeros(cycle), phase, SimpleNamespace(), keyed)
    assert searches == [(nominal + 960, (480, 480), False),
                        (nominal, (early, 2400), False),
                        (nominal, (early, 3360), True)]


@pytest.mark.parametrize('ticks', [1, 3])
def test_longpath_continuation_stops_in_time_to_key(ticks):
    rx, live = _iss(), _Bench(seconds=5)
    cycle = ticks * round(spec.CYCLE_SHORT_LONGPATH_S * FS)
    emitted = round((.818 if ticks == 1 else 3.298) * FS)
    keyed = onair._P2KeyedReply(1, 0, emitted, cycle, False)
    grid = SimpleNamespace(_p2_keyed_reply=keyed, keyed_slot=1, sending=True,
                           rx_due_in=lambda *a: None)
    key = cycle - onair.P2_PHASE_DELAY_N
    tx = SimpleNamespace(settle=.100, key_instant=lambda *a: key)
    live.pos = live.now = key - round(.150 * FS)
    onair._read_held_window(live, grid, tx, rx, 1 + ticks, live.audio[emitted:live.pos], emitted)
    assert live.pos == key - onair._prekey_lead(live, round(tx.settle * FS))


@pytest.mark.parametrize('answer_ms', [3372, 3692, 3908])
def test_longpath_long_answer_by_packet_or_grid(answer_ms):
    phase, cycle = FS // 2, round(spec.CYCLE_LONG_LONGPATH_S * FS)
    rx = _iss()
    rx.host.peer.invert, rx.host.peer.tr_switch_s = False, .055
    keyed = onair._P2KeyedReply(1, phase, phase + round(3.298 * FS), cycle, False)
    audio = _answer_at(phase + round(answer_ms * FS / 1000), phase + cycle, 0, False)
    assert _read(rx, audio, phase, cycle_n=cycle, end=rx._p2_read_end(keyed)) == 0


def contact(tmp_path, monkeypatch, *, longpath, path_ms, texts, drop=(None, None)):
    """Each station queues its text once. The caller closes after both deliveries."""
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    owned, turn = threading.local(), threading.Condition()
    delay = round(path_ms * FS / 1000)

    def delayed(audio):
        return np.pad(audio, (delay, 0))

    class Channel(Duplex):
        def transmit(self, audio, **kwargs):
            self.damage.setdefault(len(self.bursts) + 1, delayed)
            return super().transmit(audio, **kwargs)

    benches = [Channel(turn, {n: lost}, seconds=150) for n in drop]
    benches[0].far, benches[1].far = benches[::-1]
    sides = []
    for i, call in enumerate(CALLS):
        (tmp_path / call).mkdir()
        tx, host = end(tmp_path / call, benches[i], call)
        host.enable_owner(defer_connect=True)
        host.settings['CWID'] = '0'
        host.grant_pactor2 = i == 1
        sides.append(SimpleNamespace(tx=tx, host=host, bench=benches[i], heard=host.heard))

    def drive(i):
        side = sides[i]
        tx, host, bench = side.tx, side.host, side.bench
        owned.bench = bench
        started = closed = False
        read = bench.read

        def reading(count):
            nonlocal started, closed
            arq = host.arq
            if arq.state == State.CONNECTED:
                if not started:
                    started = arq.on_host_data(texts[i]) is not False
                arrived = [texts[1 - n] in b''.join(s.heard) for n, s in enumerate(sides)]
                if arrived[1 - i] and not arrived[i] and arq.role == ISS and not arq._over_pending:
                    arq.on_host_over()
                if i == 0 and not closed and all(arrived):
                    closed = True
                    arq.on_host_disconnect()
            return read(count)

        try:
            host.set_listen(bool(i))
            if i:
                start, call = onair._await_call(bench, CALLS[1], 30)
                bench._advance(start + p1rx.CALL_B_N)
                bench.pos = bench.now
                how = dict(dx='', called=(start, call))
            else:
                endpoint = SimpleNamespace(host=host, closed=False, pending_bytes=0)
                host._owner.request('connect', CALLS[0], ('!' if longpath else '') + CALLS[1])
                how = dict(dx=CALLS[1], start_admitted=lambda: host._owner.start_connect(endpoint))
            args = onair.build_parser().parse_args(['--transmit', '--mycall', host.mycall])
            args.answer, args.p1_status_bits45 = i, tx.p1_status_bits45
            if not i and longpath:
                args.cycle = spec.CYCLE_SHORT_LONGPATH_S
            bench.read = reading
            return onair._drive_session(
                args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, reply=None,
                outdir=tx.outdir, host_controlled=True,
                identity=CallIdentity(host.mycall, host.mycall, 'station configuration'), **how)
        finally:
            bench.finish()

    with ExitStack() as stack:
        declared(stack, SimpleNamespace(
            sample_now=lambda: owned.bench.now if hasattr(owned, 'bench') else 0))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(drive, range(2)))
    assert results == [0, 0]
    return sides


@pytest.mark.parametrize('sender, text, path_ms, drop', [
    *[(sender, text, delay, (None, None))
      for sender in (0, 1) for text in (SHORT, LIST) for delay in (0, 60)],
    (0, LIST, 0, (8, None)),
    (1, SHORT, 60, (16, None)),
], ids=['caller-short-0', 'caller-short-60', 'caller-long-0', 'caller-long-60',
        'called-short-0', 'called-short-60', 'called-long-0', 'called-long-60',
        'lost-first-long-packet', 'lost-speed-up'])
def test_longpath_contact(tmp_path, monkeypatch, sender, text, path_ms, drop):
    texts = list(REPLIES)
    texts[sender] = text
    sides = contact(tmp_path, monkeypatch, longpath=True, path_ms=path_ms, texts=texts, drop=drop)
    assert sides[0].host.arq.last_connect == (CALLS[1], 'longpath')
    assert b''.join(sides[0].heard) == texts[1]
    assert b''.join(sides[1].heard) == b'1w9ssj\r' + texts[0]
    for side, n in zip(sides, drop):
        assert side.host.arq.state == State.LISTENING
        words = [what for what, refused, _ in side.tx.labels if not refused]
        assert any(w.startswith('P2 ') for w in words)
        assert any('-long' in w for w in words) == (side is sides[sender] and text == LIST)
        if n:
            assert words[n - 1].startswith('P2 SL1-long' if n == 8 else 'P2 CS4')
