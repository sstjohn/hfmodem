# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A final-listen accept owes DATA on the next slot, even with costly RX.

Sequence pins from the VE3KPG transcripts (rendered continuing replies, not
claimed RF replay): 4891e3f1, 12-18 02:06, connects in cycle 24 then loses
slot 25 by 23.8 ms; 3a7656d3, 12-07 04:31, connects in cycle 23 then loses
slot 24 by 38.4 ms. Both first holds read about 2.43 s after that loss.
The arithmetic codec charges rolling work where it runs, without wall time.
"""
import os

import numpy as np
import pytest

from hfmodem.shrike import onair, p4probe, pactor1
from hfmodem.tests.shrike.test_armdefaults import _parsed
from hfmodem.tests.shrike.test_identify import Clock
from hfmodem.tests.shrike.onair_support import _Rig

FS = onair.FS


def _session(tmp_path, monkeypatch, *, last_call, delay, excess_ms, tail=True,
             force_rolling=False, p4_link=False):
    clock, rig = Clock(), _Rig()
    clock.audio = np.zeros(90 * FS, np.float32)
    clock.limit = clock.audio.size
    txs, windows, fed, held, controls, flushed = [], [], [], [], [], []
    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: clock)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(p4probe, 'code_revision', lambda *a: {'sha': 'test', 'dirty': False})
    emit, listen = onair.RadioTx._tx, onair._listen_until_answer
    feed, bridge = onair._SessionRx.feed, onair._SessionRx.bridge
    control, flush = onair._SessionRx.control_signal_in, onair._SessionRx.flush
    calls = 0
    held_window = None

    def transmit(tx, audio, what, *a, **kw):
        nonlocal calls
        before = tx.n
        emit(tx, audio, what, *a, **kw)
        if tx.n == before:
            return
        txs.append((what, tx.slot, tx.tx_audio_start, tx.boundary, tx.tx_key_up))
        if len([t for t in txs if t[0].startswith('P1 pkt#')]) == 2:
            tx.host.arq.on_host_abort()
        if what.startswith('connect->'):
            calls += 1
            if calls == (last_call if tail else 1):
                for k in range(7):
                    cs = onair._trim_silence(pactor1.control_signal(
                        pactor1.CS_SPEED, invert=bool(k & 1))).astype(np.float32)
                    at = tx.tx_end + round((.095 + (k + delay) * 1.25) * FS)
                    clock.audio[at:at + cs.size] = cs

    def window(live, want, host, rx, feed_n, *a, **kw):
        nonlocal held_window
        if rx.tag == 'HOLD RX':
            held_window = len(windows)
            if held_window == 0 and force_rolling:
                feed_n = onair.FEED_MAX_SLOTS * 60000
            windows.append((want, feed_n))
        return listen(live, want, host, rx, feed_n, *a, **kw)

    def rolling(rx, chunk):
        if rx.tag == 'HOLD RX':
            fed.append((held_window, chunk.size))
            # Charge a rolling scan only when a long first hold engages it.
            # The last slice then overruns the codec's admission by the
            # transcript's measured excess; short ordinary gaps stay free.
            if (held_window == 0 and windows[0][0] > FS // 2
                    and clock.pos >= rx.host.peer.boundary - round(.1 * FS)):
                until = rx.host.peer.boundary - clock.key_notice + round(excess_ms * FS / 1000)
                clock.spend(max(0, until - clock.now))
        return feed(rx, chunk)

    def retained(rx, chunk):
        if rx.tag == 'HOLD RX':
            held.append((held_window, chunk.size))
        return bridge(rx, chunk)

    def anchored(rx, audio, origin, raster):
        if rx.tag == 'HOLD RX':
            controls.append((held_window, audio.size))
        return control(rx, audio, origin, raster)

    def postkey(rx):
        if rx.tag == 'HOLD RX':
            flushed.append((held_window, rx.host.peer.n))
        return flush(rx)

    monkeypatch.setattr(onair.RadioTx, '_tx', transmit)
    monkeypatch.setattr(onair, '_listen_until_answer', window)
    monkeypatch.setattr(onair._SessionRx, 'feed', rolling)
    monkeypatch.setattr(onair._SessionRx, 'bridge', retained)
    monkeypatch.setattr(onair._SessionRx, 'control_signal_in', anchored)
    monkeypatch.setattr(onair._SessionRx, 'flush', postkey)
    args = _parsed('--transmit', '--serial', os.devnull, '--dial', '7100000',
                   '--outdir', str(tmp_path / 'capture'),
                   *(('--p4-link', '--after-connect', 'p1-robust') if p4_link
                     else ('--pactor1-only',)),
                   '--hold', '2', '--max-cycles', str(last_call - 1),
                   '--retries', '40', '--cwid-optional')
    onair.run(args)
    return txs, windows, fed, held, controls, flushed


@pytest.mark.parametrize('last_call,slot,excess_ms', [
    pytest.param(22, 25, 23.8, id='4891e3f1-0206'),
    pytest.param(21, 24, 38.4, id='3a7656d3-0431'),
])
@pytest.mark.parametrize('p4_link', [False, True], ids=['p1-only', 'class-b-opening'])
def test_final_tail_connect_keys_first_owed_slot(
        tmp_path, monkeypatch, capsys, last_call, slot, excess_ms, p4_link):
    txs, windows, fed, held, controls, flushed = _session(
        tmp_path, monkeypatch, last_call=last_call, delay=1, excess_ms=excess_ms,
        p4_link=p4_link)
    packets = [t for t in txs if t[0].startswith('P1 pkt#')]
    assert packets and packets[0][1] == slot
    assert packets[0][2] == packets[0][3], 'audio must land on the owed boundary'
    assert packets[0][4] == packets[0][3] - round(.040 * FS), 'PTT needs its full lead'
    assert windows[0][0] > FS // 2, 'exercise the full receive-only first hold'
    assert not [n for h, n in fed if h == 0]
    assert sum(n for h, n in held if h == 0) >= windows[0][0]
    assert any(h == 0 and n > FS // 2 for h, n in controls)
    assert flushed[0][0] == 0 and flushed[0][1] > last_call
    # Once packet 1 has keyed, the normal short hold gets its rolling reads.
    assert windows[1][1] == onair.FEED_MAX_SLOTS * 60000
    assert any(h == 1 for h, _ in fed)
    trace = capsys.readouterr().out
    assert f'cycle {slot - 1}: state CONNECTED' in trace
    assert 'FINAL CALL LISTEN' in trace
    assert f'hold 1 slot {slot},' in trace
    assert f'SLOT {slot} IS GONE' not in trace


def test_the_first_packet_does_not_wait_for_a_p4_word_scan(tmp_path, monkeypatch, capsys):
    """VE3KPG 12-23 22:45 (9b34e869): connected in cycle 24, slot 25 lost by 34.1 ms."""
    scanned = []
    read, word = onair._SessionRx._p4_read, onair._p4_hold_word_read

    def packets(tx):
        return tx.p1_packets if tx.host.arq.state in onair.LINKED else None

    def overrun(live, tx, reader):
        scanned.append((reader, packets(tx)))
        if packets(tx) == 0:
            until = tx.boundary - live.key_notice + round(.0341 * FS)
            live.spend(max(0, until - live.now))

    def scan(rx, *a, **kw):
        overrun(rx.host.peer.live, rx.host.peer, 'scan')
        return read(rx, *a, **kw)

    def hold(tx, host, live, *a):
        retained = getattr(tx, 'p4_hold_audio', None)
        got = word(tx, host, live, *a)
        if getattr(tx, 'p4_hold_audio', None) is not retained:
            overrun(live, tx, 'word')
        return got

    monkeypatch.setattr(onair._SessionRx, '_p4_read', scan)
    monkeypatch.setattr(onair, '_p4_hold_word_read', hold)
    txs, *_ = _session(tmp_path, monkeypatch, last_call=22, delay=1, excess_ms=34.1,
                       p4_link=True)
    first = next(t for t in txs if t[0].startswith('P1 pkt#'))
    assert first[1] == 25
    assert 'SLOT 25 IS GONE' not in capsys.readouterr().out
    assert not [reader for reader, n in scanned if n == 0]
    assert any(n for _, n in scanned if n), 'the P4 reads resume once packet 1 has keyed'


@pytest.mark.parametrize('last_call,slot,excess_ms', [(22, 25, 23.8), (21, 24, 38.4)])
def test_full_window_rolling_work_reproduces_the_recorded_slot_loss(
        tmp_path, monkeypatch, capsys, last_call, slot, excess_ms):
    txs, _, fed, _, _, _ = _session(
        tmp_path, monkeypatch, last_call=last_call, delay=1,
        excess_ms=excess_ms, force_rolling=True)
    first = next(t for t in txs if t[0].startswith('P1 pkt#'))
    assert first[1] == slot + 1
    assert any(h == 0 for h, _ in fed)
    assert f'SLOT {slot} IS GONE' in capsys.readouterr().out


def test_ordinary_connection_keeps_first_hold_rolling_reads(tmp_path, monkeypatch):
    txs, windows, fed, _, controls, _ = _session(
        tmp_path, monkeypatch, last_call=3, delay=0, excess_ms=38.4, tail=False)
    assert any(t[0].startswith('P1 pkt#1') for t in txs)
    assert windows[0][0] < FS // 2
    assert windows[0][1] == onair.FEED_MAX_SLOTS * 60000
    assert any(h == 0 for h, _ in fed)
    assert any(h == 0 for h, _ in controls)
