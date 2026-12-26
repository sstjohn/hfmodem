# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An unanswered PACTOR-2 break-in keys every slot.

NC3Z on 7120 kHz, 2026-12-19 22:51Z: every other copy of `P2 BREAK-IN SL2`
missed its DAC deadline by 4.9 to 16.9 ms. A slot behind a keyed copy closed
its window at +6.3 to +10.8 ms; one behind a missed copy, with no reply owed
and so nothing to search, at -8 ms. The two cold reply searches were the 14 ms
between them, spent behind a window that ran on past the last sample they read.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, p2rx, pactor2, ptc
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.onair_support import _Bench, _Rig
from hfmodem.tests.shrike.test_p2_cs_read_1122 import (CYCLE, _delayed, _frame_phase, _iss, _read,
                                                       recorded_pcm)
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import FIXTURE, STOCK_KEYS

FS = onair.FS
SEARCH_N = round(.007 * FS)   # one flown search
RENDER_N = round(.0045 * FS)  # "the 4.5 ms this cycle still owes the tick and the render"
COPIES = 8


class Done(Exception):
    pass


def _breakins(tmp_path, monkeypatch):
    """Slots of our break-in's copies, with nothing coming back.

    KJ5XF's robust call and callsign packet, the packet repeated until our
    grants are spent and the queued text breaks in; then silence."""
    monkeypatch.setattr(ptc, "GRANT_BUDGET", 1)
    monkeypatch.setattr(ptc, "P4_GRANT_BUDGET", 1)
    mycall = "NC3Z"
    bench = _Bench(seconds=60)
    tape = onair._load(str(FIXTURE))[:round(4.2 * FS)]
    for first, last in STOCK_KEYS[:3]:
        tape[round(first * FS):round(last * FS)] = 0
    bench.audio[:len(tape)] = tape
    start, call = onair._await_call(bench, mycall, 3)
    path = pactor2.PATHS[1]
    for slot in range(3, 20):
        burst = pactor2.data_burst(pactor2.packet_field(b"kj5xf", 0x12, path), path,
                                   swapped=bool(slot % 2), k=pactor2.marker_index(path.level))
        at = start + slot * 60000
        bench.audio[at:at + len(burst)] += .1 * burst
    bench.now = bench.pos = start + p1rx.CALL_B_N
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, drive=.3, settle=.04,
                       tr_switch_s=.07)
    tx.live, tx.p4_probe = bench, None
    host = PtcHost(tx, mycall=mycall)
    for name, value in (("MYLEVEL", "4"), ("MAXERROR", "70")):
        host._store(name, value)
    host.enable_owner(defer_connect=True)
    host.set_listen(True)
    tx.sessrx = onair._SessionRx(host)
    monkeypatch.setattr(onair, "_save_capture_async", lambda *a, **kw: None)
    search = p2rx.control_signal_at

    def charged(*args, **kwargs):
        bench.spend(SEARCH_N)
        return search(*args, **kwargs)

    monkeypatch.setattr(p2rx, "control_signal_at", charged)
    render = pactor2.changeover_burst

    def rendered(*args, **kwargs):
        bench.spend(RENDER_N)
        return render(*args, **kwargs)

    monkeypatch.setattr(pactor2, "changeover_burst", rendered)
    key, copies = tx._tx, []

    def recorded(audio, what, *args, **kwargs):
        key(audio, what, *args, **kwargs)
        if what.startswith("P2 entry 7"):
            host.arq.on_host_data(b"away")
            host.arq.on_host_breakin()
        if what.startswith("P2 BREAK-IN"):
            bench.audio[bench.now:] = 0
            copies.append((tx.slot, bool(tx.refused)))
            if len(copies) == COPIES:
                raise Done

    monkeypatch.setattr(tx, "_tx", recorded)
    args = onair.build_parser().parse_args(["--transmit", "--mycall", mycall])
    with pytest.raises(Done):
        onair._drive_session(
            args, tx=tx, host=host, sessrx=tx.sessrx, live=bench, rig=None, dx="", reply=None,
            outdir=tmp_path, called=(start, call), host_controlled=True,
            identity=SimpleNamespace(cw_call=mycall, closing_required=lambda *a, **kw: False))
    return copies


def test_an_unanswered_break_in_keys_every_slot(tmp_path, monkeypatch):
    copies = _breakins(tmp_path, monkeypatch)
    first = copies[0][0]
    assert copies == [(slot, False) for slot in range(first, first + COPIES)]


def _last_read(rx, phase, slot):
    keyed = onair._P2KeyedReply(slot, phase, phase + round(.818 * FS), 60000,
                                bool(rx.host.peer.invert))
    raster = SimpleNamespace(_p2_keyed_reply=keyed, _p3_keyed_reply=None, keyed_slot=slot,
                             sending=True)
    return rx.control_collect_until(phase + 60000, keyed.emitted_end, raster)


def test_the_last_read_still_holds_the_latest_answers():
    """Cold at the entry reach, then warm as far out as the cycle lets it track."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    end = _last_read(rx, phase, 1)
    assert end < phase + round(1.17 * FS)
    assert _read(rx, _delayed(audio, phase, 65), phase, end=end) == CYCLE["word"]
    for slot, ms in enumerate((72, 80, 88), 2):
        end = _last_read(rx, phase, slot)
        assert _read(rx, _delayed(audio, phase, ms), phase, slot=slot, end=end) == CYCLE["word"], ms


def test_the_reply_search_scores_its_whole_reach_at_once(monkeypatch):
    calls = []
    score = p2rx._cs_distances
    monkeypatch.setattr(p2rx, "_cs_distances",
                        lambda lanes, table: (calls.append(len(lanes)), score(lanes, table))[1])
    word = pactor2.control_signal(1)
    air = np.random.default_rng(5).normal(0, .01, FS)
    at = 20000
    air[at:at + len(word)] += .2 * word
    got = p2rx.control_signal_at(air, at + pactor2.pulse_lead(), reach=onair.P2_ENTRY_REACH_N)
    assert got is not None and got[:2] == (1, 0)
    assert calls == [round(.012 * p2rx.ACQ_RATE) + round(.070 * p2rx.ACQ_RATE) + 1]
