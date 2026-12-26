# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An ordinary ISS pulse ahead of its grid, on the live hold loop."""
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.shrike import arq, onair, placement, spec
from hfmodem.shrike.p3trial import CYCLE, FS, ReplyClock
from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session
from hfmodem.winlink import B2FSession


class EndOfWindow(BaseException):
    pass


def sender(tmp_path, *, advance=1123, long=False, longpath=False):
    s = _Session()
    a = s.host.arq
    a.connect_variant = "longpath" if longpath else "normal"
    a.cycle_long = long
    g = onair._MasterGrid(2*FS, round(a.slot_s * FS), 8880, packet_n=38880,
                          cs_n=10080, d_max_n=6240)
    g.protocol = spec.Protocol.PACTOR3
    if long:
        g.d_ref_n = g.packet_n
        g.regear(True)
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04, record_audio=False)
    tx.attach(s.host)
    s.host.peer = tx
    tx.live, tx.sessrx = _Bench(seconds=40), s.rx
    tx.reply_clock = ReplyClock(pulse_epoch=g.anchor - advance)
    tx.aim(g, 0)
    s.host.arq.on_host_data(b'last')
    s.host.tick(cycle_ticks=g.ticks)
    assert tx.slots_used == [0]
    return s, tx


def hold(s, tx, *, mail=None, cycles=2):
    # Count the setup tick and stop before teardown keys.
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--hold', '12'])
    args.mail_out = str(tx.outdir)
    identity = SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *a, **kw: False)
    tick = s.host.tick

    def step(**kw):
        nonlocal cycles
        tick(**kw)
        cycles -= 1
        if cycles == 0:
            raise EndOfWindow

    with patch.object(s.host.arq, 'on_host_connect', lambda *a: None), \
            patch.object(onair, '_MasterGrid', return_value=tx.raster), \
            patch.object(onair, '_save_capture_async', lambda *a, **kw: None), \
            patch.object(s.host, 'tick', step):
        with suppress(EndOfWindow):
            onair._drive_session(args, tx=tx, host=s.host, sessrx=s.rx, live=tx.live, rig=None,
                                 dx='DL6MAA', reply=None, outdir=tx.outdir, identity=identity, mail=mail)
    assert cycles == 0


def answer(tx, slot, cs, delay=44500):
    head = tx.reply_clock.pulse_epoch + slot*CYCLE + delay
    word = placement.control_signal(cs)
    start = head - placement.pulse_lead(word)
    tx.live.audio[start:start+len(word)] = word


def draining(tmp_path):
    s, tx = sender(tmp_path)
    s.rx._p3_answer_at = tx.reply_clock.pulse_epoch + 44500 - CYCLE
    answer(tx, 0, s.host.arq.p3_tx_ack)
    answer(tx, 1, arq.CS_ACK)
    s.host.app = SimpleNamespace(done=False, session=B2FSession('W9SSJ', target='DL6MAA'),
                                 screen=SimpleNamespace(finish=lambda: None))
    return s, tx


def test_ack_leaves_the_host_its_turn_before_the_idle(tmp_path):
    s, tx = draining(tmp_path)
    render = placement.link_packet
    cold = []

    def count(*args, **kw):
        if tx.slot == 2 and tx.slots_used[-1] == 1:
            cold.append(args)
        return render(*args, **kw)

    with patch.object(placement, 'link_packet', count):
        hold(s, tx, mail=s.host.app)
    assert s.host.arq.tx_acked_bytes == 4
    assert tx.slots_used == [0, 1, 2]
    assert s.host.arq._inflight.status & spec.STATUS_CHANGEOVER
    assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == tx.reply_clock.pulse_epoch + 2*CYCLE
    assert not cold


def test_text_at_the_turn_check_takes_the_empty_counter(tmp_path):
    s, tx = draining(tmp_path)
    with patch.object(s.host, 'app_turns', lambda **kw: s.host.arq.on_host_data(b'next')):
        hold(s, tx, mail=s.host.app)
    assert tx.slots_used == [0, 1, 2]
    assert s.host.arq._inflight.payload == b'next'


def test_silent_cycle_repeats_on_the_ordinary_pulse(tmp_path):
    s, tx = sender(tmp_path)
    packet = s.host.arq._inflight
    hold(s, tx)
    assert tx.slots_used == [0, 2]
    assert s.host.arq._inflight is packet
    assert not s.host.arq.tx_acked_bytes


def hold_with_work(s, tx, cycles, work_ms):
    admit = tx._tx_admitted

    def busy(*args, **kw):
        tx.live.spend(round(work_ms * FS / 1000))
        return admit(*args, **kw)

    with patch.object(tx, '_tx_admitted', busy):
        hold(s, tx, cycles=cycles)


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("work_ms", [0, 6])
@pytest.mark.parametrize("advance", [0, 1123, 1500, 2000])
def test_silent_repeats_keep_keying(tmp_path, advance, work_ms, long):
    s, tx = sender(tmp_path, advance=advance, long=long)
    packet = s.host.arq._inflight
    hold_with_work(s, tx, 9 if long else 8, work_ms)
    if long:
        # The setup tick leaves the first held long opportunity at slot 5.
        first = 5 if not work_ms and advance <= 1123 else 8
        expected = [0, *range(first, 27, 3)]
    else:
        expected = [0, *range(2 if advance else 1, 9)]
    assert tx.slots_used == expected
    assert s.host.arq._inflight is packet
    assert s.rx._p3_answer_at is None


@pytest.mark.parametrize("slot", [2, 3])
def test_first_answer_after_silent_repeats(tmp_path, slot):
    s, tx = sender(tmp_path, advance=2000)
    answer(tx, slot, s.host.arq.p3_tx_ack)
    hold_with_work(s, tx, slot + 1, 6)
    assert tx.slots_used == [0, *range(2, slot + 2)]
    assert s.rx._p3_answer_at is not None
    assert s.host.arq.tx_acked_bytes == 4


def test_repeat_keeps_the_late_answer_to_the_last_key(tmp_path):
    s, tx = sender(tmp_path)
    s.rx._p3_answer_at = tx.reply_clock.pulse_epoch + 47000 - CYCLE
    answer(tx, 1, s.host.arq.p3_tx_ack, delay=47000)
    hold(s, tx)
    assert tx.slots_used == [0, 2]
    assert s.host.arq.tx_acked_bytes == 4
    assert not s.host.arq._inflight.payload


def test_work_after_admission_can_cost_one_slot_but_not_the_next(tmp_path):
    s, tx = sender(tmp_path, advance=0)
    packet = s.host.arq._inflight
    admit = tx._tx_admitted

    def busy(*args, **kw):
        tx.live.spend(960)
        return admit(*args, **kw)

    with patch.object(tx, '_tx_admitted', busy):
        hold(s, tx)
    assert tx.slots_used == [0, 2]
    assert s.host.arq._inflight is packet
    assert not tx.refused


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("longpath", [False, True])
@pytest.mark.parametrize("late_ms", [100, 150, 300])
@pytest.mark.parametrize("last", [False, True])
def test_late_repeat_keeps_first_answer(tmp_path, long, longpath, late_ms, last):
    s, tx = sender(tmp_path, long=long, longpath=longpath)
    g, live = tx.raster, tx.live
    tx.aim(g, g.ticks)
    tx._late_unkeyed("repeat", round(late_ms * FS / 1000))
    tx.aim(g, 2 * g.ticks)
    assert s.rx._p3_answer_at is None
    key = tx.key_instant(g, tx.slot)
    settle = round(tx.settle * FS)
    close = tx.p3_iss_read_key(key, settle)
    end = close - onair._prekey_lead(live, settle) - live.holdback

    # The unkeyed repeat leaves the previous packet's answer one cycle later.
    origin = g._p3_keyed_reply[2] + g.cycle_n
    nominal = g.rx_due(0) + g.cycle_n
    extra = g.slot_n - CYCLE
    reach = s.rx.sync.track_symbols * onair.rxfront.SPS
    head = nominal + extra + reach if last else nominal - reach
    cs = s.host.arq.p3_tx_ack
    word = placement.control_signal(cs)
    start = head - placement.pulse_lead(word)
    trimmed = onair._trim_silence(word)
    live.audio[start:start + trimmed.size] = trimmed
    assert close <= key
    assert origin <= start
    assert end >= head + onair.P3_CS_N + onair.rxfront.SPS // 2
    seg = live.audio[origin:end]
    if longpath and last:
        # A cold longpath sweep needs corroboration. Read the delayed band directly.
        heard = s.rx.control_signal(seg, origin, nominal + extra, p1_allowed=False)
    else:
        heard, _ = s.rx.control_signal_in(seg, origin, g)
    assert heard == cs
    assert s.host.arq.tx_acked_bytes == 4


def test_small_refusal_recovers_full_notice_before_first_answer(tmp_path):
    _, tx = sender(tmp_path, advance=0)
    g = tx.raster
    tx.aim(g, 1)
    late = round(.005 * FS)
    tx._late_unkeyed("repeat", late)
    key = tx.aim(g, 2)
    audio = key - min(tx.tx_pulse_offsets)
    assert tx.p3_iss_read_key(key, round(tx.settle * FS)) == (
        audio - late - onair._callback_delivery_n(tx.live))


def test_first_answer_cannot_push_listen_past_key(tmp_path):
    _, tx = sender(tmp_path)
    g = tx.raster
    g.d_ref_n = round(spec.P1_PACKET_S * FS)
    tx.aim(g, 1)
    tx._late_unkeyed("repeat", round(.100 * FS))
    key = tx.aim(g, 2)
    assert tx.p3_iss_read_key(key, round(tx.settle * FS)) == key
