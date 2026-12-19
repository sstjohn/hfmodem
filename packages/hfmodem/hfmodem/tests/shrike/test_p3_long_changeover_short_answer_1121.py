# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A long-cycle changeover answered one short cycle on keys again 1.25 s on.

Every P3 turn opens SL1 short, so a peer that read our changeover answers it
at the short answer position and repeats every 1.25 s. On 11-21 that answer
came 957-978 ms past the key 26 times, and each time our next keying went out
on the 3.75 s grid. Each scene keys the logged keying at its logged audio
start, reads the recorded tape behind it as the hold loop does, and checks
where the next keying goes. Where nothing answers, the peer is still sending
its long packet and the long spacing stands.
"""
import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import arq, onair, rxfront, spec
from hfmodem.shrike.p3trial import ReplyClock
from hfmodem.tests import evidence
from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session
from hfmodem.tests.shrike.test_p3_breakin_answer_window_1108 import SKIRT_N

FS, CYCLE, LEAD = onair.FS, 60000, 666
SETTLE_N = round(.04 * FS)
RETRY = " on the emitted CS3 clock, corroborated by the peer's repeat request"

# arm: (capture, keyed slot, logged audio start, logged RX offset, long)
ARMS = {
    # WS8EOC 40 m 15:44Z: TX[18] L370 slot 29, TX[19] L387 slot 32.
    '1544-tx18': ('onair-20261121T154425906698Z-dc866caf-06aa-4572-9475-dbb2ac3f82d2',
                  29, 1771721, -13.3, True),
    '1544-tx19': ('onair-20261121T154425906698Z-dc866caf-06aa-4572-9475-dbb2ac3f82d2',
                  32, 1951719, -13.3, True),
    # K4SPB 80 m 05:22Z: TX[19] L417 slot 28.
    '0522-tx19': ('onair-20261121T052228663422Z-7194a16d-51ed-4c8a-a7a1-e40df7bbb910',
                  28, 1711760, -5.2, True),
    # K4MSU 80 m 04:21Z: TX[51] L861 slot 84.
    '0421-tx51': ('onair-20261121T042144874851Z-acb708ee-6b20-4d5a-be8c-e6250346fb17',
                  84, 5071822, -32.6, True),
    # K4MSU 80 m 05:17Z: TX[19] L424 slot 30.
    '0517-tx19': ('onair-20261121T051746679919Z-3e65a0ea-dd53-4a88-a086-a01ff986177b',
                  30, 1831733, -8.3, True),
    # K4MSU 80 m 05:30Z: TX[17] L405 slot 28.
    '0530-tx17': ('onair-20261121T053034218500Z-a9f9f42d-74c8-40d1-987f-42c414d685f7',
                  28, 1711885, -12.7, True),
    # VE3KPG 80 m 05:06Z: TX[36] L804 slot 75.
    '0506-tx36': ('onair-20261121T050621383586Z-0731c764-9290-497e-b1e2-25ea8bb40091',
                  75, 4532070, 1.8, True),
    # K4MSU 80 m 04:44Z: TX[89] L1624 slot 159, a short-cycle changeover.
    '0444-tx89': ('onair-20261121T044431002547Z-032e9331-b1cd-4b75-8fb3-d730a8133876',
                  159, 9629351, -16.9, False),
}


def scene(tmp_path, arm, seconds=6):
    capture, slot, start, hz, long = ARMS[arm]
    path = evidence.OPERATOR_DATA / 'captures' / capture / 'stream.wav'
    evidence.require_input(path.with_suffix('.json'))
    lo, hi = start - 2 * FS, start + seconds * FS
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.speed_up = 'hold'
    a.cfg.traffic_sl = 1
    g = onair._MasterGrid(start + LEAD - slot * CYCLE, CYCLE, 8880, packet_n=38880,
                          cs_n=10080, d_max_n=6240)
    g.protocol = spec.Protocol.PACTOR3
    g.acquired = g.corroborated = True
    g.regear(long)
    live = _Bench(seconds=hi / FS + 1, holdback=660, lat_in=532)
    live.LAT = live._lat = 1268
    live.tx_latency_n = live.geometry_n = 960
    live.audio[lo:hi] = wav.read(path, start=lo, stop=hi).astype(np.float32)
    tx = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path, settle=.04,
                       record_audio=False)
    tx.attach(s.host)
    s.host.peer = tx
    tx.live, tx.sessrx, tx.raster = live, s.rx, g
    tx.reply_clock = ReplyClock(entry_phase=1, pulse_epoch=start + LEAD - 10 * CYCLE)
    tx.defer_p3_cs = True
    s.rx.p3_receive_offset_hz = hz
    a.on_host_data(b';FW: W9SSJ\r[Pat-1.0.0-B2FH')
    a.on_host_breakin()
    a._cycle_long = long
    a.on_rx_packet(1, b'', 0, True)
    tx.aim(g, slot)
    live.flush_to(start - CYCLE // 2)
    live.now = live.pos
    a.on_cycle(cycle_ticks=g.ticks)
    # The comb puts the leading pulse LEAD past the logged audio start. The
    # tapes keyed the quasi-RRC changeover; the narrow pulse keyed now starts
    # its skirt SKIRT_N later for the same pulse instant.
    assert tx.slots_used == [slot] and abs(tx.tx_audio_start - start - SKIRT_N) <= 24
    assert a.unconfirmed_breakin
    onair._grid_reversal(g, s.host)
    assert g.sending and g.cycle_long == long
    return s, tx, live, g, slot, tx.tx_audio_start + min(tx.tx_pulse_offsets)


def answer_window(s, tx, live, g, slot):
    """The hold loop's window behind a changeover keyed at `slot`: aimed at
    the short slot where one is owed, read where the key closes it."""
    nxt = g.next_slot(slot)
    probe = onair._p3_short_probe_slot(live, g, tx, nxt, SETTLE_N)
    aimed = nxt if probe is None else probe
    tx.aim(g, aimed)
    s.rx.new_cycle()
    s.host.arq.begin_receive_opportunity()
    until = s.rx.control_collect_until(
        tx.key_instant(g, aimed) - onair._prekey_lead(live, SETTLE_N), live.pos, g)
    seg, origin, _ = onair._collect(live, s.rx, np.zeros(0, np.float32), live.pos, until)
    heard, at, seg, origin = onair._read_held_window(live, g, tx, s.rx, aimed, seg, origin)
    if probe is not None:
        aimed, *_ = onair._p3_long_after_probe(live, g, tx, s.host, s.rx, probe, nxt,
                                               seg, origin, SETTLE_N, heard, at)
    return probe, aimed


@pytest.mark.parametrize('arm, word, flown, cs_at', [
    # TX[19] L387 drew CS4 at 41.63 s (L402); TX[20] keyed slot 35 (L407).
    ('1544-tx19', 'SPEED-UP', 35, 41.63),
    # TX[19] L417 drew REQ at 36.64 s (L434); TX[20] keyed slot 31 (L436).
    ('0522-tx19', 'REQ', 31, 36.64),
    # TX[51] L861 drew REQ at 106.63 s (L877); TX[52] keyed slot 87 (L879).
    ('0421-tx51', 'REQ', 87, 106.63),
])
def test_answer_one_short_cycle_on_keys_one_short_cycle_on(tmp_path, capsys, arm, word,
                                                          flown, cs_at):
    s, tx, live, g, slot, pulse = scene(tmp_path, arm)
    first = tx.tx_audio_start
    capsys.readouterr()
    probe, keyed = answer_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert f'cs       {word}' in said
    assert abs(s.rx.cs_log[-1].t - cs_at) < .01
    assert probe == keyed == slot + 1 != flown
    assert tx.slots_used == [slot, slot + 1]
    assert not g.cycle_long and not s.host.arq.cycle_long
    assert 'cycle length -> short 1.25 s' in said
    if word == 'REQ':
        assert RETRY in said
        assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == pulse + CYCLE
    else:
        assert abs(tx.tx_audio_start - first - CYCLE) <= 720
        assert not s.host.arq.unconfirmed_breakin


# K4MSU 04:21Z L861-985: TX[51]-TX[57] each drew its answer this far past
# its key (L877 REQ, L895, L913, L931, L949 REQ at +957, L967, L985 ACK).
ANSWERS_0421 = ((967, 'REQ'), (967, 'REQ'), (967, 'REQ'), (967, 'REQ'),
                (957, 'REQ'), (967, 'REQ'), (967, 'ACK'))


def test_k4msu_repeat_requests_retry_a_short_cycle_apart(tmp_path, capsys):
    s, tx, live, g, slot, pulse = scene(tmp_path, '0421-tx51', seconds=10)
    answer_window(s, tx, live, g, slot)
    assert tx.slots_used == [slot, slot + 1] and not g.cycle_long
    a = s.host.arq
    for n, (late, word) in enumerate(ANSWERS_0421[1:], start=1):
        key = tx.tx_audio_start
        at = key + round(late / 1e3 * FS)
        g.cycles += 1
        a.finish_receive_opportunity(a._receive_opportunity.token)
        a.begin_receive_opportunity()
        s.rx.new_cycle()
        tx.aim(g, slot + n + 1)
        live.now = live.pos = at + onair.P3_CS_N
        capsys.readouterr()
        s.rx._on(rxfront.Event(at / FS, 'cs', word, protocol=spec.Protocol.PACTOR3,
                               cs=arq.CS_REQUEST if word == 'REQ' else arq.CS_ACK),
                 anchored=True)
        said = capsys.readouterr().out
        assert tx.slots_used[-1] == slot + n + 1
        if word == 'REQ':
            assert RETRY in said
            assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == pulse + (n + 1) * CYCLE
        else:
            assert abs(tx.tx_audio_start - key - CYCLE) <= 720
    assert tx.slots_used == list(range(slot, slot + len(ANSWERS_0421) + 1))
    assert not a.unconfirmed_breakin


@pytest.mark.parametrize('arm, flown', [
    # The peer's long packet is on tape 869-3709 ms past the key; TX[20]
    # keyed slot 33 (L442).
    ('0517-tx19', 33),
    # TX[18] L423 slot 31.
    ('0530-tx17', 31),
    # TX[19] L387 slot 32.
    ('1544-tx18', 32),
    # TX[37] L822 slot 78.
    ('0506-tx36', 78),
])
def test_unanswered_long_changeover_keeps_the_long_spacing(tmp_path, capsys, arm, flown):
    s, tx, live, g, slot, pulse = scene(tmp_path, arm)
    capsys.readouterr()
    probe, keyed = answer_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert probe == slot + 1
    assert keyed == flown == slot + 3 and tx.slot == flown
    assert tx.slots_used == [slot]
    assert g.cycle_long and s.host.arq.cycle_long
    assert 'answers our changeover one short cycle on' not in said
    assert s.host.arq.unconfirmed_breakin


def test_short_cycle_changeover_retry_is_unchanged(tmp_path, capsys):
    # TX[89] L1624 slot 159 drew REQ at 201.58 s; TX[90] L1641 keyed slot 160
    # on the emitted CS3 clock.
    s, tx, live, g, slot, pulse = scene(tmp_path, '0444-tx89')
    capsys.readouterr()
    probe, keyed = answer_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert probe is None and keyed == slot + 1
    assert abs(s.rx.cs_log[-1].t - 201.58) < .01
    assert tx.slots_used == [slot, slot + 1]
    assert RETRY in said
    assert 'answers our changeover one short cycle on' not in said
    assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == pulse + CYCLE


def hold_window(s, tx, live, g, slot):
    """Run the hold loop's own statements for the window behind a keying:
    the listen from the top-of-cycle scan on, the bridge, the held read and
    the long slot's second stage. A replay of the whole driver cannot reach
    this state: its cold receiver reads none of the peer's long SL2 frames,
    and without the stint's packet/control pair the changeover is not placed.
    """
    tree = ast.parse(inspect.getsource(onair._drive_session))
    listen = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and any(isinstance(child, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'win'
                                  for t in child.targets) for child in node.body))
    start = next(i for i, node in enumerate(listen.body)
                 if any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                        and child.func.id == '_scan_previous_window'
                        for child in ast.walk(node)))
    parent = next(node for node in ast.walk(tree)
                  if isinstance(getattr(node, 'body', None), list)
                  and any(child is listen for child in node.body))
    body = parent.body[parent.body.index(listen) + 1:]
    upto = next(i for i, node in enumerate(body) if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and getattr(node.test.left, 'id', None) == 'long_slot')
    code = ast.Module(body=listen.body[start:] + body[:upto + 1], type_ignores=[])
    nxt = g.next_slot(slot)
    tx.aim(g, nxt)
    s.rx.new_cycle()
    s.host.arq.begin_receive_opportunity()
    scope = dict(vars(onair), live=live, raster=g, tx=tx, host=s.host, sessrx=s.rx,
                 slot=nxt, boundary=tx.boundary, key_at=tx.key_instant(g, nxt),
                 whole=live.audio[:0], prev_start=live.pos, settle_n=SETTLE_N,
                 flowing=False, quiet=False, listen=False, long_slot=None, long_crc=None,
                 p2_prefix=live.audio[:0], p2_origin=live.pos,
                 args=SimpleNamespace(replay=False))
    exec(compile(code, onair.__file__, 'exec'), scope)
    return scope


def test_hold_loop_keys_the_k4spb_retry_one_short_cycle_on(tmp_path, capsys):
    # K4SPB 05:22Z TX[19] L417 slot 28: REQ at 36.64 s (L434), retry flown at
    # slot 31 (L436).
    s, tx, live, g, slot, pulse = scene(tmp_path, '0522-tx19')
    capsys.readouterr()
    scope = hold_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert scope['long_slot'] == 31 and scope['slot'] == 29
    assert tx.slots_used == [28, 29] and RETRY in said
    assert tx.tx_audio_start + min(tx.tx_pulse_offsets) == pulse + CYCLE
    assert scope['key_at'] == tx.key_instant(g, 29) and not g.cycle_long


def test_hold_loop_keeps_the_k4msu_long_slot_when_nothing_answers(tmp_path, capsys):
    # K4MSU 05:17Z TX[19] L424 slot 30: the peer's long packet 869-3709 ms past
    # the key; the retry flown at slot 33 (L442).
    s, tx, live, g, slot, pulse = scene(tmp_path, '0517-tx19')
    capsys.readouterr()
    scope = hold_window(s, tx, live, g, slot)
    said = capsys.readouterr().out
    assert scope['long_slot'] == 33 and scope['slot'] == 33 and tx.slot == 33
    assert tx.slots_used == [30] and g.cycle_long
    assert scope['boundary'] == tx.boundary == g.boundary(33)
    assert scope['key_at'] == tx.key_instant(g, 33)
    # One window from our audio end on, through both interior boundaries to
    # the long key's read, short of it by the capture holdback as on trunk.
    end = scope['seg_start'] + scope['whole'].size
    assert scope['seg_start'] <= g._p3_keyed_reply[2]
    assert scope['key_at'] - onair._prekey_lead(live, SETTLE_N) - live.holdback - 128 <= end
    assert 'answers our changeover one short cycle on' not in said


def test_long_stage_reads_afresh_and_restamps_its_close(tmp_path, monkeypatch):
    s, tx, live, g, slot, pulse = scene(tmp_path, '0517-tx19')
    s.rx._p3_scan_deferred = True
    tx.reply_at = None
    entered = []
    read = onair._read_held_window

    def held(live_, raster, tx_, sessrx, slot_, *args, **kwargs):
        entered.append((slot_, sessrx._p3_scan_deferred, tx_.reply_at))
        return read(live_, raster, tx_, sessrx, slot_, *args, **kwargs)

    monkeypatch.setattr(onair, '_read_held_window', held)
    answer_window(s, tx, live, g, slot)
    # Each short slot inside the long cycle reads the answer a peer repeats
    # every 1.25 s (WS8EOC 12-18 15:53Z TX[24], test_p3_breakin_1218).
    assert [e[0] for e in entered] == [31, 32, 33]
    # The short read's deferral does not carry into the later reads, and each
    # window's close is stamped where its listen ended.
    assert all(e[1] is False and e[2] is not None for e in entered[1:])


def test_long_stage_stops_on_a_dead_capture(tmp_path, monkeypatch):
    s, tx, live, g, slot, pulse = scene(tmp_path, '0517-tx19')
    nxt = g.next_slot(slot)
    probe = onair._p3_short_probe_slot(live, g, tx, nxt, SETTLE_N)
    monkeypatch.setattr(onair, '_listen_until_answer',
                        lambda *args, **kwargs: np.zeros(0, np.float32))
    with pytest.raises(SystemExit, match='CAPTURE STREAM DEAD'):
        onair._p3_long_after_probe(live, g, tx, s.host, s.rx, probe, nxt,
                                   np.zeros(0, np.float32), live.pos, SETTLE_N, None, None)
