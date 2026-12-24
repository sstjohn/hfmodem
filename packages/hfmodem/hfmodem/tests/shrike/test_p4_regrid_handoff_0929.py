# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.test_grid import _Bench, _Rig
from hfmodem.tests.shrike.test_p4_peer_breakin_0927 import peer_wave, run_arm, FS


def recovery_scene(tmp_path, monkeypatch, kind):
    live = _Bench(seconds=6.)
    y = round(2.02*FS)
    if kind is not None:
        wave, first = peer_wave(kind)
        live.audio[y-first:y-first+len(wave)] = wave
    raster = onair._MasterGrid(anchor=0, slot_n=60000, offset_n=8880,
        packet_n=46080, cs_n=5760, d_max_n=6240)
    tx = onair.RadioTx(rig=_Rig(), transmit=True, outdir=tmp_path, settle=.040)
    host = SimpleNamespace(protocol=onair.Protocol.PACTOR1,
        arq=SimpleNamespace(state=onair.State.CONNECTED), p4_after_first_ack=True)
    receiver = P4Receiver(FS, admitted=True, breakin=True)
    rx = SimpleNamespace(p4=receiver, bridge=lambda *a: None, flush=lambda: None)
    tx.live, tx.sessrx = live, rx
    tx.p4_probe = EntryProbe()
    tx.p4_link_options = SimpleNamespace()
    tx.p4_link_host = host
    tx.tx_end = round(.96*FS)
    tx.aim(raster, 1)
    monkeypatch.setattr(onair, '_listen_until_answer',
        lambda stream, want, *a, **kw: stream.read(want))
    monkeypatch.setattr(onair, '_scan_frame', lambda *a, **kw: None)
    seg = live.read(round(1.35*FS))
    return live, raster, tx, host, rx, seg, y


# The hold read runs on a wall-clock work budget, so a loaded host changes what it reads.
@pytest.mark.realtime
@pytest.mark.parametrize('kind', ['bare', 'good', 'bad'])
def test_recovered_p1_window_hands_y27_to_link_before_next_key(tmp_path, monkeypatch, kind):
    live, raster, tx, host, rx, seg, y = recovery_scene(tmp_path, monkeypatch, kind)
    receiver = rx.p4
    slot, audio, origin, _ = onair._regrid(live, raster, tx, host, rx, 1, seg, 0, round(.04*FS))
    assert tx.p4_probe.requested
    assert tx.p4_probe.receiver is receiver
    assert tx.p4_probe.peer_breakin
    assert live.pos < y+round(.846*FS)
    assert not live.emissions
    start, handoff = tx.p4_probe.handoff_audio
    assert start == origin and np.array_equal(handoff, audio)
    assert any(abs(o.stream_sample-y) < round(.002*FS) and o.word == 'Y27'
               for o in receiver.observations)


@pytest.mark.parametrize('deferred', [False, True])
def test_no_p4_read_preserves_recovered_p1_key_budget(tmp_path, monkeypatch, deferred):
    live, raster, tx, host, rx, seg, y = recovery_scene(tmp_path, monkeypatch, None)
    reads = []
    listen = onair._listen_until_answer
    def collect(*args, **kwargs):
        audio = listen(*args, **kwargs)
        if deferred:
            live.spend(round(.060*FS))
        return audio
    def read(*args):
        reads.append(live.sample_now())
        live.spend(round(.063*FS))
        return None
    monkeypatch.setattr(onair, '_listen_until_answer', collect)
    monkeypatch.setattr(onair, '_p4_hold_word', read)
    monkeypatch.setattr(onair, '_scan_frame', lambda *a, **kw: live.spend(round(.021*FS)))
    rx.flush = lambda: live.spend(round(.027*FS))
    slot, _, _, _ = onair._regrid(live, raster, tx, host, rx, 1, seg, 0, round(.04*FS))
    assert slot == 2
    assert not reads
    assert not onair._late_at_key(live, tx.key_instant(raster, slot), tx.cycle_cost_n())
    assert not tx.p4_probe.requested and not live.emissions


@pytest.mark.parametrize('scan_s, lost', [(.080, 1), (.260, 2), (.500, 2)])
def test_recovered_slot_reserves_the_decode_this_host_needs(tmp_path, monkeypatch, scan_s, lost):
    live, raster, tx, host, rx, seg, _ = recovery_scene(tmp_path, monkeypatch, None)
    live.audio[:] = np.arange(len(live.audio))
    seg = live.audio[:len(seg)].copy()
    scanned = []

    def scan(sessrx, audio, origin, **kw):
        scanned.append(len(audio))
        live.spend(round(scan_s*len(audio)/raster.slot_n*FS))

    monkeypatch.setattr(onair, '_p4_read_hold', lambda *a, **kw: None)
    monkeypatch.setattr(onair, '_scan_frame', scan)
    rx.flush = lambda: live.spend(round(.070*FS))
    for want in (lost, 1):
        first = tx.slot
        slot, audio, origin, _ = onair._regrid(live, raster, tx, host, rx, first, seg,
                                               live.pos-len(seg), round(.04*FS))
        assert slot == first+want
        assert not onair._late_at_key(live, tx.key_instant(raster, slot), tx.cycle_cost_n())
        assert np.array_equal(audio, live.audio[origin:origin+len(audio)])
        assert origin+len(audio) == live.pos
        assert min(scanned) >= round(.5*FS)
        seg = live.read(raster.boundary(slot)+round(.1*FS)-live.pos)


def dear_decode_scene(tmp_path, monkeypatch, kind, lead_in=0):
    """A recovery scene with room to run on, the read budgets on the bench clock."""
    live, raster, tx, host, rx, seg, y = recovery_scene(tmp_path, monkeypatch, None)
    live.audio = np.concatenate([live.audio, np.zeros(12*FS, np.float32)])
    live.limit = len(live.audio)
    y += lead_in
    if kind is not None:
        wave, first = peer_wave(kind)
        live.audio[y-first:y-first+len(wave)] = wave
    monkeypatch.setattr(onair, 'time', SimpleNamespace(
        monotonic=lambda: live.now/FS, perf_counter=lambda: live.now/FS))
    return live, raster, tx, host, rx, seg, y


@pytest.mark.parametrize('kind', ['bare', 'good'])
@pytest.mark.parametrize('dear_s, next_s', [(.027, .027), (.200, .027), (.330, .027),
                                            (1., .027), (.200, .330), (.330, .600)])
def test_break_in_is_handed_over_after_a_dear_decode(tmp_path, monkeypatch, kind,
                                                     dear_s, next_s):
    live, raster, tx, host, rx, seg, y = dear_decode_scene(
        tmp_path, monkeypatch, kind, lead_in=2*60000)
    costs = [.027, dear_s]
    rx.flush = lambda: live.spend(round(costs.pop()*FS))
    slot, *_ = onair._regrid(live, raster, tx, host, rx, 1, seg, 0, round(.04*FS))
    assert not tx.p4_probe.requested
    tx.tx_end = 2*60000+round(.96*FS)
    live.flush_to(tx.tx_end)
    live._advance(tx.tx_end)
    tx.aim(raster, 3)
    start = live.pos
    seg = live.read(2*60000+round(1.35*FS)-start)
    rx.flush = lambda: live.spend(round(next_s*FS))
    onair._regrid(live, raster, tx, host, rx, 3, seg, start, round(.04*FS))
    assert tx.p4_probe.requested and tx.p4_probe.peer_breakin
    assert any(abs(o.stream_sample-y) < round(.002*FS) and o.word == 'Y27'
               for o in rx.p4.observations)
    assert not live.emissions


def recovered_scans(live, raster, tx, host, rx, seg, costs, monkeypatch):
    """The scan's window length in each recovered slot, one slot per cost."""
    scans = []
    monkeypatch.setattr(onair, '_p4_read_hold', lambda *a, **kw: None)
    monkeypatch.setattr(onair, '_scan_frame', lambda rx, audio, *a, **kw: scans.append(len(audio)))
    windows = []
    for cost in costs:
        scans.clear()
        rx.flush = lambda: live.spend(round(cost*FS))
        monkeypatch.setattr(onair, 'REGRID_TRIES', 1)
        slot, *_ = onair._regrid(live, raster, tx, host, rx, tx.slot, seg,
                                 live.pos-len(seg), round(.04*FS))
        windows.append(scans[0])
        seg = live.read(raster.boundary(slot)+round(.1*FS)-live.pos)
    return windows


def test_an_outlier_shortens_two_scans_and_is_forgotten(tmp_path, monkeypatch):
    scene = dear_decode_scene(tmp_path, monkeypatch, None)[:6]
    before, dear, one, two, after = recovered_scans(
        *scene, [.027, .400, .027, .027, .027], monkeypatch)
    assert one < after-round(.2*FS) and two < after-round(.2*FS)
    assert after == before


def test_a_dear_p4_decode_does_not_shorten_a_plain_pactor1_scan(tmp_path, monkeypatch):
    windows = []
    for armed in ((), (round(.330*FS),)):
        live, raster, tx, host, rx, seg, _ = dear_decode_scene(tmp_path, monkeypatch, None)
        tx._regrid_decodes[True].extend(armed)
        tx.p4_link_options = None
        windows += recovered_scans(live, raster, tx, host, rx, seg, [.027], monkeypatch)
    assert windows[0] == windows[1]


def test_a_decode_that_keys_is_not_counted_as_decode_time(tmp_path, monkeypatch):
    live, raster, tx, host, rx, seg, _ = dear_decode_scene(tmp_path, monkeypatch, None)

    def keys(*a, **kw):
        tx.slots_used.append(tx.slot)
        live.spend(round(.300*FS))

    monkeypatch.setattr(onair, '_scan_frame', keys)
    onair._regrid(live, raster, tx, host, rx, 1, seg, 0, round(.04*FS))
    assert not tx._regrid_decodes[True] and not tx._regrid_decodes[False]


@pytest.mark.parametrize('protocol, shorter', [('PACTOR1', True), ('PACTOR3', False)])
def test_p3_reply_window_keeps_its_length_after_a_dear_p1_decode(tmp_path, monkeypatch,
                                                                 protocol, shorter):
    windows = []
    for spent in (0, round(.400*FS)):
        live, raster, tx, host, rx, seg, _ = recovery_scene(tmp_path, monkeypatch, None)
        host.protocol = getattr(onair.Protocol, protocol)
        tx._regrid_decodes[True].append(spent)
        host.arq.role = onair.ISS
        rx.control_signal_in = lambda *a, **kw: (None, None)
        monkeypatch.setattr(onair, '_p4_read_hold', lambda *a, **kw: None)
        monkeypatch.setattr(onair, '_reverse_before_key', lambda *a: None)
        monkeypatch.setattr(onair, '_listen_until_answer',
            lambda stream, want, *a, **kw: windows.append(want) or stream.read(want))
        onair._regrid(live, raster, tx, host, rx, 1, seg, 0, round(.04*FS))
    assert (windows[-1] < windows[0]) is shorter


def test_main_transfers_recovered_word_before_legacy_tick(tmp_path, monkeypatch):
    regrid, tick, drive = onair._regrid, PtcHost.tick, onair._run_p4_link
    recovered, handed = [], []

    def recover(live, raster, tx, host, rx, slot, seg, origin, settle, *, long_crc=None):
        if not recovered and host.p4_after_first_ack and 4.5*FS < live.pos < 5.2*FS:
            start = live.pos
            more = live.take_until(round(6.235*FS))
            if origin+len(seg) == start:
                seg = np.concatenate([seg, more])
            else:
                seg, origin = more, start
            found = onair._p4_peer_breakin(tx, live, raster, seg, origin, tx.tx_end)
            assert found is not None
            recovered.append(live.pos)
            return slot, seg, origin, long_crc
        return regrid(live, raster, tx, host, rx, slot, seg, origin, settle, long_crc=long_crc)

    def p1_tick(self, **kwargs):
        assert not recovered or handed, 'legacy tick after recovered Y27'
        return tick(self, **kwargs)

    def handoff(tx, live, raster):
        handed.append(live.pos)
        return drive(tx, live, raster)

    monkeypatch.setattr(onair, '_regrid', recover)
    monkeypatch.setattr(PtcHost, 'tick', p1_tick)
    monkeypatch.setattr(onair, '_run_p4_link', handoff)
    y, keyed, machines, receivers, log = run_arm(tmp_path, monkeypatch, 'hold', 'good')
    assert len(recovered) == len(handed) == 1, log
    assert all(at < y for at, what in keyed if what.startswith('P1 ')), keyed
    first = next(at for at, what in keyed if what.startswith('P4 LINK'))
    assert abs(first-(y+round(.920*FS))) <= round(.002*FS), log
    assert receivers[0][2] < y+round(.846*FS)


@pytest.mark.parametrize('cancelled,read', [(False, False), (True, True)])
def test_breakin_handoff_ignores_old_or_cancelled_word(cancelled, read):
    receiver = P4Receiver(FS, admitted=True, breakin=True)
    receiver.register(Observation(Kind.WORD, FS, 0, FS, FS, .240, 0., .8,
                                  word='Y27', score=.99, provisional=cancelled))
    probe = EntryProbe()
    tx = SimpleNamespace(p4_probe=probe, sessrx=SimpleNamespace(p4=receiver),
        p4_link_host=SimpleNamespace(arq=object()), tx_end=0)
    origin = FS if cancelled else 2*FS
    audio = np.zeros(round(.4*FS), np.float32)
    found = onair._p4_peer_breakin(tx, SimpleNamespace(sample_now=lambda: origin+len(audio)),
        SimpleNamespace(anchor=0, slot_n=60000), audio, origin, 0, read=read)
    assert found is None and not probe.requested
    if cancelled and read:
        assert not receiver.observations


@pytest.mark.parametrize('provisional', [False, True])
def test_breakin_handoff_keeps_live_word_overlapping_window_tail(provisional):
    receiver = P4Receiver(FS, admitted=True, breakin=True)
    receiver.register(Observation(Kind.WORD, FS, 0, FS, FS, .240, 0., .8,
                                  word='Y27', score=.99, provisional=provisional))
    probe = EntryProbe()
    tx = SimpleNamespace(p4_probe=probe, sessrx=SimpleNamespace(p4=receiver),
        p4_link_host=SimpleNamespace(arq=object()), tx_end=0)
    origin = round(1.1*FS)
    found = onair._p4_peer_breakin(tx, SimpleNamespace(sample_now=lambda: round(1.4*FS)),
        SimpleNamespace(anchor=0, slot_n=60000), np.zeros(round(.3*FS)), origin, origin, read=False)
    assert found == 0 and probe.requested
    assert probe.receiver is receiver
