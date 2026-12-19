# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""12-17 selective-fade field, exact controls, and bounded answer work."""
from dataclasses import replace
import ast
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p3acquire, p3frame, p3rx, placement, rx, rxfront
from hfmodem.tests.shrike import test_p3_eff1_1217 as eff1

FS = onair.FS
if not Path(__file__).with_name('fixtures').joinpath('p3-eff2-1217.json').exists():
    pytest.skip('p3-eff2-1217.json is not in this tree', allow_module_level=True)
PINS = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-eff2-1217.json').read_text())


def recorded(pin):
    origin, audio = eff1.recorded(pin['name'], pin['row'], pin['end'])
    return p3acquire.compensate(audio, pin['hz']), pin['row'] - origin


def headers(at, sl):
    return [p3frame.PacketHeader(at - 4320, 8 | ((sl - 1) & 3) << 1,
                                 0., 0., carrier_swapped=swap)
            for swap in (False, True)]


def legacy(window, at, sl, decode=onair._p3_decode_header_level):
    measured = rxfront.SyncedRx().wideband_header_at(window, at) if sl >= 3 else None
    trials = ([measured] if measured is not None and sl in measured.levels
              and measured.long_cycle else headers(at, sl))
    for header in trials:
        packet, rot = decode(window, header, sl)
        if packet is not None:
            return packet
    return None


@pytest.fixture(scope='module')
def baseline_decode():
    command = ['git', 'show', '91077fdb3:packages/hfmodem/hfmodem/shrike/onair.py']
    if eff1.hermetic.guard is not None:
        eff1.hermetic.guard.admit(command, os.environ)
    source = subprocess.run(command, capture_output=True, check=True).stdout
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == '_p3_decode_header_level')
    namespace = vars(onair).copy()
    exec(compile(ast.Module(body=[node], type_ignores=[]), '91077fdb3:onair.py', 'exec'), namespace)
    return namespace['_p3_decode_header_level']


def test_failed_sl3_trial_has_two_crc_valid_fractional_clocks():
    pin = PINS['trial']
    window, at = recorded(pin)
    assert legacy(window, at, 3) is None
    attempts = []
    def admitted():
        attempts.append(True)
        return True
    packet, rot = onair._p3_recover_header_level(window, headers(at, 3)[0], 3, admitted)
    field = bytes.fromhex(PINS['field_hex'])
    assert packet is not None
    assert packet.start == at and packet.status == 0x20
    assert packet.info == packet.payload == field[:-3]
    assert rx.coding.crc16(field[:-2]) == int.from_bytes(field[-2:], 'little')
    assert len(attempts) == 2
    later = []
    for row in (5391236, 5751236, 6111236):
        control = dict(pin, row=row, end=row + 154290, sl=2)
        audio, start = recorded(control)
        decoded = legacy(audio, start, 2)
        assert decoded is not None
        later.append(decoded.info)
    assert packet.info == b''.join(later)[:276]


@pytest.mark.parametrize('pin', PINS['controls'], ids=lambda p: f"{p['name']}-{p['row']}-sl{p['sl']}")
def test_currently_valid_fields_keep_their_exact_information(pin, baseline_decode, monkeypatch):
    audio, at = recorded(pin)
    before = legacy(audio, at, pin['sl'], baseline_decode)
    assert before is not None
    def forbidden(*args, **kwargs):
        pytest.fail('a valid field spent a recovery hypothesis')
    monkeypatch.setattr(onair, '_p3_recover_header_level', forbidden)
    after = legacy(audio, at, pin['sl'])
    assert after is not None
    assert (after.sl, after.status, after.info, after.payload, after.start,
            after.carrier_swapped) == (before.sl, before.status, before.info,
            before.payload, before.start, before.carrier_swapped)
    assert after.phase_rotation == pytest.approx(before.phase_rotation, abs=1e-12)
    if pin['sl'] == 2:
        return
    s = eff1._Session(role=eff1.arq.IRS)
    measured = rxfront.SyncedRx().wideband_header_at(audio, at)
    s.rx.sync.wideband_header_at = lambda *args: measured or headers(at, pin['sl'])[int(before.carrier_swapped)]
    got, owned = s.rx._p3_long_level_read(audio, at, pin['sl'], time.perf_counter())
    assert owned and got is not None
    packet = got[0]
    assert packet.information == before.info + bytes([before.status])
    assert packet.packet == (pin['sl'], before.status, before.payload, True)


def test_recovery_declines_before_sampling_when_its_budget_is_gone(monkeypatch):
    pin = PINS['trial']
    window, at = recorded(pin)
    def forbidden(*args, **kwargs):
        pytest.fail('a declined timing retry sampled the field')
    monkeypatch.setattr(rxfront, '_compact_baseband', forbidden)
    packet, _ = onair._p3_recover_header_level(window, headers(at, 3)[0], 3, lambda: False)
    assert packet is None


def test_zero_field_power_does_not_spend_another_crc_trial(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('zero weighted softs spent a CRC trial')
    monkeypatch.setattr(p3rx, 'decode_at', forbidden)
    packet, _ = onair._p3_recover_header_level(
        np.zeros(168000), headers(7000, 3)[0], 3, lambda: True)
    assert packet is None


def test_deferred_header_probe_is_reused_only_for_the_same_window(monkeypatch):
    receiver = eff1._Session(role=eff1.arq.IRS).rx
    reads = []
    monkeypatch.setattr(receiver.sync, 'wideband_header_at',
                        lambda window, at: reads.append(at))
    window = np.zeros(170000)
    receiver._p3_long_level_read(window, 7000, None, time.perf_counter(), defer_speculative=True)
    receiver._p3_long_level_read(window, 7000, None, time.perf_counter())
    assert reads == [7000]
    receiver._p3_long_level_read(window.copy(), 7000, None, time.perf_counter())
    assert reads == [7000, 7000]


def test_one_crc_or_different_protected_information_cannot_confirm(monkeypatch):
    header = headers(7000, 3)[0]
    path = p3rx.path_for(3, header)
    packet = p3rx.packet_of(bytes.fromhex(PINS['field_hex']), path, 7060)
    monkeypatch.setattr(p3rx, 'field_rotation', lambda *a, **k: (0., 1.))
    monkeypatch.setattr(p3rx, '_field_median', lambda *a, **k: 1.)
    for second in (None, replace(packet, status=packet.status ^ 1),
                   replace(packet, info=packet.info[:-1] + bytes([packet.info[-1] ^ 1]))):
        results = iter((packet, second, None, None, None, None))
        def decoded(audio, at, *args, **kwargs):
            result = next(results)
            return None if result is None else replace(result, start=at)
        monkeypatch.setattr(p3rx, 'decode_at', decoded)
        assert p3rx.recover_timing(np.empty(0), 7000, 3, header=header,
            sample=lambda at: {}, can_decode=lambda: True) is None


def test_product_reliability_is_global_gain_invariant_and_finite():
    path = placement.SPEED_PATHS[3]
    rows = 4
    at = 480
    z = {}
    for rank, cn in enumerate(path.tones):
        y = (rank + 1) * np.exp(-.25j * np.pi * np.arange(rows + 1))
        tone = np.zeros((rows + 1) * 480, complex)
        tone[np.arange(rows + 1) * 480] = y
        z[cn] = tone
    weighted = rx.cells_from_baseband(z, at, path, n_rows=rows, amplitude_limit=2., amplitude_power=1.5)
    scaled = rx.cells_from_baseband({c: v * 1e-6 for c, v in z.items()}, at, path,
                                    n_rows=rows, amplitude_limit=2., amplitude_power=1.5)
    np.testing.assert_allclose(weighted, scaled, rtol=2e-14, atol=2e-14)
    assert weighted[0] < weighted[len(path.tones) - 1]
    silence = rx.cells_from_baseband({c: v * 0 for c, v in z.items()}, at, path,
                                     n_rows=rows, amplitude_limit=2., amplitude_power=1.5)
    np.testing.assert_allclose(silence, 0., rtol=0., atol=1e-15)


@pytest.mark.parametrize('sl', [3, 4])
@pytest.mark.parametrize('signal', ['silence', 'noise', 'single_tone'])
def test_negative_fields_do_not_acquire_crc_credit(sl, signal):
    window = np.zeros(168000)
    if signal == 'noise':
        window = np.random.default_rng(1217).normal(0., .1, window.size)
    elif signal == 'single_tone':
        window = np.sin(2 * np.pi * 1080 * np.arange(window.size) / FS)
    packet, _ = onair._p3_recover_header_level(window, headers(7000, sl)[0], sl, lambda: True)
    assert packet is None


@pytest.mark.wall_clock
def test_added_trial_decode_cost_fits_two_timing_reserves():
    window, at = recorded(PINS['trial'])
    header = headers(at, 3)[0]
    onair._p3_recover_header_level(window, header, 3, lambda: True)
    durations = []
    for _ in range(5):
        started = time.perf_counter()
        packet, _ = onair._p3_recover_header_level(window, header, 3, lambda: True)
        durations.append(time.perf_counter() - started)
        assert packet is not None
    assert max(durations) <= .016
    assert max(durations) <= 2 * onair._SessionRx.P3_FIELD_TIMING_RESERVE_S[3]


def replay_answer(module, name, pin, tmp_path, monkeypatch, *, room=None, speed_request=False):
    """Existing _Session/_Bench replay seams, with the flight's answer instant."""
    origin, audio = eff1.recorded(name, pin['row'], pin['end'])
    s = eff1._Session(role=eff1.arq.IRS)
    a = s.host.arq
    a.cfg.speed_up, a.cfg.long_cycle, a.cfg.repeat_gear = 'hold', True, 0
    a.cycle_long = True
    a._rx_seen, a._expected_seq = True, pin['status'] & 3
    held = 2 if pin['sl'] <= 3 else 3
    if speed_request:
        assert pin['word'] == eff1.arq.CS_SPEED_UP
        held = pin['sl']
        a.cfg.speed_up = 'auto'
    a.speed_level = a._p3_rx_sl = held
    if speed_request:
        a._clean_run = a.cfg.p3_speed_up_after - 1
    r = s.rx = module._SessionRx(s.host)
    r._p3_row0 = r._p3_delivered_at = pin['row'] - 180000
    r._p3_cycle_n, r._p3_clock_role = 180000, eff1.arq.IRS
    r._p3_span = rxfront._frame_span(placement.LONG_PATHS[held])
    r._p3_presence_form = (a._link_generation, held)
    r.sync.packet_level, r.p3_receive_offset_hz = held, pin['hz']
    r.note_p3_speedup_emitted(held, held + 1)
    tx = module.RadioTx(eff1._Rig(), transmit=True, outdir=tmp_path, settle=.04,
                        record_audio=False)
    s.host.peer = tx
    tx.attach(s.host)
    tx.sessrx, tx.defer_p3_cs, tx.p3_follow_offset = r, True, 'none'
    tx.p3_control_waveform, tx.p3_control_stagger = 'current', 'lead-5'
    g = module._MasterGrid(pin['answer'] - pin['slot'] * 60000,
        60000, 1920, packet_n=46080, cs_n=5760, d_max_n=6240)
    g.protocol, g.sending = eff1.spec.Protocol.PACTOR3, False
    g.regear(True)
    g.keyed_slot = pin['slot'] - 3
    phase = r._p3_row0 - p3frame.DATA_OFFSET * rxfront.SPS
    g.note_p3_packet(phase, r._p3_span, 180000,
                    identity=(False, held, (pin['status']-1)&3, b'previous'))
    g.p3_interval(True, pin['slot'])
    tx.reply_clock = eff1.ReplyClock(entry_phase=phase, pulse_epoch=phase)
    bench = eff1._Bench(seconds=0, holdback=916)
    bench.limit = pin['answer'] + FS
    bench.LAT = bench._lat = 756
    bench.tx_latency_n, bench.geometry_n = 336, 0
    tx.live = bench
    tx.aim(g, pin['slot'])
    bench.now = bench.pos = pin['end'] - 4800
    tx.arm_p3_reply()
    assert tx._p3_armed is not None
    aimed = tx.key_instant(g, pin['slot'])
    # No future input. Room variants probe the admission boundary separately.
    bench.now = bench.pos = (pin['end'] if room is None else
        aimed - bench.key_notice - round(room * FS))
    reads = []
    with monkeypatch.context() as scoped:
        scoped.setattr(module, 'time', eff1.Clock(bench, module.time))
        # Keep the flight header/SL2 charges; compact field samples and each
        # added timing attempt are charged separately before the answer.
        header = r.sync.wideband_header_at
        def head(*args, **kwargs):
            got = header(*args, **kwargs)
            bench.spend(round(.005 * FS))
            return got
        scoped.setattr(r.sync, 'wideband_header_at', head)
        decode = module._p3_decode_header_level
        def long_read(*args, **kwargs):
            got = decode(*args, **kwargs)
            reads.append('long')
            bench.spend(round(.006 * FS))
            return got
        scoped.setattr(module, '_p3_decode_header_level', long_read)
        narrow = r.sync.sl2_packet_at
        def sl2(*args, **kwargs):
            got = narrow(*args, **kwargs)
            reads.append('sl2')
            bench.spend(round(.006 * FS))
            return got
        scoped.setattr(r.sync, 'sl2_packet_at', sl2)
        decoded = p3rx.decode_at
        def timing_decode(*args, **kwargs):
            got = decoded(*args, **kwargs)
            if kwargs.get('amplitude_limit') is not None:
                reads.append('fractional')
                bench.spend(round(.007 * FS))
            return got
        scoped.setattr(p3rx, 'decode_at', timing_decode)
        module._scan_frame(r, audio, origin, tracked_only=True, p3_row0=pin['row'])
        accepted = r._p3_delivered_at == pin['row']
        before_answer = int(bench.sample_now())
        s.host.tick(elapsed_ticks=1, cycle_ticks=3)
        tx.emit_pending_cs()
    packet = s.packets[-1].packet if s.packets else None
    information = None if packet is None else [packet[0], packet[1], packet[2].hex()]
    return dict(accepted=accepted, packet=information,
                word=tx._p3_emitted_cs, slots=tx.slots_used,
                refused=tx.refused, audio=tx.tx_audio_start, aimed=aimed,
                reads=reads, decision=before_answer, row=r._p3_delivered_at)



def test_recovered_trial_takes_its_original_answer_slot(tmp_path, monkeypatch):
    pin = PINS['trial']
    result = replay_answer(onair, pin['name'], pin, tmp_path, monkeypatch)
    assert result['accepted'], json.dumps(result)
    assert result['packet'] == [3, 0x20, bytes.fromhex(PINS['field_hex'])[:-3].hex()]
    assert result['word'] == eff1.arq.CS_ACK
    assert result['slots'] == [pin['slot']] and not result['refused']
    assert result['audio'] == result['aimed'] == pin['answer']
    assert result['reads'].count('fractional') == 2


def test_exhausted_added_decode_budget_keeps_the_original_answer_slot(tmp_path, monkeypatch):
    pin = PINS['trial']
    result = replay_answer(onair, pin['name'], pin, tmp_path, monkeypatch, room=.046)
    assert not result['accepted'], result
    assert result['reads'].count('fractional') == 1, result
    assert result['word'] == eff1.arq.CS_REQUEST
    assert result['slots'] == [pin['slot']] and not result['refused']
    assert result['audio'] == result['aimed'] == pin['answer']


@pytest.mark.parametrize('sl,sample_ms,decode_ms', [(3, 2, 4), (4, 3, 9)])
def test_failed_fractional_search_shares_one_read_budget_across_arrangements(
        sl, sample_ms, decode_ms, monkeypatch):
    receiver = eff1._Session(role=eff1.arq.IRS).rx
    elapsed, samples = [0], []
    monkeypatch.setattr(onair, 'time', SimpleNamespace(perf_counter=lambda: elapsed[0] / 1000))
    monkeypatch.setattr(p3rx, '_field_median', lambda *a, **k: 1.)
    monkeypatch.setattr(p3rx, 'field_rotation', lambda *a, **k: (0., 1.))
    def sample(*args):
        samples.append(elapsed[0])
        elapsed[0] += sample_ms
        return {}
    def decode(*args, **kwargs):
        elapsed[0] += decode_ms
        return None
    monkeypatch.setattr(rxfront, '_compact_baseband', sample)
    monkeypatch.setattr(p3rx, 'decode_at', decode)
    packet, _ = receiver._p3_field_timing_read(
        np.zeros(170000), [(h, sl) for h in headers(7000, sl)])
    assert packet is None
    assert len(samples) == 2
    assert elapsed[0] / 1000 <= 2 * receiver.P3_FIELD_TIMING_RESERVE_S[sl]
    assert receiver._p3_stage_ms['field_timing'] == [elapsed[0]]


@pytest.mark.parametrize('reserve_s,spent_ms,attempts', [
    (.01252, 5, 0), (.01252, 4, 1), (.010, 3, 0), (.010, 1, 1)])
def test_inline_retry_holds_its_complete_attempt_in_the_remaining_read_reserve(
        reserve_s, spent_ms, attempts, monkeypatch):
    receiver = eff1._Session(role=eff1.arq.IRS).rx
    elapsed, samples = [spent_ms], []
    monkeypatch.setattr(onair, 'time', SimpleNamespace(perf_counter=lambda: elapsed[0] / 1000))
    monkeypatch.setattr(p3rx, '_field_median', lambda *a, **k: 1.)
    monkeypatch.setattr(p3rx, 'field_rotation', lambda *a, **k: (0., 1.))
    def sample(*args):
        samples.append(True)
        elapsed[0] += 2
        return {}
    def decode(*args, **kwargs):
        elapsed[0] += 4
        return None
    monkeypatch.setattr(rxfront, '_compact_baseband', sample)
    monkeypatch.setattr(p3rx, 'decode_at', decode)
    packet, _ = receiver._p3_field_timing_read(
        np.zeros(170000), [(headers(7000, 3)[0], 3)], started=0., reserve_s=reserve_s)
    assert packet is None and len(samples) == attempts
    assert elapsed[0] / 1000 <= reserve_s


def test_first_long_read_finishes_before_the_separately_admitted_retry(tmp_path, monkeypatch):
    stages = []
    stage = onair._p3_stage
    def timed(receiver, name, started):
        stage(receiver, name, started)
        if name in ('long', 'field_timing'):
            stages.append((name, receiver._p3_stage_ms[name][-1]))
    monkeypatch.setattr(onair, '_p3_stage', timed)
    pin = PINS['trial']
    result = replay_answer(onair, pin['name'], pin, tmp_path, monkeypatch)
    assert result['accepted'] and result['reads'].count('fractional') == 2
    assert [name for name, _ in stages] == ['long', 'long', 'field_timing']
    assert max(ms for name, ms in stages if name == 'long') <= 21.5
    assert stages[-1][1] == pytest.approx(14.)
