# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""12-17 recorded input, real CRC/ARQ/armed answers, deterministic CPU charges.

P3EFF-1217 identifies 17 first-copy SL2 longs answered with the held word.
The crops end at the flight's pre-answer RX end. Charges model the flight's
30-36 ms speculative long read, not this test machine's wall-clock speed.
"""
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

from hfmodem.tests.evidence import FLIGHT_RECORDS
from hfmodem.shrike import arq, onair, p3frame, placement, rxfront, spec
from hfmodem.shrike.p3trial import ReplyClock
from hfmodem.tests import hermetic
from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session

FS = onair.FS
if not Path(__file__).with_name('fixtures').joinpath('p3-eff1-1217.json').exists():
    pytest.skip('p3-eff1-1217.json is not in this tree', allow_module_level=True)
PINS = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-eff1-1217.json').read_text())
FLIGHTS = Path(os.environ.get('HFMODEM_P3_EFF1_FLIGHTS',
    FLIGHT_RECORDS / 'flights-1217b'))


@pytest.fixture(scope='module')
def original():
    """Read-only revision load; never switch or rewrite the shared checkout."""
    name = 'hfmodem.shrike._onair_p3_eff1_7277dc2f8'
    module = ModuleType(name)
    module.__package__ = 'hfmodem.shrike'
    module.__file__ = onair.__file__
    command = ['git', 'show', '7277dc2f8:packages/hfmodem/hfmodem/shrike/onair.py']
    if hermetic.guard is not None:
        hermetic.guard.admit(command, os.environ)
    source = subprocess.run(command, capture_output=True, check=True).stdout
    sys.modules[name] = module
    try:
        exec(compile(source, '7277dc2f8:onair.py', 'exec'), module.__dict__)
        yield module
    finally:
        sys.modules.pop(name, None)


@functools.lru_cache(maxsize=40)
def recorded(name, row, end):
    pin = PINS[name]
    path = FLIGHTS / pin['capture'] / pin['stream']
    if not path.is_file():
        pytest.skip(f'needs 12-17 flight: {path}')
    origin = row - 7000
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1',
        '-ss', str(origin / FS), '-i', str(path), '-t', str((end-origin) / FS),
        '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f4').astype(float)
    assert len(audio) == end - origin
    return origin, audio


class Clock:
    def __init__(self, bench, real):
        self.bench, self.real = bench, real

    def perf_counter(self):
        return self.bench.sample_now() / FS

    def __getattr__(self, name):
        return getattr(self.real, name)


def replay(module, name, pin, tmp_path, monkeypatch, *, room=None, speed_request=False, opportunity=False):
    """Existing _Session/_Bench replay seams, with the flight's answer instant."""
    origin, audio = recorded(name, pin['row'], pin['end'])
    s = _Session(role=arq.IRS)
    a = s.host.arq
    a.cfg.speed_up, a.cfg.long_cycle, a.cfg.repeat_gear = 'hold', True, 0
    a.cycle_long = True
    a._rx_seen, a._expected_seq = True, pin['status'] & 3
    held = 2 if pin['sl'] <= 3 else 3
    if speed_request:
        assert pin['word'] == arq.CS_SPEED_UP
        held = pin['sl']
        a.cfg.speed_up = 'auto'
    a.speed_level = a._p3_rx_sl = held
    if speed_request:
        a._clean_run = a.cfg.p3_speed_up_after - 1
    r = s.rx = module._SessionRx(s.host)
    r._p3_row0 = r._p3_delivered_at = pin['row'] - 180000
    r._p3_cycle_n, r._p3_clock_role = 180000, arq.IRS
    r._p3_span = rxfront._frame_span(placement.LONG_PATHS[held])
    r._p3_presence_form = (a._link_generation, held)
    r.sync.packet_level, r.p3_receive_offset_hz = held, pin['hz']
    r.note_p3_speedup_emitted(held, held + 1)
    tx = module.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04,
                        record_audio=False)
    s.host.peer = tx
    tx.attach(s.host)
    tx.sessrx, tx.defer_p3_cs, tx.p3_follow_offset = r, True, 'none'
    tx.p3_control_waveform, tx.p3_control_stagger = 'current', 'lead-5'
    g = module._MasterGrid(pin['answer'] - pin['slot'] * 60000,
        60000, 1920, packet_n=46080, cs_n=5760, d_max_n=6240)
    g.protocol, g.sending = spec.Protocol.PACTOR3, False
    g.regear(True)
    g.keyed_slot = pin['slot'] - 3
    phase = r._p3_row0 - p3frame.DATA_OFFSET * rxfront.SPS
    g.note_p3_packet(phase, r._p3_span, 180000,
                    identity=(False, held, (pin['status']-1)&3, b'previous'))
    g.p3_interval(True, pin['slot'])
    tx.reply_clock = ReplyClock(entry_phase=phase, pulse_epoch=phase)
    bench = _Bench(seconds=0, holdback=916)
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
        scoped.setattr(module, 'time', Clock(bench, module.time))
        # Full flight long miss is 30-36 ms; header/correction 5 ms, each
        # arrangement 15 ms. A valid SL2 read costs up to 6 ms on this flight.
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
            bench.spend(round(.015 * FS))
            return got
        scoped.setattr(module, '_p3_decode_header_level', long_read)
        narrow = r.sync.sl2_packet_at
        def sl2(*args, **kwargs):
            got = narrow(*args, **kwargs)
            reads.append('sl2')
            bench.spend(round(.006 * FS))
            return got
        scoped.setattr(r.sync, 'sl2_packet_at', sl2)
        token = a.begin_receive_opportunity() if opportunity else None
        if token is not None:
            a._receive_opportunity.packet_phase = pin['row'] / FS
            a._receive_opportunity.cycle_ticks = 3
        module._scan_frame(r, audio, origin, tracked_only=True, p3_row0=pin['row'])
        if token is not None:
            module._p3_qualify_presence(r, g, tx, audio, origin)
            a.settle_peer_presence(elapsed_ticks=3)
        accepted = r._p3_delivered_at == pin['row']
        before_answer = int(bench.sample_now())
        s.host.tick(elapsed_ticks=1, cycle_ticks=3)
        tx.emit_pending_cs()
        if token is not None:
            a.finish_receive_opportunity(token)
    packet = s.packets[-1].packet if s.packets else None
    information = None if packet is None else [packet[0], packet[1], packet[2].hex()]
    return dict(accepted=accepted, packet=information,
                word=tx._p3_emitted_cs, slots=tx.slots_used,
                refused=tx.refused, audio=tx.tx_audio_start, aimed=aimed,
                reads=reads, decision=before_answer, row=r._p3_delivered_at,
                errors=a._p3_rx_errors)


def test_seventeen_first_copy_sl2_longs_take_their_own_answer(
        original, tmp_path, monkeypatch, capsys):
    results = []
    for pin in PINS['k4msu']['rows']:
        old = replay(original, 'k4msu', pin, tmp_path, monkeypatch)
        new = replay(onair, 'k4msu', pin, tmp_path, monkeypatch)
        taking = arq.CS_ACK if pin['status'] % 2 == 0 else arq.CS_REQUEST
        assert old['word'] == pin['word'], (pin, old)
        assert new['accepted'] and new['word'] == taking, (pin, old, new)
        assert new['packet'][:2] == [2, pin['status']]
        assert new['slots'] == [pin['slot']] and not new['refused'], (pin, new)
        assert new['audio'] == new['aimed'] == pin['answer']
        results.append(dict(row=pin['row'], old=old, new=new,
                            avoided=old['word'] != taking))
    assert len(results) == 17
    assert sum(r['avoided'] for r in results) == 17, results
    (tmp_path/'k4msu-replay.json').write_text(json.dumps(results, indent=2))
    capsys.readouterr()


def test_ws8eoc_control_preserves_or_improves_own_slot_decisions(
        original, tmp_path, monkeypatch, capsys):
    results = []
    for pin in PINS['ws8eoc']['rows']:
        old = replay(original, 'ws8eoc', pin, tmp_path, monkeypatch)
        new = replay(onair, 'ws8eoc', pin, tmp_path, monkeypatch)
        taking = arq.CS_ACK if pin['status'] % 2 == 0 else arq.CS_REQUEST
        assert not old['accepted'] or new['accepted'], (pin, old, new)
        assert not old['accepted'] or old['packet'] == new['packet'], (pin, old, new)
        assert old['word'] != taking or new['word'] == taking, (pin, old, new)
        assert new['slots'] == [pin['slot']] and not new['refused'], (pin, old, new)
        assert new['audio'] == new['aimed'] == pin['answer']
        results.append(dict(row=pin['row'], old=old, new=new))
    assert len(results) == 18
    (tmp_path/'ws8eoc-replay.json').write_text(json.dumps(results, indent=2))
    commands = []
    for pin in PINS['ws8eoc']['rows']:
        if pin['word'] != arq.CS_SPEED_UP:
            continue
        old = replay(original, 'ws8eoc', pin, tmp_path, monkeypatch, speed_request=True)
        new = replay(onair, 'ws8eoc', pin, tmp_path, monkeypatch, speed_request=True)
        assert new['accepted'] and new['word'] == arq.CS_SPEED_UP, (pin, old, new)
        assert not old['accepted'] or old['packet'] == new['packet']
        assert new['slots'] == [pin['slot']] and not new['refused']
        assert new['audio'] == pin['answer']
        commands.append(dict(row=pin['row'], old=old, new=new))
    assert len(commands) == 4
    (tmp_path/'ws8eoc-speedup-replay.json').write_text(json.dumps(commands, indent=2))
    capsys.readouterr()


def test_lower_level_progress_cannot_renew_the_speculative_expectation():
    s = _Session(role=arq.IRS)
    r = s.rx
    r._p3_row0, r._p3_cycle_n = 180000, 180000
    r.note_p3_speedup_emitted(2, 3)
    since = r._p3_expected_since
    for age in range(1, s.host.arq.cfg.max_retries + 2):
        r._p3_acquisition_cycle = age
        ev = rxfront.Event(0., 'packet', '', protocol=spec.Protocol.PACTOR3,
            packet=(2, 0x20 | (age & 3), b'progress', True), cycle_long=True)
        assert r._note_p3_frame(ev, 180000 * (age + 1))
        assert r._p3_expected_since == since
    assert not r._p3_expected()


def test_answer_work_is_reserved_with_the_decode(tmp_path):
    s = _Session(role=arq.IRS)
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path)
    tx.attach(s.host)
    s.host.peer = tx
    tx.live = _Bench(seconds=120)
    g = onair._MasterGrid(0, 60000, 1920, packet_n=46080, cs_n=5760, d_max_n=6240)
    tx.aim(g, 10)
    tx.live.now = tx.live.pos = tx.key_instant(g, 10) - tx.live.key_notice - round(.025 * FS)
    tx.prekey_cost_n = 0
    assert s.rx._p3_acquisition_fits(.016)
    tx.prekey_cost_n = round(.010 * FS)
    assert not s.rx._p3_acquisition_fits(.016)


def test_second_speculative_arrangement_needs_its_own_remaining_budget(monkeypatch):
    s = _Session(role=arq.IRS)
    r = s.rx
    remaining, trials = [.025], []
    monkeypatch.setattr(r.sync, 'wideband_header_at', lambda *args: None)
    monkeypatch.setattr(r, '_p3_long_head_spent', lambda started: .005)
    monkeypatch.setattr(r, '_p3_acquisition_fits',
                        lambda reserve: remaining[0] >= reserve + onair.P3_DECODE_RESERVE_S)
    def decode(*args):
        trials.append(True)
        remaining[0] -= .015
        return None, None
    monkeypatch.setattr(onair, '_p3_decode_header_level', decode)
    got, owned = r._p3_long_level_read(np.zeros(170000), 7000, 3, 0.)
    assert got is None and not owned
    assert len(trials) == 1 and remaining[0] >= onair.P3_DECODE_RESERVE_S


def test_exhausted_decode_budget_still_keys_the_owned_answer(tmp_path, monkeypatch):
    pin = PINS['k4msu']['rows'][0]
    got = replay(onair, 'k4msu', pin, tmp_path, monkeypatch, room=.006)
    assert not got['accepted']
    assert got['slots'] == [pin['slot']] and not got['refused']
    assert got['audio'] == pin['answer']
