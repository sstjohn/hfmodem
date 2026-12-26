# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The robust bridge's stock opening run, before the callsign/grant exchange.

The 36 cycles and home/swapped alternation rest on one stock sample:
Kiwi 09-26 seg-0080, keyed every cycle for about 44 s, home first. Stock kept
keying through a CS1 at 18.25 s. The default now stops at the first CS1 or
entry 6; --robust-p2-opening-cycles N explicitly reproduces a fixed run.
"""
import re

import numpy as np
import pytest

from hfmodem.core import levels
from hfmodem.shrike import onair, pactor2, placement, robust
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _keyed
from hfmodem.tests.shrike.test_robust_bridge_0927 import FS, SLOT, _bridge_peer


@pytest.fixture(scope="module", params=[(None, None), (None, 0), (None, 6),
                                       (36, None), (36, 0), (36, 6), (7, 0), (7, 6),
                                       (None, 4), (36, 4), (7, 4),
                                       (None, 1), (36, 1), (7, 1)],
                ids=['default-silent', 'default-cs1', 'default-entry6',
                     'fixed36-silent', 'fixed36-cs1', 'fixed36-entry6',
                     'fixed7-cs1', 'fixed7-entry6',
                     'default-cs5', 'fixed36-cs5', 'fixed7-cs5',
                     'default-cs2', 'fixed36-cs2', 'fixed7-cs2'])
def opening_run(request, tmp_path_factory):
    """Use the existing synthetic bridge peer and whole-session replay harness."""
    tmp_path = tmp_path_factory.mktemp(request.node.name)
    with pytest.MonkeyPatch.context() as monkeypatch:
        fixed, entry = request.param
        # An odd early exit pins callsign alternation across the opening edge.
        first_heard = 17 if fixed is None else min(18, fixed - 1)
        cycles = first_heard if fixed is None and entry in (0, 6) else (fixed or 36)
        entries = [None] * cycles + [0, 6]
        if entry is not None:
            entries[first_heard - 1] = entry
            if fixed is not None:
                # Even a confirmed grant must not truncate an explicit fixed
                # opening. The summary must report the FIRST heard cycle.
                entries[first_heard] = entry
        _bridge_peer(tmp_path, entries)
        keyed = _keyed(monkeypatch)
        waves, reads, events = [], [], []
        key, read = onair.RadioTx._tx_p2, robust.Bridge.read

        def capture(tx, audio, what, *, swapped):
            events.append(('key', tx.slot))
            key(tx, audio, what, swapped=swapped)
            assert not tx.refused
            leveled = levels.at_drive(audio, tx._psk_drive)
            trim = int(np.flatnonzero(abs(leveled) > .02 * max(abs(leveled)))[0])
            reference = tx.tx_audio_start - trim + pactor2.pulse_lead()
            waves.append((tx.slot, tx.raster.boundary(tx.slot), reference, audio.copy(), what))

        def observed(bridge, audio, origin, boundary, slot):
            result = read(bridge, audio, origin, boundary, slot)
            reads.append(bridge.heard[-1])  # Keep the window metadata added by the caller.
            events.append(('read', slot))
            events.append(('window', slot, origin, len(audio), boundary))
            return result

        monkeypatch.setattr(onair.RadioTx, '_tx_p2', capture)
        monkeypatch.setattr(robust.Bridge, 'read', observed)
        flags = [] if fixed is None else ['--robust-p2-opening-cycles', str(fixed)]
        log = _air(tmp_path, '--after-robust', 'p2', *flags)
        yield cycles, entry, first_heard, waves, reads, events, keyed, log


def test_opening_count_cadence_and_samples(opening_run):
    """36 and alternation: one stock sample, seg-0080, Kiwi 09-26 (citation above).

Explicit fixed mode ignores even a confirmed mid-run entry 6; the default
stops on the first CS1 or entry 6 read, before keying another opening, with
36 as the silent cap.
"""
    cycles, entry, first_heard, waves, reads, events, keyed, log = opening_run
    openings = [w for w in waves if w[4].startswith('P2 ROBUST OPENING')]
    assert len(openings) == cycles, log
    assert [w[0] for w in openings] == list(range(1, cycles + 1))
    assert onair.K9_OPENING_CYCLES == 36
    assert pactor2.K9_OPENING_PERIOD_S == 1.25
    assert np.diff([w[2] for w in openings]).tolist() == [round(1.25 * FS)] * (cycles - 1)
    expected = [pactor2.k9_opening(swapped=swapped) for swapped in (False, True)]
    for n, (slot, boundary, reference, audio, _) in enumerate(openings):
        assert boundary == slot * SLOT
        assert reference == boundary + round(.01875 * FS)
        np.testing.assert_array_equal(audio, expected[n % 2])
    assert [r['slot'] for r in reads[:cycles]] == list(range(1, cycles + 1))
    for slot in range(1, cycles + 1):
        assert events.index(('key', slot)) < events.index(('read', slot)) < events.index(('key', slot + 1))
    if entry is not None:
        heard = reads[first_heard - 1]
        assert (heard['form'], heard['entry']) == ('P2', entry)
        if entry in (1, 4):
            name = {1: 'CS2', 4: 'CS5'}[entry]
            assert heard['name'] == name
            assert f'[robust bridge] slot {first_heard}: P2 {name} (entry {entry}) ' in log


def test_read_windows_match_delivered_audio_and_log(opening_run):
    cycles, entry, first_heard, waves, reads, events, keyed, log = opening_run
    windows = [event[1:] for event in events if event[0] == 'window']
    assert len(windows) == len(reads) > 0
    for row, (slot, origin, samples, boundary) in zip(reads, windows):
        assert row['slot'] == slot
        assert row['window_start_ms'] == pytest.approx((origin - boundary) * 1000 / FS)
        assert row['window_end_ms'] == pytest.approx((origin + samples - boundary) * 1000 / FS)
        line = next(line for line in log.splitlines() if f'[robust bridge] slot {slot}:' in line)
        assert f"window=B+{row['window_start_ms']:.2f}..{row['window_end_ms']:.2f}ms" in line


def test_callsign_then_entry6_then_p3_follow_the_opening(opening_run):
    cycles, entry, first_heard, waves, reads, events, keyed, log = opening_run
    calls = [w for w in waves if w[4].startswith('P2 ROBUST BRIDGE')]
    assert [w[0] for w in calls] == [cycles + 1, cycles + 2], log
    bridge = robust.Bridge('W9SSJ', 0)
    path = pactor2.PATHS[1]
    field = pactor2.build_field(placement.field_info(bridge.payload, 14, 0x19), path)
    for slot, _, _, audio, what in calls:
        np.testing.assert_array_equal(audio, pactor2.data_burst(
            field, path, swapped=bool((slot - 1) % 2), k=bridge.marker))
        assert 'counter=1' in what
    assert [(r['slot'], r['form'], r['entry']) for r in reads[-2:]] == [
        (cycles + 1, 'P2', 0), (cycles + 2, 'P2', 6)]
    p3 = [(slot, what) for slot, what, _ in keyed if what.startswith('SL1 ENTRY')]
    assert p3 and p3[0][0] == cycles + 3, log
    assert 'status=0x1a' in p3[0][1]
    assert 'FORCED P3 ENTRY' not in log
    assert '** P3 ENTRY (entry 6) to K7ABC **' in log


def test_opening_end_log_reports_keyed_and_first_heard_cycles(opening_run):
    """One summary, one-based first-heard cycles; later callsign replies excluded."""
    cycles, entry, first_heard, waves, reads, events, keyed, log = opening_run
    lines = [line.strip() for line in log.splitlines() if '[robust opening]' in line]
    assert len(lines) == 1, log
    assert re.fullmatch(
        rf'\[robust opening\] cycles={cycles} '
        rf'cs1_cycle={first_heard if entry == 0 else "none"} '
        rf'entry6_cycle={first_heard if entry == 6 else "none"} '
        rf'cs5_cycle={first_heard if entry == 4 else "none"} '
        rf'cs2_cycle={first_heard if entry == 1 else "none"}', lines[0]), lines[0]


@pytest.mark.parametrize('fixed', [False, True], ids=['next-callsign', 'next-opening'])
@pytest.mark.parametrize('terminal', ['pending', 'unlinked'])
def test_terminal_during_opening_read_stops_before_next_key(tmp_path, monkeypatch,
                                                          fixed, terminal):
    """Terminal intent arriving in a read admits neither kind of next key."""
    _bridge_peer(tmp_path, [0, 6])
    events = []
    run, read, key = onair._run_robust_bridge, robust.Bridge.read, onair.RadioTx._tx

    def stopped_run(args, bridge, live, raster, tx, host, sessrx, outdir):
        def stopped_read(bridge, *args):
            result = read(bridge, *args)
            events.append(('read', tx.slot))
            if terminal == 'pending':
                host.arq._qrt_pending = True
                assert host.arq.terminal_pending
                assert host.arq.robust_setup
            else:
                host.arq.on_host_abort()
                assert host.arq.state not in onair.LINKED
                assert not host.arq.terminal_pending
            return result

        monkeypatch.setattr(robust.Bridge, 'read', stopped_read)
        return run(args, bridge, live, raster, tx, host, sessrx, outdir)

    def observed_key(tx, audio, what, *args, **kwargs):
        events.append(('key', tx.slot))
        return key(tx, audio, what, *args, **kwargs)

    monkeypatch.setattr(onair, '_run_robust_bridge', stopped_run)
    monkeypatch.setattr(onair.RadioTx, '_tx', observed_key)
    flags = ['--robust-p2-opening-cycles', '36'] if fixed else []
    log = _air(tmp_path, '--after-robust', 'p2', *flags)
    assert events == [('key', 0), ('key', 1), ('read', 1)], log
    lines = [line.strip() for line in log.splitlines() if '[robust opening]' in line]
    assert lines == ['[robust opening] cycles=1 cs1_cycle=1 entry6_cycle=none cs5_cycle=none cs2_cycle=none'], log


def test_refused_first_opening_still_logs_zero_cycles(tmp_path, monkeypatch):
    _bridge_peer(tmp_path, [None])
    keyed = _keyed(monkeypatch)
    attempts = []

    def refuse(tx, audio, what, *, swapped):
        attempts.append((tx.slot, what))
        tx.refused = True

    monkeypatch.setattr(onair.RadioTx, '_tx_p2', refuse)
    log = _air(tmp_path, '--after-robust', 'p2')
    assert attempts == [(1, 'P2 ROBUST OPENING k9 countdown')], log
    assert [slot for slot, _, _ in keyed] == [0], log
    lines = [line.strip() for line in log.splitlines() if '[robust opening]' in line]
    assert lines == ['[robust opening] cycles=0 cs1_cycle=none entry6_cycle=none cs5_cycle=none cs2_cycle=none'], log


@pytest.mark.parametrize('entry,name', [(4, 'CS5')], ids=['cs5'])
def test_observation_keeps_keying_the_current_callsign_packet(tmp_path, monkeypatch, entry, name):
    _bridge_peer(tmp_path, [entry] * 4)
    keyed = _keyed(monkeypatch)
    waves = []
    key = onair.RadioTx._tx_p2

    def capture(tx, audio, what, *, swapped):
        waves.append(audio.copy())
        return key(tx, audio, what, swapped=swapped)

    monkeypatch.setattr(onair.RadioTx, '_tx_p2', capture)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-opening', 'none',
               '--robust-p2-max', '4')
    assert len(waves) == 4, log
    # The first CS5 repeats the callsign packet at level 1 (81e96c2d1, KB3PCY
    # 20 m 12-19 17:02Z); every later CS5 keys that level-1 packet again.
    assert log.count('bridge CS5 -> callsign packet repeats at level 1') == 1, log
    bridge = robust.Bridge('W9SSJ', 0)
    level2 = pactor2.build_field(placement.field_info(bridge.payload, 14, 0x19), pactor2.PATHS[1])
    expected = [pactor2.data_burst(level2, pactor2.PATHS[1], swapped=False, k=bridge.marker)]
    assert bridge.drop()
    level1 = pactor2.build_field(bridge.payload + bytes([bridge.status]), bridge.path)
    expected += [pactor2.data_burst(level1, bridge.path, swapped=bool(n % 2), k=bridge.marker)
                 for n in range(1, 4)]
    for n, audio in enumerate(waves):
        np.testing.assert_array_equal(audio, expected[n])
        assert f'[robust bridge] slot {n + 1}: P2 {name} (entry {entry}) ' in log
    assert not any('SL1 ENTRY' in what for _, what, _ in keyed)
    assert 'K7ABC answered 4 of 4 callsign packets with P2 CS5 (entry 4), asking for it slower' in log


def test_cs2_takes_callsign_packet_into_native_p2(tmp_path, monkeypatch):
    _bridge_peer(tmp_path, [1] * 4)
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-opening', 'none',
               '--robust-p2-max', '4')
    bridge_keys = [(slot, what) for slot, what, _ in keyed
                   if 'P2 ROBUST BRIDGE counter=1' in what]
    assert len(bridge_keys) == 1 and bridge_keys[0][0] == 1, log
    assert '[robust bridge] slot 1: P2 CS2 (entry 1) ' in log
    assert any(slot == 2 and what.startswith('P2 ') and ' pkt ' in what
               for slot, what, _ in keyed), log
    assert not any('SL1 ENTRY' in what for _, what, _ in keyed)
    assert 'robust setup ended' not in log
