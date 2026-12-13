# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A long-cycle reply holds where its first ACK keyed.

As IRS the first long ACK keys on the short answer's comb two slots on, about
3390 ms past the packet, and is heard. The second used to move onto a fixed
3402.25 ms aim, and VE3KPG and K4SPB never heard us again: 11-21 041912Z,
051357Z, 050620Z and 104627Z each repeated a long packet 11 or more times and
the mail session failed. Where the reply stayed put, K4SPB took 4 of 4
(052228Z) and VE3KPG 12 of 13 (11-16 220252Z).

The tape scenes take each arm's long packets and its first long ACK off its
transcript (`[p3] frame @`, `[ack] P3 key-dataend`, `[ack] P3 pulse centers`)
and drive them through `_p3_place_reply` and the keyed control, in the order
the hold loop meets them: the comb is placed on the packet before, the packet
the reply answers decodes, and the reply keys on the placed comb.
"""
import re

import pytest

from hfmodem.shrike import arq, onair, p3frame, placement, rxfront
from hfmodem.shrike.p3trial import CYCLE
from hfmodem.tests import evidence
from hfmodem.tests.shrike import p3_reply_support
from hfmodem.tests.shrike.onair_support import _Bench
from hfmodem.tests.shrike.p3_reply_support import mail_link
from hfmodem.tests.shrike.test_p3_reply_placement import key_ack

FS = onair.FS
LONG_CYCLE = 3 * CYCLE
MS = FS / 1000
HELD_MS = 1.5


def arm_log(arm):
    logs = sorted(evidence.optional_path('data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88').glob(f'onair-*/pactor-*-{arm}--*.log'))
    if not logs:
        evidence.require_input(evidence.optional_path('data/evidence/dd5ace9e018dbd62336cbe039916ad7c817d0e9bc9934f70d67f3ff75544da88') / f'pactor-*-{arm}--*.log')
    return logs[0]


def long_runs(arm, lo, hi):
    """The arm's long-cycle controls on lines lo..hi, split into runs of
    consecutive long cycles: line, the packet answered (the last long one
    read before it), the leading pulse past that reading and, as logged,
    past the peer's raster."""
    packet, rows, row = None, [], None
    for line, text in enumerate(arm_log(arm).read_text(errors='replace').splitlines(), 1):
        if m := re.search(r'\[traffic\] RX P3 SL(\d) DATA long/.*status=0x([0-9a-f]+)', text):
            packet = [int(m[1]), int(m[2], 16), b'']
        elif (m := re.search(r'\[traffic\] RX payload \d+B hex=([0-9a-f]*)', text)) and packet:
            packet[2] = bytes.fromhex(m[1])
        elif re.search(r'  TX\[\d+\] CS\d ', text):
            row = dict(line=line, packet=packet and tuple(packet)) if lo <= line <= hi else None
        elif row is not None and 'ref' not in row and (
                m := re.search(r'P3 key-dataend .*\(CRC frame @ (\d+)(?:; raster @ (\d+))?', text)):
            row['ref'], row['raster'] = int(m[1]), int(m[2] or m[1])
        elif row is not None and 'ref' in row and (
                m := re.search(r'P3 pulse centers ch5=(\d+) ch12=(\d+)', text)):
            pulse = min(int(m[1]), int(m[2]))
            row['gap'], row['logged'] = pulse - row['ref'], (pulse - row['raster']) / MS
            if 3 * FS < row['gap'] < 3.5 * FS and row['packet']:
                rows.append(row)
            row = None
    runs = []
    for row in rows:
        if runs:
            step = row['ref'] - runs[-1][-1]['ref']
            cycles = round(step / LONG_CYCLE)
            if 1 <= cycles <= 2 and abs(step - cycles * LONG_CYCLE) < .05 * FS:
                runs[-1].append(row)
                continue
        runs.append([row])
    return runs


def replay(rows, directory, monkeypatch, offset_ms=0.0, raw=False):
    """Each row's leading pulse, ms past the peer's raster at the packet it
    answered (the reading itself alternates 120 samples between decoder
    positions, which is not the peer moving), or past the reading if `raw`."""
    seconds = 60 + (rows[-1]['ref'] - rows[0]['ref']) / FS
    monkeypatch.setattr(p3_reply_support, '_Bench', lambda **_: _Bench(seconds=seconds))
    directory.mkdir()
    s, tx, live, grid, origin, index = mail_link(directory)
    tx.p3_control_instant, tx.p3_control_waveform = 'raster', 'current'
    tx.p3_long_answer_n = round((onair.P3_LONG_ANSWER_S * 1e3 + offset_ms) * MS)
    lead = tx._p3_control_lead(arq.CS_ACK)
    shift = origin + (index + 1) * CYCLE - rows[0]['ref']
    grid.regear(True)
    keyed = []
    for k, row in enumerate(rows):
        phase = row['ref'] + shift
        level, status, payload = row['packet']
        width = (rxfront._packet_span(rxfront._frame_span(placement.LONG_PATHS[level]))
                 + p3frame.DATA_OFFSET * rxfront.SPS + round(row.get('longer_ms', 0) * MS))
        slot = round((phase + rows[0]['gap'] - lead - grid.anchor) / CYCLE)
        if not k:
            # The comb the short answers left, two slots on; the top of the
            # cycle before the first long packet decodes.
            grid.anchor += phase + row['gap'] - lead - grid.boundary(slot)
        tx.aim(grid, slot)
        slot = onair._p3_place_reply(grid, tx, slot)
        grid.cycles = round((phase + width + 4320 - grid.anchor) / CYCLE)
        grid.note_p3_packet(phase, width, LONG_CYCLE, swapped=None,
                            identity=(False, level, status, payload))
        assert key_ack(tx, grid, slot) is None and not tx.refused
        keyed.append((tx.tx_audio_start + min(tx.tx_pulse_offsets)
                      - (phase if raw else grid.p3_reply_phase())) / MS)
    return keyed


def replayed(arm, lo, hi, tmp_path, monkeypatch):
    runs = long_runs(arm, lo, hi)
    assert runs, arm
    out = []
    for n, rows in enumerate(runs):
        with monkeypatch.context() as patch:
            out.append([(row['line'], row['logged'], at) for row, at in
                        zip(rows, replay(rows, tmp_path / str(n), patch))])
    return out


@pytest.mark.parametrize('arm,first,second', [
    ('20261121T041912Z', 466, 489),     # VE3KPG, 11 unheard after it
    ('20261121T051357Z', 351, 375),     # K4SPB, 18 unheard
    ('20261121T050620Z', 397, 421),     # VE3KPG, 16 unheard
    ('20261121T104627Z', 420, 443),     # VE3KPG, 13 unheard (flown at long:-15)
])
def test_the_second_long_ack_keys_where_the_first_did(arm, first, second, tmp_path, monkeypatch):
    (run,) = replayed(arm, first, second, tmp_path, monkeypatch)
    assert [line for line, _, _ in run] == [first, second]
    (_, logged, at0), (_, _, at1) = run
    assert abs(at0 - logged) <= HELD_MS
    assert abs(at1 - at0) <= HELD_MS, run


def test_k4spb_052228_long_acks_are_unchanged(tmp_path, monkeypatch):
    """Flown at long:-7, which sat its long ACKs at 3393 ms, and all 4 were heard."""
    (run,) = replayed('20261121T052228Z', 320, 398, tmp_path, monkeypatch)
    assert [line for line, _, _ in run] == [320, 344, 367, 398]
    assert all(abs(at - logged) <= HELD_MS for _, logged, at in run), run


def test_ws8eoc_154425_long_acks_stay_where_it_heard_them(tmp_path, monkeypatch):
    """WS8EOC heard every long ACK of this arm, 3397.7-3401.2 ms."""
    runs = replayed('20261121T154425Z', 253, 1447, tmp_path, monkeypatch)
    for run in runs:
        logged = [ms for _, ms, _ in run]
        for _, _, at in run:
            assert abs(at - run[0][2]) <= HELD_MS, run
            assert min(logged) - HELD_MS <= at <= max(logged) + HELD_MS, run


def test_ve3kpg_1116_never_moves_off_its_first_long_ack(tmp_path, monkeypatch):
    """First heard at 3397 ms and held there; 12 of 13 heard."""
    runs = replayed('20261116T220252Z', 553, 1600, tmp_path, monkeypatch)
    assert runs[0][0][0] == 553 and abs(runs[0][0][2] - 3397.3) <= HELD_MS
    for run in runs:
        assert all(abs(at - run[0][2]) <= HELD_MS for _, _, at in run), run


@pytest.mark.parametrize('arm,first,second,seat', [
    ('20261108T192041Z', 310, 335, 3386.3),    # WS8EOC
    ('20261117T020317Z', 416, 439, 3403.4),    # K4MSU, 6 or more repeats after the move
])
def test_a_long_reply_is_held_on_its_seat(arm, first, second, seat, tmp_path, monkeypatch):
    (run,) = replayed(arm, first, second, tmp_path, monkeypatch)
    assert [line for line, _, _ in run] == [first, second]
    assert all(abs(at - seat) <= HELD_MS for _, _, at in run), run


@pytest.mark.parametrize('arm,lines,offset_ms', [
    ('20261121T052228Z', (320, 344, 367, 398), -7.0),
    ('20261121T104627Z', (420, 443), -15.0),
])
def test_the_flown_long_offset_moves_every_long_ack_with_no_jump(arm, lines, offset_ms,
                                                                tmp_path, monkeypatch):
    (rows,) = long_runs(arm, lines[0], lines[-1])
    assert [row['line'] for row in rows] == list(lines)
    keyed = replay(rows, tmp_path / 'r', monkeypatch, offset_ms=offset_ms)
    assert abs(keyed[0] - rows[0]['logged'] - offset_ms) <= HELD_MS, keyed
    assert all(abs(at - keyed[0]) <= HELD_MS for at in keyed), keyed


# Synthetic long cycles: a peer on a steady raster.

def synthetic(n, step_ms=0.0, at=None, **row):
    """n long packets on a steady raster, stepped `step_ms` from packet `at` on."""
    return [dict(line=k, ref=10 * FS + k * LONG_CYCLE
                 + (round(step_ms * MS) if at is not None and k >= at else 0),
                 gap=round(3390 * MS), packet=(1, k % 4, bytes([k])),
                 **(row if k == at else {})) for k in range(n)]


def test_the_offset_flag_moves_every_long_reply_from_the_first(tmp_path, monkeypatch):
    held = replay(synthetic(4), tmp_path / 'held', monkeypatch)
    moved = replay(synthetic(4), tmp_path / 'moved', monkeypatch, offset_ms=-5.0)
    assert all(abs(at - 3390) <= .1 for at in held), held
    assert all(abs(at - h + 5) <= .1 for at, h in zip(moved, held)), (held, moved)


def test_a_clamped_reply_returns_to_its_seat(tmp_path, monkeypatch):
    """A packet 36 ms longer, still clear of its own answer's carrier, binds
    the PTT clearance of the reply placed on it; the next keys back on the
    seat, not on the clamped instant."""
    keyed = replay(synthetic(4, at=1, longer_ms=36.0), tmp_path / 'r', monkeypatch)
    assert keyed[2] - keyed[0] > 3, keyed
    assert [round(at - 3390, 1) for at in (keyed[0], keyed[1], keyed[3])] == [0, 0, 0], keyed


def test_a_peer_step_is_followed_a_millisecond_a_cycle_to_the_end(tmp_path, monkeypatch):
    keyed = replay(synthetic(24, step_ms=12.0, at=2), tmp_path / 'r', monkeypatch, raw=True)
    pulses = [at + 12.0 * (k >= 2) for k, at in enumerate(keyed)]
    assert all(abs(b - a) <= 1.05 for a, b in zip(pulses, pulses[1:])), pulses
    assert abs(keyed[-1] - 3390) <= .5, keyed
