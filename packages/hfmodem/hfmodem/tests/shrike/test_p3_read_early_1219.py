# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-19 15:42Z: 31 short SL3 reads landed after their key.

The pre-key read declined on its own gate and the previous-window re-read
took each packet one cycle late, so every packet drew a second copy.
"""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, placement, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike import test_p3_long_changeover_short_answer_1121 as tape
from hfmodem.tests.shrike.test_p3_irs_sl3_ack_1003 import crop, receiver, stage_sl3
from hfmodem.tests.shrike.test_p3_reply_placement import irs_grid


def gate(s, allowance_ms, owed_ms):
    """A key `allowance_ms` past the read, `owed_ms` of tick and render owed."""
    peer = s.host.peer
    peer.live = SimpleNamespace(transmit=True, clamp_late=lambda at: max(0, -at))
    peer.raster = irs_grid(anchor=s.rx._p3_row0 + 60000 - 4320)
    peer.slot = 204
    peer.key_instant = lambda *_: round(allowance_ms * 48)
    peer.still_owed_n = lambda: round(owed_ms * 48)


def test_a_declined_prekey_read_says_why(capsys):
    """Unprepared on an SL2 link the speculative read also holds the SL2 and
    SL1 reserves behind it."""
    audio, p = crop(201)
    s = receiver(p['row'])
    gate(s, 18., 10.)
    onair._scan_frame(s.rx, audio, p['origin'], tracked_only=True)
    assert ("SL3 pre-key read declined: 23.2 ms past the DAC's notice with "
            "31.24 ms reserved, 4.0 ms owed; SL3 not prepared") in capsys.readouterr().out


def test_a_declined_prepared_read_says_it_was_prepared(capsys):
    audio, p = crop(201)
    s = receiver(p['row'])
    stage_sl3(s, audio, p['origin'])
    gate(s, 8., 0.)
    onair._scan_frame(s.rx, audio, p['origin'], tracked_only=True)
    assert ("SL3 pre-key read declined: 4.0 ms past the DAC's notice with "
            "6.00 ms reserved, 0.0 ms owed; SL3 prepared") in capsys.readouterr().out


def test_an_established_sl3_read_says_why(capsys):
    """The 15:42Z reads: SL3 established, no level asked for, the fixed
    wideband reserve behind 7 ms of tick and render."""
    audio, p = crop(201)
    s = receiver(p['row'], level=3, requested=False)
    gate(s, 24., 13.)
    onair._scan_frame(s.rx, audio, p['origin'], tracked_only=True)
    assert ("SL3 pre-key read declined: 1.5 ms past the DAC's notice with "
            "12.52 ms reserved, 7.0 ms owed; SL3 not prepared") in capsys.readouterr().out
    assert not s.packets


SL3_SPAN = rxfront._packet_span(rxfront._frame_span(placement.SPEED_PATHS[3]))


class Slices:
    """The hold listener's input, keeping where each read ended."""
    transmit = True

    def __init__(self, audio, origin):
        self.audio, self.origin, self.pos, self.reads = audio, origin, origin, []

    def read(self, n):
        piece = self.audio[self.pos - self.origin:self.pos - self.origin + n]
        self.pos += len(piece)
        self.reads.append(self.pos)
        return piece


def established(row):
    s = receiver(row, level=3, requested=False)
    s.rx._p3_presence_form = (s.host.arq._link_generation, 3)
    return s


def test_the_listener_reads_an_established_sl3_body_a_symbol_short(capsys):
    """Behind 7 ms owed the unstaged reserve declines (above); read inside
    the window, the body is in hand and only its answer is left to fit."""
    audio, p = crop(201)
    s = established(p['row'])
    live = Slices(audio, p['origin'])
    held = onair._listen_until_answer(live, len(audio), s.host, s.rx, 0)
    assert p['row'] + SL3_SPAN - rxfront.SPS in live.reads
    key, read = s.rx._p3_sl3_read
    assert key[0] == p['row'] and read is not None
    gate(s, 24., 13.)
    onair._scan_frame(s.rx, held, p['origin'], tracked_only=True)
    out = capsys.readouterr().out
    assert '(wideband early)' in out and 'declined' not in out
    whole = established(p['row'])
    gate(whole, 40., 0.)
    onair._scan_frame(whole.rx, audio, p['origin'], tracked_only=True)
    assert [ev.packet for ev in s.packets] == [ev.packet for ev in whole.packets]
    assert s.packets[0].packet[:2] == (3, 0x23) and s.packets[0].packet[3]
    assert s.rx.sync.packet_level == 3 and s.rx._p3_delivered_at == p['row']


def test_an_established_staged_sl3_reads_on_the_staged_reserve(capsys):
    audio, p = crop(201)
    s = established(p['row'])
    stage_sl3(s, audio, p['origin'])
    assert s.rx._p3_early_sl3 is not None and s.rx._p3_sl3_read is None
    gate(s, 24., 13.)
    onair._scan_frame(s.rx, audio, p['origin'], tracked_only=True)
    out = capsys.readouterr().out
    assert '(wideband pre-key)' in out and 'declined' not in out
    assert s.packets[0].packet[:2] == (3, 0x23) and s.packets[0].packet[3]


def test_an_early_read_commits_nothing():
    audio, p = crop(201)
    s = established(p['row'])
    stage_sl3(s, audio, p['origin'])
    key, prepared = s.rx._p3_early_sl3
    short = audio[:p['row'] + SL3_SPAN - rxfront.SPS - p['origin']]
    corrected = s.rx._corrected(short[key[1] - p['origin']:])
    done, values = prepared.done.copy(), {t: v.copy() for t, v in prepared.values.items()}
    sync = s.rx.sync
    before = (sync.tracked, sync.rotation, sync.misses)
    ev, _ = sync.wideband_packet_early(corrected, key[0] - key[1], prepared=prepared)
    assert ev.packet[3]
    np.testing.assert_array_equal(prepared.done, done)
    for tone, v in values.items():
        np.testing.assert_array_equal(prepared.values[tone], v)
    assert (sync.tracked, sync.rotation, sync.misses) == before


CAPTURE = 'onair-20261219T154229461797Z-f7a44d53-496a-45c8-8937-d07f46f80541'
# Our changeovers on the tape: keyed slot and logged audio start.
TURNS = {24: (43, 2612213), 41: (60, 3661006), 94: (184, 11216234)}
# TX[24]'s answer, a CS4, stood this far behind the changeover's end.
TX24_DELAY = 6774


def _read(path, start, stop):
    flac = next(evidence.require_input(
        evidence.OPERATOR_DATA / 'captures' / CAPTURE).glob('stream-*.flac'))
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(start / onair.FS), '-i', str(flac),
         '-t', str((stop - start) / onair.FS), '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f4')
    assert audio.size == stop - start
    return audio


@pytest.fixture
def turn(tmp_path, monkeypatch):
    monkeypatch.setattr(tape, 'wav', SimpleNamespace(read=_read))
    monkeypatch.setattr(tape, 'evidence', SimpleNamespace(
        OPERATOR_DATA=evidence.OPERATOR_DATA, require_input=lambda path: None))

    def keyed(tx_id):
        monkeypatch.setitem(tape.ARMS, tx_id, (CAPTURE, *TURNS[tx_id], -12.6, False))
        return tape.scene(tmp_path, tx_id)
    return keyed


def listen(s, tx, live, g, slot):
    """The hold listener behind our changeover, as the hold loop runs it:
    where the first packet was enqueued, the window's close, and what was
    rendered in front of the enqueue."""
    nxt = g.next_slot(slot)
    tx.aim(g, nxt)
    tx.prepare_p3_breakin()
    s.rx.new_cycle()
    s.host.arq.begin_receive_opportunity()
    until = s.rx.control_collect_until(
        tx.key_instant(g, nxt) - onair._prekey_lead(live, tape.SETTLE_N), live.pos, g)
    keyed, renders = [], []
    send, render = tx._tx, placement.link_packet
    tx._tx = lambda *a, **k: (keyed.append(live.pos), send(*a, **k))[1]
    placement.link_packet = lambda *a, **k: (keyed or renders.append(a[0]), render(*a, **k))[1]
    try:
        s.rx._p3_ahead = {}
        whole = onair._listen_until_answer(
            live, until - live.pos, s.host, s.rx, 0,
            ahead=lambda a, o: onair._read_ahead(s.rx, g, a, o))
        if not s.rx.cs_seen:
            onair._read_held_window(live, g, tx, s.rx, nxt, whole, live.pos - whole.size)
    finally:
        tx._tx, placement.link_packet = send, render
    return keyed[0], until, renders


def test_a_changeover_answer_teaches_the_link_its_delay(turn):
    s, tx, live, g, slot, _ = turn(24)
    keyed, until, _ = listen(s, tx, live, g, slot)
    assert keyed >= until
    assert s.rx._p3_turn_delay == (s.host.arq._link_generation, TX24_DELAY)


@pytest.mark.parametrize('tx_id, word', [(41, 'ACK'), (94, 'SPEED-UP')])
def test_the_learned_answer_keys_the_turn_inside_the_window(turn, tx_id, word):
    """TX[24]'s delay reads TX[41]'s ACK and TX[94]'s CS4 on the tracked
    reach as their audio arrives, the word the closed window's cold read
    takes, and the first packet goes out from a render made behind the
    changeover."""
    words = []
    for learned in (False, True):
        s, tx, live, g, slot, _ = turn(tx_id)
        if learned:
            s.rx._p3_turn_delay = (s.host.arq._link_generation, TX24_DELAY)
        keyed, until, renders = listen(s, tx, live, g, slot)
        words.append([(ev.cs, round(ev.t * onair.FS)) for ev in s.events if ev.kind == "cs"])
        assert not renders
        assert (until - keyed >= 30 * 48) if learned else keyed >= until
    assert words[0] == words[1] and spec.CS_NAMES[words[0][0][0]] == word


def test_a_missed_learned_read_acquires_nothing(turn, monkeypatch):
    """A learned instant the answer is not at reads there and stops: the
    acquisition's reserve stays with the cold read behind it."""
    s, tx, live, g, slot, _ = turn(41)
    acquired = []
    monkeypatch.setattr(s.rx, '_acquire_answer', lambda *a: acquired.append(a))
    monkeypatch.setattr(s.rx, '_p3_aimed', lambda *a: acquired.append(a) or (False, None))
    emitted_end = g._p3_keyed_reply[2]
    seg = live.audio[emitted_end:emitted_end + round(.38 * onair.FS)]
    assert s.rx._p3_answer_at is None
    assert s.rx._p3_cs(seg, 2000, seg_start=emitted_end, tracked=True) is None
    assert not acquired


def test_a_late_key_reads_no_body_early():
    audio, p = crop(201)
    s = established(p['row'])
    gate(s, 0., 0.)
    onair._listen_until_answer(Slices(audio, p['origin']), len(audio), s.host, s.rx, 0)
    assert s.rx._p3_sl3_read is None


@pytest.mark.parametrize('arm', ['1544-tx19', '0522-tx19'])
def test_a_long_cycle_turns_first_packet_is_rendered_short(tmp_path, arm):
    """Answered on a long-cycle link (a CS4 at WS8EOC 11-21 15:44Z, a REQ at
    K4SPB 05:22Z), the turn's first packet is cut for the short cycle the
    answer returns to, and goes out from the render made behind the
    changeover."""
    s, tx, live, g, slot, _ = tape.scene(tmp_path, arm)
    assert s.host.arq.cycle_long
    s.host.arq.on_host_data(bytes(range(32, 127)) * 4)
    tx.prepare_p3_breakin()
    keyed, renders = [], []
    send, render = tx._tx, placement.link_packet
    tx._tx = lambda *a, **k: (keyed.append(live.pos), send(*a, **k))[1]
    placement.link_packet = lambda *a, **k: (keyed or renders.append(a[0]), render(*a, **k))[1]
    try:
        tape.answer_window(s, tx, live, g, slot)
    finally:
        tx._tx, placement.link_packet = send, render
    assert keyed and not renders
