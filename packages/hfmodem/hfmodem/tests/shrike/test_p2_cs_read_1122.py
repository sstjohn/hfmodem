# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Stock PACTOR-2 control signals, read where and as stock sends them.

WHERE. HB9AK's SL3 keyboard QSO (`hb9ak_055246_c1500.wav`),
heard by a third station, puts every answer's phase reference 892.15 ms behind
the packet's (n=26, IQR 0.3 ms). By the triangle inequality that bounds the
stock IRS turnaround, and the ISS sees the answer that plus the round trip.
Our ISS read 880 ms +/- 2.5 ms, so neither the tape's own pair nor the same
pair 20 ms further apart was read; and our IRS answered wherever the raster
left it rather than 892 ms past the packet it answers.

HOW. Three stock answers carry slicing errors: HB9AK at 15.58 s (one of
twenty) and WS8EOC on 2026-11-21 15:39Z, slots 7 and 14, with 21 Hz of offset
on them. Both carriers send the same twenty bits, so the forty soft bits read
coherently absorb that; noise, data and a PACTOR-1 burst on the same tones
must not reach the same acceptance.

Fixtures are excerpts of the two tapes at 48 kHz: `start` is the excerpt's
first sample in its source, `at` the answer's phase reference in the excerpt.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p2rx, pactor1, pactor2, spec
from hfmodem.shrike.arq import IRS, ISS, State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol

from . import test_p2session
from .recorded_pcm import recorded_pcm

FS = onair.FS
SLOT_N = round(spec.CYCLE_SHORT_S * FS)

CYCLE = dict(file="hb9ak-055246-p2-cycle-14s.wav", sha256=(
    "e6b6b4c474368154e1e2ff9fff53d3bf800b9b175f81fc14bb0de5a88afa2176"),
    start=683040, word=1, swapped=True)
"""HB9AK's packet at 14.33 s and its CS2, read at zero errors about 892 ms behind
(the tape's median is 892.15 ms)."""

ANSWERS = {
    "hb9ak-15s": dict(file="hb9ak-055246-p2-cs-15s.wav", sha256=(
        "373e0688f169aa6cf348a813fbc55c7fd4c7de46c8de62cbd4e708b7aac19be0"),
        start=786720, at=4215, word=0, swapped=False),
    "ws8eoc-slot7": dict(file="ws8eoc-1121-1539-p2-cs-slot7.wav", sha256=(
        "86d1fb9857f7d1ccea923d42fa355d9f3bc845db4f4ad5ac565389d9c77e2160"),
        start=465993, at=3360, word=0, swapped=True),
    "ws8eoc-slot14": dict(file="ws8eoc-1121-1539-p2-cs-slot14.wav", sha256=(
        "227df603083815bca8595ea783e022a81a1123b8a4e5c1d04940f096eac9da5b"),
        start=885993, at=3302, word=0, swapped=False),
}


def _rendered_lag() -> int:
    """Samples from a burst's phase reference to where `decode_expected_burst` times it."""
    field = bytes.fromhex("0f0f2a3ab44512320f8f87c7c3e31958eb")
    burst = pactor2.data_burst(field, pactor2.PATHS[1])
    audio = np.zeros(2 * FS)
    audio[FS // 2:FS // 2 + burst.size] = burst
    return round(p2rx.decode_expected_burst(audio)[0] * FS) - FS // 2 - pactor2.pulse_lead()


def _frame_phase(audio: np.ndarray) -> int:
    """The decoded packet's phase-reference sample, on our own renderer's clock."""
    got = p2rx.decode_expected_burst(audio)
    assert got is not None, "the stock packet decodes"
    return round(got[0] * FS) - _rendered_lag()


def test_marker_lag_is_our_renderers():
    assert round(p2rx.MARKER_PHASE_LAG_S * FS) == _rendered_lag()


# --------------------------------------------------------------------------- #
# D3: acceptance
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(ANSWERS))
def test_a_stock_answer_with_slicing_errors_is_read(name):
    row = ANSWERS[name]
    got = p2rx.control_signal_at(recorded_pcm(row), row["at"], swapped=row["swapped"])
    assert got is not None and got[0] == row["word"], got


def test_the_words_stay_apart():
    """Every word reads as itself over the ISS's whole cold reach, never as another."""
    reach = onair.P2_COLD_REACH_N
    for index in range(len(spec.CONTROL_SIGNALS)):
        for swapped in (False, True):
            at = FS // 2
            audio = np.zeros(FS + reach[1])
            sig = pactor2.control_signal(index, swapped=swapped)
            audio[at - pactor2.pulse_lead():at - pactor2.pulse_lead() + sig.size] = sig
            for centre in (at + reach[0], at - reach[1], at):
                got = p2rx.control_signal_at(audio, centre, swapped=swapped, reach=reach)
                assert got is not None and got[:2] == (index, 0), (index, swapped, centre, got)
                assert abs(got[2] - at) <= p2rx.CS_SLACK_FRAMES * FS // p2rx.ACQ_RATE


@pytest.mark.parametrize("swapped", [False, True])
def test_entry_reader_decodes_all_words_at_the_prekey_support_limit(swapped):
    nominal = FS // 2
    reach = onair.P2_ENTRY_REACH_N
    at = nominal + reach[1]
    end = at + round(p2rx.CS_ENTRY_READ_AFTER_S * FS)
    for index in range(len(spec.CONTROL_SIGNALS)):
        sig = pactor2.control_signal(index, swapped=swapped)
        audio = np.zeros(at + sig.size)
        start = at - pactor2.pulse_lead()
        audio[start:start + sig.size] = sig
        got = p2rx.control_signal_at(audio[:end], nominal, swapped=swapped, reach=reach,
                                     entry_tail=True)
        assert got == (index, 0, at)


@pytest.mark.parametrize("entry", [False, True], ids=["established", "entry"])
def test_noise_over_the_cold_reach_is_refused(entry):
    rng = np.random.default_rng(5)
    reach = onair.P2_ENTRY_REACH_N if entry else onair.P2_COLD_REACH_N
    centre = FS // 4 + reach[0]
    count = centre + reach[1] + round(p2rx.CS_ENTRY_READ_AFTER_S * FS) if entry else FS
    false = sum(p2rx.control_signal_at(rng.normal(0, 0.2, count), centre,
                                       reach=reach, swapped=bool(k & 1),
                                       entry_tail=entry) is not None
                for k in range(400))
    assert false == 0


def test_a_stock_data_packet_is_not_an_answer():
    """HB9AK's SL3 packet, searched from its reference to the end of its field."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    for swapped in (False, True):
        for at in range(phase, phase + round(.60 * FS), round(.05 * FS)):
            assert p2rx.control_signal_at(audio, at, swapped=swapped,
                                          reach=(0, round(.05 * FS))) is None, (swapped, at)


def test_a_pactor1_control_on_the_same_tones_is_not_a_pactor2_one():
    reach = onair.P2_COLD_REACH_N
    for index in range(4):
        for invert in (False, True):
            sig = pactor1.control_signal(index, invert=invert)
            audio = np.zeros(FS)
            audio[FS // 4:FS // 4 + sig.size] = sig
            for swapped in (False, True):
                got = p2rx.control_signal_at(audio, FS // 4 + reach[0],
                                             swapped=swapped, reach=reach)
                assert got is None, (index, invert, swapped, got)


# --------------------------------------------------------------------------- #
# D2: the ISS reads the answer where it arrives
# --------------------------------------------------------------------------- #

def _delayed(audio: np.ndarray, phase: int, ms: float) -> np.ndarray:
    """The tape with the answer `ms` later: the quiet gap behind the packet repeated."""
    if not ms:
        return audio
    n = round(ms / 1000 * FS)
    cut = phase + round(.855 * FS)
    return np.concatenate([audio[:cut], audio[cut - n:cut], audio[cut:]])


class _Seam(test_p2session._Seam):
    invert = CYCLE["swapped"]
    tr_switch_s = None
    raster = None


def _iss():
    host = PtcHost(peer=_Seam(), mycall="W9SSJ")
    host.arq.on_host_listen(True)
    host.arq.role, host.arq.dxcall = ISS, "HB9AK"
    host.arq._enter_connected()
    host.protocol = Protocol.PACTOR2
    rx = onair._SessionRx(host, tag="TEST")
    rx._entry_p1_reply_extent = lambda raster: None
    rx._entry_repeat_eligible = lambda raster, start: False
    return rx


def _read(rx, audio, phase, slot=1, cycle_n=SLOT_N, end=None):
    """One ISS cycle: our packet keyed at `phase`, its answer read behind it.

    Our packet's audio ends 818 ms past its reference (3.298 s long), and the
    receiver hears nothing for the seam's `tr_switch_s` after that."""
    emitted = phase + round((3.298 if cycle_n > 2 * FS else .818) * FS)
    raster = SimpleNamespace(_p2_keyed_reply=onair._P2KeyedReply(slot, phase, emitted, cycle_n,
                                                               bool(rx.host.peer.invert)),
                             _p3_keyed_reply=None, keyed_slot=slot, sending=True,
                             rx_due_in=lambda *a: None)
    rx.cs_seen = False
    end = phase + cycle_n if end is None else end
    heard = np.array(audio[emitted:end], dtype=float)
    tr = rx.host.peer.tr_switch_s
    if tr:
        heard[:round(tr * FS)] = 0
    return rx.control_signal_in(heard, emitted, raster)[0]


@pytest.mark.parametrize("ms", [0, 20, 40])
def test_the_iss_reads_a_stock_answer_behind_a_round_trip(ms):
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    assert _read(_iss(), _delayed(audio, phase, ms), phase) == CYCLE["word"]


def test_the_iss_holds_the_answer_instant_it_measured_until_it_misses():
    """Read 20 ms out, the next is looked for there; a path that then moves 25 ms
    is reacquired cold in the same cycle."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    assert _read(rx, _delayed(audio, phase, 20), phase) == CYCLE["word"]
    assert _read(rx, _delayed(audio, phase, 20), phase, slot=2) == CYCLE["word"]
    assert _read(rx, _delayed(audio, phase, 45), phase, slot=3) == CYCLE["word"]
    assert _read(rx, _delayed(audio, phase, 45), phase, slot=4) == CYCLE["word"]
    assert _read(rx, _delayed(audio, phase, 45), phase, slot=5) == CYCLE["word"]


def test_warm_answers_track_past_the_cold_boundary():
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    for slot, ms in enumerate(range(40, 89, 8), 1):
        assert _read(rx, _delayed(audio, phase, ms), phase, slot=slot) == CYCLE["word"], ms
        assert rx._p2_answer_excess[1] / FS * 1000 == pytest.approx(ms, abs=3)


@pytest.mark.parametrize("delay, expected", [(65, CYCLE["word"]), (85, None)])
def test_an_established_short_link_reacquires_within_the_entry_reach(delay, expected):
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    assert _read(rx, _delayed(audio, phase, 40), phase) == CYCLE["word"]
    assert _read(rx, _delayed(audio, phase, delay), phase, slot=2) == expected
    assert _read(rx, _delayed(audio, phase, delay), phase, slot=3) == expected


def _nominal(phase: int) -> int:
    return phase + round(pactor2.cs_slot(pactor2.PATHS[0]) * FS)


def test_a_word_at_a_clipped_edge_answers_but_does_not_measure():
    """Learned at +20 ms; the next window ends 5 ms past where a word at +20 is
    read whole, and the answer has moved to +28. The nearest alignment the window
    holds is its clipped edge, 5 ms on: the word is read there and answers, but
    the turnaround does not move to it."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    assert _read(rx, _delayed(audio, phase, 20), phase) == CYCLE["word"]
    learned = rx._p2_answer_excess
    at = _nominal(phase) + learned[1]
    end = at + round(p2rx.CS_READ_AFTER_S * FS) + round(.005 * FS)
    assert _read(rx, _delayed(audio, phase, 28), phase, slot=2, end=end) == CYCLE["word"]
    assert rx._p2_answer_excess == learned


def test_a_window_holding_exactly_the_read_reads_it():
    """A window that ends exactly where the read of a word at the learned
    instant ends holds one alignment of it, and reads it there."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    shifted = _delayed(audio, phase, 20)
    assert _read(rx, shifted, phase) == CYCLE["word"]
    learned = rx._p2_answer_excess
    end = _nominal(phase) + learned[1] + round(p2rx.CS_READ_AFTER_S * FS)
    assert _read(rx, shifted, phase, slot=2, end=end) == CYCLE["word"]
    assert rx._p2_answer_excess == learned


def _answer_at(at: int, n: int, index: int, swapped: bool) -> np.ndarray:
    """`n` samples of quiet band with our own CS's phase reference at `at`."""
    audio = np.random.default_rng(at).normal(0, .01, n)
    cs = pactor2.control_signal(index, swapped=swapped)
    start = at - pactor2.pulse_lead()
    audio[start:start + cs.size] += .3 * cs
    return audio


@pytest.mark.parametrize("long_cycle", [False, True], ids=["short", "long"])
def test_a_learned_answer_outside_the_collected_window_cannot_deafen_the_iss(long_cycle):
    from hfmodem.core.rigs import RIGS
    from .onair_support import _CallbackBench

    profile = RIGS["ftdx10"]
    path = (pactor2.PATHS_LONG if long_cycle else pactor2.PATHS)[0]
    cycle_n = round((spec.CYCLE_LONG_S if long_cycle else spec.CYCLE_SHORT_S) * FS)
    answer_n = round(pactor2.cs_slot(path) * FS)
    emitted_n = round((3.298 if long_cycle else .818) * FS)
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = profile["tr_switch_s"], False
    learned = None
    got = []
    for slot in (1, 2, 3, 4):
        phase = FS // 2 + (slot - 1) * cycle_n
        emitted = phase + emitted_n
        excess = round(.040 * FS) if slot == 1 else 0
        audio = _answer_at(phase + answer_n + excess, phase + cycle_n, 0, False)
        audio[emitted:emitted + round(profile["tr_switch_s"] * FS)] = 0
        live = _CallbackBench(seconds=0, blk=512, lat_in=788, holdback=1300)
        live.LAT = live._lat = 1268
        live.tx_latency_n = round(profile["tx_latency_ms"] * FS / 1000)
        live.audio, live.limit = audio, audio.size
        live.pos, live.now = emitted, emitted + live.lat_in
        raster = SimpleNamespace(
            _p2_keyed_reply=onair._P2KeyedReply(slot, phase, emitted, cycle_n, False),
            _p3_keyed_reply=None, keyed_slot=slot, sending=True,
            rx_due_in=lambda *a: None,
            boundary=lambda _: phase + cycle_n - onair.P2_PHASE_DELAY_N)
        tx = SimpleNamespace(host=rx.host, breakin_due=False)
        key = onair.RadioTx.key_instant(tx, raster, slot + 1)
        close = key - onair._prekey_lead(live, round(profile["settle"] * FS))
        rx.new_cycle()
        if slot == 1:
            live.now = close + round(.025 * FS)
        until = rx.control_collect_until(close, int(live.sample_now()), raster)
        window, origin, _ = onair._collect(live, rx, np.zeros(0), emitted, until)
        assert origin == emitted and origin + window.size == live.pos
        assert live.pos < phase + cycle_n
        if slot == 1:
            assert rx.control_signal_in(window, origin, raster)[0] == 0
            learned = rx._p2_answer_excess
            assert learned is not None and learned[0] == cycle_n
            assert abs(learned[1] - excess) <= round(.0025 * FS)
            continue
        if slot == 2:
            earliest = (phase + answer_n + learned[1] - onair.P2_WARM_REACH_N[0]
                        + round(p2rx.CS_READ_AFTER_S * FS))
            assert live.pos < earliest
        cold = _iss()
        cold.host.peer.tr_switch_s, cold.host.peer.invert = profile["tr_switch_s"], False
        assert _read(cold, audio, phase, slot=slot, cycle_n=cycle_n, end=live.pos) == 0
        got.append(rx.control_signal_in(window, origin, raster)[0])
        assert rx.host.protocol == Protocol.PACTOR2 and rx.host.arq.role == ISS

    assert got == [0, 0, 0], (got, learned, rx._p2_answer_excess)


def test_our_own_irs_is_read_short_long_short():
    """One answer instant for both ends at either cycle length: the comb our IRS
    places behind a packet is where our ISS looks, through short -> long -> short,
    with a turnaround learned on the short cycle carried over neither change."""
    rx = _iss()
    irs = _irs_grid()
    words = (0, 1, 0)  # acknowledgements, so the ISS keeps its role throughout
    for k, long in enumerate((False, True, False)):
        if irs.regear(long) is None and k:
            raise AssertionError("the grid did not change cycle length")
        path = (pactor2.PATHS_LONG if long else pactor2.PATHS)[0]
        cycle_n = irs.cycle_n
        phase = FS // 2
        irs.note_p2_packet(phase)
        irs.p3_reply_shift(4)
        answer = phase + round(pactor2.cs_slot(path) * FS)
        emitted_answer = irs.boundary(4) + onair.P2_PHASE_DELAY_N
        assert (emitted_answer - answer) % SLOT_N == 0
        # Slot 4 represents the same comb, possibly several slots later; put
        # this packet's answer in its own receive window for the ISS read.
        audio = _answer_at(answer + round(.015 * FS), phase + cycle_n,
                           words[k], k % 2 == 1)
        rx.host.peer.invert = k % 2 == 1
        assert _read(rx, audio, phase, slot=k + 1, cycle_n=cycle_n) == words[k], (k, long)


@pytest.mark.parametrize("tr,read", [(None, True), (.055, True), (.065, True), (.110, False)])
def test_a_long_answer_placed_by_packet_length(tr, read):
    """Stock may answer a long packet 82 ms past its own end, 3.372 s, rather
    than on the cycle at 3.392: at no round trip that is 20 ms early, and the
    cold read reaches it -- behind the rig mutes of `core.rigs` up to 70 ms.
    Behind the X6100's 110 ms its reference falls inside the mute, and it is
    not read: that is the limit, stated here rather than hidden."""
    rx = _iss()
    rx.host.peer.invert, rx.host.peer.tr_switch_s = False, tr
    phase, long_n = FS // 2, round(spec.CYCLE_LONG_S * FS)
    audio = _answer_at(phase + round(3.372 * FS), phase + long_n, 0, False)
    assert _read(rx, audio, phase, cycle_n=long_n) == (0 if read else None)


@pytest.mark.parametrize("late_ms", [0, 46, 57, 65])
def test_a_long_answer_is_read_as_late_as_a_short_one(late_ms):
    """Twice, cold and then where the first was read, in a window that closes
    where the read says it needs no more: 14 ms ahead of the FTDX10's own
    deadline, 3.682 s."""
    rx = _iss()
    rx.host.peer.invert = False
    phase, long_n = FS // 2, round(spec.CYCLE_LONG_S * FS)
    end = rx._p2_read_end(onair._P2KeyedReply(1, phase, phase + round(3.298 * FS), long_n, False))
    assert end - phase <= round(3.669 * FS)
    audio = _answer_at(phase + round((3.392 + late_ms / 1000) * FS), phase + long_n, 0, False)
    for slot in (1, 4):
        assert _read(rx, audio, phase, slot=slot, cycle_n=long_n, end=end) == 0


@pytest.mark.parametrize("ours, reads", [(True, 1), (False, 0)])
def test_only_a_peer_that_followed_us_up_is_listened_for_in_pactor_1(monkeypatch, ours, reads):
    """The peer that opened PACTOR-2 has no upgrade of ours to refuse."""
    rx, asked = _iss(), []
    monkeypatch.setattr(rx, "_p1_cs", lambda seg, at: asked.append(at))
    phase = FS // 2
    emitted = phase + round(.818 * FS)
    raster = SimpleNamespace(
        _p2_keyed_reply=onair._P2KeyedReply(1, phase, emitted, SLOT_N, False),
        _p3_keyed_reply=None, keyed_slot=1, sending=True, _p2_grid_ours=ours,
        rx_due_in=lambda lo, hi: _nominal(phase))
    window = np.zeros(phase + SLOT_N - emitted)
    assert rx.control_signal_in(window, emitted, raster)[0] is None
    assert len(asked) == reads


def test_the_short_cycle_keeps_its_12_ms():
    audio = _answer_at(FS // 2 + round(.872 * FS), FS // 2 + SLOT_N, 0, False)
    assert _read(_iss(), audio, FS // 2) is None


def test_the_turnaround_is_learned_behind_the_receiver_mute():
    """A 65 ms T/R mute behind our packet is the floor of every cycle's read,
    not a partial window, so an answer read inside the reach measures the link:
    HB9AK's answer 20 ms out is learned at what it is."""
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    rx = _iss()
    rx.host.peer.tr_switch_s = .065
    assert _read(rx, _delayed(audio, phase, 20), phase) == CYCLE["word"]
    plain = _iss()
    assert _read(plain, _delayed(audio, phase, 20), phase) == CYCLE["word"]
    assert rx._p2_answer_excess == plain._p2_answer_excess
    # ...and it is the tape's own answer instant moved by the 20 ms.
    own = _iss()
    assert _read(own, audio, phase) == CYCLE["word"]
    frame = FS // p2rx.ACQ_RATE
    assert abs(rx._p2_answer_excess[1] - own._p2_answer_excess[1] - round(.020 * FS)) <= frame


def test_an_answer_inside_the_mute_is_refused_and_teaches_nothing():
    """Its reference 11 ms inside a 65 ms mute: the read can only meet it from
    the floor on, two symbols cut, and the spread guard refuses that."""
    phase = FS // 2
    floor = phase + round(.818 * FS) + round(.065 * FS)
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .065, False
    audio = _answer_at(floor - round(.011 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, audio, phase) is None
    assert rx._p2_answer_excess is None


def test_an_answer_at_the_mute_is_read_and_learned_at_the_floor():
    """Its reference 1 ms inside a 65 ms mute, within the plateau of the read at
    the floor: read there, and the floor is the turnaround learned. The mute ends
    in the same place every cycle, so its edge is not a clip."""
    phase = FS // 2
    floor = phase + round(.818 * FS) + round(.065 * FS)
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .065, False
    audio = _answer_at(floor - round(.001 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, audio, phase) == 0
    frame = FS // p2rx.ACQ_RATE
    assert abs(rx._p2_answer_excess[1] - (floor - _nominal(phase))) <= frame


def test_a_moved_answer_is_read_again_behind_the_mute():
    """Learned 5 ms behind a 70 ms mute's end (on time, 893 ms), where the warm
    read's early edge is the floor; the path then moves 25 ms, past the warm
    reach. The mute's edge is every cycle's and is no evidence gap, so the miss
    counts, the next read is cold, and the answer is read again within two
    cycles."""
    phase = FS // 2
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .070, False
    first = phase + round(.893 * FS)
    assert _read(rx, _answer_at(first, phase + SLOT_N, 0, False), phase) == 0
    assert rx._p2_answer_excess is not None
    moved = _answer_at(first + round(.025 * FS), phase + SLOT_N, 0, False)
    got = [_read(rx, moved, phase, slot=k) for k in (2, 3)]
    assert 0 in got, got


def test_behind_the_x6100_mute_a_moved_answer_is_followed_or_let_go():
    """The mute limits the early edge and the cold reach ends at 962 ms."""
    phase = FS // 2
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .110, False
    first = phase + round(.931 * FS)
    assert _read(rx, _answer_at(first, phase + SLOT_N, 0, False), phase) == 0
    inside = _answer_at(first + round(.011 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, inside, phase, slot=2) == 0
    beyond = _answer_at(phase + round(.970 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, beyond, phase, slot=3) is None
    assert rx._p2_answer_excess is None
    assert _read(rx, inside, phase, slot=4) == 0


@pytest.mark.parametrize("early_ms", [0, 10, 20, 30, 40])
def test_behind_the_mute_an_answer_is_read_or_refused_never_misread(early_ms):
    """Behind a 65 ms T/R mute the floor is 883 ms past our packet. An answer
    on time (892) or within a frame or two behind the floor is read. One further
    inside the mute is cut at its head, and two to four symbols on a codeword is
    within a few bits of another (CS1 by two is CS4's first eighteen at four
    errors): it is the right word or nothing."""
    for index in range(len(spec.CONTROL_SIGNALS)):
        for swapped in (False, True):
            rx = _iss()
            rx.host.peer.tr_switch_s, rx.host.peer.invert = .065, swapped
            phase = FS // 2
            at = phase + round((.892 - early_ms / 1000) * FS)
            got = _read(rx, _answer_at(at, phase + SLOT_N, index, swapped), phase)
            if early_ms <= 10:
                assert got == index, (early_ms, index, swapped, got)
            else:
                assert got in (None, index), (early_ms, index, swapped, got)


def _through_hf(index: int, early_ms: float, snr_db: float, preset: str, seed: int,
                tr: float = 0.0):
    """Our CS answered on the HF channel simulator, read as the ISS reads it.

    `bateleur.sim` runs at its own 9600 Hz, so the cycle is taken there and back;
    the answer's reference stands `early_ms` before 892 ms and the receiver is
    muted `tr` behind our packet's 818 ms."""
    from scipy.signal import resample_poly
    from hfmodem.bateleur import sim
    swapped = bool(seed & 1)
    n, emitted, nominal = FS + FS // 4, round(.818 * FS), round(.892 * FS)
    x = np.zeros(n)
    cs = pactor2.control_signal(index, swapped=swapped)
    at = nominal - round(early_ms / 1000 * FS)
    x[at - pactor2.pulse_lead():at - pactor2.pulse_lead() + cs.size] = .3 * cs
    y = resample_poly(sim.channel(resample_poly(x, 1, 5), snr_db=snr_db, preset=preset,
                                  seed=seed), 5, 1)[:n]
    floor = emitted + round(tr * FS)
    y[emitted:floor] = 0
    reach = (min(onair.P2_COLD_REACH_N[0], nominal - floor), onair.P2_COLD_REACH_N[1])
    return p2rx.control_signal_at(y[emitted:], nominal - emitted, swapped=swapped, reach=reach)


def test_a_faded_quarter_does_not_lose_the_answer():
    """CCIR poor at +5 dB in 3 kHz, `chan.py` seed 23: the weakest quarter of the
    word's amplitude stands at 0.48 of the strongest where it is, and the answer
    is still read, at an alignment beside it."""
    got = _through_hf(5, 0, 5, "poor", 23)
    assert got is not None and got[0] == 5, got


def test_a_word_cut_by_the_mute_in_noise_is_refused(monkeypatch):
    """CS1 40 ms inside a 65 ms mute at +3 dB in 3 kHz, `chan.py` seed 12: read
    as CS4 with no spread guard, and refused with it."""
    assert _through_hf(0, 40, 3, "awgn", 12, tr=.065) is None
    monkeypatch.setattr(p2rx, "CS_SPREAD", 0.0)
    got = _through_hf(0, 40, 3, "awgn", 12, tr=.065)
    assert got is not None and got[0] == 3, got


def test_a_sending_grid_is_not_moved_by_a_p2_packet():
    """The robust bridge's caller keys its frames as ISS: no P2 reply placement."""
    raster = _irs_grid()
    raster.sending = True
    raster.note_p2_packet(FS // 2)
    anchor = raster.anchor
    assert raster.p3_reply_shift(4) is None and raster.anchor == anchor


def test_the_p2_packet_is_forgotten_at_link_end_and_with_age():
    raster = _irs_grid()
    raster.note_p2_packet(FS // 2)
    raster.forget_stale(FS // 2 + raster.cycle_n + raster.data_n + 1)
    assert raster._p2_peer is None
    raster.note_p2_packet(FS // 2)
    host = SimpleNamespace(protocol=Protocol.PACTOR2,
                           arq=SimpleNamespace(state=None, role=None, entry_pending=False))
    onair._grid_reversal(raster, host)
    assert raster._p2_peer is None


# --------------------------------------------------------------------------- #
# D2: the IRS answers where stock does
# --------------------------------------------------------------------------- #

def _irs_grid():
    raster = onair._MasterGrid(0, SLOT_N, round(onair.TX_OFFSET_S * FS),
                               packet_n=round(spec.P1_PACKET_S * FS),
                               cs_n=round(spec.P1_CS_S * FS),
                               d_max_n=onair._d_max_n(spec.CYCLE_SHORT_S, 0.04))
    raster.protocol = Protocol.PACTOR2
    raster.sending = False
    return raster


def test_the_irs_answer_keys_892_ms_behind_the_stock_packet(
        tmp_path, monkeypatch):
    """The CS and following data packet share the stock P2 phase placement."""
    audio = recorded_pcm(CYCLE)
    host = PtcHost(peer=_Seam(), mycall="W9SSJ")
    host.arq.on_host_listen(True)
    host.arq.dxcall = "HB9AK"
    host.arq._enter_connected()
    host.protocol = Protocol.PACTOR2
    host.peer.raster = raster = _irs_grid()
    rx = onair._SessionRx(host, tag="TEST")
    rx._scan_origin = 0
    rx.deep_scan(audio[:round(1.0 * FS)])
    phase = _frame_phase(audio)
    written = []
    monkeypatch.setattr(onair.session, "write_wav",
                        lambda path, a: written.append(a.copy()))
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    tx.host = host
    tx.invert = CYCLE["swapped"]
    assert raster.p3_reply_shift(1) is not None
    tx.aim(raster, 1)

    def keyed(raw):
        raw = onair.levels.at_drive(raw, tx.drive)
        first = int(np.flatnonzero(abs(raw) > .02 * max(abs(raw)))[0])
        return tx.boundary + pactor2.pulse_lead() - first

    tx.send_p2_cs(0)
    assert keyed(pactor2.control_signal(0, swapped=CYCLE["swapped"])) - phase == round(.892 * FS)
    tx.aim(raster, 2)
    status = spec.status_byte(1)
    tx.send_p2_packet(1, b"", status)
    path = pactor2.PATHS[0]
    raw = pactor2.data_burst(pactor2.build_field(
        onair.placement.field_info(b"", path.crc_bytes - 3, status), path),
        path, swapped=tx.invert)
    assert keyed(raw) == raster.boundary(2) + onair.P2_PHASE_DELAY_N


def test_the_irs_answers_a_stock_packet_892_ms_behind_it():
    """The frame the IRS reads is the one its answer is placed behind."""
    audio = recorded_pcm(CYCLE)
    host = PtcHost(peer=_Seam(), mycall="W9SSJ")
    host.arq.on_host_listen(True)
    host.arq.dxcall = "HB9AK"
    host.arq._enter_connected()
    host.protocol = Protocol.PACTOR2
    host.peer.raster = raster = _irs_grid()
    rx = onair._SessionRx(host, tag="TEST")
    rx._scan_origin = 0  # `_scan_frame`'s stream position of the window
    rx.deep_scan(audio[:round(1.0 * FS)])
    phase = _frame_phase(audio)
    assert raster.p3_reply_shift(4) is not None
    assert (raster.boundary(4) + onair.P2_PHASE_DELAY_N - phase) % SLOT_N == round(.892 * FS)
    assert raster.p3_reply_shift(5) is None


def test_the_first_irs_ack_is_placed_before_dispatch(tmp_path, monkeypatch):
    audio = recorded_pcm(CYCLE)
    phase = _frame_phase(audio)
    host, _ = test_p2session._linked()
    host.arq.dxcall = "HB9AK"
    host.protocol = Protocol.PACTOR2
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    host.peer = tx
    tx.attach(host)
    raster = _irs_grid()
    raster.anchor += phase + round(.950 * FS) - raster.boundary(1)
    tx.aim(raster, 1)
    written = []
    monkeypatch.setattr(onair.session, "write_wav",
                        lambda path, a: written.append((tx.boundary, a.copy())))
    rx = onair._SessionRx(host, tag="TEST")
    rx._scan_origin = 0
    assert raster._p2_peer is None and not host.arq._rx_seen

    rx.deep_scan(audio[:FS])

    assert rx.count == 1 and rx.frame_seen and host.arq._rx_seen
    assert tx.slots_used == [1] and not tx.refused
    assert len(written) == 1
    at, emitted = written[0]
    raw = onair.levels.at_drive(
        pactor2.control_signal(CYCLE["word"], swapped=tx.invert), tx.drive)
    np.testing.assert_array_equal(emitted, onair._trim_silence(raw))
    first = int(np.flatnonzero(abs(raw) > .02 * max(abs(raw)))[0])
    keyed_phase = at + pactor2.pulse_lead() - first
    turnaround = ((pactor2.MARKER_SYMBOLS + pactor2.PATHS[0].n_symbols)
                  * spec.PULSE_SLOT_S + pactor2.TURNAROUND_S)
    assert keyed_phase == phase + round(turnaround * FS)


def test_first_irs_ack_after_p1_to_p2_upgrade_is_placed_before_dispatch(
        tmp_path, monkeypatch):
    audio = recorded_pcm(CYCLE)
    origin = SLOT_N
    phase = origin + _frame_phase(audio)
    host, _ = test_p2session._linked()
    host.arq.dxcall = "HB9AK"
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    host.peer = tx
    tx.attach(host)
    raster = _irs_grid()
    raster.protocol = Protocol.PACTOR1
    raster.anchor += phase + round(.950 * FS) - raster.boundary(1)
    tx.aim(raster, 1)
    written = []
    monkeypatch.setattr(onair.session, "write_wav",
                        lambda path, a: written.append((tx.boundary, a.copy())))
    rx = onair._SessionRx(host, tag="TEST")
    rx._scan_origin = origin
    assert host.arq.state == State.CONNECTED and host.arq.role == IRS
    assert host.protocol == raster.protocol == Protocol.PACTOR1
    assert not raster.sending and raster._p3_peer is None
    assert tx.reply_clock is None and raster._p2_peer is None
    assert not host.arq._rx_seen

    rx.upgrade_scan(audio[:FS])

    assert host.protocol == Protocol.PACTOR2
    assert host.arq.state == State.CONNECTED and host.arq.role == IRS
    assert rx.count == 1 and rx.frame_seen and host.arq._rx_seen
    assert raster._p2_peer == (phase, raster.cycles)
    assert tx.slots_used == [1] and not tx.refused
    assert len(written) == 1
    at, emitted = written[0]
    raw = onair.levels.at_drive(
        pactor2.control_signal(CYCLE["word"], swapped=tx.invert), tx.drive)
    np.testing.assert_array_equal(emitted, onair._trim_silence(raw))
    first = int(np.flatnonzero(abs(raw) > .02 * max(abs(raw)))[0])
    keyed_phase = at + pactor2.pulse_lead() - first
    turnaround = ((pactor2.MARKER_SYMBOLS + pactor2.PATHS[0].n_symbols)
                  * spec.PULSE_SLOT_S + pactor2.TURNAROUND_S)
    assert keyed_phase == phase + round(turnaround * FS)


def test_a_partly_captured_warm_miss_reacquires_in_the_same_callback_window():
    from hfmodem.core.rigs import RIGS
    from .onair_support import _CallbackBench

    profile = RIGS["ftdx10"]
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = profile["tr_switch_s"], False
    results, ends, learned = [], [], []
    for slot in range(1, 7):
        phase = FS // 2 + (slot - 1) * SLOT_N
        emitted = phase + round(.818 * FS)
        at = _nominal(phase) + (round(.025 * FS) if slot == 1 else 0)
        audio = np.random.default_rng(7).normal(0, .01, phase + SLOT_N)
        cs = pactor2.control_signal(0)
        start = at - pactor2.pulse_lead()
        audio[start:start + cs.size] += .3 * cs
        audio[emitted:emitted + round(profile["tr_switch_s"] * FS)] = 0
        live = _CallbackBench(seconds=0, blk=512, lat_in=788, holdback=1300)
        live.LAT = live._lat = 1268
        live.tx_latency_n = round(profile["tx_latency_ms"] * FS / 1000)
        live.audio, live.limit = audio, audio.size
        live.pos, live.now = emitted, emitted + live.lat_in
        raster = SimpleNamespace(
            _p2_keyed_reply=onair._P2KeyedReply(slot, phase, emitted, SLOT_N, False),
            _p3_keyed_reply=None, keyed_slot=slot, sending=True,
            rx_due_in=lambda *a: None,
            boundary=lambda _: phase + SLOT_N - onair.P2_PHASE_DELAY_N)
        tx = SimpleNamespace(host=rx.host, breakin_due=False)
        close = (onair.RadioTx.key_instant(tx, raster, slot + 1)
                 - onair._prekey_lead(live, round(profile["settle"] * FS)))
        rx.new_cycle()
        if slot == 1:
            live.now = close + round(.025 * FS)
        until = rx.control_collect_until(close, int(live.sample_now()), raster)
        window, origin, _ = onair._collect(live, rx, np.zeros(0), emitted, until)
        assert origin == emitted and origin + window.size == live.pos
        ends.append(live.pos - phase)
        cold = _iss()
        cold.host.peer.tr_switch_s, cold.host.peer.invert = profile["tr_switch_s"], False
        assert cold.control_signal_in(window, origin, raster)[0] == 0
        if slot == 2:
            at = _nominal(phase) + learned[0][1]
            available = live.pos - round(p2rx.CS_READ_AFTER_S * FS) - at
            assert -onair.P2_WARM_REACH_N[0] <= available < onair.P2_WARM_REACH_N[1]
        results.append(rx.control_signal_in(window, origin, raster)[0])
        learned.append(rx._p2_answer_excess)
        assert rx.control_signal_in(window, origin, raster) == (None, None)
        assert rx.host.protocol == Protocol.PACTOR2 and rx.host.arq.role == ISS

    assert ends == [55872, 54752, 54656, 55072, 54976, 54880]
    assert learned[0] == (SLOT_N, round(.026 * FS))
    assert results == [0] * 6, (results, learned, ends)
    assert all(value is not None and abs(value[1]) <= round(.0025 * FS)
               for value in learned[1:]), learned


@pytest.mark.parametrize("end_s", [1.10, 1.14, 1.25], ids=["unreadable", "partial", "full"])
def test_every_owned_warm_miss_forgets_timing_even_without_a_cold_answer(end_s):
    phase = FS // 2
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .070, False
    first = _answer_at(_nominal(phase) + round(.025 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, first, phase) == 0
    assert rx._p2_answer_excess is not None
    assert _read(rx, np.zeros(phase + SLOT_N), phase, slot=2,
                 end=phase + round(end_s * FS)) is None
    assert rx._p2_answer_excess is None
    nominal = _answer_at(_nominal(phase), phase + SLOT_N, 0, False)
    assert _read(rx, nominal, phase, slot=3) == 0


def test_a_clipped_cold_success_after_a_warm_miss_does_not_relearn():
    phase = FS // 2
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .070, False
    first = _answer_at(_nominal(phase) + round(.025 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, first, phase) == 0
    assert rx._p2_answer_excess is not None
    nominal = _answer_at(_nominal(phase), phase + SLOT_N, 0, False)
    end = _nominal(phase) + round((p2rx.CS_READ_AFTER_S - .001) * FS)
    assert _read(rx, nominal, phase, slot=2, end=end) == 0
    assert rx._p2_answer_excess is None
    assert _read(rx, nominal, phase, slot=3) == 0
    assert rx._p2_answer_excess is not None


@pytest.mark.parametrize("condition", ["skipped", "stale-slot", "already-seen"])
def test_a_warm_read_requires_an_unread_current_keyed_reply(condition):
    phase = FS // 2
    rx = _iss()
    rx.host.peer.tr_switch_s, rx.host.peer.invert = .070, False
    audio = _answer_at(_nominal(phase) + round(.025 * FS), phase + SLOT_N, 0, False)
    assert _read(rx, audio, phase) == 0
    learned, count = rx._p2_answer_excess, len(rx.cs_log)
    emitted = phase + round(.818 * FS)
    raster = SimpleNamespace(
        _p2_keyed_reply=onair._P2KeyedReply(1, phase, emitted, SLOT_N, False), _p3_keyed_reply=None,
        keyed_slot=2 if condition == "stale-slot" else 1,
        sending=condition != "skipped", rx_due_in=lambda *a: None)
    rx.cs_seen = condition == "already-seen"
    assert rx.control_signal_in(audio[emitted:], emitted, raster) == (None, None)
    assert rx._p2_answer_excess == learned and len(rx.cs_log) == count


def _selectively_faded_answer(index=0, swapped=False, faded="lower"):
    steps = pactor2.cell_steps(1)[1 - p2rx.cs_table(True)[index]]
    tones = pactor2.NOMINAL_TONES_HZ[::-1] if swapped else pactor2.NOMINAL_TONES_HZ
    carriers = [pactor2._render([steps], (tone,), FS, (lead,))
                for tone, lead in zip(tones, (0, FS // 200))]
    n = max(map(len, carriers))
    sig = sum(np.pad(carrier, (0, n - carrier.size))
              * (.01 if tone == (1400 if faded == "lower" else 1600) else 1)
              for tone, carrier in zip(tones, carriers))
    audio = np.random.default_rng(2).normal(0, .03, FS)
    start = FS // 2 - pactor2.pulse_lead()
    audio[start:start + n] += .3 * sig
    return audio


def test_cs1_with_a_40_db_lower_carrier_fade_reaches_the_iss():
    audio = _selectively_faded_answer()
    at = FS // 2
    phasors = p2rx.bin_phasors(audio)
    frame = round(at / FS * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG
    combined, individual = [], []
    for d in range(-p2rx.CS_SLACK_FRAMES, p2rx.CS_SLACK_FRAMES + 1):
        lanes = p2rx._cs_lanes(phasors, p2rx.CENTRE_BIN_PAIR, frame + d)
        combined.append(int((p2rx.cs_table(True)[0] != (lanes.real.sum(axis=0) < 0)).sum()))
        lanes *= np.exp(-.5j * np.angle(np.sum(lanes * lanes)))
        individual.append(int((p2rx.cs_table(True)[0] != (lanes.real < 0)).sum()))
    assert combined == [0, 0, 0, 0, 0]
    assert individual == [10, 8, 8, 9, 13]
    rx = _iss()
    rx.host.peer.invert = False
    assert rx.control_signal(audio, 0, at, p1_allowed=False, p3_allowed=False) == 0
    assert rx.cs_seen and len(rx.cs_log) == 1
    assert rx.control_signal(audio, 0, at, p1_allowed=False, p3_allowed=False) is None
    assert len(rx.cs_log) == 1


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("swapped", [False, True], ids=["home", "swapped"])
@pytest.mark.parametrize("faded", ["lower", "upper"])
def test_carrier_diversity_reads_each_word_in_both_arrangements(index, swapped, faded):
    got = p2rx.control_signal_at(_selectively_faded_answer(index, swapped, faded),
                               FS // 2, swapped=swapped)
    assert got is not None and got[:2] == (index, 0), got


def test_a_recorded_band_cs2_lookalike_is_refused():
    """onair-0803-211557-rate2/hold_02.wav, home arrangement, frame 3067.

    The two lanes contain twenty DBPSK differentials before common-phase
    correction, from `bin_phasors` at 48 kHz, bin pair 12. The reference is
    sample 184740.
    Source WAV SHA256: 2411cf8547bf483257fd28030b5efde1ff08f6305348fcb3bee11f987d38174b.
    """
    lanes = np.array([
        [
            (5.772527724872195e-06+2.0270119479413035e-06j),
            (-3.9594907896959006e-06+2.2028573866509426e-07j),
            (6.510689251851812e-06-3.5506151356236904e-07j),
            (-4.178264320024869e-06-3.3596066428084603e-07j),
            (5.501103517370835e-06+2.2871307396167534e-06j),
            (-3.6949221653411804e-06+1.3905201492741151e-06j),
            (2.0458556722740722e-06-1.5894704258196939e-07j),
            (-4.9754068081590744e-06+6.591874958077844e-07j),
            (-2.6032222023005355e-06-2.552323195677884e-06j),
            (-4.7641908140645223e-07+7.312963907704289e-07j),
            (3.0907895941874354e-07+1.336139143375367e-07j),
            (-3.702605156622384e-07-2.673899805747485e-07j),
            (1.8505144893693596e-08-1.1371060516991377e-06j),
            (-5.452429333076372e-06-1.415895806308043e-06j),
            (2.468803560825901e-06+4.712406170476499e-07j),
            (-1.921758257127171e-06-9.264189680652868e-08j),
            (5.75596692411079e-06+2.1323058998069986e-06j),
            (-4.474008954312583e-06+4.924850365816425e-07j),
            (8.84028710262192e-06-1.1027296243409826e-06j),
            (-3.6993706173115664e-06-7.401071796973296e-07j),
        ],
        [
            (3.383842722293417e-08-4.413205238224387e-09j),
            (3.823511305306928e-08+3.4392034400247582e-09j),
            (-2.4266290312576066e-08+3.3163884937148963e-09j),
            (7.350826639620425e-09-3.55199129464384e-08j),
            (3.93559654993125e-08+6.084929271425604e-08j),
            (7.45562207933159e-08-1.3602581442911313e-07j),
            (-5.573249674516233e-07+3.593381834824195e-08j),
            (-6.512001582472455e-07+6.133823049842312e-07j),
            (-9.813386194854387e-08+7.036025687420828e-07j),
            (5.31673528183454e-07+3.457836086413621e-07j),
            (5.919074667348538e-07-1.9440798321558e-07j),
            (-7.005941306774455e-07-4.3707164273264105e-07j),
            (5.888983390869906e-07+6.454164521614868e-07j),
            (3.9857016493136663e-07-7.686061944855414e-07j),
            (6.624990119898898e-08+9.2354594113032e-07j),
            (1.712209421019983e-07+2.4789418658246975e-07j),
            (-5.388449394814821e-08-5.618597069362282e-08j),
            (3.514420327252101e-08-1.7140558106543274e-08j),
            (3.457294854484067e-09-3.187803992873496e-09j),
            (-5.734132038765686e-09+1.0301387020249885e-09j),
        ],
    ])
    got = p2rx.cs_distances(lanes, p2rx.cs_table(True)[:6])
    assert got is not None
    soft, errors, combined = got
    assert soft[1] == pytest.approx(4.555813115208231)
    assert combined[1] == 2
    eligible = soft[errors <= p2rx.CS_MAX_BIT_ERRORS]
    assert np.min(eligible, initial=np.inf) > p2rx.CS_MAX_DISTANCE
