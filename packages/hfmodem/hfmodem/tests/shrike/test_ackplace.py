# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Do our answers start where a strict PACTOR-1 station reads them?

An ordinary sender reads its control signal at one instant and does not search.
A caller that is receiving owes its answer 170 ms - d after the packet it heard,
d being the other station's own answering gap, and gets there by keeping its own
1250 ms clock. The strict reader and the two-station model are `test_p1peer`'s.
"""
from __future__ import annotations

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, ptc, rxfront, spec
from hfmodem.shrike.arq import IRS, State
from hfmodem.tests.shrike.onair_support import _Bench, _Rig
from hfmodem.tests.shrike.test_p1peer import (
    ACK_A, ACK_B, CS1, CYCLE_N, FS, PACKET_N, TURN_N, WORD_N, answers, bursts,
    caller_grid, dry_tx, peer_word, written)

SPARE_N = CYCLE_N - PACKET_N - WORD_N               # 170 ms, both gaps together
SETTLE_N = 40 * FS // 1000
KEYED_N = SETTLE_N + WORD_N                         # an answer, from key to its end
AMPLITUDE = 0.11


def ms(samples: float) -> float:
    return samples / FS * 1e3


def samples(milliseconds: float) -> int:
    return round(milliseconds * FS / 1e3)


def receiving_grid(d_ms: float = 90.0) -> onair._MasterGrid:
    """A caller's grid after it has given up the turn."""
    grid = caller_grid(d_ms)
    grid.reverse(to_iss=False)
    return grid


def noisy_answer(offset_ms: float, rng, *, noise: float) -> tuple[np.ndarray, int]:
    """A CS1 `offset_ms` off its reading instant: the audio, and that instant."""
    read_at = samples(150)
    audio = rng.normal(0, noise, read_at + WORD_N + samples(150))
    at = read_at + samples(offset_ms)
    audio[at:at + WORD_N] += pactor1.control_signal(ACK_A, amp=AMPLITUDE)
    return audio, read_at


def air_tx(outdir):
    """A transmitter keying onto a sample clock: (transmitter, [(start, audio)])."""
    tx = onair.RadioTx(_Rig(), transmit=True, out_dev=0, outdir=outdir, settle=.040)
    tx.live, sent = _Bench(seconds=60), []
    key = tx.live.transmit

    def transmit(audio, **kw):
        first, end = key(audio, **kw)
        sent.append((first, np.asarray(audio)))
        return first, end

    tx.live.transmit = transmit
    return tx, sent


def host_on(tx) -> ptc.PtcHost:
    host = ptc.PtcHost(peer=tx, mycall="W9SSJ")
    host.stay_in_pactor1 = True
    tx.attach(host)
    return host


# --- the instant --------------------------------------------------------------

@pytest.mark.parametrize("d_ms,to_called_ms", [(10, 160), (60, 110), (110, 60)])
def test_each_end_finds_its_answer_at_its_own_gap(d_ms, to_called_ms):
    gaps = {(packet.who, ms(answer.at - packet.end))
            for packet, answer in answers(samples(d_ms))}
    assert gaps == {("caller", d_ms), ("called", to_called_ms)}


def test_our_answer_starts_170_ms_less_d_after_every_packet():
    for d in range(samples(40), samples(131) + 1):
        grid = receiving_grid(ms(d))
        packets = [b for b in bursts(d, 4) if b.who == "called" and b.what == "packet"]
        assert len(packets) == 4
        for packet in packets:
            assert grid.boundary(packet.cycle + 1) - packet.end == SPARE_N - d


@pytest.mark.parametrize("sending", [True, False])
@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("heard", [None, 5000, 41000])
def test_nothing_about_the_other_station_moves_our_instants(tmp_path, sending, confirmed, heard):
    tx, slots = dry_tx(tmp_path), range(4, 10)
    due = [s * CYCLE_N + (0 if sending else TURN_N) for s in slots]
    for d_ms in (-30, 0, 39.1, 45, 70, 92.8, 130, 240):
        grid = caller_grid(d_ms) if sending else receiving_grid(d_ms)
        grid.corroborated, grid.peer_onset = confirmed, heard
        assert [tx.aim(grid, s) for s in slots] == due
        for slot in slots:
            grid.update([] if heard is None else [heard + slot * CYCLE_N], linked=True)
        assert [tx.aim(grid, s) for s in slots] == due


def test_twenty_answers_are_one_cycle_apart(tmp_path):
    tx, sent = air_tx(tmp_path)
    host_on(tx).arq.role = IRS
    grid = receiving_grid()
    for slot in range(2, 22):
        tx.aim(grid, slot)
        tx.send_p1_cs(slot & 1)
    starts = [first for first, _ in sent]
    assert len(starts) == 20 and set(np.diff(starts)) == {CYCLE_N}


@pytest.mark.parametrize("d_ms,gap_ms", [
    (74.1, 95.9), (78.9, 91.1), (92.8, 77.2), (96.2, 73.8), (100.2, 69.8),
    (100.5, 69.5), (108.0, 62.0)])
def test_the_answer_goes_out_at_its_instant(tmp_path, capsys, d_ms, gap_ms):
    tx, sent = air_tx(tmp_path)
    host_on(tx).arq.role = IRS
    grid, slot = receiving_grid(d_ms), 5
    packet = next(b for b in bursts(samples(d_ms), 4) if b.who == "called"
                  and b.what == "packet" and b.cycle == slot - 1)
    grid.peer_onset = packet.at
    tx.aim(grid, slot)
    tx.send_p1_cs(ACK_A)
    [(first, audio)] = sent
    assert ms(first - packet.end) == pytest.approx(gap_ms, abs=.1)
    assert peer_word(np.pad(audio, (0, 8)), 0, packet.sense ^ 1) == CS1
    [line] = [l for l in capsys.readouterr().out.splitlines() if "key-dataend" in l]
    reported = float(line.split("key-dataend")[1].split("ms")[0])
    assert reported == pytest.approx(gap_ms, abs=.1)
    assert "!!" not in line


# --- how exact it must be -----------------------------------------------------

@pytest.mark.parametrize("level_db", [20, 12, 6])
def test_a_strict_station_reads_within_3_ms_and_not_at_6(level_db):
    rng = np.random.default_rng(170)
    noise = AMPLITUDE / 10 ** (level_db / 20)

    def share(offset_ms):
        return np.mean([peer_word(*noisy_answer(offset_ms, rng, noise=noise), 0) == CS1
                        for _ in range(120)])

    assert {o: s for o in (0, 3, -3) if (s := share(o)) < .95} == {}
    assert {o: s for o in (6, -6, -70, -121) if (s := share(o)) > .02} == {}


def test_our_own_limit_lies_between_the_two():
    assert .003 < p1rx.CS_ANCHOR_S < .006


@pytest.mark.parametrize("late_ms,warns", [(4.0, False), (6.2, True)])
def test_the_log_warns_of_an_answer_past_the_limit(tmp_path, capsys, late_ms, warns):
    tx, grid = dry_tx(tmp_path), receiving_grid()
    tx.aim(grid, 5)
    tx.tx_audio_start = tx.boundary + samples(late_ms)
    tx._ack_gap_line()
    said = capsys.readouterr().out
    assert f"{late_ms:+.1f} ms" in said
    assert ("!!" in said) is warns and ("5 ms" in said) is warns


# --- not sending over the other station ---------------------------------------

@pytest.fixture
def heard():
    """(grid, first sample after the packet it just heard)."""
    grid = receiving_grid()
    grid.peer_onset = 6 * CYCLE_N
    return grid, grid.peer_onset + PACKET_N


@pytest.mark.parametrize("later", [0, 1, 2])
def test_keying_starts_no_earlier_than_the_packets_end(heard, later):
    grid, end = heard
    end += later * CYCLE_N
    assert grid.key_refusal(end, KEYED_N) is None
    for early in (1, PACKET_N // 2):
        assert "still on the air" in str(grid.key_refusal(end - early, KEYED_N))


def test_the_answer_ends_before_the_next_packet(heard):
    grid, end = heard
    latest = end + samples(130)
    assert grid.key_refusal(latest, KEYED_N) is None
    why = str(grid.key_refusal(latest + 1, KEYED_N))
    assert "packet" in why and "begins" in why and "still on the air" not in why


def test_a_heard_packet_refuses_a_sender_nothing():
    grid = caller_grid(90)
    grid.peer_onset = 6 * CYCLE_N
    for at in range(0, CYCLE_N, samples(10)):
        assert grid.key_refusal(grid.peer_onset + at, SETTLE_N + PACKET_N) is None


def test_an_instant_inside_the_packet_sends_nothing(tmp_path, capsys):
    tx, grid = dry_tx(tmp_path), receiving_grid(240)
    tx.live = _Bench(seconds=60)
    host_on(tx).arq.role = IRS
    grid.peer_onset = grid.boundary(5) - PACKET_N // 2
    tx.aim(grid, 5)
    tx.send_p1_cs(ACK_A)
    assert tx.refused and not tx.slots_used and not written(tmp_path)
    said = capsys.readouterr().out
    assert "NOT KEYING P1 CS1" in said and "still on the air" in said


def test_a_heard_start_lasts_one_cycle_and_the_window_three():
    grid = receiving_grid()
    grid.peer_onset = grid.rx_due(5)
    due = grid.rx_due(6)
    for _ in range(2):
        grid.update([], linked=True)
        assert grid.peer_onset is None
        assert grid.locked and grid.rx_due(6) == due
    grid.update([], linked=True)
    assert not grid.locked


# --- when we are called -------------------------------------------------------

@pytest.mark.parametrize("grid", [None, "ours"])
def test_an_answer_needs_a_grid_from_the_call(tmp_path, capsys, grid):
    tx = dry_tx(tmp_path)
    host = host_on(tx)
    if grid:
        tx.aim(caller_grid(), 3)
    host.arq.on_host_listen(True)
    host.arq.on_rx_connect("K7ABC", "W9SSJ")
    assert host.arq.state is State.CONNECTED
    assert not written(tmp_path) and tx.n == 0 and not tx.slots_used
    assert "NOT KEYING P1 CS" in capsys.readouterr().out


@pytest.mark.parametrize("inverted", [False, True])
def test_a_called_station_answers_once_off_the_call(tmp_path, inverted):
    start = 3 * FS
    grid = onair._called_grid(start, p1rx.Connect("Normal", "W9SSJ", inverted), .040, offset_n=0)
    tx, sent = air_tx(tmp_path)
    host = host_on(tx)
    host.arq.on_host_listen(True)
    tx.aim(grid, 0)
    host.arq.on_rx_connect("K7ABC", "W9SSJ")
    [(first, audio)] = sent
    delay = round((max(.040, onair.TR_SWITCH_S) + .010) * FS)
    assert first == start + PACKET_N + delay
    audio = np.pad(audio, (0, 8))
    assert peer_word(audio, 0, int(inverted)) is not None
    assert peer_word(audio, 0, int(not inverted)) is None
    assert grid.shift(0) == inverted and grid.shift(1) != inverted
    assert not grid.sending and host.arq.role == IRS


@pytest.mark.parametrize("settle,recovery", [(.040, .055), (.080, .055), (.040, .020)])
def test_the_answering_delay_is_the_slower_change_and_10_ms(settle, recovery):
    assert onair._p1_answer_delay(settle, recovery) == pytest.approx(max(settle, recovery) + .010)


@pytest.mark.parametrize("variant", ["Normal", "Longpath"])
def test_a_transmitter_known_to_be_late_is_keyed_that_much_earlier(variant):
    call, late = p1rx.Connect(variant, "W9SSJ", False), samples(30)
    plain, early = (onair._called_grid(3 * FS, call, .040, offset_n=0, tx_residual_n=n)
                    for n in (0, late))
    for slot in range(4):
        assert plain.boundary(slot) - early.boundary(slot) == late
    assert early.d_n - plain.d_n == late


def test_a_call_of_our_own_is_one_burst(tmp_path, capsys):
    tx = dry_tx(tmp_path)
    host_on(tx).arq.on_host_connect("W9SSJ", "K7ABC")
    assert len(written(tmp_path)) == tx.n == 1
    assert "NOT KEYING" not in capsys.readouterr().out


# --- was anything acknowledged? -----------------------------------------------

@pytest.mark.parametrize("numbers,turn,acknowledged", [
    ([3] * 9 + [0], True, False),
    ([3] * 9 + [0], False, True),
    ([1, 2, 0], True, True),
], ids=["the 0 takes the turn", "the 0 is an advance", "1 to 2"])
def test_only_an_advance_counts_as_acknowledged(tmp_path, capsys, numbers, turn, acknowledged):
    tx = dry_tx(tmp_path)
    for n in numbers[:-1]:
        tx.send_p1_packet(b"count", 100, n)
    (tx.send_p1_breakin if turn else tx.send_p1_packet)(b"last", 100, numbers[-1])
    assert tx.seq_sent == numbers
    heard = [rxfront.Event(t, "cs", "", protocol="PACTOR-1", cs=cs)
             for t, cs in ((1.0, ACK_A), (2.25, ACK_B))]
    capsys.readouterr()
    onair._summary(heard, list(range(len(numbers))), len(numbers), [], spec.CYCLE_SHORT_S,
                   tx.seq_sent, onair._ConnectEvidence(), "test", breakin_at=tx.breakin_at)
    [verdict] = [l for l in capsys.readouterr().out.splitlines() if l.startswith("verdict")]
    assert ("ACKNOWLEDGED" in verdict) is acknowledged
    assert ("counter never advanced" in verdict) is not acknowledged
