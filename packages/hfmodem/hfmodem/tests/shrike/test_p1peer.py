# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Could a strict PACTOR-1 station read what we send: contents, tone sense, order?

The reader here (`peer_read`, `peer_word`) shares no code with our own receiver.
It reads at one instant, in the one tone sense its cycle count names, and checks
a packet with its own CRC. A monitor that tries both senses would pass a sender
that no ordinary station can read.
"""
from __future__ import annotations

import wave
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, ptc, spec

FS = 48000
CYCLE_N, PACKET_N, WORD_N = 60000, 46080, 5760      # 1250, 960 and 120 ms
TURN_N = PACKET_N - WORD_N                          # 840 ms, a change of direction

ONE_HZ, ZERO_HZ = 1400, 1600
CS1, CS2, CS3, CS4 = 0x4D5, 0xAB2, 0x34B, 0xD2C

ACCEPT_FCS = 0x0F47
INVERTED_FCS = {11: 0xC438, 23: 0x77FF, 10: 0x14A5, 21: 0x1D9C}

ACK_A, ACK_B, SPEED = pactor1.CS_ACK_A, pactor1.CS_ACK_B, pactor1.CS_SPEED


# --- the strict station ------------------------------------------------------

def x25(data: bytes) -> int:
    """CRC-16/X-25, bit by bit. Over a good packet and its check it is ACCEPT_FCS."""
    reg = 0xFFFF
    for byte in data:
        for i in range(8):
            carry = (reg ^ (byte >> i)) & 1
            reg = (reg >> 1) ^ (0x8408 if carry else 0)
    return reg ^ 0xFFFF


def tone_bits(audio, at: int, count: int, baud: int = 100, shift: int = 0) -> list[int]:
    """`count` bits from sample `at`, each from the energy in its own time only."""
    n = FS // baud
    cells = np.asarray(audio, float)[at:at + count * n]
    assert len(cells) == count * n, "the audio ends inside the read"
    phase = 2j * np.pi * np.arange(n) / FS
    one, zero = (np.abs(cells.reshape(count, n) @ np.exp(-phase * hz))
                 for hz in (ONE_HZ, ZERO_HZ))
    return [int(b) ^ shift for b in one > zero]


def number(bits) -> int:
    return sum(b << i for i, b in enumerate(bits))


def peer_read(audio, *, shift: int, baud: int = 100, at: int = 0) -> dict:
    """The packet starting at sample `at`, read in the one sense `shift`."""
    bits = tone_bits(audio, at, 96 * baud // 100, baud, shift)
    raw = bytes(number(bits[i:i + 8]) for i in range(0, len(bits), 8))
    fcs, status = x25(raw[1:]), raw[-3]
    return dict(ok=fcs == ACCEPT_FCS, fcs=fcs, bytes=raw, data=raw[1:-3],
                status=status, counter=status & 3)


def read_word(audio, at: int, shift: int = 0) -> int:
    """The twelve bits at sample `at`, as a number."""
    return number(tone_bits(audio, at, 12, shift=shift))


def peer_word(audio, at: int, shift: int) -> int | None:
    """The control signal at `at`, with at most one wrong bit, or None."""
    got = read_word(audio, at, shift)
    return next((w for w in (CS1, CS2, CS3, CS4) if (got ^ w).bit_count() <= 1), None)


# --- both stations, from the published timing ----------------------------------

def bursts(d: int, cycles: int = 3) -> list[SimpleNamespace]:
    """Caller sending, then the called station, then the caller, `cycles` each.

    The caller keeps its own clock and moves only by TURN_N when it yields. The
    called station keeps a clock `d` behind the caller's. `cycle` is the count
    that names the tone sense.
    """
    out = []

    def add(who, what, at, cycle):
        out.append(SimpleNamespace(who=who, what=what, at=at, sense=cycle & 1, cycle=cycle,
                                   end=at + (WORD_N if what == "answer" else PACKET_N)))

    for c in range(cycles):
        add("caller", "packet", c * CYCLE_N, c)
        # The last answer due is the called station's own packet, headed by CS3.
        add("called", "answer" if c < cycles - 1 else "packet", c * CYCLE_N + PACKET_N + d, c)
    for c in range(cycles, 2 * cycles):
        at = c * CYCLE_N + TURN_N
        last = c == 2 * cycles - 1
        # Taking the turn back, the caller's packet stands where its answer was due.
        add("caller", "packet" if last else "answer", at, c)
        add("called", "answer" if last else "packet",
            at + (PACKET_N if last else WORD_N) + d, c)
    return out


def answers(d: int, cycles: int = 3):
    """(packet, answer) pairs: every answer beside the packet it follows."""
    log = bursts(d, cycles)
    return [(a, b) for a, b in zip(log, log[1:]) if a.what == "packet" and a.who != b.who]


# --- hfmodem's sending side, without a radio ----------------------------------

def caller_grid(d_ms: float | None = None, *, anchor: int = 0) -> onair._MasterGrid:
    """hfmodem's grid as a caller, cycle 0 starting at `anchor`."""
    g = onair._MasterGrid(anchor, CYCLE_N, round(onair.TX_OFFSET_S * FS), packet_n=PACKET_N,
                          cs_n=WORD_N, d_max_n=onair._d_max_n(1.25, .040))
    if d_ms is not None:
        g.d_n, g.acquired, g.corroborated = d_ms * FS / 1e3, True, True
    return g


def dry_tx(outdir) -> onair.RadioTx:
    return onair.RadioTx(transmit=False, outdir=outdir, settle=.040)


def written(outdir) -> list[np.ndarray]:
    """Every transmission the dry transmitter wrote, in order."""
    out = []
    for path in sorted(outdir.glob("tx_*.wav")):
        with wave.open(str(path)) as f:
            assert f.getframerate() == FS and f.getsampwidth() == 2
            pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
            pcm = pcm.reshape(-1, f.getnchannels())
        out.append(pcm.astype(np.float32).mean(axis=1) / 32768)
    return out


class Link:
    """hfmodem calling, one control signal a cycle, keying into wav files."""

    def __init__(self, outdir):
        self.dir, self.tx, self.grid = outdir, dry_tx(outdir), caller_grid(90)
        self.host = ptc.PtcHost(peer=self.tx, mycall="W9SSJ")
        self.tx.attach(self.host)
        self.host.stay_in_pactor1 = True
        self.slot = 0
        self.tx.aim(self.grid, 0)
        self.host.arq.on_host_connect("W9SSJ", "K7ABC")
        self.host.arq.on_host_data(bytes(range(65, 91)) * 12)

    def hear(self, cs: int) -> list[tuple[int, int, dict]]:
        """What goes out in the cycle after `cs`: (slot, baud, what the peer reads)."""
        self.slot += 1
        self.tx.aim(self.grid, self.slot)
        before = len(written(self.dir))
        self.host.on_rx_event(onair.rxfront.Event(0, "cs", "", protocol="PACTOR-1", cs=cs))
        self.host.arq.on_cycle()
        return [self._read(audio) for audio in written(self.dir)[before:]]

    def _read(self, audio):
        assert abs(audio.size - PACKET_N) <= FS // 50, "not a data packet"
        for baud in (100, 200):
            got = peer_read(audio, shift=self.slot & 1, baud=baud)
            if got["ok"]:
                return self.slot, baud, got
        raise AssertionError(f"slot {self.slot}: a strict station reads nothing")


@pytest.fixture
def link(tmp_path):
    return Link(tmp_path)


def _read_sense(audio, baud=100) -> int:
    """The sense a strict station reads this packet in; exactly one works."""
    [sense] = [s for s in (0, 1) if peer_read(audio, shift=s, baud=baud)["ok"]]
    return sense


def _sent_in(outdir, slots, grid=None) -> list[int]:
    """The sense of a data packet keyed in each of `slots`, read from its audio."""
    tx, grid = dry_tx(outdir), grid or caller_grid()
    for slot in slots:
        tx.aim(grid, slot)
        tx.send_p1_packet(b"sense", 100, 1)
    return [_read_sense(a) for a in written(outdir)]


# --- the reader itself --------------------------------------------------------

def test_the_reader_agrees_with_the_published_example():
    packet = bytes.fromhex("31773973736a0d1e01cd12")
    assert x25(packet) == ACCEPT_FCS
    assert packet[-2:] == x25(packet[:-2]).to_bytes(2, "little")


@pytest.mark.parametrize("covered,result", INVERTED_FCS.items())
def test_an_inverted_packet_gives_the_value_of_its_length(covered, result):
    body = bytes(range(covered - 2))
    packet = body + x25(body).to_bytes(2, "little")
    assert x25(bytes(b ^ 0xFF for b in packet)) == result


def test_the_reader_and_our_table_name_the_same_words():
    assert [pactor1.CONTROL_SIGNALS[i] for i in (ACK_A, ACK_B, pactor1.CS_CHANGEOVER, SPEED)] \
        == [CS1, CS2, CS3, CS4]


# --- the first packet ---------------------------------------------------------

def test_the_first_packet_carries_our_call(link):
    [(slot, baud, got)] = link.hear(SPEED)
    assert baud == 100
    assert got["data"] == b"1w9ssj\r\x1e"
    assert got["fcs"] == ACCEPT_FCS
    assert got["bytes"][1:] == bytes.fromhex("31773973736a0d1e01cd12")
    status = got["status"]
    assert got["counter"] == 1 and (status >> 2) & 3 == 0
    assert not status & 0x40 and not status & 0x80
    assert (got["counter"] - 0) % 4 == 1        # new to a station expecting 0


def test_the_first_packet_in_the_other_sense_is_refused(link):
    link.hear(SPEED)
    audio = written(link.dir)[-1]
    other = peer_read(audio, shift=(link.slot & 1) ^ 1)
    assert not other["ok"] and other["fcs"] == INVERTED_FCS[11]


# --- the sense follows the cycle ----------------------------------------------

@pytest.mark.parametrize("step", [1, 2, 3])
def test_the_sense_is_the_cycles_however_often_we_send(tmp_path, step):
    slots = [k * step for k in range(7)]
    sent = _sent_in(tmp_path, slots)
    assert sent == [s & 1 for s in slots]
    per_transmission = [k & 1 for k in range(7)]
    wrong = sum(a != b for a, b in zip(sent, per_transmission))
    assert wrong == {1: 0, 2: 3, 3: 0}[step]


def _call_senses(outdir) -> list[int]:
    """Four calls: the first before there is a grid, the rest on it."""
    tx = dry_tx(outdir)
    tx.connect_burst("W9SSJ", "K7ABC")
    grid = caller_grid()
    for slot in (1, 2, 3):
        tx.aim(grid, slot)
        tx.connect_burst("W9SSJ", "K7ABC")
    heads = [number(tone_bits(a, 0, 8)) for a in written(outdir)]
    assert heads[0] in (0x55, 0xAA)
    assert set(heads) <= {heads[0], heads[0] ^ 0xFF}
    normal = pactor1.connect_frame_bytes("K7ABC")[0][0]
    return [int(h != normal) for h in heads]


def test_the_first_call_is_cycle_zero(tmp_path):
    senses = _call_senses(tmp_path)
    assert senses == [0, 1, 0, 1]
    from_the_second_call = [0] + [n & 1 for n in range(3)]
    assert from_the_second_call == [0, 0, 1, 0] != senses


def test_moving_the_grid_leaves_every_sense_alone(tmp_path):
    grid = caller_grid(90)
    slots = range(8)
    before = [grid.shift(s) for s in slots]
    grid.anchor += 17000
    assert [grid.shift(s) for s in slots] == before
    grid.reverse(to_iss=False)
    assert [grid.shift(s) for s in slots] == before
    grid.reverse(to_iss=True)
    grid.anchor += CYCLE_N // 2
    assert [grid.shift(s) for s in slots] == before == [bool(s & 1) for s in slots]
    assert _sent_in(tmp_path, slots, grid) == [s & 1 for s in slots]


def test_packets_keyed_in_later_cycles_read_in_the_sense_of_those_cycles(tmp_path):
    tx, grid = dry_tx(tmp_path), caller_grid()
    cycles = (6, 8, 10, 12)
    for n, cycle in enumerate(cycles):
        tx.aim(grid, cycle)
        tx.send_p1_packet(b"cycle%d" % n, 100, n)
    for n, (cycle, audio) in enumerate(zip(cycles, written(tmp_path), strict=True)):
        got = peer_read(audio, shift=cycle & 1)
        assert got["ok"] and got["counter"] == n and got["data"].startswith(b"cycle%d" % n)


# --- the sense taken from the other station -----------------------------------

def _one_cycle_out():
    """A grid whose count is one off the other station's."""
    grid = caller_grid(90)
    grid.shift_slot = 1
    return grid


def test_a_count_one_cycle_out_is_wrong_in_every_cycle():
    grid = _one_cycle_out()
    assert sum(grid.shift(s) != bool(s & 1) for s in range(8)) == 8


def _hear_sense(grid, tx, cycle, sense):
    """A CS1 on the air in `cycle`, read from audio, and what we make of its sense."""
    audio = np.pad(pactor1.control_signal(ACK_A, invert=bool(sense)), 4800)
    cs = p1rx.cs_anchored(audio, 4800 / FS)
    assert (cs.index, cs.errors, cs.sense) == (ACK_A, 0, sense)
    rx = SimpleNamespace(
        host=SimpleNamespace(protocol=spec.Protocol.PACTOR1),
        cs_log=[SimpleNamespace(sense=cs.sense, protocol=spec.Protocol.PACTOR1)])
    tx.aim(grid, cycle)
    onair._align_shift(grid, rx, tx, cycle, grid.rx_due(cycle))


def test_one_control_signal_corrects_the_count(tmp_path, capsys):
    grid, tx = _one_cycle_out(), dry_tx(tmp_path)
    tx.p1_setup_phase = "reply"
    _hear_sense(grid, tx, 3, 1)
    assert "SHIFT REALIGNED" in capsys.readouterr().out
    assert [grid.shift(s) for s in range(8)] == [bool(s & 1) for s in range(8)]
    _hear_sense(grid, tx, 4, 0)
    assert "SHIFT REALIGNED" not in capsys.readouterr().out
    assert [grid.shift(s) for s in range(8)] == [bool(s & 1) for s in range(8)]
    for cycle in (4, 5):
        tx.aim(grid, cycle)
        tx.send_p1_packet(b"after", 100, 1)
    for cycle, audio in zip((4, 5), written(tmp_path), strict=True):
        assert peer_read(audio, shift=cycle & 1)["ok"]
        assert peer_read(audio, shift=cycle & 1 ^ 1)["fcs"] == INVERTED_FCS[11]


@pytest.mark.parametrize("sense", [0, 1])
def test_our_packet_follows_the_sense_we_heard(tmp_path, sense):
    grid, tx = caller_grid(90), dry_tx(tmp_path)
    tx.p1_setup_phase = "reply"
    _hear_sense(grid, tx, 3, sense)
    tx.send_p1_packet(b"heard", 100, 1)
    [audio] = written(tmp_path)
    assert peer_read(audio, shift=sense)["ok"]
    assert peer_read(audio, shift=sense ^ 1)["fcs"] == INVERTED_FCS[11]


# --- sequences of answers -----------------------------------------------------

@pytest.mark.parametrize("heard,numbers", [
    ([ACK_A] * 6, [1] * 6),
    ([SPEED] * 6, [1] * 6),
    ([ACK_A, ACK_B] * 3, [1, 2, 3, 0, 1, 2]),
    ([ACK_A] + [SPEED] * 3 + [ACK_A] * 11, [1] * 4 + [2] * 11),
], ids=["first packet not read", "the same at 100 baud", "working link",
        "rejected at 200 baud, then taken"])
def test_packet_numbers_follow_the_answers(link, heard, numbers):
    sent = [link.hear(cs) for cs in heard]
    assert [len(s) for s in sent] == [1] * len(heard)
    assert [s[0][2]["counter"] for s in sent] == numbers


def test_a_link_nobody_acknowledges_comes_down_to_100_baud_and_stays(link):
    sent, bauds = [], []
    for cs in [ACK_A] * 5 + [SPEED] * 15:
        sent.append(link.hear(cs))
        bauds.append(link.host.p1_baud)
    assert max(map(len, sent)) == 1
    assert bauds == [200] * 4 + [100] * 16
    assert [baud for s in sent for _, baud, _ in s] == \
        [baud for s, baud in zip(sent, bauds) if s]
    assert sum(map(bool, sent)) >= 14


# --- the sense across a change of direction -----------------------------------

@pytest.mark.parametrize("d_ms", [40, 90, 130])
def test_every_burst_arrives_in_the_sense_its_hearer_counts(d_ms):
    log = bursts(round(d_ms * FS / 1e3))
    # Each hearer counts its own cycles: one more for every burst it sent.
    for who in ("caller", "called"):
        heard = [b.sense for b in log if b.who != who]
        assert heard == [n & 1 for n in range(len(heard))]
    for packet, answer in answers(round(d_ms * FS / 1e3)):
        assert (answer.sense == packet.sense) == (packet.who == "caller")


def test_our_grid_changes_direction_as_the_model_does():
    d = 90 * FS // 1000
    grid = caller_grid(90)
    for slot in (4, 5, 6):
        assert grid.boundary(slot) < grid.rx_due(slot) < grid.boundary(slot + 1)
        assert grid.rx_due(slot) - grid.boundary(slot) - PACKET_N == d
    grid.reverse(to_iss=False)
    for slot in (7, 8, 9):
        if slot == 7:       # the packet that took the turn, where our answer was due
            packet = 6 * CYCLE_N + PACKET_N + d
        else:
            packet = grid.rx_due(slot - 1)
        assert grid.boundary(slot) - (packet + PACKET_N) == 80 * FS // 1000
        # That packet was sent in the cycle before, in that cycle's sense.
        assert grid.shift(slot) != grid.shift(slot - 1)


@pytest.mark.parametrize("sense", [0, 1])
def test_an_answer_in_the_packets_own_sense_is_refused(sense):
    packet, answer = next((p, a) for p, a in answers(4320)
                          if p.who == "called" and p.sense == sense)
    assert answer.sense == sense ^ 1
    right = pactor1.control_signal(ACK_A, invert=bool(answer.sense))
    left = pactor1.control_signal(ACK_A, invert=bool(packet.sense))
    assert peer_word(right, 0, answer.sense) == CS1
    assert peer_word(left, 0, answer.sense) is None
