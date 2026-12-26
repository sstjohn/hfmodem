# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A two-second stall in work no slot waits on costs no slot.

The whole `onair --answer` session of `test_answer_loopback` runs against its
reactive caller on the bench clock, PACTOR-1 only, once clean and once with a
2 s stall (96000 samples) dropped into the session's console mid-link: while
we are the receiving station and, separately, while we are the sending one.
The console is the hold loop's one piece of blocking I/O that the slot never
reads, and a pipe or a disk that stops taking it is how a slow system stalls.

Work done on the hold loop's thread is charged to the bench clock, because
that is the clock the slot is keyed on. Work done on another thread is not:
the loop does not wait for it, and on the air its slots would not either.
"""
from __future__ import annotations

import io
import re
import threading
import time

import pytest

from hfmodem.shrike import onair, ptc
from hfmodem.tests.shrike import test_answer_loopback as loopback

FS = onair.FS
SLOT_N = round(1.25 * FS)
STALL_N = 2 * FS
ASKED = (b"1k7abc\r" + b"THE CALLER HAS A LONGER THING TO SAY, ENOUGH FOR "
         b"SEVERAL PACKETS. " * 2 + b"\r")
SAID = ("THE CALLED STATION ANSWERS AT LENGTH, ALSO ENOUGH FOR SEVERAL "
        "PACKETS. " * 2)

# The line each role's stall rides on, and which of them: the third packet
# the caller's data delivers, read in front of the acknowledgement keyed on
# it, and the third acknowledgement our data draws, read behind our carrier.
STALLS = {"irs": ("HOLD RX (P1 scanned) P1 DATA", 3),
          "iss": ("[host] rx CS ACK", 3)}


class _StalledConsole(io.StringIO):
    """The session's stdout, with one write that takes two seconds."""

    def __init__(self, made: dict, line: str, nth: int):
        super().__init__()
        self.made, self.line, self.nth = made, line, nth
        self.seen = 0
        self.stalled_on = None

    def write(self, s: str) -> int:
        if self.stalled_on is None and self.line in s:
            self.seen += 1
            if self.seen == self.nth:
                self.stalled_on = threading.current_thread()
                if self.stalled_on is threading.main_thread():
                    self.made["air"].spend(STALL_N)
                else:
                    time.sleep(0.05)
        return super().write(s)


def _session(monkeypatch, tmp_path, console=None, made=None):
    """(bench, our host, log, deliveries): each delivery is (bench clock,
    event) as our host's ARQ was handed it."""
    deliveries = []
    on_rx_event = ptc.PtcHost.on_rx_event

    def heard(self, ev, **reading):
        live = getattr(self.peer, "live", None)
        if live is not None:
            deliveries.append((live.now, ev))
        return on_rx_event(self, ev, **reading)

    monkeypatch.setattr(ptc.PtcHost, "on_rx_event", heard)
    monkeypatch.setattr(loopback, "ASKED", ASKED)
    air, host, log = loopback._fly(
        monkeypatch, tmp_path, variant="normal", hz=120.0,
        argv=("--pactor1-only", "--message", SAID), log=console, made=made)
    return air, host, log, deliveries


def _counting(retries: list):
    """`RadioTx._tx` that notes, for each P1 packet it keys, the in-flight
    packet's retries as the ARQ counted them."""
    tx = onair.RadioTx._tx

    def keyed(self, audio, what, *a, **kw):
        result = tx(self, audio, what, *a, **kw)
        packet = self.host.arq._inflight
        if "P1 pkt#" in what and not self.refused:
            retries.append(None if packet is None else packet.retries)
        return result
    return keyed


def _next_key(air, at: int) -> int:
    return min(first for first, _ in air.emissions if first > at)


@pytest.mark.parametrize("role", sorted(STALLS))
def test_a_console_stall_costs_no_slot(monkeypatch, tmp_path, role):
    clean, _, clean_log, _ = _session(monkeypatch, tmp_path / "clean")
    made: dict = {}
    console = _StalledConsole(made, *STALLS[role])
    air, host, log, deliveries = _session(monkeypatch, tmp_path / "stalled",
                                          console, made)
    assert console.stalled_on is not None, log[-3000:]
    assert host.arq.goodbye_acked, log[-3000:]

    # Every slot of the link keyed on its boundary, as the clean run keyed it.
    linked = [first for first, end in air.emissions if end - first < 2 * FS]
    assert {b - a for a, b in zip(linked, linked[1:])} == {SLOT_N}, linked
    assert air.emissions == clean.emissions
    assert not [line for line in log.splitlines()
                if onair.LATE_KEY in line or onair.KEYED_LATE in line]

    # Nothing the caller sent went out twice because of it.
    assert air.caller.sent == clean.caller.sent

    # Everything the caller sent reached our ARQ before our next key: its
    # acknowledgements while we send, and its packets while we receive.
    # Told by when it was handed over, because a scanned packet carries no
    # time of its own; from the first one handed over, and new ones only,
    # because the packets the caller repeated while the link was being set up
    # are the setup's business (and the same in the clean run).
    sent = {"iss": "CS", "irs": "PKT"}[role]
    kind = {"iss": "cs", "irs": "packet"}[role]
    handed = [now for now, ev in deliveries if ev.kind == kind]
    before = None
    for at, end, what in air.caller.sent:
        repeat, before = what == before, what
        if (not what.startswith(sent) or end < handed[0] or repeat and sent == "PKT"
                or end >= air.emissions[-1][0]):
            continue
        key = _next_key(air, end)
        assert any(end <= now < key for now in handed), (what, at, key)


def test_a_word_read_behind_our_carrier_costs_no_slot_and_no_retry(
        monkeypatch, tmp_path):
    """The caller's third ACK to our data is read only behind our next
    carrier, and its answer to that carrier is lost. The ARQ takes the old
    ACK in order; the packet it would key from it at once is held, spends no
    retry, and goes out on the very next slot -- once."""
    clean, _, _, _ = _session(monkeypatch, tmp_path / "clean")
    acks = [at for at, _, what in clean.caller.sent if what.startswith("CS")]
    late, lost = acks[2], acks[3]
    held: list = []
    on = onair._SessionRx._on
    read = onair._read_codeword_at_bursts

    def deliver(self, ev, **kw):
        at = round(ev.t * FS)
        if ev.kind == "cs" and abs(at - lost) < SLOT_N // 4:
            return None
        if ev.kind == "cs" and abs(at - late) < SLOT_N // 4:
            if not held:
                held.append((self, ev, kw))
            return None
        return on(self, ev, **kw)

    def reader(sessrx, *a, **kw):
        if held and held[0] is not None and sessrx.host.peer.live.now > late + round(.12 * FS):
            self, ev, kws = held[0]
            held[0] = None
            on(self, ev, **kws)
        return read(sessrx, *a, **kw)

    made: dict = {}
    retries = []
    monkeypatch.setattr(onair._SessionRx, "_on", deliver)
    monkeypatch.setattr(onair, "_read_codeword_at_bursts", reader)
    monkeypatch.setattr(onair.RadioTx, "_tx", _counting(retries))
    air, host, log, _ = _session(monkeypatch, tmp_path / "late", made=made)
    assert held == [None], held
    assert host.arq.goodbye_acked, log[-3000:]
    assert log.count("ANSWER READ BEHIND OUR CARRIER") == 1, log[-4000:]

    linked = [first for first, end in air.emissions if end - first < 2 * FS]
    assert {b - a for a, b in zip(linked, linked[1:])} == {SLOT_N}, linked
    packets = [int(n) for n in re.findall(r"TX\[\d+\] P1 pkt#(\d)", log)]
    repeats = [i for i, (a, b) in enumerate(zip(packets, packets[1:])) if a == b]
    # One repeat, for the slot whose answer came too late to decide it.
    assert len(repeats) == 1, packets
    # ...and the packet held behind the carrier keyed in the next slot with its
    # retries untouched.
    assert retries[repeats[0] + 2] == 0, (packets, retries)
