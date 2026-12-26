# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A grant commands the next transmit slot, and every one after it.

WS8EOC granted PACTOR-3 on 2026-09-11 and held `0x59A` for thirteen consecutive
cycles while this station put four entry packets on slots 40, 42, 43 and 46 --
gaps of two, one and three, never two in a row, the first of them 3.75 s after
the grant commanded it. The transcript is
`data/evidence/61ab6b9a49ee86f0db6757fba9bd7fb45681a104b30dd4e4a50d2bc691039cae/evening-E01-ws8eoc-p3-short.log`; the reconstruction is
`data/evidence/12edd3752e80d0509de952a84d93243ef36257236dd00cf6c92ac84c6a378785/`.

Nothing in the suite could fail that way, and the reason was one line:
`test_grid._Bench.samples` returned the bench clock, so the converter and the
block-quantised delivered count -- the two numbers the admission guard is the
difference of -- were one number. Separated, the room a cycle has between its
last read and the guard is a sawtooth of one callback block on a raster of
468.75 blocks to the slot, and a cycle whose pre-key work sits on the threshold
loses one slot in four, deterministically. That is the arm.

THE GUARD IS NOT THE FAULT AND IS NOT RELAXED HERE. It caught a burst that would
otherwise have been clamped 29.4 ms into the peer's raster (`SLOT 39 IS GONE`),
which is what it is for. What this scene asks is that the budget it polices be
one the cycle can meet: `onair.TX_ADMIT_RESERVE_S`, measured, held between the
last read and the key. The negative control sets it to zero and loses the slots
again.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.tests.shrike.entry_reply_policy import observe_entry_policy, assert_entry_policy

from hfmodem.shrike import onair, pactor1, rxfront, spec

from hfmodem.tests.shrike.test_grid import (
    FS, SLOT_N, _Bench, _run, _session, check)

# The arm's own line, less the device and rig arguments the bench supplies.
# WS8EOC's is a gateway mail arm: --no-p3-fallback keeps entering through the
# grant run, and still follows the gateway's P1 break-in on the unconfirmed entry.
ARM = ("--p1-grant-only", "--p1-status-bits45", "3", "--p3-entry", "template",
       "--announce-lower", "--p3-entry-stagger", "--p3-entry-rise",
       "--no-long-cycle", "--retries", "6", "--p3-entry-delay", "0", "--no-p3-fallback")
# The recorded budget-failure scenes used zero entry delay. Keep that explicit
# now that normal sessions restore 4.875 ms before the entry pulse.

# Where the gateway starts commanding PACTOR-3, counted in our own carriers: far
# enough in that the link is CONNECTED and this station is the ISS, which is the
# only state `ptc.PtcHost._take_grant` acts on a grant in.
GRANT_AT = 6

# ...and the cycles it says nothing at all, which is what releases the receive
# window on a real link (`_MasterGrid.MAX_MISSES`). WS8EOC's own release landed
# between the first entry and the second -- `receive window released after 3
# cycles (nothing heard)` -- after which the anchored reader stood 145 ms early
# of every answer the session went on to measure.
QUIET = range(GRANT_AT + 1, GRANT_AT + 4)

# ...and where it takes the channel back, which is what carries this scene from
# the packets we key to the codewords we answer with. The entry budget is spent
# by then and the link has gone back to PACTOR-1 data packets.
TAKEOVER_AT = GRANT_AT + 12

# THE TURNAROUND THIS SCENE'S PEER ANSWERS IN, and it is WS8EOC's own rather than
# the nominal `_Bench.D_S` inherits from `D_NOMINAL_S`. The arm measured 93 to
# 100 ms and `PEER_TURNAROUND_S` puts the corpus median at 96. It is worth naming
# rather than defaulting: the readable band has a ceiling
# (`onair._budget`'s `latest`, 107 ms at this settle once the admission reserve
# is paid), a peer close to it is measuring that ceiling rather than this scene's
# placement, and the answer position is what the receive-window checks below turn
# on.
D_S = 0.090

# THE PRE-KEY WORK, CHARGED WHERE THE ARM PAID IT: between the cycle's last read
# and the admission check. 8.67 ms, inside the 7.0-16.8 ms the arm's own printed
# figures put there (`40 - lead` over 29 keyings of that arm's own, median
# 9.1) and above the 6.23 ms the isolated reproduction reached with none of the
# arm's real overheads.
#
# AND IT IS ONE BLOCK OF THE SAWTOOTH BELOW THE BUDGET, WHICH IS THE POINT.
# `clamp_late` is taken on the delivered count, always a multiple of `_blk`, so
# the room a cycle actually has before the guard trips is
# `4 * _blk - (boundary % _blk)` -- four values 32 samples apart on a raster of
# 60000 = 468.75 blocks. 416 exceeds the smallest of those four and no other,
# whatever phase the connect burst leaves the anchor on, so at zero reserve
# exactly one slot in four is lost and the arithmetic says which.
PREKEY_N = 4 * 128 - 96


def _gateway(*, grant_at: int, quiet: range, takeover_at: int,
             answers: list[int]):
    """WS8EOC: it answers on ITS OWN raster, grants, and then holds the grant.

    NOT REACTIVE TO OUR PACKET LENGTH, which is the whole of what this scene
    measures the receive window against. `test_grid._answer` replies `d` after
    our carrier drops, so a station that shortens its packet by 150 ms is
    answered 150 ms sooner and no anchor can ever be wrong. A real peer holds a
    free-running cycle grid: measured on this arm, seven sample-indexed answers
    across a PACTOR-1-to-PACTOR-3 upgrade, all of them 1052.0 to 1065.2 ms after
    OUR slot boundary while our own packet went from 960 ms to 810.

    So the first answer fixes the instant and every one after it is that instant
    plus whole slots. `quiet` is the fade that releases the window.
    """
    def make(shift):
        comb: list[int] = []

        def put(bench: _Bench, rf_end: int) -> None:
            if bench.answered:
                return
            bench.answered = True
            n = len(bench.emissions)
            if not comb:
                comb.append(rf_end + bench.d_n)
            while comb[0] <= rf_end:
                comb[0] += SLOT_N
            at = comb[0]
            if n in quiet:
                return
            if n >= takeover_at:
                burst = onair._trim_silence(np.asarray(pactor1.breakin_signal(
                    b"BK DE K7ABC", 100, invert=bool(shift()),
                    lead_s=0, tail_s=0), np.float32))
            else:
                word = (pactor1.CS_SPEED if n == 1 else
                        pactor1.CS_59A if n >= grant_at else
                        (pactor1.CS_ACK_A if n % 2 else pactor1.CS_ACK_B))
                burst = onair._trim_silence(np.asarray(
                    pactor1.control_signal(word, invert=bool(shift())),
                    np.float32))
            end = min(at + burst.size, bench.audio.size)
            if end > at:
                bench.audio[at:end] += burst[:end - at]
                answers.append(at)
        return put
    return make


@contextlib.contextmanager
def _acquire_cut(on: bool):
    """`_SessionRx.control_collect_until`, which this arm flew without.

    An entry's reply is now read to the key, the sweep having moved onto the
    first bridge (`acquire_ahead`), so on this campaign it returns the key's own
    deadline. Off is the budget the campaign flew on; on is the one it flies on
    now.
    """
    was = onair._SessionRx.control_collect_until
    if not on:
        onair._SessionRx.control_collect_until = (
            lambda self, until, now, raster: until)
    try:
        yield
    finally:
        onair._SessionRx.control_collect_until = was


@contextlib.contextmanager
def _reserve(seconds: float):
    was = onair.TX_ADMIT_RESERVE_S
    onair.TX_ADMIT_RESERVE_S = seconds
    try:
        yield
    finally:
        onair.TX_ADMIT_RESERVE_S = was


def _arm(reserve: float, *, acquire_cut: bool = False) -> dict:
    answers: list[int] = []
    with _reserve(reserve), _acquire_cut(acquire_cut):
        got = _session(cycles=6, hold=40, charge=0, decode=True, peer=False,
                       seconds=300.0, keep_upgrade=True, prekey_n=PREKEY_N,
                       d=D_S, extra_argv=ARM,
                       answer=_own_raster(None, answers))
    got["answers"] = answers
    return got


def _own_raster(give_way, answers):
    """After the fade the gateway repeats CS3 even across a missed reply."""
    def make(shift):
        opening = _gateway(grant_at=GRANT_AT, quiet=QUIET,
                           takeover_at=TAKEOVER_AT, answers=answers)(shift)
        turns = acks = 0
        laid = False

        def put(bench, rf_end):
            nonlocal turns, acks, laid
            if len(bench.emissions) < TAKEOVER_AT:
                opening(bench, rf_end)
            elif not laid:
                opening(bench, rf_end)
                laid = True
                start = answers[-1]
                for at in range(start + SLOT_N, bench.audio.size - SLOT_N, SLOT_N):
                    bench.audio[at:at + SLOT_N] = bench.audio[start:start + SLOT_N]
            elif rf_end - bench.emissions[-1][0] > FS // 2:
                turns += 1
                if give_way is not None and turns >= give_way:
                    bench.audio[rf_end:] = 0
                    word = pactor1.CS_ACK_B if acks % 2 else pactor1.CS_ACK_A
                    acks += 1
                    audio = onair._trim_silence(pactor1.control_signal(word, invert=bool(shift())))
                    at = rf_end + bench.d_n
                    bench.audio[at:at + audio.size] += audio
        return put
    return make


class Times(NamedTuple):
    """Simulated CPU time of each read, in ms."""
    scan: float
    flush: float
    upgrade: float
    control: float


# Twice the 95th percentile of tools/measure_pactor_reads.py on a fast laptop
# and on a small four-core station computer.
LAPTOP = Times(8.8, 67.1, .1, 2.3)
STATION = Times(20.8, 177.5, .1, 5.2)
# Final capture to admission took 0.68 ms at worst on the station computer. Its
# PTT line came up a median 1.4 ms behind schedule on the air. Twice the sum.
RASTER_PREKEY_N = 200


def _raster_arm(give_way, times=LAPTOP):
    answers = []
    with observe_entry_policy() as evidence:
        got = _session(cycles=6, hold=40, charge=0, decode=True, peer=False,
                       seconds=300., keep_upgrade=True, prekey_n=RASTER_PREKEY_N,
                       flush_n=round(times.flush * FS / 1000),
                       scan_n=round(times.scan * FS / 1000),
                       upgrade_n=round(times.upgrade * FS / 1000),
                       cs_n=round(times.control * FS / 1000),
                       refill_below=8, d=D_S, extra_argv=ARM,
                       answer=_own_raster(give_way, answers))
    got.update(answers=answers, entry_policy=evidence)
    return got


def _keyed(got: dict, what: str) -> list[dict]:
    """The bursts of one kind that actually reached the air, in the order flown."""
    return [b for b in got["bursts"] if what in b["what"] and not b["refused"]]


def _slots(bursts: list[dict]) -> list[int]:
    return [b["slot"] for b in bursts]


def _owed(got: dict) -> int | None:
    """The slot the grant commands: one on from the packet it arrived behind.

    "Die Gegenstation sendet daraufhin im naechsten Sendeblock" -- the grant
    acknowledges the packet it answers and commands the granted station's very
    next burst (`ptc.PtcHost._take_grant`, pactor3.md §17.1), which the driver
    restates as `0x59A grant -> PACTOR-3 entry packet in the next transmit slot`.
    """
    prior = None
    for b in got["bursts"]:
        if "ENTRY" in b["what"]:
            return prior
        prior = b["slot"]
    return None


def _through_the_entries(got: dict) -> str:
    """The log down to the last entry keyed, and no further.

    What the session does with its slots forty cycles later, holding a link as
    the IRS, is `onair.REGRID_RESERVE_S`'s budget rather than this one.
    """
    lines = got["log"].splitlines()
    last = [i for i, ln in enumerate(lines) if "ENTRY" in ln and "keying" in ln]
    return "\n".join(lines[:last[-1] + 1] if last else lines)


def _why(log: str) -> str:
    return "; ".join(ln.strip() for ln in log.splitlines()
                     if onair.LATE_KEY in ln or onair.SLOT_GONE in ln
                     or onair.SHORT_OF_THE_FLOOR in ln) or "clean"


def a_granted_entry_keys_every_slot_it_is_owed() -> None:
    """Initial entry keeps its slot; later yields retain full replies.

    Each yielded slot keeps the keyed P1 reply's complete 120-ms word.
    """
    print("\nA granted PACTOR-3 entry keys every slot the grant commands")
    with observe_entry_policy() as evidence:
        got = _arm(onair.TX_ADMIT_RESERVE_S, acquire_cut=True)
    got["entry_policy"] = evidence
    check("the gateway's grant was read", "0x59A grant" in got["log"])
    entries = _keyed(got, "ENTRY")
    slots = _slots(entries)
    owed = _owed(got)

    check("the grant is answered with an entry on the slot it commands",
          owed is not None and slots[:1] == [owed + 1],
          f"the packet the grant answered keyed on slot {owed}, "
          f"entries on {slots}")

    assert_entry_policy(got)
    assert len(slots) >= 3

    check("...every one of them on its boundary, to the sample",
          bool(entries) and all(b["first"] == b["boundary"] for b in entries),
          f"{[b['first'] - b['boundary'] for b in entries]} samples")

    upto = _through_the_entries(got)
    check("...with nothing re-aimed, handed back or short of the listen floor "
          "anywhere between the call and the last entry",
          onair.LATE_KEY not in upto and onair.SLOT_GONE not in upto
          and onair.SHORT_OF_THE_FLOOR not in upto, _why(upto))

    # ...AND THE FADE THAT RELEASED THE WINDOW ACTUALLY HAPPENED, or the window
    # check above is asking nothing: the arm's reader moved 145 ms the cycle
    # after `receive window released`, and a scene the peer never faded in would
    # never reach that line.
    check("...with the receive window released mid-run, which is where the "
          "reader moved on the air",
          "receive window released" in upto,
          "released" if "receive window released" in upto
          else "the peer's fade never released it")

    # THE WINDOW IN FRONT OF EACH KEY. `rx_ref_n` is the transmission `d` was
    # measured against, and the peer above answers on its own raster rather than
    # on our packet -- so an upgrade that shortens what we key by 150 ms must not
    # move the reader. The arm's moved 145 ms the cycle after its window was
    # released, and the thirteen grants behind it were never read again.
    # Against the ENTRIES' OWN boundaries, not the session's final anchor: every
    # role reversal behind the run rotates the grid 840 ms, so the raster the
    # session ends on is not the one these cycles were keyed on.
    first, last = entries[0]["boundary"], entries[-1]["boundary"]
    heard = sorted({round((at - first) % SLOT_N / FS * 1e3)
                    for at in got["answers"] if first <= at <= last + SLOT_N})
    windows = [round((b["rx_due"] - b["boundary"]) / FS * 1e3) for b in entries]
    check("the window in front of every entry is aimed where the peer actually "
          "answers, across the release and the upgrade both",
          bool(windows) and bool(heard)
          and all(min(heard) - 40 <= w <= max(heard) + 40 for w in windows),
          f"windows {windows} ms past the boundary, answers {heard} ms")

    _assert_raster(got, None)


def the_reserve_is_what_buys_those_slots() -> None:
    """NEGATIVE CONTROL. A guard test that cannot fail is not a guard test.

    Zero reserve is the arithmetic that flew: the cycle's last read is scheduled
    at `boundary - settle_n` and the admission check is taken at
    `boundary - key_notice`, so everything between them has 8 ms plus whatever
    the callback phase happens to leave. Same scene, same charge, same peer.

    WHAT IT COSTS IS THE BOUNDARY ITSELF, and it used to be the slot. An overrun
    inside `onair.KEY_CLAMP_TOL_S` now keys where the converter can rather than
    stepping two slots to keep its polarity, so the run above survives -- and
    what the reserve buys is the thing the positive scene asserts to the sample:
    every entry ON its boundary. Without it they come up inside one, and the
    four-slot sawtooth is still there in WHICH of them do.

    ON THE ARM'S OWN BUDGET, which is what `_acquire_cut(False)` restores.
    """
    print("\nNEGATIVE CONTROL: the same scene with no measured reserve")
    got = _arm(0.0)
    entries = _keyed(got, "ENTRY")
    into = {b["slot"]: b["first"] - b["boundary"] for b in entries}
    late = [s for s, off in into.items() if off]
    check("without the reserve the entries no longer key on their boundary",
          bool(late),
          f"entries on {_slots(entries)}, {sorted(set(into.values()))} samples off")
    check("...and the ones that miss share one residue mod 4, which is the "
          "128-frame callback grid beating against the 1.25 s raster",
          bool(late) and len({s % 4 for s in late}) == 1,
          f"late {late}, residues {sorted({s % 4 for s in late})}")


def test_a_granted_entry_keys_every_slot_it_is_owed() -> None:
    assert _run(a_granted_entry_keys_every_slot_it_is_owed)


def test_the_reserve_is_what_buys_those_slots() -> None:
    assert _run(the_reserve_is_what_buys_those_slots)


def _assert_raster(got, give_way, late_n=0):
    entries = assert_entry_policy(got)
    assert _slots(entries) == list(range(GRANT_AT, TAKEOVER_AT))
    assert _owed(got) == GRANT_AT - 1
    assert "receive window released" in _through_the_entries(got)
    bursts = got["bursts"]
    assert not any(b["refused"] for b in bursts)
    assert len(got["bench"].emissions) == len(bursts)
    assert onair.SLOT_GONE not in got["log"]
    after = [b for b in bursts if b["slot"] >= TAKEOVER_AT]
    last = {None: 70, 1: 68, 2: 67, 3: 68}[give_way]
    assert _slots(after[:-1]) == list(range(TAKEOVER_AT, last + 1))
    assert all(0 <= b["first"] - b["boundary"] <= late_n for b in after)
    assert after[-1]["what"].startswith("ID ")
    assert _slots(_keyed(got, "P1 CS1")) == (
        list(range(18, 60)) + ([] if give_way == 1 else [62, 63, 64]))
    assert _slots(_keyed(got, "P1 CS2")) == ([61, 62, 63, 64] if give_way == 1 else [61])
    retry_end = {None: 70, 1: 66, 2: 65, 3: 66}[give_way]
    assert _slots(_keyed(got, "P1 BREAK-IN")) == [60, *range(65, retry_end + 1)]
    if give_way is None:
        # Slot 71 listens through expiry of the QRT placement budget.
        assert "hold 67 slot 71," in got["log"]
        assert "goodbye could not be placed -> link down" in got["log"]
        assert not _keyed(got, " QRT")
        assert after[-1]["slot"] == 72
    else:
        # One slot receives the terminal ACK. The ID guard clears two
        # further projections of that word before the long CW transmission.
        assert _slots(_keyed(got, "P1 pkt#"))[-2:] == [last - 1, last]
        assert _slots(_keyed(got, " QRT")) == [last]
        assert "the goodbye was acknowledged" in got["log"]
        assert f"slot {last + 1}, CS due" in got["log"]
        assert got["log"].count("ID W9SSJ waits a slot past our peer") == 2
        assert after[-1]["slot"] == last + 4


@pytest.mark.parametrize("times, late_n", [(LAPTOP, 0), (STATION, 64)],
                         ids=["laptop", "station"])
@pytest.mark.parametrize("give_way", [None, 1, 2, 3])
def test_every_owed_slot_is_keyed_whether_or_not_the_peer_gives_way(give_way, times, late_n):
    _assert_raster(_raster_arm(give_way, times), give_way, late_n)


@pytest.mark.parametrize("arrival", ["on time", "short turn", "last block", "echo"])
def test_held_packet_uses_the_last_readable_block(tmp_path, arrival):
    live = _Bench(seconds=3)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.040)
    host = onair.PtcHost(peer=tx, mycall="W9SSJ")
    host.arq.role, host.arq.dxcall = onair.IRS, "K7ABC"
    host.arq._enter_connected()
    rx = onair._SessionRx(host)
    tx.live, tx.sessrx = live, rx
    packet = pactor1.packet_signal(b"test", 100, lead_s=0, tail_s=0)
    cs = round(spec.P1_CS_S * FS)
    grid = onair._MasterGrid(0, SLOT_N, 0, packet_n=packet.size, cs_n=cs,
                             d_max_n=onair._d_max_n(spec.CYCLE_SHORT_S, tx.settle))
    grid.sending = False
    grid.d_n = round((.060 if arrival == "short turn" else D_S) * FS)
    boundary = tx.aim(grid, 1)
    live.pos = live.now = cs
    rx.skip(cs / FS)
    settle = round(tx.settle * FS)
    close = boundary - onair._prekey_lead(live, settle)
    last = close // live._blk * live._blk
    at = grid.rx_due(0)
    if arrival != "last block":
        live.audio[at:at + packet.size] = packet
    if arrival in ("last block", "echo"):
        live.audio[last - packet.size:last] += packet * (.34 if arrival == "echo" else 1)
    rx.new_cycle()
    empty = live.audio[:0]
    scans = []
    decoder = rxfront.decode_expected_p1_packet

    def decode(audio, memory=None):
        event = decoder(audio, memory)
        scans.append((live.pos, cs + audio.size, event is not None, memory is rx.p1_memory))
        return event

    with (patch.object(rxfront, "decode_expected_p1_packet", decode),
          patch.object(tx, "send_p1_cs") as reply):
        read = onair._read_hold(
            live, grid, tx, host, rx, 1, boundary, boundary, empty, cs, settle,
            prefix=empty, prefix_at=cs, flowing=True, quiet=False, listen=False,
            args=SimpleNamespace(replay=True), h=1, final_listen=False)
    assert read.seg_start == cs and live.pos == last
    assert np.array_equal(read.whole, live.audio[cs:last])
    predicted = at + packet.size
    expected = [(predicted, predicted, arrival != "last block", False)]
    if arrival in ("last block", "echo"):
        expected.append((last, last, True, True))
    assert scans == expected
    assert rx.frame_seen and rx.count == 1
    reply.assert_called_once()
