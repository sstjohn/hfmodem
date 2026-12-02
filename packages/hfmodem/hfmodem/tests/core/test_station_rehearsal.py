# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The transmit path, end to end, against a card that keeps its own record.

Every other test of the arbiter transmits at the card rate, in card units, into
`ReplayAudio` — a stub that records what it was handed. Two faults lived inside
that blind spot at once: protocol audio was armed without resampling, so ARDOP's
12 kHz would have gone out four times fast and two octaves high, outside the
emission the regulatory gate had just approved; and nothing applied `tx_drive`,
so sabir's peak of 1.415 would have railed a card that clips at 1.0. Neither is
expressible against a stub that only remembers its argument.

So this drives the real `StationAudio`, the real `Rig` and the real `TxArbiter`
against `FakeCard`, which runs the callback on the wall clock at 375 blocks a
second and keeps every block it was handed together with the instant it was
handed one. What reached the transmitter becomes a thing that can be read back:
its rate, its level, its frequency, and where it sits against the keying line —
which is `TimedPtt`, stamping every edge. Nothing here reads the station's own
account of what it did.

Two properties of a real card matter to the timing and are modelled exactly:

  * **The ADC->DAC offset is 1152 samples**, measured on this station's hardware.
    A block the callback writes is not converted for another 24 ms, so *handed to
    the card* and *on the air* are 24 ms apart — the same order as the PTT lead
    being measured. Both are reported, and the one that decides whether a carrier
    is modulated is the second.
  * **The capture hears the transmitter.** What goes into output block `k` comes
    back in capture block `k + 1152/128`, which is what makes the half-duplex
    check a claim about audio rather than about index bookkeeping.
"""
from __future__ import annotations

import sys
import os
import hashlib
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from hfmodem.core import cwid
from hfmodem.core.audio import BurstInvalidated, StationAudio, StreamLane
from hfmodem.core.rates import CARD_RATE_HZ as FS
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.core.regulatory.part97 import Part97
from hfmodem.core.rig import Cat, Rig
from hfmodem.station.arbiter import LIVE, Identity, Refused, TxArbiter, TxRequest
from hfmodem.tests.core.fakerig import FakePtt, FakeRigctld
from hfmodem.tests.core.rehearsal_witness import Witness
from hfmodem.tests.timing import TimingMiss, within

MYCALL = "W9SSJ"
BENCH = Unregulated(because="dress rehearsal, no radio")

#: What `examples/station.toml` ships, which is what the operator runs tonight.
SETTLE_S = 0.04
DRIVE = 0.6

BLOCK = 128
#: The ADC->DAC offset measured on this station: 1152 samples, sigma zero.
OFFSET = 1152

#: What the key-up costs between the settle wait returning and the line moving:
#: one `f` round trip to rigctld, the profile check, and arming the watchdog.
#: Measured at 0.4-0.7 ms against a fake daemon over the loopback. It comes
#: straight off the lead, and a real rigctld's `f` is a serial transaction.
_KEY_COST_S = 0.006

#: How far past the last converted sample the key may still be up. Measured here
#: at 0.1-0.6 ms, which is one sample of waiting plus one ioctl; 10 ms is
#: generous and far under the five seconds of 2026-07-28.
_TAIL_S = 0.010


class _Times:
    def __init__(self, adc, dac):
        self.currentTime = adc
        self.inputBufferAdcTime = adc
        self.outputBufferDacTime = dac


class _Quiet:
    """No xrun. The card's fault paths are `test_audio`'s subject, not this one's."""

    input_overflow = output_underflow = priming_output = False

    def __bool__(self):
        return False


class FakeCard:
    """The PortAudio surface, in real time, on the record.

    It is both the module `StationAudio` imports and the one stream that module
    hands out, because there is one of each and a factory between them would be
    ceremony.

    Deliberately not a way to make a transmission look good. It composes nothing:
    it hands the callback a bed plus whatever the transmitter put on the air 1152
    samples ago, keeps every block in both directions with the instant the
    callback ran, and answers questions about those blocks and nothing else. A
    claim about what the station transmitted is settled against this record.
    """

    def __init__(self, *, bed_hz: float = 1500.0, bed_amp: float = 0.1,
                 offset: int = OFFSET, blocksize: int = BLOCK) -> None:
        if offset % blocksize:
            raise ValueError("the loopback delay must be a whole number of blocks")
        self.offset, self.blocksize = offset, blocksize
        self.bed_hz, self.bed_amp = bed_hz, bed_amp
        self.latency = (offset / 2 / FS, offset / 2 / FS)
        self.active = False
        self.t0 = 0.0
        self.out: list[np.ndarray] = []
        self.inp: list[np.ndarray] = []
        self._cb = None
        self._run = threading.Event()
        self._thread: threading.Thread | None = None

    # -- the surface `StationAudio.open()` uses ----------------------------

    def Stream(self, *, callback, blocksize=BLOCK, **kw):
        self.blocksize = blocksize
        self._cb = self.witness.callback(callback) if getattr(self, "witness", None) and self.witness.enabled else callback
        return self

    def start(self) -> None:
        self.active = True
        self._run.set()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.active = False
        self._run.clear()

    def close(self) -> None:
        self._run.clear()
        if self._thread is not None:
            self._thread.join(timeout=20)

    # -- the clock ---------------------------------------------------------

    def _pump(self) -> None:
        """One block every 2.67 ms, timestamped on the grid rather than on arrival.

        A converter's timestamps step by exactly one block whatever the scheduler
        did with the thread that carries them, and that regularity is the whole
        of what `sample_now()` extrapolates from. Timestamping at wakeup instead
        would put this thread's jitter into the station's clock and then measure
        it back out as the station's.
        """
        b = self.blocksize
        period = b / FS
        lag = self.offset // b
        self.t0 = t0 = time.monotonic()
        n = 0
        while self._run.is_set():
            due = t0 + n * period
            now = time.monotonic()
            if due > now:
                time.sleep(due - now)
            indata = self._capture(n * b, b, lag)
            outdata = np.zeros((b, 1), np.float32)
            self._cb(indata, outdata, b, _Times(due, due + self.offset / FS), _Quiet())
            self.inp.append(indata[:, 0])
            self.out.append(outdata[:, 0].copy())
            n += 1

    def _capture(self, n0: int, n: int, lag: int) -> np.ndarray:
        i = np.arange(n0, n0 + n)
        x = self.bed_amp * np.sin(2 * np.pi * self.bed_hz * i / FS)
        k = len(self.out) - lag
        if k >= 0:
            x = x + self.out[k]
        return x.reshape(-1, 1).astype(np.float32)

    # -- what the transmitter carried --------------------------------------

    @property
    def written(self) -> np.ndarray:
        return np.concatenate(self.out) if self.out else np.zeros(0, np.float32)

    @property
    def heard(self) -> np.ndarray:
        return np.concatenate(self.inp) if self.inp else np.zeros(0, np.float32)

    def carried(self) -> tuple[int, np.ndarray]:
        """The span of non-silence on the output, and the sample it starts at."""
        w = self.written
        nz = np.flatnonzero(w)
        if not len(nz):
            return 0, np.zeros(0, np.float32)
        return int(nz[0]), w[nz[0]:nz[-1] + 1]

    def t_write(self, i: int) -> float:
        """When the card was handed output sample `i`."""
        return self.t0 + (i // self.blocksize) * self.blocksize / FS

    def t_air(self, i: int) -> float:
        """When output sample `i` reaches the converter, 1152 samples later."""
        return self.t0 + (i + self.offset) / FS


class TimedPtt(FakePtt):
    """The keying line, with the instant of every edge that actually took.

    Stamped after the base class has accepted the call, so a refused assert
    leaves no edge — a line that did not move must not read as one that did.
    """

    def __init__(self) -> None:
        super().__init__()
        self.edges: list[tuple[float, bool]] = []

    def assert_(self, on: bool) -> None:
        super().assert_(on)
        self.edges.append((time.monotonic(), on))

    @property
    def up(self) -> float:
        return self.edges[0][0]

    @property
    def down(self) -> float:
        return self.edges[-1][0]


class Bench:
    """One station: the card, the radio, and the arbiter that owns both."""

    def __init__(self, card, audio, rig, ptt, arb, daemon):
        self.card, self.audio, self.rig = card, audio, rig
        self.ptt, self.arb, self.daemon = ptt, arb, daemon

    def request(self, audio, **kw) -> TxRequest:
        kw.setdefault("priority", LIVE)
        kw.setdefault("seq", 1)
        kw.setdefault("protocol", "vara")
        kw.setdefault("rate", FS)
        kw.setdefault("settle_s", SETTLE_S)
        kw.setdefault("emission", centred(7_100_000, 500.0))
        return TxRequest(audio=np.asarray(audio), **kw)

    def carried(self) -> tuple[int, np.ndarray]:
        """Presence and ordering are functional, even on a slow machine."""
        i0, carried = self.card.carried()
        assert len(carried), "no audio reached the card"
        assert [on for _, on in self.ptt.edges] == [True, False], (
            f"expected key then unkey for the audio: {self.ptt.edges}")
        lead_write = self.card.t_write(i0) - self.ptt.up
        assert lead_write > 0, (
            f"the first sample was handed to the card {-lead_write * 1e3:.1f} ms "
            "before the key went up")
        return i0, carried


@pytest.fixture
def bench(monkeypatch, request):
    """The real transmit path, opened the way `station/process.py` opens it."""
    built: list[Bench] = []

    def build(*, profile=None, bed_hz: float = 1500.0) -> Bench:
        card = FakeCard(bed_hz=bed_hz)
        monkeypatch.setitem(sys.modules, "sounddevice", card)
        sa = StationAudio(input_device="fake-in", output_device="fake-out",
                          blocksize=BLOCK)
        check_callbacks = sa.check_callbacks

        def checked_callbacks():
            age = sa.callback_age()
            try:
                check_callbacks()
            except BurstInvalidated as exc:
                # A live real-time pump can be descheduled. Other invalidations,
                # including a dead pump, remain functional failures.
                if (str(exc) != "output callbacks stopped" or not card.active
                        or card._thread is None or not card._thread.is_alive()):
                    raise
                age = max(age, sa.callback_age())
                # Qualification rejects chained failures; only this measured
                # scheduling failure is being translated, not a second error.
                raise TimingMiss(f"FakeCard pump callback stall: age {age:.4g} s") from None

        sa.check_callbacks = checked_callbacks
        witness = Witness(os.environ.get("HFMODEM_REHEARSAL_WITNESS") == "on", card, sa)
        card.witness = witness
        sa.open()
        daemon = FakeRigctld(freq=7_100_000, ptt_type="None")
        ptt = TimedPtt()
        rig = Rig(model="ft891", cat=Cat("127.0.0.1", daemon.port), ptt=ptt,
                  profile=profile or BENCH, control=Control.LOCAL, mycall=MYCALL,
                  transmit=True)
        rig.arm(prove_ptt=False)
        arb = TxArbiter(sa, rig, identity=Identity(MYCALL, interval_s=600.0),
                        drive=DRIVE, settle_s=SETTLE_S)
        b = Bench(card, sa, rig, ptt, arb, daemon)
        b.witness = witness
        if witness.enabled:
            sa.arm_burst = witness.wrap(sa.arm_burst, "arm")
            sa.wait_until = witness.wrap(sa.wait_until, "wait")
            rig.key = witness.wrap(rig.key, "key")
            rig.cat.command = witness.wrap(rig.cat.command, "cat")
        built.append(b)
        return b

    yield build
    for b in built:
        try:
            b.rig.close()
        finally:
            try:
                b.audio.close()
            finally:
                try:
                    b.daemon.close()
                finally:
                    destination = os.environ.get("HFMODEM_QUALIFICATION_OBSERVATIONS")
                    if destination:
                        name = hashlib.sha256(request.node.nodeid.encode()).hexdigest()
                        b.witness.flush(Path(destination) / f"station-{name}-{built.index(b)}.json", b)


def tone(hz: float, secs: float, rate: int = FS, amp: float = 1.0) -> np.ndarray:
    """A cosine, so the first sample is the peak and the start of the emission is
    unambiguous in a record made of exact zeros and everything else."""
    return amp * np.cos(2 * np.pi * hz * np.arange(int(secs * rate)) / rate)


def peak_hz(x: np.ndarray, rate: int = FS) -> float:
    spec = np.abs(np.fft.rfft(np.asarray(x, float)))
    return float(np.fft.rfftfreq(len(x), 1 / rate)[int(np.argmax(spec))])


def amplitude_at(x: np.ndarray, hz: float, rate: int = FS) -> float:
    """How much of `x` is at `hz`, in the units its samples are in."""
    if not len(x):
        return 0.0
    i = np.arange(len(x))
    return 2 * abs(np.sum(np.asarray(x, float)
                          * np.exp(-2j * np.pi * hz * i / rate))) / len(x)


# -- the keying line against the audio -----------------------------------------

@pytest.mark.parametrize("ahead,lead_lo,lead_hi", [
    pytest.param(FS // 2, SETTLE_S - _KEY_COST_S, SETTLE_S + 0.002, id="scheduled"),
    pytest.param(None, SETTLE_S - _KEY_COST_S, SETTLE_S + 0.002,
                 id="as-soon-as-possible"),
])
@pytest.mark.wall_clock
def test_the_key_brackets_the_burst_at_both_edges(bench, ahead, lead_lo, lead_hi):
    """Both edges, against the transport, for the two shapes a burst arrives in.

    A burst that names the card index it must land on — a cycle-locked protocol,
    or anything answering inside a turnaround window — gets the settle the
    operator configured, because the arbiter waits out the difference before it
    keys. Measured: the key was up 39.3-39.6 ms before the first sample reached
    the converter, against a configured 40.

    A burst that names no index is the shape all four adapters submit today, and
    it used to get a different answer: `wait_until(at - settle_n)` was already in
    the past, nothing waited, and the lead was whatever `arm_burst`'s minimum
    notice left after `key()` returned — measured 31.7-33.6 ms, from a converter
    offset of 1152 samples plus three blocks of notice. That landed near the
    configured settle by arithmetic coincidence rather than by design, and would
    have moved with the offset or the blocksize. The arbiter now asks for the
    settle explicitly when no instant is named, so both shapes get the number the
    operator configured and the same bounds apply to each.

    Which is why the lower bound that matters is neither of those numbers but the
    sign: **the key must be up before the first sample is handed to the card**,
    and a lead measured at the converter is 24 ms more generous than one measured
    at the write. The ceiling is the other half — a keyed transmitter carrying
    nothing is somebody else's channel — and the tail is the incident of
    2026-07-28, where the operator watched five seconds of dead carrier after a
    burst had ended. Nothing on this path produces one: the unkey lands 0.1-0.6 ms
    past the last converted sample.
    """
    b = bench()
    burst = tone(1000.0, 1.0)
    at = None if ahead is None else int(b.audio.sample_now()) + ahead
    end = b.arb.submit(b.request(burst, at=at))
    time.sleep(0.05)

    i0, carried = b.carried()
    assert len(carried) == len(burst), (
        f"{len(burst) / FS:.3f} s composed and {len(carried) / FS:.3f} s reached "
        "the card")
    assert end == i0 + OFFSET + len(carried), (
        "the index the arbiter reported is not where the audio ended on the card")
    lead_air = b.card.t_air(i0) - b.ptt.up
    within(lead_air, "key lead", at_least=lead_lo, at_most=lead_hi)
    if lead_air == lead_lo:  # Preserve the original strict lower bound.
        raise TimingMiss(f"key lead: {lead_air:.4g} s, not greater than {lead_lo:.4g} s")

    tail_air = b.ptt.down - b.card.t_air(i0 + len(carried) - 1)
    within(tail_air, "key tail", at_least=0.0, at_most=_TAIL_S)

    hold = b.ptt.down - b.ptt.up
    within(hold, "burst key hold", at_most=SETTLE_S + len(burst) / FS + _TAIL_S)


# -- the identification --------------------------------------------------------

@pytest.mark.wall_clock
def test_the_identification_reaches_the_card_as_audio(bench):
    """A callsign nobody transmitted looks exactly like the incident it explains.

    An identification has to reach RF, not just a line in the log, and an identification
    whose audio never reached the card would present as several seconds of keyed
    transmitter carrying nothing — which is what the operator reported on
    2026-07-28 and what nothing on the bench has yet accounted for. So the
    callsign is read back off the transport: 3.660 s of it, at the drive the
    operator set, on `cwid.TONE_HZ`, with the key up for its duration and no
    longer.
    """
    b = bench()
    b.arb.identify(centred(7_100_000, cwid.BANDWIDTH_HZ))
    time.sleep(0.05)

    i0, carried = b.carried()
    want = cwid.duration(MYCALL)
    assert len(carried) / FS == pytest.approx(want, abs=0.002), (
        f"{want:.3f} s of Morse composed, {len(carried) / FS:.3f} s reached the card")
    assert float(np.abs(carried).max()) == pytest.approx(DRIVE, abs=0.001), (
        f"the callsign went out at {float(np.abs(carried).max()):.3f}, not the "
        f"{DRIVE} drive every other burst leaves at")
    assert peak_hz(carried) == pytest.approx(cwid.TONE_HZ, abs=5.0), (
        f"the identification carried {peak_hz(carried):.0f} Hz, not "
        f"{cwid.TONE_HZ:.0f}")
    # Keyed, not merely non-zero: a continuous tone of the right length and level
    # is a dead carrier that would pass every check above.
    envelope = np.abs(carried) > DRIVE / 4
    assert 0.35 < envelope.mean() < 0.65, (
        f"the transmitter carried an unkeyed tone for {envelope.mean() * 100:.0f}% "
        "of the identification — that is a carrier, not a callsign")

    hold = b.ptt.down - b.ptt.up
    within(hold - want, "identification key hold", at_most=_TAIL_S + SETTLE_S)


@pytest.mark.wall_clock
def test_the_identification_is_keyed_before_its_first_element(bench):
    """A callsign missing its first element is not a shortened identification.

    `identify` used to build its own `TxRequest` and take `settle_s`'s default of
    zero — the only transmission here with no protocol behind it to remember —
    so the arbiter waited for the burst's own start index and keyed *after* it.
    Measured then: the key went up 0.2-0.8 ms after the callsign's first sample
    had been converted, and 24 ms after it was handed to the card.

    On the bench that costs part of a 5 ms raised-cosine rise. At the radio it
    costs the `f` round trip inside `key()` plus the rig's own T/R switching, out
    of a first element 60 ms long at 20 WPM. W9SSJ opens with a dit; lose it and
    the W is an M, and the station has identified as somebody else.

    The settle is a station property now rather than a per-request one, so the
    only caller that could forget it no longer can.
    """
    b = bench()
    b.arb.identify(centred(7_100_000, cwid.BANDWIDTH_HZ))
    time.sleep(0.05)

    i0, _ = b.carried()
    lead_air = b.card.t_air(i0) - b.ptt.up
    # carried() already requires key-before-write, a stricter functional order
    # than key-before-conversion (the converter is OFFSET samples later).
    within(lead_air, "identification key lead", at_least=0.0)


# -- rate and level, at the transport ------------------------------------------

@pytest.mark.realtime
def test_a_protocol_at_its_own_rate_reaches_the_card_at_the_cards(bench):
    """ARDOP works at 12 kHz in int16 and the card plays 48 kHz float in [-1, 1].

    Armed as composed, a second of it goes out in a quarter of one with every
    tone two octaves high — 1500 Hz landing at 6000, outside the passband the
    emission gate approved a moment earlier. The gate cannot see it: it is handed
    the waveform's declared band, never the samples. `test_arbiter` pins the same
    property one layer up, against a stub that is handed the converted audio; this
    reads it off the card, which is the only place the emission is real.

    The level rides with it. sabir composes a peak of 1.415 into a card that rails
    at 1.0, and the four protocols disagree about level by more than a factor of
    two, so an operator who set the rig's input gain against one would be
    overdriving on the next.
    """
    b = bench()
    burst = (tone(1500.0, 1.0, rate=12000) * 27000).astype(np.int16)
    b.arb.submit(b.request(burst, protocol="ardop", rate=12000))
    time.sleep(0.05)

    _, carried = b.carried()
    assert len(carried) / FS == pytest.approx(len(burst) / 12000, abs=0.005), (
        f"{len(burst) / 12000:.3f} s composed at 12 kHz, {len(carried) / FS:.3f} s "
        "on a card running at 48 kHz")
    assert peak_hz(carried) == pytest.approx(1500.0, abs=10.0), (
        f"1500 Hz composed, {peak_hz(carried):.0f} Hz reached the transmitter")
    assert float(np.abs(carried).max()) == pytest.approx(DRIVE, abs=0.005), (
        f"the card was handed a peak of {float(np.abs(carried).max()):.3f} against "
        f"a configured drive of {DRIVE}")


# -- half duplex ---------------------------------------------------------------

# The card pumps on the wall clock; the arbiter must keep pace with its callbacks.
@pytest.mark.wall_clock
def test_the_lanes_are_flushed_past_the_stations_own_carrier(bench):
    """A receiver hears its own transmitter, and four decoders must not.

    The card loops the output back into the capture 1152 samples later, which is
    what a radio does to a station listening through its own front end — so
    during the burst the capture really does carry our 1000 Hz tone, and the check
    below is about audio rather than about an index. `finish_burst` advances every
    lane to the sample the emission ended on; if that index is wrong by so much as
    the ADC->DAC offset, our own carrier arrives at the demodulators, and a
    decoder that finds a frame in it has found one of ours.
    """
    b = bench(bed_hz=1500.0)
    lane = b.audio.subscribe(StreamLane(FS))
    burst = tone(1000.0, 1.0)
    end = b.arb.submit(b.request(burst))
    time.sleep(0.25)

    # Where the emission really sat, read off the card rather than off the index
    # the arbiter reported — that index is one of the things under test.
    i0, carried = b.carried()
    at, over = i0 + OFFSET, i0 + OFFSET + len(carried)
    assert amplitude_at(b.card.heard[at:over], 1000.0) > DRIVE / 2, (
        f"the capture carried {amplitude_at(b.card.heard[at:over], 1000.0):.3f} of "
        "our own carrier during the burst, so there was nothing here for the flush "
        "to prevent")
    assert end == over, (
        f"the arbiter reported the emission ending at {end} and it ended at {over} — "
        f"the lanes were advanced to the wrong sample by {(end - over) / FS:+.3f} s")

    got = lane.poll()
    assert got, "the lane delivered nothing at all, so it proves nothing about a flush"
    first, audio = got[0]
    assert amplitude_at(audio, 1000.0) < 0.01, (
        f"{amplitude_at(audio, 1000.0):.3f} of our own 1000 Hz carrier reached a "
        "demodulator")
    assert first >= over, (
        f"the lane handed out sample {first}, which was captured "
        f"{(over - first) / FS:.3f} s inside our own transmission")
    assert amplitude_at(audio, b.card.bed_hz) > 0.05, (
        "the flush took the channel with it — the lane is not hearing the band")


# -- a refusal ------------------------------------------------------------------

def test_a_refused_burst_never_reaches_the_keying_line(bench):
    """The gate is only a gate if the transmitter stays cold behind it.

    A 4 kHz emission exceeds the part97 profile ceiling inside `Rig.key`, after the
    arbiter has already armed the audio — so the refusal has to reach the card as
    well as the caller. Nothing may be keyed and nothing may be converted.
    """
    b = bench(profile=Part97(licence="general"))
    with pytest.raises(Refused, match="part97 bandwidth"):
        b.arb.submit(b.request(tone(1000.0, 1.0),
                               emission=centred(7_100_000, 4000.0)))
    time.sleep(0.05)

    assert not any(on for _, on in b.ptt.edges), f"a refused burst keyed the transmitter: {b.ptt.edges}"
    assert b.ptt.line is False
    written = float(np.abs(b.card.written).max())
    assert written == 0.0, (
        f"the card was handed audio peaking at {written:.3f} for a burst the "
        "regulatory gate had refused")


def test_a_refused_burst_stays_off_the_card_however_late_the_key_runs(bench):
    """A key thread descheduled past the settle must not let the refused audio out.

    The card plays whatever is armed whether or not the line came up, and a VOX
    rig transmits it. Here the key stalls for 2.5 settles before its own profile
    check, so only a refusal decided before the audio is armed can hold the card.
    """
    b = bench(profile=Part97(licence="general"))
    key = b.rig.key

    def late(*args, **kwargs):
        time.sleep(2.5 * SETTLE_S)
        return key(*args, **kwargs)

    b.rig.key = late
    with pytest.raises(Refused, match="part97 bandwidth"):
        b.arb.submit(b.request(tone(1000.0, 1.0),
                               emission=centred(7_100_000, 4000.0)))
    time.sleep(0.05)

    assert not any(on for _, on in b.ptt.edges), f"a refused burst keyed the transmitter: {b.ptt.edges}"
    written = float(np.abs(b.card.written).max())
    assert written == 0.0, (
        f"the card was handed audio peaking at {written:.3f} for a burst the "
        "regulatory gate had refused")


def test_a_key_that_fails_after_the_arm_takes_the_burst_off_the_card_itself(bench):
    """The containment thread is a supervisor poll and two thread hops away.

    A stale dial is a refusal only key() can give, so the audio is armed by then;
    the failed key must drop it before it returns rather than leave it to them.
    """
    b = bench()
    b.rig.dial_max_age_s = 1e-9
    key, contain, armed, looked = b.arb._key, b.arb._contain, [], threading.Event()

    def watched(*args, **kwargs):
        try:
            return key(*args, **kwargs)
        finally:
            armed.append(b.audio._burst is not None)
            looked.set()

    def after_the_look(flight):
        looked.wait(50)
        contain(flight)

    b.arb._key, b.arb._contain = watched, after_the_look
    with pytest.raises(Refused, match="cached dial is stale"):
        b.arb.submit(b.request(tone(1000.0, 1.0)))
    assert armed == [False], "a failed key left its burst armed on the card"
    assert not any(on for _, on in b.ptt.edges)


# -- classification of a late rehearsal versus a broken transmission -----------

@pytest.mark.realtime
def test_a_live_pump_stall_is_a_timing_miss(bench, monkeypatch):
    capture = FakeCard._capture

    def delayed(self, n0, n, lag):
        if self.out and self.out[-1].any() and not getattr(self, "_delayed", False):
            self._delayed = True
            time.sleep(0.1)
        return capture(self, n0, n, lag)

    monkeypatch.setattr(FakeCard, "_capture", delayed)
    with pytest.raises(TimingMiss, match=r"pump callback stall: age [\d.e+-]+ s"):
        test_the_identification_reaches_the_card_as_audio(bench)


@pytest.mark.realtime
@pytest.mark.parametrize("fault", ["no_audio", "no_key", "audio_before_key"])
def test_absent_or_misordered_transmission_is_not_a_timing_miss(bench, monkeypatch, fault):
    if fault == "no_audio":
        stream = FakeCard.Stream

        def silent(self, *, callback, **kwargs):
            def discard(indata, outdata, *args):
                callback(indata, outdata, *args)
                outdata.fill(0)

            return stream(self, callback=discard, **kwargs)

        monkeypatch.setattr(FakeCard, "Stream", silent)
    elif fault == "no_key":
        assert_ptt = TimedPtt.assert_

        def never_key(self, on):
            if not on:
                assert_ptt(self, on)

        monkeypatch.setattr(TimedPtt, "assert_", never_key)
    else:
        assert_ptt = TimedPtt.assert_

        def after_audio(self, on):
            if on:
                time.sleep(0.1)
            assert_ptt(self, on)

        monkeypatch.setattr(TimedPtt, "assert_", after_audio)

    with pytest.raises(AssertionError) as failed:
        test_the_identification_reaches_the_card_as_audio(bench)
    assert type(failed.value) is AssertionError


@pytest.mark.realtime
def test_late_identification_unkey_is_a_timing_miss(bench):
    def late_unkey_bench():
        b = bench()
        unkey = b.rig.unkey

        def late(*args, **kwargs):
            time.sleep(0.1)
            return unkey(*args, **kwargs)

        b.rig.unkey = late
        return b

    with pytest.raises(TimingMiss, match="identification key hold"):
        test_the_identification_reaches_the_card_as_audio(late_unkey_bench)
