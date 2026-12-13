# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Where the capture loses its blocks, on a bench with no sound card in it.

Quiet-machine variants: HFMODEM_REALTIME=1 pytest -m realtime <this module>.

`test_shortfall` establishes the fact off 66 recorded sessions: 871216 samples
gone, every one of them in a listening cycle, none of the 1381 keyed cycles ever
short a sample. It cannot say WHY, because the recordings hold no timing. This
isolates that historical mechanism -- a long listening read starving the
callback while a short keyed read does not -- with a tick and a thread. The
loss-producing real-time arms explicitly restore the pre-batching header scan;
they do not claim that today's optimized readers must still lose samples.

The deterministic gates below replay recorded audio with a sample work clock.
The measurements below describe the September 2026 workload. The real-time
negative control retains that scan, while the station breather is also tested
with the current readers. Neither bench calls `onair._drive_session`.

THE DEVICE IS A PIPE AND AN IDLE PROCESS. A thread that sleeps to the block grid
and stamps its own wake measures the OS timer and the GIL together and cannot
separate them, so the grid is kept by a helper process -- idle, therefore crisp --
which writes one `time.monotonic()` per 2.67 ms block down a pipe. The thread
under test blocks in `os.read`, which holds no GIL; its lag is kernel delivery
plus GIL acquisition, and kernel delivery measures microseconds at idle. A block
still in the pipe when the converter's own ring has turned over is a block
CoreAudio overwrote before the callback could take it, and that is the loss.
`rates.lost_step` then reads it back off the `ahead` series the delivered blocks
leave behind -- the same arithmetic, on the same series, that the sidecars in
`data/evidence/2d9457560f1192de6a8da998971a4cfc3c773887307d984c32cb5701ca397688/` were written from -- and the two agree.

WHAT THE READING TURNS ON. The ring is the only free parameter, and the answer is
not: unbreathed, the worst stall is 19-57 ms and the loss runs from 1.9-2.7% of
a listening cycle at the codec's own 3.42 ms of input latency, through 0.4-1.0%
at 11 ms, to 0.00-0.01% at 43 ms -- which is why an identical session can read
0.56% one day and 1.10% the next with nothing about the machine changed. The
2026-09-02 and 09-03 arms read 0.003% and 0.000% against 08-30's 1.05% on the
same cadence, the same rig and an untouched capture path, and their readers are
DEARER, not cheaper -- the blind PACTOR-3 scan measures 48.7 ms at the 08-30
revision and 77.2 ms at the September revision. Nothing was fixed between those days; the tail
landed inside the ring, and the exposure that put it past the ring on 08-30 is
still there and bigger. Breathed, the worst stall is one `gil.PERIOD` and the
loss is zero at every ring depth there is. That is the result worth having: not
a smaller number, an insensitive one.

WHY THE INITIAL FIX DID NOT REACH THE AIR. `gil.breathing()` went into
`live.RollingRx._decode` on 2026-08-26; at the September measurement it covered
only that decode. Capture-wide breathing followed in 8d3d1616f (2026-09-04).
The rolling decoder was only part of the listening-cycle work: per 1.25 s
cycle, its flush cost 40 ms and the readers `onair` called straight through
cost another 105 -- the blind PACTOR-3 scan alone was 67-89 -- outside the
original breather. Attributing each lost block to the stage running when it
went put 23552 of 23808 in the blind scan.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from hfmodem.core import gil, rates
from hfmodem.shrike import live, p3rx, pactor1, rxfront
from hfmodem.tests.evidence import CAPTURES

FS = rates.CARD_RATE_HZ
BLOCK = 128
BLOCK_S = BLOCK / FS

#: What the device holds before a block is gone. `core.audio.play_drained`
#: records this station's codec at 3.42 ms of input latency on `latency="low"`,
#: and a stall past it overwrites.
RING_S = 0.00342

#: PACTOR's cycle, and the 0.24 s a keyed one hands the reader once our own
#: carrier has been flushed out of it.
CYCLE_S = 1.25
KEYED_S = 0.24

#: Enough cycles that a stall has to happen in most of them to pass the floor,
#: and few enough that three arms fit in a dozen seconds.
CYCLES = 12

_TICKER = f"""
import os, struct, time
due = time.monotonic() + {BLOCK_S!r}
while True:
    rest = due - time.monotonic()
    if rest > 0:
        time.sleep(rest)
    try:
        os.write(1, struct.pack("d", time.monotonic()))
    except (BrokenPipeError, OSError):
        break
    due += {BLOCK_S!r}
    if due < time.monotonic():
        due = time.monotonic() + {BLOCK_S!r}
"""


class _Capture:
    """A capture device whose callback is a Python callable, and its accounting."""

    def __init__(self, ring_s: float = RING_S) -> None:
        self.ring_s = ring_s
        self.adc: list[float] = []
        self.got: list[float] = []
        self.base = 0
        self._stop = threading.Event()
        self._proc = subprocess.Popen([sys.executable, "-c", _TICKER],
                                      stdout=subprocess.PIPE)
        self._thread = threading.Thread(target=self._callback, daemon=True)

    def __enter__(self) -> "_Capture":
        self._thread.start()
        time.sleep(0.3)
        self.base = len(self.adc)
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._proc.kill()
        self._proc.stdout.close()

    def _callback(self) -> None:
        out = self._proc.stdout
        while not self._stop.is_set():
            b = out.read(8)
            if len(b) < 8:
                break
            now = time.monotonic()
            self.adc.append(struct.unpack("d", b)[0])
            self.got.append(now)

    def lost(self) -> tuple[int, int, float]:
        """(samples the device overwrote, the same off `ahead`, worst stall)."""
        adc = np.array(self.adc[self.base:])
        lag = np.array(self.got[self.base:]) - adc
        kept = lag <= self.ring_s
        delivered = adc[kept]
        ahead = delivered - np.arange(delivered.size) * BLOCK_S
        step, prev = 0, None
        for a in ahead:
            step += rates.lost_step(float(a), prev, BLOCK, FS)
            prev = float(a)
        return int((~kept).sum()) * BLOCK, step, float(lag.max())


class _Null:
    def __enter__(self): return self
    def __exit__(self, *_exc): return False


def _cycle_audio(seed: int) -> np.ndarray:
    """One cycle of a link: a PACTOR-1 burst on an ordinary noise floor.

    Synthesised rather than read off a capture, because `data/evidence/2d9457560f1192de6a8da998971a4cfc3c773887307d984c32cb5701ca397688/` is not in the
    checkout. The original blind PACTOR-3 scan measured 67 ms here against
    78-89 ms on `onair-0830-1215`, and the burst detector 17 against 19.
    """
    rng = np.random.default_rng(seed)
    burst = np.asarray(pactor1.packet_signal(b"CAPTURELOSS", 100,
                                             lead_s=0.02, tail_s=0.02), float)
    x = np.zeros(int(CYCLE_S * FS))
    x[:burst.size] = burst[:x.size]
    return (x + 0.02 * rng.standard_normal(x.size)).astype(np.float32)


class _Session:
    """Historical `onair` receive work for one cycle, without the timing driver.

    A listening cycle bridges five 0.25 s slices, scans for the link's own frame
    before the key, and behind the carrier flushes, scans for the protocols the
    peer might be leading into, finds the peer's burst edges and reads the
    channel. A keyed cycle is the same tail over the 0.24 s our own carrier left.

    False models the old decode-only breather: the flush is inside
    `RollingRx._decode`'s breather and every other reader is not. The live
    station now holds its breather for the capture lifetime.
    """

    def __init__(self, *, breathe: bool, audio=None) -> None:
        self.breathe = breathe
        self.audio = _cycle_audio(1) if audio is None else audio
        self.short = self.audio[:int(KEYED_S * FS)]
        self.memory = p3rx.FieldMemory()
        self.sync = rxfront.SyncedRx()
        self.rx = live.RollingRx(lambda _ev: None, window_s=4.0, keep_s=3.75)
        step = int(0.25 * FS)
        for i in range(16):
            self.rx.push(self.audio[i * step:(i + 1) * step])
        self._full = self.rx.buf.copy()

    def _breath(self):
        return gil.breathing() if self.breathe else _Null()

    def listening(self) -> None:
        step = int(0.25 * FS)
        for i in range(5):
            slice_ = self.audio[i * step:(i + 1) * step]
            self.rx.hold(slice_)
            rxfront.p1_reply_starting(slice_)
        with self._breath():
            if self.sync.packet(self.audio) is None:
                rxfront.decode_expected_p1_packet(self.audio, None)
        self._behind_the_carrier(self.audio)

    def keyed(self) -> None:
        self.rx.hold(self.short)
        rxfront.p1_reply_starting(self.short)
        self._behind_the_carrier(self.short)

    def _behind_the_carrier(self, whole: np.ndarray) -> None:
        self.rx.buf = self._full[-int(0.75 * FS):].copy()
        self.rx.pending = 0
        self.rx.flush()
        with self._breath():
            rxfront.decode_expected_packet(whole, self.memory)
            rxfront.p1_burst_onsets(whole)
            rxfront.cs_evidence(whole)


def _arm(*, breathe: bool, keyed: bool) -> tuple[int, int, float, float]:
    """(lost, the same off `ahead`, worst stall, seconds of decode)."""
    session = _Session(breathe=breathe)
    run = session.keyed if keyed else session.listening
    run()
    with _Capture() as device:
        t0 = time.monotonic()
        for _ in range(CYCLES):
            run()
        busy = time.monotonic() - t0
    lost, step, worst = device.lost()
    return lost, step, worst, busy


def _per_cycle(lost: int) -> float:
    """Samples lost per cycle, which is the currency the record keeps.

    Not a fraction of the audio: the arms here run their cycles back to back
    with none of the 1.1 s a real cycle spends waiting on the card, so a rate
    against the audio would flatter whichever arm carries less of it. The air's
    recorded listening cycles lost 400-1400 samples apiece and its keyed cycles
    lost none, and that is a count.
    """
    return lost / CYCLES


@pytest.fixture
def historical_reader_load(monkeypatch):
    """Retain the on-air loss mechanism as a real reader-work negative control."""
    from hfmodem.tests.shrike.test_header_anchors_identity import _reference_header_anchors

    # WHY: 367d1e57e batched the blind P3 scan that caused 23552/23808 lost
    # samples in the original bench. Current readers can lose zero even without
    # breathing (also at 783bc7d2c); requiring them to lose >150 is no longer a
    # valid control. Use the existing pre-batching, identity-tested reader, not
    # a delay or a lower loss floor. This keeps the listening/keyed distinction,
    # loss accounting and breather tests exposed to the original GIL starvation.
    # The P1 bridge never runs in this bench and cannot recover these blocks.
    monkeypatch.setattr(p3rx, 'header_anchors', _reference_header_anchors)


@pytest.mark.realtime
@pytest.mark.skipif(os.environ.get("HFMODEM_REALTIME") != "1", reason="set HFMODEM_REALTIME=1 on a quiet machine")
def test_a_listening_cycle_loses_capture_and_a_keyed_cycle_does_not_realtime(historical_reader_load):
    """The record's own shape, off the historical reader rather than a delay.

    The floor is 150 samples a cycle against the original bench's 1300-2300 and
    the 400-1400 the air lost, so what fails here is the mechanism going away, not
    the machine having a good afternoon. The keyed arm runs the same tail over
    0.24 s instead of 1.25 and is asserted only against the listening one: the
    claim is the phase, and a bench that put them equal would have refuted it.
    """
    heard, heard_step, worst, busy = _arm(breathe=False, keyed=False)
    keyed, _, _, _ = _arm(breathe=False, keyed=True)

    assert _per_cycle(heard) > 150, (
        f"a listening cycle costing {1e3 * busy / CYCLES:.0f} ms lost "
        f"{_per_cycle(heard):.0f} samples; the recorded listening cycles lost "
        "400-1400 apiece")
    assert heard_step == pytest.approx(heard, rel=0.05), (
        f"the loss the device took ({heard}) and the loss `rates.lost_step` "
        f"reads off the delivered stream ({heard_step}) are the same samples")
    assert worst > 4 * gil.PERIOD, (
        f"the worst stall was {1e3 * worst:.1f} ms, which no capture would "
        "notice -- the load is no longer holding the interpreter")
    assert _per_cycle(keyed) < _per_cycle(heard) / 4, (
        f"a keyed cycle lost {_per_cycle(keyed):.0f} samples against the "
        f"listening cycle's {_per_cycle(heard):.0f}, and the record has 1381 "
        "keyed cycles that never lost one")


@pytest.mark.realtime
@pytest.mark.skipif(os.environ.get("HFMODEM_REALTIME") != "1", reason="set HFMODEM_REALTIME=1 on a quiet machine")
def test_breathing_the_whole_receive_path_takes_the_loss_to_zero_realtime(historical_reader_load):
    """Not less loss -- none, and a stall bounded by the breather's own period.

    Breathing only `RollingRx._decode`, the historical defect, is the arm above:
    the flush is inside it and the readers `onair` calls straight through are not,
    and the loss is unmoved. What erases it is the breather held over the whole
    cycle.
    """
    lost, step, worst, busy = _arm(breathe=True, keyed=False)
    reference, _, _, plain = _arm(breathe=False, keyed=False)

    assert worst < 5 * gil.PERIOD, (
        f"breathing left the capture out for {1e3 * worst:.1f} ms against a "
        f"{1e3 * gil.PERIOD:.0f} ms period")
    assert lost == 0 and step == 0, (
        f"{lost} samples still went while the whole path was breathing "
        f"({step} off the delivered stream)")
    assert reference > 0, "the unbreathed arm lost nothing, so this proves nothing"
    assert busy < 1.5 * plain, (
        f"breathing cost {100 * (busy / plain - 1):.0f}% of the decode; a "
        "listening cycle has 1.25 s and the readers want 150 ms of it")


@pytest.mark.realtime
@pytest.mark.skipif(os.environ.get("HFMODEM_REALTIME") != "1", reason="set HFMODEM_REALTIME=1 on a quiet machine")
def test_the_reader_in_front_of_the_key_still_fits_its_reserve_realtime():
    """The pre-key scan is the one decode a cycle cannot be late out of.

    `onair` gives it the holdback plus `PREKEY_RESERVE_S` -- 43 ms measured on
    this station -- and a cycle that overruns hands its slot back to the grid.
    Breathing costs the scan about a seventh, which is 3 ms of that budget and
    not the whole of it, so the reader is timed here rather than argued about.
    """
    audio = _cycle_audio(2)
    rxfront.decode_expected_p1_packet(audio, None)

    def cost(breathe: bool) -> float:
        runs = []
        for _ in range(5):
            t = time.perf_counter()
            with (gil.breathing() if breathe else _Null()):
                rxfront.decode_expected_p1_packet(audio, None)
            runs.append(time.perf_counter() - t)
        return float(np.median(runs))

    plain, breathed = cost(False), cost(True)
    assert breathed < 0.043, (
        f"the pre-key scan takes {1e3 * breathed:.1f} ms breathing, against the "
        f"43 ms it has in front of the key ({1e3 * plain:.1f} ms without)")


class SampleCapture:
    """Replay reader work on a converter clock, without threads or OS scheduling.

    Each Python call in the DSP costs one sample tick. This is a work bound,
    not a prediction of CPU speed; elapsed-time performance remains opt-in.
    The actual monitoring hook must yield before the ring overwrites a block.
    Only DSP calls advance time, so callback accounting cannot charge itself.
    """

    def __init__(self, monkeypatch, callback=None):
        self.ticks = 0
        self.next_block = BLOCK
        self.adc, self.got = [0.], [0.]
        self.callback = callback
        self.overwritten = 0
        self.worst = 0.
        self.reader_root = str(Path(live.__file__).parent) + os.sep
        monkeypatch.setattr(gil, 'time', SimpleNamespace(
            monotonic=lambda: self.ticks / FS, sleep=self.sleep))
        self.deliver()

    def sleep(self, seconds):
        # Callbacks may run throughout a nap; its duration still costs samples.
        self.deliver()
        end = self.ticks + round(seconds*FS)
        while self.next_block <= end:
            self.ticks = self.next_block
            self.deliver()
        self.ticks = end

    def profile(self, frame, event, arg):
        if event == 'call' and frame.f_code.co_filename.startswith(self.reader_root):
            self.ticks += 1

    def deliver(self, *_):
        while self.next_block <= self.ticks:
            stamp = self.next_block / FS
            lag = (self.ticks - self.next_block) / FS
            self.worst = max(self.worst, lag)
            self.adc.append(stamp)
            self.got.append(self.ticks / FS)
            if lag > RING_S:
                self.overwritten += BLOCK
            elif self.callback is not None:
                self.callback(stamp)
            self.next_block += BLOCK

    def run(self, reader):
        previous = sys.getprofile()
        try:
            sys.setprofile(self.profile)
            reader()
        finally:
            sys.setprofile(previous)
            self.deliver()

    def lost(self):
        # Drain a fresh block so trailing loss is visible in the ahead series.
        self.ticks = self.next_block
        self.deliver()
        capture = object.__new__(_Capture)
        capture.adc, capture.got, capture.base = self.adc, self.got, 0
        capture.ring_s = RING_S
        return capture.lost()


def recorded_session():
    from hfmodem.shrike import session
    path = CAPTURES / 'onair-0830-1215/stream.wav'
    if not path.exists():
        pytest.skip(f'local recording absent: {path}')
    audio = session.load_wav(str(path), FS)[:round(CYCLE_S*FS)]
    assert len(audio) == round(CYCLE_S*FS)
    return _Session(breathe=False, audio=audio)


def sample_arm(monkeypatch, *, breathe, keyed=False):
    # This clock charges Python calls, not native CPU work. Keep its workload
    # in Python; native latency is covered by elapsed-time admission tests.
    monkeypatch.setenv('HFMODEM_NATIVE', '0')
    reader = recorded_session()
    reader.breathe = breathe
    device = SampleCapture(monkeypatch)
    for _ in range(CYCLES):
        device.run(reader.keyed if keyed else reader.listening)
    lost, step, worst = device.lost()
    return lost, step, worst, device.ticks / FS


def test_a_listening_cycle_loses_capture_and_a_keyed_cycle_does_not(monkeypatch):
    heard, step, worst, _ = sample_arm(monkeypatch, breathe=False)
    keyed, _, _, _ = sample_arm(monkeypatch, breathe=False, keyed=True)
    # The loss tracks how much Python a listening cycle's readers run, and that
    # fell by orders of magnitude once the PACTOR scoring was batched. What this
    # pins is the phase -- listening loses, keyed does not -- not a size.
    assert heard > 0
    assert step == heard
    assert worst > RING_S
    assert keyed < heard/4


def test_breathing_the_whole_receive_path_takes_the_loss_to_zero(monkeypatch):
    lost, step, worst, busy = sample_arm(monkeypatch, breathe=True)
    with monkeypatch.context() as bare:
        # RollingRx._decode breathes on its own; the reference must not.
        bare.setattr(gil, 'breathing', _Null)
        reference, _, _, plain = sample_arm(bare, breathe=False)
    assert (lost, step) == (0, 0)
    assert worst < 5*gil.PERIOD
    assert reference > 0
    assert busy < 1.5*plain


def test_the_reader_in_front_of_the_key_still_fits_its_reserve(monkeypatch):
    reader = recorded_session()
    device = SampleCapture(monkeypatch)
    with gil.breathing():
        device.run(lambda: rxfront.decode_expected_p1_packet(reader.audio, None))
    assert 0 < device.ticks <= round(.043*FS)


@pytest.mark.parametrize('regression', ['loss-accounting', 'breather', 'nap-overhead', 'prekey-work'])
def test_sample_gates_reject_in_memory_regressions(monkeypatch, regression):
    if regression == 'loss-accounting':
        monkeypatch.setattr(rates, 'lost_step', lambda *args: 0)
        gate = test_a_listening_cycle_loses_capture_and_a_keyed_cycle_does_not
    elif regression == 'breather':
        monkeypatch.setattr(gil, 'breathing', _Null)
        gate = test_breathing_the_whole_receive_path_takes_the_loss_to_zero
    elif regression == 'nap-overhead':
        monkeypatch.setattr(gil, 'NAP', .010)
        gate = test_breathing_the_whole_receive_path_takes_the_loss_to_zero
    else:
        original = rxfront.decode_expected_p1_packet

        def repeated(*args, **kwargs):
            # Reintroduce a repeated pre-key scan instead of sharing its work.
            for _ in range(256):
                result = original(*args, **kwargs)
            return result

        monkeypatch.setattr(rxfront, 'decode_expected_p1_packet', repeated)
        gate = test_the_reader_in_front_of_the_key_still_fits_its_reserve
    with pytest.raises(AssertionError):
        gate(monkeypatch)
