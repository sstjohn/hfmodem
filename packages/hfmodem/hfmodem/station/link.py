# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Binding a protocol's ARQ core to the station's radio.

Each modem already has a sample-level seam — somewhere it takes received audio and
somewhere it hands back audio to transmit. Before the merge each also had its own
sound card, its own PTT, and its own idea of when it was allowed to key. This is
the adapter that replaces all of that with the station's one lane and one arbiter,
and it is deliberately thin: **a protocol's timing is its own business, and the
adapter's only job is to be the thing that carries it to the radio.**

Two rules the adapter enforces on every protocol, because they are properties of
the station rather than of any waveform:

  * **A protocol never keys.** It submits, and the arbiter decides. That is what
    makes contention impossible rather than unlikely — four modems each holding
    their own PTT is the arrangement that voided eight on-air sessions.
  * **A protocol never sees the card.** It receives at its own rate and hands back
    audio at its own rate; the lane and the arbiter convert at the edges. ARDOP's
    12 kHz is normative to ARDOP and resampling it would cost the byte-exact
    cross-decode that is besra's strongest evidence.

Every burst must describe itself. `Rig.key()` takes an `Emission`, so a protocol
that cannot say what it is about to put on the air cannot put anything on the air —
which is the point.
"""
from __future__ import annotations

import sys
import logging
import threading
import time
from dataclasses import dataclass
from collections import deque
from contextlib import contextmanager, nullcontext

from hfmodem.bateleur.spec import FS as BATELEUR_RATE
from hfmodem.bateleur.ale.fsk import FS as ALE_RATE
from hfmodem.bateleur.dsc.fsk import FS as DSC_RATE
from hfmodem.bateleur.selcall.fsk import FS as SELCALL_RATE

import numpy as np

from hfhost.config import ConfigError
from hfmodem.core import band
from hfmodem.core.audio import AudioError, RollingLane, StreamLane
from hfmodem.core.band import amateur_hf
from hfmodem.core.busy import POUNCE_WINDOW_S, is_busy
from hfmodem.core.config_validation import check_linking_protection
from hfmodem.core.occupied import keyed_hz, occupied_hz
from hfmodem.core.operations import LeaseTimeout
from hfmodem.core.rates import CARD_RATE_HZ, to_native
from hfmodem.core.recording import inherit_boundaries, contact_ended
from hfmodem.core.regulatory import Emission
from hfmodem.core.rig import RigError
from hfmodem.core.tx_events import TxEvents
from hfhost.waits import join, wait_until
from hfmodem.station.arbiter import LIVE, ERRAND, Refused, RequestState, TxRequest, longest_burst_s


@dataclass(frozen=True, slots=True)
class Waveform:
    """What a protocol occupies, in the terms the emission-profile check asks about.

    The passband is looked up rather than restated here, so that it is one figure
    for each emission, measured at -26 dB against the
    modulators themselves. Every one of those is a segment edge the gate would
    have reported us safely inside while the emission straddled it.

    `core.occupied` is the one place that answers this, so the band the station
    senses before it keys and the band the gate judges when it keys cannot differ.
    A protocol names no bandwidth here, which is what makes the answer the widest
    burst it can reach rather than the narrowest it opens with: the daemon holds
    no protocol to a ceiling, so no protocol may claim one. For bateleur, ``bw`` selects the occupied row
    (``docs/CONFIG.md``).
    """

    name: str
    rate: int
    bw: str = ""

    def emission(self, dial_hz: int, **kw) -> Emission:
        lo, hi = keyed_hz(self.name, self.bw)
        return Emission(dial_hz, lo, hi, technique=self.name, **kw)


class ProtocolLink:
    """One protocol on the station's radio.

    Subclasses supply `decode` and `on_frame`; everything else — the lane, the
    request, the refusal handling — is the same for all four, because the parts
    that differ are the waveform and the ARQ, and neither of those belongs here.
    """

    waveform: Waveform
    active = False

    @classmethod
    def validate_options(cls, options):
        if not isinstance(options, dict) or options:
            from hfhost.config import ConfigError

            raise ConfigError(f"{cls.__name__}: unsupported protocol options")

    def __init__(self, station, *, depth: int = 4096) -> None:
        self.station = station
        inherit_boundaries(self, station)
        self.lane = self.make_lane(depth)
        self.refusals = deque(maxlen=256)
        #: The arbiter declined the last untransmitted burst; the rig did not fail.
        self.refused = False
        self.sent = 0
        self._dial_pin = None
        self._pin_users = 0
        self._moving = False
        self._pin_lock = threading.RLock()

    def pin_active(self):
        return self.active

    def sync_dial_pin(self):
        rig = getattr(self.station, "rig", None)
        if not getattr(rig, "asynchronous", False):
            return
        with self._pin_lock:
            active = not self._moving and (self._pin_users or self.pin_active())
            if active and self._dial_pin is None:
                pin = rig.pin_dial()
                pin.__enter__()
                self._dial_pin = pin
            elif not active:
                self.release_dial_pin()

    def release_dial_pin(self):
        if getattr(self, "_dial_pin", None) is None:
            return
        with self._pin_lock:
            pin, self._dial_pin = self._dial_pin, None
            if pin is not None:
                pin.__exit__(None, None, None)

    @contextmanager
    def moving_dial(self):
        """Our own retune: the lane's pin stays off until the rig is on the new dial."""
        with self._pin_lock:
            self._moving = True
            self.release_dial_pin()
        try:
            yield
        finally:
            with self._pin_lock:
                self._moving = False
            self.sync_dial_pin()

    @contextmanager
    def dial_exchange(self):
        if not getattr(getattr(self.station, "rig", None), "asynchronous", False):
            yield
            return
        with self._pin_lock:
            self._pin_users += 1
        try:
            self.sync_dial_pin()
            yield
        finally:
            with self._pin_lock:
                self._pin_users -= 1
            self.sync_dial_pin()

    def make_lane(self, depth: int):
        """How this protocol wants to be shown the stream.

        Overlapping windows suit a decoder that is handed audio and asked whether
        there is a frame in it, which is three of the four. A protocol whose
        receiver carries state across chunks wants the stream itself and says so
        here — the lane cannot infer it, and getting it wrong is invisible from
        inside the decoder.
        """
        return RollingLane(self.waveform.rate, decode=self.decode,
                           on_frame=self.on_frame, depth=depth)

    # -- receive -----------------------------------------------------------

    def decode(self, samples: np.ndarray):
        raise NotImplementedError

    def on_frame(self, frame) -> None:
        raise NotImplementedError

    def poll(self):
        return self.lane.poll()

    # -- transmit ----------------------------------------------------------

    def transmit(self, audio: np.ndarray, *, why: str = "", at: int | None = None,
                 responding: bool = False, power_w: float | None = None,
                 on_ptt=None, gain: float = 1.0, marks=None, authority=None, fence=None) -> int | None:
        """Ask the station to put `audio` on the air. Returns the card index it
        ended at, or None if it was refused.

        The refusal reason is retained for the protocol and its host events.
        """
        try:
            with self.dial_exchange():
                return self._transmit(audio, why=why, at=at, responding=responding,
                    power_w=power_w, on_ptt=on_ptt, gain=gain, marks=marks,
                    authority=authority, fence=fence)
        except RigError as exc:
            self.refusals.append(str(exc))
            return None

    def _transmit(self, audio, *, why, at, responding, power_w, on_ptt, gain,
                  marks, authority, fence):
        arb = self.station.arbiter
        if arb is None:
            self.refusals.append("no arbiter: this station cannot transmit")
            return None
        try:
            req = TxRequest(
                priority=LIVE if responding or at is not None else ERRAND, seq=0, protocol=self.waveform.name,
                audio=np.asarray(audio), rate=self.waveform.rate,
                emission=self.waveform.emission(
                    self.station.rig.dial(),
                    power_w=power_w if power_w is not None else self.station.cfg.declared_power_w),
                at=at, responding=responding,
                settle_s=self.station.cfg.rig.ptt.settle_s, on_ptt=on_ptt, gain=gain, marks=marks,
                authority=authority, control_fence=fence)
            end = arb.submit(req)
        except (Refused, RigError) as exc:
            self.refusals.append(str(exc))
            self.refused = isinstance(exc, Refused)
            return None
        self.sent += 1
        return end


class BesraLink(ProtocolLink):
    """One ARDOP session owner and a spawned rolling decoder.

    The child resamples and decodes capture windows. The parent masks local TX,
    rejects stale verdicts and posts frames to the session owner, which also
    applies host commands and protocol timers.
    """

    #: The 12 kHz core rate is normative to the protocol and is what the ardopcf
    #: cross-decode holds at.
    waveform = Waveform("ardop", 12000)

    def __init__(self, station, modem=None, **kw) -> None:
        from hfmodem.besra.decoder_process import DecoderProcess
        self._decoder_lock = threading.Lock()
        self._transmitting = False
        self._muted_spans = deque(maxlen=16)
        self._capture_next = None
        self._keyed_at = -1
        self._quieted = False
        self.modem = modem or self._modem(station)
        super().__init__(station, **kw)
        self._decoder = DecoderProcess()
        self._decoder_serial = 0
        self._decoder_failed = False
        self._reset_decoder(0)
        self.modem.receive_poll = self._poll_receive

    @classmethod
    def validate_options(cls, options):
        if (not isinstance(options, dict) or set(options) - {'burst'}
                or not isinstance(options.get('burst', True), bool)):
            raise ConfigError('ARDOP supports only burst = true or false')

    def _modem(self, station):
        from hfmodem.besra.station_runtime import StationArdopModem
        from hfmodem.station.contact import ContactOwner
        cfg = getattr(getattr(station, 'cfg', None), 'protocols', {}).get('ardop')
        burst = True
        if cfg is not None:
            self.validate_options(cfg.options)
            burst = cfg.options.get('burst', True)
        modem = StationArdopModem(
            self._output, capture_position=lambda: int(station.audio.samples),
            ptt_from_station=True, contact=ContactOwner(station.arbiter, 'ardop'),
            recording_boundaries=getattr(station, 'recording_boundaries', None),
            recording_positions=getattr(station, 'recording_positions', None))
        modem.set_burst(burst)
        rig = getattr(getattr(station, 'cfg', None), 'rig', None)
        if (limit := getattr(rig, 'max_key_s', None)) is not None:
            modem.core.longest_key_s = longest_burst_s(limit, rig.ptt.settle_s)
        return modem

    def restart(self):
        """A fresh session owner in place of one that stopped; the decoder carries on."""
        self.modem.stop()
        with self._decoder_lock:
            self.modem = self._modem(self.station)
            self.modem.receive_poll = self._poll_receive
            self._reset_decoder(int(self.station.audio.samples))

    @property
    def active(self):
        return self._transmitting or self.modem.active

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def _reset_decoder(self, at):
        generation, boundary = self.modem.receive_boundary
        self._decoder_serial += 1
        self._decoder_generation = generation
        self._decoder_channel_epoch = self.modem.channel_epoch
        self._next = max(at, boundary)

    def _collect_frames(self):
        from hfmodem.besra.arq.session import peer_quality
        for result in self._decoder.poll():
            if result.serial != self._decoder_serial:
                continue
            for pos, frame in result.frames:
                if pos < self._keyed_at and peer_quality(frame.type) is not None:
                    continue
                self.modem.deliver_frames([frame], generation=result.generation,
                                          channel_epoch=result.channel_epoch)
        if self._decoder.failure is not None and not self._decoder_failed:
            self._decoder_failed = True
            logging.getLogger(__name__).warning('ARDOP decoder stopped: %s', self._decoder.failure)
            self.modem.receive_fault()

    def poll(self):
        for chunk in self.lane.poll():
            with self._decoder_lock:
                generation, boundary = self.modem.receive_boundary
                if any(f.cause == 'flush' for f in chunk.faults):
                    self._reset_decoder(chunk.at)
                if generation != self._decoder_generation:
                    self._reset_decoder(max(chunk.at, boundary))
                if self._capture_next is None:
                    self._next = max(self._next, chunk.at)
                # Missed air, as PACTOR and VARA take it: the lost card indices
                # reach the decoder as silence, so its positions stay the card's
                # and a contact meets the hole as a fade.
                hole = max(0, chunk.at - self._next)
                samples = chunk.samples[max(0, self._next - chunk.at):]
                if len(samples):
                    samples = np.concatenate((np.zeros(hole, np.float32), samples),
                                             dtype=np.float32)
                    at = self._next
                    ours = np.zeros(len(samples), dtype=bool)
                    for start, end in self._muted_spans:
                        lo, hi = max(0, start-at), min(len(samples),
                            (end if end is not None else at+len(samples))-at)
                        if hi > lo:
                            samples[lo:hi] = 0
                            ours[lo:hi] = True
                    if self.modem.burst:
                        self._deliver_audio(samples, ours)
                    accepted = self._decoder.submit(
                        self._decoder_serial, self._decoder_generation,
                        self._decoder_channel_epoch, at, samples,
                        self.modem.expected_session(), self.modem.rx_epoch())
                    self._next += len(samples)
                    if not accepted and self._decoder.failure is None:
                        self._reset_decoder(self._next)
                        if self._decoder.ready:
                            self.modem.receive_fault()
                        else:
                            # A busy machine can take longer to start the child than
                            # the queue holds. That audio goes unheard; nothing has failed.
                            self._decoder.discard()
                            logging.getLogger(__name__).warning(
                                'ARDOP decoder is still starting; ARDOP hears nothing yet')
                self._capture_next = chunk.at + len(chunk.samples)
        self._poll_receive()
        return []

    def _deliver_audio(self, samples, ours):
        heard = samples[~ours]
        if ours.any():
            if self._quieted and not heard.size:
                return
            heard = np.concatenate((np.zeros(CARD_RATE_HZ // 10, np.float32), heard))
        self._quieted = bool(ours.any())
        self.modem.deliver_audio(heard, generation=self._decoder_generation,
                                 channel_epoch=self._decoder_channel_epoch)

    def _poll_receive(self, *, force=False):
        with self._decoder_lock:
            self._collect_frames()
        return False

    def _output(self, samples):
        with self._decoder_lock:
            start = int(self.station.audio.samples)
            span = [start, None]
            self._muted_spans.append(span)
            self._keyed_at = to_native(start, self.waveform.rate)
        self._transmitting = True
        try:
            # The session negotiates its bandwidth; the emission must follow it.
            self.waveform = Waveform('ardop', 12000, str(self.modem.emission_bandwidth))
            end = self.transmit(samples, why='ARDOP frame', responding=self.modem.connected,
                                on_ptt=self.modem.notify_ptt, gain=self.modem.drive_scale,
                                authority=self.modem.authority, fence=self.modem.control_fence)
            if end is None:
                from hfmodem.besra.host.modem_core import TransmitRefused
                raise (TransmitRefused if self.refused else OSError)(self.refusals[-1])
        finally:
            with self._decoder_lock:
                span[1] = int(self.station.audio.samples)
            self._transmitting = False

    def stop(self):
        try:
            self.modem.stop()
        finally:
            self._decoder.close()

    def decode(self, samples: np.ndarray):
        raise AssertionError('ARDOP receives through its rolling decoder')

    def on_frame(self, frame) -> None:
        self.modem.deliver_frames([frame])


class ShrikeLink(ProtocolLink):
    """PACTOR-1/2/3.

    Without a host this uses a rolling lane for monitoring. With host='ptc', a
    StreamLane hands each indexed sample once to the native onair driver. That
    driver keeps its own raster and submits exact indices to the station arbiter.

    `rxfront.decode_events` reports each event once and derives the protocol from
    the decoder rather than from the event kind — a shared kind lies, and one did:
    a PACTOR-1 link setup announced itself as PACTOR-3 on an operator's screen.
    """

    waveform = Waveform("pactor", 48000)

    @classmethod
    def validate_options(cls, options):
        import math
        value = options.get('drive_reference_mv', 3000) if isinstance(options, dict) else None
        if (not isinstance(options, dict) or set(options) - {'drive_reference_mv'}
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ConfigError('PACTOR supports only a finite positive drive_reference_mv')

    def __init__(self, station, *, on_event=None, **kw) -> None:
        self._on_event = on_event
        cfg = getattr(getattr(station, 'cfg', None), 'protocols', {}).get('pactor')
        self._native = (cfg is not None and cfg.host in ('ptc', 'ptc-managed')
                        and station.arbiter is not None and station.rig is not None)
        super().__init__(station, **kw)
        self.runtime = None
        self._said_failure = None
        if self._native:
            from hfmodem.shrike.station_runtime import StationPtcRuntime
            self.validate_options(cfg.options)
            self.runtime = StationPtcRuntime(self,
                drive_reference_mv=cfg.options.get('drive_reference_mv', 3000),
                answers_alone=cfg.answers_alone)

    @property
    def active(self):
        # A failed owner keys nothing, so it holds no other lane off the air.
        return self.runtime is not None and self.runtime.failure is None and self.runtime.active

    def make_lane(self, depth):
        if self._native:
            return StreamLane(self.waveform.rate, depth=depth)
        return super().make_lane(depth)

    @contextmanager
    def moving_dial(self):
        with super().moving_dial(), (self.runtime.moving_dial() if self.runtime is not None
                                     else nullcontext()):
            yield

    def start(self):
        if self.runtime is not None:
            self.runtime.start()

    def stop(self):
        if self.runtime is not None:
            self.runtime.stop()

    def restart(self):
        """A fresh owner on this lane in place of one that failed; its host is served again by the caller."""
        from hfmodem.shrike.station_runtime import StationPtcRuntime
        old = self.runtime
        old.stop()
        self.runtime = StationPtcRuntime(self, drive_reference_mv=old.drive_reference_mv,
                                         answers_alone=old.answers_alone)
        self.runtime.start()

    def poll(self):
        if self.runtime is None:
            return super().poll()
        try:
            return self.runtime.pump()
        except RuntimeError:
            failure = self.runtime.failure
            if failure is None:
                raise
        # A failed owner costs PACTOR alone: its lane keeps draining, and the
        # station's other lanes carry on until the owner is restarted.
        if self._said_failure is not failure:
            self._said_failure = failure
            print(f'PTC station owner failed: {failure}; the station carries on without PACTOR',
                  file=sys.stderr, flush=True)
        return []

    def decode(self, samples: np.ndarray):
        from hfmodem.shrike import rxfront
        return list(rxfront.decode_events(np.asarray(samples, float)))

    def on_frame(self, frame) -> None:
        if self._on_event:
            self._on_event(frame)


class SabirLink(ProtocolLink):
    """The clean-sheet protocol's station-owned ARQ stack.

    Its session was written against a simulated air — two endpoints, one
    thread, virtual time — so binding it here means supplying that same port over
    a real radio, which is `station.air.StationAir` and is the whole of M5.

    That is why this one takes the stream rather than windows of it: the segmenter
    that decides where a burst starts carries an adaptive floor, and overlapping
    windows would re-teach it the same audio on every poll.
    """

    waveform = Waveform("sabir", 48000)

    def __init__(self, station, modem=None, **kw) -> None:
        self.modem = modem
        self.air = None
        super().__init__(station, **kw)

    @property
    def active(self):
        end = self.air._end if self.air is not None else None
        return end is not None and str(end.link.fsm.state) not in ("DISCONNECTED", "LISTENING")

    def make_lane(self, depth: int):
        from hfmodem.station.air import StationAir
        lane = StreamLane(self.waveform.rate, depth=depth)
        self.air = StationAir(self, lane, log=lambda m: print(m, file=sys.stderr))
        return lane

    def poll(self):
        """The air owns the endpoint, so audio is handed across rather than
        decoded here — everything that touches the state machine runs on its
        thread."""
        self.air.pump()
        return []

    def start(self) -> None:
        self.air.start()

    def stop(self) -> None:
        self.air.stop()

    def decode(self, samples: np.ndarray):
        raise AssertionError("sabir receives through its air, not a lane decode")

    def on_frame(self, frame) -> None:
        raise AssertionError("sabir receives through its air, not a lane decode")


class KestrelLink(ProtocolLink):
    """VARA host and receiver share one owner and the station's arbiter.

    Every burst supplies its actual bandwidth, which selects the corresponding
    measured occupied-band row. No audio device or physical key lives here.
    """

    waveform = Waveform("vara", 48000)

    def __init__(self, station, **kw):
        from hfmodem.kestrel.host.station_runtime import StationVaraRuntime
        self._transmitting = False
        self.playback_ended_at = None
        super().__init__(station, **kw)
        self.runtime = StationVaraRuntime(self)
        self._next = None

    @property
    def active(self):
        return self._transmitting or self.runtime.active

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def start(self):
        self.runtime.start()

    def stop(self):
        self.runtime.stop()

    def poll(self):
        transport = self.runtime.transport
        for chunk in self.lane.poll():
            lost = [f.index for f in chunk.faults if f.cause != 'flush']
            flushed = any(f.cause == 'flush' for f in chunk.faults)
            if flushed:
                transport.flushed(chunk.at)
            if lost:
                # Missed air, as PACTOR's station input takes it: blocks the lane
                # dropped keep their card indices as silence, so the receiver's
                # sample time runs on and VARA's ARQ meets the hole as a fade.
                filled = (max(0, chunk.at - self._next)
                          if self._next is not None and not flushed else 0)
                if filled:
                    transport.feed(self._next, np.zeros(filled, np.float32))
                transport.capture_gap(max(lost), filled)
            transport.feed(chunk.at, chunk.samples)
            self._next = chunk.at + len(chunk.samples)
        return []

    def emit(self, samples, bandwidth, *, responding=False, on_ptt=None, marks=None,
             authority=None, fence=None):
        self.playback_ended_at = None
        self.waveform = Waveform('vara', 48000, bandwidth)
        end = self.transmit(np.asarray(samples), why='VARA frame', responding=responding,
                            on_ptt=on_ptt, marks=marks, authority=authority, fence=fence)
        if end is None:
            return False
        audio = self.station.audio
        dac_time = getattr(audio, 'dac_time', None)
        lat = getattr(audio, 'loop_lat', None)
        if dac_time is not None and lat is not None:
            # The arbiter returns a capture index; remove loop latency
            # to recover the final output frame on the DAC clock. A burst
            # that aired never fails for want of that clock.
            try:
                self.playback_ended_at = dac_time(end - lat)
            except AudioError:
                pass
        return True

    def decode(self, samples: np.ndarray):
        raise AssertionError('VARA receives through its stream owner')

    def on_frame(self, frame) -> None:
        raise AssertionError('VARA receives through its stream owner')


class _ThreadedModemLink(ProtocolLink):
    indexed_audio = True

    def pin_active(self):
        ctl = getattr(self.modem, "ctl", None)
        return (ctl.state != ctl.AVAILABLE if ctl is not None else self.active)

    def __init__(self, station, **kw):
        self._expect_audio = None
        super().__init__(station, **kw)

    def make_lane(self, depth: int):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def _feed(self, at, chunk):
        if self.indexed_audio:
            self.modem.feed(at, chunk)
        else:
            self.modem.feed(chunk)

    def poll(self):
        for at, chunk in self.lane.poll():
            expect = at if self._expect_audio is None else self._expect_audio
            if at > expect:
                gap = at - expect
                if gap > CARD_RATE_HZ:
                    self.modem.mark_audio_gap()
                else:
                    self._feed(expect, np.zeros(gap, dtype=np.float32))
            self._feed(at, chunk)
            self._expect_audio = at + len(chunk)
        return []

    def _send(self, audio: np.ndarray, rate: int):
        if rate != self.waveform.rate:
            raise ValueError(f"{self.waveform.name}: expected {self.waveform.rate} Hz, got {rate}")
        end = self.transmit(audio)
        return self.refusals[-1] if end is None else end

    def start(self) -> None:
        self.modem.start()

    def stop(self) -> None:
        arbiter = self.station.arbiter
        if arbiter is not None:
            arbiter.disable(self.waveform.name, "lane stopped")
        rig = self.station.cfg.rig
        # Let the current burst finish, then allow one maximum-sized receive item.
        limit = rig.max_key_s + rig.ptt.settle_s + self.modem._audio_limit / self.modem.card_rate
        if not self.modem.stop(timeout=limit):
            raise LeaseTimeout(self.waveform.name)
        self.release_dial_pin()


class BateleurLink(_ThreadedModemLink):
    """The bateleur modem (docs/implementation/bateleur).

    A transmission can run for minutes — a long-interleave message has a
    4.8 s preamble before its first byte — which no rolling window holds, and
    decoding it again on every poll would cost more than real time. So it takes
    the stream, every sample once, and runs its own streaming receiver on the
    modem's thread, the arrangement sabir's air uses and for the same reason.

    The modem renders at 9600 Hz; the arbiter converts at the edge, as for
    every protocol. A burst longer than the rig's ``max_key_s`` is never asked
    for: the modem splits the message into transmissions that each fit.

    ``bandwidth`` is read once, here, for both the modem and the gate
    (docs/CONFIG.md).
    """

    waveform = Waveform("bateleur", BATELEUR_RATE, "3000")

    def __init__(self, station, **kw) -> None:
        from hfmodem.bateleur.modem import BateleurModem
        proto = station.cfg.protocols.get("bateleur")
        bw = (proto.bandwidth if proto else "") or "3000"
        self.waveform = Waveform("bateleur", BATELEUR_RATE, bw)
        rig = station.cfg.rig
        self.modem = BateleurModem(
            self._send, card_rate=CARD_RATE_HZ, max_key_s=longest_burst_s(rig.max_key_s, rig.ptt.settle_s),
            log=lambda m: print(m, file=sys.stderr), trim=(bw == "3000"))
        super().__init__(station, **kw)

    indexed_audio = False

    def _send(self, audio: np.ndarray, rate: int) -> str:
        result = super()._send(audio, rate)
        return result if isinstance(result, str) else ""


class AleLink(_ThreadedModemLink):
    """2G ALE (MIL-STD-188-141B appendix A).

    The one lane that moves the radio. While available it scans the channels
    in ``[protocols.ale] channels``, retuning the rig to each; linked, it stays
    on the channel the link was made on, and whatever else the station runs
    then runs there. A retune is refused while anything is keyed, and the scan
    tries again on its next step.

    The channels are dial frequencies, as ALE channel lists publish them. The
    rig is told the channel centre (``Rig.tune`` derives the dial from it), so
    the dial is exactly the listed frequency.

    Like bateleur it takes the stream, every sample once, and runs on its own
    thread; its receiver and controller carry state across chunks.
    """

    waveform = Waveform("ale", ALE_RATE)

    def __init__(self, station, **kw) -> None:
        from hfmodem.bateleur.ale.controller import Config
        from hfmodem.bateleur.ale.modem import AleModem
        self.station = station
        p = station.cfg.protocols["ale"]
        check_linking_protection(station.cfg.station.regulatory, p.lp_level)
        self.dials = [int(round(f)) for f in p.channels]
        self._others_sent = 0
        names = [f"{d / 1e3:.1f}" for d in self.dials]
        nets = {n["address"].upper(): (n["member"].upper(), n["slot"]) for n in p.nets}
        common = dict(scan_rate=p.scan_rate, scanning=len(self.dials) > 1,
                      listen_s=POUNCE_WINDOW_S, lp_level=p.lp_level, lp_key=p.lp_key,
                      channel_hz=[float(d) for d in self.dials],
                      max_key_s=longest_burst_s(station.cfg.rig.max_key_s, station.cfg.rig.ptt.settle_s))
        if p.conventions == "hflink":
            from hfmodem.bateleur.ale import hflink
            pilots = [self.dials.index(int(round(f))) for f in p.pilot_channels] or None
            cfg = hflink.config(p.addresses[0], names, base=p.base, pilot_channels=pilots,
                                **common)
            cfg.addresses = [a.upper() for a in p.addresses]
            cfg.nets.update(nets)
        else:
            cfg = Config(list(p.addresses), names, activity_s=p.activity_s,
                         sound_s=p.sound_s, nets=nets, **common)
        if p.lp_level:
            print(f"ale: linking protection AL-{p.lp_level} enabled; ALE words use the configured key", file=sys.stderr)
            for dial in self.dials:
                self._warn_protection(dial, p.lp_level)
        self.modem = AleModem(cfg, send=self._send, tune=self._tune, busy=self._busy,
                              card_rate=CARD_RATE_HZ, hold=self._held,
                              recording_boundaries=getattr(station, "recording_boundaries", None),
                              recording_positions=getattr(station, "recording_positions", None),
                              log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)

    def _warn_protection(self, dial: int, level: int) -> None:
        if level and amateur_hf(dial):
            profile = self.station.cfg.station.regulatory
            print(f"ale: warning: linking protection AL-{level} at {dial} Hz "
                  f"is inside an amateur band-plan range; your chosen {profile} "
                  "profile applies a warning here.",
                  file=sys.stderr)

    def transmit(self, audio: np.ndarray, **kw) -> int | None:
        level = self.modem.ctl.cfg.lp_level
        try:
            check_linking_protection(self.station.cfg.station.regulatory, level)
            if self.station.arbiter is not None and self.station.rig is not None:
                self._warn_protection(self.station.rig.dial(), level)
        except (ConfigError, RigError) as exc:
            self.refusals.append(str(exc))
            return None
        return super().transmit(audio, **kw)

    def _held(self):
        for name, lane in self.station.lanes.items():
            if name != "ale" and lane.active:
                return True
        return False

    def _send(self, audio: np.ndarray, rate: int):
        rig = self.station.rig
        with self.dial_exchange():
            try:
                if rig is not None:
                    dial = rig.dial()
                    if abs(dial - self.dials[self.modem.ctl.channel]) > band.QSY_TOLERANCE_HZ:
                        if getattr(rig, "asynchronous", False) and rig.dial_provenance != "read":
                            rig.advisories.append(f"ALE channel dial differs from assumed {dial} Hz; CAT frequency unverified")
                        else:
                            return "rig dial differs from ALE channel"
            except RigError as exc:
                return f"dial read failed: {exc}"
            return super()._send(audio, rate)

    def _tune(self, channel: int):
        if self._held():
            return None
        rig = self.station.rig
        audio = self.station.audio
        arbiter = self.station.arbiter
        try:
            with arbiter.try_hold() if arbiter is not None else nullcontext(True) as held:
                if not held:
                    return None
                if rig is not None:
                    self.release_dial_pin()
                    try:
                        rig.tune(self.dials[channel] + band.DIAL_OFFSET_HZ)
                    finally:
                        # Publish before releasing retune ownership.  A queued
                        # RPR request then fails eligibility on the new dial.
                        rpr = self.station.lanes.get("rpr")
                        if rpr is not None:
                            rpr.retuned(int(audio.sample_now()) if audio is not None else 0)
        except RigError as exc:
            print(f"ale: rig would not tune to {self.dials[channel] / 1e3:.1f} kHz ({exc})", file=sys.stderr)
            return None
        return int(audio.sample_now()) if audio is not None else 0

    def _busy(self, audio: np.ndarray) -> bool:
        return is_busy(audio, CARD_RATE_HZ, occupied_hz("ale"))[0]

    def _load_directory(self, sources) -> None:
        from hfmodem.bateleur.ale import directory as D
        srcs = [None if s == "default" else s for s in sources]
        result = []
        done = threading.Event()

        def load():
            # This worker owns only inputs and a private result. DNS and a slow
            # body can outlive us, but cannot retain or mutate the radio/link.
            try:
                result.append(D.load(srcs, timeout=30.0))
            except (OSError, ValueError) as exc:
                result.append(exc)
            finally:
                done.set()

        deadline = time.monotonic() + self._directory_budget
        threading.Thread(target=load, name="ale-directory-io", daemon=True).start()
        while not self._directory_stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if done.is_set():
                if result and not isinstance(result[0], Exception):
                    self.modem.directory = result[0]
                    print(f"ale: directory: {result[0].summary()}", file=sys.stderr)
                return
            self._directory_stop.wait(min(.02, remaining))

    def poll(self):
        super().poll()
        # Other protocols' bursts are the link's traffic (Twa, A.5.5.3.5).
        sent = self.station.arbiter.last_sent if self.station.arbiter is not None else {}
        latest = max((e for p, e in list(sent.items()) if p not in ("ale", "ident")), default=0)
        if latest > self._others_sent:
            self._others_sent = latest
            self.modem.activity(latest)
        return []

    def start(self) -> None:
        self.modem.start()
        sources = self.station.cfg.protocols["ale"].directory
        if sources:
            self._directory_budget = 30.0
            self._directory_stop = threading.Event()
            self._directory_thread = threading.Thread(
                target=self._load_directory, args=(list(sources),),
                name="ale-directory", daemon=True)
            self._directory_thread.start()

    def stop(self) -> None:
        stop = getattr(self, "_directory_stop", None)
        if stop is not None:
            stop.set()
        super().stop()
        directory = getattr(self, "_directory_thread", None)
        if directory is not None:
            if not join(directory, time.monotonic() + .25):
                raise LeaseTimeout("ale-directory")
        rig = self.station.rig
        if rig is not None:
            try:
                rig.tune(self.station.cfg.rig.centre_hz)
            except RigError as exc:
                print(f"ale: could not restore station frequency ({exc})", file=sys.stderr)



class SelcallLink(_ThreadedModemLink):
    """HF selcall (CCIR 493-4 land mobile, the UN open 6-digit selcall).

    It listens on whatever channel the radio is on, reports every call it
    hears, and sends calls on command. It never moves the radio: a network
    that scans for selcall wants the radio's own scanning, or the ALE lane's.
    """

    waveform = Waveform("selcall", SELCALL_RATE)

    def __init__(self, station, **kw) -> None:
        from hfmodem.bateleur.selcall.modem import SelcallModem
        p = station.cfg.protocols["selcall"]
        self.modem = SelcallModem(list(p.addresses), send=self._send, card_rate=CARD_RATE_HZ,
                                  dots_s=p.dots_s, invert=p.invert, acknowledge=p.acknowledge,
                                  log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)



class DscLink(_ThreadedModemLink):
    """Maritime DSC, on whatever channel the radio is on. It never moves the radio."""

    waveform = Waveform("dsc", DSC_RATE)

    def __init__(self, station, **kw) -> None:
        from hfmodem.bateleur.dsc.modem import DscModem
        p = station.cfg.protocols["dsc"]
        self.modem = DscModem(list(p.addresses), send=self._send, card_rate=CARD_RATE_HZ,
                              invert=p.invert, acknowledge=p.acknowledge, emergency=p.emergency,
                              max_key_s=longest_burst_s(station.cfg.rig.max_key_s,
                                                        station.cfg.rig.ptt.settle_s),
                              log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)


@dataclass
class RprRequest:
    identifier: int
    frame: bytes
    state: RequestState
    queued: float
    attempts: int = 0
    deferrals: int = 0
    completion: tuple[str, str] | None = None
    channel_epoch: int = 0


class RprLink(ProtocolLink):
    """A streaming packet lane with one FIFO transmit worker and one KISS owner."""

    waveform = Waveform("rpr", CARD_RATE_HZ)

    @classmethod
    def validate_options(cls, options):
        from hfhost.config import ConfigError

        if not isinstance(options, dict):
            raise ConfigError("rpr options must be a table")
        allowed = {"limiter", "level", "txdelay", "persistence", "slot_ms", "tx_events",
                   "drive_reference_mv"}
        if options.keys() - allowed:
            raise ConfigError(f"unknown rpr options: {sorted(options.keys() - allowed)}")
        if "limiter" in options and type(options["limiter"]) is not bool:
            raise ConfigError("rpr limiter must be boolean")
        for key, lo, hi in (("level", 0, 1), ("txdelay", 0, 2550),
                            ("persistence", 0, 255), ("slot_ms", 1, 2550),
                            ("drive_reference_mv", 30, 10000)):
            if key in options and (type(options[key]) is not int or
                                   not lo <= options[key] <= hi):
                raise ConfigError(f"rpr {key} must be an integer in {lo}..{hi}")
        if "tx_events" in options and (not isinstance(options["tx_events"], str) or
                                       not options["tx_events"] or "\0" in options["tx_events"]):
            raise ConfigError("rpr tx_events must be a nonempty path")

    def __init__(self, station, *, on_frame=None, **kw):
        from hfmodem.brubru import rx, tx, waveform
        from hfmodem.brubru.access import Access

        options = dict(station.cfg.protocols["rpr"].options)
        self.limiter = options.get("limiter", True)
        self.level = options.get("level", 0)
        self.txdelay = options.get("txdelay", 100)
        self.access = Access(options.get("persistence", 63), options.get("slot_ms", 100))
        self.receiver = rx.Receiver()
        self.decimator = waveform.Decimator()
        self._expected = None
        self._discard_fault = None
        self._on_frame = on_frame
        self.host = None
        self.packet_engine = None
        self.drive_scale = 1.0
        self.received = deque(maxlen=64)
        self.rx_events = deque(maxlen=64)
        self.events = TxEvents("rpr")
        self.outcomes = deque(maxlen=64)
        self._journal_path = options.get("tx_events")
        self._journal_lock = threading.Lock()
        self._condition = threading.Condition()
        self._queue = deque()
        self._active = None
        self._stopping = False
        self._worker = None
        self._identifier = 0
        self._history = None
        self._channel_boundary = (station.arbiter.receive_boundary
                                  if station.arbiter is not None else (0, 0))
        self._assessment_boundary = self._channel_boundary
        self._assessment_lock = threading.Lock()
        super().__init__(station, **kw)
        from hfmodem.ax25.boundaries import RawBoundaries
        self.recording_tracker = RawBoundaries(self, getattr(getattr(station.cfg, 'station', None), 'mycall', ''))
        # Measure after card conversion before accepting any client parameters.
        tx.onset_s(False)
        tx.onset_s(True)

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def retuned(self, index):
        """Invalidate both queued receive samples and the prior channel floor."""
        self.recording_tracker.close("raw KISS retune")
        self.lane.fault(index, "ALE retune")
        self.access.retune(index, self.lane.fault_serial)

    def poll(self):
        result = []
        for chunk in self.lane.poll():
            at, samples = chunk
            boundary = (self.station.arbiter.receive_boundary
                        if self.station.arbiter is not None else (0, 0))
            if boundary != self._channel_boundary:
                self._channel_boundary = boundary
                self.receiver.reset()
                self._expected = None
                self._sync_assessment()
            skip = max(0, boundary[1]-at)
            samples, at = samples[skip:], at+skip
            if chunk.faults:
                fault = max(chunk.faults, key=lambda f: (f.index, f.serial))
                self._discard_fault = fault.index
                self.rx_events.append((fault.index, ", ".join(dict.fromkeys(
                    f.cause for f in chunk.faults))))
                self.receiver.reset()
                self.access.hold(False)
                self.access.fault(fault.index, chunk.faults[-1].serial)
                self._expected = None
            if self._discard_fault is not None:
                boundaries = [b for b in chunk.boundaries if b > self._discard_fault]
                if not boundaries:
                    continue
                resume = min(boundaries)
                skip = max(0, resume - at)
                samples, at = samples[skip:], max(at, resume)
                self._discard_fault = None
                self.access.fault(at, self.lane.fault_serial)
            if not len(samples):
                continue
            if self._expected != at:
                self.decimator.reset(at)
                native = (at + (self.decimator.DELAY - at) % 5 - self.decimator.DELAY) // 5
                self.receiver.reset(native)
            self._expected = at + len(samples)
            # DCD and acquisition advance together, so a held frame freezes its floor.
            for offset in range(0, len(samples), self.access.WINDOW):
                card = samples[offset:offset + self.access.WINDOW]
                _, values = self.decimator.feed(at + offset, card)
                held = self.receiver.held
                decoded = self.receiver.feed(values)
                if self.receiver.preambles:
                    self.access.preamble(at + offset + len(card))
                    self.receiver.preambles.clear()
                self.access.hold(held or self.receiver.held or bool(decoded))
                self.access.feed(at + offset, card)
                self.access.hold(self.receiver.held)
                for burst in decoded:
                    position = 5 * burst.ref + self.decimator.DELAY
                    self.received.append((position, burst))
                    for raw in burst.frames:
                        self.on_frame(raw, channel_epoch=boundary[0])
                    result.append((position, burst))
            while self.receiver.events:
                index, reason = self.receiver.events.popleft()
                self.rx_events.append((5 * index + self.decimator.DELAY, reason))
        with self._condition:
            self._condition.notify_all()
        return result

    def on_frame(self, raw, *, channel_epoch=None):
        if (self.station.arbiter is not None and channel_epoch is not None
                and channel_epoch != self.station.arbiter.receive_boundary[0]):
            return
        if getattr(self.host, '_client', None) is not None and self.packet_engine is None:
            self.recording_tracker.observe(raw)
        from hfmodem.ax25.frame import parse
        from hfmodem.ax25.connected import callsign
        try:
            frame = parse(raw)
        except ValueError:
            pass
        else:
            print(f"rpr RX from {callsign(frame.addresses[1])} control=0x{frame.control:02x}",
                  file=sys.stderr, flush=True)
        if self.host is not None:
            if channel_epoch is None:
                self.host.send_frame(raw)
            elif self.host is self.packet_engine:
                self.host.send_frame(raw, channel_epoch=channel_epoch)
            else:
                self.host.send_frame(raw)
        if self._on_frame is not None:
            self._on_frame(raw)

    def set_parameter(self, command, value):
        with self._condition:
            if command == 1:
                self.txdelay = value * 10
            elif command == 2:
                self.access.persistence = value
            elif command == 3:
                self.access.slot_ms = value * 10
            self._condition.notify_all()

    def enqueue(self, raw):
        with self._condition:
            self._identifier += 1
            request = RprRequest(self._identifier, bytes(raw), RequestState(), time.monotonic())
            arbiter = self.station.arbiter
            request.channel_epoch = arbiter.receive_boundary[0] if arbiter is not None else 0
            request.recording_epoch = self.recording_tracker.epoch
            if self._stopping or len(self._queue) + (self._active is not None) >= 16:
                reason = "stopped" if self._stopping else "inbound queue full"
            elif arbiter is not None and arbiter.scan_held:
                reason = "station scanner lease held"
            else:
                self._queue.append(request)
                self._condition.notify_all()
                return request
        self._record(request, "refused", reason)
        return request

    @property
    def active(self):
        return ((self.packet_engine is not None and self.packet_engine.active)
                or self._active is not None or bool(self._queue))

    def _record(self, request, outcome, reason="", *, final=True, **fields):
        if not wait_until(lambda r: self._journal_lock.acquire(True, r), time.monotonic() + 2):
            self._fatal("rpr journal producer did not drain")
        try:
            event = self.events.record("completed", request.identifier, outcome=outcome,
                                       reason=reason, attempt=request.attempts,
                                       deferrals=request.deferrals, state=request.state.value,
                                       **fields)
            self.outcomes.append(event)
            self._drain_events()
            if final:
                request.completion = (outcome, reason)
        finally:
            self._journal_lock.release()

    def _fatal(self, why):
        fatal = getattr(self.station, "fatal_shutdown", None)
        if fatal is not None:
            fatal(why)
        raise LeaseTimeout(why)

    def _drain_events(self):
        lines = self.events.lines()
        if self._journal_path and lines:
            with open(self._journal_path, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            print("\n".join(lines), flush=True)

    def flush_events(self, timeout=None):
        acquired = (self._journal_lock.acquire() if timeout is None else
                    wait_until(lambda r: self._journal_lock.acquire(True, r), time.monotonic() + timeout))
        if acquired:
            try:
                self._drain_events()
            finally:
                self._journal_lock.release()
        return acquired

    def drop_pending(self):
        self.recording_tracker.close("raw KISS attachment lost")
        with self._condition:
            pending = list(self._queue)
            self._queue.clear()
            for request in pending:
                request.state.cancel()
            self._condition.notify_all()
        for request in pending:
            self._record(request, "error", "cancelled")

    def start(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self._run, name="rpr-tx", daemon=True)
            self._worker.start()

    def stop(self):
        with self._condition:
            self._stopping = True
            for request in self._queue:
                request.state.cancel()
            if self._active is not None:
                self._active.state.cancel()
            self._condition.notify_all()
        arbiter = self.station.arbiter
        if arbiter is not None:
            arbiter.disable("rpr", "lane stopped")
        self.drop_pending()
        if self._worker is not None:
            limit = self.station.cfg.rig.max_key_s + self.station.cfg.rig.ptt.settle_s + 5
            if not join(self._worker, time.monotonic() + limit):
                self._fatal("rpr worker did not stop")
        contact_ended(getattr(self.packet_engine, 'engine', None), 'RPR lane stopped')
        if not self.flush_events(timeout=2):
            self._fatal("rpr journal did not stop")

    def _fresh_after(self):
        arbiter = self.station.arbiter
        if arbiter is not None:
            history = arbiter.transmit_history()
            if history != self._history:
                self._history = history
                return history.capture_floor
        return None

    def _fresh(self):
        self._sync_assessment()
        after = self._fresh_after()
        if after is not None:
            self.access.require_fresh(after)

    def _eligible(self):
        self._sync_assessment()
        return self.access.eligible(self.lane.fault_serial, fresh_after=self._fresh_after(),
                                    transmitting=True)

    def _sync_assessment(self):
        arbiter = self.station.arbiter
        if arbiter is not None:
            boundary = arbiter.receive_boundary
            with self._assessment_lock:
                if boundary != self._assessment_boundary:
                    self.access.retune(boundary[1], self.lane.fault_serial)
                    self._assessment_boundary = boundary

    def _run(self):
        while True:
            with self._condition:
                while not self._queue and not self._stopping:
                    self._condition.wait(0.05)
                if self._stopping:
                    return
                request = self._queue.popleft()
                self._active = request
            try:
                self._serve(request)
            except Exception as exc:
                logging.getLogger(__name__).exception("rpr transmit worker: %s", exc)
                self._record(request, "error", str(exc))
            finally:
                with self._condition:
                    self._active = None
                self.sync_dial_pin()

    def _serve(self, request):
        with self.dial_exchange():
            return self._serve_packet(request)

    def _serve_packet(self, request):
        from hfmodem.brubru.tx import lead_s, transmit

        arbiter, rig = self.station.arbiter, self.station.rig
        if arbiter is None or rig is None:
            self._record(request, "refused", "station has no transmitter")
            return
        settle = self.station.cfg.rig.ptt.settle_s
        lead = lead_s(self.txdelay, settle, self.limiter)
        budget = longest_burst_s(rig.max_key_s, lead)
        if budget <= 0:
            self._record(request, "refused", "burst cannot fit the rig's keyed interval: "
                         f"complete keyed interval exceeds max_key_s {rig.max_key_s:g}")
            return
        try:
            bursts = transmit([request.frame], self.level, limiter=self.limiter,
                              max_key_s=lead + budget,
                              txdelay=self.txdelay, settle_s=settle)
            if len(bursts) != 1:
                raise ValueError("frame fits no permitted class")
            burst, = bursts
        except ValueError as exc:
            self._record(request, "refused", str(exc))
            return
        while True:
            if request.state.value == "cancelled":
                self._record(request, "error", "cancelled")
                return
            if request.channel_epoch != arbiter.receive_boundary[0]:
                self._record(request, "refused", "channel changed before packet transmission")
                return
            if time.monotonic() - request.queued >= 60:
                self._record(request, "refused", "request expired")
                return
            self._fresh()
            if not self.access.contend(time.monotonic(), self.lane.fault_serial):
                with self._condition:
                    self._condition.wait(0.02)
                continue
            req = TxRequest(LIVE, request.identifier, "rpr", burst.audio, 9600,
                            self.waveform.emission(rig.dial(), power_w=self.station.cfg.declared_power_w),
                            settle_s=settle, state=request.state,
                            eligible=lambda: request.channel_epoch == arbiter.receive_boundary[0]
                                             and self._eligible(),
                            lead_s=burst.lead_s(self.txdelay, settle), expires=request.queued + 60,
                            gain=self.drive_scale)
            try:
                result = arbiter.submit_result(req)
            except Exception as exc:
                request.state.commit()
                request.attempts += 1
                self._record(request, "error", str(exc), arbiter_state=None)
                return
            finally:
                if self.access.transmitting:
                    self.access.tx(False, int(self.station.audio.sample_now()))
            if result.outcome == "deferred":
                request.deferrals += 1
                self.access.require_fresh(max(arbiter.transmit_history().capture_floor, self.access.evaluated))
                continue
            request.attempts += 1
            outcome = "error" if result.outcome == "invalidated" else result.outcome
            retry_invalidated = (result.outcome == "invalidated" and result.state == "waiting"
                                 and request.attempts == 1)
            if (result.outcome == 'sent' and self.packet_engine is None
                    and getattr(self.host, '_client', None) is not None):
                self.recording_tracker.observe(request.frame, transmitted=True,
                                               epoch=request.recording_epoch)
            self._record(request, outcome, result.reason, final=not retry_invalidated, end=result.end,
                         displacement=result.displacement, unkey_confirmed=result.unkey_confirmed)
            if result.outcome == "sent":
                self.sent += 1
            if retry_invalidated:
                self.access.require_fresh(max(arbiter.transmit_history().capture_floor, self.access.evaluated))
                continue
            return


#: What `station/process.py` builds when a protocol is enabled. A dict rather than
#: a registry class: these links are known at import time.
LINKS = {
    "pactor": ShrikeLink,
    "vara": KestrelLink,
    "ardop": BesraLink,
    "sabir": SabirLink,
    "bateleur": BateleurLink,
    "ale": AleLink,
    "selcall": SelcallLink,
    "dsc": DscLink,
    "rpr": RprLink,
}
