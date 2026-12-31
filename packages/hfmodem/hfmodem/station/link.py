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

import itertools
import math
import sys
import logging
import threading
import time
from dataclasses import dataclass, replace
from collections import deque
from contextlib import contextmanager, nullcontext

from hfmodem.bateleur.spec import FS as BATELEUR_RATE
from hfmodem.bateleur.ale.fsk import FS as ALE_RATE
from hfmodem.bateleur.dsc.fsk import FS as DSC_RATE
from hfmodem.peregrine.phy import FS as HFDL_RATE
from hfmodem.peregrine.selcal import FS as AIR_SELCAL_RATE
from hfmodem.bateleur.selcall.fsk import FS as SELCALL_RATE
from hfmodem.bateleur.spec import FS as FLSU_RATE

import numpy as np

from hfhost.config import ConfigError
from hfmodem.core import band
from hfmodem.core.audio import (READER_LOST_S, AudioError, BurstDamaged, RollingLane, StreamFault, StreamLane,
                                arm_notice)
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
from hfhost.waits import join, sleep_until, wait_until
from hfmodem.station.bursts import carrying
from hfmodem.station.arbiter import LIVE, ERRAND, MissedIndex, Refused, RequestState, TxRequest, longest_burst_s


#: What a resting receiver keeps. A VARA or ARDOP call runs 1.75 s and the caller
#: repeats 2 s behind it, so a call this no longer holds is past answering.
REST_HOLD_S = 3.

#: How soon a paused card must be delivering again for the contact to go on.
CARD_RESUMES_S, CARD_FRESH_S = READER_LOST_S, .05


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


def marks_openings(station, mode):
    """Whether `mode`'s connect bursts go out with the mark of `core.mark`."""
    settings = getattr(getattr(station, 'cfg', None), 'station', None)
    return getattr(settings, 'recognize', False) and mode in settings.mark


def _flush(chunk, **changes):
    return replace(chunk, faults=(StreamFault(chunk.at, "flush", 0),), **changes)


def _names_station(arbiter, call):
    identity = getattr(arbiter, 'identity', None)
    return bool(identity and call and call.partition('-')[0].upper() == identity.mycall)


class ProtocolLink:
    """One protocol on the station's radio.

    Subclasses supply `decode` and `on_frame`; everything else — the lane, the
    request, the refusal handling — is the same for all four, because the parts
    that differ are the waveform and the ARQ, and neither of those belongs here.
    """

    waveform: Waveform
    active = False
    #: How long an answer may wait for received audio the computer is late in reading.
    #: The peer repeats soon after, and a later answer would land on that.
    answer_wait_s = math.inf

    @property
    def hearing(self):
        """Partial receive evidence can precede a contact."""
        return bool(getattr(getattr(self, 'modem', None), 'receiving', False))

    #: Card samples a receiver that fell behind dropped unread. Its owner alone writes it.
    lost_audio = 0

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
        #: The capture kept while resting, or None while this receiver listens.
        self._kept = None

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

    @property
    def resting(self):
        """Another protocol has the contact, so this one could answer nobody."""
        holder = getattr(getattr(self.station, "arbiter", None), "contact_protocol", None)
        return holder not in (None, self.waveform.name) and not self.active

    def listen(self):
        """The stream lane's capture, or nothing while this receiver rests.

        A rest opens and closes with a flush, so the decoder starts afresh on
        the last REST_HOLD_S: a call that straddles the contact's end is read
        whole.
        """
        chunks = self.lane.poll()
        if self.resting:
            opening = self._kept is None and bool(chunks)
            if opening:
                self._kept = deque()
            for chunk in chunks:
                if any(f.cause == "flush" for f in chunk.faults):
                    self._kept.clear()
                self._kept.append(chunk)
            floor = (chunks[-1].at + len(chunks[-1].samples) - round(REST_HOLD_S * CARD_RATE_HZ)
                     if chunks else 0)
            while self._kept and self._kept[0].at + len(self._kept[0].samples) <= floor:
                self._kept.popleft()
            return [_flush(chunks[0], samples=chunks[0].samples[:0])] if opening else []
        kept, self._kept = self._kept, None
        if not kept:
            return chunks
        first = kept.popleft()
        return [_flush(first), *kept, *chunks]

    # -- transmit ----------------------------------------------------------

    def transmit(self, audio: np.ndarray, *, why: str = "", at: int | None = None,
                 responding: bool = False, power_w: float | None = None,
                 on_ptt=None, gain: float = 1.0, marks=None, authority=None, fence=None,
                 owner_poll=None, about=None, identifies=False, wait_s=None) -> int | None:
        """Ask the station to put `audio` on the air. Returns the card index it
        ended at, or None if it was refused.

        The refusal reason is retained for the protocol and its host events.
        """
        try:
            with self.dial_exchange():
                return self._transmit(audio, why=why, at=at, responding=responding,
                    power_w=power_w, on_ptt=on_ptt, gain=gain, marks=marks,
                    authority=authority, fence=fence, owner_poll=owner_poll, about=about,
                    identifies=identifies, wait_s=wait_s)
        except RigError as exc:
            self.refusals.append(str(exc))
            return None

    def _transmit(self, audio, *, why, at, responding, power_w, on_ptt, gain,
                  marks, authority, fence, owner_poll, about, identifies, wait_s):
        if wait_s is None:
            wait_s = self.answer_wait_s if responding else math.inf
        arb = self.station.arbiter
        if arb is None:
            self.refusals.append("no arbiter: this station cannot transmit")
            return None
        reconnect = getattr(self.station, "reconnect", None)
        if reconnect is not None and reconnect.away:
            return self._ride_out(reconnect, fence)
        try:
            req = TxRequest(
                priority=LIVE if responding or at is not None else ERRAND, seq=0, protocol=self.waveform.name,
                audio=np.asarray(audio), rate=self.waveform.rate,
                emission=self.waveform.emission(
                    self.station.rig.dial(),
                    power_w=power_w if power_w is not None else self.station.cfg.declared_power_w),
                at=at, responding=responding, identifies=identifies,
                settle_s=self.station.cfg.rig.ptt.settle_s, on_ptt=on_ptt, gain=gain, marks=marks,
                authority=authority, control_fence=fence, owner_poll=owner_poll, about=about, wait_s=wait_s)
            end = arb.submit(req)
        except Exception as exc:
            if reconnect is not None and reconnect.explains(exc):
                return self._ride_out(reconnect, fence)
            if isinstance(exc, BurstDamaged) and self._card_resumed():
                logging.getLogger(__name__).warning(
                    "%s: burst damaged on its way out, left to the repeat: %s", self.waveform.name, exc)
                return int(self.station.audio.sample_now())
            if isinstance(exc, MissedIndex) and at is None and self._in_contact:
                return self._left_to_the_repeat(exc)
            if isinstance(exc, MissedIndex) and self.waveform.name == "js8":
                self.modem.station.observe("say", f"computer too late by {1000 * exc.shortfall / CARD_RATE_HZ:.0f} ms")
            if not isinstance(exc, (Refused, RigError)):
                raise
            self.refusals.append(str(exc))
            self.refused = isinstance(exc, Refused)
            return None
        self.sent += 1
        return end

    @property
    def _in_contact(self):
        return self.station.arbiter.contact_protocol == self.waveform.name

    def _left_to_the_repeat(self, why):
        """An answer whose time has passed counts as one the peer never heard."""
        logging.getLogger(__name__).warning("%s: not sent, left to the repeat: %s", self.waveform.name, why)
        return int(self.station.audio.sample_now())

    def _card_resumed(self):
        """In a contact, the card delivers again within `CARD_RESUMES_S` of a pause."""
        audio = self.station.audio
        return (self._in_contact
                and sleep_until(lambda: audio.callback_age() < CARD_FRESH_S, time.monotonic() + CARD_RESUMES_S))

    def _ride_out(self, reconnect, fence):
        """A burst the radio's absence took. In a contact it is one the peer never heard,
        which the ARQ repeats, so it counts as sent once the radio is back."""
        if (self._in_contact
                and reconnect.wait(lambda: fence is None or fence())):
            return int(self.station.audio.samples)
        self.refusals.append(self.station.rig.retired_why or "the radio is away")
        self.refused = True
        return None


class BesraLink(ProtocolLink):
    """One ARDOP session owner and a spawned rolling decoder.

    The child resamples and decodes capture windows. The parent masks local TX,
    rejects stale verdicts and posts frames to the session owner, which also
    applies host commands and protocol timers.
    """

    #: The 12 kHz core rate is normative to the protocol and is what the ardopcf
    #: cross-decode holds at.
    waveform = Waveform("ardop", 12000)
    answer_wait_s = .5

    def __init__(self, station, modem=None, **kw) -> None:
        from hfmodem.besra.decoder_process import DecoderProcess
        self._decoder_lock = threading.Lock()
        self._transmitting = False
        self._muted_spans = deque(maxlen=16)
        self._capture_next = None
        self._lost_to = 0
        self._keyed_at = -1
        self._quieted = False
        self.modem = modem or self._modem(station)
        super().__init__(station, **kw)
        self._decoder = (DecoderProcess(watch=True) if getattr(station, '_receiver', None) is not None
                         else DecoderProcess())
        self._decoder_serial = 0
        self._decoder_failed = False
        self._reset_decoder(0)
        self.modem.receive_poll = self._poll_receive
        self.modem.burst_heard = self._report_burst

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
            bandwidth=int(getattr(cfg, 'arqbw', '').removesuffix('MAX').removesuffix('FORCED') or 500),
            ptt_from_station=True, contact=ContactOwner(station.arbiter, 'ardop'),
            recording_boundaries=getattr(station, 'recording_boundaries', None),
            recording_positions=getattr(station, 'recording_positions', None))
        modem.set_burst(burst)
        settings = getattr(getattr(station, 'cfg', None), 'station', None)
        modem.core.automatic_id = getattr(settings, 'id_mode', 'mode') != 'none'
        modem.core.burst_known = getattr(station, 'burst_known', None)
        modem.core.marked = marks_openings(station, 'ardop')
        modem.core.wide = getattr(cfg, 'wide', False)
        if hasattr(station.cfg, 'resolved_profile'):
            def dial():
                reading = getattr(station.rig, 'dial_read', None)
                return reading[1] if reading else None
            modem.core.burst_limits(station.cfg, dial)
        modem.core.answer_cipher_modes = getattr(cfg, 'answer_cipher_modes', 'none')
        modem.core.regulatory = getattr(getattr(getattr(station, 'cfg', None), 'station', None),
                                        'regulatory', '')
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
            self.modem.burst_heard = self._report_burst
            self._reset_decoder(int(self.station.audio.samples))

    @property
    def active(self):
        return self._transmitting or self.modem.active

    _hearing = False

    @property
    def hearing(self):
        return self._hearing or super().hearing

    @property
    def ready(self):
        return self._decoder.ready or self._decoder.failure is not None

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def _reset_decoder(self, at):
        self._hearing = False
        generation, boundary = self.modem.receive_boundary
        self._decoder_serial += 1
        self._decoder_generation = generation
        self._decoder_channel_epoch = self.modem.channel_epoch
        self._next = self._read_to = max(at, boundary)

    def _report(self, pos, frame):
        bursts = getattr(self.station, 'bursts', None)
        if bursts is not None and not frame.header_only:
            receipt = ''
            if frame.name in ('DATAACK', 'DATANAK') and pos >= self._keyed_at:
                receipt = self.modem.core.peer_receipt(frame)
            bursts.put('read', sample=pos * CARD_RATE_HZ // self.waveform.rate, protocol='ardop',
                       said=(frame.name or 'frame') + receipt, ok=frame.ok, bytes=len(frame.payload),
                       caller=frame.caller, target=frame.target)

    def _report_burst(self, name):
        bursts = getattr(self.station, 'bursts', None)
        if bursts is not None:
            bursts.put('read', protocol='ardop', said=name if name.startswith('Burst') else f'Burst.{name}')

    @property
    def behind_s(self):
        """How much received audio its decoder has yet to read."""
        return max(0, self._next - self._read_to) / CARD_RATE_HZ

    def _collect_frames(self):
        from hfmodem.besra.arq.session import peer_quality
        for result in self._decoder.poll():
            if result.serial != self._decoder_serial:
                continue
            self._read_to = result.end
            self._hearing = result.hearing
            for pos, frame in result.frames:
                self._report(pos, frame)
                if pos < self._keyed_at and peer_quality(frame.type) is not None:
                    continue
                self.modem.deliver_frames([frame], generation=result.generation,
                                          channel_epoch=result.channel_epoch)
        if self._decoder.failure is not None and not self._decoder_failed:
            self._decoder_failed = True
            logging.getLogger(__name__).warning('ARDOP decoder stopped: %s', self._decoder.failure)
            self.modem.receive_fault()

    def poll(self):
        for chunk in self.listen():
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
                        self._deliver_audio(at, samples, ours)
                    accepted = self._decoder.submit(
                        self._decoder_serial, self._decoder_generation,
                        self._decoder_channel_epoch, at, samples,
                        self.modem.expected_session(), self.modem.rx_epoch())
                    self._next += len(samples)
                    if not accepted and self._decoder.failure is None:
                        self._lose(self._read_to, self._next)
                        # The queued audio goes unheard and the decoder hears on from the
                        # newest: a contact meets it as a fade, and its ARQ repeats.
                        self._reset_decoder(self._next)
                        self._decoder.discard()
                        logging.getLogger(__name__).warning(
                            'ARDOP decoder fell behind; queued audio unread, receive continues'
                            if self._decoder.ready else
                            'ARDOP decoder is still starting; ARDOP hears nothing yet')
                self._capture_next = chunk.at + len(chunk.samples)
        self._poll_receive()
        return []

    def _lose(self, start, end):
        """Count received audio that passed unread, once whichever reader lost it."""
        start, self._lost_to = max(start, self._lost_to), max(end, self._lost_to)
        ours = sum(max(0, min(end, end if stop is None else stop) - max(start, began))
                   for began, stop in self._muted_spans)
        self.lost_audio += max(0, end - start - ours)

    def _deliver_audio(self, at, samples, ours):
        heard = samples[~ours]
        if ours.any():
            if self._quieted and not heard.size:
                return
            heard = np.concatenate((np.zeros(CARD_RATE_HZ // 10, np.float32), heard))
        self._quieted = bool(ours.any())
        unread = self.modem.deliver_audio(heard, at=at, generation=self._decoder_generation,
                                          channel_epoch=self._decoder_channel_epoch)
        if unread is not None:
            self._lose(unread, at)
            logging.getLogger(__name__).warning(
                'ARDOP Burst receiver fell behind; queued audio unread, receive continues')

    def _poll_receive(self, *, force=False):
        with self._decoder_lock:
            self._collect_frames()
        return False

    def _cut_if_held(self):
        if self.modem.core.transmit_held:
            raise Refused('stopped by the host')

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
                                identifies=_names_station(self.station.arbiter, self.modem.core.emitting_call),
                                on_ptt=self.modem.notify_ptt, gain=self.modem.drive_scale,
                                authority=self.modem.authority, fence=self.modem.control_fence,
                                owner_poll=self._cut_if_held, about=getattr(self.modem.core, 'emitting', None))
            if end is None:
                from hfmodem.besra.host.modem_core import TransmitRefused
                raise (TransmitRefused if self.refused else OSError)(self.refusals[-1])
            identity = getattr(self.station.arbiter, 'identity', None)
            if identity is not None and not identity.unnamed:
                self.modem.identified()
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
        level = options.get('mylevel', 3) if isinstance(options, dict) else None
        if isinstance(options, dict) and (type(level) is not int or not 1 <= level <= 4):
            raise ConfigError('PACTOR mylevel must be 1, 2, 3 or 4')
        if (not isinstance(options, dict) or set(options) - {'drive_reference_mv', 'mylevel'}
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ConfigError('PACTOR supports only a finite positive drive_reference_mv and a mylevel')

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
                mylevel=cfg.options.get('mylevel', 3),
                answers_alone=cfg.answers_alone)

    @property
    def active(self):
        # A failed owner keys nothing, so it holds no other lane off the air.
        return self.runtime is not None and self.runtime.failure is None and self.runtime.active

    _overheard = False

    @property
    def hearing(self):
        if self.runtime is None:
            return self._overheard
        port = self.runtime._port
        return bool(port is not None and not port.capture_retired and not port.closed
                    and getattr(port, 'call_activity', None))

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
                                         mylevel=old.mylevel,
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
        events = list(rxfront.decode_events(np.asarray(samples, float)))
        if getattr(self.station, '_receiver', None) is not None:
            self._overheard = any(event.kind in ('fsk', 'connect', 'callb', 'p1reply')
                                  and event.t >= len(samples) / self.waveform.rate - 1
                                  for event in events)
        return events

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

    @property
    def hearing(self):
        return self.air.seg.inb or super().hearing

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
    answer_wait_s = .5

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

    @property
    def hearing(self):
        wire = self.runtime.transport
        modem = self.runtime.owner.modem
        return (wire.receiving or wire.kiss_receiving or wire.channel_active(500)
                or modem is not None and modem.incoming_pending)

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def start(self):
        self.runtime.start()

    def stop(self):
        self.runtime.stop()

    def poll(self):
        transport = self.runtime.transport
        for chunk in self.listen():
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
             authority=None, fence=None, about=None):
        self.playback_ended_at = None
        self.waveform = Waveform('vara', 48000, bandwidth)
        end = self.transmit(np.asarray(samples), why='VARA frame', responding=responding,
                            on_ptt=on_ptt, marks=marks, authority=authority, fence=fence,
                            about=about)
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


class GrantedLink(ProtocolLink):
    """A stream receiver and granted-slot link on a thread of its own."""

    protocol = ''
    title = ''
    runtime_class = None

    def __init__(self, station, **kw):
        super().__init__(station, **kw)
        self.runtime = self.runtime_class(self)

    #: What the operator should know at the start.
    advice = None

    def revive(self):
        """Whether the modem takes commands: it does as soon as the lane is made."""
        return True

    def modem_factory(self, **who):
        return self.runtime.modem_factory(**who)

    @property
    def active(self):
        return self.runtime.active

    @property
    def hearing(self):
        receiver = self.runtime._receiver
        return receiver is not None and self.receiver_hearing(receiver)

    @property
    def opening(self):
        return self.runtime.session.opening

    def receiver_hearing(self, receiver):
        return receiver.receiving

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def start(self):
        self.runtime.start()

    def stop(self):
        self.runtime.stop()

    def restart(self):
        self.runtime.stop()
        self.runtime = self.runtime_class(self)
        self.runtime.start()

    def poll(self):
        for chunk in self.listen():
            self.runtime.feed(chunk)
        return []

    def emit(self, samples, bandwidth, **request):
        self.waveform = Waveform(self.protocol, CARD_RATE_HZ, bandwidth)
        return self.transmit(samples, why=f"{self.title} frames", **request)


class AetherLink(GrantedLink):
    """Aether HF's station lane."""

    from .aether import Runtime as runtime_class
    protocol = 'aether'
    title = 'Aether HF'
    waveform = Waveform(protocol, CARD_RATE_HZ)


class IonLink(GrantedLink):
    """Ion HF's station lane."""

    from .ion import Runtime as runtime_class
    protocol = 'ion'
    title = 'Ion HF'
    waveform = Waveform(protocol, CARD_RATE_HZ, '2450')

    def receiver_hearing(self, receiver):
        return bool(receiver._active)


class Modem73Link(GrantedLink):
    from .modem73 import Runtime as runtime_class
    protocol = 'modem73'
    title = 'MODEM73'
    waveform = Waveform(protocol, CARD_RATE_HZ, '2400')

    def receiver_hearing(self, receiver):
        return receiver.busy


class Ohf2800Link(GrantedLink):
    from .ohf2800 import Runtime as runtime_class
    protocol = 'ohf2800'
    title = 'OHF 2800'
    waveform = Waveform(protocol, CARD_RATE_HZ, '2800')

    def receiver_hearing(self, receiver):
        return receiver.carrier


class _ContactStreamLink(ProtocolLink):
    def __init__(self, station, **kw) -> None:
        from hfmodem.station.contact import ContactOwner
        super().__init__(station, **kw)
        self.contact = ContactOwner(station.arbiter, self.waveform.name)

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)


class OspreyLink(_ContactStreamLink):
    """Mercury owns the receive stream and submits each transmission to the arbiter."""

    waveform = Waveform("mercury", 8000)

    def restart(self) -> None:
        """A fresh modem process on this lane in place of one that failed."""
        self.runtime.stop()
        self.runtime = self._runtime()
        self.runtime.start()

    @property
    def ready(self):
        runtime = self.runtime
        return runtime.ready.is_set() or runtime.failure is not None

    def revive(self) -> bool:
        """Start a modem that failed again. Whether it takes commands yet; one that does not
        get that far raises, and the next call starts it once more."""
        runtime = self.runtime
        if not runtime.failure:
            return runtime.ready.is_set()
        if not runtime.ready.is_set() and not runtime.told:
            runtime.told = True
            raise ConnectionAbortedError(f'the built-in modem stopped: {runtime.failure}')
        self.restart()
        return False

    @property
    def hearing(self):
        return bool(self.runtime.state.arriving)

    def __init__(self, station, **kw) -> None:
        super().__init__(station, **kw)
        self.runtime = self._runtime()

    def _runtime(self):
        from hfmodem.osprey.station_runtime import MercuryRuntime
        from hfmodem.osprey.profile import KEYDOWN, MODES, NARROW, fits
        rig, slowest = self.station.cfg.rig, MODES[NARROW]
        def limit(max_key_s):
            return min(KEYDOWN, longest_burst_s(max_key_s, rig.ptt.settle_s))
        advice = None
        if not fits(slowest, limit(rig.max_key_s)):
            enough = next(s for s in range(30, 90) if fits(slowest, limit(s)))
            advice = (f'Mercury skips the {slowest.air:g} s MFSK500 waveform. '
                      f'To use it, set [rig] max_key_s = {enough}.')
        return MercuryRuntime(self.emit, contact=self.contact, marked=marks_openings(self.station, "mercury"),
                              limit=limit(rig.max_key_s), advice=advice)

    @property
    def advice(self):
        """What the operator should know at the start, or None."""
        return self.runtime.advice

    @property
    def active(self):
        return self.runtime.active

    def start(self) -> None:
        self.runtime.start()

    def stop(self) -> None:
        self.runtime.stop()

    def modem_factory(self):
        if self.runtime.failure:
            self.restart()
        return self.runtime.attach()

    def poll(self):
        for chunk in self.listen():
            if any(f.cause == 'flush' for f in chunk.faults):
                self.runtime.lost(chunk.at)
            # A short loss reaches the modem as a jump in position, and is taken for a fade.
            self.runtime.feed(chunk.at, chunk.samples)
        return []

    @property
    def opening(self):
        return self.runtime.opening

    def emit(self, audio, bandwidth, latest, responding, on_ptt, authority=None, fence=None, about=None):
        settle = round(self.station.cfg.rig.ptt.settle_s * CARD_RATE_HZ)
        self.waveform = Waveform('mercury', 8000, str(bandwidth))
        wait = math.inf
        if latest is not None:
            wait = (latest - settle - int(self.station.audio.sample_now())) / CARD_RATE_HZ
            if wait < 0:
                why = 'the time to answer had passed'
                return (self._left_to_the_repeat(why), None) if self._in_contact else (None, why)
        end = self.transmit(audio, why='Mercury frame', responding=responding, on_ptt=on_ptt, wait_s=wait,
                            about=about,
                            authority=authority, fence=fence)
        return end, None if end is not None else self.refusals[-1]

    def decode(self, samples: np.ndarray):
        raise AssertionError('Mercury receives through its stream owner')

    def on_frame(self, frame) -> None:
        raise AssertionError('Mercury receives through its stream owner')


class GoshawkLink(_ContactStreamLink):
    """Data2G makes a modem when a host attaches."""

    waveform = Waveform("data2g", 8000)

    def __init__(self, station, **kw):
        self.modem = None
        super().__init__(station, **kw)

    def revive(self):
        return True

    @property
    def active(self):
        return self.modem is not None and self.modem.active

    @property
    def hearing(self):
        return self.arriving or self.others_on

    @property
    def arriving(self):
        """Whether a burst is coming in."""
        return bool(self.modem and self.modem.arriving)

    @property
    def others_on(self):
        """Whether other stations are heard in contact, which the busy check can miss."""
        return bool(self.modem and self.modem.others_on)

    @property
    def advice(self):
        """What the operator should know at the start, or None."""
        if self.modem and self.modem.left_out:
            return (f'Data2G limits transmissions to {self.longest:.0f} s and skips '
                    + ', '.join(self.modem.left_out))

    @property
    def position(self):
        return int(self.station.audio.samples)

    @property
    def longest(self):
        rig = self.station.cfg.rig
        return longest_burst_s(rig.max_key_s, rig.ptt.settle_s)

    @property
    def refusal(self):
        return self.refusals[-1] if self.refusals else "the station cannot transmit"

    def modem_factory(self, *, authority=None, fence=None):
        from hfmodem.goshawk.station_runtime import StationModem
        self.stop()
        self.modem = StationModem(self, authority=authority, fence=fence,
                                  marked=marks_openings(self.station, "data2g"))
        identity = self.station.arbiter.identity
        if identity is not None:
            self.modem.session.automatic_id = identity.mode != 'none'
        return self.modem

    def poll(self):
        chunks = self.listen()
        if self.modem is not None and not self.modem.stopped:
            for chunk in chunks:
                self.modem.feed(chunk)
        return []

    @property
    def opening(self):
        return self.modem.session.opening if self.modem else None

    def send(self, audio, bandwidth, *, id_call='', **kw):
        self.waveform = Waveform("data2g", 8000, bandwidth)
        named = _names_station(self.station.arbiter, id_call)
        return self.transmit(audio, why="Data2G burst", identifies=named, **kw)

    def stop(self):
        if self.modem is not None and not self.modem.stopped:
            self.modem.stop()

    def decode(self, samples: np.ndarray):
        raise AssertionError("Data2G receives through its stream owner")

    def on_frame(self, frame) -> None:
        raise AssertionError("Data2G receives through its stream owner")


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

    def _send(self, audio: np.ndarray, rate: int, at: int | None = None):
        if rate != self.waveform.rate:
            raise ValueError(f"{self.waveform.name}: expected {self.waveform.rate} Hz, got {rate}")
        end = self.transmit(audio, at=at)
        return self.refusals[-1] if end is None else end

    def _held(self):
        for name, lane in self.station.lanes.items():
            if name != self.waveform.name and lane.active:
                return True
        return False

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
                        # packet request then fails eligibility on the new dial.
                        for name in ("rpr", "packet"):
                            packet = self.station.lanes.get(name)
                            if packet is not None:
                                packet.retuned(int(audio.sample_now()) if audio is not None else 0)
        except RigError as exc:
            print(f"{self.waveform.name}: rig would not tune to {self.dials[channel] / 1e3:.1f} kHz ({exc})",
                  file=sys.stderr)
            return None
        return int(audio.sample_now()) if audio is not None else 0

    def _tune_back(self) -> None:
        rig = self.station.rig
        if rig is not None:
            try:
                rig.tune(self.station.cfg.rig.centre_hz)
            except RigError as exc:
                print(f"{self.waveform.name}: could not restore station frequency ({exc})", file=sys.stderr)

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
        from hfmodem.bateleur.ale import words as W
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
        if not p.sound_invites:
            cfg.sound_terminator = W.TWAS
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
        # Every ALE frame ends with our address, in the clear unless protected.
        named = not level and _names_station(self.station.arbiter, self.modem.ctl.me[0])
        return super().transmit(audio, identifies=named, **kw)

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
        self._tune_back()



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



class FlsuLink(_ThreadedModemLink):
    """3G ALE fast link setup, on whatever channel the radio is on. It never moves the radio."""

    waveform = Waveform("flsu", FLSU_RATE)

    def __init__(self, station, **kw) -> None:
        from hfmodem.bateleur.flsu.modem import FlsuModem
        p = station.cfg.protocols["flsu"]
        self.modem = FlsuModem(list(p.addresses), send=self._send, card_rate=CARD_RATE_HZ,
                               **p.options, log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)



class HfdlLink(_ThreadedModemLink):
    """HFDL, as an aircraft or a ground station. An aircraft with ``channels`` moves
    the radio among them until a ground station answers."""

    waveform = Waveform("hfdl", HFDL_RATE)
    dials = ()

    @classmethod
    def validate_options(cls, options):
        from hfhost.config import ConfigError
        from hfmodem.peregrine.modem import settings
        try:
            settings(options)
        except ValueError as exc:
            raise ConfigError(f"hfdl options: {exc}") from None

    def __init__(self, station, **kw) -> None:
        from hfmodem.peregrine.modem import HfdlModem, settings
        p = station.cfg.protocols["hfdl"]
        rig = station.cfg.rig
        self.dials = [int(round(f)) for f in p.channels]
        self.names = [f"{d / 1e3:.1f}" for d in self.dials]
        self.modem = HfdlModem(settings(p.options), send=self._send, card_rate=CARD_RATE_HZ,
                               max_key_s=longest_burst_s(rig.max_key_s, rig.ptt.settle_s),
                               settle_s=rig.ptt.settle_s, channels=len(self.dials),
                               tune=self._tune, log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)

    @property
    def active(self):
        return self.modem.linked

    def stop(self) -> None:
        super().stop()
        if self.dials:
            self._tune_back()


class AirSelcalLink(_ThreadedModemLink):
    """Aviation SELCAL on the channel the radio is on: every call heard, and calls sent
    on command."""

    waveform = Waveform("air-selcal", AIR_SELCAL_RATE)

    def __init__(self, station, **kw) -> None:
        from hfmodem.peregrine.selcal_station import SelcalModem
        self.modem = SelcalModem(station.cfg.protocols["air-selcal"].addresses, send=self._send,
                                 card_rate=CARD_RATE_HZ, log=lambda m: print(m, file=sys.stderr))
        super().__init__(station, **kw)


class _WholeLane(StreamLane):
    """Keeps what came in during our own bursts: the modem knows when those were."""

    def flush_to(self, card_index: int) -> None:
        pass


class SitorLink(ProtocolLink):
    """SITOR mode A. Its cycle is only nine of the station's polls long, so the modem's
    own thread reads the lane. It holds the station's contact from the call to standby, and
    rests while another mode does."""

    waveform = Waveform("sitor", CARD_RATE_HZ)

    @classmethod
    def validate_options(cls, options):
        from hfmodem.lanner.arqstation import settings
        try:
            settings(options)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"sitor options: {exc}") from None

    def __init__(self, station, **kw) -> None:
        from hfmodem.station.contact import ContactOwner
        super().__init__(station, **kw)
        self.contact = ContactOwner(station.arbiter, "sitor")
        self.authority = self.fence = self.on_ptt = None
        self.modem = self._modem()

    def _modem(self):
        from hfmodem.lanner.arqstation import ArqStation, settings
        p = self.station.cfg.protocols["sitor"]
        return ArqStation(p.addresses, settings(p.options), take=self.listen, send=self._send,
                          admit=lambda: self.contact.admit(authority=self.authority, fence=self.fence),
                          release=lambda: self.contact.close(peer_closed=self.modem.peer_closed),
                          log=lambda m: print(m, file=sys.stderr))

    @property
    def active(self):
        return self.modem.linked

    def make_lane(self, depth):
        return _WholeLane(CARD_RATE_HZ, depth=depth)

    def poll(self):
        return []

    def sync_dial_pin(self):
        if not self.active:
            self.release_dial_pin()

    def _send(self, audio, rate, at, answering):
        # A cycle has no time to ask the radio where it is, so a contact asks once.
        rig = self.station.rig
        with self._pin_lock:
            if rig is not None and self._dial_pin is None:
                try:
                    rig.dial()
                    pin = rig.pin_dial()
                    pin.__enter__()
                except RigError as exc:
                    return str(exc)
                self._dial_pin = pin
        # The arbiter times PTT by the card, and the last of the burst is still behind it.
        audio = np.append(audio, np.zeros(self.station.audio.tx_latency_n))
        arbiter = self.station.arbiter
        late = arbiter.dropped_late if arbiter is not None else 0
        link = self.modem.link
        about = carrying(link.outgoing_text.encode())
        end = self.transmit(audio, at=at, responding=answering, on_ptt=self.on_ptt, about=about,
                            authority=self.authority, fence=self.fence)
        if end is None and (arbiter is None or arbiter.dropped_late == late):
            return self.refusals[-1]
        return end

    def timing(self) -> tuple[int, int]:
        """How long before a burst the card must have it, and how soon after a received
        signal an answer can be on the air with PTT settled."""
        audio = self.station.audio
        lat, settle = getattr(audio, "lat", None) or 0, self.station.cfg.rig.ptt.settle_s
        notice = lat + audio.tx_latency_n + arm_notice(audio.blocksize)
        answer = lat // 2 + round(settle * CARD_RATE_HZ)
        # Audio comes in batches of up to 8 ms, and is looked at every 2.
        return notice + round(0.005 * CARD_RATE_HZ), max(notice + round(0.017 * CARD_RATE_HZ),
                                                         answer + round(0.012 * CARD_RATE_HZ))

    def start(self) -> None:
        lead, turn = self.timing()
        self.modem.start(lead=lead, turn=turn)

    def attach(self, *, authority, fence, on_ptt):
        """A fresh modem for the station's chat, not yet started."""
        self.halt()
        self.authority, self.fence, self.on_ptt = authority, fence, on_ptt
        self.modem = self._modem()
        return self.modem

    def halt(self) -> None:
        rig = self.station.cfg.rig
        if not self.modem.stop(timeout=rig.max_key_s + rig.ptt.settle_s):
            raise LeaseTimeout(self.waveform.name)
        self.modem.link.drop()
        self.contact.close()
        self.release_dial_pin()

    def stop(self) -> None:
        arbiter = self.station.arbiter
        if arbiter is not None:
            arbiter.disable(self.waveform.name, "lane stopped")
        self.halt()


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
    #: Options beside those of every packet lane.
    OWN_OPTIONS = frozenset({"limiter", "level"})
    #: What an AX.25 connection over this modem sets of `ax25.connected.Connection`.
    CONNECTION = {}

    @classmethod
    def validate_options(cls, options):
        from hfhost.config import ConfigError

        name = cls.waveform.name
        if not isinstance(options, dict):
            raise ConfigError(f"{name} options must be a table")
        allowed = cls.OWN_OPTIONS | {"txdelay", "persistence", "slot_ms", "tx_events",
                   "drive_reference_mv"}
        if options.keys() - allowed:
            raise ConfigError(f"unknown {name} options: {sorted(options.keys() - allowed)}")
        if "limiter" in options and type(options["limiter"]) is not bool:
            raise ConfigError(f"{name} limiter must be boolean")
        for key, lo, hi in (("level", 0, 1), ("txdelay", 0, 2550),
                            ("persistence", 0, 255), ("slot_ms", 1, 2550),
                            ("drive_reference_mv", 30, 10000)):
            if key in options and (type(options[key]) is not int or
                                   not lo <= options[key] <= hi):
                raise ConfigError(f"{name} {key} must be an integer in {lo}..{hi}")
        if "tx_events" in options and (not isinstance(options["tx_events"], str) or
                                       not options["tx_events"] or "\0" in options["tx_events"]):
            raise ConfigError(f"{name} tx_events must be a nonempty path")

    def __init__(self, station, *, on_frame=None, **kw):
        from hfmodem.brubru import waveform
        from hfmodem.brubru.access import Access

        options = dict(station.cfg.protocols[self.waveform.name].options)
        self.receiver = self._modem(options)
        self.access = Access(options.get("persistence", 63), options.get("slot_ms", 100))
        self.decimator = waveform.Decimator()
        self._expected = None
        self._discard_fault = None
        self._on_frame = on_frame
        #: Told of each keying, and of each frame read, by an attached chat.
        self.on_ptt = self.monitor = None
        self.host = None
        self.packet_engine = None
        self.drive_scale = 1.0
        self.received = deque(maxlen=64)
        self.rx_events = deque(maxlen=64)
        self.events = TxEvents(self.waveform.name)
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
        self.recording_tracker = RawBoundaries(self, getattr(getattr(station.cfg, 'station', None), 'mycall', ''),
                                               self.waveform.name)

    def runtime(self, **kw):
        """The one owner of this lane's AX.25 connections."""
        from hfmodem.brubru.host.runtime import PacketRuntime
        return PacketRuntime(self, mode=self.waveform.name, timing=self.CONNECTION, **kw)

    def _modem(self, options):
        """Read this modem's own options, and make its receiver."""
        from hfmodem.brubru import rx, tx
        self.limiter = options.get("limiter", True)
        self.level = options.get("level", 0)
        self.txdelay = options.get("txdelay", 100)
        # Measure after card conversion before accepting any client parameters.
        tx.onset_s(False)
        tx.onset_s(True)
        return rx.Receiver()

    def _lead_s(self, settle):
        """From the key to the first sample of a burst."""
        from hfmodem.brubru.tx import lead_s
        return lead_s(self.txdelay, settle, self.limiter)

    def _audio(self, raw, lead, budget, settle):
        """One frame at 9600 Hz, no longer than `budget` seconds, or ValueError."""
        from hfmodem.brubru.tx import transmit
        bursts = transmit([raw], self.level, limiter=self.limiter, max_key_s=lead + budget,
                          txdelay=self.txdelay, settle_s=settle)
        if len(bursts) != 1:
            raise ValueError("frame fits no permitted class")
        return bursts[0].audio

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def retuned(self, index):
        """Invalidate both queued receive samples and the prior channel floor."""
        self.recording_tracker.close("raw KISS retune")
        self.lane.fault(index, "ALE retune")
        self.access.retune(index, self.lane.fault_serial)

    def poll(self):
        result = []
        for chunk in self.listen():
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
            if self.monitor is not None:
                self.monitor(frame)
            else:
                print(f"{self.waveform.name} RX from {callsign(frame.addresses[1])} control=0x{frame.control:02x}",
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

    @property
    def hearing(self):
        return self.receiver.held or not self.access.clear()

    def _record(self, request, outcome, reason="", *, final=True, **fields):
        if not wait_until(lambda r: self._journal_lock.acquire(True, r), time.monotonic() + 2):
            self._fatal(f"{self.waveform.name} journal producer did not drain")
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
            self._worker = threading.Thread(target=self._run, name=f"{self.waveform.name}-tx", daemon=True)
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
            arbiter.disable(self.waveform.name, "lane stopped")
        self.drop_pending()
        if self._worker is not None:
            limit = self.station.cfg.rig.max_key_s + self.station.cfg.rig.ptt.settle_s + 5
            if not join(self._worker, time.monotonic() + limit):
                self._fatal(f"{self.waveform.name} worker did not stop")
        contact_ended(getattr(self.packet_engine, 'engine', None), f'{self.waveform.name.upper()} lane stopped')
        if not self.flush_events(timeout=2):
            self._fatal(f"{self.waveform.name} journal did not stop")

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
                logging.getLogger(__name__).exception("%s transmit worker: %s", self.waveform.name, exc)
                self._record(request, "error", str(exc))
            finally:
                with self._condition:
                    self._active = None
                self.sync_dial_pin()

    def _serve(self, request):
        with self.dial_exchange():
            return self._serve_packet(request)

    def _serve_packet(self, request):
        from hfmodem.ax25.connected import callsign
        from hfmodem.ax25.frame import parse

        arbiter, rig = self.station.arbiter, self.station.rig
        if arbiter is None or rig is None:
            self._record(request, "refused", "station has no transmitter")
            return
        settle = self.station.cfg.rig.ptt.settle_s
        lead = self._lead_s(settle)
        budget = longest_burst_s(rig.max_key_s, lead)
        if budget <= 0:
            self._record(request, "refused", "burst cannot fit the rig's keyed interval: "
                         f"complete keyed interval exceeds max_key_s {rig.max_key_s:g}")
            return
        try:
            audio = self._audio(request.frame, lead, budget, settle)
            frame = parse(request.frame)
            source = callsign(frame.addresses[1])
            about = carrying(frame.info if not frame.control & 1 else b'')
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
            req = TxRequest(LIVE, request.identifier, self.waveform.name, audio, 9600,
                            self.waveform.emission(rig.dial(), power_w=self.station.cfg.declared_power_w),
                            settle_s=settle, state=request.state,
                            eligible=lambda: request.channel_epoch == arbiter.receive_boundary[0]
                                             and self._eligible(),
                            lead_s=lead, expires=request.queued + 60,
                            gain=self.drive_scale, on_ptt=self.on_ptt, about=about,
                            identifies=_names_station(arbiter, source),
                            authority=getattr(self.packet_engine, 'authority', None),
                            control_fence=getattr(self.packet_engine, 'fence', None))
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


class PacketLink(RprLink):
    """HF packet at 300 baud: the same lane, with two tones in place of the carriers."""

    waveform = Waveform("packet", CARD_RATE_HZ)
    OWN_OPTIONS = frozenset({"form"})
    # One short frame a turn, as the HF networks run: a fade takes one of them, not a train.
    CONNECTION = dict(window=1, paclen=64, rtt=6.0, t2=1.0)

    @classmethod
    def validate_options(cls, options):
        from hfhost.config import choice
        from hfmodem.brubru.fsk import FORMS

        super().validate_options(options)
        choice(options.get("form", FORMS[0]), FORMS, "[protocols.packet.options]", "form")

    def _modem(self, options):
        from hfmodem.brubru import fsk
        self.form = options.get("form", fsk.FORMS[0])
        self.txdelay = options.get("txdelay", 300)
        self.level = 0
        return fsk.Receiver()

    def _lead_s(self, settle):
        return settle

    def _audio(self, raw, lead, budget, settle):
        from hfmodem.brubru import fsk
        # TXDELAY is flags once the radio has settled, for the other receiver to settle on.
        flags = max(fsk.LEAST_LEAD, round((self.txdelay / 1000 - settle) * fsk.BAUD))
        audio = fsk.modulate(fsk.line(raw, self.form, lead=flags))
        if len(audio) > budget * fsk.RATE:
            raise ValueError("frame is longer than max_key_s allows")
        return audio


#: What `station/process.py` builds when a protocol is enabled. A dict rather than
#: a registry class: these links are known at import time.
@dataclass(frozen=True, slots=True)
class _Js8Frame(Waveform):
    """One JS8 frame, at the offset and speed it goes out with."""
    extent_hz: tuple = ()

    def emission(self, dial_hz: int, **kw) -> Emission:
        return Emission(dial_hz, *self.extent_hz, technique=self.name, **kw)


class Js8Link(ProtocolLink):
    """The JS8 modem: slots of the clock, one frame keyed in each while there is one to send.

    A lone query or heartbeat keys as an errand of the station. A link holds the station's
    contact until its last message is out, and while another mode holds it JS8 neither
    decodes nor keys.
    """

    waveform = Waveform("js8", 12000)

    def __init__(self, station, **kw) -> None:
        from hfmodem.harrier.js8_modem import Js8Modem
        from hfmodem.station.contact import ContactOwner
        self.on_ptt = lambda on: None

        def modem():
            made = Js8Modem(self._send, position=lambda: station.audio.sample_now(), card_rate=CARD_RATE_HZ,
                            contact=ContactOwner(station.arbiter, "js8"), resting=lambda: self.resting)
            made.timing = station.slot_times.append
            made.station.longest_s, made.station.needs_s = self._longest_s, self._needs_s
            return made
        self._modem = modem
        self.modem = self._modem()
        super().__init__(station, **kw)

    @property
    def active(self):
        return self.modem.active

    def make_lane(self, depth):
        return StreamLane(CARD_RATE_HZ, depth=depth)

    def poll(self):
        for chunk in self.listen():
            self.modem.feed(chunk.at, chunk.samples)
        return []

    def _longest_s(self):
        rig = self.station.cfg.rig
        if getattr(self.station.rig, "asynchronous", False):
            return rig.max_key_s - rig.ptt.settle_s
        return longest_burst_s(rig.max_key_s, rig.ptt.settle_s)

    def _needs_s(self, duration_s):
        """The least whole `max_key_s` that admits a frame of `duration_s`."""
        settle = self.station.cfg.rig.ptt.settle_s
        if getattr(self.station.rig, "asynchronous", False):
            return math.ceil(duration_s + settle)
        return next(limit for limit in itertools.count(math.ceil(duration_s))
                    if longest_burst_s(limit, settle) >= duration_s)

    def _send(self, audio, rate, at, extent_hz):
        from hfmodem.harrier.js8_message import unpack
        frame = unpack(*self.modem._frames[0])
        about = carrying((frame.text or '').encode(), frame.command or 'control')
        self.waveform = _Js8Frame("js8", rate, extent_hz=extent_hz)

        def ptt(on):
            if on:
                self.station.slot_key(at, self.modem.due)
            self.on_ptt(on)

        return self.transmit(audio, why="JS8 frame", at=at, on_ptt=ptt, about=about,
                             authority=self.modem.authority, fence=self.modem.fence)

    def restart(self):
        """A fresh modem in place of one that stopped."""
        self.modem.stop()
        self.modem = self._modem()

    def stop(self):
        if not self.modem.stop(timeout=self.station.cfg.rig.max_key_s + 5):
            raise LeaseTimeout("js8")

    def decode(self, samples: np.ndarray):
        raise AssertionError("JS8 receives its stream slot by slot")

    def on_frame(self, frame) -> None:
        raise AssertionError("JS8 receives its stream slot by slot")


LINKS = {
    "pactor": ShrikeLink,
    "vara": KestrelLink,
    "ardop": BesraLink,
    "mercury": OspreyLink,
    "data2g": GoshawkLink,
    "aether": AetherLink,
    "ion": IonLink,
    "ohf2800": Ohf2800Link,
    "modem73": Modem73Link,
    "sabir": SabirLink,
    "bateleur": BateleurLink,
    "ale": AleLink,
    "selcall": SelcallLink,
    "dsc": DscLink,
    "flsu": FlsuLink,
    "hfdl": HfdlLink,
    "air-selcal": AirSelcalLink,
    "sitor": SitorLink,
    "rpr": RprLink,
    "packet": PacketLink,
    "js8": Js8Link,
}
